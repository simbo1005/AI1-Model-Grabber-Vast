"""Model bundles and installation checks specific to the standalone MAGI-2 tile."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from fastapi import HTTPException

from launcher import magi2_refmods

ID = "magi-2-studio"
NODE = "Magi2-ComfyUI-HmAI"
PREFIX = "models/magi2/"
BUNDLES = {
    "MAGI-2-INT4-ConvRot": "MAGI-2 INT4 ConvRot · 41 shards",
    "text_encoder": "Qwen 3.5 27B · BF16",
    "turbo_vae": "MAGI-2 TurboVAED · video",
    "ear_vae.pyt": "EAR VAE · stereo audio",
    "Wan2.2_VAE.pth": "Wan 2.2 VAE · first frame, references and RefMods",
}
WAN = PREFIX + "Wan2.2_VAE.pth"
SAGE = (
    "https://github.com/Hearmeman24/comfyui-runtime/releases/download/"
    "sage-d1a57a5-cu130-torch2.11.0/sageattention-2.2.0-cp312-cp312-linux_x86_64.whl"
    "#sha256=77803563ccc1f3a29e52b7873c058a665aa9de4ca0827c9c8c507d07e25f64a1"
)


def bundle(item):
    path = item["destination"]
    name = path.removeprefix(PREFIX).split("/", 1)[0]
    if not path.startswith(PREFIX) or name not in BUNDLES:
        raise ValueError(f"Unknown MAGI-2 resource {path}")
    return PREFIX + name


def resources(workflow):
    totals = {PREFIX + name: 0 for name in BUNDLES}
    for item in workflow["files"]:
        totals[bundle(item)] += item["size_bytes"]
    return [
        {"id": PREFIX + name, "name": label, "category": "magi2",
         "category_label": "Model bundles · uncheck installed bundles to reuse them",
         "size_bytes": totals[PREFIX + name], "selected_by_default": True}
        for name, label in BUNDLES.items()
    ]


def plan(workflow, selected):
    available = {PREFIX + key for key in BUNDLES}
    chosen = available if selected is None else set(selected)
    if chosen - available:
        raise HTTPException(400, "Unknown MAGI-2 model bundle.")
    # Never present 41 partially selectable shards as independent models.
    files = [f for f in workflow["files"] if bundle(f) in chosen]
    reused = [f for f in workflow["files"] if bundle(f) not in chosen and bundle(f) != WAN]
    # Preserve the text-only install when the user explicitly skips the reference VAE.
    nodes = [n for n in workflow["custom_nodes"] if WAN in chosen or n["name"] != magi2_refmods.NODE]
    return {**workflow, "files": files, "reuse": reused, "references": WAN in chosen, "custom_nodes": nodes}


def disk_rate(folder):
    """Short, advisory sequential read. OS and shared-host caching affect it."""
    count, size = 32, 4 * 1024**2
    with tempfile.TemporaryFile(dir=folder) as test:
        for _ in range(count):
            test.write(os.urandom(size))
        test.flush()
        os.fsync(test.fileno())
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(test.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        test.seek(0)
        buf = bytearray(size)
        start = time.monotonic()
        total = sum(test.readinto(buf) for _ in range(count))
        return round(total / max(time.monotonic() - start, .000001) / 1e6)


def preflight(workflow, safe_path, runtime_folder):
    """Check the selected model disk and worker disk before installing anything."""
    def present(item):
        path = safe_path(item["destination"])
        return path.is_file() and path.stat().st_size == item["size_bytes"]

    missing = {bundle(item) for item in workflow.get("reuse", []) if not present(item)}
    if missing:
        labels = [v for k, v in BUNDLES.items() if PREFIX + k in missing]
        raise RuntimeError("Select the missing MAGI-2 bundles and retry: " + ", ".join(labels))
    needed = sum(f["size_bytes"] for f in workflow["files"] if not present(f))
    folder = safe_path("models/magi2")
    folder.mkdir(parents=True, exist_ok=True)
    env_disk = next(p for p in (runtime_folder, *runtime_folder.parents) if p.is_dir())
    budget = 5_000_000_000 if (runtime_folder / "ready.json").is_file() else 22_000_000_000
    if folder.stat().st_dev == env_disk.stat().st_dev:
        needed += budget
    elif shutil.disk_usage(env_disk).free < budget:
        raise RuntimeError("MAGI-2 needs more room for its separate CUDA environment.")
    needed += 10_000_000_000
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise RuntimeError(f"MAGI-2 needs {needed/1e9:.1f} GB free including setup and working space. "
                           f"This disk has {free/1e9:.1f} GB. Use a larger local NVMe disk.")
    try:
        return disk_rate(folder)
    except OSError:
        return None


PROBE = """
import importlib.metadata as md, json, sys
from pathlib import Path
import torch, torchvision, torchaudio, triton, transformers, gguf, psutil
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel, Qwen3_5TextModel
assert sys.version_info[:2] == (3,12)
assert torch.__version__ == '2.11.0+cu130' and torch.cuda.is_available()
assert md.version('triton') == '3.6.0'
assert torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
ram = psutil.virtual_memory().total
for limit in ('/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes'):
    try:
        ram = min(ram, int(Path(limit).read_text()))
    except (ValueError, OSError):
        pass
print('MAGI_GPU=' + json.dumps({'vram_gib':round(torch.cuda.get_device_properties(0).total_memory/2**30,1),
      'ram_gib':round(ram/2**30,1),'triton':md.version('triton'),'transformers':md.version('transformers')}))
"""
SAGE_TEST = """
import runpy, sys, torch
a = runpy.run_path(sys.argv[1])
sage = a['_sage']()
assert sage is not None
a['_check'](sage, torch.device('cuda'))
print('MAGI_SAGE_OK')
"""


async def check_runtime(job, runtime):
    """Test the actual HmAI attention kernel, rather than only importing a wheel."""
    job.update(stage="runtime", message="Checking MAGI-2 memory and attention…", bytes_per_second=0)
    run, python = job.node_run, job.node_python
    code, info = await run(python, "-c", PROBE)
    line = next((s for s in info.splitlines() if s.startswith("MAGI_GPU=")), "")
    if code or not line:
        raise RuntimeError("MAGI-2 requires Python 3.12, CUDA 13, BF16 and its pinned Torch stack. " + info[-700:])
    metrics = json.loads(line.split("=", 1)[1])
    runtime.report["versions"].update(metrics)
    if metrics["vram_gib"] < 28:
        job.add_warning("The 720p preset needs about 28 GiB of free VRAM. Start with the 480p draft.")
    if metrics["ram_gib"] < 60:
        job.add_warning("Less than 64 GB system RAM is available. MAGI-2 may stream slowly or run out of memory.")
    attention = runtime.nodes / NODE / "hmai/attention.py"
    if not attention.is_file():
        raise RuntimeError("The pinned HmAI attention module is missing.")
    for attempt in range(2):
        job.check_cancelled()
        if attempt:
            code, _ = await run(python, "-m", "pip", "install", "--no-deps", "--no-cache-dir",
                                     "--disable-pip-version-check", SAGE)
            if code:
                break
        code, result = await run(python, "-c", SAGE_TEST, attention)
        if not code and "MAGI_SAGE_OK" in result:
            runtime.report["versions"]["magi_attention"] = "SageAttention 2.2.0 (kernel checked)"
            return
    runtime.report["versions"]["magi_attention"] = "PyTorch"
    job.add_warning("MAGI-2 SageAttention kernel check failed. The workflows will use PyTorch attention.")
