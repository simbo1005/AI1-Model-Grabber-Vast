"""Install the local Prism suite and the official Kandinsky 6 SR ComfyUI package."""
from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import shutil
import tempfile

from launcher.github_sources import Source, stage_source
from launcher.workflow_files import publish

ID = "snn-prism-studio"
ASSETS = Path(__file__).with_name("prism_assets")
OPTIONS = {"kandinsky6": "Kandinsky 6 video super-resolution"}
K6 = Source(
    "kandinskylab/kandinsky-video-sr", "7bbb6024f9a06b34d40103fc11df562a96e2c03f",
    "7cd155dc2feed82ec07abf00111b69a02ec4273961dc791011eb3d25ed468000",
)
EXAMPLE = "example_workflows/Kandinsky 6.0 Video Super Resolution.json"
NODES = "SNN-Prism"
SR = "kandinsky6-sr"


def tree_hash(root: Path) -> str:
    """Include relative paths and file bytes, ignoring Python's runtime caches."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise RuntimeError(f"Unexpected link inside {root.name}: {relative}")
        if path.is_file() and "__pycache__" not in relative.parts and path.suffix != ".pyc":
            digest.update(relative.as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def validate_spec(node):
    name = node["name"]
    if name == NODES:
        expected = tree_hash(ASSETS / "nodes")
        if node["ref"] != expected[:40] or node["sha256"] != expected:
            raise RuntimeError("Bundled Prism node integrity check failed.")
    elif name == SR:
        if node["repo"] != f"https://github.com/{K6.repo}.git" or node["ref"] != K6.revision:
            raise RuntimeError("Unexpected Kandinsky source.")
    else:
        raise RuntimeError(f"Unknown Prism package {name}.")


async def install(node, root: Path, run) -> Path:
    """Stage verified files off the discovery path. Leave local changes untouched."""
    validate_spec(node)
    root.mkdir(exist_ok=True, parents=True)
    target = root / node["name"]
    if target.is_symlink():
        raise RuntimeError(f"Preserving symlink at {target}.")
    if target.exists():
        if target.is_dir() and await asyncio.to_thread(tree_hash, target) == node["sha256"]:
            return target
        raise RuntimeError(f"Preserving changed files in {target}. Move that folder aside and retry.")
    with tempfile.TemporaryDirectory(prefix=".prism-", dir=root.parent) as temp:
        staging = Path(temp) / "source"
        if node["name"] == SR:
            await stage_source(K6, staging, run)
            package = staging / "comfyui"
        else:
            package = staging
            shutil.copytree(ASSETS / "nodes", package, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if not (package / "__init__.py").is_file() or not (package / "requirements.txt").is_file():
            raise RuntimeError(f"Incomplete node package for {target.name}.")
        if await asyncio.to_thread(tree_hash, package) != node["sha256"]:
            raise RuntimeError(f"File integrity check failed for {target.name}.")
        package.rename(target)
    return target


async def check_opencv(python, run):
    code, detail = await run(
        python, "-c", "import av, cv2; from cv2 import FaceDetectorYN, FaceRecognizerSF"
    )
    if code:
        raise RuntimeError("Prism requires PyAV and OpenCV with YuNet and SFace. " + detail[-600:])


def publish_graphs(user: Path, nodes: Path) -> None:
    base = user / "default"
    folder = base / "workflows" / "SNN Prism"
    graphs = sorted((ASSETS / "workflows").glob("*.json"))
    if len(graphs) != 6:
        raise RuntimeError("The six editable Prism workflows are missing or incomplete.")
    for graph in graphs:
        api = ASSETS / "api" / (graph.stem + ".api.json")
        publish(folder, graph.name, graph.read_bytes())
        publish(base / "snn-prism-api", api.name, api.read_bytes())
    # Use the standard Diffusers graph shipped with the pinned extension. The
    # alternate GGUF graph would ask for a different set of model weights.
    publish(folder, "07-Kandinsky-6-Video-SR.json", (nodes / SR / EXAMPLE).read_bytes())
