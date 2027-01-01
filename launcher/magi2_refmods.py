"""Expose the pinned Hearmeman RefMods examples in the MAGI-2 worker's workflow browser."""
from hashlib import sha256
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from launcher.workflow_files import publish

NODE = "MAGI-2-RefMods"
CREATE = "MAGI-2 RefMod - Create.json"
PROMPT = "MAGI-2 - RefMods - Custom Prompt.json"
UPLOAD = "Create from photo upload.json"
# The upload variant depends on these exact LiteGraph slots and node IDs.
CHECKSUMS = {
    CREATE: "8d44317df941ccf0bb9df70ed6ae7aaf3ca293bce443cb7b6872691d77e47482",
    PROMPT: "8dde1591b686339c4c9c3dcca3cd78dbb07cced2940ddcb87f6b751491534e12",
}


def examples(nodes: Path) -> dict[str, bytes]:
    folder = nodes / NODE / "example_workflows"
    data = {}
    for name, digest in CHECKSUMS.items():
        path = folder / name
        raw = path.read_bytes() if path.is_file() and not path.is_symlink() else None
        if raw is None or sha256(raw).hexdigest() != digest:
            raise RuntimeError(f"Missing or modified RefMods example {name}. Restore the pinned {NODE} checkout.")
        data[name] = raw
    return data


def _upload_graph(source: bytes) -> bytes:
    """Replace the folder input in a separate copy. Keep the upstream graph intact."""
    doc = json.loads(source)
    doc["id"] = str(uuid5(NAMESPACE_URL, "dsnn/magi-2/refmods/upload"))
    nodes = {n["type"]: n for n in doc["nodes"]}
    photo = nodes["HmAIMagi2RefModFolder"]
    photo.update(type="LoadImage", title="Upload a character photo", size=[340, 340],
                 properties={"Node name for S&R": "LoadImage"}, widgets_values=["", "image"],
                 outputs=[{"name": "IMAGE", "type": "IMAGE", "slot_index": 0, "links": [1]},
                          {"name": "MASK", "type": "MASK", "slot_index": 1, "links": []}])
    create = nodes["HmAIMagi2RefModCreate"]
    create["inputs"][4]["link"] = None
    create["inputs"][0]["link"] = 1
    doc["links"][0] = [1, photo["id"], 0, create["id"], 0, "IMAGE"]
    nodes["Note"].update(pos=[20, 470], size=[340, 230], widgets_values=[
        "1. Upload a photo and give the character a unique name. Reusing the same name and folder replaces the file.\n"
        "2. Run once. The saved RefMod contains the photo. Keep it private.\n"
        "3. Open MAGI-2 - RefMods - Custom Prompt, press R, select your character and replace <zara> with your name in angle brackets."
    ])
    return json.dumps(doc, ensure_ascii=False, indent=2).encode()


def install(runtime, attention: str) -> None:
    data = examples(runtime.nodes)
    data[UPLOAD] = _upload_graph(data[CREATE])
    if attention == "pytorch":
        # Honor the launcher's failed-kernel fallback in the worker copy only.
        prompt = json.loads(data[PROMPT])
        loader = next(n for n in prompt["nodes"] if n["type"] == "HmAIMagi2Loader")
        loader["widgets_values"][4] = "pytorch"
        data[PROMPT] = json.dumps(prompt, ensure_ascii=False, indent=2).encode()
    # The worker uses the native input directory and shares its models link.
    for path in ("input/refmod_images", "models/magi2_refmods/people"):
        (runtime.root / path).mkdir(parents=True, exist_ok=True)
    folder = runtime.folder / "user/default/workflows/MAGI-2 Studio/RefMods"
    for name, raw in data.items():
        publish(folder, name, raw)
