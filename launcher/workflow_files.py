"""Install bundled and generated ComfyUI documents without overwriting users' edits."""
from hashlib import sha256
from pathlib import Path
import errno
import os
import tempfile

COMMUNITY = "10sorLabs_Krea2_Image_Community_Edition.json"


def publish(folder: Path, name: str, data: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    identity = sha256(data).hexdigest()[:10]
    # Link a completed file into place without replacing an existing workflow.
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".dsnn-") as staging:
        staging.write(data)
        staging.flush()
        for candidate in (name, f"{Path(name).stem} (DSNN {identity}).json"):
            path = folder / candidate
            try:
                try:
                    os.link(staging.name, path)
                except OSError as exc:
                    if exc.errno not in {errno.ENOTSUP, errno.EPERM, errno.ENOSYS, errno.EXDEV}:
                        raise
                    # Some network volumes disallow hard links. Exclusive create
                    # still prevents accidentally replacing a user's workflow.
                    with path.open("xb") as handle:
                        handle.write(data)
                return path
            except FileExistsError:
                if not path.is_symlink() and path.is_file() and path.read_bytes() == data:
                    return path
    raise RuntimeError(f"Both workflow copies were edited. Preserving your files in {folder}.")


def install_community(comfy: Path):
    data = (Path(__file__).parent / "workflows" / COMMUNITY).read_bytes()
    if sha256(data).hexdigest() != "253e0dbe18daca204698129e6a1dbfeca9be9999de173458999d7685a30dd7d1":
        raise RuntimeError("Krea 2 Community workflow integrity check failed.")
    return publish(comfy / "user/default/workflows", COMMUNITY, data)


def required_options(workflow):
    """Check selected filenames in the running worker, including shared model folders."""
    options = {kind: dict(fields) for kind, fields in workflow.get("required_core_input_options", {}).items()}
    if not workflow.get("verify_model_choices"):
        return options
    loaders = {
        "diffusion_models": ("UNETLoader", "unet_name"),
        "text_encoders": ("CLIPLoader", "clip_name"),
        "vae": ("VAELoader", "vae_name"),
        "loras": ("LoraLoaderModelOnly", "lora_name"),
    }
    for spec in workflow["files"]:
        _, directory, filename = spec["destination"].split("/", 2)
        kind, field = loaders[directory]
        options.setdefault(kind, {}).setdefault(field, []).append(filename)
    return options
