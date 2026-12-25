"""Install only the two reviewed Viggle Python files, never the full weights repository."""
import hashlib
from pathlib import Path
import tempfile

NAME = "ComfyUI-Viggle-Remake"
REPO = "Viggle/Viggle-Remake"
REV = "7e5be143702dd53b9154482de673b8519ed2d4d6"
FILES = {
    "__init__.py": "4c0f96b0f0006df5a559d09d44b8d521a32d7992383223310b5ba2a3f88e3e42",
    "nodes.py": "13de28936065112503bc30abefefb356bfb3d51709a51ce28993e8b42001645c",
}


def validate_spec(node):
    if (node.get("name"), node.get("repo"), node.get("ref"), node.get("install_requirements")) != (
        NAME, "https://huggingface.co/" + REPO, REV, False
    ):
        raise RuntimeError("Unreviewed Viggle Remake source.")


def verify(folder):
    for name, digest in FILES.items():
        path = folder / name
        if (path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            raise RuntimeError(f"Viggle Remake {name} is missing or modified. Preserving local files.")


async def install(node, root: Path, run, env):
    validate_spec(node)
    target = root / NAME
    if target.is_symlink():
        raise RuntimeError("Preserving symlinked Viggle Remake installation.")
    if target.exists():
        verify(target)
        return target
    # Stage outside the scanned node folder. Publish the entire package atomically.
    prefix = "comfyui/" + NAME
    with tempfile.TemporaryDirectory(dir=root.parent, prefix=".dsnn-viggle-") as directory:
        code, _ = await run("hf", "download", REPO, *(prefix + "/" + f for f in FILES),
                            "--revision", REV, "--local-dir", directory, env=env, timeout=180)
        if code:
            raise RuntimeError("Hugging Face CLI could not fetch the pinned Viggle Remake nodes.")
        source = Path(directory) / prefix
        if source.is_symlink() or not source.is_dir() or {p.name for p in source.iterdir()} != set(FILES):
            raise RuntimeError("Unexpected Viggle Remake package contents.")
        verify(source)
        source.rename(target)
    return target
