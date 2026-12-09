"""Backport Comfy Kitchen PR 377 for RelayVSR on the affected eager backend."""
from importlib.metadata import distribution
from pathlib import Path
import os
import stat
import tempfile


def fix_window_cache():
    package = distribution("comfy-kitchen")
    if package.version not in {"0.2.41", "0.2.42"}:
        return

    path = Path(package.locate_file("comfy_kitchen/backends/eager/na.py"))
    original = path.read_bytes()
    signature = b"    def axis(q0, q1, size, window):\n"
    old = signature + b"        key = (q0, size, window)\n"
    fixed = signature + b"        key = (q0, q1, size, window)\n"
    if original.count(fixed) == 1 and old not in original:
        return
    if original.count(old) != 1 or fixed in original:
        raise RuntimeError(f"Unrecognized window_attention source in {path}; file preserved.")

    corrected = original.replace(old, fixed)
    fd, filename = tempfile.mkstemp(dir=path.parent, prefix=".dsnn-relay-")
    temporary = Path(filename)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(corrected)
            os.fchmod(handle.fileno(), stat.S_IMODE(path.stat().st_mode))
        current = path.read_bytes()
        if current == corrected:
            return
        if current != original:
            raise RuntimeError(f"{path} changed during RelayVSR setup; rerun setup.")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"DSNN: applied the RelayVSR window attention fix to comfy-kitchen {package.version}.")


fix_window_cache()
