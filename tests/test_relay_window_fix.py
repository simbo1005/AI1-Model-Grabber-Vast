import asyncio
import hashlib
import importlib.metadata
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from launcher import app
from launcher import attention_setup
from launcher.attention_setup import install_relay_guard


ORIGINAL = (
    "def window_attention():\n"
    "    def axis(q0, q1, size, window):\n"
    "        key = (q0, size, window)\n"
    "        return key\n"
)
CORRECTED = ORIGINAL.replace("key = (q0, size", "key = (q0, q1, size")


def test_install_updates_known_decoder_and_preserves_local_edits(tmp_path, monkeypatch):
    root = tmp_path / "custom_nodes"
    install_relay_guard(root)
    path = root / "DSNN_RelayVSR_Photo" / "decoder.py"
    current = path.read_bytes()
    previous = b"# known release\n"
    monkeypatch.setitem(attention_setup._PREVIOUS_GUARDS, ("DSNN_RelayVSR_Photo", "decoder.py"),
                        {hashlib.sha256(previous).hexdigest()})
    path.write_bytes(previous)
    install_relay_guard(root)
    assert path.read_bytes() == current
    path.write_text("# local edit")
    with pytest.raises(RuntimeError, match="preserving"):
        install_relay_guard(root)
    assert path.read_text() == "# local edit"


@pytest.mark.parametrize("version", ["0.2.41", "0.2.42"])
def test_setup_and_restart_repair_reinstalled_dependency(tmp_path, monkeypatch, version):
    script = install_relay_guard(tmp_path / "custom_nodes")
    assert (script.parent / "__init__.py").is_file()
    photo = script.parent.parent / "DSNN_RelayVSR_Photo"
    assert (photo / "decoder.py").read_bytes() == (
        Path(app.__file__).with_name("relay_photo_decode.py").read_bytes()
    )
    assert "register()" in (photo / "__init__.py").read_text()
    target = tmp_path / "comfy_kitchen/backends/eager/na.py"
    target.parent.mkdir(parents=True)
    package = SimpleNamespace(version=version, locate_file=tmp_path.joinpath)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: package)
    for _ in range(2):
        target.write_text(ORIGINAL)
        target.chmod(0o640)
        runpy.run_path(str(script))
        assert target.read_text() == CORRECTED
        assert target.stat().st_mode & 0o777 == 0o640
        previous = target.stat()
        runpy.run_path(str(script))
        assert target.stat().st_ino == previous.st_ino
        assert target.stat().st_mtime_ns == previous.st_mtime_ns


def test_preserves_new_releases_and_unknown_source(tmp_path, monkeypatch):
    script = install_relay_guard(tmp_path / "custom_nodes")
    package = SimpleNamespace(version="0.2.43", locate_file=tmp_path.joinpath)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: package)
    runpy.run_path(str(script))  # Must not even need access to that release's source.
    target = tmp_path / "comfy_kitchen/backends/eager/na.py"
    target.parent.mkdir(parents=True)
    target.write_text("# local changes")
    package.version = "0.2.41"
    with pytest.raises(RuntimeError, match="Unrecognized"):
        runpy.run_path(str(script))
    assert target.read_text() == "# local changes"


@pytest.mark.parametrize("name", ["ComfyUI_LC_MaskMaker_nodes", "Other"])
def test_workflow_runs_relay_check_in_comfy_python_after_node_install(tmp_path, monkeypatch, name):
    controller = app.JobController()
    monkeypatch.setattr(app, "CUSTOM_NODES_DIR", tmp_path / "custom_nodes")
    monkeypatch.setattr(app, "COMFYUI_VENV", tmp_path / "venv")
    monkeypatch.setattr(app.runtime_controller, "deactivate", AsyncMock())
    monkeypatch.setattr(controller, "_wait_for_comfyui", AsyncMock())
    installed = AsyncMock()
    monkeypatch.setattr(controller, "_install_custom_nodes", installed)

    async def run(python, script):
        installed.assert_awaited_once()
        assert python == tmp_path / "venv/bin/python"
        assert script.is_file()
        return 0, ""

    checked = AsyncMock(side_effect=run)
    monkeypatch.setattr(controller, "_run_process", checked)
    asyncio.run(controller._install_workflow({"custom_nodes": [{"name": name}]}))
    assert checked.await_count == int(name == "ComfyUI_LC_MaskMaker_nodes")
