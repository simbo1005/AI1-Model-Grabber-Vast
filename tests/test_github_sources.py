"""Regression coverage for the two interrupted Git transfers in OpenJutsu."""
import asyncio
import hashlib
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from launcher import github_sources as sources, node_setup


@pytest.mark.parametrize("failure", ["early EOF", "unverified archive"])
def test_failed_archive_uses_exact_revision_without_partial_clone(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(sources.mirrors, "enabled", lambda: False)
    commands = []
    app = tmp_path / "app"

    async def run(*cmd):
        commands.append(cmd)
        if cmd[0] == "curl":
            Path(cmd[-2]).write_bytes(b"partial or changed archive")
            return (1, failure) if failure == "early EOF" else (0, "")
        assert cmd[:5] == ("git", "-C", app, "-c", "http.version=HTTP/1.1")
        return 0, ""

    asyncio.run(sources.stage_source(sources.OPENJUTSU, app, run))
    download, init, fetch, checkout = commands
    assert "--http1.1" in download and "--retry-all-errors" in download
    assert "init" in init
    assert "--depth=1" in fetch and "--filter=blob:none" not in fetch
    assert fetch[-2:] == ("https://github.com/D3voz/openjutsu.git", sources.OPENJUTSU.revision)
    assert checkout[-3:] == ("checkout", "--detach", sources.OPENJUTSU.revision)


def test_failed_fetch_does_not_checkout_head(tmp_path, monkeypatch):
    monkeypatch.setattr(sources.mirrors, "enabled", lambda: False)

    async def run(*cmd):
        if cmd[0] == "curl":
            raise FileNotFoundError("curl")
        if "init" in cmd:
            return 0, ""
        assert "fetch" in cmd
        return 128, "fatal: early EOF"

    with pytest.raises(RuntimeError, match="facebookresearch/sam2.*early EOF"):
        asyncio.run(sources.stage_source(sources.SAM2, tmp_path / "sam2", run))


def test_impact_pack_uses_verified_local_sam2_with_original_constraints(tmp_path, monkeypatch):
    monkeypatch.setattr(sources.mirrors, "enabled", lambda: True)
    monkeypatch.setenv("DSNN_GITHUB_MIRROR", "https://mirror.example.com")
    archive = b"test archive"
    monkeypatch.setattr(sources, "SAM2", sources.SAM2._replace(
        archive_sha256=hashlib.sha256(archive).hexdigest()))
    monkeypatch.setattr(node_setup, "SAM2", sources.SAM2)
    req = tmp_path / "ComfyUI-Impact-Pack" / "requirements.txt"
    req.parent.mkdir()
    original = "numpy\ngit+https://github.com/facebookresearch/sam2\nmatplotlib\n"
    req.write_text(original)
    sources_used = []

    async def run(*cmd):
        if cmd[0] == "curl":
            assert cmd[-1] == ("https://mirror.example.com/https://codeload.github.com/"
                               "facebookresearch/sam2/tar.gz/" + sources.SAM2.revision)
            Path(cmd[-2]).write_bytes(archive)
        elif cmd[0] == "tar":
            assert Path(cmd[2]).read_bytes() == archive
            (cmd[-1] / "setup.py").touch()
        elif "freeze" in cmd:
            return 0, "torch==2.10.0+cu128\nnumpy==2.3.0\n"
        else:
            assert "install" in cmd
            assert "torch==2.10.0+cu128" in cmd[cmd.index("--constraint") + 1].read_text()
            lines = cmd[cmd.index("-r") + 1].read_text().splitlines()
            assert lines[::2] == ["numpy", "matplotlib"]
            parsed = urlsplit(lines[1])
            assert parsed.scheme == "file"
            local = Path(unquote(parsed.path))
            assert (local / "setup.py").is_file()
            sources_used.append(local)
        return 0, ""

    result = asyncio.run(node_setup.install_requirements(req, Path("python"), run, lambda _: False))
    assert result[0] == 0 and req.read_text() == original
    assert len(sources_used) == 1 and not sources_used[0].exists()
