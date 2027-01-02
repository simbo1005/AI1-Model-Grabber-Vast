"""Exercise the MAGI-2 tile without pulling weights or allocating a GPU."""
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from launcher import app, magi2, magi2_graphs as graphs, magi2_refmods as refs, runtime_profiles as rt


def tile(catalog=None):
    return next(w for w in (catalog or app.load_catalog())["workflows"] if w["id"] == magi2.ID)


def controller(tmp_path):
    feature = tmp_path / "bridge.py"
    feature.touch()
    return rt.RuntimeController(tmp_path / "ComfyUI", tmp_path / "main", "http://native", feature=feature)


def test_separate_tile_and_atomic_downloads():
    catalog = app.load_catalog()
    workflow = tile(catalog)
    resources = tile(app.public_catalog())["resources"]
    assert workflow["runtime_profile"] == rt.MAGI_PROFILE
    assert {node["name"] for node in workflow["custom_nodes"]} == {magi2.NODE, refs.NODE, "Bond-Node-Suite"}
    refmods = next(n for n in workflow["custom_nodes"] if n["name"] == refs.NODE)
    assert refmods["repo"] == "https://github.com/Hearmeman24/MAGI-2-RefMods.git"
    assert re.fullmatch(r"[a-f0-9]{40}", refmods["ref"])
    assert set(refmods["required_node_types"]) == {
        "HmAIMagi2RefMod" + suffix for suffix in ("Folder", "Create", "Load", "Apply", "Inspect")
    }
    for other in catalog["workflows"]:
        if other["id"] != magi2.ID:
            assert other.get("runtime_profile") != rt.MAGI_PROFILE
            assert magi2.PREFIX not in json.dumps(other)
            assert magi2.NODE not in json.dumps(other)
            assert refs.NODE not in json.dumps(other)
    assert len(resources) == 5 and all(r["selected_by_default"] for r in resources)
    assert sum(r["size_bytes"] for r in resources) == 304_278_440_767
    files = app.workflow_with_selected_resources(workflow, None)["files"]
    assert len({f["destination"] for f in files}) == len(files) == 68
    for f in files:
        assert re.fullmatch("[a-f0-9]{64}", f["sha256"])
        assert f["size_bytes"] > 0
        repo, kind, revision, filename = app.huggingface_file_reference(f["url"])
        assert kind == "model" and re.fullmatch("[a-f0-9]{40}", revision)
    selected = [r["id"] for r in resources if r["id"] != magi2.WAN]
    text = app.workflow_with_selected_resources(workflow, selected)
    assert len(text["files"]) == 67 and not text["references"] and not text["reuse"]
    assert refs.NODE not in {n["name"] for n in text["custom_nodes"]}
    model = magi2.plan(workflow, [magi2.PREFIX + "MAGI-2-INT4-ConvRot"])
    assert len([f for f in model["files"] if "-of-00041." in f["destination"]]) == 41
    with pytest.raises(HTTPException):
        magi2.plan(workflow, [files[0]["destination"]])


def test_space_and_reuse_are_checked_before_transfer(monkeypatch, tmp_path):
    monkeypatch.setattr(magi2.shutil, "disk_usage", lambda _: SimpleNamespace(free=330_000_000_000))
    monkeypatch.setattr(magi2, "disk_rate", lambda _: pytest.fail("benchmark ran too early"))
    folder = tmp_path / "runtime"
    with pytest.raises(RuntimeError, match="336.3 GB"):
        magi2.preflight(magi2.plan(tile(), None), tmp_path.joinpath, folder)
    with pytest.raises(RuntimeError, match="Select the missing"):
        magi2.preflight(magi2.plan(tile(), []), tmp_path.joinpath, folder)
    fake = {"files": [{"destination": magi2.WAN, "size_bytes": 310_000_000_000}]}
    monkeypatch.setattr(magi2, "disk_rate", lambda _: 6700)
    # A verified runtime needs a smaller reserve on subsequent installs.
    folder.mkdir()
    (folder / "ready.json").write_text("{}")
    assert magi2.preflight(fake, tmp_path.joinpath, folder) == 6700


def test_switch_protects_active_jobs_and_preserves_old_bridge(tmp_path):
    c = controller(tmp_path)
    bridge = runpy.run_path(str(Path(__file__).parents[1] / "docker/runtime/bridge.py"))
    original = c.venv, c.nodes, c.pidfile
    c._mark(rt.PROFILE, False)
    c.idle = AsyncMock(side_effect=RuntimeError("busy queue"))
    c.stop = AsyncMock()
    with pytest.raises(RuntimeError, match="busy queue"):
        asyncio.run(c.select_profile(rt.MAGI_PROFILE))
    c.stop.assert_not_awaited()
    assert c.selection() == {"active": rt.PROFILE, "busy": False}
    c.idle = AsyncMock()
    asyncio.run(c.select_profile(rt.MAGI_PROFILE))
    c.stop.assert_awaited_once()
    assert all(a != b for a, b in zip(original, (c.venv, c.nodes, c.pidfile)))
    assert c.versions["torch"] == "2.11.0+cu130"
    c._mark(rt.MAGI_PROFILE, False)
    assert bridge["state"](c.root) == {"active": bridge["PROFILE"], "busy": False}
    restored = controller(tmp_path)
    assert restored.active() and restored.profile == rt.MAGI_PROFILE and restored.venv == c.venv
    restored.idle, restored.stop = AsyncMock(), AsyncMock()
    asyncio.run(restored.select_profile(rt.PROFILE))
    assert restored.versions["torch"] == "2.10.0+cu130"
    assert (restored.venv, restored.nodes, restored.pidfile) == original
    assert bridge["state"](c.root) == {"active": None, "busy": False}


@pytest.mark.parametrize("kernel_ok", [True, False])
def test_sage_check_and_fallback(tmp_path, kernel_ok):
    c = controller(tmp_path)
    asyncio.run(c.select_profile(rt.MAGI_PROFILE))
    script = c.nodes / magi2.NODE / "hmai/attention.py"
    script.parent.mkdir(parents=True)
    script.touch()
    calls = []

    async def run(*args):
        calls.append(args)
        if magi2.PROBE in args:
            return 0, 'MAGI_GPU={"vram_gib":32, "ram_gib":125}'
        if "pip" in args:
            assert "--no-deps" in args and "#sha256=" in args[-1]
            return 0, ""
        assert magi2.SAGE_TEST in args and args[-1] == script
        return (0, "MAGI_SAGE_OK") if kernel_ok and len(calls) == 4 else (1, "failed")

    warnings = []
    job = SimpleNamespace(node_run=run, node_python=c.python, update=lambda **kw: None,
                          check_cancelled=lambda: None, add_warning=warnings.append)
    asyncio.run(magi2.check_runtime(job, c))
    assert len(calls) == 4
    assert (c.report["versions"]["magi_attention"] == "PyTorch") == (not kernel_ok)
    assert bool(warnings) == (not kernel_ok)


def test_graphs_and_preservation(tmp_path):
    graphs.install(tmp_path, False, "pytorch")
    folder = tmp_path / "default/workflows/MAGI-2 Studio"
    text, = folder.glob("*.json")
    assert text.name.startswith("05 Text")
    assert "Wan2.2_VAE" not in text.read_text()
    assert "pytorch" in text.read_text()
    graphs.install(tmp_path, True, "pytorch")
    assert len(list(folder.glob("*.json"))) == len(graphs.PRESETS) == 9
    for name, (mode, w, h, fps) in graphs.PRESETS.items():
        doc = json.loads((folder / f"{name}.json").read_text())
        nodes = {n["id"]: n for n in doc["nodes"]}
        edges = set()
        for link, source, slot, dest, inp, typ in doc["links"]:
            out = nodes[source]["outputs"][slot]
            port = nodes[dest]["inputs"][inp]
            assert link in out["links"] and port["link"] == link
            assert port["type"] == typ == out["type"]
            edges.add((nodes[source]["type"], nodes[dest]["type"], port["name"]))
        sampler = next(n for n in nodes.values() if n["type"] == "HmAIMagi2Sampler")
        assert sampler["widgets_values"][:5] == [w, h, 5, fps, 16]
        for key in ("images", "audio", "fps"):
            assert ("HmAIMagi2Decode", "CreateVideo", key) in edges
        if mode == "first":
            assert ("HmAIMagi2FirstFrame", "HmAIMagi2Sampler", "first_frame") in edges
        elif mode != "text":
            for dest in ("HmAIMagi2TextEncode", "HmAIMagi2Sampler"):
                assert ("HmAIMagi2References", dest, "references") in edges
    text.write_text("my edits")
    graphs.install(tmp_path, True, "pytorch")
    assert text.read_text() == "my edits" and len(list(folder.glob("05*.json"))) == 2


def refmod_examples(runtime, monkeypatch):
    """Minimal copies of the pinned graph slots used by the installer."""
    folder = runtime.nodes / refs.NODE / "example_workflows"
    folder.mkdir(parents=True, exist_ok=True)
    create = {
        "nodes": [
            {"id": 1, "type": "HmAIMagi2RefModFolder"},
            {"id": 2, "type": "HmAIMagi2RefModCreate",
             "inputs": [{"link": None} for _ in range(4)] + [{"link": 1}]},
            {"id": 6, "type": "Note"},
        ],
        "links": [[1, 1, 0, 2, 4, "HMAI_MAGI2_PICTURES"]],
    }
    prompt = {"nodes": [{"type": "HmAIMagi2Loader", "widgets_values": ["model", True, -1, -1, "auto"]}]}
    for name, doc in ((refs.CREATE, create), (refs.PROMPT, prompt)):
        raw = json.dumps(doc).encode()
        (folder / name).write_bytes(raw)
        monkeypatch.setitem(refs.CHECKSUMS, name, sha256(raw).hexdigest())
    return folder


def test_refmods_publish_and_preserve(tmp_path, monkeypatch):
    runtime = controller(tmp_path)
    asyncio.run(runtime.select_profile(rt.MAGI_PROFILE))
    source = refmod_examples(runtime, monkeypatch)
    refs.install(runtime, "auto")
    target = runtime.folder / "user/default/workflows/MAGI-2 Studio/RefMods"
    assert (runtime.root / "input/refmod_images").is_dir()
    character = runtime.root / "models/magi2_refmods/people/test.safetensors"
    character.write_bytes(b"saved character")
    for name in (refs.CREATE, refs.PROMPT):
        assert (target / name).read_bytes() == (source / name).read_bytes()
    upload = json.loads((target / refs.UPLOAD).read_bytes())
    photo, create, note = upload["nodes"]
    assert photo["type"] == "LoadImage"
    assert photo["outputs"][0]["links"] == [1]
    assert upload["links"][0] == [1, 1, 0, 2, 0, "IMAGE"]
    assert [i["link"] for i in create["inputs"]] == [1, None, None, None, None]
    (target / refs.CREATE).write_text("my edits")
    refs.install(runtime, "auto")
    refs.install(runtime, "auto")
    assert (target / refs.CREATE).read_text() == "my edits"
    assert len(list(target.glob("*.json"))) == 4
    assert character.read_bytes() == b"saved character"


def test_refmods_attention_fallback_and_integrity(tmp_path, monkeypatch):
    runtime = controller(tmp_path)
    asyncio.run(runtime.select_profile(rt.MAGI_PROFILE))
    source = refmod_examples(runtime, monkeypatch)
    refs.install(runtime, "pytorch")
    target = runtime.folder / "user/default/workflows/MAGI-2 Studio/RefMods"
    assert json.loads((target / refs.PROMPT).read_bytes())["nodes"][0]["widgets_values"][4] == "pytorch"
    assert json.loads((source / refs.PROMPT).read_bytes())["nodes"][0]["widgets_values"][4] == "auto"
    (source / refs.CREATE).write_text("unexpected source revision")
    with pytest.raises(RuntimeError, match="modified RefMods"):
        refs.install(runtime, "auto")


@pytest.mark.parametrize("failure", ["node", "example", "model", None])
def test_install_sequence(monkeypatch, tmp_path, failure):
    runtime = controller(tmp_path)
    monkeypatch.setattr(app, "runtime_controller", runtime)
    monkeypatch.setattr(app, "COMFYUI_DIR", runtime.root)
    job = app.JobController()
    steps = []

    async def install_node(spec):
        assert job.node_directory == runtime.nodes and job.node_python == runtime.python
        steps.append(spec["name"])
        if spec["name"] == refs.NODE and failure != "example":
            refmod_examples(runtime, monkeypatch)
        if failure == "node" and spec["name"] == magi2.NODE:
            raise RuntimeError("no requirements")

    async def download(client, spec, index, *rest):
        steps.append("download")
        if failure == "model" and index == 0:
            raise RuntimeError("missing shard")
        return spec["size_bytes"]

    async def verify(checks):
        assert {n["name"] for n in checks} == {magi2.NODE, refs.NODE, "Bond-Node-Suite", "ComfyUI core"}
        steps.append("verify")
        return {}

    monkeypatch.setattr(magi2, "preflight", lambda *args: 6000)
    monkeypatch.setattr(magi2, "check_runtime", AsyncMock(side_effect=lambda *a: steps.append("probe")))
    monkeypatch.setattr(runtime, "prepare", AsyncMock())
    monkeypatch.setattr(runtime, "activate", AsyncMock(side_effect=lambda: steps.append("activate")))
    monkeypatch.setattr(job, "_wait_for_comfyui", AsyncMock())
    monkeypatch.setattr(job, "_ensure_system_packages", AsyncMock())
    monkeypatch.setattr(job, "_install_custom_node", install_node)
    monkeypatch.setattr(job, "_download_file", download)
    def motion(user, registry, attention):
        assert user == runtime.folder / "user" and registry == {} and attention == "auto"
        steps.append("motion")

    monkeypatch.setattr(app.refmod_workflows, "install_motion", motion)
    monkeypatch.setattr(job, "_verify_custom_nodes", verify)
    asyncio.run(job._run(magi2.plan(tile(), None)))
    assert steps[:3] == [magi2.NODE, refs.NODE, "Bond-Node-Suite"]
    docs = list((runtime.folder / "user").rglob("*.json"))
    if failure:
        assert job.state.status == "error" and not docs
        assert "activate" not in steps
        if failure in {"node", "example"}:
            assert "download" not in steps
    else:
        assert job.state.status == "complete", job.state.error
        assert len(docs) == 12 and steps[3:] == ["probe"] + ["download"] * 68 + ["activate", "verify", "motion"]
