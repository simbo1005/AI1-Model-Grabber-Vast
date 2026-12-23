from pathlib import Path
import asyncio
import re
import tempfile

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from launcher import app, openjutsu as oj


def pipeline():
    return next(w for w in app.load_catalog()["workflows"] if w["id"] == oj.ID)


def test_openjutsu_is_additive_and_uses_verified_model_sources():
    plan = pipeline()
    assert plan["title"] == "Openjutsu-Genjutsu Testing"
    assert plan["require_sage_attention"] and plan["update_comfyui"]
    assert re.fullmatch("[0-9a-f]{40}", plan["comfyui_ref"])
    names = {node["name"] for node in plan["custom_nodes"]}
    assert {"SolarRenderer", "ComfyUI-Steppe", "comfyui_controlnet_aux", "Bond-Node-Suite"} <= names
    for node in plan["custom_nodes"]:
        assert re.fullmatch("[0-9a-f]{40}", node["ref"])
        assert node["required_node_types"]
    assert {"BlockSparseAttention", "Ideogram46MagicPrompt", "Ideogram46Snapback"} <= set(plan["required_core_node_types"])
    files = plan["files"]
    assert len({f["destination"] for f in files}) == len(files) == 27
    for f in files:
        assert re.fullmatch(r"https://huggingface.co/[\w./-]+/resolve/[0-9a-f]{40}/[\w./-]+", f["url"])
        assert re.fullmatch("[0-9a-f]{64}", f["sha256"])
        assert f["default_selected"] is ("option" not in f)
    default = app.workflow_with_selected_resources(plan, None)
    assert not oj.selected(default)
    assert len(default["files"]) == 19
    assert {f["name"] for f in default["files"]} >= {
        "flux3_image_klein_sd_int8_convrot.safetensors", "metric_depth_vit_small_800k.pth",
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    }
    assert default["model_links"][0]["source"] in {f["destination"] for f in default["files"]}
    assert all(f["auth"] == "huggingface" for f in files if f.get("option") == "ideogram" or "flux-3-image" in f["url"])


def test_public_options_and_complete_pairs():
    public = next(w for w in app.public_catalog()["workflows"] if w["id"] == oj.ID)
    groups = {r["option"] for r in public["resources"] if r.get("option")}
    assert groups == set(oj.OPTIONS)
    for group in groups:
        rows = [r for r in public["resources"] if r.get("option") == group]
        assert all(not r["selected_by_default"] and "url" not in r and "auth" not in r for r in rows)
        ids = [r["id"] for r in rows]
        if len(ids) > 1:
            with pytest.raises(HTTPException, match="complete"):
                app.workflow_with_selected_resources(pipeline(), ids[:1])
        assert oj.selected(app.workflow_with_selected_resources(pipeline(), ids)) == {group}


def test_fastforks_installs_only_on_request(tmp_path, monkeypatch):
    nodes = tmp_path / "custom_nodes"
    nodes.mkdir()
    target = nodes / "DSNNFastForksNormals.py"
    events = []

    async def record(*args, **kwargs):
        events.append(args)
        return 0, ""

    class Job:
        node_run = staticmethod(record)
        node_python = Path("/comfy/env/bin/python")
        node_directory = nodes
        def update(self, **args):
            pass

    for name in ("build", "patch_solar", "install_requirements"):
        monkeypatch.setattr(oj, name, record)
    monkeypatch.setattr(oj, "install_graphs", lambda *args: None)
    asyncio.run(oj.prepare(Job(), {"files": []}, tmp_path))
    assert not target.exists()
    plan = {"files": [{"option": "fastforks", "destination": "weights", "size_bytes": 4}]}
    with pytest.raises(RuntimeError, match="missing selected files"):
        asyncio.run(oj.prepare(Job(), plan, tmp_path))
    (tmp_path / "weights").write_bytes(b"test")
    asyncio.run(oj.prepare(Job(), plan, tmp_path))
    assert target.exists() and "metric3d-vit-large" in target.read_text()
    assert any(event[0] == oj.ASSETS / "fastforks.txt" for event in events)
    assert (oj.ASSETS / "fastforks.txt").read_text().strip() == "fastforks-core==0.5.0"


def test_services_do_not_receive_provider_credentials(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENJUTSU_PASSWORD", raising=False)
    for key in ["HF_TOKEN", "GITHUB_TOKEN", "CIVITAI_TOKEN", "PYTHONPATH"]:
        monkeypatch.setenv(key, "private")
        assert key not in oj.environment(tmp_path)
    assert oj.template_password() == ""
    assert not (tmp_path / "password").exists()
    monkeypatch.setenv("OPENJUTSU_PASSWORD", "short")
    with pytest.raises(RuntimeError, match="12"):
        oj.template_password()
    monkeypatch.setenv("OPENJUTSU_PASSWORD", "long-enough-password")
    assert oj.template_password() == "long-enough-password"
    assert "OPENJUTSU_PASSWORD" not in oj.environment(tmp_path)


def test_one_click_is_bound_to_the_installing_browser(monkeypatch):
    monkeypatch.delenv("OPENJUTSU_PASSWORD", raising=False)
    monkeypatch.setenv("OPENJUTSU_PUBLIC_URL", "https://app.example.test/")
    services = oj.Services()
    monkeypatch.setattr(oj, "services", services)
    monkeypatch.setattr(services, "active", lambda: services.tickets is not None)

    async def accept(workflow):
        assert workflow["id"] == oj.ID
        return {"status": "running"}

    monkeypatch.setattr(app.controller, "start", accept)
    install = "/api/install/" + oj.ID
    with TestClient(app.app, base_url="https://grabber.example.test") as browser:
        other = TestClient(app.app, base_url="https://grabber.example.test")
        assert other.post(install, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert browser.post(install, json={"selected_resources": ["invalid"]}).status_code == 400
        assert not services.owner
        accepted = browser.post(install, json={})
        assert accepted.status_code == 200
        assert "HttpOnly" in accepted.headers["set-cookie"]
        assert "Secure" in accepted.headers["set-cookie"]
        assert browser.get("/api/openjutsu/open").status_code == 409
        services.tickets = tempfile.TemporaryDirectory()
        status = browser.get("/api/status")
        link = status.json()["openjutsu_url"]
        assert link == "/api/openjutsu/open"
        assert services.owner not in status.text
        assert other.get(link).status_code == 403
        assert other.post(install, json={}).status_code == 403
        launch = browser.get(link)
        assert launch.status_code == 200
        assert 'action="https://app.example.test/api/dsnn-launch"' in launch.text
        assert "no-store" in launch.headers["cache-control"]
        ticket = re.search(r'name="ticket" value="([a-f0-9]{64})"', launch.text).group(1)
        assert (Path(services.tickets.name) / ticket).is_file()
        assert ticket not in status.text and services.owner not in launch.text
        assert ticket not in browser.get(link).text
    assert services.tickets is None


def test_template_password_keeps_optional_classic_login(monkeypatch):
    monkeypatch.setenv("OPENJUTSU_PASSWORD", "a private template password")
    monkeypatch.setenv("OPENJUTSU_PUBLIC_URL", "https://app.example.test")
    services = oj.Services()
    monkeypatch.setattr(oj, "services", services)
    monkeypatch.setattr(services, "active", lambda: True)

    async def accept(workflow):
        return {"status": "running"}

    monkeypatch.setattr(app.controller, "start", accept)
    with TestClient(app.app) as browser:
        accepted = browser.post("/api/install/" + oj.ID, json={})
        assert accepted.status_code == 200 and "set-cookie" not in accepted.headers
        assert browser.get("/api/status").json()["openjutsu_url"] == "https://app.example.test"
        assert browser.get("/api/openjutsu/open").status_code == 409


def test_exports_keep_user_edits_and_optional_editor(tmp_path):
    root, comfy = tmp_path / "runtime", tmp_path / "comfy"
    source = root / "app/exports"
    source.mkdir(parents=True)
    for editor in ["flux3", "ideogram"]:
        (source / f"prepare_{editor}.api.json").write_text(editor)
    oj.install_graphs(root, comfy, set())
    folder = comfy / "user/default/workflows/Openjutsu-Genjutsu Testing"
    assert len(list(folder.iterdir())) == 1
    (folder / "prepare_flux3.api.json").write_text("user")
    oj.install_graphs(root, comfy, {"ideogram"})
    assert (folder / "prepare_flux3.api.json").read_text() == "user"
    assert (folder / "prepare_ideogram.api.json").read_text() == "ideogram"


def test_openjutsu_service_url(monkeypatch):
    monkeypatch.delenv("OPENJUTSU_PUBLIC_URL", raising=False)
    monkeypatch.setenv("RUNPOD_POD_ID", "pod")
    monkeypatch.setenv("PUBLIC_IPADDR", "192.0.2.1")
    monkeypatch.setenv("VAST_TCP_PORT_3036", "45033")
    monkeypatch.setenv("VAST_PUBLIC_SCHEME", "http")
    expected = "http://192.0.2.1:45033" if hasattr(app, "vast_public_url") else "https://pod-3036.proxy.runpod.net"
    assert app.openjutsu_public_url() == expected
    monkeypatch.setenv("OPENJUTSU_PUBLIC_URL", "https://example.test/")
    assert app.openjutsu_public_url() == "https://example.test"


def test_fastforks_adapter_batches_and_preserves_normal_channels(monkeypatch, tmp_path):
    """Use real torch math with deterministic normal vectors, without GPU weights."""
    import importlib.util
    import sys
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    fastforks = pytest.importorskip("fastforks")
    weights = tmp_path / "annotators/JUGGHM/Metric3D/metric_depth_vit_large_800k.pth"
    weights.parent.mkdir(parents=True)
    weights.touch()
    calls = []

    def infer(frames):
        assert frames.shape[1:] == (3, 10, 12) and frames.is_contiguous()
        calls.append(len(frames))
        return SimpleNamespace(normals=torch.tensor([-1., 0., 1.]).expand(len(frames), 10, 12, 3))

    def load(name, **options):
        assert name == "metric3d-vit-large"
        assert options["weights"] == weights and options["mode"] == "auto"
        return infer

    monkeypatch.setattr(fastforks, "load", load)
    mm = SimpleNamespace(get_torch_device=lambda: "cpu", free_memory=lambda *_: None,
                         soft_empty_cache=lambda: calls.append("released"),
                         throw_exception_if_processing_interrupted=lambda: None)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(model_management=mm))
    monkeypatch.setitem(sys.modules, "comfy.utils", SimpleNamespace(
        ProgressBar=lambda _: SimpleNamespace(update_absolute=lambda *_: None)))
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(models_dir=tmp_path))
    spec = importlib.util.spec_from_file_location("adapter", oj.ASSETS / "fastforks_node.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    result, = adapter.DSNNFastForksNormals().normals(torch.zeros(5, 10, 12, 3))
    assert calls == [2, 2, 1, "released"]
    torch.testing.assert_close(result, torch.tensor([254., 127., 0.]).expand_as(result) / 255)
