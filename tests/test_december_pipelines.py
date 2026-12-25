import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from launcher import app, viggle, workflow_files


def catalog():
    return {w["id"]: w for w in app.load_catalog()["workflows"]}


def test_minimax_motion_control_preserves_wan_and_matches_all_nine_upstream_weights():
    presets = catalog()
    assert {"motion-control", "motion-control-god-edition", "minimax-h3", "darkdesire-h3",
            "snn-krast", "openjutsu-genjutsu"} <= presets.keys()
    plan = app.workflow_with_selected_resources(presets["h3-motion-control"], None)
    assert plan["runtime_profile"] == app.ISOLATED_PROFILE
    assert len(plan["files"]) == 9
    assert {f["destination"]: f["sha256"][:9] for f in plan["files"]} == {
        "models/diffusion_models/viggle_remake_swap_pruned_int8_convrot.safetensors": "7ba8cf79f",
        "models/diffusion_models/redgptK2T2W6A8REDQW21_redqw21UNLOCKEDV2_fp8.safetensors": "0efb5aeb2",
        "models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": "35a88d510",
        "models/text_encoders/qwen3vl_8b_bf16.safetensors": "68bdc82bc",
        "models/vae/minimax_h3_video_vae_fp16.safetensors": "7c1f13149",
        "models/vae/minimax_h3_audio_vae_fp32.safetensors": "8e505d95d",
        "models/vae/qwen_image_2.1_vae_bf16.safetensors": "bb21f7473",
        "models/loras/lenovo_qwen21.safetensors": "7f1e95c3e",
        "models/loras/bfs_head_v1.1_qwen_2.1.safetensors": "d1d748d56",
    }
    for f in plan["files"]:
        assert f["auth"] == "none" and len(app.huggingface_file_reference(f["url"])[2]) == 40
    assert {n["name"] for n in plan["custom_nodes"]} == {
        viggle.NAME, "ComfyUI-VideoHelperSuite", "Bond-Node-Suite"}
    assert all(f["destination"].startswith("models/loras/")
               for f in presets["minimax-h3-v2"]["files"][-2:])


def test_krast_and_community_are_additive(tmp_path):
    presets = catalog()
    assert "datasets/simbo926/KrastRaw/" in presets["krast"]["files"][0]["url"]
    for key in ["krast", "h3-motion-control", "krea-2-community"]:
        w = presets[key]
        assert "libimage-exiftool-perl" in w["system_packages"]
        assert "Bond-Node-Suite" in {n["name"] for n in w["custom_nodes"]}
        assert not w.get("manager_security_level")
    path = workflow_files.install_community(tmp_path)
    graph = json.loads(path.read_text())
    assert graph["nodes"] and graph["definitions"]["subgraphs"]
    assert all(Path(f["destination"]).name in path.read_text()
               for f in presets["krea-2-community"]["files"])
    path.write_text("edited")
    second = workflow_files.install_community(tmp_path)
    assert json.loads(second.read_text()) == graph
    assert path.read_text() == "edited"


def test_viggle_verified_atomic_install(tmp_path, monkeypatch):
    node = catalog()["h3-motion-control"]["custom_nodes"][0]
    root = tmp_path / "custom_nodes"
    root.mkdir()
    calls = []

    async def download(*cmd, env, timeout):
        calls.append(cmd)
        assert cmd[:3] == ("hf", "download", "Viggle/Viggle-Remake")
        assert cmd[3:5] == tuple("comfyui/" + viggle.NAME + "/" + key for key in viggle.FILES)
        assert cmd[5:8] == ("--revision", viggle.REV, "--local-dir")
        path = Path(cmd[-1]) / "comfyui" / viggle.NAME
        path.mkdir(parents=True)
        for key in viggle.FILES:
            (path / key).write_text(key)
        return 0, ""

    def install():
        return asyncio.run(viggle.install(node, root, download, {}))

    with pytest.raises(RuntimeError, match="modified"):
        install()
    assert not list(root.iterdir())
    monkeypatch.setattr(viggle, "FILES", {k: hashlib.sha256(k.encode()).hexdigest() for k in viggle.FILES})
    assert install() == install() == root / viggle.NAME
    assert len(calls) == 2
    (root / viggle.NAME / "nodes.py").write_text("edited")
    with pytest.raises(RuntimeError, match="modified"):
        install()
    with pytest.raises(RuntimeError, match="Unreviewed"):
        viggle.validate_spec(dict(node, ref="main"))
    assert len(calls) == 2


def test_loader_checks_follow_selection_and_detect_missing_redgpt():
    plan = catalog()["h3-motion-control"]
    red = plan["files"][1]["destination"]
    plan = app.workflow_with_selected_resources(plan, [red])
    options = workflow_files.required_options(plan)
    assert options == {"UNETLoader": {"unet_name": [Path(red).name]},
                       "CLIPLoader": {"type": ["minimax", "qwen_image"]}}
    assert "unet_name" not in plan["required_core_input_options"].get("UNETLoader", {})
    checks = [{"name": "core", "required_node_types": ["UNETLoader"], "required_input_options": options}]
    registry = {"UNETLoader": {"input": {"required": {"unet_name": [[]]}}},
                "CLIPLoader": {"input": {"required": {"type": [["minimax", "qwen_image"]]}}}}
    assert Path(red).name in app.node_registration_checks(checks, registry)[0]["message"]
    registry["UNETLoader"]["input"]["required"]["unet_name"][0].append(Path(red).name)
    assert app.node_registration_checks(checks, registry)[0]["status"] == "verified"


def test_readiness_rejects_loading_page_and_checks_isolation():
    assert not app.comfy_ready(app.httpx.Response(200, text="<html>Loading</html>"))
    assert not app.comfy_ready(app.httpx.Response(200, json={"status": "ok"}))
    assert app.comfy_ready(app.httpx.Response(200, json={"system": {}, "devices": []}))
    bridge = app.httpx.Response(200, json={"supports_isolation": True})
    assert app.comfy_ready(bridge, "/dsnn/runtime") and not app.comfy_ready(bridge)


def test_managed_model_link_allows_core_upgrade_but_preserves_user_changes(tmp_path):
    from launcher.runtime_profiles import RuntimeController, CORE_REF

    runtime = RuntimeController(tmp_path / "main", tmp_path / "env", "http://localhost")
    runtime.core.mkdir(parents=True)
    shared = runtime.root / "models"
    shared.mkdir(parents=True)
    (runtime.core / "models").symlink_to(shared, target_is_directory=True)
    commands = []
    change = None

    async def checked(*args):
        commands.append(args[3:])
        if "status" in args:
            assert args[-1] == ":(exclude)models"
            return " M nodes.py" if change == "tracked" else ""
        if "diff" in args and change == ("staged" if "--cached" in args else "upstream"):
            return "models/vae/placeholder"
        return ""

    asyncio.run(runtime._upgrade_core(checked))
    assert commands[-1] == ("checkout", "--detach", CORE_REF)
    for change in ("tracked", "staged", "upstream"):
        commands.clear()
        with pytest.raises(RuntimeError):
            asyncio.run(runtime._upgrade_core(checked))
        assert not any(c[0] == "checkout" for c in commands)
    (runtime.core / "models").unlink()
    (runtime.core / "models").symlink_to(tmp_path / "other", target_is_directory=True)
    with pytest.raises(RuntimeError, match="points elsewhere"):
        asyncio.run(runtime._upgrade_core(checked))


def test_network_volume_without_hardlinks(tmp_path, monkeypatch):
    import errno

    def unavailable(*args):
        raise OSError(errno.ENOTSUP, "No hardlinks")

    monkeypatch.setattr(workflow_files.os, "link", unavailable)
    original = tmp_path / "workflow.json"
    original.write_bytes(b"edited")
    copy = workflow_files.publish(tmp_path, original.name, b"new")
    assert original.read_bytes() == b"edited"
    assert copy.read_bytes() == b"new"
    assert workflow_files.publish(tmp_path, original.name, b"new") == copy
