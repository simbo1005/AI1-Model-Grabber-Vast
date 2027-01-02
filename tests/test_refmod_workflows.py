"""Regression checks for the two distinct reference formats and their graph wiring."""
import json

import pytest

from launcher import app, refmod_workflows as wf


def inputs(graph, kind):
    return next(n["inputs"] for n in graph.values() if n["class_type"] == kind)


def test_refmod_nodes_are_scoped_to_native_h3_and_v2():
    workflows = app.load_catalog()["workflows"]
    packs = {w["id"]: n for w in workflows for n in w["custom_nodes"]
             if n["name"] == "ComfyUI-MiniMaxH3Mod"}
    assert packs.keys() == wf.H3.keys()
    assert packs["minimax-h3"] == packs["minimax-h3-v2"]
    pack = packs["minimax-h3"]
    assert pack["ref"] == "22ca77e247375dd47fc7340286b5f391887d3410"
    assert pack["install_requirements"]
    graphs = [wf.generate("minimax-h3"), *(wf.extract(k) for k in ("photo", "images", "video", "audio"))]
    used = {n["class_type"] for graph in graphs for n in graph.values()}
    assert {k for k in used if k.startswith("MiniMaxH3RefMod")} == set(pack["required_node_types"])
    for w in workflows:
        if w["id"] in packs:
            available = {f["destination"].split("/")[-1] for f in w["files"] if f.get("default_selected", True)}
            assert {*wf.H3[w["id"]], wf.VIDEO_VAE, wf.AUDIO_VAE} <= available
        if w["id"] == "magi-2-studio":
            assert "Video Slice" in w["required_core_node_types"]


def registry(graphs):
    # Simulate object_info with a mix of legacy and V3 model selectors.
    schemas = {}
    for graph in graphs:
        for node in graph.values():
            kind = node["class_type"]
            entry = schemas.setdefault(kind, {"input": {"required": {}}, "output": ["*"] * 3})
            for name, value in node["inputs"].items():
                spec = ["*"] if isinstance(value, list) else ["STRING"]
                if name in {"clip_name", "unet_name"}:
                    spec = [[value]]
                elif name == "vae_name":
                    spec = ["COMBO", {"options": [wf.VIDEO_VAE, wf.AUDIO_VAE]}]
                entry["input"]["required"][name] = spec
    return schemas


@pytest.mark.parametrize("profile", wf.H3)
def test_h3_publishes_to_active_user_and_respects_partial_installs(tmp_path, profile):
    user = tmp_path / "worker/user"
    generation = wf.generate(profile)
    create = [wf.extract(k) for k in ("photo", "images", "video", "audio")]
    schemas = registry([generation, *create])
    assert inputs(generation, "UNETLoader")["unet_name"] == wf.H3[profile][0]
    assert inputs(generation, "CLIPLoader")["clip_name"] == wf.H3[profile][1]
    guider = inputs(generation, "BasicGuider")
    assert generation[guider["conditioning"][0]]["class_type"] == "MiniMaxH3RefModApply"
    assert inputs(generation, "BasicScheduler")["steps"] == 20
    assert inputs(generation, "VAEDecode")["samples"] == inputs(generation, "VAEDecodeAudio")["samples"]
    assert "refs_image.ref_image_0" in inputs(create[0], "MiniMaxH3RefModExtract")
    for graph in create:
        assert inputs(graph, "MiniMaxH3RefModSave")["mods"] == ["3", 0]
        assert graph["3"]["inputs"]["save"] is False
    model_slot = schemas["UNETLoader"]["input"]["required"]["unet_name"][0]
    model = model_slot.pop()
    assert wf.install_h3(profile, user, tmp_path, schemas) == [model]
    folder = user / "default/workflows/MiniMax H3/RefMod Studio"
    assert len(list(folder.glob("*.json"))) == 4
    assert not list(folder.glob("05*"))
    assert (tmp_path / "input/h3_refmod_images").is_dir()
    assert (tmp_path / "input/h3_refmod_video").is_dir()
    assert (tmp_path / "models/refmods").is_dir()
    model_slot.append(model)
    for _ in range(2):
        assert not wf.install_h3(profile, user, tmp_path, schemas)
    assert len(list(folder.glob("*.json"))) == 5
    assert len(json.loads(next(folder.glob("05*")).read_bytes())["nodes"]) == len(generation)


@pytest.mark.parametrize("saved", [False, True])
def test_video_and_identity_reach_both_text_and_sampler(saved):
    graph = wf.motion(saved, "pytorch")
    sampler = inputs(graph, "HmAIMagi2Sampler")
    text = inputs(graph, "HmAIMagi2TextEncode")
    refs = inputs(graph, "HmAIMagi2References")
    assert graph[refs["video"][0]]["class_type"] == "Video Slice"
    assert inputs(graph, "Video Slice")["duration"] == sampler["seconds"]
    assert graph[sampler["seconds"][0]]["inputs"]["value"] == 5.0
    assert sampler["references"] == text["references"]
    assert inputs(graph, "HmAIMagi2Loader")["attention"] == "pytorch"
    assert "first_frame" not in sampler
    if saved:
        apply = graph[sampler["references"][0]]
        assert apply["class_type"] == "HmAIMagi2RefModApply"
        assert graph[apply["inputs"]["references"][0]]["inputs"] is refs
        assert graph[apply["inputs"]["refmods"][0]]["class_type"] == "HmAIMagi2RefModLoad"
        assert text["prompt"] == [sampler["references"][0], 2]
        prompt = graph[apply["inputs"]["prompt"][0]]["inputs"]["value"]
        assert "<alex>" in prompt and "video_1" in prompt
    else:
        assert graph[sampler["references"][0]]["inputs"] is refs
        assert graph[refs["images"][0]]["class_type"] == "LoadImage"
        assert "figure_1" in text["prompt"] and "video_1" in text["prompt"]


def test_motion_documents_preserve_user_edits(tmp_path):
    schemas = registry([wf.motion(False, "auto"), wf.motion(True, "auto")])
    wf.install_motion(tmp_path, schemas, "auto")
    folder = tmp_path / "default/workflows/MAGI-2 Studio"
    photo = next(folder.glob("10*"))
    assert len(list(folder.glob("*.json"))) == 2
    photo.write_text("custom")
    for _ in range(2):
        wf.install_motion(tmp_path, schemas, "auto")
    assert photo.read_text() == "custom"
    assert len(list(folder.glob("*.json"))) == 3
