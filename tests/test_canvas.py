"""Verify the document ComfyUI reads, including the pin-to-pin routing."""
import json

import pytest

from launcher.openjutsu.canvas import canvas, install_graphs

SCHEMA = {
    "LoadImage": {"input": {"required": {"image": [["x.png"]]}}, "output": ["IMAGE", "MASK"]},
    "Frames": {
        "input_order": {"required": ["seed", "steps", "samples", "label"]},
        "input": {
            "required": {
                "steps": ["INT", {"default": 20}],
                "samples": ["IMAGE"],
                "seed": ["INT", {"default": 0}],
                "label": ["STRING"],
            },
            "optional": {"mask": ["MASK"], "enabled": ["BOOLEAN", {"default": True}]},
        },
        "output": ["IMAGE", "INT"],
        "output_name": ["frames", "count"],
    },
    "Multi": {
        "input": {"required": {"images": ["COMFY_AUTOGROW_V3", {"template": {
            "input": {"required": {"image": ["IMAGE"]}}, "prefix": "image", "min": 1, "max": 8
        }}]}},
        "output": ["IMAGE"],
    },
    "VHS_VideoCombine": {"input": {"required": {"images": ["IMAGE"], "format": [["video/h264-mp4"]]}},
                         "output": ["VHS_FILENAMES"]},
}
GRAPH = {
    "90": {"class_type": "Multi", "inputs": {"images.image1": ["5", 0], "images.image0": ["2", 0]}},
    "5": {"class_type": "Frames", "_meta": {"title": "Timing"}, "inputs": {
        "steps": ["3", 1], "seed": 0, "samples": ["3", 0], "mask": ["2", 1], "label": "a", "enabled": False,
    }},
    "3": {"class_type": "Frames", "inputs": {"samples": ["2", 0], "steps": 4, "seed": 7, "label": "b"}},
    "2": {"class_type": "LoadImage", "inputs": {"image": "input.png"}},
    "91": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["90", 0], "format": "video/h264-mp4", "crf": 18}},
}


def test_canvas_preserves_widget_order_and_links():
    result = canvas(GRAPH, SCHEMA)
    assert result["version"] == 0.4 and result["last_node_id"] == 91
    nodes = {node["id"]: node for node in result["nodes"]}
    assert nodes[3]["widgets_values"] == [7, "fixed", 4, "b", True]
    assert nodes[5]["widgets_values"] == [0, "fixed", 20, "a", False]
    assert nodes[5]["title"] == "Timing"
    assert nodes[5]["inputs"][0]["widget"] == {"name": "steps"}
    assert nodes[91]["widgets_values"]["crf"] == 18
    restored = {}
    for link, source, output, target, slot, kind in result["links"]:
        assert nodes[source]["pos"][0] < nodes[target]["pos"][0]
        assert link in nodes[source]["outputs"][output]["links"]
        port = nodes[target]["inputs"][slot]
        assert port["link"] == link and port["type"] == kind
        restored[str(target), port["name"]] = [str(source), output]
    assert restored == {(key, name): value for key, node in GRAPH.items()
                        for name, value in node["inputs"].items() if isinstance(value, list)}


def test_invalid_edge_or_missing_node_is_actionable():
    with pytest.raises(ValueError, match="Frames"):
        canvas(GRAPH, {**SCHEMA, "Frames": {"input": {}, "output": []}})
    with pytest.raises(ValueError, match="LoadImage"):
        canvas(GRAPH, {k: v for k, v in SCHEMA.items() if k != "LoadImage"})


def test_exports_keep_user_edits_and_optional_editor(tmp_path):
    root, comfy = tmp_path / "runtime", tmp_path / "comfy"
    source = root / "app/exports"
    source.mkdir(parents=True)
    data = json.dumps(GRAPH)
    for editor in ["flux3", "ideogram"]:
        (source / f"prepare_{editor}.api.json").write_text(data)
    folder = comfy / "user/default/workflows/Openjutsu-Genjutsu Testing"
    folder.mkdir(parents=True)
    api = folder / "prepare_flux3.api.json"
    api.write_text(data)
    install_graphs(root, comfy, set(), SCHEMA)
    assert not api.exists() and len(list(folder.iterdir())) == 1
    assert (source / api.name).read_text() == data
    flux = folder / "prepare_flux3.json"
    assert json.loads(flux.read_text()) == canvas(GRAPH, SCHEMA)
    flux.write_text("user canvas")
    api.write_text("user API")
    for _ in range(2):
        install_graphs(root, comfy, {"ideogram"}, SCHEMA)
    assert flux.read_text() == "user canvas" and api.read_text() == "user API"
    assert len(list(folder.glob("prepare_flux3 (DSNN *.json"))) == 1
    assert json.loads((folder / "prepare_ideogram.json").read_text())["links"]
