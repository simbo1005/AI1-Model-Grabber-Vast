import asyncio
import json
from pathlib import Path

import pytest

from launcher import app, prism


def tile():
    return next(w for w in app.load_catalog()["workflows"] if w["id"] == prism.ID)


def test_prism_resources_default_to_complete_and_use_pinned_hf_cli():
    plan = app.workflow_with_selected_resources(tile(), None)
    public = next(w for w in app.public_catalog()["workflows"] if w["id"] == prism.ID)
    assert public["title"] == "SNN Prism Studio"
    assert plan["runtime_profile"] == app.ISOLATED_PROFILE
    assert len(plan["files"]) == len(public["resources"]) == 18
    assert all(r["selected_by_default"] for r in public["resources"])
    assert len({r["id"] for r in public["resources"]}) == 18
    for item in plan["files"]:
        repo, kind, revision, filename = app.huggingface_file_reference(item["url"])
        assert kind == "model" and len(revision) == 40
        assert item["destination"].endswith("/" + Path(filename).name)
        assert item["auth"] == "none" and len(item["sha256"]) == 64
    k6 = [f for f in plan["files"] if f.get("option") == "kandinsky6"]
    assert len(k6) == 8
    for spec in k6:
        assert spec["destination"].endswith("/" + spec["url"].split("/resolve/")[1].split("/", 1)[1])
    with pytest.raises(app.HTTPException, match="complete kandinsky6"):
        app.workflow_with_selected_resources(plan, [k6[0]["destination"]])


def test_prism_nodes_cover_graphs_and_install_without_overwriting(tmp_path):
    plan = tile()
    local, sr, bond = plan["custom_nodes"]
    prism.validate_spec(local)
    prism.validate_spec(sr)
    assert len(local["required_node_types"]) == 13
    assert bond["name"] == "Bond-Node-Suite"
    requirements = set(local["required_node_types"]) | set(plan["required_core_node_types"])
    for f in (prism.ASSETS / "api").glob("*.json"):
        graph = json.loads(f.read_text())
        assert {n["class_type"] for n in graph.values()} <= requirements
    nodes = tmp_path / "custom_nodes"
    target = asyncio.run(prism.install(local, nodes, None))
    assert (target / "requirements.txt").is_file()
    assert asyncio.run(prism.install(local, nodes, None)) == target
    (target / "requirements.txt").write_text("opencv-python-headless==4.12.0.88\n")
    assert asyncio.run(prism.install(local, nodes, None)) == target
    assert (target / "requirements.txt").read_text() == "opencv-python-headless==4.14.0.94\n"
    (target / "cast.py").write_text("# local edit")
    with pytest.raises(RuntimeError, match="Preserving changed files"):
        asyncio.run(prism.install(local, nodes, None))
    assert (target / "cast.py").read_text() == "# local edit"


def test_sr_subfolder_and_graph_publication(tmp_path, monkeypatch):
    nodes, user = tmp_path / "nodes", tmp_path / "user"
    sr = tile()["custom_nodes"][1].copy()
    async def stage(spec, source, run):
        assert spec == prism.K6
        pkg = source / "comfyui"
        (pkg / "example_workflows").mkdir(parents=True)
        for f in ["__init__.py", "requirements.txt", prism.EXAMPLE]:
            (pkg / f).write_text("{}")
        (source / "unrelated.txt").touch()
        sr["sha256"] = prism.tree_hash(pkg)
    monkeypatch.setattr(prism, "stage_source", stage)
    target = asyncio.run(prism.install(sr, nodes, None))
    assert (target / "__init__.py").is_file() and not (target / "unrelated.txt").exists()
    for _ in range(2):
        prism.publish_graphs(user, nodes)
    folder = user / "default/workflows/SNN Prism"
    assert len(list(folder.glob("*.json"))) == 7
    assert len(list((user / "default/snn-prism-api").glob("*.json"))) == 6
    edited = folder / "01-Reference-to-Video.json"
    edited.write_text("custom")
    prism.publish_graphs(user, nodes)
    assert edited.read_text() == "custom"
    assert len(list(folder.glob("01-Reference-to-Video (DSNN *).json"))) == 1
