"""Convert OpenJutsu's flat API prompts into editable LiteGraph 0.4 canvases."""
from __future__ import annotations

from collections import defaultdict
from graphlib import TopologicalSorter
import json
from pathlib import Path

from launcher.workflow_files import publish

WIDGETS = {"COMBO", "INT", "FLOAT", "STRING", "BOOLEAN", "COMFY_DYNAMICCOMBO_V3"}


def _inputs(schema, values):
    """Use the server's declared order, including unconnected optional sockets."""
    specs = {}
    for group in ("required", "optional"):
        fields = schema["input"].get(group, {})
        order = schema.get("input_order", {}).get(group, []) or []
        for name in dict.fromkeys([*order, *fields]):
            if name not in fields:
                continue
            spec = fields[name]
            if spec[0] == "COMFY_AUTOGROW_V3":
                # V3 reference images, video, audio and math use dotted port names.
                template = spec[1]["template"]
                prototype = next(s for g in template["input"].values() for s in g.values())
                keys = [k for k in values if k.startswith(name + ".")]
                if "names" in template:
                    names = template["names"]
                else:
                    names = [template["prefix"] + str(i) for i in range(template["max"])]
                ports = [name + "." + suffix for suffix in names]
                count = max([template.get("min", 0), *(ports.index(k) + 1 for k in keys if k in ports)])
                for key in ports[:count]:
                    specs[key] = prototype
                continue
            specs[name] = spec
    # VHS format-specific controls and extension-provided inputs are not
    # necessarily in /object_info. Keep their exact names and literal values.
    for name in values:
        specs.setdefault(name, ["*"])
    return specs


def _type(kind):
    if isinstance(kind, list) or kind == "COMFY_DYNAMICCOMBO_V3":
        return "COMBO"
    if kind in {"COMFY_MATCHTYPE_V3", "COMFY_MULTITYPED_V3"}:
        return "*"
    return kind


def _default(kind, options):
    if "default" in options:
        return options["default"]
    choices = kind if isinstance(kind, list) else options.get("options")
    if choices:
        first = choices[0]
        return first.get("key", "") if isinstance(first, dict) else first
    return {"BOOLEAN": False, "INT": 0, "FLOAT": 0.0}.get(_type(kind), "")


def _node(key, item, schema, order):
    kind, values = item["class_type"], item["inputs"]
    sockets, widgets, named = [], [], {}
    for name, spec in _inputs(schema, values).items():
        raw = spec[0]
        options = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        typ = _type(raw)
        value = values.get(name)
        linked = isinstance(value, list)
        widget = not options.get("forceInput") and (typ in WIDGETS or (name in values and not linked))
        if not widget or linked:
            slot = {"name": name, "type": typ, "link": None}
            if widget:
                slot["widget"] = {"name": name}
            sockets.append(slot)
        if widget:
            literal = _default(raw, options) if linked or name not in values else value
            named[name] = literal
            widgets.append(literal)
            if typ == "INT" and options.get("control_after_generate", name in {"seed", "noise_seed"}):
                # The API always supplies an explicit seed, including zero.
                named["control_after_generate"] = "fixed"
                widgets.append("fixed")
    outputs = []
    labels = schema.get("output_name") or []
    for index, raw in enumerate(schema.get("output", [])):
        typ = _type(raw)
        outputs.append({"name": labels[index] if index < len(labels) else typ,
                        "type": typ, "slot_index": index, "links": []})
    height = 88 + 24 * max(len(sockets), len(outputs)) + 30 * len(widgets)
    if any(isinstance(v, str) and len(v) > 65 for v in named.values()):
        height += 160
    if kind in {"LoadImage", "SaveImage", "PreviewImage", "VHS_LoadVideo", "VHS_VideoCombine"}:
        height += 300
    node = {"id": int(key), "type": kind, "size": [390, height], "flags": {},
            "order": order, "mode": 0, "inputs": sockets, "outputs": outputs,
            "properties": {"Node name for S&R": kind},
            # VideoHelperSuite restores its format-dependent controls by name.
            "widgets_values": named if kind in {"VHS_LoadVideo", "VHS_VideoCombine"} else widgets,
            "widgets_values_named": named}
    title = item.get("_meta", {}).get("title")
    if title:
        node["title"] = title
    return node


def canvas(graph, registry):
    if not graph or not all(k.isdecimal() and str(int(k)) == k for k in graph):
        raise ValueError("Expected an OpenJutsu graph with numeric node IDs.")
    parents = {k: [] for k in graph}
    for key, item in graph.items():
        if item["class_type"] not in registry:
            raise ValueError(f"{item['class_type']} is missing from ComfyUI.")
        for name, value in item["inputs"].items():
            if isinstance(value, list):
                if (len(value) != 2 or str(value[0]) not in graph or
                        not isinstance(value[1], int) or value[1] < 0):
                    raise ValueError(f"Invalid source for node {key}, input {name}.")
                parents[key].append(str(value[0]))
    nodes, edges, depths = {}, [], {}
    bottom = defaultdict(int)
    for index, key in enumerate(TopologicalSorter(parents).static_order()):
        item = graph[key]
        node = _node(key, item, registry[item["class_type"]], index)
        depth = max((depths[p] + 1 for p in parents[key]), default=0)
        depths[key] = depth
        node["pos"] = [depth * 495, bottom[depth]]
        bottom[depth] += node["size"][1] + 100
        nodes[key] = node
        for slot, port in enumerate(node["inputs"]):
            link = item["inputs"].get(port["name"])
            if not isinstance(link, list):
                continue
            source, out = nodes[str(link[0])], link[1]
            if out >= len(source["outputs"]):
                raise ValueError(f"Missing output {out} on {source['type']} #{source['id']}.")
            socket = source["outputs"][out]
            edge = len(edges) + 1
            if port["type"] == "*":
                port["type"] = socket["type"]
            edges.append([edge, source["id"], out, node["id"], slot, port["type"]])
            socket["links"].append(edge)
            port["link"] = edge
    return {"version": 0.4, "last_node_id": max(map(int, graph)), "last_link_id": len(edges),
            "nodes": list(nodes.values()), "links": edges, "groups": [], "config": {},
            "extra": {"ds": {"scale": 0.65, "offset": [100, 100]}}}


def install_graphs(root: Path, comfy: Path, options, registry):
    folder = comfy / "user/default/workflows/Openjutsu-Genjutsu Testing"
    documents = []
    for source in sorted((root / "app/exports").glob("*.api.json")):
        if "ideogram" in source.name and "ideogram" not in options:
            continue
        data = source.read_bytes()
        try:
            result = canvas(json.loads(data), registry)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise RuntimeError(f"Cannot create editable {source.name}: {exc}") from exc
        documents.append((source.name, data, json.dumps(result, ensure_ascii=False, indent=2).encode()))
    if not documents:
        raise RuntimeError("The OpenJutsu installation has no workflow exports.")
    for name, data, serialized in documents:
        publish(folder, name.removesuffix(".api.json") + ".json", serialized)
        # Remove only an unmodified old launcher copy after its replacement is
        # saved. The web app keeps the original API prompt in app/exports.
        legacy = folder / name
        if not legacy.is_symlink() and legacy.is_file() and legacy.read_bytes() == data:
            legacy.unlink()
