// Produce ComfyUI-importable API graphs from the same templates the web app uses.
import { readFileSync, readdirSync, mkdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { attention, ideogram, previewDecode, enhanceVideo } from "./lib/dsnn.ts";
import type { ApiGraph } from "./lib/simple.ts";

function check(graph: ApiGraph, name: string) {
  for (const [id, node] of Object.entries(graph)) {
    if (!node.class_type || !node.inputs) throw Error(name + ": incomplete node " + id);
    for (const link of Object.values(node.inputs)) {
      if (Array.isArray(link) && link.length === 2 && typeof link[0] === "string" &&
          Number.isInteger(link[1]) && !graph[link[0]])
        throw Error(name + ": broken edge " + link[0] + " -> " + id);
    }
  }
}

function save(graph: ApiGraph, name: string) {
  check(graph, name);
  const output = structuredClone(graph);
  attention(output);
  check(output, name);
  writeFileSync(join("exports", name), JSON.stringify(output, null, 2) + "\n");
  if (name.includes("from_picture_") && !name.includes("describe")) {
    for (const backend of ["sage", "pytorch", "sol-attn", "spark-attn"]) {
      const test = structuredClone(graph);
      attention(test, backend);
      previewDecode(test, "ayvae");
      if (test["63"]) {
        for (const option of ["spatial", "temporal", "both"]) {
          const video = structuredClone(test);
          enhanceVideo(video, option);
          check(video, name);
        }
      }
      check(test, name);
    }
  }
}

mkdirSync("exports", {recursive: true});
for (const dir of ["workflows", "workflows/picture"]) {
  for (const name of readdirSync(dir).filter(n => n.endsWith(".api.json"))) {
    const graph = JSON.parse(readFileSync(join(dir, name), "utf8")) as ApiGraph;
    save(graph, basename(name));
    if (dir.endsWith("picture") && !name.includes("describe")) {
      const edited = ideogram(structuredClone(graph), false, "");
      for (const [id, node] of Object.entries(graph)) if (Number(id) >= 30) edited[id] = node;
      save(edited, name.replace("flux3", "ideogram"));
      check(ideogram(structuredClone(graph), true, "soft daylight"), name);
    }
  }
}
