import type { ApiGraph, ApiNode } from "./simple.ts";
import { HttpError } from "./http.ts";

export const IDEOGRAM = "ideogram_4.6_int8_convrot.safetensors";
export const MAGIC = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors";
export const ENCODER = "qwen3vl_8b_int8_convrot.safetensors";
const TRANSLATOR = "steppe_flux_2_to_ayvae_2d_100M_1step.safetensors";
const UPSCALER = "steppe_h3_video_259M_4step.safetensors";

function node(class_type: string, inputs: ApiNode["inputs"], title: string): ApiNode {
  return { class_type, inputs, _meta: { title } };
}

// Adapt Comfy-Org/workflow_templates image_ideogram_4_6_image_edit.json.
// Keep OpenJutsu's source, canvas, seed, preview and save IDs for history/resume.
export function ideogram(source: ApiGraph, ownPerson: boolean, light: string): ApiGraph {
  const graph: ApiGraph = {};
  for (const id of ["1", "2", "3", "6", "12", "21", "22"]) graph[id] = source[id];
  if (!ownPerson) {
    graph["4"] = source["4"];
    graph["5"] = source["5"];
  }
  const first = ownPerson ? "3" : "5";
  const seed = source["19"].inputs.seed;
  const prompt = String(graph["6"].inputs.value);
  if (light) graph["6"].inputs.value = prompt.includes("{look}") ? prompt.replaceAll("{look}", light) : prompt + " " + light;
  graph["9"] = node("UNETLoader", {unet_name: IDEOGRAM, weight_dtype: "default"}, "Ideogram 4.6 Dev");
  graph["10"] = node("CLIPLoader", {clip_name: ENCODER, type: "ideogram4", device: "default"}, "Qwen3-VL 8B");
  graph["11"] = node("LoraLoader", {
    model: ["9", 0], clip: ["10", 0], lora_name: MAGIC, strength_model: 0, strength_clip: 1
  }, "Magic Prompt only");
  graph["13"] = node("Ideogram46MagicPrompt", {
    clip: ["11", 1], prompt: ["6", 0], width: ["16", 0], height: ["16", 1],
    seed, max_length: 8192, temperature: 0.7, top_k: 20, top_p: 0.8,
    "images.image1": [first, 0], ...(!ownPerson && {"images.image2": ["3", 0]})
  }, "Describe the edit and references");
  graph["14"] = node("CLIPTextEncode", {clip: ["10", 0], text: ["13", 0]}, "Encode with original Qwen");
  graph["15"] = node("ReferenceMultiLatent", {
    positive: ["14", 0], vae: ["12", 0], resolution: "keep resolution",
    "images.image0": [first, 0], ...(!ownPerson && {"images.image1": ["3", 0]})
  }, "Edit first image using source pose");
  graph["16"] = node("GetImageSize", {image: [first, 0]}, "Canvas");
  graph["17"] = node("Ideogram4Scheduler", {
    steps: 12, width: ["16", 0], height: ["16", 1], mu: 1.25, std: 2.25, alpha: 0.25
  }, "Ideogram 4.6 schedule");
  graph["18"] = node("BasicGuider", {model: ["9", 0], conditioning: ["15", 0]}, "Guide edit");
  graph["19"] = node("RandomNoise", {noise_seed: seed}, "Seed");
  graph["23"] = node("KSamplerSelect", {sampler_name: "euler"}, "Euler");
  graph["24"] = node("SamplerCustomAdvanced", {
    noise: ["19", 0], guider: ["18", 0], sampler: ["23", 0], sigmas: ["17", 0], latent_image: ["15", 2]
  }, "Edit first frame");
  graph["26"] = node("VAEDecode", {vae: ["12", 0], samples: ["24", 0]}, "Decode edit");
  graph["20"] = node("Ideogram46Snapback", {
    image: ["26", 0], reference: [first, 0], change_threshold: 15, blur: 8, feather: 60, shade_match: true
  }, "Restore untouched areas");
  graph["21"].inputs.filename_prefix = "openjutsu_picture/ideogram/prepared_frame";
  return graph;
}

export function previewDecode(graph: ApiGraph, decoder: string) {
  if (decoder === "native") return;
  if (decoder !== "ayvae") throw new HttpError(400, "Unknown preview decoder.");
  const target = graph["26"]?.class_type === "VAEDecode" ? "26" : "20";
  graph["ay_loader"] = node("SteppeLoadAyVAE", {vae_name: "ayvae_2d.safetensors", dtype: "auto"}, "AyVAE 2D");
  graph["ay_translator"] = node("SteppeLoadTranslator", {
    model_name: TRANSLATOR, dtype: "auto", compile: false
  }, "FLUX.2 to AyVAE");
  graph["ay_latent"] = node("SteppeTranslateLatent", {
    translator: ["ay_translator", 0], latent: graph[target].inputs.samples,
    hff: -1, guidance: 1, steps: 0, seed: 0
  }, "Translate the sampled latent");
  graph[target] = node("SteppeAyVAEDecode", {
    ayvae: ["ay_loader", 0], samples: ["ay_latent", 0], effort: "high", decode_alpha: false,
    tiled: true, tile_size: 0, compile: false, preview: false
  }, "AyVAE high quality");
}

// Called after the graph's LoRAs have been connected. Inherit the verified
// process-wide Sage backend for dense layers, including sparse fallbacks.
export function attention(graph: ApiGraph, backend = "sage") {
  if (!["sage", "sol-attn", "spark-attn", "pytorch"].includes(backend))
    throw new HttpError(400, "Unknown attention backend.");
  for (const [id, patch] of Object.entries(graph)) {
    for (const [key, value] of Object.entries(patch.inputs)) {
      if (typeof value === "string" && /^(bbox|segm)\\.*\.pt$/.test(value))
        patch.inputs[key] = value.replaceAll("\\", "/");
    }
    if (patch.class_type !== "ModelAttentionBackend") continue;
    if (backend === "pytorch") {
      patch.inputs.attention = "pytorch attention";
    } else if (backend === "sage") {
      for (const item of Object.values(graph)) {
        for (const [key, link] of Object.entries(item.inputs)) {
          if (Array.isArray(link) && link[0] === id && link[1] === 0) item.inputs[key] = patch.inputs.model;
        }
      }
      delete graph[id];
    } else {
      graph[id] = node("BlockSparseAttention", {
        model: patch.inputs.model, selection: backend,
        ...(backend === "sol-attn" ? {"selection.tau": 1.0} : {"selection.keep_percent": 20}),
        start_percent: 0, end_percent: 1, dense_blocks: "", min_tokens: 12288,
        extra_tokens: 256, sink_conditioning: "exact_kv_and_rows", verbose: true
      }, "H3 sparse attention");
    }
  }
}

export function enhanceVideo(graph: ApiGraph, mode = "off") {
  if (mode === "off") return;
  if (!["spatial", "temporal", "both"].includes(mode)) throw new HttpError(400, "Unknown Steppe mode.");
  const temporal = mode !== "spatial";
  if (Number(graph["56"].inputs.length) < 22) throw new HttpError(400, "Steppe needs at least 22 frames.");
  // Native H3 outputs nested AV. SolarRenderer already includes this split.
  if (!graph["66"]) graph["66"] = node("LTXVSeparateAVLatent", {av_latent: ["61", 0]}, "Separate video");
  graph["steppe_loader"] = node("SteppeLoadUpscaler", {
    model_name: UPSCALER, dtype: "auto", compile: false, h3_tiling: "auto"
  }, "Steppe H3 video");
  graph["steppe"] = node("SteppeUpscaleLatent", {
    upscaler: ["steppe_loader", 0], latent: ["66", 0], spatial: mode !== "temporal",
    temporal, hff: -1, guidance: 1, steps: 0, seed: graph["58"].inputs.noise_seed
  }, "Upscale H3 video latent");
  graph["62"] = node("VAEDecodeTiled", {
    samples: ["steppe", 0], vae: ["54", 0], tile_size: 512, overlap: 64, temporal_size: 64, temporal_overlap: 8
  }, "Tiled H3 video decode");
  if (temporal) graph["63"].inputs.frame_rate = 48;
}
