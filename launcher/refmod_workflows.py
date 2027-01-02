"""Editable H3 RefMod Studio and MAGI-2 motion reference graphs."""
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from launcher.openjutsu.canvas import canvas
from launcher.workflow_files import publish

H3 = {
    "minimax-h3": ("minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                   "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
    "minimax-h3-v2": ("Minimax-h3_Singularity_ref2va_v2_int8.safetensors",
                      "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
}
VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def node(kind, title, **inputs):
    return {"class_type": kind, "_meta": {"title": title}, "inputs": inputs}


def document(name, graph, registry):
    # Use the running ComfyUI's socket order, including optional and V3 inputs.
    doc = canvas(graph, registry)
    doc.update(id=str(uuid5(NAMESPACE_URL, "dsnn/refmods/" + name)), revision=0)
    doc["extra"]["ds"]["scale"] = 0.48 if len(graph) > 5 else 0.72
    # Leave space for media previews. Reflow each column after resizing.
    bottom = {}
    for item in doc["nodes"]:
        kind = item["type"]
        x = item["pos"][0]
        item["pos"][1] = bottom.get(x, 0)
        if kind in {"LoadVideo", "SaveVideo", "LoadAudio"}:
            item["size"][1] = max(item["size"][1], 470)
        bottom[x] = item["pos"][1] + item["size"][1] + 100
    return json.dumps(doc, ensure_ascii=False, indent=2).encode()


def motion(saved, attention):
    """One bounded action clip and one appearance source, sharing the same reference bundle."""
    appearance = "<alex>" if saved else "figure_1"
    prompt = (f"Use the person from {appearance} throughout the shot. Preserve their face, hair and clothing. "
              "Follow the performer's actions in video_1 in the same order and at the same pace. "
              "Match the setting, framing and camera movement of video_1.")
    refs = ["7" if saved else "4", 0]
    graph = {
        "1": node("LoadVideo", "Upload the action clip", file=""),
        "2": node("PrimitiveFloat", "Seconds for both clip and output · 2–30", value=5.0),
        "3": node("Video Slice", "Choose where the action starts", video=["1", 0],
                  start_time=0.0, duration=["2", 0], strict_duration=False),
        "4": node("HmAIMagi2References", "Encode action and references", vae="Wan2.2_VAE.pth",
                  audio_decoder="ear_vae.pyt", video=["3", 0]),
        "8": node("HmAIMagi2TextEncode", "Describe the action · video_1 guides motion",
                  text_encoder="text_encoder", prompt=["7", 2] if saved else prompt, references=refs),
        "9": node("HmAIMagi2Loader", "MAGI-2 · INT4", model="MAGI-2-INT4-ConvRot",
                  keep_in_ram=True, vram_gb=-1, ram_gb=-1, attention=attention),
        "10": node("HmAIMagi2Sampler", "Generate · swap width and height for portrait",
                   model=["9", 0], text=["8", 0], width=896, height=512,
                   seconds=["2", 0], fps=25, steps=16, seed=42, references=refs),
        "11": node("HmAIMagi2Decode", "Decode generated video and audio", samples=["10", 0],
                   video_decoder="turbo_vae", audio_decoder="ear_vae.pyt", tile_size=0),
        "12": node("CreateVideo", "Assemble at generated FPS", images=["11", 0],
                   audio=["11", 1], fps=["11", 2]),
        "13": node("SaveVideo", "Save generated MP4", video=["12", 0],
                   filename_prefix="video/MAGI-2-Motion", format="mp4", codec="auto"),
    }
    if saved:
        graph["5"] = node("HmAIMagi2RefModLoad", "Select a saved MAGI-2 character", strength_1=1.0)
        graph["6"] = node("PrimitiveStringMultiline", "Replace <alex> with your saved name", value=prompt)
        graph["7"] = node("HmAIMagi2RefModApply", "Combine character and action clip",
                          references=["4", 0], refmods=["5", 0], strength=1.0, prompt=["6", 0])
    else:
        graph["5"] = node("LoadImage", "Upload the character photo · figure_1", image="")
        graph["4"]["inputs"]["images"] = ["5", 0]
    return graph


def install_motion(user: Path, registry, attention):
    folder = user / "default/workflows/MAGI-2 Studio"
    for saved, name in [(False, "10 Motion · photo + video"), (True, "11 Motion · RefMod + video")]:
        publish(folder, name + ".json", document(name, motion(saved, attention), registry))


def extract(source):
    audio = source == "audio"
    video = source == "video"
    category = source if audio or video else "people"
    graph = {
        "2": node("VAELoader", "H3 audio VAE" if audio else "H3 video VAE",
                  vae_name=AUDIO_VAE if audio else VIDEO_VAE),
        "4": node("MiniMaxH3RefModSave", "Save in models/refmods/" + category,
                  mods=["3", 0], filename_prefix="", subfolder=category),
        "5": node("PreviewAny", "Saved RefMod path", source=["4", 1]),
    }
    if audio:
        graph["1"] = node("LoadAudio", "Upload a sound reference", audio="")
        graph["3"] = node("MiniMaxH3RefModAudioExtract", "Choose a unique name before saving",
                          audio=["1", 0], audio_vae=["2", 0], name="audio_reference_v1",
                          max_seconds=30.0, max_tokens=5120, budget_policy="error",
                          concept_type="ambience", save=False)
    else:
        if source == "photo":
            graph["1"] = node("LoadImage", "Upload a character photo", image="")
            inputs = {"refs_image.ref_image_0": ["1", 0]}
        else:
            folder = "h3_refmod_video" if video else "h3_refmod_images"
            graph["1"] = node("MiniMaxH3RefModFolderLoader", "Read from input/" + folder,
                              folder=folder, max_items=1 if video else 8,
                              max_frames=49 if video else 2, max_edge=1024 if video else 1536)
            inputs = {"refs_bundle": ["1", 0]}
        graph["3"] = node("MiniMaxH3RefModExtract", "Choose a unique name before saving",
                          vae=["2", 0], name="video_reference_v1" if video else "person_reference_v1",
                          mode="Full Reference", concept_type="pose_motion" if video else "identity",
                          ref_resolution=768 if video else 1024, latent_frames=49 if video else 16,
                          identity=0, max_tokens=32768 if video else 16384, save=False,
                          budget_policy="error", **inputs)
    return graph


def generate(profile):
    model, encoder = H3[profile]
    return {
        "1": node("UNETLoader", "H3 Ref2VA", unet_name=model, weight_dtype="default"),
        "2": node("CLIPLoader", "H3 text encoder", clip_name=encoder, type="minimax", device="default"),
        "3": node("VAELoader", "Video VAE", vae_name=VIDEO_VAE),
        "4": node("VAELoader", "Audio VAE", vae_name=AUDIO_VAE),
        "5": node("MiniMaxH3ImageToVideo", "Prompt and output dimensions", clip=["2", 0], vae=["3", 0],
                  prompt="The person in the reference turns toward the camera and smiles in soft daylight. "
                         "A gentle camera push in. Natural outdoor ambience.",
                  width=1152, height=672, length=124),
        "6": node("MiniMaxH3RefModsLoader", "Select H3 RefMods · refresh after saving",
                  show_info=True, strength_1=0.9),
        "7": node("MiniMaxH3RefModApply", "Apply references to H3 conditioning",
                  conditioning=["5", 0], mods=["6", 0], retention=0.85,
                  scramble_seed=-1, curve_direction="constant"),
        "8": node("BasicGuider", "Guide with the selected references", model=["1", 0], conditioning=["7", 0]),
        "9": node("BasicScheduler", "Full sampling schedule", model=["1", 0],
                  scheduler="simple", steps=20, denoise=1.0),
        "10": node("RandomNoise", "Seed", noise_seed=42),
        "11": node("KSamplerSelect", "Euler", sampler_name="euler"),
        "12": node("SamplerCustomAdvanced", "Sample H3 video and audio", noise=["10", 0], guider=["8", 0],
                   sampler=["11", 0], sigmas=["9", 0], latent_image=["5", 1]),
        "13": node("VAEDecode", "Decode video", samples=["12", 0], vae=["3", 0]),
        "14": node("VAEDecodeAudio", "Decode audio", samples=["12", 0], vae=["4", 0]),
        "15": node("CreateVideo", "Assemble at 24 FPS", images=["13", 0], audio=["14", 0], fps=24.0),
        "16": node("SaveVideo", "Save generated MP4", video=["15", 0],
                   filename_prefix="video/H3-RefMod", format="mp4", codec="auto"),
    }


def missing_models(graph, registry):
    """Respect partial tile selections and reuse previously installed files."""
    missing = []
    for item in graph.values():
        for key in ("unet_name", "clip_name", "vae_name"):
            filename = item["inputs"].get(key)
            if filename:
                spec = registry[item["class_type"]]["input"]["required"][key]
                options = spec[0] if isinstance(spec[0], list) else spec[1]["options"]
                if filename not in options:
                    missing.append(filename)
    return missing


def install_h3(profile: str, user: Path, root: Path, registry):
    folder = user / "default/workflows/MiniMax H3/RefMod Studio"
    for relative in ("input/h3_refmod_images", "input/h3_refmod_video", "models/refmods"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    missing = set()
    for name, graph in [
        ("01 Create from photo", extract("photo")),
        ("02 Create from photo folder", extract("images")),
        ("03 Create from video folder", extract("video")),
        ("04 Create from audio", extract("audio")),
        ("05 Generate with RefMods", generate(profile)),
    ]:
        absent = missing_models(graph, registry)
        if absent:
            missing.update(absent)
            continue
        publish(folder, name + ".json", document(profile + "/" + name, graph, registry))
    return sorted(missing)
