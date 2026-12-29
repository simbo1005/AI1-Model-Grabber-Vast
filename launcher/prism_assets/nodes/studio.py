"""SNN Prism Studio — original nodes for native ComfyUI H3."""

import logging
import json
import os
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
import folder_paths
import nodes
import comfy.model_management as mm
from comfy.utils import ProgressBar
from . import media as m

CATEGORY = "SNN/Prism Studio"
SAM = "sam3.1_multiplex_fp16.safetensors"
VSR = "relayvsr_x2_lightx2v_int8_convrot.safetensors"
FLASH = "relayvsr_flash_vae_x2_fp32.safetensors"
RIFE = "rife_v4.26.safetensors"
LOG = logging.getLogger("snn.prism")


def req(kind, name):
    if not folder_paths.get_full_path(kind, name):
        raise FileNotFoundError(
            f"Missing models/{kind}/{name}. Run the Prism installer for this stage, then refresh models."
        )
    return name


def number(default, low, high, step=1):
    return (
        "INT" if isinstance(default, int) else "FLOAT",
        dict(default=default, min=low, max=high, step=step),
    )


def options(values):
    return (list(values),)


class Node:
    CATEGORY = CATEGORY
    FUNCTION = "run"


class Source(Node):
    RETURN_TYPES = ("SNN_CLIP",)
    RETURN_NAMES = ("clip",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                video=("VIDEO",),
                start_seconds=number(0.0, 0.0, 86400.0, 0.1),
                duration_seconds=number(5.0, 0.25, 10.0, 0.25),
                short_edge=options(["768", "640", "512"]),
            )
        }

    def run(self, video, start_seconds, duration_seconds, short_edge):
        return (m.source(video, start_seconds, duration_seconds, int(short_edge)),)


class Unpack(Node):
    RETURN_TYPES = ("IMAGE", "AUDIO")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": dict(clip=("SNN_CLIP",))}

    def run(self, clip):
        return (clip["frames"], clip["audio"])


class Track(Node):
    RETURN_TYPES = ("SNN_EDIT", "MASK")
    RETURN_NAMES = ("edit", "visible_mask")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                clip=("SNN_CLIP",),
                region=options(["Person", "Face • small faces only", "Face • all sizes"]),
                description=("STRING", {"default": "person"}),
                track_id=number(0, 0, 63),
                confidence=number(0.35, 0.05, 0.95, 0.05),
                grow_px=number(8, 0, 64),
                feather_px=number(5, 0, 32),
                face_size_limit=number(0.32, 0.08, 1.0, 0.01),
            ),
            "optional": {"manual_mask": ("MASK",)},
        }

    @staticmethod
    def tracks(frames, text, confidence):
        from comfy_extras.nodes_sam3 import SAM3_VideoTrack

        model, encoder, _ = nodes.CheckpointLoaderSimple().load_checkpoint(req("checkpoints", SAM))
        cond = nodes.CLIPTextEncode().encode(encoder, text)[0]
        tracks = SAM3_VideoTrack.execute(
            images=frames,
            model=model,
            conditioning=cond,
            detection_threshold=confidence,
            max_objects=0,
            detect_interval=1,
        )[0]
        return tracks

    @staticmethod
    def detect(frames, text, track_id, confidence):
        from comfy_extras.nodes_sam3 import SAM3_TrackToMask

        tracks = Track.tracks(frames, text, confidence)
        packed = tracks.get("packed_masks")
        count = 0 if packed is None else packed.shape[1]
        if track_id >= count:
            raise ValueError(
                f"SAM found {count} tracks for '{text}'. IDs start at 0. Check the preview and threshold."
            )
        LOG.info("SNN: selected SAM track %d of %d.", track_id, count)
        return SAM3_TrackToMask.execute(tracks, str(track_id))[0]

    def run(
        self,
        clip,
        region,
        description,
        track_id,
        confidence,
        grow_px,
        feather_px,
        face_size_limit,
        manual_mask=None,
    ):
        f = clip["frames"]
        face = region.startswith("Face")
        text = description.strip()
        if face and text.lower() in ("person", ""):
            text = "face"
        mask = (
            manual_mask
            if manual_mask is not None
            else self.detect(f, text or "person", track_id, confidence)
        )
        mask = mask.detach().cpu().float().reshape(-1, *mask.shape[-2:])
        if len(mask) == 1:
            mask = mask.expand(len(f), -1, -1)
        if len(mask) != len(f):
            raise ValueError("Provide a single mask or one mask per source frame at 24 fps.")
        if mask.shape[1:] != f.shape[1:3]:
            mask = F.interpolate(mask[:, None], f.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
        mask = (mask > 0.5).float()
        if not mask.any():
            raise ValueError("No mask pixels found. Lower confidence or choose a visible track.")
        boxes = m.face_regions(mask, face_size_limit if "small" in region else 1.0) if face else None
        alpha = torch.empty_like(mask)
        for i in range(0, len(mask), 6):
            region_mask = m.dilate(mask[i : i + 6], grow_px)
            alpha[i : i + 6] = m.soften(region_mask, feather_px)
        if boxes:
            for i, box in enumerate(boxes):
                if box is None:
                    alpha[i].zero_()
        return (dict(clip, alpha=alpha, boxes=boxes), alpha)


class Review(Node):
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": dict(edit=("SNN_EDIT",), samples=number(8, 1, 24))}

    def run(self, edit, samples):
        f = edit["frames"]
        ids = torch.linspace(0, len(f) - 1, min(len(f), samples)).round().long()
        return (torch.lerp(f[ids], f.new_tensor([0.12, 0.96, 0.78]), edit["alpha"][ids, ..., None] * 0.6),)


def scene_text(description, camera, sound, count, editing, voice):
    if not description.strip():
        raise ValueError("Describe what happens in the shot.")
    people = " ".join(f"<Picture {i + 1}> is character {i + 1}." for i in range(count))
    if editing:
        people = (
            "Use the appearance in <Picture 1> for the marked subject in <Video 1>. "
            "Follow the original body motion, timing, gaze, lighting and camera exactly. "
            "Preserve the other people and surroundings."
        )
    if voice:
        people += " Use the voice from <Audio 1> for character 1."
    return "\n".join(t for t in (people, description.strip(), camera.strip(), sound.strip()) if t)


def edit_latent(frames, mask, vae, audio_vae, audio, base):
    from comfy.nested_tensor import NestedTensor
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN
    from comfy_extras.nodes_minimax_h3 import _encode_ref_audio

    v0, a0 = base["samples"].unbind()
    v = vae.encode(frames).to(v0.device)
    if v.shape != v0.shape:
        raise RuntimeError(
            f"Expected H3 shape {tuple(v0.shape)}, got {tuple(v.shape)}. Check the video VAE."
        )
    mask = m.temporal_mask((mask > 0.02).float(), v, FRAME_PER_TOKEN)
    a = torch.zeros_like(a0)
    if audio:
        z, _ = _encode_ref_audio(audio_vae, audio)
        n = min(z.shape[-1], a.shape[-1])
        a[..., :n] = z[..., :n].to(a)
    return {"samples": NestedTensor((v, a)), "noise_mask": NestedTensor((mask, torch.zeros_like(a)))}


class Encode(Node):
    RETURN_TYPES = ("CONDITIONING", "LATENT", "SNN_TIMING")
    RETURN_NAMES = ("conditioning", "av_latent", "timing")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                reference=("IMAGE",),
                clip=("CLIP",),
                video_vae=("VAE",),
                audio_vae=("VAE",),
                description=(
                    "STRING",
                    {
                        "multiline": True,
                        "default": "The subject turns toward the camera, smiles and takes a slow step forward.",
                    },
                ),
                camera=("STRING", {"default": "A natural handheld medium shot in soft daylight."}),
                sound=("STRING", {"default": "Natural ambient sound."}),
                canvas=options(m.CANVASES),
                seconds=number(5.0, 1.0, 10.0, 0.25),
                reference_detail=options(["match", "max"]),
            ),
            "optional": dict(reference_2=("IMAGE",), reference_3=("IMAGE",), voice=("AUDIO",)),
        }

    def run(
        self,
        reference,
        clip,
        video_vae,
        audio_vae,
        description,
        camera,
        sound,
        canvas,
        seconds,
        reference_detail,
        reference_2=None,
        reference_3=None,
        voice=None,
    ):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

        w, h = m.CANVASES[canvas]
        n = round(seconds * 24)
        pics = [x for x in (reference, reference_2, reference_3) if x is not None]
        prompt = scene_text(description, camera, sound, len(pics), False, voice is not None)
        out = MiniMaxH3ReferenceToVideo.execute(
            clip=clip,
            vae=video_vae,
            audio_vae=audio_vae,
            prompt=prompt,
            width=w,
            height=h,
            length=m.aligned(n),
            ref_image_size=reference_detail,
            ref_images={f"ref_image_{i}": p for i, p in enumerate(pics)},
            ref_audios={"ref_audio_0": voice} if voice else None,
        )
        return (out[0], out[1], dict(count=n))


class EditEncode(Node):
    RETURN_TYPES = Encode.RETURN_TYPES
    RETURN_NAMES = Encode.RETURN_NAMES

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                edit=("SNN_EDIT",),
                reference=("IMAGE",),
                clip=("CLIP",),
                video_vae=("VAE",),
                audio_vae=("VAE",),
                direction=(
                    "STRING",
                    {
                        "default": "Preserve the clothing and action from the source. Keep a natural, consistent likeness.",
                        "multiline": True,
                    },
                ),
                motion_detail=options(["Balanced", "Full"]),
                reference_detail=options(["match", "max"]),
            )
        }

    def run(self, edit, reference, clip, video_vae, audio_vae, direction, motion_detail, reference_detail):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

        n = edit["count"]
        length = m.aligned(n)
        f, mask = edit["frames"], edit["alpha"]
        if edit["boxes"]:
            f, mask = m.crop_track(f, mask, edit["boxes"])
        f, mask = m.pad_end(f, length), m.pad_end(mask, length)
        h, w = f.shape[1:3]
        # An anonymized motion reference reduces identity leakage while keeping timing and silhouette.
        scale = min(1.0, (384 if motion_detail == "Balanced" else 768) / min(h, w))
        hw = [max(32, 32 * round(x * scale / 32)) for x in (h, w)]
        guide = torch.empty((length, *hw, 3))
        for i in range(0, length, 6):
            b = f[i : i + 6].movedim(-1, 1)
            smooth = F.interpolate(
                F.adaptive_avg_pool2d(b, (12, 12)), (h, w), mode="bilinear", align_corners=False
            )
            hidden = torch.lerp(b, smooth * 0.55 + 0.225, mask[i : i + 6, None])
            guide[i : i + 6] = F.interpolate(hidden, hw, mode="bilinear", align_corners=False).movedim(
                1, -1
            )
        out = MiniMaxH3ReferenceToVideo.execute(
            clip=clip,
            vae=video_vae,
            audio_vae=audio_vae,
            prompt=scene_text(direction, "", "", 1, True, False),
            width=w,
            height=h,
            length=length,
            ref_image_size=reference_detail,
            ref_images={"ref_image_0": reference},
            ref_videos={"ref_video_0": guide},
        )
        av = edit_latent(f, mask, video_vae, audio_vae, m.audio_window(edit["audio"], length), out[1])
        return (out[0], av, edit)


class Sample(Node):
    RETURN_TYPES = ("LATENT",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                model=("MODEL",),
                conditioning=("CONDITIONING",),
                av_latent=("LATENT",),
                seed=("INT", dict(default=41, min=0, max=2**53 - 1, control_after_generate=True)),
                steps=number(8, 1, 40),
                attention=options(["Sol", "Dense", "Spark"]),
                sol_tau=number(1.0, 0.0, 4.0, 0.05),
                spark_keep_percent=number(25.0, 1.0, 95.0, 1.0),
                dense_start=number(0.2, 0.0, 0.95, 0.05),
                shift_video=number(12.0, 0.1, 50.0, 0.1),
                shift_audio=number(3.0, 0.1, 30.0, 0.1),
                scheduler=options(["Beta 0.5 / 0.7", "Simple", "Beta 0.6 / 0.6"]),
            )
        }

    def run(
        self,
        model,
        conditioning,
        av_latent,
        seed,
        steps,
        attention,
        sol_tau,
        spark_keep_percent,
        dense_start,
        shift_video,
        shift_audio,
        scheduler,
    ):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
        from comfy_extras.nodes_custom_sampler import (
            RandomNoise,
            BasicGuider,
            KSamplerSelect,
            SamplerCustomAdvanced,
            BasicScheduler,
        )
        from comfy.samplers import beta_scheduler

        model = MiniMaxH3SigmaShift.execute(model, shift_video, shift_audio)[0]
        if attention != "Dense":
            from comfy_extras.nodes_sparse_attention import BlockSparseAttention

            opts = (
                {"selection": "sol-attn", "tau": sol_tau}
                if attention == "Sol"
                else {"selection": "spark-attn", "keep_percent": spark_keep_percent}
            )
            model = BlockSparseAttention.execute(
                model,
                opts,
                dense_start,
                1.0,
                min_tokens=12288,
                extra_tokens=256,
                sink_conditioning="exact_kv_and_rows",
                verbose=True,
            )[0]
        if scheduler == "Simple":
            sigmas = BasicScheduler.execute(model, "simple", steps, 1.0)[0]
        else:
            a, b = (0.5, 0.7) if scheduler == "Beta 0.5 / 0.7" else (0.6, 0.6)
            sigmas = beta_scheduler(model.get_model_object("model_sampling"), steps, alpha=a, beta=b)
        result = SamplerCustomAdvanced.execute(
            noise=RandomNoise.execute(seed)[0],
            guider=BasicGuider.execute(model, conditioning)[0],
            sampler=KSamplerSelect.execute("euler")[0],
            sigmas=sigmas,
            latent_image=av_latent,
        )
        return (result[0],)


class Decode(Node):
    RETURN_TYPES = ("IMAGE", "AUDIO")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                samples=("LATENT",), timing=("SNN_TIMING",), video_vae=("VAE",), audio_vae=("VAE",)
            )
        }

    def run(self, samples, timing, video_vae, audio_vae):
        from comfy_extras.nodes_audio import VAEDecodeAudio

        n = timing["count"]
        f = nodes.VAEDecode().decode(video_vae, samples)[0][:n].float().cpu()
        if len(f) != n:
            raise RuntimeError("H3 produced fewer frames than requested. Check the VAE.")
        if "alpha" in timing:
            return (m.composite(timing, f), timing["audio"])
        a = VAEDecodeAudio.execute(vae=audio_vae, samples=samples)[0]
        return (f, m.audio_window(a, n))


class Relay(Node):
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                images=("IMAGE",),
                upscale=options(["Native", "RelayVSR 2×"]),
                detail=number(0.85, 0.0, 1.0, 0.05),
                window=options(["31", "46", "61"]),
                seed=number(23, 0, 2**32 - 1),
            )
        }

    def run(self, images, upscale, detail, window, seed):
        if upscale == "Native":
            return (images,)
        from comfy_extras.nodes_wan import RelayVSRConditioning, VSRDecode

        model = nodes.UNETLoader().load_unet(req("diffusion_models", VSR), "default")[0]
        vae = nodes.VAELoader().load_vae(req("vae", FLASH))[0]
        total, h, w = images.shape[:3]
        out = torch.empty((total, h * 2, w * 2, 3), device="cpu", dtype=torch.float32)
        size = int(window)
        left = 0
        overlap = 16
        while left < total:
            nodes.before_node_execution()
            src = images[left : left + size]
            batch = m.pad_end(src, size)
            cond, z = RelayVSRConditioning.execute(model, batch)
            latent = nodes.common_ksampler(model, seed + left, 1, 1.0, "euler", "simple", cond, cond, z)[0]
            block = VSRDecode.execute(vae, latent, batch, detail)[0][: len(src)].float().cpu()
            if block.shape[1:3] != (h * 2, w * 2):
                block = F.interpolate(
                    block.movedim(-1, 1), (h * 2, w * 2), mode="bicubic", align_corners=False
                ).movedim(1, -1)
            if len(block) != len(src):
                raise RuntimeError("RelayVSR decoder returned the wrong frame count.")
            if left:
                fade = torch.linspace(0.0, 1.0, overlap).view(-1, 1, 1, 1)
                block[:overlap] = torch.lerp(out[left : left + overlap], block[:overlap], fade)
            out[left : left + len(src)] = block
            if left + len(src) >= total:
                break
            left += size - overlap
        return (out.clamp_(0, 1),)


class Save(Node):
    RETURN_TYPES = ("VIDEO",)
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                images=("IMAGE",),
                fps=options(["24", "48", "60", "72"]),
                look=options(["Clean", "Faded film", "Daylight"]),
                amount=number(1.0, 0.0, 1.0, 0.05),
                grain_seed=number(17, 0, 2**32 - 1),
                crf=number(17, 10, 30),
                filename_prefix=("STRING", {"default": "Prism/Take"}),
            ),
            "optional": {"audio": ("AUDIO",)},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def run(
        self,
        images,
        fps,
        look,
        amount,
        grain_seed,
        crf,
        filename_prefix,
        audio=None,
        prompt=None,
        extra_pnginfo=None,
    ):
        from comfy_api.latest import InputImpl
        from comfy.cli_args import args

        fps = int(fps)
        interp = None
        if fps != 24:
            from comfy_extras.nodes_frame_interpolation import (
                FrameInterpolationModelLoader,
                FrameInterpolate,
            )

            model = FrameInterpolationModelLoader.execute(req("frame_interpolation", RIFE))[0]

            def interp(batch, scale):
                return FrameInterpolate.execute(model, batch, scale)[0]

        bar = ProgressBar(round(len(images) * fps / 24))

        def pieces():
            i = 0
            for batch in m.retime(images, fps, interp, batch=2 if images.shape[2] > 1400 else 4):
                nodes.before_node_execution()
                if look != "Clean" and amount:
                    device = mm.get_torch_device()
                    batch = m.grade(
                        batch.to(device=device, dtype=torch.float32), look, amount, grain_seed + i
                    ).cpu()
                i += len(batch)
                bar.update(len(batch))
                yield batch

        directory, name, index, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), images.shape[2], images.shape[1]
        )
        filename = f"{name}_{index:05}_.mp4"
        target = Path(directory) / filename
        metadata = {}
        if not args.disable_metadata:
            if prompt:
                metadata["prompt"] = json.dumps(prompt)
            if extra_pnginfo and "workflow" in extra_pnginfo:
                metadata["workflow"] = json.dumps(extra_pnginfo["workflow"])
        fd, tmp = tempfile.mkstemp(suffix=".part", dir=directory)
        os.close(fd)
        try:
            m.mux(tmp, pieces(), fps, m.audio_window(audio, len(images)), crf, metadata)
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)
        from comfy_api.latest import ui, io

        preview = ui.PreviewVideo([ui.SavedResult(filename, subfolder, io.FolderType.output)])
        return {"result": (InputImpl.VideoFromFile(str(target)),), "ui": preview.as_dict()}
