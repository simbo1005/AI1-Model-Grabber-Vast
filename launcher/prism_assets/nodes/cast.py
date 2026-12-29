"""Optional multi-character pass. All comparisons are local and ephemeral."""

from pathlib import Path
import logging
import nodes
import torch
import torch.nn.functional as F
import folder_paths
from . import media
from .studio import Node, Track, EditEncode, Sample, Decode, options, number, req

LOG = logging.getLogger("snn.prism")
BUNDLE = "Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
COLORS = [[0.16, 0.98, 0.79], [1.0, 0.51, 0.22], [0.64, 0.52, 1.0], [0.3, 0.65, 1.0]]


def classify(scores, threshold):
    # A weak or ambiguous decision must never be treated as a positive match.
    if not scores:
        return None
    ranked = sorted(enumerate(scores), key=lambda kv: -kv[1])
    i, score = ranked[0]
    if score >= threshold and (len(scores) == 1 or score - ranked[1][1] >= 0.06):
        return i
    if score < min(0.20, threshold - 0.1):
        return 3
    return None


class LocalFaces:
    def __init__(self):
        try:
            import cv2
        except ImportError as err:
            raise RuntimeError("The optional cast pass requires OpenCV with YuNet and SFace.") from err
        path = Path(folder_paths.models_dir) / "snn_prism"
        det = path / "face_detection_yunet_2023mar.onnx"
        rec = path / "face_recognition_sface_2021dec.onnx"
        if not (det.exists() and rec.exists()):
            raise RuntimeError("Install the cast models with install.py --models cast.")
        self.find = cv2.FaceDetectorYN.create(str(det), "", (320, 320), 0.65, 0.3, 100)
        self.ident = cv2.FaceRecognizerSF.create(str(rec), "")

    def vector(self, img):
        import cv2
        import numpy as np

        bgr = (img[..., :3].flip(-1) * 255).clamp(0, 255).cpu().byte().contiguous().numpy()
        h, w = bgr.shape[:2]
        scale = min(640 / max(h, w), max(1.0, 240 / min(h, w)))
        bgr = cv2.resize(bgr, (max(32, round(w * scale)), max(32, round(h * scale))))
        h, w = bgr.shape[:2]
        self.find.setInputSize((w, h))
        faces = self.find.detect(bgr)[1]
        if faces is None or not len(faces):
            return None

        # The crop is centred on the SAM region. Prefer a large, centred detection.
        def quality(b):
            x, y, bw, bh = b[:4]
            return (
                bw * bh / (1 + 12 * ((x + bw / 2 - w / 2) ** 2 / w**2 + (y + bh / 2 - h / 2) ** 2 / h**2))
            )

        chosen = max(faces, key=quality)
        vec = self.ident.feature(self.ident.alignCrop(bgr, chosen)).flatten()
        return torch.from_numpy((vec / max(np.linalg.norm(vec), 1.0e-8)).copy())


def regions(frames, masks, matcher, refs, threshold, limit):
    # Re-check identity in short windows. A track can disappear, reappear or switch at a cut.
    f, h, w, _ = frames.shape
    dest = torch.zeros((4, f, h, w), dtype=torch.uint8)
    for mask in masks:
        nodes.before_node_execution()
        try:
            boxes = media.face_regions(mask, limit, crop_factor=1.65)
        except ValueError:
            continue
        for start in range(0, f, 24):
            ids = [j for j in range(start, min(start + 24, f)) if boxes[j]]
            if not ids:
                continue
            votes = []
            for j in sorted({ids[0], ids[len(ids) // 2], ids[-1]}):
                x, y, s = boxes[j]
                vector = matcher.vector(frames[j, y : y + s, x : x + s])
                if vector is not None:
                    votes.append(classify((refs @ vector).tolist(), threshold))
            if not votes or votes[0] is None or any(v != votes[0] for v in votes):
                continue
            who = votes[0]
            for j in ids:
                # A character cannot have two independent face boxes in the same frame.
                if who < 3 and dest[who, j].any():
                    continue
                dest[who, j] |= (mask[j] > 0.5).byte()
    for j in range(0, f, 8):
        dest[3, j : j + 8] &= (dest[:3, j : j + 8].amax(0) == 0).byte()
    return dest


class CastPlan(Node):
    RETURN_TYPES = ("SNN_CAST", "IMAGE")
    RETURN_NAMES = ("plan", "contact_sheet")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                clip=("SNN_CLIP",),
                portrait_1=("IMAGE",),
                similarity=number(0.38, 0.25, 0.85, 0.01),
                face_size_limit=number(0.32, 0.08, 1.0, 0.01),
                detection=number(0.32, 0.05, 0.95, 0.01),
            ),
            "optional": dict(portrait_2=("IMAGE",), portrait_3=("IMAGE",)),
        }

    def run(
        self, clip, portrait_1, similarity, face_size_limit, detection, portrait_2=None, portrait_3=None
    ):
        from comfy_extras.nodes_sam3 import SAM3_TrackToMask

        matcher = LocalFaces()
        pics = [x for x in (portrait_1, portrait_2, portrait_3) if x is not None]
        vecs = [matcher.vector(p[0]) for p in pics]
        if any(v is None for v in vecs):
            raise ValueError("No clear face in a reference. Use one front-facing person per portrait.")
        frames = clip["frames"]
        data = Track.tracks(frames, "face", detection)
        packed = data.get("packed_masks")
        if packed is None:
            raise ValueError("No face tracks found. Review the source and detection threshold.")
        masks = (SAM3_TrackToMask.execute(data, str(i))[0].cpu() for i in range(packed.shape[1]))
        mask = regions(frames, masks, matcher, torch.stack(vecs), similarity, face_size_limit)
        if not mask.any():
            raise ValueError(
                "No small faces matched confidently. Review the references, threshold and face size limit."
            )
        idx = torch.linspace(0, len(frames) - 1, min(12, len(frames))).round().long()
        review = frames[idx].clone()
        for i, col in enumerate(COLORS):
            review.lerp_(review.new_tensor(col), mask[i, idx, ..., None].float() * 0.65)
        return (dict(clip=clip, portraits=pics, masks=mask), review)


class CastRepair(Node):
    RETURN_TYPES = ("IMAGE", "AUDIO")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                plan=("SNN_CAST",),
                model=("MODEL",),
                clip=("CLIP",),
                video_vae=("VAE",),
                audio_vae=("VAE",),
                seed=number(41, 0, 2**32 - 1),
                steps=number(8, 1, 24),
                attention=options(["Sol", "Dense", "Spark"]),
            )
        }

    def run(self, plan, model, clip, video_vae, audio_vae, seed, steps, attention):
        src = plan["clip"]
        frames = src["frames"]
        for k, portrait in enumerate(plan["portraits"]):
            mask = plan["masks"][k]
            if not mask.any():
                continue
            nodes.before_node_execution()
            LOG.info("SNN: repairing reference %d in a separate H3 pass.", k + 1)
            edit = Track().run(
                dict(src, frames=frames), "Face • all sizes", "face", 0, 0.35, 1, 2, 1.0, mask
            )[0]
            c, z, t = EditEncode().run(
                edit,
                portrait,
                clip,
                video_vae,
                audio_vae,
                "Restore this face. Preserve gaze, expression, lip movement and foreground occlusion.",
                "Balanced",
                "match",
            )
            latent = Sample().run(
                model, c, z, seed + k, steps, attention, 1.0, 25.0, 0.2, 12.0, 3.0, "Beta 0.5 / 0.7"
            )[0]
            frames = Decode().run(latent, t, video_vae, audio_vae)[0]
            del edit, c, z, t, latent
        return (frames, src["audio"])


def k6():
    needed = ["Kandinsky6SRVAELoader", "Kandinsky6LatentUpscalerLoader", "Kandinsky6VSRUpscale"]
    if any(n not in nodes.NODE_CLASS_MAPPINGS for n in needed):
        raise RuntimeError(
            "Install the numbered Kandinsky6 SR release through Manager and restart ComfyUI, or set background to Preserve."
        )

    def path(sub):
        return req("diffusion_models", f"{BUNDLE}/{sub}/diffusion_pytorch_model.safetensors")

    vae_cls, loader_cls, sr_cls = [nodes.NODE_CLASS_MAPPINGS[n] for n in needed]
    model = nodes.UNETLoader().load_unet(path("transformer"), "default")[0]
    vae = vae_cls().load_vae(path("vae"), vae_backend="split_eager", low_vram_conv=True)[0]
    up = loader_cls().load_latent_upscaler(path("latent_upscaler"), "2x")[0]

    def upscale(chunk, seed):
        return sr_cls().upscale(
            sr_model=model,
            sr_vae=vae,
            images=chunk,
            seed=seed,
            steps=2,
            tiles_batch_size=1,
            scale="2x",
            frame_rate=24.0,
            latent_upscaler=up,
            use_nabla=True,
            module_offload=True,
        )[0]

    return upscale


class Background(Node):
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": dict(
                images=("IMAGE",),
                plan=("SNN_CAST",),
                background=options(["Preserve", "Kandinsky 6 SR"]),
                seed=number(43, 0, 2**32 - 1),
            )
        }

    def run(self, images, plan, background, seed):
        masks = plan["masks"]
        if background == "Preserve" or not masks[3].any():
            return (images,)
        up = k6()
        source = plan["clip"]["frames"]
        if len(images) != len(source):
            raise ValueError("Run background repair before interpolation on the same take.")
        out = images.clone()
        # One-frame halos, 49-frame chunks (6 * 8 + 1); retain only centre frames.
        for start in range(0, len(images), 47):
            end = min(start + 47, len(images))
            if not masks[3, start:end].any():
                continue
            nodes.before_node_execution()
            indices = torch.arange(start - 1, start + 48).clamp(0, len(source) - 1)
            pred = up(source[indices], seed + start)
            if len(pred) < end - start + 1:
                raise RuntimeError("Incompatible Kandinsky output frame count.")
            for j in range(start, end):
                if not masks[3, j].any():
                    continue
                h, w = images.shape[1:3]
                patch = pred[j - start + 1 : j - start + 2].movedim(-1, 1).float().cpu()
                alpha = media.soften(masks[3, j : j + 1].float(), 2)[:, None]
                alpha *= 1.0 - media.dilate(masks[:3, j].amax(0)[None].float(), 4)[:, None]
                a = F.interpolate(alpha, (h, w), mode="bilinear", align_corners=False)[0].movedim(0, -1)
                upscaled = F.interpolate(patch, (h, w), mode="bilinear", align_corners=False)[0].movedim(
                    0, -1
                )
                out[j].lerp_(upscaled.to(out), a.to(out))
        return (out,)
