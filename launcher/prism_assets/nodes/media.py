"""Clip alignment, masked region geometry, finishing and bounded MP4 export."""

from fractions import Fraction
import math
import av
import torch
import torch.nn.functional as F

FPS = 24
CANVASES = {
    "Portrait  ·  768 × 1040": (768, 1040),
    "Vertical  ·  768 × 1344": (768, 1344),
    "Landscape  ·  1344 × 768": (1344, 768),
    "Square  ·  896 × 896": (896, 896),
    "Draft  ·  512 × 704": (512, 704),
}


def aligned(n):
    return 5 + 17 * max(0, math.ceil((n - 5) / 17))


def pad_end(x, n):
    if len(x) < 1:
        raise ValueError("The clip has no frames.")
    return x[:n] if len(x) >= n else torch.cat([x, x[-1:].expand(n - len(x), *x.shape[1:])])


def audio_window(a, n):
    if not a or a.get("waveform") is None or not a["waveform"].numel():
        return None
    sr = int(a["sample_rate"])
    count = round(n * sr / FPS)
    wav = a["waveform"][:1, :, :count].cpu().float()
    return dict(sample_rate=sr, waveform=F.pad(wav, (0, count - wav.shape[-1])))


def _read_scaled(section, duration, short_edge):
    # Use the pinned decoder iterator to avoid holding full-resolution or 60 fps originals in RAM.
    # Fall back to the public component API on other ComfyUI versions.
    import inspect
    import numpy as np
    from collections import deque
    from comfy_api.latest._input_impl.video_types import last_decodable_audio_stream

    if tuple(inspect.signature(section._decode_frames).parameters) != (
        "container",
        "video_stream",
        "audio_stream",
        "audio_frames",
        "alphas",
    ):
        return None
    with av.open(section.get_stream_source()) as container:
        vs = container.streams.video[0]
        if not vs.average_rate:
            return None
        vs.thread_type = "AUTO"
        sound = last_decodable_audio_stream(container)
        pcm = []
        fps = float(vs.average_rate)
        limit = round(duration * FPS)
        written = decoded = 0
        out = last = None
        for image in section._decode_frames(container, vs, sound, pcm, deque(maxlen=1)):
            decoded += 1
            if written >= limit:
                continue
            if out is None:
                h, w = image.shape[:2]
                scale = min(short_edge / min(w, h), math.sqrt((short_edge**2 * 1.75) / (w * h)))
                w1, h1 = [max(32, 32 * round(x * scale / 32)) for x in (w, h)]
                out = torch.empty((limit, h1, w1, 3), device="cpu", dtype=torch.float32)
            if round(written * fps / FPS) > decoded - 1:
                continue
            b = torch.from_numpy(np.ascontiguousarray(image[..., :3]))[None].float()
            last = (
                F.interpolate(
                    b.movedim(-1, 1), (h1, w1), mode="bilinear", align_corners=False, antialias=True
                )[0]
                .movedim(0, -1)
                .clamp_(0, 1)
            )
            while written < limit and round(written * fps / FPS) <= decoded - 1:
                out[written] = last
                written += 1
        n = min(limit, round(decoded * FPS / fps))
        if n < 5 or last is None:
            raise ValueError("Select at least five frames at 24 fps.")
        if written < n:
            out[written:n] = last
        audio = None
        if pcm and sound is not None:
            audio = {
                "waveform": torch.from_numpy(np.concatenate(pcm, axis=1))[None],
                "sample_rate": sound.sample_rate,
            }
        return {"frames": out[:n], "audio": audio_window(audio, n), "count": n}


def source(video, start, seconds, short_edge):
    # Clip before decoding. Respect rotation, trim, stream offset and audio in ComfyUI's video input.
    duration = video.get_duration()
    if start >= duration:
        raise ValueError("Start time falls outside the video.")
    section = video.as_trimmed(
        start_time=start, duration=min(seconds, duration - start), strict_duration=False
    )
    if section is None:
        raise ValueError("Could not read the selected time range.")
    if hasattr(section, "_decode_frames") and hasattr(section, "get_stream_source"):
        try:
            result = _read_scaled(section, min(seconds, duration - start), short_edge)
        except ImportError:
            result = None
        if result is not None:
            return result
    part = section.get_components()
    f = part.images
    fps = float(part.frame_rate)
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("Source frame rate is invalid.")
    n = min(round(seconds * FPS), round(len(f) * FPS / fps), round((duration - start) * FPS))
    if n < 5:
        raise ValueError("Select at least five frames at 24 fps.")
    h, w = f.shape[1:3]
    scale = min(short_edge / min(w, h), math.sqrt((short_edge**2 * 1.75) / (w * h)))
    w1, h1 = [max(32, 32 * round(x * scale / 32)) for x in (w, h)]
    indices = (torch.arange(n, dtype=torch.float64) * fps / FPS).round().long().clamp_max(len(f) - 1)
    out = torch.empty((n, h1, w1, 3), dtype=torch.float32, device="cpu")
    for pos in range(0, n, 4):
        b = f.index_select(0, indices[pos : pos + 4].to(f.device))[..., :3].float()
        b = F.interpolate(b.movedim(-1, 1), (h1, w1), mode="bilinear", align_corners=False, antialias=True)
        out[pos : pos + len(b)] = b.movedim(1, -1).clamp_(0, 1).cpu()
    return {"frames": out, "audio": audio_window(part.audio, n), "count": n}


def dilate(mask, px):
    if not px:
        return mask
    val = F.max_pool2d(mask[:, None], (1, 2 * px + 1), 1, (0, px))
    return F.max_pool2d(val, (2 * px + 1, 1), 1, (px, 0))[:, 0]


def soften(mask, feather):
    if not feather:
        return mask
    r = feather
    return F.avg_pool2d(
        F.avg_pool2d(mask[:, None], (1, 2 * r + 1), 1, (0, r), count_include_pad=False),
        (2 * r + 1, 1),
        1,
        (r, 0),
        count_include_pad=False,
    )[:, 0]


def temporal_mask(mask, latent, counts):
    # The H3 causal VAE's first latent covers one frame. Uniform temporal pooling shifts the mask.
    _, _, t, h, w = latent.shape
    widths = [counts[i % len(counts)] for i in range(t)]
    if sum(widths) != len(mask):
        raise ValueError(f"VAE cadence mismatch: {len(mask)} frames, {t} H3 tokens.")
    cells = F.adaptive_max_pool2d(mask[:, None], (h, w))[:, 0]
    return torch.stack([b.amax(0) for b in cells.split(widths)])[None, None].to(latent.device)


def face_regions(mask, max_fraction, crop_factor=2.6):
    # Per-shot medians prevent abrupt motion at a cut from moving the crop across the frame.
    h, w = mask.shape[1:]
    boxes = []
    for m in mask:
        ys = torch.where(m.amax(1) > 0.5)[0]
        xs = torch.where(m.amax(0) > 0.5)[0]
        if not len(xs) or not len(ys):
            boxes.append(None)
            continue
        size = max(int(xs[-1] - xs[0] + 1), int(ys[-1] - ys[0] + 1))
        if size > min(h, w) * max_fraction:
            boxes.append(None)
            continue
        boxes.append(
            (
                int(xs[0] + xs[-1]) / 2,
                int(ys[0] + ys[-1]) / 2,
                min(w, h, max(64, round(size * crop_factor))),
            )
        )
    if not any(boxes):
        raise ValueError(
            "No small face on the selected track. Check the mask or raise the face size limit."
        )
    result = []
    for i, b in enumerate(boxes):
        if not b:
            result.append(None)
            continue
        nearby = [x for x in boxes[max(0, i - 2) : i + 3] if x and math.dist(b[:2], x[:2]) < b[2] * 0.22]
        x, y, s = [round(sum(v) / len(v)) for v in zip(*nearby)]
        result.append((min(max(x - s // 2, 0), w - s), min(max(y - s // 2, 0), h - s), s))
    return result


def crop_track(frames, mask, boxes, side=512):
    crops = frames.new_zeros((len(frames), side, side, 3))
    masks = mask.new_zeros((len(mask), side, side))
    prev = next(b for b in boxes if b)
    for i, box in enumerate(boxes):
        x, y, s = prev = box or prev
        b = frames[i : i + 1, y : y + s, x : x + s].movedim(-1, 1)
        crops[i] = (
            F.interpolate(b, (side, side), mode="bicubic", align_corners=False)[0]
            .movedim(0, -1)
            .clamp_(0, 1)
        )
        if box:
            masks[i] = F.interpolate(
                mask[i : i + 1, None, y : y + s, x : x + s],
                (side, side),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
    return crops, masks


def composite(edit, decoded):
    frames, mask, boxes = edit["frames"], edit["alpha"], edit.get("boxes")
    if len(decoded) < len(frames):
        raise ValueError("H3 returned a shorter clip than requested.")
    out = torch.empty_like(frames)
    if boxes is None:
        if decoded.shape[1:3] != frames.shape[1:3]:
            raise ValueError("Source and generated canvas sizes differ.")
        for i in range(0, len(frames), 8):
            f = frames[i : i + 8]
            out[i : i + 8] = torch.lerp(
                f, decoded[i : i + len(f), ..., :3].to(f), mask[i : i + len(f), ..., None]
            )
    else:
        out.copy_(frames)
        for i, box in enumerate(boxes):
            if box:
                x, y, s = box
                d = F.interpolate(
                    decoded[i : i + 1].movedim(-1, 1), (s, s), mode="bicubic", align_corners=False
                )[0].movedim(0, -1)
                a = mask[i, y : y + s, x : x + s, None]
                patch = out[i, y : y + s, x : x + s]
                patch.lerp_(d.to(patch).clamp_(0, 1), a)
    return out


# Parameters from the public HERO clip. These operations are our interpretation of the look.
FADED = dict(
    fade=0.35,
    contrast=-0.05,
    temperature=0.08,
    saturation=-0.15,
    grain=0.35,
    grain_size=0.45,
    halation=0.35,
    vignette=0.25,
)


def grade(x, look, amount, seed):
    if not amount or look == "Clean":
        return x
    p = (
        FADED
        if look == "Faded film"
        else dict(
            fade=0.04,
            contrast=0.06,
            temperature=0.025,
            saturation=0.035,
            grain=0.1,
            grain_size=0.2,
            halation=0.12,
            vignette=0.08,
        )
    )
    h, w = x.shape[1:3]
    y = (x - 0.5) * (1 + p["contrast"]) + 0.5
    lum = (y * x.new_tensor([0.2126, 0.7152, 0.0722])).sum(-1, keepdim=True)
    y = torch.lerp(lum, y, 1 + p["saturation"])
    y = y + x.new_tensor([1.0, 0.2, -1.0]) * p["temperature"] * 0.16
    y = y * (1 - p["fade"] * 0.21) + p["fade"] * 0.135
    yy = torch.linspace(-1, 1, h, device=x.device)[:, None]
    xx = torch.linspace(-1, 1, w, device=x.device)[None, :]
    y = y * (1 - (yy.square() + xx.square())[..., None] * p["vignette"] * 0.28)
    bright = (lum - 0.72).clamp_min(0).movedim(-1, 1)
    haze = F.avg_pool2d(bright, 8, 8, ceil_mode=True)
    halo = F.interpolate(F.avg_pool2d(haze, 5, 1, 2), (h, w), mode="bilinear", align_corners=False)
    y = y + halo.movedim(1, -1) * x.new_tensor([0.6, 0.18, 0.04]) * p["halation"]
    gen = torch.Generator(device=x.device).manual_seed(seed % (2**63 - 1))
    fine = torch.randn((len(x), 1, h, w), generator=gen, device=x.device)
    soft = F.avg_pool2d(fine, 3, 1, 1) * 3
    y = y + torch.lerp(fine, soft, p["grain_size"]).movedim(1, -1) * (0.032 * p["grain"])
    return torch.lerp(x, y, amount).clamp_(0, 1)


def retime(frames, fps, interpolator=None, batch=4):
    # For 60 fps sample every second output of a 5x interpolation. Carry boundary frames exactly once.
    if fps == FPS:
        for i in range(0, len(frames), batch):
            yield frames[i : i + batch]
        return
    scale = fps // math.gcd(FPS, fps)
    stride = FPS // math.gcd(FPS, fps)
    count = round(len(frames) * fps / FPS)
    emitted = 0
    for i in range(0, len(frames) - 1, batch):
        inp = frames[i : i + batch + 1]
        mids = interpolator(inp, scale)
        if len(mids) != (len(inp) - 1) * scale + 1:
            raise RuntimeError("Unexpected frame count from the interpolation model.")
        part = mids[(-i * scale) % stride : -1 : stride]
        emitted += len(part)
        if len(part):
            yield part
    if emitted < count:
        yield frames[-1:].expand(count - emitted, *frames.shape[1:])


def mux(path, frames, fps, audio, crf, metadata=None):
    """Streaming encode. Frame batches never have to fit in GPU memory together."""
    with av.open(
        str(path), "w", format="mp4", options={"movflags": "+use_metadata_tags+faststart"}
    ) as file:
        if metadata:
            file.metadata.update(metadata)
        out = file.add_stream("libx264", rate=fps)
        out.codec_context.pix_fmt = "yuv420p"
        out.codec_context.options = {"crf": str(crf), "preset": "fast"}
        out.time_base = Fraction(1, fps)
        audio_iter = None
        if audio is not None:
            sr = audio["sample_rate"]
            pcm = audio["waveform"][0, :2].cpu().float().contiguous().clamp(-1, 1)
            layout = "mono" if pcm.shape[0] == 1 else "stereo"
            stream = file.add_stream("aac", rate=48000)
            stream.codec_context.layout = layout
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=48000)

            def write_audio(until):
                nonlocal cursor
                while cursor < min(pcm.shape[1], until):
                    part = pcm[:, cursor : cursor + 1024].contiguous().numpy()
                    a = av.AudioFrame.from_ndarray(part, format="fltp", layout=layout)
                    a.sample_rate = sr
                    a.time_base = Fraction(1, sr)
                    a.pts = cursor
                    for fr in resampler.resample(a):
                        for packet in stream.encode(fr):
                            file.mux(packet)
                    cursor += part.shape[1]

            cursor = 0
            audio_iter = write_audio
        seen = 0
        for batch in frames:
            pixels = (batch.detach().clamp(0, 1) * 255).round().to(dtype=torch.uint8, device="cpu").numpy()
            if seen == 0:
                out.codec_context.height, out.codec_context.width = pixels.shape[1:3]
            for image in pixels:
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame.pts = seen
                frame.time_base = Fraction(1, fps)
                for packet in out.encode(frame):
                    file.mux(packet)
                seen += 1
                if audio_iter:
                    audio_iter(round(seen * sr / fps))
        if not seen:
            raise ValueError("No video frames to save.")
        for packet in out.encode():
            file.mux(packet)
        if audio_iter:
            for a in resampler.resample(None):
                for packet in stream.encode(a):
                    file.mux(packet)
            for packet in stream.encode():
                file.mux(packet)
    return seen
