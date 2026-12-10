"""Full-frame still-image path for the RelayFlash revision shipped in SNN KRAST."""
import hashlib
import inspect
import logging
from functools import wraps
from textwrap import dedent

import torch
import torch.nn.functional as F

# Source of the five methods whose mathematics/control flow are reproduced here.
# ComfyUI 989d93d0. Leave other implementations in control of their own decode.
SOURCE_DIGEST = "64d5eaaa9ecd532c6c2b670baeee6e0dcfbd961ee5db2d3e6b1b66c3b093004c"
TOKEN_CHUNK = 8192
MIN_TOKENS = 65536
NODE_CLASS_MAPPINGS = {}


class _PhotoCondition:
    def __init__(self, latent):
        self.latent = latent


def _finish_block(block, hidden, update):
    hidden.add_(update)
    # Norms and projections act on channels independently for every position.
    # Attention has already seen the complete 2D grid.
    for part in hidden.split(TOKEN_CHUNK, dim=1):
        part.add_(block.feed_forward(block.feed_forward_norm(part)))


def _photo_frame(model, lr, dtype, freqs, latent, detail, ops, check_interrupt):
    height, width = latent.shape[-2:]
    cond = model.condition_encoder(latent) + ops.cast_to_input(model.condition_type_embedding, latent)
    video = model.lr_encoder(lr.to(dtype))
    video = video + ops.cast_to_input(model.video_type_embedding, video)

    for block in model.backbone.blocks:
        check_interrupt()
        # The two endpoints of a still frame are the very same keyframe.
        # Produce its K/V at this layer and retain both entries in attention.
        delta, kv = block.attention.condition(block.attention_norm(cond), freqs, height, width)
        _finish_block(block, cond, delta)
        del delta
        delta = block.attention.video(block.attention_norm(video), freqs, freqs,
                                      height, width, (kv, kv), None)[0]
        del kv
        _finish_block(block, video, delta)
        del delta

    del cond
    image = F.interpolate(lr, scale_factor=model.upscale_factor, mode="bicubic", align_corners=False)
    # Each head token projects to its own 16x16 output patch. Keep the same
    # global coordinates and bound the temporary Linear and pixel_shuffle outputs.
    rows = max(1, TOKEN_CHUNK // width)
    for y in range(0, height, rows):
        check_interrupt()
        end = min(y + rows, height)
        projected = model.residual_projection(model.spatial_head(video[:, y * width:end * width]))
        residual = F.pixel_shuffle(projected.transpose(1, 2).reshape(lr.shape[0], 768, end - y, width), 16)
        if detail != 1.0:
            residual.mul_(detail)
        promoted = torch.promote_types(image.dtype, residual.dtype)
        if image.dtype != promoted:
            image = image.to(promoted)
        image[:, :, y * 16:end * 16].add_(residual)
        del projected, residual
    return image, None


def _decode_photo(model, x, images, output, detail, mm, utils):
    shape = model.decode_output_shape(x.shape, images)
    if output is None:
        output = torch.empty(shape, device=mm.intermediate_device())
    h, w = x.shape[-2:]
    in_h, in_w = images.shape[1:3]
    lr = images.to(x.device)[..., :3].movedim(-1, 1) * 2.0 - 1.0
    lr = F.pad(lr, (0, w * model.latent_stride - in_w, 0, h * model.latent_stride - in_h),
               mode="replicate")
    freqs = model.grid_rope(0, h, w, x.device)
    progress = utils.ProgressBar(1)
    mm.throw_exception_if_processing_interrupted()
    # Go through the instance method so LC's detail/colour processing still runs.
    decoded, _ = model.decode_frame(lr, x.dtype, freqs, freqs, _PhotoCondition(x[:, :, 0]), None, detail)
    for y in range(0, shape[-2], 128):
        mm.throw_exception_if_processing_interrupted()
        end = min(y + 128, shape[-2])
        pixels = decoded[:, :, y:end, :shape[-1]].add_(1.0).div_(2.0).clamp_(0, 1)
        output[:, :, 0, y:end, :].copy_(pixels)
    progress.update(1)
    return output


def _eligible(model, x, images):
    override = vars(model).get("decode_frame")
    if override is not None:
        code = getattr(override, "__code__", None)
        if (code is None or code.co_qualname != "_softened.__enter__.<locals>.<lambda>"
                or code.co_filename.replace("\\", "/").rsplit("/", 1)[-1] != "lc_relay_vsr.py"):
            return False
    return (not torch.is_grad_enabled() and x.device.type == "cuda"
            and model.upscale_factor == 4 and x.ndim == 5 and x.shape[0] == x.shape[2] == 1
            and images is not None and images.ndim == 4 and images.shape[0] == 1
            and x.shape[-2] * x.shape[-1] >= MIN_TOKENS)


def install(vsr, mm, utils, ops):
    cls = vsr.RelayFlash
    decode = cls.decode
    if getattr(decode, "_dsnn_full_frame", False):
        return True
    frame = cls.decode_frame
    methods = [decode, frame, cls.prepare_condition, vsr.RelayFlashBlock.condition, vsr.RelayFlashBlock.video]
    try:
        source = "\n".join(dedent(inspect.getsource(m)).strip() for m in sorted(methods, key=lambda m: m.__qualname__))
    except (OSError, TypeError):
        source = ""
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_DIGEST:
        logging.warning("DSNN RelayVSR: unrecognized decoder source; using the installed decoder.")
        return False

    @wraps(frame)
    def photo_frame(self, lr, dtype, freqs, freqs_past, condition, history, detail):
        if isinstance(condition, _PhotoCondition):
            return _photo_frame(self, lr, dtype, freqs, condition.latent, detail, ops,
                                mm.throw_exception_if_processing_interrupted)
        return frame(self, lr, dtype, freqs, freqs_past, condition, history, detail)

    @wraps(decode)
    def photo_decode(self, x, lq_images=None, output_buffer=None, detail=1.0):
        if type(self) is cls and _eligible(self, x, lq_images):
            logging.info("DSNN RelayVSR: full-frame photo decode for %dx%d input (4x).",
                         lq_images.shape[2], lq_images.shape[1])
            return _decode_photo(self, x, lq_images, output_buffer, detail, mm, utils)
        return decode(self, x, lq_images=lq_images, output_buffer=output_buffer, detail=detail)

    photo_decode._dsnn_full_frame = True
    cls.decode_frame = photo_frame
    cls.decode = photo_decode
    logging.info("DSNN RelayVSR: full-frame photo decoder installed.")
    return True


def register():
    from comfy import model_management, ops, utils
    from comfy.ldm.wan import model_vsr

    install(model_vsr, model_management, utils, ops)
