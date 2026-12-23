"""OpenJutsu motion normals. Installed only when FastForks is selected."""
from pathlib import Path

import fastforks
import folder_paths
import torch
from comfy import model_management as mm
from comfy.utils import ProgressBar


class DSNNFastForksNormals:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    CATEGORY = "DSNN/OpenJutsu"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "normals"

    @torch.inference_mode()
    def normals(self, image):
        weights = (Path(folder_paths.models_dir) / "annotators/JUGGHM/Metric3D"
                   / "metric_depth_vit_large_800k.pth")
        if not weights.is_file():
            raise RuntimeError("Select FastForks in Openjutsu-Genjutsu Testing and reinstall.")
        device = mm.get_torch_device()
        mm.free_memory(5 * 1024**3, device)
        model = fastforks.load("metric3d-vit-large", weights=weights, device=device, mode="auto")
        progress = ProgressBar(len(image))
        # Keep the whole clip off the GPU. Match controlnet_aux's inverted
        # Metric3D RGB normal encoding, not the FastForks display convention.
        output = torch.empty((*image.shape[:3], 3), dtype=torch.float32, device="cpu")
        try:
            for index in range(0, len(image), 2):
                mm.throw_exception_if_processing_interrupted()
                frames = image[index:index + 2, :, :, :3].movedim(-1, 1).contiguous()
                normals = model(frames).normals
                if normals is None or normals.shape != output[index:index + 2].shape:
                    raise RuntimeError("FastForks did not return frame-sized RGB normals.")
                rgb = (torch.nan_to_num(normals).clamp(-1, 1) * 127 + 128).to(torch.uint8)
                output[index:index + 2].copy_((255 - rgb).float().div_(255))
                del normals, frames, rgb
                progress.update_absolute(min(index + 2, len(image)))
        finally:
            del model
            mm.soft_empty_cache()
        return (output,)


NODE_CLASS_MAPPINGS = {"DSNNFastForksNormals": DSNNFastForksNormals}
NODE_DISPLAY_NAME_MAPPINGS = {"DSNNFastForksNormals": "FastForks · Metric3D Large normals"}
