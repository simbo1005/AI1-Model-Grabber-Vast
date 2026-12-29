"""SNN Prism Studio for ComfyUI."""

from .studio import Unpack, Source, Track, Review, Encode, EditEncode, Sample, Decode, Relay, Save
from .cast import CastPlan, CastRepair, Background

_NODES = {
    "CastPlan": (CastPlan, "Reference matching"),
    "CastRepair": (CastRepair, "Character repair"),
    "Background": (Background, "Background faces"),
    "Unpack": (Unpack, "Clip components"),
    "Source": (Source, "Source cut · 24 fps"),
    "Track": (Track, "Subject tracker · SAM 3.1"),
    "Review": (Review, "Mask contact sheet"),
    "Encode": (Encode, "Scene & references"),
    "EditEncode": (EditEncode, "Masked performance"),
    "Sample": (Sample, "PRISM · Euler & attention"),
    "Decode": (Decode, "Decode & restore"),
    "Relay": (Relay, "RelayVSR · 2× finish"),
    "Save": (Save, "Film grade & MP4"),
}
NODE_CLASS_MAPPINGS = {"SNNPrism" + k: v[0] for k, v in _NODES.items()}
NODE_DISPLAY_NAME_MAPPINGS = {"SNNPrism" + k: "SNN  /  " + v[1] for k, v in _NODES.items()}
