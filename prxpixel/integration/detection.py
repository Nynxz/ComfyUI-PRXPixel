"""Monkey-patch ``comfy.model_detection.detect_unet_config`` to recognize PRXPixel.

PRXPixel's pixel-space transformer is uniquely identified by the bottleneck
``img_in.0.weight`` plus the ``resolution_embedder`` (the generic VAE-latent PRX
has a single ``img_in.weight`` and no resolution embedder). Detection is
additive: if the keys don't match we delegate to the original detector.
"""

from __future__ import annotations

import comfy.model_detection

from .. import log

_ORIGINAL_DETECT = comfy.model_detection.detect_unet_config


def _detect_prxpixel(state_dict, key_prefix) -> dict | None:
    keys = state_dict.keys() if not isinstance(state_dict, (set, list)) else state_dict
    probe_attn = f"{key_prefix}blocks.0.attention.img_qkv_proj.weight"
    probe_bottleneck = f"{key_prefix}img_in.0.weight"
    probe_res = f"{key_prefix}resolution_embedder.mlp.in_layer.weight"
    if probe_attn in keys and probe_bottleneck in keys and probe_res in keys:
        return {"image_model": "prxpixel"}
    return None


def _patched_detect_unet_config(state_dict, key_prefix, metadata=None):
    match = _detect_prxpixel(state_dict, key_prefix)
    if match is not None:
        log("model detection: matched PRXPixel")
        return match
    return _ORIGINAL_DETECT(state_dict, key_prefix, metadata=metadata)


def install() -> None:
    if getattr(comfy.model_detection.detect_unet_config, "_prxpixel_patched", False):
        return
    _patched_detect_unet_config._prxpixel_patched = True  # type: ignore[attr-defined]
    comfy.model_detection.detect_unet_config = _patched_detect_unet_config
    log("model detection hook installed (UNETLoader will auto-route PRXPixel transformers)")
