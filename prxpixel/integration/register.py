"""Idempotent registration of the PRXPixel integration.

Called once at extension load. Installs:
  * the ``detect_unet_config`` patch so stock ``UNETLoader`` routes the PRXPixel
    transformer to ``PRXPixelModel``;
  * the ``load_text_encoder_state_dicts`` patch so stock ``CLIPLoader`` routes the
    Qwen3-VL encoder to our CLIP wrapper;
  * the ``PRXPixel`` entry into ``comfy.supported_models.models``.
"""

from __future__ import annotations

import comfy.supported_models

from .. import log
from . import detection
from .clip import install_clip_hook
from .supported import PRXPixel


def register() -> None:
    """Idempotent. Safe to call on every extension load / dev reload."""
    detection.install()
    install_clip_hook()

    models = comfy.supported_models.models
    if PRXPixel not in models:
        models.insert(0, PRXPixel)
        log(f"registered PRXPixel in supported_models (total: {len(models)} entries)")
    else:
        log("PRXPixel already registered in supported_models")
