"""ComfyUI-PRXPixel — Photoroom prxpixel-t2i (pixel-space DiT + Qwen3-VL) for ComfyUI."""

from __future__ import annotations

import logging

_LOGGER = logging.getLogger("PRXPixel")


def log(msg: str) -> None:
    _LOGGER.info("[PRXPixel] %s", msg)
