"""Pixel-space latent format for PRXPixel.

PRXPixel has no VAE: the "latent" is the RGB image itself in ``[-1, 1]``.
Comfy already ships exactly this shape as ``ChromaRadiance`` (3 channels, no
spatial compression, identity in/out). We subclass it for a clear name.
"""

from __future__ import annotations

import comfy.latent_formats


class PRXPixelLatent(comfy.latent_formats.ChromaRadiance):
    latent_channels = 3
    spacial_downscale_ratio = 1
