"""ComfyUI extension entrypoint for ComfyUI-PRXPixel.

Installs the PRXPixel integration hooks at import time (before Comfy scans for
checkpoints) so a PRXPixel transformer in ``models/diffusion_models/`` and the
Qwen3-VL encoder in ``models/text_encoders/`` are recognized by the stock
``UNETLoader`` / ``CLIPLoader``. Exposes the two PRXPixel-specific nodes.
"""

from comfy_api.latest import ComfyExtension, io

from .prxpixel.integration import register as register_prxpixel
from .prxpixel.nodes import NODE_CLASSES

# Idempotent: hooks must be live before Comfy's startup checkpoint scan so the
# transformer shows up in the UNETLoader dropdown on first launch.
register_prxpixel()


class PRXPixelExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(NODE_CLASSES)


async def comfy_entrypoint() -> ComfyExtension:
    return PRXPixelExtension()
