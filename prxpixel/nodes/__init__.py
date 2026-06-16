"""PRXPixel adds no custom nodes — the whole workflow uses stock ComfyUI nodes.

The model + Qwen3-VL encoder register into ComfyUI (see ``prxpixel.integration``)
so they load via stock **Load Diffusion Model** / **Load CLIP**. Pixel-space
generation uses the built-in **Load VAE -> pixel_space** + **VAE Decode**, and the
starting canvas comes from the built-in **EmptyChromaRadianceLatentImage**.
"""

NODE_CLASSES: tuple = ()

__all__ = ["NODE_CLASSES"]
