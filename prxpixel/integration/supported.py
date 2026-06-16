"""``supported_models.BASE`` entry that UNETLoader matches against for PRXPixel."""

from __future__ import annotations

import torch

import comfy.supported_models_base

from .latent import PRXPixelLatent
from .model_base import PRXPixelModel


class PRXPixel(comfy.supported_models_base.BASE):
    """Photoroom PRXPixel (~7B pixel-space DiT) supported-models entry."""

    unet_config = {
        "image_model": "prxpixel",
    }

    unet_extra_config = {}

    latent_format = PRXPixelLatent

    # Static flow shift = 3.0 (scheduler_config.json). noise_scale = 2.0 makes
    # CONST.noise_scaling start sampling from randn * 2.0 (PRXPixel trains with a
    # non-unit initial-noise scale). multiplier = num_train_timesteps = 1000.
    sampling_settings = {
        "shift": 3.0,
        "multiplier": 1000,
        "noise_scale": 2.0,
    }

    supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]

    memory_usage_factor = 2.7

    vae_key_prefix = ["vae."]
    text_encoder_key_prefix = ["text_encoders."]

    def get_model(self, state_dict, prefix="", device=None):
        return PRXPixelModel(self, device=device)

    def clip_target(self, state_dict={}):
        # The Qwen3-VL encoder is routed by the CLIPLoader hook (register.py).
        return None
