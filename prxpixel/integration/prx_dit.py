"""Comfy-shaped wrapper around ``PRXTransformer2DModel``.

Comfy's ``BaseModel`` constructs the inner diffusion model with
``(device, dtype, operations, **unet_config)`` and calls it with
``(x, timesteps, context, control, transformer_options, **extra_conds)``,
then runs the result through ``model_sampling.calculate_denoised``.

We **inherit** from ``PRXTransformer2DModel`` so the published safetensors keys
map straight into our state_dict. The Comfy ``forward`` is overridden here:

  * Comfy passes ``timesteps = sigma * 1000``; the upstream net wants ``t in (0,1]``.
  * The net predicts the clean image ``x0``; flow sampling needs a velocity. We
    convert exactly as the diffusers pixel pipeline does:
    ``v = (x - x0) / clamp(t, 0.05)``. With ``ModelType.FLOW`` (the ``CONST``
    sampling mixin), ``calculate_denoised = x - v*sigma`` then recovers ``x0`` and
    the Euler step reproduces ``FlowMatchEulerDiscreteScheduler`` exactly.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

from ..model.transformer import PRXTransformer2DModel

# x0 -> velocity divisor floor (matches pipeline_prx_pixel.py: clamp(t/1000, min=0.05)).
_T_FLOOR = 0.05


class PRXPixelDiT(PRXTransformer2DModel):
    def __init__(
        self,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        operations: Any = None,
        **unet_config: Any,
    ) -> None:
        # Strip Comfy routing markers; the pixel config lives in the parent defaults.
        unet_config = {k: v for k, v in unet_config.items() if k != "image_model"}
        for ignore in ("disable_unet_model_creation", "dtype"):
            unet_config.pop(ignore, None)

        super().__init__(device=device, dtype=dtype, operations=operations, **unet_config)

        if dtype is not None:
            self.to(dtype)
        self.dtype = dtype or torch.bfloat16

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        control: Any = None,
        transformer_options: Optional[dict] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if context is None:
            raise ValueError("PRXPixelDiT requires context (Qwen3-VL text features); got None.")

        t_cont = (timesteps.to(x.dtype) / 1000.0).reshape(-1)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=x.device).bool()

        x0 = super().forward(
            hidden_states=x,
            timestep=t_cont,
            encoder_hidden_states=context,
            attention_mask=attention_mask,
        )

        denom = t_cont.clamp(min=_T_FLOOR).reshape(-1, *([1] * (x.dim() - 1)))
        return (x - x0) / denom
