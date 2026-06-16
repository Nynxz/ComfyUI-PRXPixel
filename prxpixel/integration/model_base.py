"""``BaseModel`` subclass wiring ``PRXPixelDiT`` into Comfy sampling.

``ModelType.FLOW`` selects ``ModelSamplingDiscreteFlow`` + the ``CONST`` mixin.
The ``shift`` and ``noise_scale`` come from ``PRXPixel.sampling_settings`` — the
``CONST.noise_scaling`` already starts sampling from ``randn * noise_scale``,
which is how PRXPixel's ``noise_scale=2.0`` is honored with the stock KSampler.
"""

from __future__ import annotations

import comfy.conds
import comfy.model_base

from .prx_dit import PRXPixelDiT


class PRXPixelModel(comfy.model_base.BaseModel):
    def __init__(self, model_config, model_type=comfy.model_base.ModelType.FLOW, device=None) -> None:
        super().__init__(model_config, model_type, device=device, unet_model=PRXPixelDiT)

    def extra_conds(self, **kwargs):
        # super() wraps cross_attn as CONDCrossAttn (3D text features, fixed 256 len).
        out = super().extra_conds(**kwargs)

        attention_mask = kwargs.get("attention_mask", None)
        if attention_mask is not None:
            out["attention_mask"] = comfy.conds.CONDRegular(attention_mask)

        return out
