"""From-scratch port of Photoroom's ``PRXTransformer2DModel`` (pixel-space variant).

Faithful pure-torch reimplementation of the diffusers
``transformer_prx.py`` on the ``prx-pixel-pipeline`` branch. Parameter names
mirror the diffusers module tree exactly so the published
``transformer/diffusion_pytorch_model.safetensors`` loads with no key remap.

The pixel variant differs from the generic PRX transformer in two ways:
  * ``img_in`` is a 2-layer bottleneck ``Linear(patch_dim -> bottleneck) ->
    Linear(bottleneck -> hidden)`` (no activation between), used because the
    patch dimension (3 * 16*16 = 768) is large.
  * a ``resolution_embedder`` adds a sinusoidal embedding of the latent
    ``(H, W)`` to the timestep vector so modulation is resolution-aware.

The network predicts the clean image ``x0`` (not velocity). The x0->velocity
conversion lives in the comfy wrapper (``integration/prx_dit.py``), not here.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_timestep_embedding(
    timesteps: torch.Tensor,
    embedding_dim: int,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
    scale: float = 1.0,
    max_period: int = 10000,
) -> torch.Tensor:
    """Sinusoidal embedding, matching ``diffusers.models.embeddings.get_timestep_embedding``."""
    assert timesteps.dim() == 1
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb


def get_image_ids(batch_size: int, height: int, width: int, patch_size: int, device) -> torch.Tensor:
    img_ids = torch.zeros(height // patch_size, width // patch_size, 2, device=device)
    img_ids[..., 0] = torch.arange(height // patch_size, device=device)[:, None]
    img_ids[..., 1] = torch.arange(width // patch_size, device=device)[None, :]
    return img_ids.reshape((height // patch_size) * (width // patch_size), 2).unsqueeze(0).repeat(batch_size, 1, 1)


def apply_rope(xq: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    freqs_cis = freqs_cis.to(device=xq.device, dtype=xq_.dtype)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq)


def img2seq(img: torch.Tensor, patch_size: int) -> torch.Tensor:
    b, c, h, w = img.shape
    p = patch_size
    img = img.reshape(b, c, h // p, p, w // p, p)
    img = torch.einsum("nchpwq->nhwcpq", img)
    return img.reshape(b, -1, c * p * p)


def seq2img(seq: torch.Tensor, patch_size: int, shape) -> torch.Tensor:
    h, w = (int(shape[-2]), int(shape[-1]))
    b, _, d = seq.shape
    p = patch_size
    c = d // (p * p)
    seq = seq.reshape(b, h // p, w // p, c, p, p)
    seq = torch.einsum("nhwcpq->nchpwq", seq)
    return seq.reshape(b, c, h, w)


class RMSNorm(nn.Module):
    """RMSNorm with a learned per-channel scale (``elementwise_affine=True``)."""

    def __init__(self, dim: int, eps: float = 1e-6, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype) * self.weight.to(dtype))


# ---------------------------------------------------------------------------
# Embedders
# ---------------------------------------------------------------------------


class PRXEmbedND(nn.Module):
    """Multi-axis rotary positional embedding (no learned params)."""

    def __init__(self, dim: int, theta: int, axes_dim: list[int]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def rope(self, pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
        assert dim % 2 == 0
        # float64 on cpu/cuda (matches diffusers maybe_adjust_dtype_for_device).
        dtype = torch.float32 if pos.device.type == "mps" else torch.float64
        scale = torch.arange(0, dim, 2, dtype=dtype, device=pos.device) / dim
        omega = 1.0 / (theta**scale)
        out = pos.unsqueeze(-1) * omega.unsqueeze(0)
        out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
        out = out.reshape(*out.shape[:-1], 2, 2)
        return out.float()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [self.rope(ids[:, :, i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )
        return emb.unsqueeze(1)


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, ops=nn, device=None, dtype=None):
        super().__init__()
        self.in_layer = ops.Linear(in_dim, hidden_dim, bias=True, device=device, dtype=dtype)
        self.silu = nn.SiLU()
        self.out_layer = ops.Linear(hidden_dim, hidden_dim, bias=True, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class PRXResolutionEmbedder(nn.Module):
    """Embed latent (H, W) into a vec added to the timestep embedding."""

    def __init__(self, hidden_size: int, max_period: int = 10000, ops=nn, device=None, dtype=None):
        super().__init__()
        self.max_period = max_period
        self.mlp = MLPEmbedder(in_dim=256, hidden_dim=hidden_size, ops=ops, device=device, dtype=dtype)

    def forward(self, height: torch.Tensor, width: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        h_emb = get_timestep_embedding(height, 128, max_period=self.max_period, scale=1.0)
        w_emb = get_timestep_embedding(width, 128, max_period=self.max_period, scale=1.0)
        hw_emb = torch.cat([h_emb, w_emb], dim=-1).to(dtype)
        return self.mlp(hw_emb)


class Modulation(nn.Module):
    def __init__(self, dim: int, ops=nn, device=None, dtype=None):
        super().__init__()
        self.lin = ops.Linear(dim, 6 * dim, bias=True, device=device, dtype=dtype)

    def forward(self, vec: torch.Tensor):
        out = self.lin(nn.functional.silu(vec))[:, None, :].chunk(6, dim=-1)
        return tuple(out[:3]), tuple(out[3:])


# ---------------------------------------------------------------------------
# Attention + block
# ---------------------------------------------------------------------------


class PRXAttention(nn.Module):
    """Image-query / (text+image)-KV cross attention with RoPE on the image tokens."""

    def __init__(self, query_dim, heads, dim_head, eps=1e-6, ops=nn, device=None, dtype=None):
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = dim_head * heads

        self.img_qkv_proj = ops.Linear(query_dim, query_dim * 3, bias=False, device=device, dtype=dtype)
        self.norm_q = RMSNorm(self.head_dim, eps=eps, device=device, dtype=dtype)
        self.norm_k = RMSNorm(self.head_dim, eps=eps, device=device, dtype=dtype)
        self.txt_kv_proj = ops.Linear(query_dim, query_dim * 2, bias=False, device=device, dtype=dtype)
        self.norm_added_k = RMSNorm(self.head_dim, eps=eps, device=device, dtype=dtype)
        self.to_out = nn.ModuleList(
            [ops.Linear(self.inner_dim, query_dim, bias=False, device=device, dtype=dtype), nn.Dropout(0.0)]
        )

    def forward(self, hidden_states, encoder_hidden_states, attention_mask=None, image_rotary_emb=None):
        img_qkv = self.img_qkv_proj(hidden_states)
        B, L_img, _ = img_qkv.shape
        img_qkv = img_qkv.reshape(B, L_img, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        img_q, img_k, img_v = img_qkv[0], img_qkv[1], img_qkv[2]
        img_q = self.norm_q(img_q)
        img_k = self.norm_k(img_k)

        txt_kv = self.txt_kv_proj(encoder_hidden_states)
        _, L_txt, _ = txt_kv.shape
        txt_kv = txt_kv.reshape(B, L_txt, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        txt_k, txt_v = txt_kv[0], txt_kv[1]
        txt_k = self.norm_added_k(txt_k)

        if image_rotary_emb is not None:
            img_q = apply_rope(img_q, image_rotary_emb)
            img_k = apply_rope(img_k, image_rotary_emb)

        k = torch.cat((txt_k, img_k), dim=2)
        v = torch.cat((txt_v, img_v), dim=2)

        attn_mask_tensor = None
        if attention_mask is not None:
            l_img = img_q.shape[2]
            device = img_q.device
            ones_img = torch.ones((B, l_img), dtype=torch.bool, device=device)
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)
            joint_mask = torch.cat([attention_mask, ones_img], dim=-1)
            attn_mask_tensor = joint_mask[:, None, None, :].expand(-1, self.heads, l_img, -1)

        attn_output = torch.nn.functional.scaled_dot_product_attention(
            img_q, k, v, attn_mask=attn_mask_tensor
        )
        attn_output = attn_output.transpose(1, 2).reshape(B, L_img, self.heads * self.head_dim)
        attn_output = self.to_out[0](attn_output)
        return self.to_out[1](attn_output)


class PRXBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=3.5, ops=nn, device=None, dtype=None):
        super().__init__()
        self.head_dim = hidden_size // num_heads
        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)

        self.img_pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attention = PRXAttention(hidden_size, num_heads, self.head_dim, eps=1e-6, ops=ops, device=device, dtype=dtype)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.gate_proj = ops.Linear(hidden_size, self.mlp_hidden_dim, bias=False, device=device, dtype=dtype)
        self.up_proj = ops.Linear(hidden_size, self.mlp_hidden_dim, bias=False, device=device, dtype=dtype)
        self.down_proj = ops.Linear(self.mlp_hidden_dim, hidden_size, bias=False, device=device, dtype=dtype)
        self.mlp_act = nn.GELU(approximate="tanh")
        self.modulation = Modulation(hidden_size, ops=ops, device=device, dtype=dtype)

    def forward(self, hidden_states, encoder_hidden_states, temb, image_rotary_emb, attention_mask=None):
        mod_attn, mod_mlp = self.modulation(temb)
        attn_shift, attn_scale, attn_gate = mod_attn
        mlp_shift, mlp_scale, mlp_gate = mod_mlp

        hidden_states_mod = (1 + attn_scale) * self.img_pre_norm(hidden_states) + attn_shift
        attn_out = self.attention(
            hidden_states=hidden_states_mod,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            image_rotary_emb=image_rotary_emb,
        )
        hidden_states = hidden_states + attn_gate * attn_out

        x = (1 + mlp_scale) * self.post_attention_layernorm(hidden_states) + mlp_shift
        hidden_states = hidden_states + mlp_gate * (self.down_proj(self.mlp_act(self.gate_proj(x)) * self.up_proj(x)))
        return hidden_states


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels, ops=nn, device=None, dtype=None):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = ops.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True, device=device, dtype=dtype)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), ops.Linear(hidden_size, 2 * hidden_size, bias=True, device=device, dtype=dtype)
        )

    def forward(self, x, vec):
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        x = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        return self.linear(x)


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------


class PRXTransformer2DModel(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        context_in_dim: int = 2048,
        hidden_size: int = 3584,
        mlp_ratio: float = 3.5,
        num_heads: int = 28,
        depth: int = 24,
        axes_dim: list | None = None,
        theta: int = 10000,
        time_factor: float = 1000.0,
        time_max_period: int = 10000,
        bottleneck_size: int | None = 768,
        resolution_embeds: bool = True,
        device=None,
        dtype=None,
        operations: Any = None,
    ):
        super().__init__()
        ops = operations if operations is not None else nn
        if axes_dim is None:
            axes_dim = [64, 64]

        self.in_channels = in_channels
        self.patch_size = patch_size
        self.out_channels = in_channels * patch_size**2
        self.time_factor = time_factor
        self.time_max_period = time_max_period
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        pe_dim = hidden_size // num_heads
        if sum(axes_dim) != pe_dim:
            raise ValueError(f"axes_dim {axes_dim} must sum to head dim {pe_dim}")

        self.pe_embedder = PRXEmbedND(dim=pe_dim, theta=theta, axes_dim=axes_dim)

        patch_dim = in_channels * patch_size**2
        if bottleneck_size is not None:
            self.img_in = nn.Sequential(
                ops.Linear(patch_dim, bottleneck_size, bias=True, device=device, dtype=dtype),
                ops.Linear(bottleneck_size, hidden_size, bias=True, device=device, dtype=dtype),
            )
        else:
            self.img_in = ops.Linear(patch_dim, hidden_size, bias=True, device=device, dtype=dtype)

        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=hidden_size, ops=ops, device=device, dtype=dtype)
        self.txt_in = ops.Linear(context_in_dim, hidden_size, bias=True, device=device, dtype=dtype)
        self.resolution_embedder = (
            PRXResolutionEmbedder(hidden_size, max_period=time_max_period, ops=ops, device=device, dtype=dtype)
            if resolution_embeds
            else None
        )

        self.blocks = nn.ModuleList(
            [PRXBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, ops=ops, device=device, dtype=dtype) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(hidden_size, 1, self.out_channels, ops=ops, device=device, dtype=dtype)

    def _compute_timestep_embedding(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return self.time_in(
            get_timestep_embedding(
                timestep, 256, max_period=self.time_max_period, scale=self.time_factor
            ).to(dtype)
        )

    def forward(self, hidden_states, timestep, encoder_hidden_states, attention_mask=None):
        """Predict the clean image ``x0``.

        Args:
            hidden_states: ``(B, in_channels, H, W)`` noisy pixel latent.
            timestep: ``(B,)`` or ``(1,)`` continuous time in ``(0, 1]``.
            encoder_hidden_states: ``(B, L_txt, context_in_dim)`` text features.
            attention_mask: ``(B, L_txt)`` bool, 0 marks padding.
        """
        txt = self.txt_in(encoder_hidden_states)
        img = img2seq(hidden_states, self.patch_size)
        img = self.img_in(img)

        bs, _, h, w = hidden_states.shape
        img_ids = get_image_ids(bs, h, w, patch_size=self.patch_size, device=hidden_states.device)
        pe = self.pe_embedder(img_ids)

        vec = self._compute_timestep_embedding(timestep, dtype=img.dtype)
        if self.resolution_embedder is not None:
            height = torch.full((bs,), h, device=hidden_states.device, dtype=torch.float32)
            width = torch.full((bs,), w, device=hidden_states.device, dtype=torch.float32)
            vec = vec + self.resolution_embedder(height, width, dtype=vec.dtype)

        for block in self.blocks:
            img = block(
                hidden_states=img,
                encoder_hidden_states=txt,
                temb=vec,
                image_rotary_emb=pe,
                attention_mask=attention_mask,
            )

        img = self.final_layer(img, vec)
        return seq2img(img, self.patch_size, hidden_states.shape)
