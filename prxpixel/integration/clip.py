"""Qwen3-VL text-encoder registration for PRXPixel.

PRXPixel encodes prompts with the Qwen3-VL text backbone and feeds the raw
``last_hidden_state`` (2048-d) into the transformer's cross-attention. This
mirrors ``pipeline_prx_pixel.py``:

  * light text cleaning only (``ftfy.fix_text`` + ``html.unescape``);
  * Qwen2 BPE tokenizer, **no chat template**, right-padded/truncated to 256;
  * ``last_hidden_state`` + attention mask (no pooling, no template trim).

We reuse ComfyUI's pure-torch ``comfy.text_encoders.llama`` Qwen3 backbone (GQA,
per-head q/k RMSNorm, RoPE) — no ``transformers``/``diffusers`` runtime deps.
The only Qwen3-VL specific is the config (= Ovis-2B shape with ``rope_theta=5e6``;
mrope collapses to standard RoPE for text-only input). Tokenization uses the
``tokenizers`` (rust) lib, imported lazily so the extension still loads without it.

Loading: stock ``CLIPLoader`` -> patched ``load_text_encoder_state_dicts`` detects
the PRXPixel sentinel key (embedded in the packaged ``prxpixel_qwen3vl.safetensors``)
and builds a CLIP around this tokenizer/model pair. Additive: non-PRXPixel encoders
delegate to the original loader.
"""

from __future__ import annotations

import html
import os
import tempfile
import threading
from dataclasses import dataclass

import torch

import comfy.sd
import comfy.sd1_clip
import comfy.supported_models_base
import comfy.text_encoders.llama as llama

from .. import log

# Sentinel key embedded in the packaged encoder — unambiguous PRXPixel TE marker
# (the Qwen3-VL-2B shape is otherwise identical to Ovis-2B).
PRXPIXEL_TE_MARKER = "__prxpixel_te__"
# Embedded tokenizer bytes, like Lens's __lens_tokenizer__/ convention.
_EMBED_PREFIX = "__prxpixel_tokenizer__/"
_EMBED_FILES = ("tokenizer.json",)

PROMPT_MAX_TOKENS = 256
QWEN_PAD_TOKEN = 151643  # <|endoftext|>, used as pad by the Qwen tokenizer.

_OVERRIDE_TOKENIZER_DIR: str | None = None
_OVERRIDE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Text cleaning (matches pipeline_prx_pixel._basic_clean)
# ---------------------------------------------------------------------------


def _basic_clean(text: str) -> str:
    try:
        import ftfy

        text = ftfy.fix_text(text)
    except Exception:
        pass
    text = html.unescape(html.unescape(text))
    return text.strip()


# ---------------------------------------------------------------------------
# Qwen3-VL text backbone (reuses comfy's pure-torch llama implementation)
# ---------------------------------------------------------------------------


@dataclass
class Qwen3VLTextConfig:
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    transformer_type: str = "llama"
    head_dim = 128
    rms_norm_add = False
    mlp_activation = "silu"
    qkv_bias = False
    rope_dims = None  # text-only: standard 1D RoPE (mrope only kicks in with 3 position rows)
    q_norm = "gemma3"
    k_norm = "gemma3"
    rope_scale = None
    final_norm: bool = True
    lm_head: bool = False


class Qwen3VLTextModel(llama.BaseLlama, torch.nn.Module):
    def __init__(self, config_dict, dtype, device, operations):
        super().__init__()
        config = Qwen3VLTextConfig(**config_dict)
        self.num_layers = config.num_hidden_layers
        self.model = llama.Llama2_(config, device=device, dtype=dtype, ops=operations)
        self.dtype = dtype


# ---------------------------------------------------------------------------
# Tokenizer (rust `tokenizers`, no transformers, no chat template)
# ---------------------------------------------------------------------------


def set_override_tokenizer_dir(path: str | None) -> None:
    global _OVERRIDE_TOKENIZER_DIR
    with _OVERRIDE_LOCK:
        _OVERRIDE_TOKENIZER_DIR = path


def _resolve_tokenizer_path() -> str:
    with _OVERRIDE_LOCK:
        override = _OVERRIDE_TOKENIZER_DIR
    if override and os.path.isfile(os.path.join(override, "tokenizer.json")):
        return os.path.join(override, "tokenizer.json")
    # Fallback: a tokenizer.json vendored next to this package.
    vendored = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tokenizer", "tokenizer.json")
    if os.path.isfile(vendored):
        return vendored
    raise FileNotFoundError(
        "PRXPixel Qwen3-VL tokenizer.json not found. Use the packaged "
        "prxpixel_qwen3vl.safetensors from huggingface.co/nynxz/Prxpixel-t2i (the "
        "tokenizer is embedded), or place tokenizer.json under ComfyUI-PRXPixel/prxpixel/tokenizer/."
    )


class _PRXPixelInnerTokenizer:
    """Inner tokenizer wrapped by ``SD1Tokenizer``; returns ``[[(id, 1.0), ...]]``."""

    def __init__(self, embedding_directory=None, tokenizer_data=None):
        from tokenizers import Tokenizer  # lazy: ships with `transformers`, present in ComfyUI

        self._tok = Tokenizer.from_file(_resolve_tokenizer_path())
        self._tok.no_truncation()
        self._tok.enable_truncation(max_length=PROMPT_MAX_TOKENS)
        self._tok.enable_padding(
            length=PROMPT_MAX_TOKENS,
            pad_id=QWEN_PAD_TOKEN,
            pad_token="<|endoftext|>",
            direction="right",
        )

    def tokenize_with_weights(self, text: str, return_word_ids: bool = False, **kwargs):
        enc = self._tok.encode(_basic_clean(text))
        ids = enc.ids[:PROMPT_MAX_TOKENS]
        return [[(int(tok), 1.0) for tok in ids]]

    def untokenize(self, token_weight_pair):
        return ""

    def state_dict(self):
        return {}

    def decode(self, token_ids, skip_special_tokens=True):
        return self._tok.decode(list(token_ids), skip_special_tokens=skip_special_tokens)


class PRXPixelTokenizer(comfy.sd1_clip.SD1Tokenizer):
    def __init__(self, embedding_directory=None, tokenizer_data={}):
        super().__init__(
            embedding_directory=embedding_directory,
            tokenizer_data=tokenizer_data,
            name="prxpixel",
            tokenizer=_PRXPixelInnerTokenizer,
        )


# ---------------------------------------------------------------------------
# CLIP model
# ---------------------------------------------------------------------------


class _PRXPixelQwenClip(comfy.sd1_clip.SDClipModel):
    def __init__(self, device="cpu", layer="last", layer_idx=None, dtype=None, model_options={}):
        super().__init__(
            device=device,
            layer=layer,
            layer_idx=layer_idx,
            textmodel_json_config={},
            dtype=dtype,
            special_tokens={"pad": QWEN_PAD_TOKEN},
            layer_norm_hidden_state=False,
            model_class=Qwen3VLTextModel,
            enable_attention_masks=True,
            return_attention_masks=True,
            model_options=model_options,
        )


class PRXPixelTEModel(comfy.sd1_clip.SD1ClipModel):
    def __init__(self, device="cpu", dtype=None, model_options={}):
        super().__init__(device=device, dtype=dtype, name="prxpixel", clip_model=_PRXPixelQwenClip, model_options=model_options)


# ---------------------------------------------------------------------------
# CLIPLoader hook
# ---------------------------------------------------------------------------


def _extract_embedded_tokenizer(sd: dict) -> str | None:
    found: dict[str, bytes] = {}
    for fname in _EMBED_FILES:
        key = f"{_EMBED_PREFIX}{fname}"
        if key in sd:
            found[fname] = bytes(sd[key].cpu().numpy().tobytes())
    if not found:
        return None
    tmpdir = tempfile.mkdtemp(prefix="prxpixel_tokenizer_")
    for fname, data in found.items():
        with open(os.path.join(tmpdir, fname), "wb") as fp:
            fp.write(data)
    return tmpdir


def _is_prxpixel_te(sd: dict) -> bool:
    return PRXPIXEL_TE_MARKER in sd


_ORIGINAL_LOAD_TE = comfy.sd.load_text_encoder_state_dicts


def _patched_load_text_encoder_state_dicts(
    state_dicts=[],
    embedding_directory=None,
    clip_type=None,
    model_options=None,
    disable_dynamic=False,
):
    clip_type = clip_type if clip_type is not None else comfy.sd.CLIPType.STABLE_DIFFUSION
    model_options = model_options if model_options is not None else {}

    prx_sd = next((sd for sd in state_dicts if _is_prxpixel_te(sd)), None)
    if prx_sd is None:
        return _ORIGINAL_LOAD_TE(
            state_dicts=state_dicts,
            embedding_directory=embedding_directory,
            clip_type=clip_type,
            model_options=model_options,
            disable_dynamic=disable_dynamic,
        )

    extracted = _extract_embedded_tokenizer(prx_sd)
    set_override_tokenizer_dir(extracted)
    if extracted is not None:
        log(f"extracted embedded tokenizer to {extracted}")

    # Strip our non-weight sentinel/tokenizer keys so load_state_dict stays clean.
    for sd in state_dicts:
        for k in [k for k in sd if k == PRXPIXEL_TE_MARKER or k.startswith(_EMBED_PREFIX)]:
            del sd[k]

    clip_target = comfy.supported_models_base.ClipTarget(PRXPixelTokenizer, PRXPixelTEModel)
    clip = comfy.sd.CLIP(
        target=clip_target,
        embedding_directory=embedding_directory,
        parameters=0,
        state_dict=state_dicts,
        model_options=model_options,
        disable_dynamic=disable_dynamic,
    )
    return clip


def install_clip_hook() -> None:
    if getattr(comfy.sd.load_text_encoder_state_dicts, "_prxpixel_patched", False):
        return
    _patched_load_text_encoder_state_dicts._prxpixel_patched = True  # type: ignore[attr-defined]
    comfy.sd.load_text_encoder_state_dicts = _patched_load_text_encoder_state_dicts
    log("CLIPLoader hook installed (stock CLIPLoader will auto-route the PRXPixel Qwen3-VL encoder)")
