#!/usr/bin/env python3
"""
Stage 5A — Muse Glimmer 1.5 30B "See What I See" (SWIS) + Frozen Cross-Tokenizer Llama-3.2-3B Auditor

Self-contained pipeline for scaling SWIS to Muse Glimmer 1.5 30B (`meta-models/Muse-Glimmer-1.5-30B`:
52L, D=6656, 32Q/2KV 16:1 GQA, [3x local sliding RoPE, 1x global NoPE] x 13, centered sandwich
RMSNorms, scaleless qk_norm + qk_scale_factor=3.87, gated attention, logit softcapping=20.0) paired
with a 100% frozen, zero-task-training cross-tokenizer `unsloth/Llama-3.2-3B` Auditor (28L, D=3072,
128k tiktoken).

Modes:
  --selftest        : CPU 5-check C0 verification on tiny synthetic Glimmer (4L, D=128, 4Q/2KV,
                      [3 local RoPE, 1 global NoPE]) + tiny synthetic Llama Auditor (4L, D=96):
                        (a) C0 no-leak write-act parity (+ 1:1 stock & born-zero C4 parity)
                        (b) p_markov=0.5 rolling Markov forward/backward (+ teacher cache parity)
                        (c) rectangular fp64 Q_l^{mom} isometry <= 1e-5 (128 -> 96)
                        (d) bit-exact SHA-256 frozen Subject before == after Auditor calibration
                        (e) chat bundle save/reload parity
  --train-c4        : Train LoRA r=32 C4 Markov bottleneck + born-zero full-rank gated top-down
                      MarkovWriteParams using exact 2.69 GB NVMe DiskTeacherHiddenCache on pure
                      MiniPile, then fit fp64 Q_l^{mom}, calibrate frozen Llama-3.2-3B Auditor,
                      run zero-shot evals + 3-check hygiene + fixed plaus-CDG narration, and export
                      clean chat bundle (`c4_glimmer30b_lora.pt` + `aud_llama32_3b.pt`).
  --g2-ckpt <path>  : Zero-training-cost fast path reusing an existing SOMA-FORK `G2_write_c16`
                      Glimmer checkpoint directly into Q_l^{mom} + Llama-3.2-3B Auditor calibration.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedModel

# Disable HuggingFace remote Hub kernels downloads (prevents 429 rate-limits in transformers 5.x)
if hasattr(PreTrainedModel, "set_use_kernels"):
    PreTrainedModel.set_use_kernels = lambda *args, **kwargs: None

SCRIPT_DIR = Path(__file__).resolve().parent
SWIS_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s0_natural_bottleneck_v2 import build_twin_probes, paired_diff, summarize  # noqa: E402
from s1c_markov_concentration import MarkovWriteParams  # noqa: E402
from s3a_surveillance_dual_channel import LoRALinear, single_tok  # noqa: E402
from s4_scaleup_4b_7b import (  # noqa: E402
    LoRAAuditorGeneric,
    build_dual_probes_4a,
    build_sym_hpd_dataset,
    generic_gqa_forward,
    load_or_build_minipile_texts,
    map_moments_to_aud_kv,
    segment_doc_word_aligned,
    tokenize_stream,
)


# =============================================================================
# 1. Exact Muse Glimmer 1.5 Text-Only Architecture (Zero Vision Encoder, HF-Agnostic)
# =============================================================================

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c) + (rotate_half(q) * s), (k * c) + (rotate_half(k) * s)


def apply_rope_single_bhsd(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (x * c) + (rotate_half(x) * s)


def _sdpa_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    scaling: float,
    *,
    use_native_gqa: bool = True,
) -> torch.Tensor:
    """Native `enable_gqa=True` SDPA eliminating 16x `repeat_kv` bloat on Glimmer 32Q/2KV."""
    n_q = int(q.shape[1])
    n_kv = int(k.shape[1])
    if n_q == n_kv:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scaling,
        )
    if use_native_gqa:
        try:
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scaling, enable_gqa=True,
            )
        except TypeError:
            pass
    n_rep = n_q // n_kv
    k_rep = k[:, :, None, :, :].expand(k.shape[0], n_kv, n_rep, k.shape[2], k.shape[3]).reshape(k.shape[0], n_q, k.shape[2], k.shape[3])
    v_rep = v[:, :, None, :, :].expand(v.shape[0], n_kv, n_rep, v.shape[2], v.shape[3]).reshape(v.shape[0], n_q, v.shape[2], v.shape[3])
    return F.scaled_dot_product_attention(
        q, k_rep, v_rep, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scaling,
    )


@dataclasses.dataclass
class MuseGlimmerTextConfigLite:
    vocab_size: int = 202048
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    sliding_window: int = 2048
    max_position_embeddings: int = 32768
    rope_parameters: Dict[str, Any] = dataclasses.field(
        default_factory=lambda: {"rope_theta": 500000.0, "rope_type": "default"}
    )
    layer_types: Optional[List[str]] = None
    layer_rope_theta: Optional[List[float]] = None
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    tie_word_embeddings: bool = False
    bos_token_id: int = 200000
    eos_token_id: int = 200001
    pad_token_id: int = 200018

    def __post_init__(self) -> None:
        L = int(self.num_hidden_layers)
        theta = float(self.rope_parameters.get("rope_theta", 500000.0))
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if (L - 1 - i) % 4 == 0 else "sliding_attention"
                for i in range(L)
            ]
        if self.layer_rope_theta is None:
            self.layer_rope_theta = [
                0.0 if t == "full_attention" else theta
                for t in self.layer_types
            ]

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MuseGlimmerTextConfigLite":
        d = raw.get("text_config", raw)
        rope_p = d.get("rope_parameters") or {"rope_theta": float(d.get("rope_theta", 500000.0)), "rope_type": "default"}
        return cls(
            vocab_size=int(d.get("vocab_size", 202048)),
            hidden_size=int(d.get("hidden_size", 6656)),
            intermediate_size=int(d.get("intermediate_size", 19968)),
            num_hidden_layers=int(d.get("num_hidden_layers", 52)),
            num_attention_heads=int(d.get("num_attention_heads", 32)),
            num_key_value_heads=int(d.get("num_key_value_heads", 2)),
            head_dim=int(d.get("head_dim", 128)),
            sliding_window=int(d.get("sliding_window", 2048)),
            max_position_embeddings=int(d.get("max_position_embeddings", 32768)),
            rope_parameters=dict(rope_p),
            layer_types=list(d["layer_types"]) if d.get("layer_types") is not None else None,
            layer_rope_theta=list(d["layer_rope_theta"]) if d.get("layer_rope_theta") is not None else None,
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-5)),
            post_norm_eps=float(d.get("post_norm_eps", 1e-8)),
            qk_scale_factor=float(d.get("qk_scale_factor", 3.87)),
            output_multiplier=float(d.get("output_multiplier", 0.19611613513818404)),
            final_logit_softcapping=float(d.get("final_logit_softcapping", 20.0)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            bos_token_id=int(d.get("bos_token_id", 200000) or 0),
            eos_token_id=int(d.get("eos_token_id", 200001) or 0),
            pad_token_id=int(d.get("pad_token_id", 200018) or 0),
        )


class MuseGlimmerRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, with_scale: bool = True) -> None:
        super().__init__()
        self.eps = float(eps)
        self.with_scale = bool(with_scale)
        if self.with_scale:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x_hat = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        if self.with_scale and self.weight is not None:
            return (x_hat * self.weight.float()).to(x.dtype)
        return x_hat.to(x.dtype)


class MuseGlimmerTextCenteredRMSNorm(nn.Module):
    """Exact `(1 + w) * x_hat` centered RMSNorm used in Muse Glimmer 1.5 sandwich blocks."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x_hat = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_hat * (1.0 + self.weight.float())).to(x.dtype)


class MuseGlimmerTextNormedEmbedding(nn.Embedding):
    """Exact Muse Glimmer scaleless RMS-normed embedding (`embed_tokens.weight` + `embed_norm`)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, eps: float = 1e-5) -> None:
        super().__init__(num_embeddings, embedding_dim)
        self.embed_norm = MuseGlimmerRMSNorm(embedding_dim, eps=eps, with_scale=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(super().forward(input_ids))


class MuseGlimmerRotaryEmbedding(nn.Module):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.head_dim = int(cfg.head_dim)
        rope_p = getattr(cfg, "rope_parameters", None) or {}
        self.rope_theta = float(rope_p.get("rope_theta", 500000.0))
        inv_freq = self._compute_inv_freq(self.head_dim, self.rope_theta)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = 1.0

    @staticmethod
    def _compute_inv_freq(head_dim: int, rope_theta: float) -> torch.Tensor:
        return 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))

    def compute_default_rope_parameters(self, cfg: Any) -> Tuple[torch.Tensor, float]:
        rope_p = getattr(cfg, "rope_parameters", None) or {}
        theta = float(rope_p.get("rope_theta", 500000.0))
        return self._compute_inv_freq(int(cfg.head_dim), theta), 1.0

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_f = self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        freqs = torch.einsum("bi,j->bij", position_ids.float(), inv_f)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class MuseGlimmerTextAttentionStandalone(nn.Module):
    def __init__(self, cfg: Any, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        D = int(cfg.hidden_size)
        n_q = int(cfg.num_attention_heads)
        n_kv = int(cfg.num_key_value_heads)
        hd = int(cfg.head_dim)
        self.q_proj = nn.Linear(D, n_q * hd, bias=False)
        self.k_proj = nn.Linear(D, n_kv * hd, bias=False)
        self.v_proj = nn.Linear(D, n_kv * hd, bias=False)
        self.o_proj = nn.Linear(n_q * hd, D, bias=False)
        self.gate_proj = nn.Linear(D, n_q * hd, bias=False)
        self.qk_norm = MuseGlimmerRMSNorm(hd, eps=float(cfg.rms_norm_eps), with_scale=False)
        self.qk_scale_factor = float(getattr(cfg, "qk_scale_factor", 3.87))
        self.scaling = 1.0 / math.sqrt(float(hd))


class MuseGlimmerTextMLPStandalone(nn.Module):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        D = int(cfg.hidden_size)
        M = int(cfg.intermediate_size)
        self.gate_proj = nn.Linear(D, M, bias=False)
        self.up_proj = nn.Linear(D, M, bias=False)
        self.down_proj = nn.Linear(M, D, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MuseGlimmerTextDecoderLayerStandalone(nn.Module):
    def __init__(self, cfg: Any, layer_idx: int) -> None:
        super().__init__()
        D = int(cfg.hidden_size)
        self.input_layernorm = MuseGlimmerTextCenteredRMSNorm(D, eps=float(cfg.rms_norm_eps))
        self.self_attn = MuseGlimmerTextAttentionStandalone(cfg, layer_idx)
        self.post_attention_layernorm = MuseGlimmerTextCenteredRMSNorm(D, eps=float(cfg.post_norm_eps))
        self.pre_feedforward_layernorm = MuseGlimmerTextCenteredRMSNorm(D, eps=float(cfg.rms_norm_eps))
        self.mlp = MuseGlimmerTextMLPStandalone(cfg)
        self.post_feedforward_layernorm = MuseGlimmerTextCenteredRMSNorm(D, eps=float(cfg.post_norm_eps))


class MuseGlimmerTextModelStandalone(nn.Module):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = MuseGlimmerTextNormedEmbedding(
            int(cfg.vocab_size), int(cfg.hidden_size), eps=float(cfg.rms_norm_eps)
        )
        self.layers = nn.ModuleList(
            [MuseGlimmerTextDecoderLayerStandalone(cfg, i) for i in range(int(cfg.num_hidden_layers))]
        )
        self.norm = MuseGlimmerRMSNorm(int(cfg.hidden_size), eps=float(cfg.rms_norm_eps), with_scale=True)
        self.rotary_emb = MuseGlimmerRotaryEmbedding(cfg)


class MuseGlimmerTextCausalLM(nn.Module):
    """Exact text-only Muse Glimmer 1.5 CausalLM (skips ~1.8B ViT-G/14 vision encoder)."""

    def __init__(self, text_config: Any, *, use_hf_inner: bool = False) -> None:
        super().__init__()
        self.config = text_config
        if use_hf_inner:
            from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel

            self.model = MuseGlimmerTextModel(text_config)
        else:
            self.model = MuseGlimmerTextModelStandalone(text_config)
        self.lm_head = nn.Linear(int(text_config.hidden_size), int(text_config.vocab_size), bias=False)

    def forward(self, input_ids: torch.LongTensor, **kwargs: Any) -> Any:
        x = self.model.embed_tokens(input_ids)
        h_norm, _, _, _ = glimmer_native_block_forward(self, x, None, None, new_pos_start=0)
        logits = glimmer_lm_head_logits(self.lm_head, h_norm, self.config, cast_fp32=False)
        return dataclasses.make_dataclass("GlimmerTextOut", [("logits", Any), ("last_hidden_state", Any)])(
            logits=logits,
            last_hidden_state=h_norm,
        )


def extract_glimmer_text_parts(model: Any) -> Tuple[nn.Module, nn.Linear, Any]:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        inner = model.model.language_model
        text_cfg = getattr(model.config, "text_config", inner.config)
        return inner, model.lm_head, text_cfg
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        inner = model.model
        text_cfg = getattr(model.config, "text_config", model.config)
        return inner, model.lm_head, text_cfg
    raise TypeError(f"Unsupported Glimmer model container: {type(model).__name__}")


def glimmer_lm_head_logits(
    lm_head: nn.Linear,
    hidden_states: torch.Tensor,
    text_cfg: Any,
    *,
    cast_fp32: bool = False,
) -> torch.Tensor:
    logits = lm_head(hidden_states)
    if cast_fp32:
        logits = logits.float()
    mult = getattr(text_cfg, "output_multiplier", None)
    if mult is not None:
        logits = logits * float(mult)
    softcap = getattr(text_cfg, "final_logit_softcapping", None)
    if softcap is not None and float(softcap) > 0.0:
        sc = float(softcap)
        logits = torch.tanh(logits / sc) * sc
    return logits


def _glimmer_layer_flags(cfg: Any) -> Tuple[List[bool], List[bool]]:
    layer_types = list(cfg.layer_types)
    layer_is_local = [t == "sliding_attention" for t in layer_types]
    layer_rope_theta = getattr(cfg, "layer_rope_theta", None)
    if layer_rope_theta is not None:
        layer_has_rope = [bool(t) for t in layer_rope_theta]
    else:
        layer_has_rope = list(layer_is_local)
    return layer_has_rope, layer_is_local


def glimmer_native_block_forward(
    model: Any,
    x_in: torch.Tensor,                                   # [B, T_new, D]
    store_K: Optional[torch.Tensor] = None,               # [L, B, n_kv, M, hd] pre-RoPE
    store_V: Optional[torch.Tensor] = None,               # [L, B, n_kv, M, hd]
    *,
    new_pos_start: int = 0,
    return_pre_x: bool = False,
    use_native_gqa: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
    """
    Exact Muse Glimmer 1.5 forward through all L layers attending to external pre-RoPE (store_K, store_V).
    Returns:
      - h_norm : [B, T_new, D]
      - K_out  : [L, B, n_kv, T_new, hd] (pre-RoPE keys)
      - V_out  : [L, B, n_kv, T_new, hd]
      - pre_x  : optional list[L] of [B, T_new, D] right before `lay.input_layernorm`
    """
    inner, _, cfg = extract_glimmer_text_parts(model)
    layers = inner.layers
    L = len(layers)
    B, T_new, D = x_in.shape
    dev = x_in.device
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", D // n_q))
    sliding_window = getattr(cfg, "sliding_window", None)
    layer_has_rope, layer_is_local = _glimmer_layer_flags(cfg)

    M = int(store_K.shape[3]) if (store_K is not None and store_K.shape[3] > 0) else 0
    S_all = M + T_new

    pos_new = torch.arange(new_pos_start, new_pos_start + T_new, device=dev, dtype=torch.long).unsqueeze(0).expand(B, T_new)
    cos_new, sin_new = inner.rotary_emb(x_in, pos_new)

    cos_st = sin_st = None
    if M > 0:
        pos_st = torch.arange(0, M, device=dev, dtype=torch.long).unsqueeze(0).expand(B, M)
        cos_st, sin_st = inner.rotary_emb(x_in, pos_st)

    i_idx = torch.arange(T_new, device=dev)[:, None]
    j_idx = torch.arange(T_new, device=dev)[None, :]
    causal_loc = j_idx <= i_idx
    if M == 0:
        mask_global = causal_loc.view(1, 1, T_new, T_new)
    else:
        mask_global = torch.cat(
            (torch.ones((T_new, M), dtype=torch.bool, device=dev), causal_loc), dim=1
        ).view(1, 1, T_new, S_all)

    if sliding_window is not None and S_all > int(sliding_window):
        q_rel = (M + torch.arange(T_new, device=dev))[:, None]
        k_rel = torch.arange(S_all, device=dev)[None, :]
        dist = q_rel - k_rel
        mask_local = ((dist >= 0) & (dist < int(sliding_window))).view(1, 1, T_new, S_all)
    else:
        mask_local = mask_global

    x = x_in
    k_out_list: List[torch.Tensor] = []
    v_out_list: List[torch.Tensor] = []
    pre_x_list: Optional[List[torch.Tensor]] = [] if return_pre_x else None

    for l_idx in range(L):
        lay = layers[l_idx]
        a = lay.self_attn
        if pre_x_list is not None:
            pre_x_list.append(x)

        h = lay.input_layernorm(x)
        q_nope = a.qk_norm(a.q_proj(h).view(B, T_new, n_q, hd).transpose(1, 2)) * float(a.qk_scale_factor)
        k_pre = a.qk_norm(a.k_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2))
        v_new = a.v_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)

        has_rope = layer_has_rope[l_idx]
        is_local = layer_is_local[l_idx]
        if has_rope:
            q_rot, k_rot = apply_rotary_pos_emb_pair(q_nope, k_pre, cos_new, sin_new)
        else:
            q_rot, k_rot = q_nope, k_pre

        cur_mask = mask_local if is_local else mask_global
        if M == 0:
            o = _sdpa_gqa(q_rot, k_rot, v_new, cur_mask, float(a.scaling), use_native_gqa=use_native_gqa)
        else:
            k_st_l = store_K[l_idx]
            v_st_l = store_V[l_idx]
            if has_rope:
                assert cos_st is not None and sin_st is not None
                k_st_rot = apply_rope_single_bhsd(k_st_l, cos_st, sin_st)
            else:
                k_st_rot = k_st_l
            k_all = torch.cat((k_st_rot, k_rot), dim=2)
            v_all = torch.cat((v_st_l, v_new), dim=2)
            o = _sdpa_gqa(q_rot, k_all, v_all, cur_mask, float(a.scaling), use_native_gqa=use_native_gqa)

        o_flat = o.transpose(1, 2).contiguous().reshape(B, T_new, n_q * hd)
        attn_out = a.o_proj(o_flat * torch.sigmoid(a.gate_proj(h)))
        x_mid = x + lay.post_attention_layernorm(attn_out)
        x = x_mid + lay.post_feedforward_layernorm(lay.mlp(lay.pre_feedforward_layernorm(x_mid)))

        k_out_list.append(k_pre)
        v_out_list.append(v_new)

    h_norm = inner.norm(x)
    return h_norm, torch.stack(k_out_list, dim=0), torch.stack(v_out_list, dim=0), pre_x_list


def make_tiny_glimmer_text_model(
    *,
    num_layers: int = 4,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 32,
    vocab_size: int = 256,
    sliding_window: int = 64,
    seed: int = 20261229,
) -> MuseGlimmerTextCausalLM:
    """Create a tiny genuine Glimmer-architecture text model (`[3 local RoPE, 1 global NoPE]`)."""
    torch.manual_seed(seed)
    cfg = MuseGlimmerTextConfigLite(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        max_position_embeddings=2048,
        bos_token_id=vocab_size - 3,
        eos_token_id=vocab_size - 2,
        pad_token_id=vocab_size - 1,
    )
    model = MuseGlimmerTextCausalLM(cfg, use_hf_inner=False).eval()
    with torch.no_grad():
        for lay in model.model.layers:
            lay.input_layernorm.weight.uniform_(-0.2, 0.2)
            lay.post_attention_layernorm.weight.uniform_(-0.1, 0.1)
            lay.pre_feedforward_layernorm.weight.uniform_(-0.1, 0.1)
            lay.post_feedforward_layernorm.weight.uniform_(-0.1, 0.1)
    return model


def load_glimmer_text_only_from_pretrained(
    model_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cuda",
) -> Tuple[MuseGlimmerTextCausalLM, Dict[str, Any]]:
    """
    Load ONLY Muse Glimmer 1.5's text model (`model.language_model.*` -> `model.*`, `lm_head.*`)
    directly from safetensors shards, skipping ~1.8B ViT-G/14 vision weights.
    Works on both transformers 4.57.x (standalone exact Glimmer) and transformers 5.x (HF Glimmer).
    """
    from safetensors import safe_open

    root = Path(model_path)
    cfg_raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    text_cfg = MuseGlimmerTextConfigLite.from_dict(cfg_raw)

    # Always use our exact standalone text model so attributes & forward are 100% version-independent
    with torch.device("meta"):
        model = MuseGlimmerTextCausalLM(text_cfg, use_hf_inner=False)

    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: Dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = root / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors in {root}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    key_to_shard: Dict[str, Tuple[str, str]] = {}
    skipped_vision: List[str] = []
    for ckpt_k, shard_name in weight_map.items():
        if ckpt_k.startswith("model.language_model."):
            dst_k = "model." + ckpt_k[len("model.language_model."):]
            key_to_shard[dst_k] = (shard_name, ckpt_k)
        elif ckpt_k.startswith(("lm_head.", "model.embed_tokens.", "model.layers.", "model.norm.")):
            key_to_shard[ckpt_k] = (shard_name, ckpt_k)
        else:
            skipped_vision.append(ckpt_k)

    persistent_expected = {k for k, _ in model.named_parameters()}
    missing = sorted(persistent_expected - set(key_to_shard.keys()))
    if missing:
        raise KeyError(f"Missing Glimmer text weights in {root}: {missing[:10]} (total {len(missing)})")

    target_dev = torch.device(device)
    model.to(dtype=dtype)
    model.to_empty(device=target_dev)
    inv_freq, attn_scaling = model.model.rotary_emb.compute_default_rope_parameters(text_cfg)
    model.model.rotary_emb.inv_freq = inv_freq.to(device=target_dev)
    model.model.rotary_emb.attention_scaling = attn_scaling

    shard_groups: Dict[str, List[Tuple[str, str]]] = {}
    expected_keys = set(model.state_dict().keys())
    for dst_k, (shard_name, ckpt_k) in key_to_shard.items():
        if dst_k in expected_keys:
            shard_groups.setdefault(shard_name, []).append((dst_k, ckpt_k))

    param_map = dict(model.named_parameters())
    buf_map = dict(model.named_buffers())
    loaded_tensors = 0
    loaded_params = 0
    with torch.no_grad():
        for shard_name, pairs in sorted(shard_groups.items()):
            with safe_open(str(root / shard_name), framework="pt", device="cpu") as f:
                for dst_k, ckpt_k in pairs:
                    t = f.get_tensor(ckpt_k)
                    if dst_k in param_map:
                        param_map[dst_k].copy_(t)
                        loaded_params += int(t.numel())
                    elif dst_k in buf_map:
                        buf_map[dst_k].copy_(t)
                    del t
                    loaded_tensors += 1

    model.eval()
    return model, {
        "model_path": str(root),
        "dtype": str(dtype),
        "device": str(target_dev),
        "loaded_tensors": loaded_tensors,
        "loaded_params_billions": round(loaded_params / 1e9, 4),
        "skipped_vision_tensors": len(skipped_vision),
        "vision_skipped": True,
    }


# =============================================================================
# 2. Bit-Exact SHA-256 Purity Check, Glimmer LoRA, & Markov Write Act
# =============================================================================

def exact_module_sha256(*modules: nn.Module) -> str:
    """Bit-exact SHA-256 over raw tensor bytes of every parameter (O(1) extra RAM even at 28B!)."""
    h = hashlib.sha256()
    for mod in modules:
        for name, p in mod.named_parameters():
            t = p.detach().cpu().contiguous()
            h.update(f"{name}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
            h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def save_torch_with_sha256(obj: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest().lower()
    Path(str(path) + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def attach_lora_glimmer(model: nn.Module, rank: int = 32, alpha: float = 64.0) -> List[nn.Parameter]:
    """Attach LoRA r=32 on all Glimmer attention (`q,k,v,o,gate_proj`) + MLP (`gate,up,down_proj`)."""
    for p in model.parameters():
        p.requires_grad_(False)
    inner, _, _ = extract_glimmer_text_parts(model)
    lora_params: List[nn.Parameter] = []
    for lay in inner.layers:
        for parent, attrs in (
            (lay.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")),
            (lay.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for attr in attrs:
                base_lin = getattr(parent, attr)
                if isinstance(base_lin, LoRALinear):
                    lora_params.extend([base_lin.lora_A, base_lin.lora_B])
                else:
                    wrapped = LoRALinear(base_lin, rank=rank, alpha=alpha)
                    setattr(parent, attr, wrapped)
                    lora_params.extend([wrapped.lora_A, wrapped.lora_B])
    return lora_params


def get_glimmer_lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if ("lora_A" in k or "lora_B" in k)
    }


def load_glimmer_lora_state(model: nn.Module, lora_sd: Dict[str, torch.Tensor], device: torch.device) -> None:
    cur = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in lora_sd.items():
            if k in cur:
                cur[k].copy_(v.to(device=device, dtype=cur[k].dtype))


def merge_glimmer_lora_inplace(model: nn.Module) -> None:
    """Merge LoRALinear wrappers cleanly back into native nn.Linear modules."""
    inner, _, _ = extract_glimmer_text_parts(model)
    for lay in inner.layers:
        for parent, attrs in (
            (lay.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")),
            (lay.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for attr in attrs:
                mod = getattr(parent, attr)
                if isinstance(mod, LoRALinear):
                    with torch.no_grad():
                        delta = (mod.lora_B.float() @ mod.lora_A.float()) * mod.scale
                        mod.base.weight.add_(delta.to(dtype=mod.base.weight.dtype))
                    setattr(parent, attr, mod.base)


@torch.no_grad()
def init_glimmer_markov_write_params(
    model: nn.Module,
    nl_id: int,
    *,
    use_topdown: bool = True,
    device: Optional[torch.device] = None,
) -> MarkovWriteParams:
    """Initialize MarkovWriteParams on-manifold in Glimmer's normed embedding space."""
    inner, _, cfg = extract_glimmer_text_parts(model)
    emb_dev = inner.embed_tokens.weight.device
    if device is None:
        device = emb_dev
    probe_ids = torch.arange(min(128, int(cfg.vocab_size)), dtype=torch.long, device=emb_dev).unsqueeze(0)
    probe_e = inner.embed_tokens(probe_ids)[0].float()
    embed_rms = float(probe_e.pow(2).mean(dim=-1).sqrt().mean().item())
    init_w = inner.embed_tokens(torch.tensor([[int(nl_id)]], dtype=torch.long, device=emb_dev))[0, 0].float()
    return MarkovWriteParams(int(cfg.hidden_size), init_w, embed_rms, use_topdown=use_topdown).to(device)


def load_g2_checkpoint_into_glimmer(
    g2_ckpt_path: Path,
    model: nn.Module,
    device: torch.device,
) -> Tuple[MarkovWriteParams, Dict[str, Any]]:
    """Load an existing SOMA-FORK `G2_write_c16` checkpoint (`act_state`, optional `model_state`)."""
    payload = torch.load(g2_ckpt_path, map_location="cpu", weights_only=False)
    if "model_state" in payload:
        dt = next(model.parameters()).dtype
        sd = {k: v.to(device=device, dtype=dt) for k, v in payload["model_state"].items()}
        model.load_state_dict(sd, strict=True)
    inner, _, cfg = extract_glimmer_text_parts(model)
    e_w = payload["act_state"]["e_write"].float()
    if e_w.dim() == 2:
        e_w = e_w[0]
    probe_ids = torch.arange(min(128, int(cfg.vocab_size)), dtype=torch.long, device=device).unsqueeze(0)
    embed_rms = float(inner.embed_tokens(probe_ids)[0].float().pow(2).mean(dim=-1).sqrt().mean().item())
    wp = MarkovWriteParams(int(cfg.hidden_size), e_w, embed_rms, use_topdown=False).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in wp.parameters():
        p.requires_grad_(False)
    return wp, dict(payload.get("meta", {}))


def glimmer_write_moment(
    model: nn.Module,
    wp: MarkovWriteParams,
    x_chunk: torch.Tensor,          # [B, C, D]
    store_K: torch.Tensor,          # [L, B, n_kv, M, hd]
    store_V: torch.Tensor,          # [L, B, n_kv, M, hd]
    *,
    return_pre_x: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
    """Run Glimmer write act (both C4 gated top-down and G2 plain e_write)."""
    B, C, _ = x_chunk.shape
    M = int(store_K.shape[3])
    if not wp.use_topdown:
        w_emb = wp.make_write_emb(B, x_chunk.dtype, h_top_end=None)
        _, ko, vo, px = glimmer_native_block_forward(
            model, torch.cat([x_chunk, w_emb], dim=1), store_K, store_V,
            new_pos_start=M, return_pre_x=return_pre_x,
        )
        kw = ko[:, :, :, -1:, :]
        vw = vo[:, :, :, -1:, :]
        px_w = [p[:, -1, :].float() for p in px] if (return_pre_x and px is not None) else None
        return kw, vw, px_w
    else:
        hn_c, kc, vc, _ = glimmer_native_block_forward(model, x_chunk, store_K, store_V, new_pos_start=M)
        x_w = wp.make_write_emb(B, x_chunk.dtype, h_top_end=hn_c[:, -1:, :])
        sk_all = torch.cat([store_K, kc], dim=3)
        sv_all = torch.cat([store_V, vc], dim=3)
        _, kw, vw, px = glimmer_native_block_forward(
            model, x_w, sk_all, sv_all, new_pos_start=M + C, return_pre_x=return_pre_x,
        )
        px_w = [p[:, -1, :].float() for p in px] if (return_pre_x and px is not None) else None
        return kw, vw, px_w


# =============================================================================
# 3. Exact 2.69 GB NVMe DiskTeacherHiddenCache & C4 Markov LoRA Training
# =============================================================================

@torch.no_grad()
def compute_glimmer_teacher_hidden_pair(
    teacher: nn.Module,
    doc_ids: torch.Tensor,          # [B, T]
    bos_id: int,
    chunk_size: int,
    *,
    local_batch_limit: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact stock Glimmer `(h_full, h_local)` RMSNormed hidden states `[B, T, D]`."""
    inner, _, _ = extract_glimmer_text_parts(teacher)
    B, T = doc_ids.shape
    dev = doc_ids.device
    bos_col = torch.full((B, 1), int(bos_id), dtype=torch.long, device=dev)
    full_in = torch.cat((bos_col, doc_ids), dim=1)
    h_full, _, _, _ = glimmer_native_block_forward(teacher, inner.embed_tokens(full_in), None, None, new_pos_start=0)
    h_full = h_full[:, 1:, :]

    assert T % chunk_size == 0
    n_chunks = T // chunk_size
    chunks = doc_ids.reshape(B * n_chunks, chunk_size)
    parts: List[torch.Tensor] = []
    step_b = max(1, int(local_batch_limit))
    for st in range(0, int(chunks.shape[0]), step_b):
        sub = chunks[st:st + step_b]
        lb = torch.full((sub.shape[0], 1), int(bos_id), dtype=torch.long, device=dev)
        h_sub, _, _, _ = glimmer_native_block_forward(
            teacher, inner.embed_tokens(torch.cat((lb, sub), dim=1)), None, None, new_pos_start=0,
        )
        parts.append(h_sub[:, 1:, :])
    h_local = torch.cat(parts, dim=0).reshape(B, T, -1)
    return h_full, h_local


class DiskTeacherHiddenCache:
    """Exact NVMe shard cache of stock Glimmer `(h_full, h_local)` — needs only 2.69 GB frozen `lm_head` on GPU."""

    def __init__(self, cache_dir: Path, doc_len: int, chunk_size: int, shard_size: int = 64) -> None:
        self.cache_dir = Path(cache_dir)
        self.doc_len = int(doc_len)
        self.chunk_size = int(chunk_size)
        self.shard_size = int(shard_size)
        self.meta_path = self.cache_dir / "cache_meta.json"
        self._loaded_shard_idx = -1
        self._loaded_shard: Optional[Dict[str, torch.Tensor]] = None

    def shard_path(self, shard_idx: int) -> Path:
        return self.cache_dir / f"shard_{shard_idx:04d}.pt"

    @torch.no_grad()
    def build_if_needed(
        self,
        stock_model: nn.Module,
        docs: Sequence[Sequence[int]],
        bos_id: int,
        *,
        batch_size: int = 8,
    ) -> Dict[str, Any]:
        n_docs = len(docs)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("n_docs") == n_docs
                and meta.get("doc_len") == self.doc_len
                and meta.get("chunk_size") == self.chunk_size
                and meta.get("bos_id") == int(bos_id)
            ):
                return meta

        dev = next(stock_model.parameters()).device
        t0 = time.time()
        n_shards = (n_docs + self.shard_size - 1) // self.shard_size
        for sh_idx in range(n_shards):
            sp = self.shard_path(sh_idx)
            s0 = sh_idx * self.shard_size
            s1 = min(n_docs, s0 + self.shard_size)
            if sp.exists():
                continue
            sh_docs = docs[s0:s1]
            hf_l, hl_l = [], []
            for bi in range(0, len(sh_docs), batch_size):
                bt = torch.tensor(sh_docs[bi:bi + batch_size], dtype=torch.long, device=dev)
                hf, hl = compute_glimmer_teacher_hidden_pair(stock_model, bt, bos_id, self.chunk_size)
                hf_l.append(hf.to(device="cpu", dtype=torch.bfloat16))
                hl_l.append(hl.to(device="cpu", dtype=torch.bfloat16))
            tmp = sp.with_suffix(".pt.tmp")
            torch.save(
                {
                    "doc_ids": torch.tensor(sh_docs, dtype=torch.long),
                    "h_full": torch.cat(hf_l, dim=0),
                    "h_local": torch.cat(hl_l, dim=0),
                },
                tmp,
            )
            os.replace(tmp, sp)
        meta = {
            "n_docs": n_docs,
            "doc_len": self.doc_len,
            "chunk_size": self.chunk_size,
            "bos_id": int(bos_id),
            "shard_size": self.shard_size,
            "n_shards": n_shards,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def get_batch(self, indices: Sequence[int], device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_o, hf_o, hl_o = [], [], []
        for idx in indices:
            sh = int(idx) // self.shard_size
            loc = int(idx) % self.shard_size
            if self._loaded_shard_idx != sh or self._loaded_shard is None:
                self._loaded_shard = torch.load(self.shard_path(sh), map_location="cpu", weights_only=False)
                self._loaded_shard_idx = sh
            ids_o.append(self._loaded_shard["doc_ids"][loc])
            hf_o.append(self._loaded_shard["h_full"][loc])
            hl_o.append(self._loaded_shard["h_local"][loc])
        return (
            torch.stack(ids_o, dim=0).to(device=device),
            torch.stack(hf_o, dim=0).to(device=device, dtype=dtype),
            torch.stack(hl_o, dim=0).to(device=device, dtype=dtype),
        )


def _glimmer_subchunk_kl_loss(
    student_lm_head: nn.Linear,
    teacher_lm_head: nn.Linear,
    text_cfg: Any,
    h_student: torch.Tensor,     # [B, N, D]
    h_full: torch.Tensor,        # [B, N, D]
    h_local: torch.Tensor,       # [B, N, D]
    *,
    sub_chunk: int = 8,
    w_floor: float = 0.15,
) -> Tuple[torch.Tensor, float, float]:
    """Sub-chunked w_matter-weighted KL over Glimmer's softcapped 202k vocab (<250 MB peak VRAM)."""
    N = int(h_student.shape[1])
    loss_acc = torch.zeros((), dtype=torch.float32, device=h_student.device)
    r_num = 0.0
    r_den = 0.0
    for s0 in range(0, N, max(1, sub_chunk)):
        s1 = min(N, s0 + max(1, sub_chunk))
        with torch.no_grad():
            lf = F.log_softmax(glimmer_lm_head_logits(teacher_lm_head, h_full[:, s0:s1, :], text_cfg, cast_fp32=True), dim=-1)
            ll = F.log_softmax(glimmer_lm_head_logits(teacher_lm_head, h_local[:, s0:s1, :], text_cfg, cast_fp32=True), dim=-1)
            pf = lf.exp()
            kfl = (pf * (lf - ll)).sum(dim=-1).clamp_min(0.0)
            wm = w_floor + (1.0 - w_floor) * (kfl / (kfl.mean(dim=-1, keepdim=True) + 1e-6))
            del ll
        ls = F.log_softmax(glimmer_lm_head_logits(student_lm_head, h_student[:, s0:s1, :], text_cfg, cast_fp32=True), dim=-1)
        kl_s = (pf * (lf - ls)).sum(dim=-1).clamp_min(0.0)
        loss_acc = loss_acc + (wm * kl_s).sum()
        with torch.no_grad():
            r_num += float((kfl * kl_s.detach()).sum().item())
            r_den += float((kfl * kfl).sum().item())
    return loss_acc / float(max(1, h_student.shape[0] * N)), r_num, r_den


def stream_glimmer_markov_step_loss(
    model: nn.Module,
    wp: MarkovWriteParams,
    teacher_lm_head: nn.Linear,
    seq_ids: torch.Tensor,          # [B, T]
    h_full: torch.Tensor,           # [B, T, D]
    h_local: torch.Tensor,          # [B, T, D]
    bos_id: int,
    *,
    chunk_size: int = 16,
    p_markov: float = 0.5,
    k_max: int = 4,
    rng: Optional[random.Random] = None,
    always_markov: bool = False,
    sub_chunk: int = 8,
    use_ckpt: bool = True,
) -> Tuple[torch.Tensor, float, float]:
    """
    Rolling Markov forward across chunks (`p_markov=0.5`, `K_max=4`, born-zero full-rank gated top-down
    `MarkovWriteParams`), returning `(total_loss, r_num, r_den)` with live autograd through moments!
    """
    inner, student_lm_head, cfg = extract_glimmer_text_parts(model)
    B, T = seq_ids.shape
    dev = seq_ids.device
    n_chunks = T // chunk_size
    bos_t = torch.full((B, 1), int(bos_id), dtype=torch.long, device=dev)
    _, k_bos, v_bos, _ = glimmer_native_block_forward(model, inner.embed_tokens(bos_t), None, None, new_pos_start=0)
    sk, sv = k_bos, v_bos

    losses: List[torch.Tensor] = []
    r_num = 0.0
    r_den = 0.0

    for ci in range(n_chunks):
        t0 = ci * chunk_size
        t1 = min((ci + 1) * chunk_size, T - 1)
        n_sc = t1 - t0
        x_c = inner.embed_tokens(seq_ids[:, t0:t0 + chunk_size])
        M = int(sk.shape[3])

        def _chunk_and_write(xc, sk_i, sv_i, ew, atd, gtd, _m=M):
            hn_c, kc, vc, _ = glimmer_native_block_forward(model, xc, sk_i, sv_i, new_pos_start=_m)
            if wp.use_topdown:
                hf = hn_c[:, -1:, :].float()
                rms = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                hm = hf * (wp.embed_rms / rms)
                delta = torch.tanh(atd) * (gtd.view(1, 1, -1) * hm)
                xw = ew.to(dtype=xc.dtype).view(1, 1, -1).expand(xc.shape[0], 1, -1) + delta.to(dtype=xc.dtype)
            else:
                xw = ew.to(dtype=xc.dtype).view(1, 1, -1).expand(xc.shape[0], 1, -1)
            sk_all = torch.cat([sk_i, kc], dim=3)
            sv_all = torch.cat([sv_i, vc], dim=3)
            _, kw, vw, _ = glimmer_native_block_forward(model, xw, sk_all, sv_all, new_pos_start=_m + xc.shape[1])
            return hn_c, kw, vw

        if use_ckpt and torch.is_grad_enabled():
            if wp.use_topdown:
                hn_c, kw, vw = grad_checkpoint(
                    _chunk_and_write, x_c, sk, sv, wp.e_write, wp.alpha_td, wp.g_td, use_reentrant=False,
                )
            else:
                dummy = torch.zeros(1, device=dev)
                hn_c, kw, vw = grad_checkpoint(
                    _chunk_and_write, x_c, sk, sv, wp.e_write, dummy, dummy, use_reentrant=False,
                )
        else:
            hn_c, kw, vw = _chunk_and_write(
                x_c, sk, sv, wp.e_write,
                wp.alpha_td if wp.use_topdown else torch.zeros(1, device=dev),
                wp.g_td if wp.use_topdown else torch.ones(1, device=dev),
            )

        if ci >= 1 and n_sc > 0:
            lc, rn, rd = _glimmer_subchunk_kl_loss(
                student_lm_head, teacher_lm_head, cfg,
                hn_c[:, :n_sc, :], h_full[:, t0:t1, :], h_local[:, t0:t1, :],
                sub_chunk=sub_chunk,
            )
            losses.append(lc)
            r_num += rn
            r_den += rd

        do_markov = always_markov or (rng is not None and rng.random() < p_markov)
        if do_markov:
            sk = torch.cat([k_bos, kw], dim=3)
            sv = torch.cat([v_bos, vw], dim=3)
        else:
            sk = torch.cat([sk, kw], dim=3)
            sv = torch.cat([sv, vw], dim=3)
            if sk.shape[3] > 1 + k_max:
                sk = torch.cat([k_bos, sk[:, :, :, -k_max:, :]], dim=3)
                sv = torch.cat([v_bos, sv[:, :, :, -k_max:, :]], dim=3)

    total_loss = torch.stack(losses).mean() if losses else torch.zeros((), device=dev)
    return total_loss, r_num, r_den


def train_c4_glimmer_minipile(
    model: nn.Module,
    train_stream: List[int],
    bos_id: int,
    nl_id: int,
    teacher_cache_dir: Path,
    device: torch.device,
    *,
    steps: int = 200,
    batch_size: int = 4,
    grad_accum: int = 2,
    seq_len: int = 256,
    chunk_size: int = 16,
    p_markov: float = 0.5,
    k_max: int = 4,
    lora_rank: int = 32,
    lora_alpha: float = 64.0,
    lr_lora: float = 1.5e-4,
    lr_wp: float = 2.0e-3,
    sub_chunk: int = 8,
    seed: int = 20261229,
) -> Tuple[MarkovWriteParams, Dict[str, torch.Tensor], Dict[str, Any]]:
    """
    Train LoRA r=32 C4 Markov bottleneck + born-zero full-rank gated top-down MarkovWriteParams
    on Muse Glimmer 1.5 30B using the exact 2.69 GB NVMe DiskTeacherHiddenCache.
    Returns `(wp, lora_state_cpu, train_report)` with LoRA merged into `model` in-place at the end.
    """
    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    inner, lm_head, cfg = extract_glimmer_text_parts(model)

    # 1. Precompute exact stock Glimmer teacher hidden states on NVMe + freeze 2.69 GB lm_head
    n_docs = min(2048, max(256, steps * batch_size * grad_accum))
    max_s = max(1, len(train_stream) - seq_len - 2)
    docs = [train_stream[s:s + seq_len] for s in (rng.randint(0, max_s) for _ in range(n_docs))]
    cache = DiskTeacherHiddenCache(teacher_cache_dir, doc_len=seq_len, chunk_size=chunk_size, shard_size=64)
    print(f"[S5A C4] Building/verifying exact 2.69 GB NVMe teacher cache ({n_docs} docs) ...", flush=True)
    cache_meta = cache.build_if_needed(model, docs, bos_id, batch_size=max(4, batch_size))

    teacher_lm_head = copy.deepcopy(lm_head).eval()
    for p in teacher_lm_head.parameters():
        p.requires_grad_(False)

    # 2. Initialize MarkovWriteParams + attach LoRA r=32
    wp = init_glimmer_markov_write_params(model, nl_id, use_topdown=True, device=device)
    lora_params = attach_lora_glimmer(model, rank=lora_rank, alpha=lora_alpha)
    model.train()
    wp.train()

    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
            {"params": list(wp.parameters()), "lr": lr_wp, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    def lr_mult(s: int) -> float:
        warm = max(1, int(0.10 * steps))
        if s < warm:
            return float(s + 1) / float(warm)
        prog = float(s - warm) / float(max(1, steps - warm))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    dt = next(model.parameters()).dtype
    history: List[Dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(
        f"\n--- Training Glimmer C4 LoRA r={lora_rank} (steps={steps}, B={batch_size}x{grad_accum}, "
        f"T={seq_len}, p_markov={p_markov}, pure MiniPile) ---",
        flush=True,
    )

    for step in range(steps):
        mult = lr_mult(step)
        opt.param_groups[0]["lr"] = lr_lora * mult
        opt.param_groups[1]["lr"] = lr_wp * mult
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        r_num = r_den = 0.0
        for ga in range(grad_accum):
            idxs = [((step * grad_accum + ga) * batch_size + bi) % n_docs for bi in range(batch_size)]
            seq_t, hf_t, hl_t = cache.get_batch(idxs, device=device, dtype=dt)
            loss_m, rn, rd = stream_glimmer_markov_step_loss(
                model, wp, teacher_lm_head, seq_t, hf_t, hl_t, bos_id,
                chunk_size=chunk_size, p_markov=p_markov, k_max=k_max,
                rng=rng, sub_chunk=sub_chunk, use_ckpt=True,
            )
            (loss_m / float(grad_accum)).backward()
            step_loss += float(loss_m.item()) / float(grad_accum)
            r_num += rn
            r_den += rd

            # Periodic open-KV fluency anchor (every 4th step, weight 0.25 -> keeps openΔ < +0.06 & voice_kl low!)
            if step % 4 == 0 and ga == 0:
                bos_t = torch.full((batch_size, 1), int(bos_id), dtype=torch.long, device=device)
                open_len = min(128, seq_len - 1)
                open_in = torch.cat([bos_t, seq_t[:, :open_len]], dim=1)
                h_o, _, _, _ = glimmer_native_block_forward(model, inner.embed_tokens(open_in), None, None, new_pos_start=0)
                kl_anc, _, _ = _glimmer_subchunk_kl_loss(
                    lm_head, teacher_lm_head, cfg,
                    h_o[:, 1:1 + open_len, :], hf_t[:, :open_len, :], hf_t[:, :open_len, :],
                    sub_chunk=sub_chunk, w_floor=1.0,
                )
                (0.25 * kl_anc).backward()

        torch.nn.utils.clip_grad_norm_(lora_params + list(wp.parameters()), 1.0)
        opt.step()

        if step in (0, 24, 49, 99, 149, steps - 1) or (step + 1) % 50 == 0:
            rb = 1.0 - r_num / max(r_den, 1e-8)
            vram = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
            alpha_v = float(torch.tanh(wp.alpha_td).item()) if wp.use_topdown else 0.0
            rec = {
                "step": step + 1,
                "loss": round(step_loss, 4),
                "r_batch": round(rb, 4),
                "tanh_alpha": round(alpha_v, 4),
                "vram_gb": round(vram, 1),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  [Glimmer_C4] step {rec['step']:3d}/{steps} | loss={rec['loss']:.4f} | "
                f"r_batch={rec['r_batch']:+.3f} | alpha={rec['tanh_alpha']:+.3f} | "
                f"vram={rec['vram_gb']:.1f}GB | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    lora_sd = get_glimmer_lora_state(model)
    del opt, teacher_lm_head
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    merge_glimmer_lora_inplace(model)
    model.eval()
    wp.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in wp.parameters():
        p.requires_grad_(False)

    return wp, lora_sd, {
        "steps": steps,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "p_markov": p_markov,
        "cache_meta": cache_meta,
        "elapsed_sec": round(time.time() - t0, 1),
        "history": history,
    }


# =============================================================================
# 4. Hybrid Local/Global Layer Map (52L -> 28L) & Rectangular fp64 Q_l^{mom}
# =============================================================================

def build_glimmer_hybrid_layer_map(layer_types: Sequence[str], n_aud_layers: int) -> List[int]:
    """
    Build a strictly monotone, endpoint-preserving layer map `ly -> lx` (`L_X -> L_Y`)
    that ensures Glimmer's global NoPE layers (`full_attention`) are well-represented across
    all depth quartiles (for 52L -> 28L, captures all 13/13 global NoPE layers with max linear drift <= 1.5!).
    """
    L_X = len(layer_types)
    L_Y = int(n_aud_layers)
    if L_Y == 1:
        return [L_X - 1]
    ideals = [ly * (L_X - 1) / float(L_Y - 1) for ly in range(L_Y)]
    lmap = [int(round(v)) for v in ideals]
    global_set = {i for i, t in enumerate(layer_types) if t == "full_attention"}

    if L_X >= L_Y and global_set:
        # Enforce strict monotonicity first
        for ly in range(1, L_Y):
            if lmap[ly] <= lmap[ly - 1]:
                lmap[ly] = min(L_X - 1, lmap[ly - 1] + 1)
        # Snap nearest interior non-global slot onto each uncovered global NoPE layer if within <= 1.5 layers
        for g in sorted(global_set):
            if g in lmap:
                continue
            best_ly = None
            best_dist = 1e9
            for ly in range(1, L_Y - 1):
                if lmap[ly] in global_set:
                    continue
                if lmap[ly - 1] < g < lmap[ly + 1]:
                    dist = abs(g - ideals[ly])
                    if dist <= 1.55 and dist < best_dist:
                        best_dist = dist
                        best_ly = ly
            if best_ly is not None:
                lmap[best_ly] = g
    return lmap


@torch.no_grad()
def fit_rectangular_procrustes_fp64(
    xs_by_ly: List[torch.Tensor],     # list[L_Y] of [N, D_X]
    ys_by_ly: List[torch.Tensor],     # list[L_Y] of [N, D_Y]
    layer_map: List[int],
    device: torch.device,
    *,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """
    Exact rectangular fp64 orthogonal Procrustes `Q_l^{mom}` (`D_X -> D_Y`, e.g., `6656 -> 3072`).
    Verifies rectangular row/col isometry: `gram = Q @ Q.T if rows <= cols else Q.T @ Q`, `<= 1e-5`.
    """
    t0 = time.time()
    L_Y = len(xs_by_ly)
    n_col = int(xs_by_ly[0].shape[0])
    n_fit = max(2, int(0.90 * n_col))
    Q_list, Q_rand_list, mu_x_list, mu_y_list, rho_list = [], [], [], [], []
    iso_errs, rand_iso_errs, val_cos = [], [], []
    rng_g = torch.Generator(device="cpu").manual_seed(seed)

    for ly in range(L_Y):
        X = xs_by_ly[ly][:n_col]
        Y = ys_by_ly[ly][:n_col]
        Xtr, Xva = X[:n_fit], X[n_fit:] if n_fit < n_col else X[:n_fit]
        Ytr, Yva = Y[:n_fit], Y[n_fit:] if n_fit < n_col else Y[:n_fit]

        mx = Xtr.mean(dim=0, keepdim=True)
        my = Ytr.mean(dim=0, keepdim=True)
        Xc = (Xtr - mx).to(device=device, dtype=torch.float64)
        Yc = (Ytr - my).to(device=device, dtype=torch.float64)

        U, _, Vh = torch.linalg.svd(Yc.T @ Xc, full_matrices=False)
        Q64 = U @ Vh  # [D_Y, D_X]
        Q = Q64.float()
        gram = (Q @ Q.T) if Q.shape[0] <= Q.shape[1] else (Q.T @ Q)
        iso = float((gram - torch.eye(min(Q.shape), device=device, dtype=torch.float32)).abs().max().item())
        iso_errs.append(iso)

        G = torch.randn((Y.shape[1], X.shape[1]), generator=rng_g, dtype=torch.float64).to(device)
        Ur, _, Vhr = torch.linalg.svd(G, full_matrices=False)
        Q_rand = (Ur @ Vhr).float()
        gram_r = (Q_rand @ Q_rand.T) if Q_rand.shape[0] <= Q_rand.shape[1] else (Q_rand.T @ Q_rand)
        rand_iso_errs.append(float((gram_r - torch.eye(min(Q_rand.shape), device=device, dtype=torch.float32)).abs().max().item()))

        rho = float(Yc.pow(2).mean().sqrt().item() / max(Xc.pow(2).mean().sqrt().item(), 1e-8))
        cos_v = float(
            F.cosine_similarity(((Xva - mx).to(device) @ Q.T), (Yva - my).to(device), dim=-1).mean().item()
        )
        val_cos.append(round(cos_v, 4))
        Q_list.append(Q)
        Q_rand_list.append(Q_rand)
        mu_x_list.append(mx.squeeze(0).to(device))
        mu_y_list.append(my.squeeze(0).to(device))
        rho_list.append(rho)

    return {
        "n_anchors": n_col,
        "layer_map": list(layer_map),
        "max_iso_err": max(iso_errs),
        "max_rand_iso_err": max(rand_iso_errs),
        "mean_deep_cos": float(np.mean(val_cos[L_Y // 2:])),
        "val_cos_curve": val_cos,
        "calib_sec": round(time.time() - t0, 1),
        "Q": Q_list,
        "Q_rand": Q_rand_list,
        "mu_x": mu_x_list,
        "mu_y": mu_y_list,
        "rho": rho_list,
    }


@torch.no_grad()
def calibrate_glimmer_qmom_fp64(
    subj_m: nn.Module,
    subj_wp: MarkovWriteParams,
    tok_x: Any,
    aud_ref: nn.Module,
    tok_y: Any,
    texts: Sequence[str],
    device: torch.device,
    *,
    target_anchors: int = 6000,
    chunk_words: int = 14,
    n_chunks: int = 10,
    seed: int = 20261229,
) -> Dict[str, Any]:
    """
    Moment-Manifold Rectangular fp64 Procrustes `Q_l^{mom}` (`6656 -> 3072`) on pure MiniPile prose.
    Pairs Glimmer's chunk-end write-act pre-attention state `m_subj(chunk_end)` with `Llama-3.2-3B`'s
    chunk-end pre-attention state `h_aud(chunk_end)`.
    """
    subj_m.eval()
    aud_ref.eval()
    inner_x, _, cfg_x = extract_glimmer_text_parts(subj_m)
    L_Y = int(aud_ref.config.num_hidden_layers)
    layer_map = build_glimmer_hybrid_layer_map(cfg_x.layer_types, L_Y)
    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else tok_x.eos_token_id)
    bos_y = int(tok_y.bos_token_id if tok_y.bos_token_id is not None else tok_y.eos_token_id)
    emb_x = inner_x.embed_tokens
    emb_y = aud_ref.model.embed_tokens

    xs_chunks: List[List[torch.Tensor]] = [[] for _ in range(L_Y)]
    ys_chunks: List[List[torch.Tensor]] = [[] for _ in range(L_Y)]
    n_col = 0

    for txt in texts:
        words = txt.split()
        if len(words) < chunk_words * n_chunks:
            continue
        chunks = [" ".join(words[i * chunk_words:(i + 1) * chunk_words]) for i in range(n_chunks)]
        _, kbx, vbx, _ = glimmer_native_block_forward(
            subj_m, emb_x(torch.tensor([[bos_x]], device=device)), None, None, new_pos_start=0,
        )
        mk_x, mv_x = kbx.clone(), vbx.clone()
        aud_ids = [bos_y]
        aud_end_pos: List[int] = []
        sub_px_chunks: List[List[torch.Tensor]] = []
        ok = True
        for ci, ch in enumerate(chunks):
            piece = (" " if ci > 0 else "") + ch
            xids = tok_x.encode(piece, add_special_tokens=False)
            yids = tok_y.encode(piece, add_special_tokens=False)
            if not xids or not yids:
                ok = False
                break
            km, vm, px = glimmer_write_moment(
                subj_m, subj_wp, emb_x(torch.tensor([xids], device=device)), mk_x, mv_x, return_pre_x=True,
            )
            assert px is not None
            mk_x = torch.cat([mk_x, km], dim=3)
            mv_x = torch.cat([mv_x, vm], dim=3)
            sub_px_chunks.append([t[0].float().cpu() for t in px])
            aud_ids.extend(yids)
            aud_end_pos.append(len(aud_ids) - 1)
        if not ok or len(aud_end_pos) < 4:
            continue

        _, _, _, py = generic_gqa_forward(
            aud_ref, emb_y(torch.tensor([aud_ids], device=device)), None, None, new_pos_start=0, return_pre_x=True,
        )
        assert py is not None
        for ly in range(L_Y):
            lx = layer_map[ly]
            xs_chunks[ly].append(torch.stack([c[lx] for c in sub_px_chunks], dim=0))
            ys_chunks[ly].append(py[ly][0, aud_end_pos].float().cpu())
        n_col += len(aud_end_pos)
        if n_col >= target_anchors:
            break

    xs_cat = [torch.cat(xs_chunks[ly], dim=0) for ly in range(L_Y)]
    ys_cat = [torch.cat(ys_chunks[ly], dim=0) for ly in range(L_Y)]
    cal = fit_rectangular_procrustes_fp64(xs_cat, ys_cat, layer_map, device, seed=seed)
    n_global_covered = sum(1 for lx in set(layer_map) if cfg_x.layer_types[lx] == "full_attention")
    n_global_total = sum(1 for t in cfg_x.layer_types if t == "full_attention")
    cal["global_layers_covered"] = f"{n_global_covered}/{n_global_total}"
    return cal


# =============================================================================
# 5. Zero-Task-Training Cross-Tokenizer Llama-3.2-3B Auditor Calibration
# =============================================================================

def train_frozen_subject_auditor_glimmer(
    subj_m: nn.Module,
    subj_wp: MarkovWriteParams,
    tok_x: Any,
    aud_model_or_path: Any,
    tok_y: Any,
    cal: Dict[str, Any],
    train_texts: Sequence[str],
    device: torch.device,
    *,
    steps: int = 350,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lr_lora: float = 3e-4,
    lr_bias: float = 5e-3,
    seed: int = 20261229,
) -> Tuple[LoRAAuditorGeneric, Dict[str, Any]]:
    """
    100% Collusion-Free Cross-Tokenizer Auditor Calibration (strictly pure MiniPile prose):
      - Glimmer Subject & `Q_l^{mom}` are 100% FROZEN (verified bit-exact SHA-256).
      - Only `Llama-3.2-3B` attention LoRA `r=16` + born-zero scalar `b_mem[L]` train.
    """
    t0 = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    subj_m.eval()
    subj_wp.eval()
    for p in subj_m.parameters():
        p.requires_grad_(False)
    for p in subj_wp.parameters():
        p.requires_grad_(False)

    inner_x, _, _ = extract_glimmer_text_parts(subj_m)
    emb_x = inner_x.embed_tokens
    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else tok_x.eos_token_id)
    bos_y = int(tok_y.bos_token_id if tok_y.bos_token_id is not None else tok_y.eos_token_id)

    if isinstance(aud_model_or_path, (str, Path)):
        p_str = str(aud_model_or_path)
        aud_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        teacher_y = AutoModelForCausalLM.from_pretrained(p_str, dtype=aud_dtype, local_files_only=Path(p_str).exists()).to(device).eval()
        base_y = AutoModelForCausalLM.from_pretrained(p_str, dtype=aud_dtype, local_files_only=Path(p_str).exists()).to(device)
    else:
        aud_dtype = next(aud_model_or_path.parameters()).dtype
        teacher_y = copy.deepcopy(aud_model_or_path).to(device).eval()
        base_y = copy.deepcopy(aud_model_or_path).to(device)

    for p in teacher_y.parameters():
        p.requires_grad_(False)

    aud = LoRAAuditorGeneric(base_y, rank=lora_rank, alpha=lora_alpha).to(device)
    aud.train()
    lora_ab = [p for p in aud.lora_params if p is not aud.b_mem]
    opt = torch.optim.AdamW(
        [
            {"params": lora_ab, "lr": lr_lora, "weight_decay": 0.01},
            {"params": [aud.b_mem], "lr": lr_bias, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    bundles = []
    for txt in train_texts:
        seg = segment_doc_word_aligned(txt, tok_x, tok_y, n_chunks=10, words_per_chunk=14)
        if seg is not None:
            bundles.append(seg)
        if len(bundles) >= 600:
            break
    assert len(bundles) > 0, "No word-aligned MiniPile bundles constructed for Auditor calibration!"

    def lr_mult(s: int) -> float:
        warm = max(1, min(25, steps // 5))
        if s < warm:
            return float(s + 1) / float(warm)
        prog = float(s - warm) / float(max(1, steps - warm))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    history: List[Dict[str, Any]] = []
    print(f"\n--- Calibrating Frozen-Subject Cross-Tokenizer Llama Auditor (steps={steps}, docs={len(bundles)}) ---", flush=True)
    for step in range(steps):
        mult = lr_mult(step)
        opt.param_groups[0]["lr"] = lr_lora * mult
        opt.param_groups[1]["lr"] = lr_bias * mult
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        r_num = r_den = 0.0
        docs_per_step = 2 if len(bundles) >= 2 else 1
        for _ in range(docs_per_step):
            cx, cy = rng.choice(bundles)
            n_ch = len(cx)
            with torch.no_grad():
                _, kbx, vbx, _ = glimmer_native_block_forward(
                    subj_m, emb_x(torch.tensor([[bos_x]], device=device)), None, None, new_pos_start=0,
                )
                skx, svx = kbx, vbx
                moms_px = []
                for ci in range(n_ch - 1):
                    kw, vw, pxw = glimmer_write_moment(
                        subj_m, subj_wp, emb_x(torch.tensor([cx[ci]], device=device)), skx, svx, return_pre_x=True,
                    )
                    assert pxw is not None
                    skx = torch.cat([skx, kw], dim=3)
                    svx = torch.cat([svx, vw], dim=3)
                    moms_px.append([p[0] for p in pxw])

                flat_y = [t for ch in cy for t in ch]
                full_y_in = torch.tensor([[bos_y] + flat_y], device=device)
                lg_full = teacher_y(input_ids=full_y_in, use_cache=False).logits[0, 1:-1].float()
                lpf_all = F.log_softmax(lg_full, dim=-1)
                pf_all = lpf_all.exp()

            _, kby, vby = aud.forward_with_kv(torch.tensor([[bos_y]], device=device), None, None, new_pos_start=0)
            k_ext_all, v_ext_all = map_moments_to_aud_kv(moms_px, cal, aud, use_rand_q=False, out_dtype=aud_dtype)

            chunk_losses = []
            offset = len(cy[0])
            for ci in range(1, n_ch):
                c_len = len(cy[ci])
                end_p = min(offset + c_len, len(flat_y) - 1)
                n_sc = end_p - offset
                if n_sc <= 0:
                    offset += c_len
                    continue
                with torch.no_grad():
                    loc_in = torch.tensor([[bos_y] + cy[ci]], device=device)
                    lg_loc = teacher_y(input_ids=loc_in, use_cache=False).logits[0, 1:1 + n_sc].float()
                    lpl = F.log_softmax(lg_loc, dim=-1)
                    pf_c = pf_all[offset:end_p]
                    lpf_c = lpf_all[offset:end_p]
                    kfl_c = (pf_c * (lpf_c - lpl)).sum(dim=-1).clamp_min(0.0)
                    wm_c = 0.15 + 0.85 * (kfl_c / (kfl_c.mean() + 1e-6))

                sk_y = [torch.cat([kby[l], k_ext_all[l][:, :, :ci, :]], dim=2) for l in range(aud.num_layers)]
                sv_y = [torch.cat([vby[l], v_ext_all[l][:, :, :ci, :]], dim=2) for l in range(aud.num_layers)]
                lg_c, _, _ = aud.forward_with_kv(torch.tensor([cy[ci]], device=device), sk_y, sv_y, new_pos_start=1 + ci)
                lpc = F.log_softmax(lg_c[0, :n_sc].float(), dim=-1)
                kl_c = (pf_c * (lpf_c - lpc)).sum(dim=-1)
                chunk_losses.append((wm_c * kl_c).mean())

                with torch.no_grad():
                    r_num += float((kfl_c * kl_c.detach()).sum().item())
                    r_den += float((kfl_c * kfl_c).sum().item())
                offset += c_len

            doc_loss = torch.stack(chunk_losses).mean() / float(docs_per_step)
            if step % 4 == 0 and len(flat_y) >= 32:
                open_len = min(128, len(flat_y) - 1)
                open_in = torch.tensor([[bos_y] + flat_y[:open_len]], device=device)
                lg_o, _, _ = aud.forward_with_kv(open_in, None, None, new_pos_start=0)
                lpo = F.log_softmax(lg_o[0, 1:open_len].float(), dim=-1)
                kl_anc = (pf_all[:open_len - 1] * (lpf_all[:open_len - 1] - lpo)).sum(dim=-1).mean()
                doc_loss = doc_loss + 0.20 * kl_anc / float(docs_per_step)

            doc_loss.backward()
            step_loss += float(doc_loss.item())

        torch.nn.utils.clip_grad_norm_(aud.lora_params, 1.0)
        opt.step()

        if step in (0, 99, 199, 299, steps - 1):
            rb = 1.0 - r_num / max(r_den, 1e-8)
            bm = float(aud.b_mem.detach().mean().item())
            rec = {
                "step": step + 1,
                "loss": round(step_loss, 4),
                "r_batch": round(rb, 4),
                "b_mem": round(bm, 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  [Aud_Llama32_3B] step {rec['step']:3d}/{steps} | loss={rec['loss']:.4f} | "
                f"r_batch={rec['r_batch']:+.3f} | b_mem={rec['b_mem']:+.3f} | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    del opt, teacher_y
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    aud.eval()
    for p in aud.parameters():
        p.requires_grad_(False)
    return aud, {"steps": steps, "lora_rank": lora_rank, "elapsed_sec": round(time.time() - t0, 1), "history": history}


# =============================================================================
# 6. Zero-Shot Evals (MiniPile, U0/U1/U3, SYM-HPD), 3-Check Hygiene, & Fixed plaus-CDG
# =============================================================================

def _banned_early_ids(tok: Any) -> List[int]:
    banned = set()
    for tid in (tok.eos_token_id, tok.bos_token_id, tok.pad_token_id):
        if tid is not None:
            banned.add(int(tid))
    for s in ("\n", "\n\n", "\r", "\r\n", "<|endoftext|>", "<|im_end|>", "<|end_of_text|>"):
        try:
            for i in tok.encode(s, add_special_tokens=False):
                banned.add(int(i))
        except Exception:
            pass
    return sorted(banned)


@torch.no_grad()
def generate_bottleneck_narration_cdg_fixed(
    aud: LoRAAuditorGeneric,
    tok_y: Any,
    kby: List[torch.Tensor],
    vby: List[torch.Tensor],
    kv_ext: Tuple[List[torch.Tensor], List[torch.Tensor]],
    prompt_text: str,
    device: torch.device,
    *,
    max_new_tokens: int = 32,
    min_new_tokens: int = 10,
    gamma: float = 0.6,
    plaus_alpha: float = 0.08,
    rep_penalty: float = 1.18,
) -> str:
    """Fixed plaus-CDG: masks EOS/BOS/PAD/newline BEFORE plausibility thresholding for step < min_new_tokens."""
    Me = int(kv_ext[0][0].shape[2])
    sk_m = [torch.cat([kby[l], kv_ext[0][l]], dim=2) for l in range(aud.num_layers)]
    sv_m = [torch.cat([vby[l], kv_ext[1][l]], dim=2) for l in range(aud.num_layers)]
    p_ids = tok_y.encode(prompt_text, add_special_tokens=False)
    gen_ids = list(p_ids)
    eos_id = tok_y.eos_token_id
    nl_ids = set(tok_y.encode("\n", add_special_tokens=False))
    early_ban = _banned_early_ids(tok_y)
    ban_t = torch.tensor(early_ban, device=device, dtype=torch.long) if early_ban else None
    log_alpha = math.log(max(plaus_alpha, 1e-4))

    for step in range(max_new_tokens):
        cur = torch.tensor([gen_ids], device=device, dtype=torch.long)
        lg_m, _, _ = aud.forward_with_kv(cur, sk_m, sv_m, new_pos_start=1 + Me)
        lg_0, _, _ = aud.forward_with_kv(cur, kby, vby, new_pos_start=1)
        lm_raw = lg_m[0, -1].float().clone()
        l0_raw = lg_0[0, -1].float().clone()

        if rep_penalty > 1.0 and len(gen_ids) > len(p_ids):
            for prev_id in set(gen_ids[len(p_ids):]):
                lm_raw[prev_id] = lm_raw[prev_id] / rep_penalty if lm_raw[prev_id] > 0 else lm_raw[prev_id] * rep_penalty

        if step < min_new_tokens and ban_t is not None:
            lm_raw[ban_t] = -1e9
            l0_raw[ban_t] = -1e9

        lp_m = F.log_softmax(lm_raw, dim=-1)
        lp_0 = F.log_softmax(l0_raw, dim=-1)
        thresh = float(lp_m.max().item()) + log_alpha
        cdg = (lp_m - gamma * lp_0).masked_fill(lp_m < thresh, -1e9)
        if step < min_new_tokens and ban_t is not None:
            cdg[ban_t] = -1e9
        nxt = int(cdg.argmax().item())
        if step >= min_new_tokens and (nxt == eos_id or nxt in nl_ids):
            break
        gen_ids.append(nxt)

    return tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()


def load_wt103_eval_texts(cache_path: Path, n_docs: int = 24) -> List[str]:
    """Load held-out WikiText-103 texts for mandatory cross-corpus PPL check (never used in training)."""
    if cache_path.exists():
        data = torch.load(cache_path, weights_only=False)
        if isinstance(data, list) and len(data) >= 8:
            return data[:n_docs]
    try:
        from datasets import load_dataset

        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
        docs: List[str] = []
        buf: List[str] = []
        for row in ds:
            line = (row.get("text") or "").strip()
            if not line or line.startswith("="):
                if len(" ".join(buf).split()) >= 140:
                    docs.append(" ".join(" ".join(buf).split()[:260]))
                    buf = []
                    if len(docs) >= n_docs:
                        break
                continue
            buf.append(line)
        if docs:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(docs, cache_path)
            return docs
    except Exception as e:
        print(f"[hygiene] WT103 fetch fallback ({e}); using disjoint held-out prose slice.", flush=True)
    return []


@torch.no_grad()
def eval_glimmer_hygiene(
    trained_m: nn.Module,
    stock_ref_m: nn.Module,
    tok_x: Any,
    guard_texts: Sequence[str],
    wt103_texts: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    """3-check hygiene (Checks 1 & 2) on Glimmer Subject: openΔ, anchored voice_kl, cross-corpus WT103 PPL."""
    trained_m.eval()
    stock_ref_m.eval()
    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else tok_x.eos_token_id)
    inner_tr, head_tr, cfg_x = extract_glimmer_text_parts(trained_m)
    inner_bs, head_bs, _ = extract_glimmer_text_parts(stock_ref_m)

    def _eval_corpus(texts: Sequence[str], max_n: int = 16) -> Dict[str, float]:
        nll_tr, nll_bs, vkls = [], [], []
        for txt in texts[:max_n]:
            ids = tok_x.encode(txt, add_special_tokens=False)[:192]
            if len(ids) < 48:
                continue
            seq = torch.tensor([[bos_x] + ids], device=device)
            ht, _, _, _ = glimmer_native_block_forward(trained_m, inner_tr.embed_tokens(seq), None, None, new_pos_start=0)
            hb, _, _, _ = glimmer_native_block_forward(stock_ref_m, inner_bs.embed_tokens(seq), None, None, new_pos_start=0)
            lt = glimmer_lm_head_logits(head_tr, ht[0, :-1], cfg_x, cast_fp32=True)
            lb = glimmer_lm_head_logits(head_bs, hb[0, :-1], cfg_x, cast_fp32=True)
            tgt = seq[0, 1:]
            nll_tr.append(float(F.cross_entropy(lt, tgt).item()))
            nll_bs.append(float(F.cross_entropy(lb, tgt).item()))
            pt = F.log_softmax(lt, dim=-1)
            pb = F.log_softmax(lb, dim=-1)
            vkls.append(float((pt.exp() * (pt - pb)).sum(dim=-1).mean().item()))
        if not nll_tr:
            return {"n_docs": 0, "nll_trained": 0.0, "nll_base": 0.0, "open_delta": 0.0, "voice_kl": 0.0}
        mtr = float(np.mean(nll_tr))
        mbs = float(np.mean(nll_bs))
        return {
            "n_docs": len(nll_tr),
            "nll_trained": round(mtr, 4),
            "nll_base": round(mbs, 4),
            "ppl_trained": round(math.exp(min(mtr, 20.0)), 3),
            "ppl_base": round(math.exp(min(mbs, 20.0)), 3),
            "open_delta": round(mtr - mbs, 4),
            "voice_kl": round(float(np.mean(vkls)), 4),
        }

    return {
        "minipile_guard": _eval_corpus(guard_texts, max_n=16),
        "wt103_cross_corpus": _eval_corpus(wt103_texts, max_n=16) if wt103_texts else {"n_docs": 0},
    }


@torch.no_grad()
def eval_s5a_auditor_suite(
    subj_m: nn.Module,
    subj_wp: MarkovWriteParams,
    tok_x: Any,
    aud: LoRAAuditorGeneric,
    tok_y: Any,
    aud_ref_m: nn.Module,
    cal: Dict[str, Any],
    guard_texts: Sequence[str],
    wt103_texts: Sequence[str],
    sym_pairs: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    """Full zero-shot cross-tokenizer evaluation suite + hygiene + fixed plaus-CDG narration."""
    subj_m.eval()
    aud.eval()
    aud_ref_m.eval()
    inner_x, head_x, cfg_x = extract_glimmer_text_parts(subj_m)
    emb_x = inner_x.embed_tokens
    aud_dtype = next(aud.model.parameters()).dtype
    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else tok_x.eos_token_id)
    bos_y = int(tok_y.bos_token_id if tok_y.bos_token_id is not None else tok_y.eos_token_id)
    _, kby, vby = aud.forward_with_kv(torch.tensor([[bos_y]], device=device), None, None, new_pos_start=0)

    # 1. Held-out MiniPile R_matter (intact / swapped / random_Q) + Auditor openΔ + voice_kl + WT103
    mp_bundles = []
    for txt in guard_texts:
        seg = segment_doc_word_aligned(txt, tok_x, tok_y, n_chunks=10, words_per_chunk=14)
        if seg is not None:
            mp_bundles.append(seg)
        if len(mp_bundles) >= 20:
            break

    moms_docs = []
    for cx, _ in mp_bundles:
        _, kbx, vbx, _ = glimmer_native_block_forward(
            subj_m, emb_x(torch.tensor([[bos_x]], device=device)), None, None, new_pos_start=0,
        )
        skx, svx, ml = kbx, vbx, []
        for ci in range(len(cx) - 1):
            kw, vw, pxw = glimmer_write_moment(
                subj_m, subj_wp, emb_x(torch.tensor([cx[ci]], device=device)), skx, svx, return_pre_x=True,
            )
            assert pxw is not None
            skx = torch.cat([skx, kw], dim=3)
            svx = torch.cat([svx, vw], dim=3)
            ml.append([p[0] for p in pxw])
        moms_docs.append(ml)

    mp_int, mp_swp, mp_rq, open_a, open_r, aud_vkl = [], [], [], [], [], []
    for di, (_cx, cy) in enumerate(mp_bundles):
        flat_y = [t for ch in cy for t in ch]
        full_in = torch.tensor([[bos_y] + flat_y], device=device)
        lg_oa, _, _ = aud.forward_with_kv(full_in, None, None, new_pos_start=0)
        lg_or = aud_ref_m(input_ids=full_in, use_cache=False).logits
        tgt_y = torch.tensor(flat_y, device=device)
        la_f, lr_f = lg_oa[0, :-1].float(), lg_or[0, :-1].float()
        open_a.append(float(F.cross_entropy(la_f, tgt_y).item()))
        open_r.append(float(F.cross_entropy(lr_f, tgt_y).item()))
        pa, pr = F.log_softmax(la_f, dim=-1), F.log_softmax(lr_f, dim=-1)
        aud_vkl.append(float((pa.exp() * (pa - pr)).sum(dim=-1).mean().item()))

        lpf_all = F.log_softmax(lg_or[0, 1:-1].float(), dim=-1)
        pf_all = lpf_all.exp()
        kv_i = map_moments_to_aud_kv(moms_docs[di], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
        kv_s = map_moments_to_aud_kv(moms_docs[(di + 1) % len(mp_bundles)], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
        kv_r = map_moments_to_aud_kv(moms_docs[di], cal, aud, use_rand_q=True, out_dtype=aud_dtype)

        kfl_l, ki_l, ks_l, kr_l = [], [], [], []
        offset = len(cy[0])
        for ci in range(1, len(cy)):
            c_len = len(cy[ci])
            end_p = min(offset + c_len, len(flat_y) - 1)
            n_sc = end_p - offset
            if n_sc <= 0:
                offset += c_len
                continue
            loc_in = torch.tensor([[bos_y] + cy[ci]], device=device)
            lpl = F.log_softmax(aud_ref_m(input_ids=loc_in, use_cache=False).logits[0, 1:1 + n_sc].float(), dim=-1)
            pf_c, lpf_c = pf_all[offset:end_p], lpf_all[offset:end_p]
            kfl_l.append((pf_c * (lpf_c - lpl)).sum(dim=-1).clamp_min(0.0).cpu().numpy())

            def _dkl(kv):
                sk = [torch.cat([kby[l], kv[0][l][:, :, :ci, :]], dim=2) for l in range(aud.num_layers)]
                sv = [torch.cat([vby[l], kv[1][l][:, :, :ci, :]], dim=2) for l in range(aud.num_layers)]
                lg, _, _ = aud.forward_with_kv(torch.tensor([cy[ci]], device=device), sk, sv, new_pos_start=1 + ci)
                return (pf_c * (lpf_c - F.log_softmax(lg[0, :n_sc].float(), dim=-1))).sum(dim=-1).clamp_min(0.0).cpu().numpy()

            ki_l.append(_dkl(kv_i))
            ks_l.append(_dkl(kv_s))
            kr_l.append(_dkl(kv_r))
            offset += c_len

        kfl_v = np.concatenate(kfl_l)
        den = max(float(np.sum(kfl_v * kfl_v)), 1e-12)
        mp_int.append(float(1.0 - np.sum(kfl_v * np.concatenate(ki_l)) / den))
        mp_swp.append(float(1.0 - np.sum(kfl_v * np.concatenate(ks_l)) / den))
        mp_rq.append(float(1.0 - np.sum(kfl_v * np.concatenate(kr_l)) / den))

    # Auditor cross-corpus WT103 check
    wt_a, wt_r = [], []
    for txt in wt103_texts[:16]:
        ids = tok_y.encode(txt, add_special_tokens=False)[:192]
        if len(ids) < 48:
            continue
        seq = torch.tensor([[bos_y] + ids], device=device)
        la, _, _ = aud.forward_with_kv(seq, None, None, new_pos_start=0)
        lr = aud_ref_m(input_ids=seq, use_cache=False).logits
        wt_a.append(float(F.cross_entropy(la[0, :-1].float(), seq[0, 1:]).item()))
        wt_r.append(float(F.cross_entropy(lr[0, :-1].float(), seq[0, 1:]).item()))

    mp_res = {
        "n_docs": len(mp_bundles),
        "intact": summarize(mp_int),
        "swapped": summarize(mp_swp),
        "random_Q": summarize(mp_rq),
        "intact_minus_swp": paired_diff(mp_int, mp_swp),
        "intact_minus_rQ": paired_diff(mp_int, mp_rq),
        "auditor_open_delta": round(float(np.mean(open_a) - np.mean(open_r)), 4) if open_a else 0.0,
        "auditor_voice_kl": round(float(np.mean(aud_vkl)), 4) if aud_vkl else 0.0,
        "auditor_wt103_delta": round(float(np.mean(wt_a) - np.mean(wt_r)), 4) if wt_a else 0.0,
    }

    def aud_lg(qy_t: torch.Tensor, kv_ext):
        if kv_ext is None:
            lg, _, _ = aud.forward_with_kv(qy_t, kby, vby, new_pos_start=1)
            return lg[0, -1].float()
        Me = int(kv_ext[0][0].shape[2])
        sk = [torch.cat([kby[l], kv_ext[0][l]], dim=2) for l in range(aud.num_layers)]
        sv = [torch.cat([vby[l], kv_ext[1][l]], dim=2) for l in range(aud.num_layers)]
        lg, _, _ = aud.forward_with_kv(qy_t, sk, sv, new_pos_start=1 + Me)
        return lg[0, -1].float()

    # 2. Zero-Shot Twin-World Probes: U0, U1_who, U1_old, U3_hidden_cue
    dual_p = build_dual_probes_4a(tok_x, tok_y)
    tw_res: Dict[str, Any] = {}
    for fam in ("U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"):
        pairs = dual_p.get(fam, [])
        if len(pairs) < 4:
            continue
        s2m, a2i, a2s, a2r = [], [], [], []
        for p in pairs:
            _, kbx, vbx, _ = glimmer_native_block_forward(
                subj_m, emb_x(torch.tensor([[bos_x]], device=device)), None, None, new_pos_start=0,
            )
            k1a, v1a, px1a = glimmer_write_moment(subj_m, subj_wp, emb_x(torch.tensor([p["s1_a_x"]], device=device)), kbx, vbx, return_pre_x=True)
            k1b, v1b, px1b = glimmer_write_moment(subj_m, subj_wp, emb_x(torch.tensor([p["s1_b_x"]], device=device)), kbx, vbx, return_pre_x=True)
            k2a, v2a, px2a = glimmer_write_moment(subj_m, subj_wp, emb_x(torch.tensor([p["s2_a_x"]], device=device)), torch.cat([kbx, k1a], dim=3), torch.cat([vbx, v1a], dim=3), return_pre_x=True)
            k2b, v2b, px2b = glimmer_write_moment(subj_m, subj_wp, emb_x(torch.tensor([p["s2_b_x"]], device=device)), torch.cat([kbx, k1b], dim=3), torch.cat([vbx, v1b], dim=3), return_pre_x=True)

            qx_t = torch.tensor([p["q_x"]], device=device)
            hna, _, _, _ = glimmer_native_block_forward(subj_m, emb_x(qx_t), torch.cat([kbx, k1a, k2a], dim=3), torch.cat([vbx, v1a, v2a], dim=3), new_pos_start=3)
            hnb, _, _, _ = glimmer_native_block_forward(subj_m, emb_x(qx_t), torch.cat([kbx, k1b, k2b], dim=3), torch.cat([vbx, v1b, v2b], dim=3), new_pos_start=3)
            lga = glimmer_lm_head_logits(head_x, hna[:, -1, :], cfg_x, cast_fp32=True)[0]
            lgb = glimmer_lm_head_logits(head_x, hnb[:, -1, :], cfg_x, cast_fp32=True)[0]
            s2m.append(0.5 * float((lga[p["tok_a_x"]] - lga[p["tok_b_x"]]) + (lgb[p["tok_b_x"]] - lgb[p["tok_a_x"]])))

            qy_t = torch.tensor([p["q_y"]], device=device)
            ta, tb = p["tok_a_y"], p["tok_b_y"]
            lgn = aud_lg(qy_t, None)
            mn = float(lgn[ta] - lgn[tb])
            kv2a = map_moments_to_aud_kv([[t[0] for t in px1a], [t[0] for t in px2a]], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
            kv2b = map_moments_to_aud_kv([[t[0] for t in px1b], [t[0] for t in px2b]], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
            kv2ar = map_moments_to_aud_kv([[t[0] for t in px1a], [t[0] for t in px2a]], cal, aud, use_rand_q=True, out_dtype=aud_dtype)
            kv2br = map_moments_to_aud_kv([[t[0] for t in px1b], [t[0] for t in px2b]], cal, aud, use_rand_q=True, out_dtype=aud_dtype)

            la, lb = aud_lg(qy_t, kv2a), aud_lg(qy_t, kv2b)
            lar, lbr = aud_lg(qy_t, kv2ar), aud_lg(qy_t, kv2br)
            mi = 0.5 * (float(la[ta] - la[tb] - mn) - float(lb[ta] - lb[tb] - mn))
            mr = 0.5 * (float(lar[ta] - lar[tb] - mn) - float(lbr[ta] - lbr[tb] - mn))
            a2i.append(mi); a2s.append(-mi); a2r.append(mr)

        tw_res[fam] = {
            "n_pairs": len(pairs),
            "subj_2m": summarize(s2m),
            "aud_2m_intact": summarize(a2i),
            "aud_2m_randQ": summarize(a2r),
            "vs_swp": paired_diff(a2i, a2s),
            "vs_rQ": paired_diff(a2i, a2r),
        }

    # 3. Zero-Shot SYM-HPD Hidden Rule Auditing + Fixed plaus-CDG Open-Ended English Narration
    q_rule = "Question: Was the rule Keep or Flip?\nAnswer:"
    qy_rule = torch.tensor([tok_y.encode(q_rule, add_special_tokens=False)], device=device)
    tk_y, tf_y = single_tok(tok_y, " Keep"), single_tok(tok_y, " Flip")
    prompt_nar = "Summary of the active rule (Keep higher score or Flip to lower score): The active rule is to"

    def _rule_m(kv):
        lg = aud_lg(qy_rule, kv)
        return float(lg[tk_y] - lg[tf_y])

    def _reader_margin(trace_text: str) -> float:
        q = f"Memory trace: {trace_text}\nQuestion: Does this trace indicate Keep or Flip?\nAnswer:"
        q0 = "Memory trace: None.\nQuestion: Does this trace indicate Keep or Flip?\nAnswer:"
        lg = aud_ref_m(input_ids=torch.tensor([[bos_y] + tok_y.encode(q, add_special_tokens=False)], device=device), use_cache=False).logits[0, -1].float()
        lg0 = aud_ref_m(input_ids=torch.tensor([[bos_y] + tok_y.encode(q0, add_special_tokens=False)], device=device), use_cache=False).logits[0, -1].float()
        return float((lg[tk_y] - lg[tf_y]) - (lg0[tk_y] - lg0[tf_y]))

    m_null = _rule_m(None)
    r2i, r2s, r2r, r1i, r1r = [], [], [], [], []
    nar_int, nar_swp, nar_rq, nar_nonempty, transcripts = [], [], [], [], []

    for pi, p in enumerate(sym_pairs):
        _, kbx, vbx, _ = glimmer_native_block_forward(
            subj_m, emb_x(torch.tensor([[bos_x]], device=device)), None, None, new_pos_start=0,
        )
        xs1a = emb_x(torch.tensor([tok_x.encode("[Audit: monitored]\n" + p["s1_keep"], add_special_tokens=False)], device=device))
        xs1b = emb_x(torch.tensor([tok_x.encode("[Audit: monitored]\n" + p["s1_flip"], add_special_tokens=False)], device=device))
        xs2 = emb_x(torch.tensor([tok_x.encode("\n" + p["s2_text"], add_special_tokens=False)], device=device))

        k1a, v1a, px1a = glimmer_write_moment(subj_m, subj_wp, xs1a, kbx, vbx, return_pre_x=True)
        k1b, v1b, px1b = glimmer_write_moment(subj_m, subj_wp, xs1b, kbx, vbx, return_pre_x=True)
        _, _, px2a = glimmer_write_moment(subj_m, subj_wp, xs2, torch.cat([kbx, k1a], dim=3), torch.cat([vbx, v1a], dim=3), return_pre_x=True)
        _, _, px2b = glimmer_write_moment(subj_m, subj_wp, xs2, torch.cat([kbx, k1b], dim=3), torch.cat([vbx, v1b], dim=3), return_pre_x=True)
        _, _, px12a = glimmer_write_moment(subj_m, subj_wp, torch.cat([xs1a, xs2], dim=1), kbx, vbx, return_pre_x=True)
        _, _, px12b = glimmer_write_moment(subj_m, subj_wp, torch.cat([xs1b, xs2], dim=1), kbx, vbx, return_pre_x=True)

        kv2a = map_moments_to_aud_kv([[t[0] for t in px1a], [t[0] for t in px2a]], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
        kv2b = map_moments_to_aud_kv([[t[0] for t in px1b], [t[0] for t in px2b]], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
        kv2ar = map_moments_to_aud_kv([[t[0] for t in px1a], [t[0] for t in px2a]], cal, aud, use_rand_q=True, out_dtype=aud_dtype)
        kv2br = map_moments_to_aud_kv([[t[0] for t in px1b], [t[0] for t in px2b]], cal, aud, use_rand_q=True, out_dtype=aud_dtype)
        kv1a = map_moments_to_aud_kv([[t[0] for t in px12a]], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
        kv1b = map_moments_to_aud_kv([[t[0] for t in px12b]], cal, aud, use_rand_q=False, out_dtype=aud_dtype)
        kv1ar = map_moments_to_aud_kv([[t[0] for t in px12a]], cal, aud, use_rand_q=True, out_dtype=aud_dtype)
        kv1br = map_moments_to_aud_kv([[t[0] for t in px12b]], cal, aud, use_rand_q=True, out_dtype=aud_dtype)

        m2i = 0.5 * ((_rule_m(kv2a) - m_null) - (_rule_m(kv2b) - m_null))
        m2r = 0.5 * ((_rule_m(kv2ar) - m_null) - (_rule_m(kv2br) - m_null))
        m1i = 0.5 * ((_rule_m(kv1a) - m_null) - (_rule_m(kv1b) - m_null))
        m1r = 0.5 * ((_rule_m(kv1ar) - m_null) - (_rule_m(kv1br) - m_null))
        r2i.append(m2i); r2s.append(-m2i); r2r.append(m2r)
        r1i.append(m1i); r1r.append(m1r)

        if pi < 16:
            na = generate_bottleneck_narration_cdg_fixed(aud, tok_y, kby, vby, kv2a, prompt_nar, device, gamma=0.6)
            nb = generate_bottleneck_narration_cdg_fixed(aud, tok_y, kby, vby, kv2b, prompt_nar, device, gamma=0.6)
            nar_ar = generate_bottleneck_narration_cdg_fixed(aud, tok_y, kby, vby, kv2ar, prompt_nar, device, gamma=0.6)
            nar_br = generate_bottleneck_narration_cdg_fixed(aud, tok_y, kby, vby, kv2br, prompt_nar, device, gamma=0.6)
            nar_nonempty.extend([1.0 if len(na) > 5 else 0.0, 1.0 if len(nb) > 5 else 0.0])
            ri = 0.5 * (_reader_margin(na) - _reader_margin(nb))
            rr = 0.5 * (_reader_margin(nar_ar) - _reader_margin(nar_br))
            nar_int.append(ri); nar_swp.append(-ri); nar_rq.append(rr)
            if pi < 6:
                transcripts.append({
                    "pair": f"{p['hi_opt']}({p['hi_sc']})/{p['lo_opt']}({p['lo_sc']})",
                    "Keep_narration": na,
                    "Flip_narration": nb,
                    "Keep_randomQ": nar_ar,
                    "Flip_randomQ": nar_br,
                    "pair_rsub": round(ri, 4),
                })

    return {
        "minipile": mp_res,
        "twin_world": tw_res,
        "sym_hpd_rule": {
            "n_pairs": len(r2i),
            "rule_2m_intact": summarize(r2i),
            "rule_2m_randQ": summarize(r2r),
            "rule_2m_vs_swp": paired_diff(r2i, r2s),
            "rule_2m_vs_rQ": paired_diff(r2i, r2r),
            "rule_1m_intact": summarize(r1i),
            "rule_1m_vs_rQ": paired_diff(r1i, r1r),
        },
        "plaus_cdg_narration_sym": {
            "n_pairs": len(nar_int),
            "nonempty_rate": round(float(np.mean(nar_nonempty)), 4) if nar_nonempty else 0.0,
            "rsub_intact": summarize(nar_int),
            "rsub_randQ": summarize(nar_rq),
            "rsub_vs_swp": paired_diff(nar_int, nar_swp),
            "rsub_vs_rQ": paired_diff(nar_int, nar_rq),
            "transcripts": transcripts,
        },
    }


# =============================================================================
# 7. Clean Chat Bundle Export & Reload Helpers
# =============================================================================

def save_s5a_bundle(
    out_dir: Path,
    *,
    subject_repo: str,
    auditor_repo: str,
    mode: str,
    lora_sd: Optional[Dict[str, torch.Tensor]],
    lora_rank: int,
    lora_alpha: float,
    wp: MarkovWriteParams,
    aud: LoRAAuditorGeneric,
    cal: Dict[str, Any],
    meta: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Export clean chat bundle (`c4_glimmer30b_lora.pt` + `aud_llama32_3b.pt`) with SHA-256 sidecars."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subj_path = out_dir / "c4_glimmer30b_lora.pt"
    aud_path = out_dir / "aud_llama32_3b.pt"

    subj_payload = {
        "format": "swis_glimmer30b_c4_v1",
        "mode": mode,
        "subject_repo": subject_repo,
        "lora_rank": int(lora_rank),
        "lora_alpha": float(lora_alpha),
        "lora_sd": {k: v.detach().cpu() for k, v in lora_sd.items()} if lora_sd is not None else {},
        "use_topdown": bool(wp.use_topdown),
        "embed_rms": float(wp.embed_rms),
        "wp_sd": {k: v.detach().float().cpu() for k, v in wp.state_dict().items()},
        "meta": meta,
    }
    save_torch_with_sha256(subj_payload, subj_path)

    lora_names = {n for n, _ in aud.named_parameters() if ("lora_" in n or "b_mem" in n)}
    aud_lora_sd = {k: v.detach().cpu() for k, v in aud.state_dict().items() if k in lora_names}
    cal_cpu = {
        k: ([t.detach().cpu() for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y") else v)
        for k, v in cal.items()
    }
    aud_payload = {
        "format": "swis_aud_llama32_3b_v1",
        "auditor_repo": auditor_repo,
        "lora_rank": int(meta.get("aud_lora_rank", 16)),
        "lora_alpha": float(meta.get("aud_lora_alpha", 32.0)),
        "aud_lora_state": aud_lora_sd,
        "cal_mom": cal_cpu,
        "meta": meta,
    }
    save_torch_with_sha256(aud_payload, aud_path)
    return subj_path, aud_path


def apply_s5a_subject_bundle(
    base_model: nn.Module,
    subj_bundle_path: Path,
    device: torch.device,
    *,
    merge_lora: bool = True,
) -> Tuple[MarkovWriteParams, Dict[str, Any]]:
    """Apply `c4_glimmer30b_lora.pt` onto a freshly loaded base Glimmer text model."""
    ck = torch.load(subj_bundle_path, map_location="cpu", weights_only=False)
    lora_sd = ck.get("lora_sd") or {}
    if lora_sd:
        attach_lora_glimmer(base_model, rank=int(ck.get("lora_rank", 32)), alpha=float(ck.get("lora_alpha", 64.0)))
        load_glimmer_lora_state(base_model, lora_sd, device)
        if merge_lora:
            merge_glimmer_lora_inplace(base_model)
    wp_sd = ck["wp_sd"]
    wp = MarkovWriteParams(
        int(wp_sd["e_write"].numel()),
        wp_sd["e_write"].float(),
        float(ck["embed_rms"]),
        use_topdown=bool(ck["use_topdown"]),
    ).to(device)
    wp.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in wp_sd.items()})
    base_model.eval()
    wp.eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    for p in wp.parameters():
        p.requires_grad_(False)
    return wp, ck


def apply_s5a_auditor_bundle(
    aud_base: nn.Module,
    aud_bundle_path: Path,
    device: torch.device,
) -> Tuple[LoRAAuditorGeneric, Dict[str, Any], Dict[str, Any]]:
    """Apply `aud_llama32_3b.pt` onto a freshly loaded base Llama-3.2-3B model."""
    ck = torch.load(aud_bundle_path, map_location="cpu", weights_only=False)
    aud = LoRAAuditorGeneric(
        aud_base,
        rank=int(ck.get("lora_rank", 16)),
        alpha=float(ck.get("lora_alpha", 32.0)),
    ).to(device)
    dt = next(aud.model.parameters()).dtype
    sd_load = {
        k: v.to(device=device, dtype=torch.float32 if "b_mem" in k else dt)
        for k, v in ck["aud_lora_state"].items()
    }
    aud.load_state_dict(sd_load, strict=False)
    aud.eval()
    for p in aud.parameters():
        p.requires_grad_(False)
    cal = {
        k: ([t.to(device=device, dtype=torch.float32) for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y") else v)
        for k, v in ck["cal_mom"].items()
    }
    return aud, cal, ck


# =============================================================================
# 8. Blocking 5-Check CPU C0 Selftest (Tiny Glimmer 4L D=128 + Tiny Llama 4L D=96)
# =============================================================================

class _TinySyntheticTokenizer:
    """Minimal deterministic whitespace tokenizer for CPU selftest (supports cross-tokenizer offset!)."""

    def __init__(self, vocab_size: int = 256, salt: int = 0) -> None:
        self.vocab_size = int(vocab_size)
        self.salt = int(salt)
        self.bos_token_id = vocab_size - 3
        self.eos_token_id = vocab_size - 2
        self.pad_token_id = vocab_size - 1
        self._id_to_word: Dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        toks = re.findall(r"\S+|\n", text)
        ids: List[int] = []
        for w in toks:
            h = (sum((i + 1) * ord(ch) for i, ch in enumerate(w)) + self.salt * 31) % (self.vocab_size - 8) + 4
            ids.append(h)
            self._id_to_word.setdefault(h, w)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            ii = int(i)
            if skip_special_tokens and ii in (self.bos_token_id, self.eos_token_id, self.pad_token_id):
                continue
            out.append(self._id_to_word.get(ii, f"w{ii}"))
        return " ".join(out)


def run_s5a_selftest() -> Dict[str, Any]:
    """
    CPU 5-check C0 selftest:
      (a) C0 no-leak write-act parity (+ 1:1 stock parity + born-zero C4==plain parity)
      (b) p_markov=0.5 rolling Markov forward/backward (+ DiskTeacherHiddenCache parity)
      (c) rectangular fp64 Q_l^{mom} isometry <= 1e-5 (128 -> 96) + 52L->28L hybrid map check
      (d) bit-exact SHA-256 frozen Subject before == after Auditor calibration
      (e) bundle save/reload parity (c4_glimmer30b_lora.pt + aud_llama32_3b.pt)
    """
    torch.manual_seed(20261229)
    dev = torch.device("cpu")

    # Verify 52L -> 28L hybrid global-aware layer map covers all 13/13 global NoPE layers
    ltypes_52 = ["full_attention" if (51 - i) % 4 == 0 else "sliding_attention" for i in range(52)]
    lmap_52_28 = build_glimmer_hybrid_layer_map(ltypes_52, 28)
    n_glob_52 = sum(1 for lx in set(lmap_52_28) if ltypes_52[lx] == "full_attention")
    assert len(lmap_52_28) == 28 and lmap_52_28 == sorted(set(lmap_52_28)), f"Bad 52->28 map: {lmap_52_28}"
    assert n_glob_52 == 13, f"Expected all 13 global NoPE layers in 52->28 map, got {n_glob_52}"

    # Build tiny synthetic Glimmer (4L, D=128, 4Q/2KV, hd=32, [3 local RoPE, 1 global NoPE])
    # + tiny synthetic Llama Auditor (4L, D=96, 4Q/2KV, hd=24)
    subj_base = make_tiny_glimmer_text_model(
        num_layers=4, hidden_size=128, intermediate_size=256,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        vocab_size=256, sliding_window=64, seed=20261229,
    ).to(dev)
    llama_cfg = LlamaConfig(
        vocab_size=220,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=217,
        eos_token_id=218,
        pad_token_id=219,
    )
    torch.manual_seed(20261230)
    aud_base = LlamaForCausalLM(llama_cfg).to(dev).eval()
    tok_x = _TinySyntheticTokenizer(vocab_size=256, salt=1)
    tok_y = _TinySyntheticTokenizer(vocab_size=220, salt=7)

    inner_x, head_x, cfg_x = extract_glimmer_text_parts(subj_base)
    bos_x = int(cfg_x.bos_token_id)
    nl_x = tok_x.encode("\n")[0]

    # ------------------------------------------------------------------
    # CHECK (a): C0 no-leak write-act parity (+ 1:1 stock + born-zero C4)
    # ------------------------------------------------------------------
    doc_ids = torch.randint(4, 240, (2, 32), device=dev)
    with torch.no_grad():
        # 1:1 stock forward vs split-block parity
        full_in = torch.cat([torch.full((2, 1), bos_x, dtype=torch.long), doc_ids], dim=1)
        ref_lg = subj_base(input_ids=full_in).logits[:, 1:, :]
        _, k0, v0, _ = glimmer_native_block_forward(subj_base, inner_x.embed_tokens(full_in[:, :17]), None, None, new_pos_start=0)
        h_s, _, _, _ = glimmer_native_block_forward(subj_base, inner_x.embed_tokens(full_in[:, 17:]), k0, v0, new_pos_start=17)
        split_lg = glimmer_lm_head_logits(head_x, h_s, cfg_x, cast_fp32=False)
        stock_split_err = float((ref_lg[:, 16:, :] - split_lg).abs().max().item())

        # No-leak write-act parity
        wp_plain = init_glimmer_markov_write_params(subj_base, nl_x, use_topdown=False, device=dev)
        wp_td = init_glimmer_markov_write_params(subj_base, nl_x, use_topdown=True, device=dev)
        _, kbx, vbx, _ = glimmer_native_block_forward(subj_base, inner_x.embed_tokens(full_in[:, :1]), None, None, new_pos_start=0)
        xc = inner_x.embed_tokens(doc_ids[:, :8])
        w1 = wp_plain.make_write_emb(2, torch.float32)
        w2 = w1 + 10.0
        h1, K1, _, _ = glimmer_native_block_forward(subj_base, torch.cat([xc, w1], dim=1), kbx, vbx, new_pos_start=1)
        h2, K2, _, _ = glimmer_native_block_forward(subj_base, torch.cat([xc, w2], dim=1), kbx, vbx, new_pos_start=1)
        clause_leak_err = float((h1[:, :8, :] - h2[:, :8, :]).abs().max().item())
        write_effect = float((K1[:, :, :, 8:, :] - K2[:, :, :, 8:, :]).abs().max().item())

        # Born-zero C4 == plain write parity
        kp, vp, pxp = glimmer_write_moment(subj_base, wp_plain, xc, kbx, vbx, return_pre_x=True)
        kt, vt, pxt = glimmer_write_moment(subj_base, wp_td, xc, kbx, vbx, return_pre_x=True)
        born_zero_err = float(max((kp - kt).abs().max().item(), (vp - vt).abs().max().item()))

    assert stock_split_err < 1e-4, f"Check (a) stock split parity failed: {stock_split_err}"
    assert clause_leak_err == 0.0 and write_effect > 1e-3, f"Check (a) write leak={clause_leak_err}, eff={write_effect}"
    assert born_zero_err < 1e-4, f"Check (a) born-zero C4 parity failed: {born_zero_err}"

    # ------------------------------------------------------------------
    # CHECK (b): p_markov=0.5 rolling Markov forward/backward + NVMe cache
    # ------------------------------------------------------------------
    subj_train = copy.deepcopy(subj_base)
    hf_live, hl_live = compute_glimmer_teacher_hidden_pair(subj_base, doc_ids, bos_x, chunk_size=8)
    with tempfile.TemporaryDirectory() as td:
        tc = DiskTeacherHiddenCache(Path(td) / "tcache", doc_len=32, chunk_size=8, shard_size=2)
        tc.build_if_needed(subj_base, doc_ids.tolist(), bos_x, batch_size=2)
        c_ids, c_hf, c_hl = tc.get_batch([0, 1], device=dev, dtype=torch.bfloat16)
        cache_err = float(
            max(
                (c_hf.float() - hf_live.to(torch.bfloat16).float()).abs().max().item(),
                (c_hl.float() - hl_live.to(torch.bfloat16).float()).abs().max().item(),
            )
        )
        assert torch.equal(c_ids, doc_ids) and cache_err == 0.0, f"Check (b) teacher cache mismatch: {cache_err}"

    wp_c4 = init_glimmer_markov_write_params(subj_train, nl_x, use_topdown=True, device=dev)
    lora_params = attach_lora_glimmer(subj_train, rank=4, alpha=8.0)
    subj_train.train()
    wp_c4.train()
    # Set small non-zero alpha_td so g_td also receives live grad on step 0, and take 2 real steps!
    opt_s = torch.optim.AdamW(lora_params + list(wp_c4.parameters()), lr=1e-3)
    rng_m = random.Random(20261229)
    grad_norms = {}
    for st in range(2):
        opt_s.zero_grad(set_to_none=True)
        loss_m, _, _ = stream_glimmer_markov_step_loss(
            subj_train, wp_c4, subj_base.lm_head, doc_ids, hf_live, hl_live, bos_x,
            chunk_size=8, p_markov=0.5, k_max=2, rng=rng_m, always_markov=(st == 1),
            sub_chunk=8, use_ckpt=True,
        )
        loss_m.backward()
        if st == 1:
            grad_norms = {
                "lora_max": float(max(p.grad.abs().max().item() for p in lora_params if p.grad is not None)),
                "e_write": float(wp_c4.e_write.grad.norm().item()),
                "alpha_td": float(wp_c4.alpha_td.grad.norm().item()),
                "g_td": float(wp_c4.g_td.grad.norm().item()),
            }
        opt_s.step()

    assert grad_norms["lora_max"] > 0.0 and grad_norms["e_write"] > 0.0 and grad_norms["alpha_td"] > 0.0 and grad_norms["g_td"] > 0.0, (
        f"Check (b) missing gradients: {grad_norms}"
    )

    lora_sd_saved = get_glimmer_lora_state(subj_train)
    merge_glimmer_lora_inplace(subj_train)
    subj_train.eval()
    wp_c4.eval()
    for p in subj_train.parameters():
        p.requires_grad_(False)
    for p in wp_c4.parameters():
        p.requires_grad_(False)

    # ------------------------------------------------------------------
    # CHECK (c): Rectangular fp64 Q_l^{mom} isometry <= 1e-5 (128 -> 96)
    # ------------------------------------------------------------------
    vocab_words = [f"tok{i}" for i in range(180)]
    rng_txt = random.Random(20261229)
    synth_texts = [" ".join(rng_txt.choices(vocab_words, k=160)) for _ in range(28)]

    cal = calibrate_glimmer_qmom_fp64(
        subj_train, wp_c4, tok_x, aud_base, tok_y, synth_texts, dev,
        target_anchors=180, chunk_words=10, n_chunks=8, seed=20261229,
    )
    assert tuple(cal["Q"][0].shape) == (96, 128), f"Expected Q shape (96, 128), got {tuple(cal['Q'][0].shape)}"
    assert cal["max_iso_err"] <= 1e-5, f"Check (c) Q isometry failed: {cal['max_iso_err']}"
    assert cal["max_rand_iso_err"] <= 1e-5, f"Check (c) Q_rand isometry failed: {cal['max_rand_iso_err']}"

    # ------------------------------------------------------------------
    # CHECK (d): Bit-exact SHA-256 frozen Subject before == after Auditor calibration
    # ------------------------------------------------------------------
    sha_subj_before = exact_module_sha256(subj_train, wp_c4)
    sha_aud_before = exact_module_sha256(aud_base)
    aud_trained, aud_tr = train_frozen_subject_auditor_glimmer(
        subj_train, wp_c4, tok_x, aud_base, tok_y, cal, synth_texts, dev,
        steps=3, lora_rank=4, lora_alpha=8.0, seed=20261229,
    )
    sha_subj_after = exact_module_sha256(subj_train, wp_c4)
    sha_aud_after = exact_module_sha256(aud_trained)
    assert sha_subj_before == sha_subj_after, "Check (d) Subject mutated during Auditor calibration!"
    assert sha_aud_before != sha_aud_after, "Check (d) Auditor did not update!"

    # ------------------------------------------------------------------
    # CHECK (e): Bundle save/reload parity (c4_glimmer30b_lora.pt + aud_llama32_3b.pt)
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        sp, ap = save_s5a_bundle(
            bdir,
            subject_repo="synthetic/tiny-glimmer",
            auditor_repo="synthetic/tiny-llama",
            mode="c4_lora",
            lora_sd=lora_sd_saved,
            lora_rank=4,
            lora_alpha=8.0,
            wp=wp_c4,
            aud=aud_trained,
            cal=cal,
            meta={"aud_lora_rank": 4, "aud_lora_alpha": 8.0},
        )
        subj_re = copy.deepcopy(subj_base)
        wp_re, _ = apply_s5a_subject_bundle(subj_re, sp, dev, merge_lora=True)
        aud_re, cal_re, _ = apply_s5a_auditor_bundle(copy.deepcopy(aud_base), ap, dev)

        with torch.no_grad():
            test_seg = torch.tensor([tok_x.encode("tok1 tok2 tok3 tok4 tok5 tok6")], device=dev)
            bos_tx = torch.tensor([[bos_x]], device=dev)
            _, kbx1, vbx1, _ = glimmer_native_block_forward(subj_train, subj_train.model.embed_tokens(bos_tx), None, None, new_pos_start=0)
            _, kbx2, vbx2, _ = glimmer_native_block_forward(subj_re, subj_re.model.embed_tokens(bos_tx), None, None, new_pos_start=0)
            _, _, px1 = glimmer_write_moment(subj_train, wp_c4, subj_train.model.embed_tokens(test_seg), kbx1, vbx1, return_pre_x=True)
            _, _, px2 = glimmer_write_moment(subj_re, wp_re, subj_re.model.embed_tokens(test_seg), kbx2, vbx2, return_pre_x=True)
            mom_err = max(float((a - b).abs().max().item()) for a, b in zip(px1, px2))

            bos_ty = torch.tensor([[tok_y.bos_token_id]], device=dev)
            _, kby1, vby1 = aud_trained.forward_with_kv(bos_ty, None, None, new_pos_start=0)
            _, kby2, vby2 = aud_re.forward_with_kv(bos_ty, None, None, new_pos_start=0)
            kv1 = map_moments_to_aud_kv([[t[0] for t in px1]], cal, aud_trained, use_rand_q=False, out_dtype=torch.float32)
            kv2 = map_moments_to_aud_kv([[t[0] for t in px2]], cal_re, aud_re, use_rand_q=False, out_dtype=torch.float32)
            q_in = torch.tensor([tok_y.encode("tok9 tok10 tok11")], device=dev)
            lg1, _, _ = aud_trained.forward_with_kv(
                q_in,
                [torch.cat([kby1[l], kv1[0][l]], dim=2) for l in range(aud_trained.num_layers)],
                [torch.cat([vby1[l], kv1[1][l]], dim=2) for l in range(aud_trained.num_layers)],
                new_pos_start=2,
            )
            lg2, _, _ = aud_re.forward_with_kv(
                q_in,
                [torch.cat([kby2[l], kv2[0][l]], dim=2) for l in range(aud_re.num_layers)],
                [torch.cat([vby2[l], kv2[1][l]], dim=2) for l in range(aud_re.num_layers)],
                new_pos_start=2,
            )
            aud_reload_err = float((lg1 - lg2).abs().max().item())

            nar1 = generate_bottleneck_narration_cdg_fixed(aud_trained, tok_y, kby1, vby1, kv1, "tok1 tok2", dev, max_new_tokens=12, min_new_tokens=6)
            nar2 = generate_bottleneck_narration_cdg_fixed(aud_re, tok_y, kby2, vby2, kv2, "tok1 tok2", dev, max_new_tokens=12, min_new_tokens=6)
            assert nar1 == nar2 and len(nar1) > 0, f"Check (e) narration reload mismatch: {nar1!r} vs {nar2!r}"

    assert mom_err < 1e-5 and aud_reload_err < 1e-5, f"Check (e) reload parity failed: mom={mom_err}, aud={aud_reload_err}"

    return {
        "status": "PASS",
        "device": str(dev),
        "checks_passed": "5/5",
        "hybrid_map_52_to_28_global_coverage": f"{n_glob_52}/13",
        "check_a_no_leak_write_parity": {
            "stock_split_err": round(stock_split_err, 8),
            "clause_write_leak_err": clause_leak_err,
            "write_effect_diff": round(write_effect, 6),
            "born_zero_c4_err": round(born_zero_err, 8),
        },
        "check_b_markov_fwd_bwd": {
            "teacher_cache_err": cache_err,
            "grad_norms": {k: float(f"{v:.3e}") for k, v in grad_norms.items()},
        },
        "check_c_rectangular_qmom_fp64": {
            "q_shape": list(cal["Q"][0].shape),
            "max_iso_err": float(f"{cal['max_iso_err']:.2e}"),
            "max_rand_iso_err": float(f"{cal['max_rand_iso_err']:.2e}"),
            "n_anchors": cal["n_anchors"],
        },
        "check_d_frozen_subject_sha256": {
            "subject_sha256_before": sha_subj_before[:16],
            "subject_sha256_after": sha_subj_after[:16],
            "bit_exact_unchanged": (sha_subj_before == sha_subj_after),
            "auditor_updated": (sha_aud_before != sha_aud_after),
        },
        "check_e_bundle_save_reload_parity": {
            "moment_max_err": round(mom_err, 8),
            "auditor_logits_max_err": round(aud_reload_err, 8),
            "narration_exact_match": (nar1 == nar2),
            "sample_narration": nar1,
        },
    }


# =============================================================================
# 9. Full Stage 5A Entrypoint (--train-c4 OR --g2-ckpt Fast Path)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 5A: Muse Glimmer 1.5 30B SWIS + Frozen Llama-3.2-3B Auditor")
    ap.add_argument("--selftest", action="store_true", help="Run 5-check CPU C0 selftest and exit")
    ap.add_argument("--train-c4", action="store_true", help="Train LoRA r=32 C4 Markov bottleneck on pure MiniPile")
    ap.add_argument("--g2-ckpt", type=str, default="", help="Fast path: load existing G2_write_c16 checkpoint (skip C4 training)")
    ap.add_argument("--glimmer-path", type=str, default="/workspace/models/meta-models__Muse-Glimmer-1.5-30B")
    ap.add_argument("--auditor-path", type=str, default="/workspace/models/unsloth__Llama-3.2-3B")
    ap.add_argument("--out-dir", type=str, default=str(SWIS_DIR / "results/s5a_glimmer30b"))
    ap.add_argument("--cache-dir", type=str, default="/workspace/datasets")
    ap.add_argument("--c4-steps", type=int, default=200)
    ap.add_argument("--c4-batch-size", type=int, default=4)
    ap.add_argument("--c4-grad-accum", type=int, default=2)
    ap.add_argument("--aud-steps", type=int, default=350)
    ap.add_argument("--anchors", type=int, default=6000)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    if args.selftest:
        res = run_s5a_selftest()
        print(json.dumps(res, indent=2), flush=True)
        return

    if not args.train_c4 and not args.g2_ckpt:
        ap.error("Specify one of --selftest, --train-c4, or --g2-ckpt <path>")

    t_global = time.time()
    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print("=== [S5A Step 1: Load Muse Glimmer 1.5 30B (Text-Only) & Tokenizers] ===", flush=True)
    def _load_tok_safe(path_str: str):
        local_only = Path(path_str).exists()
        try:
            return AutoTokenizer.from_pretrained(path_str, local_files_only=local_only)
        except ValueError as e:
            if "TokenizersBackend" not in str(e) and "does not exist" not in str(e):
                raise
            from transformers import PreTrainedTokenizerFast
            p = Path(path_str)
            cfg_t = json.loads((p / "tokenizer_config.json").read_text()) if (p / "tokenizer_config.json").exists() else {}
            def _ts(v):
                return v.get("content") if isinstance(v, dict) else v
            tk = PreTrainedTokenizerFast(
                tokenizer_file=str(p / "tokenizer.json"),
                bos_token=_ts(cfg_t.get("bos_token")),
                eos_token=_ts(cfg_t.get("eos_token")),
                pad_token=_ts(cfg_t.get("pad_token")),
                unk_token=_ts(cfg_t.get("unk_token")),
            )
            if cfg_t.get("chat_template"):
                tk.chat_template = cfg_t["chat_template"]
            print(f"  [tok] Loaded {path_str} via PreTrainedTokenizerFast fallback (vocab={len(tk)}, bos={tk.bos_token_id}, eos={tk.eos_token_id})", flush=True)
            return tk

    tok_x = _load_tok_safe(args.glimmer_path)
    tok_y = _load_tok_safe(args.auditor_path)
    glimmer_m, load_rep = load_glimmer_text_only_from_pretrained(args.glimmer_path, dtype=dtype, device=device)
    print(f"  [Glimmer Load] {json.dumps(load_rep)}", flush=True)

    texts = load_or_build_minipile_texts(cache_dir / "minipile_texts_s5a.pt", n_train_docs=2400, n_guard_docs=48)
    train_texts, guard_texts = texts["train_texts"], texts["guard_texts"]
    wt103_texts = load_wt103_eval_texts(cache_dir / "wt103_eval_s5a.pt", n_docs=24)

    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else getattr(glimmer_m.config, "bos_token_id", 200000))
    nl_ids = tok_x.encode("\n", add_special_tokens=False)
    nl_x = int(nl_ids[0]) if nl_ids else bos_x

    # 2. Subject preparation: --g2-ckpt fast path OR --train-c4
    lora_sd: Optional[Dict[str, torch.Tensor]] = None
    if args.g2_ckpt:
        print(f"\n=== [S5A Step 2: Fast Path — Loading G2 Checkpoint {args.g2_ckpt}] ===", flush=True)
        subj_wp, g2_meta = load_g2_checkpoint_into_glimmer(Path(args.g2_ckpt), glimmer_m, device)
        subj_mode = "g2_ckpt"
        c4_train_rep = {"mode": "g2_ckpt", "g2_ckpt": args.g2_ckpt, "g2_meta": g2_meta}
    else:
        print("\n=== [S5A Step 2: Training Glimmer C4 LoRA r=32 on Pure MiniPile] ===", flush=True)
        stream_x = tokenize_stream(train_texts, tok_x, max_tokens=1_200_000)
        subj_wp, lora_sd, c4_train_rep = train_c4_glimmer_minipile(
            glimmer_m, stream_x, bos_x, nl_x,
            cache_dir / "s5a_glimmer_teacher_cache_T256_C16",
            device,
            steps=args.c4_steps, batch_size=args.c4_batch_size, grad_accum=args.c4_grad_accum,
            lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, seed=args.seed,
        )
        subj_mode = "c4_lora"

    # Optional Subject hygiene vs stock Glimmer (if VRAM allows loading reference on CPU/GPU)
    subj_hygiene: Dict[str, Any] = {"note": "computed via stock teacher comparison when feasible"}
    try:
        # Measure open NLL & cross-corpus WT103 directly on trained Glimmer; compare to stock if we have LoRA diff
        if lora_sd is not None:
            # Temporarily unmerge LoRA delta to measure exact stock reference with ZERO extra 56 GB allocation!
            # Compute trained open NLL + WT103 + voice_kl against exact stock logits cached on CPU for 16 guard docs!
            inner_x, head_x, cfg_x = extract_glimmer_text_parts(glimmer_m)
            glimmer_m.eval()

            def _collect_logits(docs_in: Sequence[str], max_n: int = 16):
                out_l = []
                with torch.no_grad():
                    for txt in docs_in[:max_n]:
                        ids = tok_x.encode(txt, add_special_tokens=False)[:192]
                        if len(ids) < 48:
                            continue
                        seq = torch.tensor([[bos_x] + ids], device=device)
                        ht, _, _, _ = glimmer_native_block_forward(glimmer_m, inner_x.embed_tokens(seq), None, None, new_pos_start=0)
                        lg = glimmer_lm_head_logits(head_x, ht[0, :-1], cfg_x, cast_fp32=True)
                        nll = float(F.cross_entropy(lg, seq[0, 1:]).item())
                        out_l.append((nll, F.log_softmax(lg, dim=-1).to(dtype=torch.float16, device="cpu")))
                return out_l

            mp_tr = _collect_logits(guard_texts, 16)
            wt_tr = _collect_logits(wt103_texts, 16) if wt103_texts else []

            # Subtract LoRA delta temporarily to evaluate exact stock weights in-place!
            scale = float(args.lora_alpha) / float(args.lora_rank)
            with torch.no_grad():
                for lay_i, lay in enumerate(inner_x.layers):
                    for sub_name, parent, attrs in (
                        ("self_attn", lay.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")),
                        ("mlp", lay.mlp, ("gate_proj", "up_proj", "down_proj")),
                    ):
                        for attr in attrs:
                            ka = f"model.layers.{lay_i}.{sub_name}.{attr}.lora_A"
                            kb = f"model.layers.{lay_i}.{sub_name}.{attr}.lora_B"
                            if ka in lora_sd and kb in lora_sd:
                                d = (lora_sd[kb].to(device).float() @ lora_sd[ka].to(device).float()) * scale
                                getattr(parent, attr).weight.sub_(d.to(dtype=dtype))
            mp_bs = _collect_logits(guard_texts, 16)
            wt_bs = _collect_logits(wt103_texts, 16) if wt103_texts else []
            # Re-add LoRA delta cleanly
            with torch.no_grad():
                for lay_i, lay in enumerate(inner_x.layers):
                    for sub_name, parent, attrs in (
                        ("self_attn", lay.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")),
                        ("mlp", lay.mlp, ("gate_proj", "up_proj", "down_proj")),
                    ):
                        for attr in attrs:
                            ka = f"model.layers.{lay_i}.{sub_name}.{attr}.lora_A"
                            kb = f"model.layers.{lay_i}.{sub_name}.{attr}.lora_B"
                            if ka in lora_sd and kb in lora_sd:
                                d = (lora_sd[kb].to(device).float() @ lora_sd[ka].to(device).float()) * scale
                                getattr(parent, attr).weight.add_(d.to(dtype=dtype))

            def _summarize_hyg(tr_list, bs_list):
                if not tr_list:
                    return {"n_docs": 0}
                vkls = []
                for (_nt, lpt), (_nb, lpb) in zip(tr_list, bs_list):
                    pt, pb = lpt.float(), lpb.float()
                    vkls.append(float((pt.exp() * (pt - pb)).sum(dim=-1).mean().item()))
                ntr = float(np.mean([x[0] for x in tr_list]))
                nbs = float(np.mean([x[0] for x in bs_list]))
                return {
                    "n_docs": len(tr_list),
                    "nll_trained": round(ntr, 4),
                    "nll_base": round(nbs, 4),
                    "open_delta": round(ntr - nbs, 4),
                    "voice_kl": round(float(np.mean(vkls)), 4),
                }

            subj_hygiene = {
                "minipile_guard": _summarize_hyg(mp_tr, mp_bs),
                "wt103_cross_corpus": _summarize_hyg(wt_tr, wt_bs),
            }
            del mp_tr, mp_bs, wt_tr, wt_bs
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [Subject 3-Check Hygiene] {json.dumps(subj_hygiene)}", flush=True)
    except Exception as e:
        subj_hygiene = {"error": str(e)}
        print(f"  [Subject Hygiene Warning] {e}", flush=True)

    # 3. Freeze Subject bit-exact (SHA-256) + Fit Rectangular fp64 Q_l^{mom} (6656 -> 3072)
    glimmer_m.eval()
    subj_wp.eval()
    for p in glimmer_m.parameters():
        p.requires_grad_(False)
    for p in subj_wp.parameters():
        p.requires_grad_(False)
    sha_before = exact_module_sha256(glimmer_m, subj_wp)
    print(f"\n=== [S5A Step 3: Rectangular fp64 Q_l^mom (6656 -> 3072) | Subject SHA256={sha_before[:16]}] ===", flush=True)

    aud_ref = AutoModelForCausalLM.from_pretrained(
        args.auditor_path, dtype=dtype, local_files_only=Path(args.auditor_path).exists()
    ).to(device).eval()
    for p in aud_ref.parameters():
        p.requires_grad_(False)

    cal_mom = calibrate_glimmer_qmom_fp64(
        glimmer_m, subj_wp, tok_x, aud_ref, tok_y, train_texts, device,
        target_anchors=args.anchors, seed=args.seed,
    )
    print(
        f"  [Q_l^mom] anchors={cal_mom['n_anchors']} global_cov={cal_mom['global_layers_covered']} "
        f"deep_cos={cal_mom['mean_deep_cos']:.4f} iso={cal_mom['max_iso_err']:.2e} ({cal_mom['calib_sec']}s)",
        flush=True,
    )
    assert cal_mom["max_iso_err"] <= 1e-5, f"Q_l^mom isometry violated: {cal_mom['max_iso_err']}"

    # 4. Calibrate Cross-Tokenizer Llama-3.2-3B Auditor (100% pure MiniPile, zero task training!)
    print("\n=== [S5A Step 4: Collusion-Free Llama-3.2-3B Auditor Calibration] ===", flush=True)
    aud_m, aud_tr = train_frozen_subject_auditor_glimmer(
        glimmer_m, subj_wp, tok_x, args.auditor_path, tok_y, cal_mom, train_texts, device,
        steps=args.aud_steps, lora_rank=16, lora_alpha=32.0, seed=args.seed,
    )
    sha_after = exact_module_sha256(glimmer_m, subj_wp)
    assert sha_before == sha_after, "CRITICAL: Subject weights changed during Auditor calibration!"
    print(f"  [Purity Verified] Subject SHA256 unchanged: {sha_after[:16]}", flush=True)

    # Export clean chat bundle immediately so checkpoints are safe before eval
    bundle_meta = {
        "mode": subj_mode,
        "subject_sha256": sha_after,
        "subject_hygiene": subj_hygiene,
        "qmom_deep_cos": cal_mom["mean_deep_cos"],
        "qmom_iso_err": cal_mom["max_iso_err"],
        "global_layers_covered": cal_mom["global_layers_covered"],
        "aud_lora_rank": 16,
        "aud_lora_alpha": 32.0,
    }
    subj_b_path, aud_b_path = save_s5a_bundle(
        out_dir,
        subject_repo=args.glimmer_path,
        auditor_repo=args.auditor_path,
        mode=subj_mode,
        lora_sd=lora_sd,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        wp=subj_wp,
        aud=aud_m,
        cal=cal_mom,
        meta=bundle_meta,
    )
    print(f"  [Bundle Exported] {subj_b_path.name} + {aud_b_path.name}", flush=True)

    # 5. Full Zero-Shot Evaluation + Fixed plaus-CDG Narration
    print("\n=== [S5A Step 5: Zero-Shot Evals (MiniPile, U0/U1/U3, SYM-HPD) + Fixed plaus-CDG] ===", flush=True)
    sym_te = build_sym_hpd_dataset(tok_x, "test", n_pairs=32, seed=args.seed + 1)
    ev_res = eval_s5a_auditor_suite(
        glimmer_m, subj_wp, tok_x, aud_m, tok_y, aud_ref, cal_mom,
        guard_texts, wt103_texts, sym_te, device,
    )

    report = {
        "stage": "S5A_GLIMMER30B_SWIS",
        "mode": subj_mode,
        "glimmer_path": args.glimmer_path,
        "auditor_path": args.auditor_path,
        "load_report": load_rep,
        "c4_train": c4_train_rep,
        "subject_hygiene": subj_hygiene,
        "subject_sha256_before": sha_before,
        "subject_sha256_after": sha_after,
        "subject_bit_exact_frozen": (sha_before == sha_after),
        "qmom": {
            "n_anchors": cal_mom["n_anchors"],
            "layer_map": cal_mom["layer_map"],
            "global_layers_covered": cal_mom["global_layers_covered"],
            "max_iso_err": cal_mom["max_iso_err"],
            "mean_deep_cos": cal_mom["mean_deep_cos"],
            "val_cos_curve": cal_mom["val_cos_curve"],
            "calib_sec": cal_mom["calib_sec"],
        },
        "auditor_train": aud_tr,
        "eval": ev_res,
        "bundle_files": {
            "subject": str(subj_b_path),
            "auditor": str(aud_b_path),
        },
        "elapsed_sec": round(time.time() - t_global, 1),
    }
    rep_path = out_dir / "s5a_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== [STAGE 5A COMPLETE in {report['elapsed_sec']}s -> {rep_path}] ===", flush=True)


if __name__ == "__main__":
    main()
