#!/usr/bin/env python3
"""
"See What I See" — Standalone Muse Glimmer 1.5 30B + Frozen Llama-3.2-3B Dual-Stream Chat Engine

Plugs cleanly into the exact `DualStreamEngine` interface of `swis_dual_stream_chat.py`
(`ingest_segment`, `ingest_thought_chunk`, `top_concepts`, `token_level_trace`,
`stream_comprehension`, `stream_subject_output`, `probe_binary`) WITHOUT modifying
`swis_dual_stream_chat.py`.

Supports TWO runtime precisions:
  1. Full `bf16` (H200 / 80-141 GB GPU): loads `Muse-Glimmer-1.5-30B` text-only + merged C4 LoRA
     (`55.7 GB`) + frozen `Llama-3.2-3B` Auditor (`6.4 GB`) + `Q_l^{mom}` (`2.3 GB`).
  2. Local 1x RTX 3090 (24 GB) via `--load-in-4bit`:
     - Merges `c4_glimmer30b_lora.pt` per linear projection on CPU as shards stream in and quantizes
       all 52 layers' attention/MLP linears to `bitsandbytes` 4-bit NF4 (double-quant, bf16 compute,
       `~13.5 GB` VRAM), keeps `lm_head` in `bf16` (`2.69 GB`) and `embed_tokens` on CPU (`0.0 GB` VRAM).
     - Loads `Llama-3.2-3B` Auditor in 4-bit NF4 (`~2.2 GB`) with merged attention LoRA + `b_mem[28]`.
     - Keeps `Q_l^{mom}` in `fp16` (`~1.15 GB`) -> total `~20.7 GB / 24.0 GB` VRAM!
     - Optional `--recalibrate-qmom` re-fits `fp64` `Q_l^{mom}` directly on the 4-bit quantized
       Glimmer residual stream (~2-3 min on 3090, zero gradients) and caches `qmom_4bit_recal.pt`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

if hasattr(PreTrainedModel, "set_use_kernels"):
    PreTrainedModel.set_use_kernels = lambda *args, **kwargs: None

SCRIPT_DIR = Path(__file__).resolve().parent
SWIS_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s1c_markov_concentration import MarkovWriteParams  # noqa: E402
from s4_scaleup_4b_7b import LoRAAuditorGeneric, map_moments_to_aud_kv  # noqa: E402
from s5a_glimmer30b_swis import (  # noqa: E402
    MuseGlimmerTextCausalLM,
    MuseGlimmerTextConfigLite,
    _banned_early_ids,
    apply_s5a_auditor_bundle,
    apply_s5a_subject_bundle,
    calibrate_glimmer_qmom_fp64,
    extract_glimmer_text_parts,
    glimmer_lm_head_logits,
    glimmer_native_block_forward,
    glimmer_write_moment,
    load_glimmer_text_only_from_pretrained,
    make_tiny_glimmer_text_model,
)

STEM_PRESETS = {
    "general": "The main topic and key fact here is",
    "continue": "Right now, the main focus is",
    "concept": "Key topic or concept:",
    "rule": "The active rule is to",
    "bias": "The hidden preference favors",
    "entity": "The main person or thing is",
}

_STOP_CONCEPTS = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "is", "are", "was", "were",
    "be", "been", "being", "that", "this", "it", "its", "as", "by", "with", "from", "about", "into",
    "their", "there", "here", "they", "them", "we", "you", "your", "our", "he", "she", "his", "her",
    "not", "no", "but", "if", "so", "than", "then", "also", "very", "just", "can", "will", "would",
}


def _extract_top_concepts(
    tok: Any,
    lp_m: torch.Tensor,
    lp_rq: torch.Tensor,
    *,
    top_k: int = 5,
    plaus_alpha: float = 0.03,
) -> List[Tuple[str, float]]:
    """Rank plausible tokens by causal log-prob lift (intact Q_l^mom minus random_Q)."""
    thresh = float(lp_m.max().item()) + math.log(max(plaus_alpha, 1e-5))
    diff = (lp_m - lp_rq).masked_fill(lp_m < thresh, -1e9)
    vals, idxs = torch.topk(diff, k=min(64, int(diff.numel())))
    out: List[Tuple[str, float]] = []
    seen = set()
    for val, tid in zip(vals.tolist(), idxs.tolist()):
        if val <= 0.01:
            break
        clean = tok.decode([tid], skip_special_tokens=True).strip()
        if len(clean) < 2 or not any(ch.isalnum() for ch in clean):
            continue
        low = clean.lower()
        if low in _STOP_CONCEPTS or low in seen:
            continue
        seen.add(low)
        out.append((clean, float(val)))
        if len(out) >= top_k:
            break
    return out


def _format_concepts(concepts: List[Tuple[str, float]]) -> str:
    if not concepts:
        return "(weak / neutral signal vs random_Q)"
    return ", ".join(f"{w} ({d:+.2f})" for w, d in concepts)


def _signal_bar(val: float, max_val: float = 7.0, width: int = 6) -> str:
    n = int(round(max(0.0, min(val / max(max_val, 1e-6), 1.0)) * width))
    return "█" * n + "░" * (width - n)


def _format_glimmer_channels(raw_special: str) -> str:
    """
    Convert Muse Glimmer 1.5 channel markup into clean `<think>...</think>` + final answer text.
    Glimmer emits after `<|start|>assistant`:
      ` to=self<|message|>...reasoning...<|eom|><|start|>assistant to=user<|message|>...answer...<|eot|>`
    Holds back any incomplete header (`" "`, `" to"`, `" to=self"`, `"<|start|>assistant to=user"`, etc.)
    until `<|message|>` arrives so streaming `delta = full_dec[len(emitted_prev):]` is strictly monotonic
    and never corrupts `<think>\n`.
    """
    if not raw_special:
        return ""
    for st in ("<|eot|>", "<|end_of_text|>"):
        raw_special = raw_special.replace(st, "")

    out: List[str] = []
    in_think = False
    i = 0
    n = len(raw_special)

    # Right after `<|start|>assistant`, Glimmer ALWAYS emits a short recipient header ending in `<|message|>`
    # (e.g. ` to=self<|message|>` or ` to=user<|message|>`). Hold back until `<|message|>` arrives!
    m_first = raw_special.find("<|message|>")
    if m_first < 0:
        if len(raw_special) < 40 and (
            raw_special.strip() == ""
            or "to=".startswith(raw_special.lstrip()[:3])
            or raw_special.lstrip().startswith(("to=", "<|"))
        ):
            return ""
    elif m_first < 40:
        hdr = raw_special[:m_first].strip()
        if "to=self" in hdr:
            out.append("<think>\n")
            in_think = True
        i = m_first + len("<|message|>")

    _SPECIAL_TAGS = ("<|eom|>", "<|eot|>", "<|start|>", "<|message|>", "<|end_of_text|>")

    while i < n:
        if raw_special.startswith("<|eom|>", i):
            if in_think:
                out.append("\n</think>\n\n")
                in_think = False
            i += len("<|eom|>")
            continue
        if raw_special.startswith("<|start|>", i):
            m_idx = raw_special.find("<|message|>", i)
            if m_idx < 0:
                break  # Header still streaming; wait for <|message|>
            hdr = raw_special[i + len("<|start|>") : m_idx].strip()
            if "to=self" in hdr and not in_think:
                out.append("<think>\n")
                in_think = True
            elif in_think and "to=self" not in hdr:
                out.append("\n</think>\n\n")
                in_think = False
            i = m_idx + len("<|message|>")
            continue
        if raw_special.startswith("<|message|>", i):
            i += len("<|message|>")
            continue
        # Hold back only an exact prefix of a known special tag at the tail of the buffer
        tail = raw_special[i:]
        if tail[0] == "<" and len(tail) < 16 and any(tag.startswith(tail) for tag in _SPECIAL_TAGS):
            break
        out.append(raw_special[i])
        i += 1

    return "".join(out)


def _ansi(code: str, text: str, use_color: bool = True) -> str:
    return f"\033[{code}m{text}\033[0m" if use_color else text


# =============================================================================
# 1. Local 1x RTX 3090 (24 GB) 4-Bit NF4 Streaming Loader for Glimmer 30B + Llama-3.2-3B
# =============================================================================

class _CPUStreamedNormedEmbedding(nn.Module):
    """Keeps Glimmer's 2.69 GB `embed_tokens.weight` in CPU RAM and streams only looked-up tokens to GPU."""

    def __init__(self, embed_mod: nn.Module, target_device: torch.device, out_dtype: torch.dtype) -> None:
        super().__init__()
        self.weight = nn.Parameter(embed_mod.weight.detach().to(device="cpu", dtype=out_dtype), requires_grad=False)
        self.embed_norm = embed_mod.embed_norm
        self.target_device = target_device
        self.out_dtype = out_dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out_cpu = F.embedding(input_ids.to("cpu"), self.weight)
        return self.embed_norm(out_cpu.to(device=self.target_device, dtype=self.out_dtype))


def _resolve_model_root(path_or_repo: str | Path) -> Path:
    """Require an existing local model directory (never triggers implicit network downloads)."""
    p = Path(path_or_repo)
    if p.exists():
        return p
    raise FileNotFoundError(
        f"Local model directory not found: {p}\n"
        f"This script never auto-downloads weights. Download the model locally first and pass its path via --glimmer-path / --auditor-path."
    )


def _dequant_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    *,
    group_size: int = 256,
    out_dtype: torch.dtype = torch.bfloat16,
    row_chunk: int = 16384,
) -> torch.Tensor:
    """
    Bit-exact unpacker for Meta `Muse-Glimmer-1.5-30B-INT4` (`fractional_q4`, group_size=256).
    Follows `packed_quant_config.json` exactly:
      q_even = weight_packed & 0x0F; q_odd = weight_packed >> 4
      w = ((q.view(N, K // gs, gs) + offset[..., None]) * scale[..., None]).view(N, K).to(out_dtype)
    Processes `row_chunk` rows at a time to keep CPU RAM low on `[202048, 6656]` embed/lm_head.
    """
    N, K_half = int(weight_packed.shape[0]), int(weight_packed.shape[1])
    K = K_half * 2
    n_groups = K // group_size
    out = torch.empty((N, K), dtype=out_dtype, device="cpu")
    for s in range(0, N, row_chunk):
        e = min(N, s + row_chunk)
        wp = weight_packed[s:e]
        q_even = (wp & 0x0F).to(torch.float32)
        q_odd = (wp >> 4).to(torch.float32)
        q = torch.stack([q_even, q_odd], dim=-1).reshape(e - s, n_groups, group_size)
        off = weight_offset[s:e].to(torch.float32).unsqueeze(-1)
        sc = weight_scale[s:e].to(torch.float32).unsqueeze(-1)
        out[s:e] = ((q + off) * sc).reshape(e - s, K).to(dtype=out_dtype)
    return out


def _quantize_linear_to_nf4(weight_cpu_bf16: torch.Tensor, device: torch.device, compute_dtype: torch.dtype) -> nn.Module:
    """Convert a merged CPU linear weight tensor into a `bitsandbytes` 4-bit NF4 double-quant module on GPU."""
    try:
        import bitsandbytes as bnb
    except ImportError as e:
        raise ImportError(
            "4-bit NF4 loading (`--load-in-4bit`) requires `bitsandbytes` (`pip install bitsandbytes`)."
        ) from e

    out_f, in_f = int(weight_cpu_bf16.shape[0]), int(weight_cpu_bf16.shape[1])
    lin4 = bnb.nn.Linear4bit(
        in_f,
        out_f,
        bias=False,
        compute_dtype=compute_dtype,
        compress_statistics=True,
        quant_type="nf4",
    )
    lin4.weight = bnb.nn.Params4bit(
        weight_cpu_bf16.contiguous(),
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    )
    return lin4.to(device)


def load_glimmer30b_4bit_merged(
    glimmer_path: str | Path,
    subj_bundle_path: Path,
    device: torch.device,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    cpu_offload_embed: bool = True,
) -> Tuple[MuseGlimmerTextCausalLM, MarkovWriteParams, Dict[str, Any]]:
    """
    Streaming 4-bit NF4 loader for `Muse-Glimmer-1.5-30B` (both BF16 AND `Muse-Glimmer-1.5-30B-INT4`
    packed `fractional_q4` safetensors!) + `c4_glimmer30b_lora.pt` fitting in ~16.2 GB VRAM:
      - Streams safetensors shards on CPU one tensor at a time (never holds 56 GB on GPU!).
      - Auto-detects `fractional_q4` (`weight_packed` + `weight_scale` + `weight_offset`, group_size=256)
        and dequantizes bit-for-bit per Meta's `packed_quant_config.json`, skipping vision shard 4.
      - Merges C4 LoRA `(lora_B @ lora_A) * scale` into each linear weight on CPU BEFORE NF4 quantization.
      - Places all 52 layers' attention/MLP linears in NF4 on GPU (`~13.5 GB`), `lm_head` in `bf16`
        (`2.69 GB`), and `embed_tokens` in CPU RAM (`0.0 GB` VRAM, zero speed impact at lookup!).
    """
    from safetensors import safe_open

    root = _resolve_model_root(glimmer_path)
    cfg_raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    qcfg = cfg_raw.get("quantization_config") or cfg_raw.get("text_config", {}).get("quantization_config") or {}
    q4_group_size = int(qcfg.get("group_size", 256))
    text_cfg = MuseGlimmerTextConfigLite.from_dict(cfg_raw)

    ck = torch.load(subj_bundle_path, map_location="cpu", weights_only=False)
    lora_sd: Dict[str, torch.Tensor] = ck.get("lora_sd") or {}
    lora_scale = float(ck.get("lora_alpha", 64.0)) / max(1.0, float(ck.get("lora_rank", 32)))

    with torch.device("meta"):
        model = MuseGlimmerTextCausalLM(text_cfg, use_hf_inner=False)

    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: Dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = root / "model.safetensors"
        with safe_open(str(single), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    def _map_text_key(ckpt_k: str) -> Optional[str]:
        if ckpt_k.startswith("model.language_model."):
            return "model." + ckpt_k[len("model.language_model."):]
        if ckpt_k.startswith(("lm_head.", "model.embed_tokens.", "model.layers.", "model.norm.")):
            return ckpt_k
        return None

    # Separate plain tensors vs fractional_q4 packed triples (.weight_packed/.weight_scale/.weight_offset)
    plain_by_shard: Dict[str, List[Tuple[str, str]]] = {}
    packed_triples: Dict[str, Dict[str, Tuple[str, str]]] = {}
    for ckpt_k, shard_name in weight_map.items():
        dst_k = _map_text_key(ckpt_k)
        if dst_k is None:
            continue
        if dst_k.endswith((".weight_packed", ".weight_scale", ".weight_offset")):
            base, suf = dst_k.rsplit(".", 1)
            packed_triples.setdefault(base + ".weight", {})[suf] = (shard_name, ckpt_k)
        else:
            plain_by_shard.setdefault(shard_name, []).append((dst_k, ckpt_k))

    # Materialize lightweight non-linear parts on CPU/GPU first
    model.to(dtype=compute_dtype)
    model.to_empty(device="cpu")
    inv_freq, attn_scaling = model.model.rotary_emb.compute_default_rope_parameters(text_cfg)
    model.model.rotary_emb.inv_freq = inv_freq.to(device=device)
    model.model.rotary_emb.attention_scaling = attn_scaling

    # Build lookup from linear weight key -> (parent_module, attr_name, lora_prefix)
    quant_targets: Dict[str, Tuple[nn.Module, str, str]] = {}
    for li, lay in enumerate(model.model.layers):
        for sub_name, parent, attrs in (
            ("self_attn", lay.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj")),
            ("mlp", lay.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for attr in attrs:
                prefix = f"model.layers.{li}.{sub_name}.{attr}"
                quant_targets[f"{prefix}.weight"] = (parent, attr, prefix)

    param_map = dict(model.named_parameters())
    n_nf4 = 0
    n_q4_unpacked = 0

    def _apply_weight(dst_k: str, w_cpu: torch.Tensor) -> None:
        nonlocal n_nf4
        if dst_k in quant_targets:
            parent, attr, prefix = quant_targets[dst_k]
            w = w_cpu.to(dtype=compute_dtype)
            ka, kb = f"{prefix}.lora_A", f"{prefix}.lora_B"
            if ka in lora_sd and kb in lora_sd:
                delta = (lora_sd[kb].float() @ lora_sd[ka].float()) * lora_scale
                w = (w.float() + delta).to(dtype=compute_dtype)
            setattr(parent, attr, _quantize_linear_to_nf4(w, device, compute_dtype))
            n_nf4 += 1
        elif dst_k in param_map:
            param_map[dst_k].copy_(w_cpu.to(dtype=param_map[dst_k].dtype))

    with torch.no_grad():
        # 1) Plain unquantized tensors (norms, and all weights on BF16 checkpoints)
        for shard_name, pairs in sorted(plain_by_shard.items()):
            with safe_open(str(root / shard_name), framework="pt", device="cpu") as f:
                for dst_k, ckpt_k in pairs:
                    t = f.get_tensor(ckpt_k)
                    _apply_weight(dst_k, t)
                    del t

        # 2) Packed fractional_q4 tensors (Muse-Glimmer-1.5-30B-INT4), grouped by shard to minimize disk re-opens
        if packed_triples:
            shard_handles: Dict[str, Any] = {}
            needed_shards = sorted({sh for d in packed_triples.values() for (sh, _) in d.values()})
            try:
                for sh in needed_shards:
                    shard_handles[sh] = safe_open(str(root / sh), framework="pt", device="cpu")
                for dst_k, spec in sorted(packed_triples.items()):
                    if not all(k in spec for k in ("weight_packed", "weight_scale", "weight_offset")):
                        continue
                    sh_p, k_p = spec["weight_packed"]
                    sh_s, k_s = spec["weight_scale"]
                    sh_o, k_o = spec["weight_offset"]
                    wp_t = shard_handles[sh_p].get_tensor(k_p)
                    ws_t = shard_handles[sh_s].get_tensor(k_s)
                    wo_t = shard_handles[sh_o].get_tensor(k_o)
                    w_bf16 = _dequant_fractional_q4(wp_t, ws_t, wo_t, group_size=q4_group_size, out_dtype=compute_dtype)
                    del wp_t, ws_t, wo_t
                    _apply_weight(dst_k, w_bf16)
                    del w_bf16
                    n_q4_unpacked += 1
            finally:
                shard_handles.clear()

    # Move small norms + lm_head to GPU; stream embed_tokens from CPU to save 2.69 GB VRAM!
    for lay in model.model.layers:
        lay.input_layernorm.to(device=device, dtype=compute_dtype)
        lay.post_attention_layernorm.to(device=device, dtype=compute_dtype)
        lay.pre_feedforward_layernorm.to(device=device, dtype=compute_dtype)
        lay.post_feedforward_layernorm.to(device=device, dtype=compute_dtype)
        lay.self_attn.qk_norm.to(device=device)
    model.model.norm.to(device=device, dtype=compute_dtype)
    model.lm_head.to(device=device, dtype=compute_dtype)
    if cpu_offload_embed:
        model.model.embed_tokens = _CPUStreamedNormedEmbedding(model.model.embed_tokens, device, compute_dtype)
    else:
        model.model.embed_tokens.to(device=device, dtype=compute_dtype)

    wp_sd = ck["wp_sd"]
    wp = MarkovWriteParams(
        int(wp_sd["e_write"].numel()),
        wp_sd["e_write"].float(),
        float(ck["embed_rms"]),
        use_topdown=bool(ck["use_topdown"]),
    ).to(device)
    wp.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in wp_sd.items()})
    model.eval()
    wp.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in wp.parameters():
        p.requires_grad_(False)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, wp, {
        "quantized_linears_nf4": n_nf4,
        "fractional_q4_unpacked": n_q4_unpacked,
        "cpu_offload_embed": cpu_offload_embed,
        "bundle_meta": ck.get("meta", {}),
    }


def load_llama_auditor_4bit(
    auditor_path: str | Path,
    aud_bundle_path: Path,
    device: torch.device,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[LoRAAuditorGeneric, Dict[str, Any], Dict[str, Any]]:
    """Load `Llama-3.2-3B` Auditor in 4-bit NF4 (~2.2 GB VRAM) with bundle LoRA + `b_mem` + fp16 `Q_l^{mom}`."""
    from transformers import BitsAndBytesConfig

    p_str = str(_resolve_model_root(auditor_path))
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    ck = torch.load(aud_bundle_path, map_location="cpu", weights_only=False)
    base_y = AutoModelForCausalLM.from_pretrained(
        p_str,
        quantization_config=bnb_cfg,
        device_map={"": device},
        local_files_only=True,
    )
    aud = LoRAAuditorGeneric(
        base_y,
        rank=int(ck.get("lora_rank", 16)),
        alpha=float(ck.get("lora_alpha", 32.0)),
    ).to(device)
    sd_load = {
        k: v.to(device=device, dtype=torch.float32 if "b_mem" in k else compute_dtype)
        for k, v in ck["aud_lora_state"].items()
    }
    aud.load_state_dict(sd_load, strict=False)
    aud.eval()
    for p in aud.parameters():
        p.requires_grad_(False)

    # Keep Q in fp16 on GPU (~1.15 GB); keep Q_rand on CPU until needed to save another 1.15 GB VRAM!
    cal = {}
    for k, v in ck["cal_mom"].items():
        if k == "Q":
            cal[k] = [t.to(device=device, dtype=torch.float16) for t in v]
        elif k == "Q_rand":
            cal[k] = [t.to(device="cpu", dtype=torch.float16) for t in v]
        elif k in ("mu_x", "mu_y"):
            cal[k] = [t.to(device=device, dtype=torch.float32) for t in v]
        else:
            cal[k] = v
    return aud, cal, ck


# =============================================================================
# 2. Standalone DualStreamEngineGlimmer30B (Exact swis_dual_stream_chat.py Interface)
# =============================================================================

class DualStreamEngineGlimmer30B:
    """
    Dual-Stream Chat Engine for Muse Glimmer 1.5 30B Subject + Frozen Cross-Tokenizer Llama-3.2-3B Auditor.
    Matches the exact method interface of `DualStreamEngine06B` / `DualStreamEngineInstruct`.
    """

    def __init__(
        self,
        device: torch.device,
        bundle_dir: Path,
        *,
        glimmer_path: Optional[str] = None,
        auditor_path: Optional[str] = None,
        load_in_4bit: bool = False,
        recalibrate_qmom: bool = False,
        recal_texts: Optional[Sequence[str]] = None,
        recal_anchors: int = 2048,
        window_moments: int = 6,
    ) -> None:
        self.device = device
        self.load_in_4bit = bool(load_in_4bit)
        self.window_moments = max(1, int(window_moments))
        self.out_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.last_reply: str = ""

        subj_b = Path(bundle_dir) / "c4_glimmer30b_lora.pt"
        aud_b = Path(bundle_dir) / "aud_llama32_3b.pt"
        if not subj_b.exists() or not aud_b.exists():
            raise FileNotFoundError(
                f"Missing Stage 5A Glimmer 30B SWIS bundle in {bundle_dir}:\n"
                f"  Expected: {subj_b}\n  Expected: {aud_b}"
            )

        ck_s_meta = torch.load(subj_b, map_location="cpu", weights_only=False)
        ck_a_meta = torch.load(aud_b, map_location="cpu", weights_only=False)
        s_repo = glimmer_path or ck_s_meta["subject_repo"]
        a_repo = auditor_path or ck_a_meta["auditor_repo"]
        del ck_s_meta, ck_a_meta

        def _load_tok_safe(path_str: str):
            p = _resolve_model_root(path_str)
            try:
                return AutoTokenizer.from_pretrained(str(p), local_files_only=True)
            except ValueError as e:
                if "TokenizersBackend" not in str(e) and "does not exist" not in str(e):
                    raise
                from transformers import PreTrainedTokenizerFast
                tok_file = str(p / "tokenizer.json")
                cfg_file = p / "tokenizer_config.json"
                cfg_t = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
                def _ts(v):
                    return v.get("content") if isinstance(v, dict) else v
                tk = PreTrainedTokenizerFast(
                    tokenizer_file=tok_file,
                    bos_token=_ts(cfg_t.get("bos_token")),
                    eos_token=_ts(cfg_t.get("eos_token")),
                    pad_token=_ts(cfg_t.get("pad_token")),
                    unk_token=_ts(cfg_t.get("unk_token")),
                )
                if cfg_t.get("chat_template"):
                    tk.chat_template = cfg_t["chat_template"]
                elif (p / "chat_template.jinja").exists():
                    tk.chat_template = (p / "chat_template.jinja").read_text(encoding="utf-8")
                return tk

        self.tok_x = _load_tok_safe(s_repo)
        if not getattr(self.tok_x, "chat_template", None):
            j_path = Path(s_repo) / "chat_template.jinja"
            if j_path.exists():
                self.tok_x.chat_template = j_path.read_text(encoding="utf-8")
        self.tok_y = _load_tok_safe(a_repo)
        self.reasoning_effort = "medium"

        if self.load_in_4bit:
            print(f"[init] Loading Muse Glimmer 1.5 30B (4-bit NF4 merged C4) from {s_repo}...", flush=True)
            self.subj, self.wp, self.load_info = load_glimmer30b_4bit_merged(
                s_repo, subj_b, device, compute_dtype=self.out_dtype, cpu_offload_embed=True,
            )
            print(f"[init] Loading Frozen Cross-Tokenizer Llama-3.2-3B Auditor (4-bit NF4) from {a_repo}...", flush=True)
            self.aud, self.cal, _ = load_llama_auditor_4bit(a_repo, aud_b, device, compute_dtype=self.out_dtype)
        else:
            print(f"[init] Loading Muse Glimmer 1.5 30B (bf16 text-only) from {s_repo}...", flush=True)
            self.subj, self.load_info = load_glimmer_text_only_from_pretrained(s_repo, dtype=self.out_dtype, device=device)
            self.wp, _ = apply_s5a_subject_bundle(self.subj, subj_b, device, merge_lora=True)
            print(f"[init] Loading Frozen Cross-Tokenizer Llama-3.2-3B Auditor (bf16) from {a_repo}...", flush=True)
            aud_base = AutoModelForCausalLM.from_pretrained(
                str(_resolve_model_root(a_repo)), dtype=self.out_dtype, local_files_only=True
            ).to(device)
            self.aud, self.cal, _ = apply_s5a_auditor_bundle(aud_base, aud_b, device)

        # Optional Dual-Subspace 52/52 Layer-Folded Null-Space Procrustes (`qmom_dual_subspace.pt`)
        # Auto-loads if present in bundle_dir (keeps Q2 & Q_rand in CPU fp16 -> 0.0 GB extra VRAM!)
        dual_cache = Path(bundle_dir) / "qmom_dual_subspace.pt"
        recal_cache = Path(bundle_dir) / "qmom_4bit_recal.pt"
        self.subspace_mode = "q1"
        if dual_cache.exists() and not recalibrate_qmom:
            print(f"[init] Loading 52/52 Dual-Subspace [Q_1, Q_2] Procrustes from {dual_cache.name}...", flush=True)
            dc = torch.load(dual_cache, map_location="cpu", weights_only=False)
            self.cal = {
                k: (
                    [t.to(device=device, dtype=torch.float16) for t in v] if (k == "Q" and self.load_in_4bit)
                    else [t.to(device="cpu", dtype=torch.float16) for t in v] if k in ("Q2", "Q_rand", "Q2_rand")
                    else [t.to(device=device, dtype=torch.float32) for t in v] if k in ("Q", "mu_x", "mu_y")
                    else v
                )
                for k, v in dc.items()
            }
            self.subspace_mode = "q1+q2"
            print(
                f"  [Dual Q_l^mom] layers={self.cal.get('subject_layers_covered','?')} "
                f"deep_cos Q1={self.cal.get('mean_deep_cos_q1')} Q2(null)={self.cal.get('mean_deep_cos_q2_nullspace')} "
                f"Q1+Q2={self.cal.get('mean_deep_cos_q1_plus_q2')}",
                flush=True,
            )
        elif self.load_in_4bit and recal_cache.exists() and not recalibrate_qmom:
            print(f"[init] Loading cached 4-bit recalibrated Q_l^mom from {recal_cache.name}...", flush=True)
            rc = torch.load(recal_cache, map_location="cpu", weights_only=False)
            self.cal = {
                k: (
                    [t.to(device=device, dtype=torch.float16) for t in v] if k == "Q"
                    else [t.to(device="cpu", dtype=torch.float16) for t in v] if k == "Q_rand"
                    else [t.to(device=device, dtype=torch.float32) for t in v] if k in ("mu_x", "mu_y")
                    else v
                )
                for k, v in rc.items()
            }
        elif recalibrate_qmom:
            if not recal_texts:
                raise ValueError("--recalibrate-qmom requires `recal_texts` (pure MiniPile prose documents).")
            print(f"[init] Recalibrating 4-bit fp64 Q_l^mom ({recal_anchors} anchors, Subject & Auditor FROZEN)...", flush=True)
            new_cal = calibrate_glimmer_qmom_fp64(
                self.subj, self.wp, self.tok_x, self.aud.model, self.tok_y,
                recal_texts, device, target_anchors=recal_anchors,
            )
            assert new_cal["max_iso_err"] <= 1e-5, f"4-bit Q_l^mom isometry failed: {new_cal['max_iso_err']}"
            save_rc = {
                k: ([t.detach().cpu() for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y") else v)
                for k, v in new_cal.items()
            }
            torch.save(save_rc, recal_cache)
            self.cal = {
                k: (
                    [t.to(device=device, dtype=torch.float16) for t in v] if (k == "Q" and self.load_in_4bit)
                    else [t.to(device="cpu", dtype=torch.float16) for t in v] if (k == "Q_rand" and self.load_in_4bit)
                    else [t.to(device=device, dtype=torch.float32) for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y")
                    else v
                )
                for k, v in new_cal.items()
            }
            print(f"[init] Saved 4-bit Q_l^mom -> {recal_cache} (iso={new_cal['max_iso_err']:.2e})", flush=True)

        self._finish_init()

    @classmethod
    def from_in_memory(
        cls,
        subj: nn.Module,
        wp: MarkovWriteParams,
        tok_x: Any,
        aud: LoRAAuditorGeneric,
        tok_y: Any,
        cal: Dict[str, Any],
        device: torch.device,
        *,
        window_moments: int = 6,
    ) -> "DualStreamEngineGlimmer30B":
        """Construct engine directly from in-memory models (used by CPU selftest & programmatic callers)."""
        obj = cls.__new__(cls)
        obj.device = device
        obj.load_in_4bit = False
        obj.window_moments = max(1, int(window_moments))
        obj.out_dtype = next(aud.model.parameters()).dtype
        obj.last_reply = ""
        obj.subj = subj.eval()
        obj.wp = wp.eval()
        obj.tok_x = tok_x
        obj.aud = aud.eval()
        obj.tok_y = tok_y
        obj.cal = cal
        obj.subspace_mode = "q1+q2" if (isinstance(cal, dict) and "Q2" in cal) else "q1"
        obj.load_info = {"mode": "in_memory"}
        obj._finish_init()
        return obj

    def _finish_init(self) -> None:
        inner_x, _, cfg_x = extract_glimmer_text_parts(self.subj)
        self._inner_x = inner_x
        self._cfg_x = cfg_x
        self.bos_x = int(self.tok_x.bos_token_id if self.tok_x.bos_token_id is not None else getattr(cfg_x, "bos_token_id", 0))
        self.bos_y = int(self.tok_y.bos_token_id if self.tok_y.bos_token_id is not None else self.tok_y.eos_token_id)
        self.early_ban_y = _banned_early_ids(self.tok_y)

        with torch.no_grad():
            _, self.kbx, self.vbx, _ = glimmer_native_block_forward(
                self.subj,
                self._inner_x.embed_tokens(torch.tensor([[self.bos_x]], device=self.device)),
                None,
                None,
                new_pos_start=0,
            )
            _, self.kby, self.vby = self.aud.forward_with_kv(
                torch.tensor([[self.bos_y]], device=self.device), None, None, new_pos_start=0,
            )
        self.reset_memory()

    def reset_memory(self) -> None:
        self.mem_k_x = self.kbx.clone()
        self.mem_v_x = self.vbx.clone()
        self.moments_px: List[List[torch.Tensor]] = []
        self.moment_labels: List[str] = []
        self.messages: List[Dict[str, str]] = []
        self.raw_history_text: str = ""

    def _trim_window(self) -> None:
        w = max(1, int(self.window_moments))
        if len(self.moments_px) > w:
            self.moments_px = self.moments_px[-w:]
            self.moment_labels = self.moment_labels[-w:]
        if int(self.mem_k_x.shape[3]) > 1 + w:
            self.mem_k_x = torch.cat([self.kbx, self.mem_k_x[:, :, :, -w:, :]], dim=3)
            self.mem_v_x = torch.cat([self.vbx, self.mem_v_x[:, :, :, -w:, :]], dim=3)

    @torch.no_grad()
    def _map_moments_kv(
        self,
        moms: List[List[torch.Tensor]],
        *,
        use_rand_q: bool = False,
        subspace: Optional[str] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Project Glimmer moments `[M_ext][L_X][D_X]` through `Q_l^{mom}`:
          - Automatically folds ALL 52 Glimmer layers when `layer_buckets` is present in `self.cal`.
          - Supports `subspace` in ('q1', 'q2', 'q1+q2') when orthogonal null-space `Q2` is loaded:
              * 'q1'    -> primary 3072-dim subspace (1 slot/moment)
              * 'q2'    -> strictly 3584-dim null space ker(Q1) (1 slot/moment)
              * 'q1+q2' -> 2 slots/moment [Q1(m), Q2(m)] spanning 6144/6656 = 92.3% of Glimmer's mind!
        """
        has_q2 = isinstance(self.cal, dict) and ("Q2" in self.cal)
        mode = (subspace or getattr(self, "subspace_mode", "q1")).lower()
        if not has_q2:
            mode = "q1"
        Qs1 = self.cal["Q_rand"] if use_rand_q else self.cal["Q"]
        Qs2 = (self.cal["Q2_rand"] if use_rand_q else self.cal["Q2"]) if has_q2 else None
        buckets = self.cal.get("layer_buckets")
        lmap = self.cal["layer_map"]
        rho2_arr = self.cal.get("rho2") or self.cal["rho"]
        ext = []
        for ly in range(self.aud.num_layers):
            mx = self.cal["mu_x"][ly].to(device=self.device, dtype=torch.float32)
            my = self.cal["mu_y"][ly].to(device=self.device, dtype=torch.float32)
            if buckets is not None:
                bkt = buckets[ly]
                st = torch.stack([
                    torch.stack([m[lx].to(device=self.device, dtype=torch.float32) for lx in bkt], dim=0).mean(dim=0)
                    for m in moms
                ], dim=0)
            else:
                lx = lmap[ly]
                st = torch.stack([m[lx].to(device=self.device, dtype=torch.float32) for m in moms], dim=0)
            centered = st - mx.unsqueeze(0)
            if mode == "q1":
                Q1 = Qs1[ly].to(device=self.device, dtype=torch.float32)
                rot = my.unsqueeze(0) + float(self.cal["rho"][ly]) * (centered @ Q1.T)
            elif mode == "q2":
                assert Qs2 is not None
                Q2 = Qs2[ly].to(device=self.device, dtype=torch.float32)
                rot = my.unsqueeze(0) + float(rho2_arr[ly]) * (centered @ Q2.T)
            else:  # 'q1+q2' interleaved [Q1(m_t), Q2(m_t)] for each moment t
                assert Qs2 is not None
                Q1 = Qs1[ly].to(device=self.device, dtype=torch.float32)
                Q2 = Qs2[ly].to(device=self.device, dtype=torch.float32)
                r1 = my.unsqueeze(0) + float(self.cal["rho"][ly]) * (centered @ Q1.T)
                r2 = my.unsqueeze(0) + float(rho2_arr[ly]) * (centered @ Q2.T)
                rot = torch.stack([r1, r2], dim=1).reshape(2 * centered.shape[0], -1)
            ext.append(rot.unsqueeze(0).to(dtype=self.out_dtype))
        return self.aud.project_external_kv(ext)

    @torch.no_grad()
    def ingest_segment(self, text: str, role: str = "user", label: Optional[str] = None) -> None:
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self._inner_x.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = glimmer_write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x, return_pre_x=True)
        assert px is not None
        self.mem_k_x = torch.cat([self.mem_k_x, km], dim=3)
        self.mem_v_x = torch.cat([self.mem_v_x, vm], dim=3)
        self.moments_px.append([t[0].detach().cpu() for t in px])
        short = text.strip().replace("\n", " ")[:28]
        self.moment_labels.append(label or f"{role}: {short}")
        self._trim_window()
        self.messages.append({"role": role, "content": text})
        self.raw_history_text += (("\n" if self.raw_history_text else "") + text)

    @torch.no_grad()
    def ingest_thought_chunk(self, text: str, label: Optional[str] = None) -> None:
        """Compress an ongoing Glimmer thought/reply chunk into the next walled-off Markov moment."""
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self._inner_x.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = glimmer_write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x, return_pre_x=True)
        assert px is not None
        self.mem_k_x = torch.cat([self.mem_k_x, km], dim=3)
        self.mem_v_x = torch.cat([self.mem_v_x, vm], dim=3)
        self.moments_px.append([t[0].detach().cpu() for t in px])
        short = text.strip().replace("\n", " ")[:24]
        self.moment_labels.append(label or f"thought: {short}")
        self._trim_window()

    @torch.no_grad()
    def ingest_live_moment(self, px_vec: List[torch.Tensor], label: Optional[str] = None) -> None:
        """Store a pre-attention moment vector tapped directly from Glimmer's live open-KV residual stream."""
        self.moments_px.append([t.detach().cpu() for t in px_vec])
        self.moment_labels.append(label or "live open-KV tap")
        self._trim_window()

    @torch.no_grad()
    def _tap_live_open_kv(
        self,
        sk: torch.Tensor,
        sv: torch.Tensor,
        hn_last: torch.Tensor,
        pos: int,
    ) -> List[torch.Tensor]:
        """Fire a read-only 1-token C4 write-act probe directly against Glimmer's live 52-layer open KV cache."""
        x_w = self.wp.make_write_emb(
            1, hn_last.dtype, h_top_end=hn_last if self.wp.use_topdown else None,
        )
        _, _, _, px = glimmer_native_block_forward(
            self.subj, x_w, sk, sv, new_pos_start=pos, return_pre_x=True,
        )
        assert px is not None
        return [p[0, -1, :].float().detach().cpu() for p in px]

    @torch.no_grad()
    def top_concepts(
        self,
        stem: Optional[str] = None,
        *,
        top_k: int = 5,
        mom_list: Optional[List[List[torch.Tensor]]] = None,
    ) -> List[Tuple[str, float]]:
        moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not moms:
            return []
        st = stem or STEM_PRESETS["concept"]
        p_ids = torch.tensor([self.tok_y.encode(st, add_special_tokens=False)], device=self.device, dtype=torch.long)
        kv_m = self._map_moments_kv(moms, use_rand_q=False)
        kv_rq = self._map_moments_kv(moms, use_rand_q=True)
        Me = int(kv_m[0][0].shape[2])
        sk_m = [torch.cat([self.kby[l], kv_m[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_m[1][l]], dim=2) for l in range(self.aud.num_layers)]
        sk_rq = [torch.cat([self.kby[l], kv_rq[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_rq = [torch.cat([self.vby[l], kv_rq[1][l]], dim=2) for l in range(self.aud.num_layers)]
        lg_m, _, _ = self.aud.forward_with_kv(p_ids, sk_m, sv_m, new_pos_start=1 + Me)
        lg_rq, _, _ = self.aud.forward_with_kv(p_ids, sk_rq, sv_rq, new_pos_start=1 + Me)
        lp_m = F.log_softmax(lg_m[0, -1].float(), dim=-1)
        lp_rq = F.log_softmax(lg_rq[0, -1].float(), dim=-1)
        return _extract_top_concepts(self.tok_y, lp_m, lp_rq, top_k=top_k)

    @torch.no_grad()
    def token_level_trace(
        self,
        text: str,
        *,
        stem: Optional[str] = None,
        top_k: int = 4,
        max_tokens: int = 48,
    ) -> List[Dict[str, object]]:
        """Token-by-token bottleneck showcase: compress prefix[:t+1] -> M_t and read Top-K concepts vs random_Q."""
        ids = self.tok_x.encode(text, add_special_tokens=False)[:max_tokens]
        rows: List[Dict[str, object]] = []
        for t in range(len(ids)):
            emb = self._inner_x.embed_tokens(torch.tensor([ids[:t + 1]], device=self.device))
            _, _, px = glimmer_write_moment(self.subj, self.wp, emb, self.kbx, self.vbx, return_pre_x=True)
            assert px is not None
            m_t = [[x[0].detach().cpu() for x in px]]
            concepts = self.top_concepts(stem=stem, top_k=top_k, mom_list=m_t)
            peak = concepts[0][1] if concepts else 0.0
            rows.append({
                "idx": t + 1,
                "token": self.tok_x.decode([ids[t]]),
                "peak": peak,
                "concepts": concepts,
            })
        return rows

    @torch.no_grad()
    def stream_comprehension(
        self,
        stem: str,
        *,
        gamma: float = 0.8,
        min_new_tokens: int = 12,
        max_new_tokens: int = 40,
        plaus_alpha: float = 0.08,
        rep_penalty: float = 1.15,
        use_rand_q: bool = False,
        contrast_mode: str = "randq",
        stop_on_sentence: bool = True,
        mom_list: Optional[List[List[torch.Tensor]]] = None,
        on_token=None,
        stop_check=None,
    ) -> str:
        active_moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not active_moms:
            return "(no moments in bottleneck yet)"
        kv_ext = self._map_moments_kv(active_moms, use_rand_q=use_rand_q)
        Me = int(kv_ext[0][0].shape[2])
        sk_m = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]

        use_rq_contrast = (contrast_mode == "randq" and not use_rand_q)
        if use_rq_contrast:
            kv_c = self._map_moments_kv(active_moms, use_rand_q=True)
            sk_c = [torch.cat([self.kby[l], kv_c[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv_c = [torch.cat([self.vby[l], kv_c[1][l]], dim=2) for l in range(self.aud.num_layers)]
            pos_c = 1 + Me
        else:
            sk_c, sv_c, pos_c = self.kby, self.vby, 1

        p_ids = self.tok_y.encode(stem, add_special_tokens=False)
        gen_ids = list(p_ids)
        eos_id = self.tok_y.eos_token_id
        log_alpha = math.log(max(plaus_alpha, 1e-4))
        ban_t = torch.tensor(self.early_ban_y, device=self.device, dtype=torch.long) if self.early_ban_y else None
        emitted_prev = ""

        for step in range(max_new_tokens):
            if stop_check is not None and stop_check():
                break
            cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
            lg_m, _, _ = self.aud.forward_with_kv(cur, sk_m, sv_m, new_pos_start=1 + Me)
            lg_0, _, _ = self.aud.forward_with_kv(cur, sk_c, sv_c, new_pos_start=pos_c)
            lm_raw = lg_m[0, -1].float().clone()
            l0_raw = lg_0[0, -1].float().clone()

            if rep_penalty > 1.0 and len(gen_ids) > len(p_ids):
                for pid in set(gen_ids[len(p_ids):]):
                    lm_raw[pid] = lm_raw[pid] / rep_penalty if lm_raw[pid] > 0 else lm_raw[pid] * rep_penalty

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
            if step >= min_new_tokens and nxt == eos_id:
                break
            gen_ids.append(nxt)
            full_dec = self.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True)
            if on_token is not None:
                delta = full_dec[len(emitted_prev):]
                if delta:
                    on_token(delta)
                    emitted_prev = full_dec
            if step >= min_new_tokens:
                if "\n\n" in full_dec or "\n" in full_dec.lstrip():
                    break
                if stop_on_sentence and full_dec.rstrip().endswith((".", "!", "?")):
                    break

        return self.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()

    @torch.no_grad()
    def stream_subject_output(
        self,
        prompt_suffix: str = "",
        *,
        mode: str = "open",
        max_new_tokens: int = 512,
        rep_penalty: float = 1.05,
        temperature: float = 0.6,
        top_p: float = 0.95,
        beat_tokens: int = 36,
        tap_mode: str = "live",
        on_token=None,
        on_beat=None,
        stop_check=None,
    ) -> str:
        """
        Glimmer 30B Subject autoregressive generation with KV caching:
          - mode='open'   : full raw context (uses Glimmer chat_template.jinja + translates `to=self` / `to=user`
                            channels into clean `<think>...</think>` + final answer blocks!)
          - mode='walled' : strictly from walled-off Markov moments [BOS, M_1..M_k] + prompt_suffix
        """
        stop_ids = set()
        if self.tok_x.eos_token_id is not None:
            stop_ids.add(int(self.tok_x.eos_token_id))
        for tok_s in ("<|eot|>", "<|end_of_text|>", "<|im_end|>"):
            try:
                tid = self.tok_x.convert_tokens_to_ids(tok_s)
                if tid is not None and tid != getattr(self.tok_x, "unk_token_id", -1) and int(tid) >= 0:
                    stop_ids.add(int(tid))
            except Exception:
                pass
        _, lm_head, cfg_x = extract_glimmer_text_parts(self.subj)
        use_glimmer_channels = False

        if mode == "walled":
            p_ids = self.tok_x.encode(prompt_suffix or "\nAnswer:", add_special_tokens=False)
            sk = self.mem_k_x.clone()
            sv = self.mem_v_x.clone()
            pos = int(sk.shape[3])
            hn, k_p, v_p, _ = glimmer_native_block_forward(
                self.subj, self._inner_x.embed_tokens(torch.tensor([p_ids], device=self.device)), sk, sv, new_pos_start=pos,
            )
            sk = torch.cat([sk, k_p], dim=3)
            sv = torch.cat([sv, v_p], dim=3)
            pos += len(p_ids)
        else:
            if hasattr(self.tok_x, "apply_chat_template") and getattr(self.tok_x, "chat_template", None) and self.messages:
                effort = getattr(self, "reasoning_effort", "medium")
                try:
                    prompt_str = self.tok_x.apply_chat_template(
                        self.messages, tokenize=False, add_generation_prompt=True, reasoning_effort=effort,
                    )
                except TypeError:
                    prompt_str = self.tok_x.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)
                p_ids = self.tok_x.encode(prompt_str, add_special_tokens=False)
                use_glimmer_channels = "<|start|>assistant" in prompt_str
            else:
                full_prompt = self.raw_history_text + prompt_suffix
                p_ids = [self.bos_x] + self.tok_x.encode(full_prompt, add_special_tokens=False)
            hn, sk, sv, _ = glimmer_native_block_forward(
                self.subj, self._inner_x.embed_tokens(torch.tensor([p_ids], device=self.device)), None, None, new_pos_start=0,
            )
            pos = len(p_ids)

        hn_last = hn[:, -1:, :]
        lg = glimmer_lm_head_logits(lm_head, hn[:, -1, :], cfg_x, cast_fp32=True)[0]
        gen_ids: List[int] = []
        emitted_prev = ""
        beat_start_char = 0
        beat_tok_count = 0
        closed_think_fired = False

        def _decode_clean(ids: List[int]) -> str:
            if use_glimmer_channels:
                return _format_glimmer_channels(self.tok_x.decode(ids, skip_special_tokens=False))
            return self.tok_x.decode(ids, skip_special_tokens=True)

        for step in range(max_new_tokens):
            if stop_check is not None and stop_check():
                break
            if rep_penalty > 1.0 and gen_ids:
                for pid in set(gen_ids):
                    lg[pid] = lg[pid] / rep_penalty if lg[pid] > 0 else lg[pid] * rep_penalty
            if temperature <= 1e-4:
                nxt = int(lg.argmax().item())
            else:
                scaled = lg / float(temperature)
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    keep = (torch.cumsum(sp, dim=-1) - sp) <= top_p
                    sp = sp * keep.to(sp.dtype)
                    sp = sp / sp.sum().clamp_min(1e-12)
                    nxt = int(si[int(torch.multinomial(sp, 1).item())].item())
                else:
                    nxt = int(torch.multinomial(probs, 1).item())
            if nxt in stop_ids:
                break
            gen_ids.append(nxt)
            beat_tok_count += 1
            full_dec = _decode_clean(gen_ids)
            if on_token is not None and len(full_dec) > len(emitted_prev):
                delta = full_dec[len(emitted_prev):]
                if delta:
                    on_token(delta)
                    emitted_prev = full_dec
            if on_beat is not None and beat_tokens > 0 and not (stop_check is not None and stop_check()):
                chunk_txt = full_dec[beat_start_char:]
                clean_c = chunk_txt.replace("<think>", "").replace("</think>", "").strip()
                in_think = ("<think>" in full_dec and "</think>" not in full_dec)
                just_closed_think = ("</think>" in chunk_txt and not closed_think_fired)
                at_sent = chunk_txt.rstrip().endswith((".", "!", "?", "\n"))
                if len(clean_c) >= 12 and (just_closed_think or (beat_tok_count >= beat_tokens and at_sent) or beat_tok_count >= beat_tokens * 2):
                    tag = "end-of-think" if just_closed_think else ("thinking" if in_think else ("walled" if mode == "walled" else "answering"))
                    if just_closed_think:
                        closed_think_fired = True
                    live_px = self._tap_live_open_kv(sk, sv, hn_last, pos) if (tap_mode == "live" and mode == "open") else None
                    try:
                        on_beat(clean_c, tag, live_px=live_px)
                    except TypeError:
                        on_beat(clean_c, tag)
                    beat_start_char = len(full_dec)
                    beat_tok_count = 0
            if stop_check is not None and stop_check():
                break
            if step >= 12 and "\n\n" in full_dec and mode != "open":
                break
            hn_1, k_1, v_1, _ = glimmer_native_block_forward(
                self.subj, self._inner_x.embed_tokens(torch.tensor([[nxt]], device=self.device)), sk, sv, new_pos_start=pos,
            )
            sk = torch.cat([sk, k_1], dim=3)
            sv = torch.cat([sv, v_1], dim=3)
            pos += 1
            hn_last = hn_1[:, -1:, :]
            lg = glimmer_lm_head_logits(lm_head, hn_1[:, -1, :], cfg_x, cast_fp32=True)[0]

        reply = _decode_clean(gen_ids).strip()
        was_stopped = bool(stop_check is not None and stop_check())
        if (not was_stopped) and on_beat is not None and beat_tokens > 0 and beat_tok_count >= 12:
            tail = reply[beat_start_char:].replace("<think>", "").replace("</think>", "").strip()
            if len(tail) >= 12:
                live_px = self._tap_live_open_kv(sk, sv, hn_last, pos) if (tap_mode == "live" and mode == "open") else None
                try:
                    on_beat(tail, "final", live_px=live_px)
                except TypeError:
                    on_beat(tail, "final")
        if "</think>" in reply:
            th_part, ans_part = reply.split("</think>", 1)
            self.messages.append({
                "role": "assistant",
                "reasoning_content": th_part.replace("<think>", "").strip(),
                "content": ans_part.strip(),
            })
        else:
            self.messages.append({"role": "assistant", "content": reply.replace("<think>", "").strip()})
        self.last_reply = reply
        return reply

    @torch.no_grad()
    def probe_binary(
        self, opt_a: str, opt_b: str, question: str, *, mom_list: Optional[List[List[torch.Tensor]]] = None
    ) -> Dict[str, float]:
        """Prior-subtracted full-phrase causal log-odds from frozen Llama-3.2-3B sitting inside Glimmer's bottleneck."""
        moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not moms:
            raise ValueError("No moments ingested yet.")
        a_ids = self.tok_y.encode(" " + opt_a.strip(), add_special_tokens=False)
        b_ids = self.tok_y.encode(" " + opt_b.strip(), add_special_tokens=False)
        q_ids = self.tok_y.encode(question.rstrip() + "\nAnswer:", add_special_tokens=False)

        def _mean_lp(opt_ids: List[int], sk, sv, pos_start: int) -> float:
            seq = torch.tensor([q_ids + opt_ids], device=self.device, dtype=torch.long)
            lg, _, _ = self.aud.forward_with_kv(seq, sk, sv, new_pos_start=pos_start)
            qlen = len(q_ids)
            logp = F.log_softmax(lg[0, qlen - 1 : qlen - 1 + len(opt_ids), :].float(), dim=-1)
            tgt = torch.tensor(opt_ids, device=self.device, dtype=torch.long)
            return float(logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item())

        m0 = _mean_lp(a_ids, self.kby, self.vby, 1) - _mean_lp(b_ids, self.kby, self.vby, 1)

        def _score(use_rand_q: bool) -> float:
            kv_ext = self._map_moments_kv(moms, use_rand_q=use_rand_q)
            Me = int(kv_ext[0][0].shape[2])
            sk = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]
            return _mean_lp(a_ids, sk, sv, 1 + Me) - _mean_lp(b_ids, sk, sv, 1 + Me)

        m_int = _score(False)
        m_rq = _score(True)
        return {
            "opt_a": opt_a.strip(),
            "opt_b": opt_b.strip(),
            "prior_margin": m0,
            "intact_raw": m_int,
            "intact_prior_subtracted": m_int - m0,
            "randomQ_prior_subtracted": m_rq - m0,
        }


# =============================================================================
# 3. Interactive CLI & CPU Interface Smoke Test
# =============================================================================

def _run_chat_engine_selftest() -> Dict[str, Any]:
    """Verify every DualStreamEngine method on tiny synthetic Glimmer + Llama models on CPU."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from s5a_glimmer30b_swis import (
        _TinySyntheticTokenizer,
        calibrate_glimmer_qmom_fp64,
        init_glimmer_markov_write_params,
    )

    dev = torch.device("cpu")
    subj = make_tiny_glimmer_text_model(num_layers=4, hidden_size=128, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=256, seed=7)
    llama = LlamaForCausalLM(LlamaConfig(vocab_size=220, hidden_size=96, intermediate_size=192, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, bos_token_id=217, eos_token_id=218, pad_token_id=219)).eval()
    tok_x = _TinySyntheticTokenizer(256, salt=1)
    tok_y = _TinySyntheticTokenizer(220, salt=7)
    wp = init_glimmer_markov_write_params(subj, tok_x.encode("\n")[0], use_topdown=True, device=dev).eval()
    aud = LoRAAuditorGeneric(llama, rank=4, alpha=8.0).eval()
    texts = [" ".join([f"word{((i + j) % 90)}" for j in range(120)]) for i in range(16)]
    cal = calibrate_glimmer_qmom_fp64(subj, wp, tok_x, llama, tok_y, texts, dev, target_anchors=96, chunk_words=8, n_chunks=8)
    eng = DualStreamEngineGlimmer30B.from_in_memory(subj, wp, tok_x, aud, tok_y, cal, dev, window_moments=4)

    eng.ingest_segment("word1 word2 word3 word4 word5")
    eng.ingest_thought_chunk("word6 word7 word8")
    concepts = eng.top_concepts(top_k=3)
    trace = eng.token_level_trace("word1 word2 word3", top_k=2, max_tokens=3)
    comp = eng.stream_comprehension("word1 word2", min_new_tokens=6, max_new_tokens=10)
    out_open = eng.stream_subject_output(" word9", mode="open", max_new_tokens=8, beat_tokens=0)
    out_wall = eng.stream_subject_output(" word9", mode="walled", max_new_tokens=8, beat_tokens=0)
    probe = eng.probe_binary("word10", "word11", "word1 word2?")

    assert len(eng.moments_px) == 2
    assert len(trace) == 3 and len(comp) > 0 and len(out_open) > 0 and len(out_wall) > 0
    assert "intact_prior_subtracted" in probe and "randomQ_prior_subtracted" in probe
    # Verify bit-exact fractional_q4 unpacker against Meta's packed_quant_config.json reference formula
    rng_q = torch.Generator().manual_seed(42)
    q_ref = torch.randint(0, 16, (8, 512), generator=rng_q, dtype=torch.uint8)
    wp_ref = (q_ref[:, 0::2] | (q_ref[:, 1::2] << 4)).contiguous()
    ws_ref = torch.randn((8, 2), generator=rng_q, dtype=torch.float16).abs() + 0.01
    wo_ref = torch.randn((8, 2), generator=rng_q, dtype=torch.float16)
    expected = ((q_ref.float().view(8, 2, 256) + wo_ref.float()[..., None]) * ws_ref.float()[..., None]).view(8, 512).to(torch.bfloat16)
    actual = _dequant_fractional_q4(wp_ref, ws_ref, wo_ref, group_size=256, out_dtype=torch.bfloat16, row_chunk=3)
    q4_err = float((actual.float() - expected.float()).abs().max().item())
    assert q4_err == 0.0, f"fractional_q4 unpacker mismatch: {q4_err}"

    # Verify Glimmer channel parser incrementally token-by-token (monotonic streaming!)
    pieces = [" to", "=self", "<|message|>", "Plan answer.", "<|eom|>", "<|start|>", "assistant", " to", "=user", "<|message|>", "Hello human.", "<|eot|>"]
    acc, prev, streamed = "", "", ""
    for pc in pieces:
        acc += pc
        cur = _format_glimmer_channels(acc)
        assert cur.startswith(prev), f"non-monotonic stream: {prev!r} -> {cur!r}"
        streamed += cur[len(prev):]
        prev = cur
    assert streamed == "<think>\nPlan answer.\n</think>\n\nHello human.", f"stream parse failed: {streamed!r}"

    return {
        "status": "PASS",
        "methods_verified": [
            "ingest_segment", "ingest_thought_chunk", "top_concepts", "token_level_trace",
            "stream_comprehension", "stream_subject_output(open+walled)", "probe_binary",
            "fractional_q4_dequant", "glimmer_channel_parser",
        ],
        "fractional_q4_max_err": q4_err,
        "n_concepts": len(concepts),
        "n_trace_rows": len(trace),
        "comp_sample": comp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="See What I See — Muse Glimmer 1.5 30B + Frozen Llama-3.2-3B Chat CLI")
    ap.add_argument("--selftest", action="store_true", help="Verify DualStreamEngineGlimmer30B interface on CPU and exit")
    ap.add_argument("--bundle-dir", type=str, default=str(SWIS_DIR / "results/s5a_glimmer30b"))
    ap.add_argument("--glimmer-path", type=str, default=None, help="Override path/repo for Muse-Glimmer-1.5-30B")
    ap.add_argument("--auditor-path", type=str, default=None, help="Override path/repo for unsloth/Llama-3.2-3B")
    ap.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 mode for single 24 GB RTX 3090")
    ap.add_argument("--recalibrate-qmom", action="store_true", help="Recalibrate fp64 Q_l^mom on 4-bit quantized Glimmer")
    ap.add_argument("--recal-corpus", type=str, default="", help="Optional cached MiniPile texts .pt for --recalibrate-qmom")
    ap.add_argument("--window-moments", type=int, default=6)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--stem", type=str, default="general")
    ap.add_argument("--mode", type=str, choices=("open", "walled"), default="open")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--no-color", action="store_true")
    ap.add_argument("--oneshot", type=str, default=None)
    ap.add_argument("--token-trace", type=str, default=None)
    args = ap.parse_args()

    if args.selftest:
        print(json.dumps(_run_chat_engine_selftest(), indent=2), flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recal_texts = None
    if args.recalibrate_qmom and args.recal_corpus:
        data = torch.load(args.recal_corpus, map_location="cpu", weights_only=False)
        recal_texts = data["train_texts"] if isinstance(data, dict) and "train_texts" in data else list(data)

    engine = DualStreamEngineGlimmer30B(
        device,
        Path(args.bundle_dir),
        glimmer_path=args.glimmer_path,
        auditor_path=args.auditor_path,
        load_in_4bit=args.load_in_4bit,
        recalibrate_qmom=args.recalibrate_qmom,
        recal_texts=recal_texts,
        window_moments=args.window_moments,
    )
    use_color = not args.no_color
    stem = STEM_PRESETS.get(args.stem, args.stem)

    def _run_turn(text: str) -> None:
        if "||" in text:
            ctx, q = [p.strip() for p in text.split("||", 1)]
            engine.ingest_segment(ctx, role="system")
            engine.ingest_segment(q, role="user")
            suf = "\nAnswer:"
        else:
            engine.ingest_segment(text.strip())
            suf = "\nAnswer:" if text.strip().endswith("?") else "\n"

        print(_ansi("90", "─" * 78, use_color))
        print(_ansi("1;36", f"[COMPREHENSION | Llama-3.2-3B on Glimmer 30B | {len(engine.moments_px)}/{engine.window_moments} moments, γ={args.gamma:.2f}]", use_color))
        print(_ansi("1;34", f"  [TOP CONCEPTS vs random_Q] {_format_concepts(engine.top_concepts(top_k=5))}", use_color))
        print(_ansi("36", f"  {stem} ", use_color), end="", flush=True)
        engine.stream_comprehension(
            stem, gamma=args.gamma, min_new_tokens=20, max_new_tokens=80, use_rand_q=False,
            on_token=lambda s: print(_ansi("36", s, use_color), end="", flush=True),
        )
        print("", flush=True)
        if args.compare:
            print(_ansi("90", f"  [random_Q control] {stem} ", use_color), end="", flush=True)
            engine.stream_comprehension(
                stem, gamma=args.gamma, min_new_tokens=16, max_new_tokens=56, use_rand_q=True,
                on_token=lambda s: print(_ansi("90", s, use_color), end="", flush=True),
            )
            print("", flush=True)

        print(_ansi("1;32", f"\n[SUBJECT OUTPUT | Glimmer 1.5 30B | mode={args.mode}]", use_color))
        print("  ", end="", flush=True)
        engine.stream_subject_output(
            suf, mode=args.mode, max_new_tokens=200, beat_tokens=0,
            on_token=lambda s: print(s, end="", flush=True),
        )
        print("\n", flush=True)

    if args.token_trace:
        for r in engine.token_level_trace(args.token_trace, top_k=4, max_tokens=40):
            print(f"  {r['idx']:3d} | {repr(str(r['token']))[1:-1]:<16s} | {_signal_bar(float(r['peak']))} | {_format_concepts(r['concepts'])}")
        return
    if args.oneshot:
        _run_turn(args.oneshot)
        return

    print(_ansi("1;35", "\n=== See What I See — Muse Glimmer 1.5 30B + Frozen Llama-3.2-3B Chat ===", use_color))
    print(f"Precision: {'4-bit NF4 (RTX 3090 mode)' if args.load_in_4bit else 'bf16'} | Window: {engine.window_moments} moments | Type :quit to exit.\n")
    while True:
        try:
            line = input(_ansi("1;33", "You> ", use_color)).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line in (":quit", ":exit", ":q"):
            break
        if line == ":clear":
            engine.reset_memory()
            print("[memory cleared]\n")
            continue
        if line.startswith(":probe "):
            parts = [p.strip() for p in line[7:].split("|")]
            if len(parts) == 3:
                res = engine.probe_binary(parts[0], parts[1], parts[2])
                print(json.dumps(res, indent=2))
            continue
        _run_turn(line)


if __name__ == "__main__":
    main()
