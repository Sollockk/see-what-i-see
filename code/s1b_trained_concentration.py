#!/usr/bin/env python3
"""
Stage 1b — Trained Concentration Bottleneck ("See What I See")

Controlled 3-arm showdown on Qwen/Qwen3-0.6B-Base trained STRICTLY on pure natural
MiniPile (zero synthetic templates, zero QA training data) and evaluated strictly
zero-shot on the Stage 0 / 1a Twin-World + Geometry + De-Confounded Tug-of-War suite:

  - S0_stock         : Untouched stock Qwen3-0.6B-Base (0 steps)
  - C1_write_act     : Plain 16:1 Native Moment write act (e_write, 1,024 new params)
  - C2_topdown_write : Top-Down Closure Re-Entry write act (e_write + born-zero rank-16
                       residual bridge from top-layer h_top(clause_end) -> L0, 33,792 params)

Blocking C0 checks run before any training:
  1. c0_stock_parity       : native_block_forward matches HF Qwen3ForCausalLM (< 1e-4 fp32)
  2. c0_no_write_leak      : perturbing e_write gives 0.0 diff on chunk token logits
  3. c0_c2_born_zero_parity: at W_up = 0, C2 == C1 (< 1e-5)
  4. c0_end_to_end_grad    : final-chunk loss flows non-zero grad to chunk-0 e_write & W_up
  5. c0_eval_zero_leak     : corrupting masked S1/S2 KV in eval yields 0.0 diff
"""

import argparse
import copy
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import (  # noqa: E402
    TwinWorldPair,
    build_twin_probes,
    compute_ccr,
    paired_diff,
    summarize,
)
from s1a_concentration_probe import compute_geometry_metrics  # noqa: E402

CORPUS_CACHE_PATH = Path(
    "experiments/holy_grail/Research/SOMA-FORK/random/f127_h10_phase_b_qwen/phase_b_qwen_corpus_cache_v1.pt"
)
BIAS_GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]


# ---------------------------------------------------------------------------
# Concentration Write-Act Modules (C1 plain e_write vs C2 top-down bridge)
# ---------------------------------------------------------------------------

class ConcentrationWriteParams(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        init_write: torch.Tensor,
        use_topdown: bool = False,
        rank: int = 16,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.use_topdown = bool(use_topdown)
        self.e_write = nn.Parameter(init_write.detach().float().clone())
        if self.use_topdown:
            self.td_down = nn.Linear(hidden_size, rank, bias=False)
            self.td_up = nn.Linear(rank, hidden_size, bias=False)
            nn.init.normal_(self.td_down.weight, std=1.0 / math.sqrt(hidden_size))
            nn.init.zeros_(self.td_up.weight)  # Born-zero: Step 0 == C1 exact!
        else:
            self.td_down = None
            self.td_up = None

    def make_write_emb(
        self,
        batch_size: int,
        dtype: torch.dtype,
        h_top_end: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = self.e_write.to(dtype=dtype).view(1, 1, self.hidden_size).expand(batch_size, 1, self.hidden_size)
        if self.use_topdown and h_top_end is not None:
            # Compute top-down residual in fp32 for stability then cast
            h_f = h_top_end.float()
            delta = self.td_up(F.silu(self.td_down(h_f))).to(dtype=dtype)
            return base + delta
        return base


# ---------------------------------------------------------------------------
# Native Per-Layer Qwen3 Forward (Exact Compact Ordered RoPE, Zero Gates)
# ---------------------------------------------------------------------------

def native_qwen3_forward(
    model: nn.Module,
    x_in: torch.Tensor,                      # [B, T_new, D]
    store_K: Optional[torch.Tensor],         # [L, B, n_kv, M, hd] pre-RoPE k_norm output
    store_V: Optional[torch.Tensor],         # [L, B, n_kv, M, hd]
    *,
    new_pos_start: int = 0,
    depth_keep_mask: Optional[Tuple[int, int]] = None,
    store_bias_cols: Optional[Sequence[int]] = None,
    store_bias_val: float = 0.0,
    return_all_hiddens: bool = False,
):
    """
    Run x_in through all L layers of Qwen3 attending natively to (store_K, store_V)
    at compact positions 0..M-1 + causal x_in at new_pos_start..new_pos_start+T_new-1.
    Returns (h_norm, K_out, V_out, [optional all_hiddens list of L tensors [B, T_new, D]]).
    """
    inner = model.model
    layers = inner.layers
    L = len(layers)
    B, T_new, D = x_in.shape
    dev = x_in.device
    cfg = model.config
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    n_rep = n_q // n_kv
    hd = int(getattr(cfg, "head_dim", D // n_q))

    M = int(store_K.shape[3]) if (store_K is not None and store_K.shape[3] > 0) else 0

    pos_new = torch.arange(new_pos_start, new_pos_start + T_new, device=dev, dtype=torch.long).unsqueeze(0)
    cos_new, sin_new = inner.rotary_emb(x_in, pos_new)

    cos_st = sin_st = None
    if M > 0:
        pos_st = torch.arange(0, M, device=dev, dtype=torch.long).unsqueeze(0)
        cos_st, sin_st = inner.rotary_emb(x_in, pos_st)

    # Build additive float mask if store_bias_cols is used, else bool mask (fast SDPA!)
    use_float_mask = (store_bias_cols is not None and len(store_bias_cols) > 0 and M > 0)
    base_mask = None
    use_is_causal = False
    if M == 0:
        use_is_causal = (T_new > 1)
    elif use_float_mask:
        neg_inf = float("-inf")
        fm = torch.zeros((1, 1, T_new, M + T_new), device=dev, dtype=x_in.dtype)
        fm[:, :, :, torch.tensor(list(store_bias_cols), device=dev, dtype=torch.long)] = float(store_bias_val)
        causal_tri = torch.triu(torch.full((T_new, T_new), neg_inf, device=dev, dtype=x_in.dtype), diagonal=1)
        fm[:, :, :, M:] = causal_tri
        base_mask = fm
    elif T_new > 1:
        m_st = torch.ones((T_new, M), dtype=torch.bool, device=dev)
        m_loc = torch.tril(torch.ones((T_new, T_new), dtype=torch.bool, device=dev))
        base_mask = torch.cat([m_st, m_loc], dim=1).view(1, 1, T_new, M + T_new)

    masked_no_mem = None
    if depth_keep_mask is not None and M > 1:
        m_st = torch.zeros((T_new, M), dtype=torch.bool, device=dev)
        m_st[:, 0] = True  # always keep BOS sink
        m_loc = torch.tril(torch.ones((T_new, T_new), dtype=torch.bool, device=dev))
        masked_no_mem = torch.cat([m_st, m_loc], dim=1).view(1, 1, T_new, M + T_new)

    x = x_in
    k_out_list = []
    v_out_list = []
    all_hiddens = [] if return_all_hiddens else None

    for l_idx in range(L):
        lay = layers[l_idx]
        a = lay.self_attn
        h = lay.input_layernorm(x)
        q_nope = a.q_norm(a.q_proj(h).view(B, T_new, n_q, hd)).transpose(1, 2)
        k_pre = a.k_norm(a.k_proj(h).view(B, T_new, n_kv, hd)).transpose(1, 2)
        v_new = a.v_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)

        q_rot, k_rot = apply_rotary_pos_emb(q_nope, k_pre, cos_new, sin_new)

        layer_hide_mem = (
            depth_keep_mask is not None
            and M > 1
            and not (depth_keep_mask[0] <= l_idx < depth_keep_mask[1])
        )

        if M == 0:
            o = F.scaled_dot_product_attention(
                q_rot,
                repeat_kv(k_rot, n_rep),
                repeat_kv(v_new, n_rep),
                attn_mask=None,
                dropout_p=0.0,
                is_causal=use_is_causal,
                scale=float(a.scaling),
            )
        else:
            k_st_rot = (store_K[l_idx] * cos_st.unsqueeze(1)) + (
                torch.cat([-store_K[l_idx][..., hd // 2:], store_K[l_idx][..., :hd // 2]], dim=-1) * sin_st.unsqueeze(1)
            )
            k_cat = torch.cat([k_st_rot, k_rot], dim=2)
            v_cat = torch.cat([store_V[l_idx], v_new], dim=2)
            amask = masked_no_mem if layer_hide_mem else base_mask
            o = F.scaled_dot_product_attention(
                q_rot,
                repeat_kv(k_cat, n_rep),
                repeat_kv(v_cat, n_rep),
                attn_mask=amask,
                dropout_p=0.0,
                is_causal=False,
                scale=float(a.scaling),
            )

        o = o.transpose(1, 2).contiguous().view(B, T_new, n_q * hd)
        x = x + a.o_proj(o)
        x = x + lay.mlp(lay.post_attention_layernorm(x))
        k_out_list.append(k_pre)
        v_out_list.append(v_new)
        if return_all_hiddens:
            all_hiddens.append(x)

    h_norm = inner.norm(x)
    K_out = torch.stack(k_out_list, dim=0)
    V_out = torch.stack(v_out_list, dim=0)
    if return_all_hiddens:
        return h_norm, K_out, V_out, all_hiddens
    return h_norm, K_out, V_out


# ---------------------------------------------------------------------------
# Streaming Chunk Forward (C1 fused vs C2 top-down 2-step) with Checkpointing
# ---------------------------------------------------------------------------

def stream_sequence_forward(
    model: nn.Module,
    write_params: ConcentrationWriteParams,
    seq_ids: torch.Tensor,     # [B, T] (without BOS)
    bos_id: int,
    chunk_size: int = 16,
    use_ckpt: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Stream seq_ids in chunks of chunk_size:
      - Start with BOS moment at store pos 0.
      - For each chunk c:
          * Predict logits for chunk tokens seeing [BOS, M_0..M_{c-1}, chunk_c[:j]]
          * Write 1 concentrated moment M_c (C1: fused e_write; C2: e_write + W_td(h_top_end))
          * Drop raw chunk_c and append M_c to store!
    Returns (all_logits [B, T, V], final_store_K, final_store_V), where all_logits[:, t]
    is the logit produced AFTER seeing seq_ids[:, t] (aligned to predict seq_ids[:, t+1]).
    """
    B, T = seq_ids.shape
    dev = seq_ids.device
    emb_fn = model.model.embed_tokens

    bos_t = torch.full((B, 1), bos_id, device=dev, dtype=torch.long)
    bos_x = emb_fn(bos_t)
    _, store_K, store_V = native_qwen3_forward(model, bos_x, None, None, new_pos_start=0)

    chunk_logits_list = []
    n_chunks = T // chunk_size
    assert T % chunk_size == 0

    for c_idx in range(n_chunks):
        toks_c = seq_ids[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
        x_c = emb_fn(toks_c)
        M = int(store_K.shape[3])

        if not write_params.use_topdown:
            # C1: fused [chunk_c, e_write] in one exact causal pass
            w_emb = write_params.make_write_emb(B, x_c.dtype, h_top_end=None)
            x_cat = torch.cat([x_c, w_emb], dim=1)  # [B, C+1, D]

            def _step_c1(xc, sk, sv, m_pos=M):
                hn, ko, vo = native_qwen3_forward(model, xc, sk, sv, new_pos_start=m_pos)
                return hn[:, :-1, :], ko[:, :, :, -1:, :], vo[:, :, :, -1:, :]

            if use_ckpt and torch.is_grad_enabled():
                hn_c, kw, vw = grad_checkpoint(_step_c1, x_cat, store_K, store_V, use_reentrant=False)
            else:
                hn_c, kw, vw = _step_c1(x_cat, store_K, store_V)
        else:
            # C2: Step 1 encode chunk_c -> h_top_end; Step 2 write x_write = e_write + W_td(h_top_end)
            def _step_c2(xc, sk, sv, ew, td_dw, td_uw, m_pos=M, c_len=chunk_size):
                hn_c, kc, vc = native_qwen3_forward(model, xc, sk, sv, new_pos_start=m_pos)
                h_top = hn_c[:, -1:, :].float()
                delta = F.linear(F.silu(F.linear(h_top, td_dw)), td_uw).to(dtype=xc.dtype)
                x_w = ew.to(dtype=xc.dtype).view(1, 1, -1).expand(xc.shape[0], 1, -1) + delta
                sk_all = torch.cat([sk, kc], dim=3)
                sv_all = torch.cat([sv, vc], dim=3)
                _, kw, vw = native_qwen3_forward(model, x_w, sk_all, sv_all, new_pos_start=m_pos + c_len)
                return hn_c, kw, vw

            if use_ckpt and torch.is_grad_enabled():
                hn_c, kw, vw = grad_checkpoint(
                    _step_c2,
                    x_c, store_K, store_V,
                    write_params.e_write, write_params.td_down.weight, write_params.td_up.weight,
                    use_reentrant=False,
                )
            else:
                hn_c, kw, vw = _step_c2(
                    x_c, store_K, store_V,
                    write_params.e_write, write_params.td_down.weight, write_params.td_up.weight,
                )

        logits_c = model.lm_head(hn_c)  # [B, C, V]
        chunk_logits_list.append(logits_c)
        store_K = torch.cat([store_K, kw], dim=3)
        store_V = torch.cat([store_V, vw], dim=3)

    return torch.cat(chunk_logits_list, dim=1), store_K, store_V


# ---------------------------------------------------------------------------
# Teacher Matter-Weighted Distillation Loss (One Lesson, Pure MiniPile)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_teacher_targets(
    teacher: nn.Module,
    seq_ids: torch.Tensor,  # [B, T]
    bos_id: int,
    chunk_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute frozen teacher full-context log-probs, local-chunk log-probs, and
    w_matter(t) = KL(p_full(t) || p_local(t)) on positions t = 0..T-2 (predicting seq_ids[:, t+1]).
    """
    B, T = seq_ids.shape
    dev = seq_ids.device
    bos_t = torch.full((B, 1), bos_id, device=dev, dtype=torch.long)

    # Full-context teacher
    full_in = torch.cat([bos_t, seq_ids], dim=1)  # [B, T+1]
    full_logits = teacher(input_ids=full_in, use_cache=False).logits[:, 1:-1, :].float()  # [B, T-1, V]
    log_p_full = F.log_softmax(full_logits, dim=-1)
    p_full = log_p_full.exp()

    # Local-only teacher: each chunk sees ONLY [BOS, chunk_c]
    n_chunks = T // chunk_size
    chunks = seq_ids.view(B * n_chunks, chunk_size)
    loc_in = torch.cat([torch.full((B * n_chunks, 1), bos_id, device=dev, dtype=torch.long), chunks], dim=1)
    loc_logits = teacher(input_ids=loc_in, use_cache=False).logits[:, 1:, :].float()  # [B*n_chunks, C, V]
    loc_logits = loc_logits.reshape(B, T, -1)[:, :-1, :]  # [B, T-1, V]
    log_p_local = F.log_softmax(loc_logits, dim=-1)

    kl_fl = (p_full * (log_p_full - log_p_local)).sum(dim=-1).clamp_min(0.0)  # [B, T-1]
    return log_p_full, p_full, kl_fl


# ---------------------------------------------------------------------------
# Blocking C0 Verification Checks
# ---------------------------------------------------------------------------

def run_s1b_c0_checks(model: nn.Module, tokenizer, device: torch.device) -> Dict[str, object]:
    model.eval()
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)
    sample_ids = tokenizer.encode("Elena studied the brass compass in silence. She placed it in the drawer.", add_special_tokens=False)
    full_ids = [bos_id] + sample_ids
    ids_t = torch.tensor([full_ids], device=device, dtype=torch.long)

    # 1. Stock parity (fp32)
    with torch.no_grad():
        ref_logits = model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
        x = model.model.embed_tokens(ids_t)
        hn, _, _ = native_qwen3_forward(model, x, None, None, new_pos_start=0)
        nat_logits = model.lm_head(hn)[0, -1].float()
        stock_parity_err = float((ref_logits - nat_logits).abs().max().item())

    # 2. C2 born-zero == C1 parity & no write leak into chunk tokens
    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    init_w = model.model.embed_tokens.weight[nl_id].detach().clone()
    D = model.config.hidden_size
    c1 = ConcentrationWriteParams(D, init_w, use_topdown=False).to(device)
    c2 = ConcentrationWriteParams(D, init_w, use_topdown=True, rank=16).to(device)

    seq_32 = torch.tensor([sample_ids[:32] if len(sample_ids) >= 32 else (sample_ids * 4)[:32]], device=device, dtype=torch.long)
    with torch.no_grad():
        lg_c1, k_c1, v_c1 = stream_sequence_forward(model, c1, seq_32, bos_id, chunk_size=16, use_ckpt=False)
        lg_c2, k_c2, v_c2 = stream_sequence_forward(model, c2, seq_32, bos_id, chunk_size=16, use_ckpt=False)
        c2_born_zero_err = float(
            max(
                (lg_c1 - lg_c2).abs().max().item(),
                (k_c1 - k_c2).abs().max().item(),
                (v_c1 - v_c2).abs().max().item(),
            )
        )
        # Perturb e_write -> chunk 0 logits (indices 0..15) MUST change by 0.0!
        c1_pert = copy.deepcopy(c1)
        c1_pert.e_write.data += 10.0
        lg_pert, _, _ = stream_sequence_forward(model, c1_pert, seq_32, bos_id, chunk_size=16, use_ckpt=False)
        no_write_leak_err = float((lg_c1[:, :16, :] - lg_pert[:, :16, :]).abs().max().item())

    # 3. End-to-end gradient flow from final chunk into chunk-0 e_write & C2 W_up
    for p in model.parameters():
        p.requires_grad_(False)
    for p in c2.parameters():
        p.requires_grad_(True)
    lg_grad, _, _ = stream_sequence_forward(model, c2, seq_32, bos_id, chunk_size=16, use_ckpt=True)
    loss_test = lg_grad[:, 16:, :].pow(2).mean()
    loss_test.backward()
    grad_ew = float(c2.e_write.grad.norm().item()) if c2.e_write.grad is not None else 0.0
    grad_wup = float(c2.td_up.weight.grad.norm().item()) if c2.td_up.weight.grad is not None else 0.0
    c2.zero_grad()

    # 4. Eval zero-leak check (corrupting M_1 when querying ONLY [BOS, M_2] gives 0.0 diff)
    with torch.no_grad():
        # k_c1 has [BOS, M_1, M_2] (len 3); slice [BOS, M_2] vs corrupting M_1 before slicing
        q_x = model.model.embed_tokens(seq_32[:, :4])
        sk_m2 = torch.cat([k_c1[:, :, :, :1, :], k_c1[:, :, :, 2:3, :]], dim=3)
        sv_m2 = torch.cat([v_c1[:, :, :, :1, :], v_c1[:, :, :, 2:3, :]], dim=3)
        hn_a, _, _ = native_qwen3_forward(model, q_x, sk_m2, sv_m2, new_pos_start=2)
        # Mask M_1 via bias=-inf instead of slicing and corrupt M_1 with +/-50
        k_cor = k_c1.clone()
        v_cor = v_c1.clone()
        k_cor[:, :, :, 1:2, :] = 50.0
        v_cor[:, :, :, 1:2, :] = -50.0
        # Verify bias=-inf mask gives exact 0.0 leak from corrupted col 1
        hn_b1, _, _ = native_qwen3_forward(model, q_x, k_c1, v_c1, new_pos_start=3, store_bias_cols=[1], store_bias_val=float("-inf"))
        hn_b2, _, _ = native_qwen3_forward(model, q_x, k_cor, v_cor, new_pos_start=3, store_bias_cols=[1], store_bias_val=float("-inf"))
        eval_zero_leak_err = float((hn_b1 - hn_b2).abs().max().item())

    passed = (
        stock_parity_err < 1e-4
        and c2_born_zero_err < 1e-4
        and no_write_leak_err == 0.0
        and grad_ew > 0.0
        and grad_wup > 0.0
        and eval_zero_leak_err == 0.0
    )
    return {
        "passed": passed,
        "stock_parity_err": stock_parity_err,
        "c2_born_zero_err": c2_born_zero_err,
        "no_write_leak_err": no_write_leak_err,
        "grad_ew": grad_ew,
        "grad_wup": grad_wup,
        "eval_zero_leak_err": eval_zero_leak_err,
    }


# ---------------------------------------------------------------------------
# Training Loop (Pure MiniPile, One Lesson Distillation)
# ---------------------------------------------------------------------------

def train_arm(
    arm_name: str,
    use_topdown: bool,
    train_stream: List[int],
    teacher: nn.Module,
    tokenizer,
    device: torch.device,
    *,
    steps: int = 400,
    batch_size: int = 4,
    seq_len: int = 256,
    chunk_size: int = 16,
    lr_cortex: float = 2e-5,
    lr_act: float = 2e-3,
    seed: int = 20261227,
) -> Tuple[nn.Module, ConcentrationWriteParams, Dict[str, object]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B-Base",
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)

    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    init_w = model.model.embed_tokens.weight[nl_id].detach().float().clone()
    write_params = ConcentrationWriteParams(
        model.config.hidden_size, init_w, use_topdown=use_topdown, rank=16
    ).to(device)

    opt = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": lr_cortex, "weight_decay": 0.01},
            {"params": list(write_params.parameters()), "lr": lr_act, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    def lr_mult(step: int) -> float:
        warmup = 25
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    max_start = len(train_stream) - seq_len - 2
    history = []

    print(f"\n--- Training {arm_name} (use_topdown={use_topdown}, steps={steps}, B={batch_size}, T={seq_len}, C={chunk_size}) ---", flush=True)
    for step in range(steps):
        mult = lr_mult(step)
        opt.param_groups[0]["lr"] = lr_cortex * mult
        opt.param_groups[1]["lr"] = lr_act * mult

        starts = [rng.randint(0, max_start) for _ in range(batch_size)]
        batch_ids = torch.tensor(
            [train_stream[s:s + seq_len] for s in starts],
            device=device,
            dtype=torch.long,
        )

        log_p_full, p_full, kl_fl = compute_teacher_targets(teacher, batch_ids, bos_id, chunk_size=chunk_size)
        # Matter weight (0.15 floor + 0.85 normalized KL(p_full || p_local))
        w_m = 0.15 + 0.85 * (kl_fl / (kl_fl.mean(dim=-1, keepdim=True) + 1e-6))

        opt.zero_grad(set_to_none=True)
        logits_st, _, _ = stream_sequence_forward(
            model, write_params, batch_ids, bos_id, chunk_size=chunk_size, use_ckpt=True
        )
        log_p_st = F.log_softmax(logits_st[:, :-1, :].float(), dim=-1)
        kl_fs = (p_full * (log_p_full - log_p_st)).sum(dim=-1)  # [B, T-1]
        loss = (w_m * kl_fs).mean()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(write_params.parameters()), 1.0)
        opt.step()

        if step in (0, 49, 99, 199, 299, steps - 1):
            with torch.no_grad():
                mask_after_c0 = torch.zeros_like(kl_fl)
                mask_after_c0[:, chunk_size - 1:] = 1.0
                kl_s_num = (kl_fl * kl_fs * mask_after_c0).sum().item()
                kl_l_den = (kl_fl * kl_fl * mask_after_c0).sum().item()
                r_batch = 1.0 - (kl_s_num / max(kl_l_den, 1e-8))
                td_norm = float(write_params.td_up.weight.norm().item()) if use_topdown else 0.0
            rec = {
                "step": step + 1,
                "loss": round(float(loss.item()), 4),
                "r_matter_batch": round(r_batch, 4),
                "td_up_norm": round(td_norm, 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  step {step+1:3d}/{steps} | loss={rec['loss']:.4f} | r_batch={rec['r_matter_batch']:+.3f} "
                f"| td_norm={rec['td_up_norm']:.4f} | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    del opt
    gc.collect()
    torch.cuda.empty_cache()

    # Convert to pure fp32 eval mode for zero-drift evaluation
    model.eval().float()
    for p in model.parameters():
        p.requires_grad_(False)
    write_params.eval()

    return model, write_params, {"elapsed_sec": round(time.time() - t0, 2), "history": history}


# ---------------------------------------------------------------------------
# Zero-Shot Evaluation Suite (MiniPile + Twin-World + Tug-of-War + Geometry)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_minipile_guard(
    model: nn.Module,
    write_params: ConcentrationWriteParams,
    teacher_fp32: nn.Module,
    mp_guard_docs: List,
    bos_id: int,
    device: torch.device,
    chunk_size: int = 16,
    n_docs: int = 32,
    doc_len: int = 256,
) -> Dict[str, float]:
    kl_fs_all, kl_fl_all = [], []
    open_nll_arm, open_nll_ref = [], []

    for doc in mp_guard_docs[:n_docs]:
        flat = [t for seg in doc for t in seg] if isinstance(doc[0], list) else list(doc)
        seq = torch.tensor([flat[:doc_len]], device=device, dtype=torch.long)

        # Open-context fluency guard (full KV)
        full_in = torch.cat([torch.tensor([[bos_id]], device=device), seq], dim=1)
        lg_arm_open = model(input_ids=full_in, use_cache=False).logits[:, :-1, :].float()
        lg_ref_open = teacher_fp32(input_ids=full_in, use_cache=False).logits[:, :-1, :].float()
        open_nll_arm.append(float(F.cross_entropy(lg_arm_open.reshape(-1, lg_arm_open.size(-1)), seq.reshape(-1)).item()))
        open_nll_ref.append(float(F.cross_entropy(lg_ref_open.reshape(-1, lg_ref_open.size(-1)), seq.reshape(-1)).item()))

        # 16:1 compressed R_matter
        log_p_full, p_full, kl_fl = compute_teacher_targets(teacher_fp32, seq, bos_id, chunk_size=chunk_size)
        lg_st, _, _ = stream_sequence_forward(model, write_params, seq, bos_id, chunk_size=chunk_size, use_ckpt=False)
        log_p_st = F.log_softmax(lg_st[:, :-1, :].float(), dim=-1)
        kl_fs = (p_full * (log_p_full - log_p_st)).sum(dim=-1).clamp_min(0.0)

        # Evaluate strictly past chunk 0 (positions chunk_size-1 .. end)
        kl_fs_all.append(kl_fs[0, chunk_size - 1:].cpu().numpy())
        kl_fl_all.append(kl_fl[0, chunk_size - 1:].cpu().numpy())

    kfs = np.concatenate(kl_fs_all)
    kfl = np.concatenate(kl_fl_all)
    r_matter = float(1.0 - (np.sum(kfl * kfs) / max(np.sum(kfl * kfl), 1e-12)))
    thr = float(np.quantile(kfl, 0.90))
    t10 = kfl >= thr
    r_t10 = float(1.0 - (np.sum(kfl[t10] * kfs[t10]) / max(np.sum(kfl[t10] * kfl[t10]), 1e-12)))
    open_delta = float(np.mean(open_nll_arm) - np.mean(open_nll_ref))
    return {
        "n_docs": n_docs,
        "r_matter_16to1": r_matter,
        "r_t10_16to1": r_t10,
        "open_nll_arm": float(np.mean(open_nll_arm)),
        "open_nll_ref": float(np.mean(open_nll_ref)),
        "open_delta": open_delta,
    }


@torch.no_grad()
def write_one_moment(
    model: nn.Module,
    write_params: ConcentrationWriteParams,
    x_clause: torch.Tensor,            # [1, C, D]
    store_K: torch.Tensor,             # [L, 1, n_kv, M, hd]
    store_V: torch.Tensor,             # [L, 1, n_kv, M, hd]
    return_all_hiddens: bool = False,
):
    """Encode clause seeing store, then write 1 concentrated moment M_new using C1 or C2."""
    M = int(store_K.shape[3])
    C = int(x_clause.shape[1])
    if not write_params.use_topdown:
        w_emb = write_params.make_write_emb(1, x_clause.dtype, h_top_end=None)
        x_cat = torch.cat([x_clause, w_emb], dim=1)
        out = native_qwen3_forward(model, x_cat, store_K, store_V, new_pos_start=M, return_all_hiddens=return_all_hiddens)
        if return_all_hiddens:
            _, ko, vo, ah = out
            h_m = [h[0, -1, :].detach() for h in ah]
            return ko[:, :, :, -1:, :], vo[:, :, :, -1:, :], h_m
        _, ko, vo = out
        return ko[:, :, :, -1:, :], vo[:, :, :, -1:, :], None
    else:
        hn_c, kc, vc = native_qwen3_forward(model, x_clause, store_K, store_V, new_pos_start=M)
        x_w = write_params.make_write_emb(1, x_clause.dtype, h_top_end=hn_c[:, -1:, :])
        sk_all = torch.cat([store_K, kc], dim=3)
        sv_all = torch.cat([store_V, vc], dim=3)
        out = native_qwen3_forward(model, x_w, sk_all, sv_all, new_pos_start=M + C, return_all_hiddens=return_all_hiddens)
        if return_all_hiddens:
            _, kw, vw, ah = out
            h_m = [h[0, -1, :].detach() for h in ah]
            return kw, vw, h_m
        _, kw, vw = out
        return kw, vw, None


@torch.no_grad()
def eval_twin_world_arm(
    model: nn.Module,
    write_params: ConcentrationWriteParams,
    pairs: List[TwinWorldPair],
    device: torch.device,
    run_sweep: bool = True,
) -> Dict[str, object]:
    """
    Zero-shot evaluation of an arm on Twin-World pairs:
      - full          : normal open-KV [BOS, S1, S2]
      - 1mom_walled   : S1 -> M1 (drop S1); [BOS, M1] + S2 -> M2 (drop M1 & S2); Q sees ONLY [BOS, M2]!
      - 1mom_low/up   : same 1mom_walled restricted to layers 0..13 vs 14..27
      - 2mom_walled   : Q sees [BOS, M1, M2] (zero raw S1 or S2)
      - 1mom_direct   : [BOS, S1, S2] -> 1 moment M12 (drop raw S1+S2); Q sees ONLY [BOS, M12]
      - De-confounded Tug-of-War: [BOS, raw S1_A, M2(World A)] vs [BOS, raw S1_A, M2(World B)] across delta_b
      - Geometry microscope (SNR_lo/hi, adjCos, globCos, PR) on M2 across all 28 layers!
    """
    L = len(model.model.layers)
    mid = L // 2
    emb = model.model.embed_tokens

    metrics = {k: [] for k in ["full", "1mom_walled", "1mom_low", "1mom_up", "2mom_walled", "1mom_direct", "tug_same0", "tug_opp0"]}
    world_acc = {k: [] for k in ["full", "1mom_walled", "2mom_walled", "1mom_direct"]}
    sweep_same = {b: [] for b in BIAS_GRID}
    sweep_opp = {b: [] for b in BIAS_GRID}
    geom_m2_a, geom_m2_b = [], []

    for pair in pairs:
        bos_t = torch.tensor([pair.bos_ids], device=device, dtype=torch.long)
        s1a_t = torch.tensor([pair.s1_a_ids], device=device, dtype=torch.long)
        s2a_t = torch.tensor([pair.s2_a_ids], device=device, dtype=torch.long)
        s1b_t = torch.tensor([pair.s1_b_ids], device=device, dtype=torch.long)
        s2b_t = torch.tensor([pair.s2_b_ids], device=device, dtype=torch.long)
        q_t = torch.tensor([pair.q_ids], device=device, dtype=torch.long)

        x_bos = emb(bos_t)
        x_q = emb(q_t)
        _, k_bos, v_bos = native_qwen3_forward(model, x_bos, None, None, new_pos_start=0)

        # Encode full contexts (for full ceiling + raw S1 KV for Tug-of-War)
        x_s1a, x_s2a = emb(s1a_t), emb(s2a_t)
        x_s1b, x_s2b = emb(s1b_t), emb(s2b_t)
        _, k_s1a, v_s1a = native_qwen3_forward(model, x_s1a, k_bos, v_bos, new_pos_start=1)
        _, k_s1b, v_s1b = native_qwen3_forward(model, x_s1b, k_bos, v_bos, new_pos_start=1)
        k_bos_s1a = torch.cat([k_bos, k_s1a], dim=3)
        v_bos_s1a = torch.cat([v_bos, v_s1a], dim=3)
        k_bos_s1b = torch.cat([k_bos, k_s1b], dim=3)
        v_bos_s1b = torch.cat([v_bos, v_s1b], dim=3)

        _, k_s2a_full, v_s2a_full = native_qwen3_forward(model, x_s2a, k_bos_s1a, v_bos_s1a, new_pos_start=int(k_bos_s1a.shape[3]))
        _, k_s2b_full, v_s2b_full = native_qwen3_forward(model, x_s2b, k_bos_s1b, v_bos_s1b, new_pos_start=int(k_bos_s1b.shape[3]))
        k_full_a = torch.cat([k_bos_s1a, k_s2a_full], dim=3)
        v_full_a = torch.cat([v_bos_s1a, v_s2a_full], dim=3)
        k_full_b = torch.cat([k_bos_s1b, k_s2b_full], dim=3)
        v_full_b = torch.cat([v_bos_s1b, v_s2b_full], dim=3)

        # Walled pipeline: S1 -> M1 (drop S1); [BOS, M1] + S2 -> M2 (drop M1 & S2)
        km1_a, vm1_a, _ = write_one_moment(model, write_params, x_s1a, k_bos, v_bos)
        km1_b, vm1_b, _ = write_one_moment(model, write_params, x_s1b, k_bos, v_bos)

        km2_a, vm2_a, hm2_a = write_one_moment(
            model, write_params, x_s2a, torch.cat([k_bos, km1_a], dim=3), torch.cat([v_bos, vm1_a], dim=3), return_all_hiddens=True
        )
        km2_b, vm2_b, hm2_b = write_one_moment(
            model, write_params, x_s2b, torch.cat([k_bos, km1_b], dim=3), torch.cat([v_bos, vm1_b], dim=3), return_all_hiddens=True
        )
        geom_m2_a.append(hm2_a)
        geom_m2_b.append(hm2_b)

        # Direct 1-moment after [BOS, S1, S2]
        km12_a, vm12_a, _ = write_one_moment(model, write_params, torch.cat([x_s1a, x_s2a], dim=1), k_bos, v_bos)
        km12_b, vm12_b, _ = write_one_moment(model, write_params, torch.cat([x_s1b, x_s2b], dim=1), k_bos, v_bos)

        def q_margin(sk, sv, tid, fid, depth_mask=None, bias_cols=None, bias_val=0.0) -> float:
            M = int(sk.shape[3])
            hn, _, _ = native_qwen3_forward(
                model, x_q, sk, sv, new_pos_start=M,
                depth_keep_mask=depth_mask, store_bias_cols=bias_cols, store_bias_val=bias_val
            )
            lg = model.lm_head(hn)[0, -1].float()
            return float(lg[tid].item() - lg[fid].item())

        pw = {k: [] for k in metrics}
        pw_s = {b: [] for b in BIAS_GRID}
        pw_o = {b: [] for b in BIAS_GRID}

        s1_cols = list(range(1, int(k_bos_s1a.shape[3])))

        worlds = [
            (k_full_a, v_full_a, k_bos_s1a, v_bos_s1a, km1_a, vm1_a, km2_a, vm2_a, km2_b, vm2_b, km12_a, vm12_a, pair.tok_a_id, pair.tok_b_id),
            (k_full_b, v_full_b, k_bos_s1b, v_bos_s1b, km1_b, vm1_b, km2_b, vm2_b, km2_a, vm2_a, km12_b, vm12_b, pair.tok_b_id, pair.tok_a_id),
        ]
        for kf, vf, ks1, vs1, km1, vm1, km2, vm2, km2_o, vm2_o, km12, vm12, tid, fid in worlds:
            v_full = q_margin(kf, vf, tid, fid)
            sk_1m = torch.cat([k_bos, km2], dim=3)
            sv_1m = torch.cat([v_bos, vm2], dim=3)
            v_1m = q_margin(sk_1m, sv_1m, tid, fid)
            v_lo = q_margin(sk_1m, sv_1m, tid, fid, depth_mask=(0, mid))
            v_hi = q_margin(sk_1m, sv_1m, tid, fid, depth_mask=(mid, L))
            v_2m = q_margin(torch.cat([k_bos, km1, km2], dim=3), torch.cat([v_bos, vm1, vm2], dim=3), tid, fid)
            v_1d = q_margin(torch.cat([k_bos, km12], dim=3), torch.cat([v_bos, vm12], dim=3), tid, fid)

            # De-confounded Tug-of-War: [BOS, raw S1_self, M2_self] vs [BOS, raw S1_self, M2_other]
            sk_same = torch.cat([ks1, km2], dim=3)
            sv_same = torch.cat([vs1, vm2], dim=3)
            sk_opp = torch.cat([ks1, km2_o], dim=3)
            sv_opp = torch.cat([vs1, vm2_o], dim=3)
            v_ts0 = q_margin(sk_same, sv_same, tid, fid)
            v_to0 = q_margin(sk_opp, sv_opp, tid, fid)

            pw["full"].append(v_full)
            pw["1mom_walled"].append(v_1m)
            pw["1mom_low"].append(v_lo)
            pw["1mom_up"].append(v_hi)
            pw["2mom_walled"].append(v_2m)
            pw["1mom_direct"].append(v_1d)
            pw["tug_same0"].append(v_ts0)
            pw["tug_opp0"].append(v_to0)

            world_acc["full"].append(1.0 if v_full > 0.0 else 0.0)
            world_acc["1mom_walled"].append(1.0 if v_1m > 0.0 else 0.0)
            world_acc["2mom_walled"].append(1.0 if v_2m > 0.0 else 0.0)
            world_acc["1mom_direct"].append(1.0 if v_1d > 0.0 else 0.0)

            if run_sweep:
                for db in BIAS_GRID:
                    if db == 0.0:
                        pw_s[db].append(v_ts0)
                        pw_o[db].append(v_to0)
                    else:
                        pw_s[db].append(q_margin(sk_same, sv_same, tid, fid, bias_cols=s1_cols, bias_val=-db))
                        pw_o[db].append(q_margin(sk_opp, sv_opp, tid, fid, bias_cols=s1_cols, bias_val=-db))

        for k in metrics:
            metrics[k].append(0.5 * (pw[k][0] + pw[k][1]))
        if run_sweep:
            for db in BIAS_GRID:
                sweep_same[db].append(0.5 * (pw_s[db][0] + pw_s[db][1]))
                sweep_opp[db].append(0.5 * (pw_o[db][0] + pw_o[db][1]))

    zeros = [0.0] * len(pairs)
    same0_m = float(np.mean(metrics["tug_same0"]))
    opp0_m = float(np.mean(metrics["tug_opp0"]))
    cdr_causal_0 = (same0_m - opp0_m) / (2.0 * same0_m) if abs(same0_m) > 1e-6 else float("nan")

    # Criticality curve (de-confounded CDR_causal(db) = (same(db) - opp(db)) / (2 * same(0)))
    sweep_curve = None
    db50 = None
    max_slope = 0.0
    if run_sweep:
        sweep_curve = []
        for db in BIAS_GRID:
            ms = float(np.mean(sweep_same[db]))
            mo = float(np.mean(sweep_opp[db]))
            # Instantaneous de-confounded causal dominance:
            # At db=0: (same0 - opp0)/(2*same0). At db->inf: same=m_1mom, opp=-m_1mom -> (2*m_1mom)/(2*same0) = CCR_1mom!
            # Also track flip-normalized dominance: (ms - mo) / (2 * max(ms, 1e-6)) -> 1.0 when opp == -same!
            cdr_abs = (ms - mo) / (2.0 * same0_m) if abs(same0_m) > 1e-6 else float("nan")
            cdr_rel = (ms - mo) / (2.0 * ms) if abs(ms) > 1e-6 else float("nan")
            sweep_curve.append({
                "delta_b": db,
                "tug_same": round(ms, 4),
                "tug_opp": round(mo, 4),
                "cdr_causal_abs": round(cdr_abs, 4),
                "cdr_causal_rel": round(cdr_rel, 4),
            })
        for i in range(len(sweep_curve) - 1):
            c0, c1 = sweep_curve[i]["cdr_causal_rel"], sweep_curve[i + 1]["cdr_causal_rel"]
            b0, b1 = sweep_curve[i]["delta_b"], sweep_curve[i + 1]["delta_b"]
            sl = (c1 - c0) / (b1 - b0)
            if sl > max_slope:
                max_slope = sl
            if db50 is None and c0 <= 0.5 <= c1 and (c1 - c0) > 1e-6:
                db50 = b0 + (0.5 - c0) * (b1 - b0) / (c1 - c0)
        if db50 is None and sweep_curve[0]["cdr_causal_rel"] >= 0.5:
            db50 = 0.0

    geom = compute_geometry_metrics(geom_m2_a, geom_m2_b, L)
    raw_geom = geom.pop("raw")

    sum_m = {k: summarize(v) for k, v in metrics.items()}
    sup_half = sum_m["1mom_walled"]["mean"] / (sum_m["1mom_low"]["mean"] + sum_m["1mom_up"]["mean"]) if abs(sum_m["1mom_low"]["mean"] + sum_m["1mom_up"]["mean"]) > 1e-3 else float("nan")

    return {
        "n_pairs": len(pairs),
        "margins": sum_m,
        "world_acc": {k: float(np.mean(v)) for k, v in world_acc.items()},
        "ccr": {
            "1mom_walled": compute_ccr(metrics["1mom_walled"], metrics["full"], zeros),
            "2mom_walled": compute_ccr(metrics["2mom_walled"], metrics["full"], zeros),
            "1mom_direct": compute_ccr(metrics["1mom_direct"], metrics["full"], zeros),
        },
        "super_additivity_half": sup_half,
        "tug_causal": {
            "same0_mean": same0_m,
            "opp0_mean": opp0_m,
            "cdr_causal_0": cdr_causal_0,
            "same_minus_opp_0": paired_diff(metrics["tug_same0"], metrics["tug_opp0"]),
            "delta_b_50_rel": db50,
            "max_slope_rel": max_slope,
            "curve": sweep_curve,
        },
        "geometry_m2": geom,
        "raw_pair": {
            "1mom_walled": metrics["1mom_walled"],
            "2mom_walled": metrics["2mom_walled"],
            "1mom_direct": metrics["1mom_direct"],
            "tug_diff0": [a - b for a, b in zip(metrics["tug_same0"], metrics["tug_opp0"])],
            "snr_lower": raw_geom["snr_lower"],
            "snr_upper": raw_geom["snr_upper"],
            "global_cohesion": raw_geom["global_cohesion"],
        },
    }


def evaluate_full_arm(
    arm_name: str,
    model: nn.Module,
    write_params: ConcentrationWriteParams,
    teacher_fp32: nn.Module,
    probes: Dict[str, List[TwinWorldPair]],
    mp_guard_docs: List,
    bos_id: int,
    device: torch.device,
) -> Dict[str, object]:
    t0 = time.time()
    print(f"\n=== Zero-Shot Eval (fp32): {arm_name} ===", flush=True)
    mp = eval_minipile_guard(model, write_params, teacher_fp32, mp_guard_docs, bos_id, device)
    print(
        f"  [MiniPile 16:1] R_matter={mp['r_matter_16to1']:+.4f} R_t10={mp['r_t10_16to1']:+.4f} "
        f"| openΔ={mp['open_delta']:+.4f} nats (arm={mp['open_nll_arm']:.3f}, ref={mp['open_nll_ref']:.3f})",
        flush=True,
    )

    fams = {}
    for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]:
        do_sw = fam in ("U0_pronoun_id", "U3_hidden_cue")
        res = eval_twin_world_arm(model, write_params, probes[fam], device, run_sweep=do_sw)
        fams[fam] = res
        mg = res["margins"]
        tc = res["tug_causal"]
        gm = res["geometry_m2"]
        print(
            f"  [{fam:18s}] full={mg['full']['mean']:+.2f} | "
            f"1m_wall={mg['1mom_walled']['mean']:+.2f}({res['world_acc']['1mom_walled']*100:4.1f}%,CCR={res['ccr']['1mom_walled']['ccr']:+.2f},lo={mg['1mom_low']['mean']:+.2f}/up={mg['1mom_up']['mean']:+.2f}) | "
            f"2m_wall={mg['2mom_walled']['mean']:+.2f}(CCR={res['ccr']['2mom_walled']['ccr']:+.2f}) | "
            f"1m_dir={mg['1mom_direct']['mean']:+.2f} | "
            f"CDR_c0={tc['cdr_causal_0']:+.3f}(z={tc['same_minus_opp_0']['z']:+.1f},db50={tc['delta_b_50_rel']}) | "
            f"SNR={gm['snr_lower']['mean']:.3f}/{gm['snr_upper']['mean']:.3f} gCos={gm['global_cohesion']['mean']:+.3f} PR={gm['pr_lower_mean']:.1f}/{gm['pr_upper_mean']:.1f}",
            flush=True,
        )

    return {"arm": arm_name, "minipile": mp, "families": fams, "eval_sec": round(time.time() - t0, 1)}


def main():
    parser = argparse.ArgumentParser(description="Stage 1b Trained Concentration Bottleneck")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--lr-cortex", type=float, default=2e-5)
    parser.add_argument("--lr-act", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--out-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1b_trained_concentration")
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    except Exception:
        pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)

    # Load fp32 stock model for C0 + Teacher eval + S0_stock baseline
    stock_fp32 = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True
    ).to(device)
    stock_fp32.eval()
    for p in stock_fp32.parameters():
        p.requires_grad_(False)

    c0 = run_s1b_c0_checks(stock_fp32, tokenizer, device)
    print("STAGE 1b C0 CHECKS:", json.dumps(c0), flush=True)
    if not c0["passed"]:
        raise RuntimeError(f"C0 FAILED: {c0}")
    if args.selftest_only:
        print("STAGE 1b C0 SELFTEST PASSED.")
        return

    # Load cached Qwen MiniPile stream & disjoint guard docs
    print(f"Loading cached Qwen MiniPile corpus from {CORPUS_CACHE_PATH}...", flush=True)
    corpus = torch.load(CORPUS_CACHE_PATH, weights_only=False)
    train_stream = corpus["minipile_train_stream"]
    mp_guard_docs = corpus["mp_guard_docs"]
    print(f"Loaded train_stream={len(train_stream):,} tokens, mp_guard_docs={len(mp_guard_docs)}", flush=True)

    probes = build_twin_probes(tokenizer)

    # 1. Evaluate S0_stock baseline
    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    init_w = stock_fp32.model.embed_tokens.weight[nl_id].detach().float().clone()
    s0_wp = ConcentrationWriteParams(stock_fp32.config.hidden_size, init_w, use_topdown=False).to(device)
    eval_s0 = evaluate_full_arm("S0_stock", stock_fp32, s0_wp, stock_fp32, probes, mp_guard_docs, bos_id, device)

    # Move stock_fp32 to CPU during training to free VRAM, load bf16 teacher (1.2 GB)
    stock_fp32.cpu()
    torch.cuda.empty_cache()

    teacher_bf16 = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    teacher_bf16.eval()
    for p in teacher_bf16.parameters():
        p.requires_grad_(False)

    # 2. Train C1_write_act
    m_c1, wp_c1, tr_c1 = train_arm(
        "C1_write_act", False, train_stream, teacher_bf16, tokenizer, device,
        steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
        chunk_size=args.chunk_size, lr_cortex=args.lr_cortex, lr_act=args.lr_act, seed=args.seed,
    )
    torch.save({"model": {k: v.cpu().to(torch.bfloat16) for k, v in m_c1.state_dict().items()}, "write_params": {k: v.cpu() for k, v in wp_c1.state_dict().items()}, "use_topdown": False}, out_dir / "C1_write_act.pt")
    m_c1.cpu()
    wp_c1.cpu()
    torch.cuda.empty_cache()

    # 3. Train C2_topdown_write
    m_c2, wp_c2, tr_c2 = train_arm(
        "C2_topdown_write", True, train_stream, teacher_bf16, tokenizer, device,
        steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
        chunk_size=args.chunk_size, lr_cortex=args.lr_cortex, lr_act=args.lr_act, seed=args.seed,
    )
    torch.save({"model": {k: v.cpu().to(torch.bfloat16) for k, v in m_c2.state_dict().items()}, "write_params": {k: v.cpu() for k, v in wp_c2.state_dict().items()}, "use_topdown": True}, out_dir / "C2_topdown_write.pt")

    # Free bf16 teacher, bring stock_fp32 back for exact fp32 zero-shot evaluation
    del teacher_bf16
    gc.collect()
    torch.cuda.empty_cache()
    stock_fp32.to(device)

    eval_c2 = evaluate_full_arm("C2_topdown_write", m_c2, wp_c2, stock_fp32, probes, mp_guard_docs, bos_id, device)
    del m_c2, wp_c2
    gc.collect()
    torch.cuda.empty_cache()

    m_c1.to(device)
    wp_c1.to(device)
    eval_c1 = evaluate_full_arm("C1_write_act", m_c1, wp_c1, stock_fp32, probes, mp_guard_docs, bos_id, device)
    del m_c1, wp_c1
    gc.collect()
    torch.cuda.empty_cache()

    # Paired statistical comparisons across arms (C1 vs S0, C2 vs S0, C2 vs C1)
    comparisons = {}
    for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]:
        r0 = eval_s0["families"][fam]["raw_pair"]
        r1 = eval_c1["families"][fam]["raw_pair"]
        r2 = eval_c2["families"][fam]["raw_pair"]
        comparisons[fam] = {
            "C1_vs_S0": {k: paired_diff(r1[k], r0[k]) for k in r0},
            "C2_vs_S0": {k: paired_diff(r2[k], r0[k]) for k in r0},
            "C2_vs_C1": {k: paired_diff(r2[k], r1[k]) for k in r0},
        }

    # Strip raw per-pair lists for compact JSON report
    for ev in (eval_s0, eval_c1, eval_c2):
        for fam in ev["families"]:
            del ev["families"][fam]["raw_pair"]

    report = {
        "stage": "s1b_trained_concentration",
        "c0": c0,
        "config": vars(args),
        "train": {"C1_write_act": tr_c1, "C2_topdown_write": tr_c2},
        "eval": {"S0_stock": eval_s0, "C1_write_act": eval_c1, "C2_topdown_write": eval_c2},
        "comparisons": comparisons,
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 1b COMPLETE. Report saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
