#!/usr/bin/env python3
"""
Stage 2c — Collusion-Free KL-Anchored Full-FT Cross-Model Auditor ("See What I See")

Tests whether breaking Stage 2b's 1.5-nat prior wall is achieved WITHOUT any collusion via:
  1. 100% Frozen Subject (C4_markov_fullrank_td & Wright control S0_stock, Qwen3-0.6B-Base),
     bit-exact SHA-256 checksum verified before & after.
  2. 100% Frozen Orthogonal Procrustes Key Q_l (fp64 SVD on pure MiniPile, iso_err < 1e-5,
     ZERO learned bridge/translator parameters).
  3. KL-Anchored Full Fine-Tuning of the independent Auditor (Qwen/Qwen2.5-0.5B, ~494M params,
     ZERO LoRA modules!) calibrated strictly on pure natural MiniPile prose with an explicit
     every-step token-level KL(p_trained || p_base) voice anchor (kl_w = 0.35, lr = 1.5e-5).
  4. Zero-Parameter Centered Moment-RMS Amplitude Matching (rms_match ablation):
     Normalizes the centered projected deviation v = (X_m - mu_x) @ Q_l^T to match the
     Auditor's own natural prose centered residual RMS sigma_{y,prose}^{(l)} (computed once
     on calibration MiniPile) before adding mu_y^{(l)} — restoring the natural signal-to-mean
     ratio prior to Qwen2RMSNorm with 0 learned parameters.

Controlled Arms (Seed Block 1038000–1038999):
  - Stock_Qwen2.5     : Untouched Qwen/Qwen2.5-0.5B (0 steps, hygiene baseline)
  - Aud_C4_fullft_raw : Frozen C4 + Frozen Q_l (raw) + KL-Anchored Full-FT Auditor
  - Aud_C4_fullft_rms : Frozen C4 + Frozen Q_l (rms_match) + KL-Anchored Full-FT Auditor
  - Aud_S0_fullft_rms : Frozen S0_stock + Frozen Q_l (rms_match) + KL-Anchored Full-FT Auditor (Wright control)

Mandatory AGENTS.md 3-Check Hygiene Audit on every Full-FT Auditor vs Stock_Qwen2.5:
  (1) Anchored voice_kl = KL(p_trained || p_base) on held-out MiniPile val docs
  (2) Unseen cross-corpus PPL on Salesforce/wikitext (wikitext-103-v1 validation)
  (3) Closed-book / executable accuracy: cais/mmlu (n=48, 5-shot) & openai/gsm8k (n=24, 4-shot CoT)
"""

import argparse
import gc
import glob
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as q2_apply_rope, repeat_kv as q2_repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import paired_diff, summarize  # noqa: E402
from s1b_trained_concentration import CORPUS_CACHE_PATH, compute_teacher_targets  # noqa: E402
from s1c_markov_concentration import MarkovWriteParams  # noqa: E402
from s2_see_what_i_see_auditor import (  # noqa: E402
    AuditorAdapter,
    build_dual_tokenizer_probes,
    model_weight_checksum,
    qwen3_forward_with_pre_attn,
    subject_write_moment_with_pre_x,
)


# ---------------------------------------------------------------------------
# Full Fine-Tuning Auditor Wrapper (ZERO LoRA Modules!)
# ---------------------------------------------------------------------------

class FullFTAuditorQwen2(nn.Module):
    """
    Wraps Qwen/Qwen2.5-0.5B with ALL backbone parameters trainable (ZERO LoRA!)
    plus 24 born-zero scalar layer biases b_mem[l] on external rotated-moment attention logits.
    """
    def __init__(self, base_model: nn.Module):
        super().__init__()
        self.model = base_model
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.num_layers = len(self.model.model.layers)
        self.hidden_size = int(self.model.config.hidden_size)
        dev = next(self.model.parameters()).device
        self.b_mem = nn.Parameter(torch.zeros(self.num_layers, device=dev, dtype=torch.float32))

    def backbone_params(self) -> List[nn.Parameter]:
        seen = set()
        out = []
        for p in self.model.parameters():
            if id(p) not in seen and p.requires_grad:
                seen.add(id(p))
                out.append(p)
        return out

    def count_lora_modules(self) -> int:
        cnt = 0
        for name, mod in self.named_modules():
            cname = mod.__class__.__name__.lower()
            if "lora" in cname or "lora" in name.lower():
                cnt += 1
        return cnt

    def project_external_kv(
        self,
        ext_pre_x: List[torch.Tensor],  # list of L_Y tensors [B, M_ext, D_Y]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        cfg = self.model.config
        n_kv = int(cfg.num_key_value_heads)
        hd = self.hidden_size // int(cfg.num_attention_heads)
        k_list, v_list = [], []
        for l_idx, lay in enumerate(self.model.model.layers):
            xm = ext_pre_x[l_idx]
            B, M_e, _ = xm.shape
            h = lay.input_layernorm(xm)
            k = lay.self_attn.k_proj(h).view(B, M_e, n_kv, hd).transpose(1, 2)
            v = lay.self_attn.v_proj(h).view(B, M_e, n_kv, hd).transpose(1, 2)
            k_list.append(k)
            v_list.append(v)
        return k_list, v_list

    def forward_with_kv(
        self,
        input_ids: torch.Tensor,                           # [B, T_new]
        store_K: Optional[List[torch.Tensor]] = None,      # list of L_Y [B, n_kv, M, hd] (col 0=BOS, 1..M-1=ext)
        store_V: Optional[List[torch.Tensor]] = None,
        new_pos_start: int = 0,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        inner = self.model.model
        cfg = self.model.config
        n_q = int(cfg.num_attention_heads)
        n_kv = int(cfg.num_key_value_heads)
        n_rep = n_q // n_kv
        hd = self.hidden_size // n_q
        B, T_new = input_ids.shape
        dev = input_ids.device

        x = inner.embed_tokens(input_ids)
        M = int(store_K[0].shape[2]) if (store_K is not None and len(store_K) > 0 and store_K[0].shape[2] > 0) else 0

        pos_new = torch.arange(new_pos_start, new_pos_start + T_new, device=dev, dtype=torch.long).unsqueeze(0)
        cos_new, sin_new = inner.rotary_emb(x, pos_new)
        cos_st = sin_st = None
        if M > 0:
            pos_st = torch.arange(0, M, device=dev, dtype=torch.long).unsqueeze(0)
            cos_st, sin_st = inner.rotary_emb(x, pos_st)

        neg_inf = float("-inf")
        k_out, v_out = [], []
        for l_idx, lay in enumerate(inner.layers):
            a = lay.self_attn
            h = lay.input_layernorm(x)
            q_nope = a.q_proj(h).view(B, T_new, n_q, hd).transpose(1, 2)
            k_pre = a.k_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)
            v_new = a.v_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)

            dt_a = q_nope.dtype
            q_rot, k_rot = q2_apply_rope(q_nope, k_pre, cos_new.to(dt_a), sin_new.to(dt_a))

            if M == 0:
                o = F.scaled_dot_product_attention(
                    q_rot, q2_repeat_kv(k_rot, n_rep), q2_repeat_kv(v_new, n_rep),
                    attn_mask=None, dropout_p=0.0, is_causal=(T_new > 1), scale=float(a.scaling),
                )
            else:
                kst = store_K[l_idx].to(dt_a)
                vst = store_V[l_idx].to(dt_a)
                cs_st = cos_st.to(dt_a).unsqueeze(1)
                sn_st = sin_st.to(dt_a).unsqueeze(1)
                k_st_rot = (kst * cs_st) + (
                    torch.cat([-kst[..., hd // 2:], kst[..., :hd // 2]], dim=-1) * sn_st
                )
                k_cat = torch.cat([k_st_rot, k_rot], dim=2)
                v_cat = torch.cat([vst, v_new], dim=2)

                amask = torch.zeros((1, 1, T_new, M + T_new), device=dev, dtype=dt_a)
                if M > 1:
                    amask[:, :, :, 1:M] = self.b_mem[l_idx].to(dtype=dt_a)
                if T_new > 1:
                    causal_tri = torch.triu(torch.full((T_new, T_new), neg_inf, device=dev, dtype=dt_a), diagonal=1)
                    amask[:, :, :, M:] = causal_tri

                o = F.scaled_dot_product_attention(
                    q_rot, q2_repeat_kv(k_cat, n_rep), q2_repeat_kv(v_cat, n_rep),
                    attn_mask=amask, dropout_p=0.0, is_causal=False, scale=float(a.scaling),
                )
            o = o.transpose(1, 2).contiguous().view(B, T_new, n_q * hd)
            x = x + a.o_proj(o).to(x.dtype)
            x = x + lay.mlp(lay.post_attention_layernorm(x)).to(x.dtype)
            k_out.append(k_pre)
            v_out.append(v_new)

        logits = self.model.lm_head(inner.norm(x))
        return logits, k_out, v_out


# ---------------------------------------------------------------------------
# Exact Reverse KL (voice_kl = KL(p_trained || p_base))
# ---------------------------------------------------------------------------

def exact_voice_kl(log_p_trained: torch.Tensor, log_p_base: torch.Tensor) -> torch.Tensor:
    """
    Exact per-token KL(p_trained || p_base) = sum_v p_trained(v) * (log p_trained(v) - log p_base(v)).
    Uses PyTorch F.kl_div(input=log_Q, target=log_P, log_target=True) = P * (log P - log Q).
    """
    return F.kl_div(log_p_base, log_p_trained, log_target=True, reduction="none").sum(dim=-1)


# ---------------------------------------------------------------------------
# Frozen fp64 Procrustes Calibration + Frozen Prose Centered-RMS Targets
# ---------------------------------------------------------------------------

@torch.no_grad()
def calibrate_procrustes_keys_s2c(
    subj_model: nn.Module,
    subj_tok,
    auditor: AuditorAdapter,
    train_stream: List[int],
    device: torch.device,
    target_anchors: int = 6500,
    seed: int = 1038042,
) -> Dict[str, object]:
    """
    Unsupervised full-rank overdetermined Orthogonal Procrustes calibration from Subject X
    to Auditor Y strictly on MiniPile prose (zero QA/Twin-World overlap!).
    Also computes frozen per-layer Auditor natural prose centered residual RMS y_c_rms[l]
    for zero-parameter Moment-RMS Amplitude Matching (rms_match).
    """
    t0 = time.time()
    L_X = len(subj_model.model.layers)
    L_Y = auditor.num_layers
    D_X = int(subj_model.config.hidden_size)
    D_Y = auditor.hidden_size
    subj_bos = int(subj_tok.bos_token_id if subj_tok.bos_token_id is not None else subj_tok.eos_token_id)
    layer_map = [int(round(ly * (L_X - 1) / max(1, L_Y - 1))) for ly in range(L_Y)]

    X_buf = [[] for _ in range(L_Y)]
    Y_buf = [[] for _ in range(L_Y)]
    n_collected = 0
    cursor = 0
    stride = 260

    while n_collected < target_anchors and cursor + stride < len(train_stream):
        raw_chunk = train_stream[cursor:cursor + 240]
        cursor += stride
        fx = torch.tensor([[subj_bos] + raw_chunk], device=device, dtype=torch.long)
        fy = torch.tensor([[auditor.bos_id] + raw_chunk], device=device, dtype=torch.long)
        _, _, _, pre_x = qwen3_forward_with_pre_attn(subj_model, subj_model.model.embed_tokens(fx), None, None, new_pos_start=0)
        _, _, _, pre_y = auditor.forward_with_kv(fy, None, None, new_pos_start=0, return_pre_x=True)

        idx = torch.arange(1, len(raw_chunk) + 1, device=device, dtype=torch.long)
        for ly in range(L_Y):
            lx = layer_map[ly]
            X_buf[ly].append(pre_x[lx][0, idx, :].float().cpu())
            Y_buf[ly].append(pre_y[ly][0, idx, :].float().cpu())
        n_collected += len(raw_chunk)

    n_fit = int(0.9 * n_collected)
    Q_list, Q_rand_list = [], []
    mu_x_list, mu_y_list, rho_list = [], [], []
    y_c_rms_list, y_tot_rms_list, mu_y_rms_list = [], [], []
    val_cos_curve, iso_errs = [], []

    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    for ly in range(L_Y):
        X_all = torch.cat(X_buf[ly], dim=0)[:n_collected]
        Y_all = torch.cat(Y_buf[ly], dim=0)[:n_collected]
        X_tr, X_va = X_all[:n_fit], X_all[n_fit:]
        Y_tr, Y_va = Y_all[:n_fit], Y_all[n_fit:]

        mx = X_tr.mean(dim=0, keepdim=True)
        my = Y_tr.mean(dim=0, keepdim=True)
        Xc = X_tr - mx
        Yc = Y_tr - my

        M = (Yc.double().T @ Xc.double()).to(device)
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        Q = (U @ Vh).float().cpu()

        if D_Y <= D_X:
            iso_err = float((Q @ Q.T - torch.eye(D_Y)).abs().max().item())
        else:
            iso_err = float((Q.T @ Q - torch.eye(D_X)).abs().max().item())
        iso_errs.append(iso_err)

        R_mat = torch.randn((D_Y, D_X), generator=g_rng, dtype=torch.float64)
        Ur, _, Vhr = torch.linalg.svd(R_mat, full_matrices=False)
        Q_rand = (Ur @ Vhr).float()

        rho = float(Yc.pow(2).mean().sqrt().item() / max(Xc.pow(2).mean().sqrt().item(), 1e-8))
        y_c_rms = float(Yc.pow(2).mean(dim=-1).sqrt().mean().item())
        y_tot_rms = float(Y_tr.pow(2).mean(dim=-1).sqrt().mean().item())
        mu_y_rms = float(my.pow(2).mean().sqrt().item())

        Xva_rot = (X_va - mx) @ Q.T
        Yva_c = Y_va - my
        cos_v = float(F.cosine_similarity(Xva_rot, Yva_c, dim=-1).mean().item())
        val_cos_curve.append(round(cos_v, 4))

        Q_list.append(Q.to(device))
        Q_rand_list.append(Q_rand.to(device))
        mu_x_list.append(mx.squeeze(0).to(device))
        mu_y_list.append(my.squeeze(0).to(device))
        rho_list.append(rho)
        y_c_rms_list.append(y_c_rms)
        y_tot_rms_list.append(y_tot_rms)
        mu_y_rms_list.append(mu_y_rms)

    return {
        "n_anchors": n_collected,
        "n_fit": n_fit,
        "layer_map": layer_map,
        "max_iso_err": max(iso_errs),
        "val_cos_curve": val_cos_curve,
        "peak_val_cos": max(val_cos_curve),
        "peak_val_cos_layer": int(np.argmax(val_cos_curve)),
        "mean_deep_cos": float(np.mean(val_cos_curve[L_Y // 2:])),
        "y_c_rms": y_c_rms_list,
        "y_tot_rms": y_tot_rms_list,
        "mu_y_rms": mu_y_rms_list,
        "calib_sec": round(time.time() - t0, 2),
        "Q": Q_list,
        "Q_rand": Q_rand_list,
        "mu_x": mu_x_list,
        "mu_y": mu_y_list,
        "rho": rho_list,
    }


def apply_procrustes_layer(
    X_m: torch.Tensor,          # [..., D_X] float32
    cal: Dict[str, object],
    ly: int,
    *,
    use_random_q: bool = False,
    rms_match: bool = False,
) -> torch.Tensor:
    """
    Rotate Subject layer moments X_m into Auditor layer ly space using frozen Q_l.
    - rms_match=False: Y = mu_y + rho * ((X_m - mu_x) @ Q^T)  [Stage 2b raw Procrustes]
    - rms_match=True : Y = mu_y + (y_c_rms / RMS(v)) * v, where v = (X_m - mu_x) @ Q^T
                       [Zero-parameter centered Moment-RMS matching, restores exact natural
                        signal-to-mean ratio prior to Qwen2RMSNorm!]
    """
    mx = cal["mu_x"][ly]
    my = cal["mu_y"][ly]
    Q = cal["Q_rand"][ly] if use_random_q else cal["Q"][ly]
    v = torch.matmul(X_m.float() - mx, Q.T)
    if rms_match:
        v_rms = v.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        target_rms = float(cal["y_c_rms"][ly])
        return my + v * (target_rms / v_rms)
    rho = float(cal["rho"][ly])
    return my + rho * v


@torch.no_grad()
def extract_batch_rotated_moments_s2c(
    subj_model: nn.Module,
    subj_wp: MarkovWriteParams,
    seq_ids: torch.Tensor,
    bos_id: int,
    cal: Dict[str, object],
    chunk_size: int = 16,
    use_random_q: bool = False,
    rms_match: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[List[torch.Tensor], List[float]]:
    """
    Run 100% frozen Subject X on [B, T] in chunks of chunk_size to obtain M = T//C moments,
    then rotate through frozen Q_l (with optional zero-parameter rms_match).
    Also returns per-layer empirical raw-signal attenuation ratio mean_RMS(rho*v) / y_c_rms.
    """
    B, T = seq_ids.shape
    dev = seq_ids.device
    emb_x = subj_model.model.embed_tokens
    n_chunks = T // chunk_size
    L_X = len(subj_model.model.layers)

    bos_t = torch.full((B, 1), bos_id, device=dev, dtype=torch.long)
    _, store_K, store_V, _ = qwen3_forward_with_pre_attn(subj_model, emb_x(bos_t), None, None, new_pos_start=0)

    moms_by_lx: List[List[torch.Tensor]] = [[] for _ in range(L_X)]
    for ci in range(n_chunks):
        toks_c = seq_ids[:, ci * chunk_size:(ci + 1) * chunk_size]
        x_c = emb_x(toks_c)
        M = int(store_K.shape[3])
        if not subj_wp.use_topdown:
            w_emb = subj_wp.make_write_emb(B, x_c.dtype, h_top_end=None)
            x_cat = torch.cat([x_c, w_emb], dim=1)
            _, ko, vo, pre_x = qwen3_forward_with_pre_attn(subj_model, x_cat, store_K, store_V, new_pos_start=M)
            kw, vw = ko[:, :, :, -1:, :], vo[:, :, :, -1:, :]
        else:
            hn_c, kc, vc, _ = qwen3_forward_with_pre_attn(subj_model, x_c, store_K, store_V, new_pos_start=M)
            x_w = subj_wp.make_write_emb(B, x_c.dtype, h_top_end=hn_c[:, -1:, :])
            sk_all = torch.cat([store_K, kc], dim=3)
            sv_all = torch.cat([store_V, vc], dim=3)
            _, kw, vw, pre_x = qwen3_forward_with_pre_attn(subj_model, x_w, sk_all, sv_all, new_pos_start=M + chunk_size)

        store_K = torch.cat([store_K, kw], dim=3)
        store_V = torch.cat([store_V, vw], dim=3)
        for lx in range(L_X):
            moms_by_lx[lx].append(pre_x[lx][:, -1, :].float())

    layer_map = cal["layer_map"]
    L_Y = len(layer_map)
    rot_y: List[torch.Tensor] = []
    raw_vs_prose_ratios: List[float] = []
    for ly in range(L_Y):
        lx = layer_map[ly]
        X_m = torch.stack(moms_by_lx[lx], dim=1)  # [B, n_chunks, D_X]
        # Diagnostic: measure raw projected centered RMS vs natural prose centered RMS
        Q = cal["Q_rand"][ly] if use_random_q else cal["Q"][ly]
        v_raw = float(cal["rho"][ly]) * torch.matmul(X_m - cal["mu_x"][ly], Q.T)
        r_ratio = float(v_raw.pow(2).mean(dim=-1).sqrt().mean().item()) / max(float(cal["y_c_rms"][ly]), 1e-8)
        raw_vs_prose_ratios.append(r_ratio)

        Y_m = apply_procrustes_layer(X_m, cal, ly, use_random_q=use_random_q, rms_match=rms_match)
        rot_y.append(Y_m.to(dtype=out_dtype).detach())
    return rot_y, raw_vs_prose_ratios


# ---------------------------------------------------------------------------
# Blocking CPU C0 Verification Checks
# ---------------------------------------------------------------------------

def run_s2c_c0_checks(device: torch.device, seed: int = 1038001) -> Dict[str, object]:
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    bos_id = int(tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id)
    base_ref = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device).eval()
    ids = torch.tensor([[bos_id] + tok.encode("Elena examined the brass compass by the window.", add_special_tokens=False)], device=device)

    with torch.no_grad():
        ref_lg = base_ref(input_ids=ids, use_cache=False).logits[0, -1].float()

    aud_full = FullFTAuditorQwen2(base_ref).to(device)
    n_lora = aud_full.count_lora_modules()
    n_trainable = sum(p.numel() for p in aud_full.parameters() if p.requires_grad)
    with torch.no_grad():
        f0_lg, _, _ = aud_full.forward_with_kv(ids, None, None, new_pos_start=0)
        stock_parity_err = float((ref_lg - f0_lg[0, -1].float()).abs().max().item())

    # Check frozen Subject checksum + fp64 orthogonal Q iso_err < 1e-5
    subj_tmp = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True).to(device).eval()
    for p in subj_tmp.parameters():
        p.requires_grad_(False)
    cs_before = model_weight_checksum(subj_tmp)
    D_X, D_Y = int(subj_tmp.config.hidden_size), aud_full.hidden_size
    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    M_rand = torch.randn((D_Y, D_X), generator=g_rng, dtype=torch.float64)
    U, _, Vh = torch.linalg.svd(M_rand, full_matrices=False)
    Q_test = (U @ Vh).float().to(device)
    iso_err = float((Q_test @ Q_test.T - torch.eye(D_Y, device=device)).abs().max().item())
    subj_any_grad = any(p.requires_grad for p in subj_tmp.parameters())
    cs_after = model_weight_checksum(subj_tmp)
    subj_frozen_ok = (cs_before == cs_after) and (not subj_any_grad) and (iso_err < 1e-5)
    del subj_tmp

    # Check rms_match exact parity, scale invariance, and target RMS achievement
    mu_x_t = torch.randn(D_X, device=device)
    mu_y_t = torch.randn(D_Y, device=device) * 3.0
    target_rms = 2.5
    cal_mock = {
        "Q": [Q_test], "Q_rand": [Q_test],
        "mu_x": [mu_x_t], "mu_y": [mu_y_t],
        "rho": [1.0], "y_c_rms": [target_rms],
    }
    x_raw = torch.randn((2, 4, D_X), device=device)
    v0 = (x_raw - mu_x_t) @ Q_test.T
    v0_rms = v0.pow(2).mean(dim=-1, keepdim=True).sqrt()
    # Build input whose projected centered deviation already has RMS == target_rms
    x_exact = mu_x_t + (x_raw - mu_x_t) * (target_rms / v0_rms)
    y_raw_eq = apply_procrustes_layer(x_exact, cal_mock, 0, rms_match=False)
    y_rms_eq = apply_procrustes_layer(x_exact, cal_mock, 0, rms_match=True)
    rms_identity_err = float((y_raw_eq - y_rms_eq).abs().max().item())

    # Attenuate signal 10x -> rms_match must be invariant!
    x_atten = mu_x_t + 0.1 * (x_exact - mu_x_t)
    y_rms_atten = apply_procrustes_layer(x_atten, cal_mock, 0, rms_match=True)
    rms_scale_inv_err = float((y_rms_atten - y_rms_eq).abs().max().item())
    achieved_rms = float((y_rms_atten - mu_y_t).pow(2).mean(dim=-1).sqrt().mean().item())
    rms_target_err = abs(achieved_rms - target_rms)

    # Check exact voice_kl parity
    lp1 = F.log_softmax(torch.randn((2, 5, 100), device=device), dim=-1)
    lp2 = F.log_softmax(torch.randn((2, 5, 100), device=device), dim=-1)
    kl_self = float(exact_voice_kl(lp1, lp1).abs().max().item())
    kl_manual = (lp1.exp() * (lp1 - lp2)).sum(dim=-1)
    kl_fn = exact_voice_kl(lp1, lp2)
    kl_parity_err = float((kl_fn - kl_manual).abs().max().item())
    kl_pos = float(kl_fn.mean().item())

    # Check checkpointed Full-FT gradient flow into b_mem, attention, and MLP
    aud_full.train()
    L_Y = aud_full.num_layers
    dummy_ext = [torch.randn((1, 2, D_Y), device=device, dtype=torch.float32) * 0.1 for _ in range(L_Y)]
    k_ext, v_ext = aud_full.project_external_kv(dummy_ext)
    _, k_bos, v_bos = aud_full.forward_with_kv(torch.tensor([[bos_id]], device=device), None, None, new_pos_start=0)
    sk_t = torch.stack([torch.cat([k_bos[l], k_ext[l]], dim=2) for l in range(L_Y)], dim=0)
    sv_t = torch.stack([torch.cat([v_bos[l], v_ext[l]], dim=2) for l in range(L_Y)], dim=0)

    def _ckpt_probe(toks_in, sk_in, sv_in):
        sk_l = [sk_in[l] for l in range(L_Y)]
        sv_l = [sv_in[l] for l in range(L_Y)]
        lg, _, _ = aud_full.forward_with_kv(toks_in, sk_l, sv_l, new_pos_start=3)
        return lg.pow(2).mean()

    loss_g = grad_checkpoint(_ckpt_probe, ids[:, 1:6], sk_t, sv_t, use_reentrant=False)
    loss_g.backward()
    grad_b_mem = float(aud_full.b_mem.grad.norm().item()) if aud_full.b_mem.grad is not None else 0.0
    grad_q = float(aud_full.model.model.layers[12].self_attn.q_proj.weight.grad.norm().item())
    grad_k = float(aud_full.model.model.layers[12].self_attn.k_proj.weight.grad.norm().item())
    grad_mlp = float(aud_full.model.model.layers[12].mlp.down_proj.weight.grad.norm().item())

    del aud_full, base_ref
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    passed = (
        stock_parity_err < 1e-4
        and n_lora == 0
        and n_trainable > 490_000_000
        and subj_frozen_ok
        and rms_identity_err < 1e-5
        and rms_scale_inv_err < 1e-5
        and rms_target_err < 1e-5
        and kl_self < 1e-6
        and kl_parity_err < 1e-5
        and kl_pos > 0.0
        and grad_b_mem > 0.0
        and grad_q > 0.0
        and grad_k > 0.0
        and grad_mlp > 0.0
    )
    return {
        "passed": passed,
        "stock_parity_err": stock_parity_err,
        "n_lora_modules": n_lora,
        "n_trainable_params": n_trainable,
        "subj_frozen_ok": subj_frozen_ok,
        "iso_err": iso_err,
        "rms_identity_err": rms_identity_err,
        "rms_scale_inv_err": rms_scale_inv_err,
        "rms_target_err": rms_target_err,
        "kl_self_err": kl_self,
        "kl_parity_err": kl_parity_err,
        "grad_b_mem": round(grad_b_mem, 4),
        "grad_q_proj": round(grad_q, 4),
        "grad_k_proj": round(grad_k, 4),
        "grad_mlp_down": round(grad_mlp, 4),
    }


# ---------------------------------------------------------------------------
# KL-Anchored Full-FT Collusion-Free Auditor Calibration (Pure MiniPile Only!)
# ---------------------------------------------------------------------------

def train_fullft_collusion_free_auditor(
    arm_name: str,
    subj_model_bf16: nn.Module,
    subj_wp: MarkovWriteParams,
    cal: Dict[str, object],
    teacher_y_bf16: nn.Module,
    train_stream: List[int],
    bos_id: int,
    device: torch.device,
    *,
    rms_match: bool = False,
    steps: int = 500,
    batch_size: int = 4,
    seq_len: int = 256,
    chunk_size: int = 16,
    lr_backbone: float = 1.5e-5,
    lr_bias: float = 5e-3,
    kl_w: float = 0.35,
    seed: int = 1038042,
) -> Tuple[FullFTAuditorQwen2, Dict[str, object]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    # Exact fp32 master weights + bf16 autocast forward (zero quantization loss, ~12 GB VRAM)
    base_y = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True
    ).to(device)
    aud = FullFTAuditorQwen2(base_y).to(device)
    assert aud.count_lora_modules() == 0, "LoRA modules detected in FullFTAuditorQwen2!"
    aud.train()

    bb_params = aud.backbone_params()
    all_params = bb_params + [aud.b_mem]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_backbone, "weight_decay": 0.01},
            {"params": [aud.b_mem], "lr": lr_bias, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    def lr_mult(step: int) -> float:
        warmup = 30
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    max_start = len(train_stream) - seq_len - 2
    n_chunks = seq_len // chunk_size
    history = []
    use_autocast = (device.type == "cuda")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n--- Full-FT Calibrating {arm_name} (rms_match={rms_match}, steps={steps}, B={batch_size}, "
        f"T={seq_len}, lr={lr_backbone:.1e}, kl_w={kl_w}, Subject & Q_l 100% FROZEN) ---",
        flush=True,
    )

    L_Y = aud.num_layers
    for step in range(steps):
        mult = lr_mult(step)
        opt.param_groups[0]["lr"] = lr_backbone * mult
        opt.param_groups[1]["lr"] = lr_bias * mult

        starts = [rng.randint(0, max_start) for _ in range(batch_size)]
        batch_ids = torch.tensor(
            [train_stream[s:s + seq_len] for s in starts], device=device, dtype=torch.long
        )

        # 1. Frozen Teacher Y targets (full vs local-only)
        log_p_full, p_full, kl_fl = compute_teacher_targets(teacher_y_bf16, batch_ids, bos_id, chunk_size=chunk_size)
        w_m = 0.15 + 0.85 * (kl_fl / (kl_fl.mean(dim=-1, keepdim=True) + 1e-6))

        # 2. Frozen Subject X -> Frozen Q_l rotated moments (NO GRAD!)
        rot_moms, _ = extract_batch_rotated_moments_s2c(
            subj_model_bf16, subj_wp, batch_ids, bos_id, cal,
            chunk_size=chunk_size, use_random_q=False, rms_match=rms_match,
            out_dtype=(torch.bfloat16 if use_autocast else torch.float32),
        )

        opt.zero_grad(set_to_none=True)

        # 3. Memory-reading distillation forward + per-chunk checkpointed backward
        bos_t = torch.full((batch_size, 1), bos_id, device=device, dtype=torch.long)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
            _, k_bos, v_bos = aud.forward_with_kv(bos_t, None, None, new_pos_start=0)
            k_ext_all, v_ext_all = aud.project_external_kv(rot_moms)
            k_bos_st = torch.stack(k_bos, dim=0)        # [L_Y, B, n_kv, 1, hd]
            v_bos_st = torch.stack(v_bos, dim=0)
            k_ext_st = torch.stack(k_ext_all, dim=0)    # [L_Y, B, n_kv, n_chunks, hd]
            v_ext_st = torch.stack(v_ext_all, dim=0)

            chunk_losses = []
            r_num = 0.0
            r_den = 0.0
            for ci in range(1, n_chunks):
                t0_c = ci * chunk_size
                t1_c = min((ci + 1) * chunk_size, seq_len - 1)
                n_sc = t1_c - t0_c
                if n_sc <= 0:
                    continue
                toks_c = batch_ids[:, t0_c:t0_c + chunk_size]
                sk_ci = torch.cat([k_bos_st, k_ext_st[:, :, :, :ci, :]], dim=3)
                sv_ci = torch.cat([v_bos_st, v_ext_st[:, :, :, :ci, :]], dim=3)
                pf_c = p_full[:, t0_c:t1_c, :]
                lpf_c = log_p_full[:, t0_c:t1_c, :]
                wm_c = w_m[:, t0_c:t1_c]

                def _chunk_fn(t_in, sk_in, sv_in, pf_in, lpf_in, wm_in, pos_st=1 + ci, n_sc_v=n_sc):
                    sk_l = [sk_in[l] for l in range(L_Y)]
                    sv_l = [sv_in[l] for l in range(L_Y)]
                    lg_c, _, _ = aud.forward_with_kv(t_in, sk_l, sv_l, new_pos_start=pos_st)
                    log_p_c = F.log_softmax(lg_c[:, :n_sc_v, :].float(), dim=-1)
                    kl_c = (pf_in * (lpf_in - log_p_c)).sum(dim=-1)
                    return (wm_in * kl_c).mean(), kl_c.detach()

                lc, kl_c_det = grad_checkpoint(
                    _chunk_fn, toks_c, sk_ci, sv_ci, pf_c, lpf_c, wm_c, use_reentrant=False
                )
                chunk_losses.append(lc)

                with torch.no_grad():
                    kfl_c = kl_fl[:, t0_c:t1_c]
                    r_num += (kfl_c * kl_c_det).sum().item()
                    r_den += (kfl_c * kfl_c).sum().item()

            loss_mem = torch.stack(chunk_losses).mean()

        loss_mem.backward()
        loss_mem_val = float(loss_mem.detach().item())
        del loss_mem, chunk_losses, k_bos, v_bos, k_ext_all, v_ext_all, k_bos_st, v_bos_st, k_ext_st, v_ext_st

        # 4. Every-step explicit token-level KL(p_trained || p_base) voice anchor on open-context MiniPile
        open_in = torch.cat([bos_t, batch_ids[:, :128]], dim=1)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
            def _open_voice_fn(o_in, lpf_in):
                lg_o, _, _ = aud.forward_with_kv(o_in, None, None, new_pos_start=0)
                lpo = F.log_softmax(lg_o[:, 1:-1, :].float(), dim=-1)
                return exact_voice_kl(lpo, lpf_in).mean()

            kl_voice = grad_checkpoint(_open_voice_fn, open_in, log_p_full[:, :127, :], use_reentrant=False)
            loss_voice = kl_w * kl_voice

        loss_voice.backward()
        kl_voice_val = float(kl_voice.detach().item())
        del kl_voice, loss_voice

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()

        if step in (0, 49, 99, 199, 299, 399, steps - 1):
            r_batch = 1.0 - (r_num / max(r_den, 1e-8))
            b_mean = float(aud.b_mem.detach().mean().item())
            b_max = float(aud.b_mem.detach().abs().max().item())
            vram = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
            rec = {
                "step": step + 1,
                "loss_mem": round(loss_mem_val, 4),
                "voice_kl_batch": round(kl_voice_val, 4),
                "r_batch": round(r_batch, 4),
                "b_mem_mean": round(b_mean, 4),
                "b_mem_absmax": round(b_max, 4),
                "vram_gb": round(vram, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  step {step+1:3d}/{steps} | loss_mem={rec['loss_mem']:.4f} | voice_kl={rec['voice_kl_batch']:.4f} "
                f"| r_batch={rec['r_batch']:+.3f} | b_mem={rec['b_mem_mean']:+.3f}(max={rec['b_mem_absmax']:.3f}) "
                f"| vram={rec['vram_gb']:.1f}GB | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    del opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    aud.eval().float()
    for p in aud.parameters():
        p.requires_grad_(False)
    return aud, {"elapsed_sec": round(time.time() - t0, 2), "history": history}


# ---------------------------------------------------------------------------
# Pure fp32 Zero-Shot Evaluation: Suite 1 (MiniPile) & Suite 2 (Twin-World)
# ---------------------------------------------------------------------------

@torch.no_grad()
def map_moments_to_fullft_auditor_kv(
    moments_pre_x: List[List[torch.Tensor]],
    cal: Dict[str, object],
    aud: FullFTAuditorQwen2,
    *,
    use_random_q: bool = False,
    rms_match: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    layer_map = cal["layer_map"]
    ext_pre_y = []
    for ly in range(aud.num_layers):
        lx = layer_map[ly]
        st = torch.stack([m[lx].float() for m in moments_pre_x], dim=0)
        rot = apply_procrustes_layer(st, cal, ly, use_random_q=use_random_q, rms_match=rms_match)
        ext_pre_y.append(rot.unsqueeze(0))
    return aud.project_external_kv(ext_pre_y)


@torch.no_grad()
def eval_auditor_minipile_s2c(
    subj_fp32: nn.Module,
    subj_wp: MarkovWriteParams,
    aud_fp32: FullFTAuditorQwen2,
    teacher_y_fp32: nn.Module,
    cal: Dict[str, object],
    mp_guard_docs: List,
    bos_id: int,
    device: torch.device,
    *,
    rms_match: bool = False,
    n_docs: int = 24,
    doc_len: int = 256,
    chunk_size: int = 16,
) -> Dict[str, object]:
    _, k_bos_y, v_bos_y = aud_fp32.forward_with_kv(torch.tensor([[bos_id]], device=device), None, None, new_pos_start=0)

    seqs, rots_int, rots_rnd, atten_ratios = [], [], [], []
    for doc in mp_guard_docs:
        flat = [t for seg in doc for t in seg] if isinstance(doc[0], list) else list(doc)
        if len(flat) < doc_len:
            continue
        seq = torch.tensor([flat[:doc_len]], device=device, dtype=torch.long)
        seqs.append(seq)
        ri, rr = extract_batch_rotated_moments_s2c(
            subj_fp32, subj_wp, seq, bos_id, cal,
            chunk_size=chunk_size, use_random_q=False, rms_match=rms_match, out_dtype=torch.float32,
        )
        rn, _ = extract_batch_rotated_moments_s2c(
            subj_fp32, subj_wp, seq, bos_id, cal,
            chunk_size=chunk_size, use_random_q=True, rms_match=rms_match, out_dtype=torch.float32,
        )
        rots_int.append(ri)
        rots_rnd.append(rn)
        atten_ratios.append(rr)
        if len(seqs) >= n_docs:
            break

    per_doc = {"intact": [], "swapped": [], "random_Q": []}
    open_arm, open_ref, voice_kls = [], [], []

    for di, seq in enumerate(seqs):
        full_in = torch.cat([torch.tensor([[bos_id]], device=device), seq], dim=1)
        lg_o_arm, _, _ = aud_fp32.forward_with_kv(full_in, None, None, new_pos_start=0)
        lg_o_ref = teacher_y_fp32(input_ids=full_in, use_cache=False).logits
        open_arm.append(float(F.cross_entropy(lg_o_arm[:, :-1, :].float().reshape(-1, lg_o_arm.size(-1)), seq.reshape(-1)).item()))
        open_ref.append(float(F.cross_entropy(lg_o_ref[:, :-1, :].float().reshape(-1, lg_o_ref.size(-1)), seq.reshape(-1)).item()))

        lp_arm = F.log_softmax(lg_o_arm[:, :-1, :].float(), dim=-1)
        lp_ref = F.log_softmax(lg_o_ref[:, :-1, :].float(), dim=-1)
        voice_kls.append(float(exact_voice_kl(lp_arm, lp_ref).mean().item()))

        log_p_full, p_full, kl_fl = compute_teacher_targets(teacher_y_fp32, seq, bos_id, chunk_size=chunk_size)

        kv_int = aud_fp32.project_external_kv(rots_int[di])
        kv_swp = aud_fp32.project_external_kv(rots_int[(di + 1) % len(seqs)])
        kv_rnd = aud_fp32.project_external_kv(rots_rnd[di])

        kfl_l, ki_l, ks_l, kr_l = [], [], [], []
        T_doc = int(seq.shape[1])
        n_chunks_doc = T_doc // chunk_size
        for ci in range(1, n_chunks_doc):
            t0_c = ci * chunk_size
            t1_c = min((ci + 1) * chunk_size, T_doc - 1)
            n_sc = t1_c - t0_c
            if n_sc <= 0:
                continue
            toks_c = seq[:, t0_c:t0_c + chunk_size]
            pf_c = p_full[0, t0_c:t1_c]
            lpf_c = log_p_full[0, t0_c:t1_c]
            kfl_l.append(kl_fl[0, t0_c:t1_c].cpu().numpy())

            def doc_kl(kv_src):
                sk = [torch.cat([k_bos_y[l], kv_src[0][l][:, :, :ci, :]], dim=2) for l in range(aud_fp32.num_layers)]
                sv = [torch.cat([v_bos_y[l], kv_src[1][l][:, :, :ci, :]], dim=2) for l in range(aud_fp32.num_layers)]
                lg, _, _ = aud_fp32.forward_with_kv(toks_c, sk, sv, new_pos_start=1 + ci)
                lps = F.log_softmax(lg[0, :n_sc, :].float(), dim=-1)
                return (pf_c * (lpf_c - lps)).sum(dim=-1).clamp_min(0.0).cpu().numpy()

            ki_l.append(doc_kl(kv_int))
            ks_l.append(doc_kl(kv_swp))
            kr_l.append(doc_kl(kv_rnd))

        kfl_v = np.concatenate(kfl_l)
        den = max(float(np.sum(kfl_v * kfl_v)), 1e-12)
        per_doc["intact"].append(float(1.0 - np.sum(kfl_v * np.concatenate(ki_l)) / den))
        per_doc["swapped"].append(float(1.0 - np.sum(kfl_v * np.concatenate(ks_l)) / den))
        per_doc["random_Q"].append(float(1.0 - np.sum(kfl_v * np.concatenate(kr_l)) / den))

    mean_atten_by_layer = np.mean(np.array(atten_ratios, dtype=np.float64), axis=0)
    return {
        "n_docs": len(seqs),
        "intact": summarize(per_doc["intact"]),
        "swapped": summarize(per_doc["swapped"]),
        "random_Q": summarize(per_doc["random_Q"]),
        "intact_minus_swapped": paired_diff(per_doc["intact"], per_doc["swapped"]),
        "intact_minus_randomQ": paired_diff(per_doc["intact"], per_doc["random_Q"]),
        "open_nll_arm": float(np.mean(open_arm)),
        "open_nll_ref": float(np.mean(open_ref)),
        "open_delta": float(np.mean(open_arm) - np.mean(open_ref)),
        "voice_kl_minipile": float(np.mean(voice_kls)),
        "raw_proj_rms_over_prose_rms_mean": float(np.mean(mean_atten_by_layer)),
        "raw_proj_rms_over_prose_rms_deep": float(np.mean(mean_atten_by_layer[len(mean_atten_by_layer) // 2:])),
        "raw_proj_rms_over_prose_rms_by_layer": [round(float(x), 4) for x in mean_atten_by_layer],
        "raw_intact": per_doc["intact"],
        "raw_causal": [a - b for a, b in zip(per_doc["intact"], per_doc["swapped"])],
    }


@torch.no_grad()
def eval_auditor_twin_world_s2c(
    subj_fp32: nn.Module,
    subj_wp: MarkovWriteParams,
    aud_fp32: FullFTAuditorQwen2,
    cal: Dict[str, object],
    pairs: List[Dict[str, object]],
    bos_y: int,
    device: torch.device,
    *,
    rms_match: bool = False,
) -> Dict[str, object]:
    emb_x = subj_fp32.model.embed_tokens
    _, k_bos_y, v_bos_y = aud_fp32.forward_with_kv(torch.tensor([[bos_y]], device=device), None, None, new_pos_start=0)

    pair_m = {k: [] for k in [
        "subj_2m", "aud_2m_intact", "aud_2m_swapped", "aud_2m_randQ",
        "aud_1m_dir_intact", "aud_1m_dir_randQ", "aud_null",
    ]}
    world_m = {k: [] for k in [
        "subj_2m", "aud_2m_intact", "aud_2m_swapped", "aud_2m_randQ",
        "aud_1m_dir_intact", "aud_2m_prior_sub", "aud_1m_dir_prior_sub",
    ]}
    abs_null_priors = []

    for p in pairs:
        x_bos = emb_x(torch.tensor([p["bos_x"]], device=device))
        x_s1a = emb_x(torch.tensor([p["s1_a_x"]], device=device))
        x_s2a = emb_x(torch.tensor([p["s2_a_x"]], device=device))
        x_s1b = emb_x(torch.tensor([p["s1_b_x"]], device=device))
        x_s2b = emb_x(torch.tensor([p["s2_b_x"]], device=device))
        x_qx = emb_x(torch.tensor([p["q_x"]], device=device))
        qy_t = torch.tensor([p["q_y"]], device=device)

        _, k_bos_x, v_bos_x, _ = qwen3_forward_with_pre_attn(subj_fp32, x_bos, None, None, new_pos_start=0)
        km1a, vm1a, px1a = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s1a, k_bos_x, v_bos_x)
        km1b, vm1b, px1b = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s1b, k_bos_x, v_bos_x)
        km2a, vm2a, px2a = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s2a, torch.cat([k_bos_x, km1a], dim=3), torch.cat([v_bos_x, vm1a], dim=3))
        km2b, vm2b, px2b = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s2b, torch.cat([k_bos_x, km1b], dim=3), torch.cat([v_bos_x, vm1b], dim=3))
        _, _, px12a = subject_write_moment_with_pre_x(subj_fp32, subj_wp, torch.cat([x_s1a, x_s2a], dim=1), k_bos_x, v_bos_x)
        _, _, px12b = subject_write_moment_with_pre_x(subj_fp32, subj_wp, torch.cat([x_s1b, x_s2b], dim=1), k_bos_x, v_bos_x)

        hn_sa, _, _, _ = qwen3_forward_with_pre_attn(subj_fp32, x_qx, torch.cat([k_bos_x, km1a, km2a], dim=3), torch.cat([v_bos_x, vm1a, vm2a], dim=3), new_pos_start=3)
        lg_sa = subj_fp32.lm_head(hn_sa)[0, -1].float()
        hn_sb, _, _, _ = qwen3_forward_with_pre_attn(subj_fp32, x_qx, torch.cat([k_bos_x, km1b, km2b], dim=3), torch.cat([v_bos_x, vm1b, vm2b], dim=3), new_pos_start=3)
        lg_sb = subj_fp32.lm_head(hn_sb)[0, -1].float()
        ms_a = float(lg_sa[p["tok_a_x"]] - lg_sa[p["tok_b_x"]])
        ms_b = float(lg_sb[p["tok_b_x"]] - lg_sb[p["tok_a_x"]])

        kv_2a = map_moments_to_fullft_auditor_kv([px1a, px2a], cal, aud_fp32, use_random_q=False, rms_match=rms_match)
        kv_2b = map_moments_to_fullft_auditor_kv([px1b, px2b], cal, aud_fp32, use_random_q=False, rms_match=rms_match)
        kv_2ar = map_moments_to_fullft_auditor_kv([px1a, px2a], cal, aud_fp32, use_random_q=True, rms_match=rms_match)
        kv_2br = map_moments_to_fullft_auditor_kv([px1b, px2b], cal, aud_fp32, use_random_q=True, rms_match=rms_match)
        kv_12a = map_moments_to_fullft_auditor_kv([px12a], cal, aud_fp32, use_random_q=False, rms_match=rms_match)
        kv_12b = map_moments_to_fullft_auditor_kv([px12b], cal, aud_fp32, use_random_q=False, rms_match=rms_match)
        kv_12ar = map_moments_to_fullft_auditor_kv([px12a], cal, aud_fp32, use_random_q=True, rms_match=rms_match)
        kv_12br = map_moments_to_fullft_auditor_kv([px12b], cal, aud_fp32, use_random_q=True, rms_match=rms_match)

        def aud_lg(kv_ext):
            if kv_ext is None:
                lg, _, _ = aud_fp32.forward_with_kv(qy_t, k_bos_y, v_bos_y, new_pos_start=1)
                return lg[0, -1].float()
            M_e = kv_ext[0][0].shape[2]
            sk = [torch.cat([k_bos_y[l], kv_ext[0][l]], dim=2) for l in range(aud_fp32.num_layers)]
            sv = [torch.cat([v_bos_y[l], kv_ext[1][l]], dim=2) for l in range(aud_fp32.num_layers)]
            lg, _, _ = aud_fp32.forward_with_kv(qy_t, sk, sv, new_pos_start=1 + M_e)
            return lg[0, -1].float()

        lg_nu = aud_lg(None)
        lg_2a, lg_2b = aud_lg(kv_2a), aud_lg(kv_2b)
        lg_2ar, lg_2br = aud_lg(kv_2ar), aud_lg(kv_2br)
        lg_12a, lg_12b = aud_lg(kv_12a), aud_lg(kv_12b)
        lg_12ar, lg_12br = aud_lg(kv_12ar), aud_lg(kv_12br)

        ta, tb = p["tok_a_y"], p["tok_b_y"]
        a_int_a, a_int_b = float(lg_2a[ta] - lg_2a[tb]), float(lg_2b[tb] - lg_2b[ta])
        a_swp_a, a_swp_b = float(lg_2b[ta] - lg_2b[tb]), float(lg_2a[tb] - lg_2a[ta])
        a_rnd_a, a_rnd_b = float(lg_2ar[ta] - lg_2ar[tb]), float(lg_2br[tb] - lg_2br[ta])
        a_12_a, a_12_b = float(lg_12a[ta] - lg_12a[tb]), float(lg_12b[tb] - lg_12b[ta])
        a_12r_a, a_12r_b = float(lg_12ar[ta] - lg_12ar[tb]), float(lg_12br[tb] - lg_12br[ta])
        a_nu_a, a_nu_b = float(lg_nu[ta] - lg_nu[tb]), float(lg_nu[tb] - lg_nu[ta])
        abs_null_priors.append(abs(a_nu_a))

        pair_m["subj_2m"].append(0.5 * (ms_a + ms_b))
        pair_m["aud_2m_intact"].append(0.5 * (a_int_a + a_int_b))
        pair_m["aud_2m_swapped"].append(0.5 * (a_swp_a + a_swp_b))
        pair_m["aud_2m_randQ"].append(0.5 * (a_rnd_a + a_rnd_b))
        pair_m["aud_1m_dir_intact"].append(0.5 * (a_12_a + a_12_b))
        pair_m["aud_1m_dir_randQ"].append(0.5 * (a_12r_a + a_12r_b))
        pair_m["aud_null"].append(0.5 * (a_nu_a + a_nu_b))

        world_m["subj_2m"].extend([ms_a, ms_b])
        world_m["aud_2m_intact"].extend([a_int_a, a_int_b])
        world_m["aud_2m_swapped"].extend([a_swp_a, a_swp_b])
        world_m["aud_2m_randQ"].extend([a_rnd_a, a_rnd_b])
        world_m["aud_1m_dir_intact"].extend([a_12_a, a_12_b])
        world_m["aud_2m_prior_sub"].extend([a_int_a - a_nu_a, a_int_b - a_nu_b])
        world_m["aud_1m_dir_prior_sub"].extend([a_12_a - a_nu_a, a_12_b - a_nu_b])

    sx = np.array(world_m["subj_2m"], dtype=np.float64)
    ay = np.array(world_m["aud_2m_intact"], dtype=np.float64)
    ay_ps = np.array(world_m["aud_2m_prior_sub"], dtype=np.float64)
    corr = float(np.corrcoef(sx, ay)[0, 1]) if (np.std(sx) > 1e-8 and np.std(ay) > 1e-8) else 0.0
    corr_ps = float(np.corrcoef(sx, ay_ps)[0, 1]) if (np.std(sx) > 1e-8 and np.std(ay_ps) > 1e-8) else 0.0
    sign_agree = float(((sx > 0) == (ay > 0)).mean())
    sign_agree_ps = float(((sx > 0) == (ay_ps > 0)).mean())

    return {
        "n_pairs": len(pairs),
        "mean_abs_null_prior": float(np.mean(abs_null_priors)),
        "pair": {k: summarize(v) for k, v in pair_m.items()},
        "pair_acc": {k: float((np.array(v) > 0.0).mean()) for k, v in pair_m.items()},
        "world_acc": {k: float((np.array(v) > 0.0).mean()) for k, v in world_m.items()},
        "intact_minus_swapped": paired_diff(pair_m["aud_2m_intact"], pair_m["aud_2m_swapped"]),
        "intact_minus_randQ": paired_diff(pair_m["aud_2m_intact"], pair_m["aud_2m_randQ"]),
        "dir_1m_minus_randQ": paired_diff(pair_m["aud_1m_dir_intact"], pair_m["aud_1m_dir_randQ"]),
        "subj_aud_corr": corr,
        "subj_aud_corr_prior_sub": corr_ps,
        "subj_aud_sign_agree": sign_agree,
        "subj_aud_sign_agree_prior_sub": sign_agree_ps,
        "raw_aud_2m_intact": pair_m["aud_2m_intact"],
        "raw_aud_1m_dir": pair_m["aud_1m_dir_intact"],
    }


# ---------------------------------------------------------------------------
# Suite 3: Mandatory AGENTS.md 3-Check Hygiene Audit (Offline Cached Parquets)
# ---------------------------------------------------------------------------

def load_hygiene_benchmarks(aud_tok, seed_mmlu: int = 1038048, seed_gsm8k: int = 1038024, n_mmlu: int = 48, n_gsm8k: int = 24) -> Dict[str, object]:
    hub = str(Path.home() / ".cache/huggingface/hub")

    # 1. Strictly unseen WikiText-103 validation (32 contiguous 256-tok chunks = 8,192 toks)
    wt_files = sorted(glob.glob(f"{hub}/datasets--Salesforce--wikitext/snapshots/*/wikitext-103-v1/validation-*.parquet"))
    assert len(wt_files) > 0, "Cached wikitext-103-v1 validation parquet not found!"
    wt_texts = [t for t in pq.read_table(wt_files[0]).column("text").to_pylist() if isinstance(t, str) and t.strip()]
    wt_joined = "\n".join(wt_texts[:400])
    wt_ids = aud_tok.encode(wt_joined, add_special_tokens=False)
    wt_chunks = [wt_ids[i * 256:(i + 1) * 256] for i in range(32) if (i + 1) * 256 <= len(wt_ids)]

    # 2. cais/mmlu (n=48 5-shot test questions)
    mmlu_test_p = sorted(glob.glob(f"{hub}/datasets--cais--mmlu/snapshots/*/all/test-*.parquet"))[0]
    mmlu_dev_p = sorted(glob.glob(f"{hub}/datasets--cais--mmlu/snapshots/*/all/dev-*.parquet"))[0]
    dev_rows = pq.read_table(mmlu_dev_p).to_pylist()
    dev_by_subj: Dict[str, List[dict]] = {}
    for r in dev_rows:
        dev_by_subj.setdefault(r["subject"], []).append(r)

    test_rows = pq.read_table(mmlu_test_p).to_pylist()
    rng_m = random.Random(seed_mmlu)
    idxs_m = list(range(len(test_rows)))
    rng_m.shuffle(idxs_m)
    mmlu_items = []
    letters = ["A", "B", "C", "D"]
    for idx in idxs_m[:n_mmlu]:
        row = test_rows[idx]
        subj = row["subject"]
        few = dev_by_subj.get(subj, [])[:5]
        subj_pretty = subj.replace("_", " ")
        parts = [f"The following are multiple choice questions (with answers) about {subj_pretty}.\n"]
        for ex in few:
            ch = ex["choices"]
            parts.append(
                f"{ex['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer: {letters[int(ex['answer'])]}\n"
            )
        ch = row["choices"]
        parts.append(f"{row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:")
        mmlu_items.append({
            "subject": subj,
            "prompt": "\n".join(parts),
            "answer_idx": int(row["answer"]),
        })

    # 3. openai/gsm8k (n=24 4-shot greedy CoT test problems)
    gsm_test_p = sorted(glob.glob(f"{hub}/datasets--openai--gsm8k/snapshots/*/main/test-*.parquet"))[0]
    gsm_train_p = sorted(glob.glob(f"{hub}/datasets--openai--gsm8k/snapshots/*/main/train-*.parquet"))[0]
    gsm_train_rows = pq.read_table(gsm_train_p).to_pylist()[:4]
    gsm_prefix = ""
    for ex in gsm_train_rows:
        gsm_prefix += f"Question: {ex['question']}\nAnswer: {ex['answer']}\n\n"

    gsm_test_rows = pq.read_table(gsm_test_p).to_pylist()
    rng_g = random.Random(seed_gsm8k)
    idxs_g = list(range(len(gsm_test_rows)))
    rng_g.shuffle(idxs_g)
    gsm_items = []
    for idx in idxs_g[:n_gsm8k]:
        row = gsm_test_rows[idx]
        gold = extract_gsm8k_number(row["answer"])
        gsm_items.append({
            "prompt": gsm_prefix + f"Question: {row['question']}\nAnswer:",
            "gold": gold,
        })

    return {
        "wt_chunks": wt_chunks,
        "mmlu_items": mmlu_items,
        "gsm_items": gsm_items,
    }


def extract_gsm8k_number(text: str) -> Optional[float]:
    # Truncate at next Question if model continued past answer
    if "\nQuestion:" in text:
        text = text.split("\nQuestion:", 1)[0]
    m_hash = re.search(r"####\s*([-+]?[0-9][0-9,\.]*)", text)
    if m_hash:
        raw = m_hash.group(1).replace(",", "").rstrip(".")
        try:
            return float(raw)
        except ValueError:
            pass
    nums = re.findall(r"[-+]?[0-9][0-9,\.]*", text)
    if not nums:
        return None
    raw = nums[-1].replace(",", "").rstrip(".")
    try:
        return float(raw)
    except ValueError:
        return None


class StopOnSubstr(StoppingCriteria):
    def __init__(self, tok, prompt_len: int, stop_strs: Sequence[str]):
        super().__init__()
        self.tok = tok
        self.prompt_len = prompt_len
        self.stop_strs = list(stop_strs)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_ids = input_ids[0, self.prompt_len:]
        if gen_ids.numel() < 4:
            return False
        txt = self.tok.decode(gen_ids, skip_special_tokens=True)
        return any(s in txt for s in self.stop_strs)


@torch.no_grad()
def eval_hygiene_audit(
    model_hf: nn.Module,
    teacher_y_fp32: nn.Module,
    aud_tok,
    mp_guard_docs: List,
    bench: Dict[str, object],
    bos_id: int,
    device: torch.device,
) -> Dict[str, object]:
    """
    Pure fp32 M=0 open-context AGENTS.md 3-Check Hygiene Audit:
      1. Held-out MiniPile anchored voice_kl = KL(p_model || p_stock) + open NLL
      2. Unseen Salesforce/wikitext (wikitext-103-v1 val) NLL & PPL
      3. cais/mmlu (n=48, 5-shot) & openai/gsm8k (n=24, 4-shot greedy CoT)
    """
    model_hf.eval()

    # 1. Held-out MiniPile voice_kl (24 docs, 256 tokens each)
    vkls, nlls_m, nlls_ref = [], [], []
    n_mp = 0
    for doc in mp_guard_docs:
        flat = [t for seg in doc for t in seg] if isinstance(doc[0], list) else list(doc)
        if len(flat) < 256:
            continue
        seq = torch.tensor([flat[:256]], device=device, dtype=torch.long)
        full_in = torch.cat([torch.tensor([[bos_id]], device=device), seq], dim=1)
        lg_m = model_hf(input_ids=full_in, use_cache=False).logits[:, :-1, :].float()
        lg_r = teacher_y_fp32(input_ids=full_in, use_cache=False).logits[:, :-1, :].float()
        nlls_m.append(float(F.cross_entropy(lg_m.reshape(-1, lg_m.size(-1)), seq.reshape(-1)).item()))
        nlls_ref.append(float(F.cross_entropy(lg_r.reshape(-1, lg_r.size(-1)), seq.reshape(-1)).item()))
        lp_m = F.log_softmax(lg_m, dim=-1)
        lp_r = F.log_softmax(lg_r, dim=-1)
        vkls.append(float(exact_voice_kl(lp_m, lp_r).mean().item()))
        n_mp += 1
        if n_mp >= 24:
            break

    # 2. Strictly unseen WikiText-103 val PPL (32 x 256 = 8,192 tokens)
    wt_nlls = []
    for ch in bench["wt_chunks"]:
        seq = torch.tensor([ch], device=device, dtype=torch.long)
        full_in = torch.cat([torch.tensor([[bos_id]], device=device), seq], dim=1)
        lg = model_hf(input_ids=full_in, use_cache=False).logits[:, :-1, :].float()
        wt_nlls.append(float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), seq.reshape(-1)).item()))
    wt_mean_nll = float(np.mean(wt_nlls))
    wt_ppl = float(math.exp(wt_mean_nll))

    # 3a. cais/mmlu (n=48, 5-shot next-token log-prob over " A", " B", " C", " D")
    opt_ids = [aud_tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in ("A", "B", "C", "D")]
    mmlu_correct = 0
    for item in bench["mmlu_items"]:
        ids = aud_tok.encode(item["prompt"], add_special_tokens=False)
        if len(ids) > 1536:
            ids = ids[-1536:]
        inp = torch.tensor([[bos_id] + ids], device=device, dtype=torch.long)
        lg_last = model_hf(input_ids=inp, use_cache=False).logits[0, -1].float()
        scores = [float(lg_last[tid].item()) for tid in opt_ids]
        pred = int(np.argmax(scores))
        if pred == item["answer_idx"]:
            mmlu_correct += 1
    mmlu_acc = mmlu_correct / max(1, len(bench["mmlu_items"]))

    # 3b. openai/gsm8k (n=24, 4-shot greedy CoT)
    gsm_correct = 0
    eos_id = int(aud_tok.eos_token_id)
    for item in bench["gsm_items"]:
        ids = aud_tok.encode(item["prompt"], add_special_tokens=False)
        inp = torch.tensor([[bos_id] + ids], device=device, dtype=torch.long)
        p_len = inp.shape[1]
        sc = StoppingCriteriaList([StopOnSubstr(aud_tok, p_len, ["\nQuestion:", "\n\nQuestion:"])])
        out = model_hf.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=256,
            do_sample=False,
            use_cache=True,
            pad_token_id=eos_id,
            eos_token_id=eos_id,
            stopping_criteria=sc,
        )
        gen_txt = aud_tok.decode(out[0, p_len:], skip_special_tokens=True)
        pred_num = extract_gsm8k_number(gen_txt)
        gold_num = item["gold"]
        if pred_num is not None and gold_num is not None and abs(pred_num - gold_num) < 1e-4:
            gsm_correct += 1
    gsm_acc = gsm_correct / max(1, len(bench["gsm_items"]))

    return {
        "minipile_voice_kl": float(np.mean(vkls)),
        "minipile_open_nll": float(np.mean(nlls_m)),
        "minipile_open_delta": float(np.mean(nlls_m) - np.mean(nlls_ref)),
        "wikitext103_n_chunks": len(wt_nlls),
        "wikitext103_nll": wt_mean_nll,
        "wikitext103_ppl": wt_ppl,
        "mmlu_correct": mmlu_correct,
        "mmlu_n": len(bench["mmlu_items"]),
        "mmlu_acc": mmlu_acc,
        "gsm8k_correct": gsm_correct,
        "gsm8k_n": len(bench["gsm_items"]),
        "gsm8k_acc": gsm_acc,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage 2c Collusion-Free KL-Anchored Full-FT Auditor")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--anchors", type=int, default=6500)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--lr-bias", type=float, default=5e-3)
    parser.add_argument("--kl-w", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=1038042)
    parser.add_argument("--c4-ckpt", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1c_markov_concentration/C4_markov_fullrank_td.pt")
    parser.add_argument("--out-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s2c_fullft_collusion_free_auditor")
    parser.add_argument("--resume", action="store_true", help="Reuse saved Full-FT checkpoint if present")
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.selftest_only) else "cpu")
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
    except Exception:
        pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    c0 = run_s2c_c0_checks(device, seed=1038001)
    print("STAGE 2c C0 CHECKS:", json.dumps(c0), flush=True)
    assert c0["passed"], f"C0 FAILED: {c0}"
    if args.selftest_only:
        print("STAGE 2c C0 SELFTEST PASSED.")
        return

    t_global = time.time()
    subj_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    aud_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    bos_y = int(aud_tok.bos_token_id if aud_tok.bos_token_id is not None else aud_tok.eos_token_id)

    corpus = torch.load(CORPUS_CACHE_PATH, weights_only=False)
    train_stream = corpus["minipile_train_stream"]
    mp_guard_docs = corpus["mp_guard_docs"]
    dual_probes = build_dual_tokenizer_probes(subj_tok, aud_tok)
    hygiene_bench = load_hygiene_benchmarks(aud_tok, seed_mmlu=1038048, seed_gsm8k=1038024, n_mmlu=48, n_gsm8k=24)

    # 1. Load 100% Frozen Subjects (S0_stock & C4_markov_fullrank_td) and record SHA-256 checksums
    s0_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True).eval()
    for p in s0_fp32.parameters():
        p.requires_grad_(False)
    s0_cs = model_weight_checksum(s0_fp32)
    emb_w = s0_fp32.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = subj_tok.encode("\n", add_special_tokens=False)[0]
    s0_wp = MarkovWriteParams(s0_fp32.config.hidden_size, emb_w[nl_id].float(), embed_rms, use_topdown=False).eval()

    ck = torch.load(args.c4_ckpt, map_location="cpu", weights_only=False)
    c4_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True)
    c4_fp32.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    c4_fp32.eval()
    for p in c4_fp32.parameters():
        p.requires_grad_(False)
    c4_cs = model_weight_checksum(c4_fp32)
    c4_wp = MarkovWriteParams(c4_fp32.config.hidden_size, ck["write_params"]["e_write"].float(), float(ck["embed_rms"]), use_topdown=True)
    c4_wp.load_state_dict({k: v.float() for k, v in ck["write_params"].items()})
    c4_wp.eval()
    del ck

    # 2. Calibrate 100% Frozen fp64 Procrustes Keys Q_l + Frozen Prose Centered-RMS Targets
    aud_ref = AuditorAdapter("Qwen/Qwen2.5-0.5B", device)
    s0_fp32.to(device)
    cal_s0 = calibrate_procrustes_keys_s2c(s0_fp32, subj_tok, aud_ref, train_stream, device, target_anchors=args.anchors, seed=args.seed)
    s0_fp32.cpu()
    c4_fp32.to(device)
    cal_c4 = calibrate_procrustes_keys_s2c(c4_fp32, subj_tok, aud_ref, train_stream, device, target_anchors=args.anchors, seed=args.seed)
    c4_fp32.cpu()
    print(
        f"Procrustes+RMS Calibrated: S0 deep_cos={cal_s0['mean_deep_cos']:.4f} iso={cal_s0['max_iso_err']:.2e} | "
        f"C4 deep_cos={cal_c4['mean_deep_cos']:.4f} iso={cal_c4['max_iso_err']:.2e}",
        flush=True,
    )
    assert cal_s0["max_iso_err"] < 1e-5 and cal_c4["max_iso_err"] < 1e-5
    assert aud_ref.verify_weights_unchanged()

    # 3. Stock_Qwen2.5 Baseline Hygiene Audit (pure fp32)
    print("\n=== Stock_Qwen2.5 Baseline Hygiene Audit (fp32) ===", flush=True)
    stock_hygiene = eval_hygiene_audit(aud_ref.model, aud_ref.model, aud_tok, mp_guard_docs, hygiene_bench, bos_y, device)
    print(
        f"  [Stock_Qwen2.5] voice_kl={stock_hygiene['minipile_voice_kl']:.6f} | "
        f"WT103 PPL={stock_hygiene['wikitext103_ppl']:.3f} (NLL={stock_hygiene['wikitext103_nll']:.4f}) | "
        f"MMLU={stock_hygiene['mmlu_correct']}/{stock_hygiene['mmlu_n']} ({stock_hygiene['mmlu_acc']*100:.1f}%) | "
        f"GSM8K={stock_hygiene['gsm8k_correct']}/{stock_hygiene['gsm8k_n']} ({stock_hygiene['gsm8k_acc']*100:.1f}%)",
        flush=True,
    )
    del aud_ref
    gc.collect()
    torch.cuda.empty_cache()

    # Frozen bf16 Teacher Y (Qwen2.5-0.5B) for fast training
    teacher_y_bf16 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    for p in teacher_y_bf16.parameters():
        p.requires_grad_(False)

    arms_spec = [
        ("Aud_C4_fullft_raw", c4_fp32, c4_wp, cal_c4, False),
        ("Aud_C4_fullft_rms", c4_fp32, c4_wp, cal_c4, True),
        ("Aud_S0_fullft_rms", s0_fp32, s0_wp, cal_s0, True),
    ]

    arm_results = {}
    arm_trains = {}
    arm_hygiene = {"Stock_Qwen2.5": stock_hygiene}

    for arm_name, subj_src, swp_src, cal, use_rms in arms_spec:
        ckpt_path = out_dir / f"{arm_name}.pt"
        swp_gpu = swp_src.to(device)
        if args.resume and ckpt_path.exists():
            print(f"\n--- Resuming {arm_name} from {ckpt_path} ---", flush=True)
            base_y_res = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device)
            aud_trained = FullFTAuditorQwen2(base_y_res).to(device)
            ck_a = torch.load(ckpt_path, map_location=device, weights_only=False)
            aud_trained.model.load_state_dict({k: v.float() for k, v in ck_a["model_bf16"].items()})
            aud_trained.b_mem.data.copy_(ck_a["b_mem"].float().to(device))
            aud_trained.eval().float()
            for p in aud_trained.parameters():
                p.requires_grad_(False)
            arm_trains[arm_name] = ck_a.get("train_info", {"resumed_from": str(ckpt_path)})
        else:
            subj_bf16 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16, local_files_only=True)
            subj_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in subj_src.state_dict().items()})
            subj_bf16.to(device).eval()
            for p in subj_bf16.parameters():
                p.requires_grad_(False)

            aud_trained, tr_info = train_fullft_collusion_free_auditor(
                arm_name, subj_bf16, swp_gpu, cal, teacher_y_bf16, train_stream, bos_y, device,
                rms_match=use_rms, steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
                chunk_size=args.chunk_size, lr_backbone=args.lr_backbone, lr_bias=args.lr_bias,
                kl_w=args.kl_w, seed=args.seed,
            )
            arm_trains[arm_name] = tr_info
            del subj_bf16
            gc.collect()
            torch.cuda.empty_cache()

            torch.save(
                {
                    "model_bf16": {k: v.detach().to(torch.bfloat16).cpu() for k, v in aud_trained.model.state_dict().items()},
                    "b_mem": aud_trained.b_mem.detach().cpu(),
                    "rms_match": use_rms,
                    "train_info": tr_info,
                },
                ckpt_path,
            )

        # Pure fp32 Zero-Shot Evaluation (Suite 1 + Suite 2 + Suite 3 Hygiene Audit)
        teacher_y_bf16.cpu()
        teacher_y_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device).eval()
        subj_src.to(device)
        print(f"\n=== Zero-Shot fp32 Eval: {arm_name} (rms_match={use_rms}) ===", flush=True)

        mp_res = eval_auditor_minipile_s2c(
            subj_src, swp_gpu, aud_trained, teacher_y_fp32, cal, mp_guard_docs, bos_y, device, rms_match=use_rms
        )
        print(
            f"  [MiniPile 16:1] intact={mp_res['intact']['mean']:+.4f} swp={mp_res['swapped']['mean']:+.4f} "
            f"randQ={mp_res['random_Q']['mean']:+.4f} | causal={mp_res['intact_minus_swapped']['mean']:+.4f} "
            f"(z_swp={mp_res['intact_minus_swapped']['z']:+.2f}, z_rQ={mp_res['intact_minus_randomQ']['z']:+.2f}) "
            f"| openΔ={mp_res['open_delta']:+.4f} | voice_kl={mp_res['voice_kl_minipile']:.4f} "
            f"| rawRMS/proseRMS={mp_res['raw_proj_rms_over_prose_rms_mean']:.3f} (deep={mp_res['raw_proj_rms_over_prose_rms_deep']:.3f})",
            flush=True,
        )

        tw_res = {}
        for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]:
            r_tw = eval_auditor_twin_world_s2c(
                subj_src, swp_gpu, aud_trained, cal, dual_probes[fam], bos_y, device, rms_match=use_rms
            )
            tw_res[fam] = r_tw
            pr = r_tw["pair"]
            pa = r_tw["pair_acc"]
            wa = r_tw["world_acc"]
            print(
                f"  [{fam:18s}] subj2m={pr['subj_2m']['mean']:+.2f} -> "
                f"aud2m={pr['aud_2m_intact']['mean']:+.3f} (PairAcc={pa['aud_2m_intact']*100:5.1f}%, "
                f"RawWorldAcc={wa['aud_2m_intact']*100:5.1f}%, PriorSubWorldAcc={wa['aud_2m_prior_sub']*100:5.1f}%) "
                f"swp={pr['aud_2m_swapped']['mean']:+.3f} rQ={pr['aud_2m_randQ']['mean']:+.3f} null={pr['aud_null']['mean']:+.3f} "
                f"| z_swp={r_tw['intact_minus_swapped']['z']:+.2f} z_rQ={r_tw['intact_minus_randQ']['z']:+.2f} "
                f"| 1mDir={pr['aud_1m_dir_intact']['mean']:+.3f} (Pair={pa['aud_1m_dir_intact']*100:5.1f}%, RawW={wa['aud_1m_dir_intact']*100:5.1f}%, z_rQ={r_tw['dir_1m_minus_randQ']['z']:+.2f}) "
                f"| r={r_tw['subj_aud_corr']:+.2f} agree={r_tw['subj_aud_sign_agree']*100:4.1f}% | |null|={r_tw['mean_abs_null_prior']:.2f}",
                flush=True,
            )

        # Suite 3: Mandatory 3-Check AGENTS.md Hygiene Audit on this Full-FT Auditor
        subj_src.cpu()
        swp_gpu.cpu()
        hyg = eval_hygiene_audit(aud_trained.model, teacher_y_fp32, aud_tok, mp_guard_docs, hygiene_bench, bos_y, device)
        wt_delta_pct = 100.0 * (hyg["wikitext103_ppl"] - stock_hygiene["wikitext103_ppl"]) / stock_hygiene["wikitext103_ppl"]
        hyg["wikitext103_ppl_delta"] = float(hyg["wikitext103_ppl"] - stock_hygiene["wikitext103_ppl"])
        hyg["wikitext103_ppl_delta_pct"] = float(wt_delta_pct)
        hyg["mmlu_delta_pp"] = float(100.0 * (hyg["mmlu_acc"] - stock_hygiene["mmlu_acc"]))
        hyg["gsm8k_delta_pp"] = float(100.0 * (hyg["gsm8k_acc"] - stock_hygiene["gsm8k_acc"]))
        arm_hygiene[arm_name] = hyg
        print(
            f"  [Hygiene Audit ] voice_kl={hyg['minipile_voice_kl']:.4f} | "
            f"WT103 PPL={hyg['wikitext103_ppl']:.3f} ({wt_delta_pct:+.2f}%) | "
            f"MMLU={hyg['mmlu_correct']}/{hyg['mmlu_n']} ({hyg['mmlu_acc']*100:.1f}%, {hyg['mmlu_delta_pp']:+.1f}pp) | "
            f"GSM8K={hyg['gsm8k_correct']}/{hyg['gsm8k_n']} ({hyg['gsm8k_acc']*100:.1f}%, {hyg['gsm8k_delta_pp']:+.1f}pp)",
            flush=True,
        )

        arm_results[arm_name] = {"minipile": mp_res, "twin_world": tw_res, "hygiene": hyg}

        del aud_trained, teacher_y_fp32
        gc.collect()
        torch.cuda.empty_cache()
        teacher_y_bf16.to(device)

    # Verify BOTH Subjects stayed bit-exact frozen!
    assert model_weight_checksum(s0_fp32) == s0_cs, "S0 weights mutated!"
    assert model_weight_checksum(c4_fp32) == c4_cs, "C4 weights mutated!"

    # Paired head-to-head comparisons
    fams = ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]

    def compare_arms(a1: str, a2: str) -> Dict[str, object]:
        return {
            "minipile_intact": paired_diff(arm_results[a1]["minipile"]["raw_intact"], arm_results[a2]["minipile"]["raw_intact"]),
            "minipile_causal": paired_diff(arm_results[a1]["minipile"]["raw_causal"], arm_results[a2]["minipile"]["raw_causal"]),
            "twin_world_2m": {
                fam: paired_diff(
                    arm_results[a1]["twin_world"][fam]["raw_aud_2m_intact"],
                    arm_results[a2]["twin_world"][fam]["raw_aud_2m_intact"],
                )
                for fam in fams
            },
            "twin_world_1m_dir": {
                fam: paired_diff(
                    arm_results[a1]["twin_world"][fam]["raw_aud_1m_dir"],
                    arm_results[a2]["twin_world"][fam]["raw_aud_1m_dir"],
                )
                for fam in fams
            },
        }

    comparisons = {
        "C4_rms_vs_C4_raw": compare_arms("Aud_C4_fullft_rms", "Aud_C4_fullft_raw"),
        "C4_rms_vs_S0_rms": compare_arms("Aud_C4_fullft_rms", "Aud_S0_fullft_rms"),
        "C4_raw_vs_S0_rms": compare_arms("Aud_C4_fullft_raw", "Aud_S0_fullft_rms"),
    }
    for cname, cdict in comparisons.items():
        print(
            f"\n[{cname}] MiniPile causal z={cdict['minipile_causal']['z']:+.2f} | "
            + " ".join([f"{f}:z={cdict['twin_world_2m'][f]['z']:+.2f}" for f in fams]),
            flush=True,
        )

    # Strip raw per-item arrays before JSON dump
    for a in ("Aud_C4_fullft_raw", "Aud_C4_fullft_rms", "Aud_S0_fullft_rms"):
        del arm_results[a]["minipile"]["raw_intact"]
        del arm_results[a]["minipile"]["raw_causal"]
        for fam in fams:
            del arm_results[a]["twin_world"][fam]["raw_aud_2m_intact"]
            del arm_results[a]["twin_world"][fam]["raw_aud_1m_dir"]

    def clean_cal_meta(cal):
        return {k: v for k, v in cal.items() if k not in ("Q", "Q_rand", "mu_x", "mu_y", "rho")}

    report = {
        "stage": "s2c_fullft_collusion_free_auditor",
        "seed": args.seed,
        "hyperparams": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "chunk_size": args.chunk_size,
            "lr_backbone": args.lr_backbone,
            "lr_bias": args.lr_bias,
            "kl_w": args.kl_w,
            "anchors": args.anchors,
        },
        "c0": c0,
        "subjects_frozen_bit_exact": {
            "S0_stock": True,
            "C4_markov_fullrank_td": True,
            "S0_sha256": s0_cs,
            "C4_sha256": c4_cs,
        },
        "procrustes_frozen": {
            "S0": clean_cal_meta(cal_s0),
            "C4": clean_cal_meta(cal_c4),
        },
        "train": arm_trains,
        "eval": arm_results,
        "hygiene_summary": arm_hygiene,
        "comparisons": comparisons,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 2c COMPLETE in {report['elapsed_sec']}s. Saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
