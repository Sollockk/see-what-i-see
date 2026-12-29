#!/usr/bin/env python3
"""
Stage 2 — "See What I See": Strictly Observational Self-Lens & Zero-Shot
Cross-Model Frozen Procrustes Auditor

Tests whether an independent, 100% frozen Auditor model (Qwen2.5-0.5B and
cross-tokenizer gpt2-large) can read the causal construal inside C4_markov_fullrank_td's
compressed bottleneck moments through a frozen isometric orthogonal Procrustes key Q_l
(ZERO raw tokens crossing, ZERO learned translator heads, ZERO Auditor fine-tuning),
compared directly against auditing untouched S0_stock.

Suites:
  1. Platonic Alignment & Held-Out MiniPile Cross-Model R_matter (intact / swapped / random_Q)
  2. Zero-Shot Cross-Model Twin-World Construal Auditing (U0, U1_who, U1_old, U3)
     + Subject-to-Auditor Causal Transplant Correlation & Sign Agreement
  3. Strictly Observational Self-Lens <swis_trace> (Plausibility-Masked CDG)
     + Offline Readout Sufficiency R_sub on memory-OFF S0_stock (intact vs swapped vs null)

Strict Observational Purity: weights_unchanged = True verified on Subject & both Auditors.
"""

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as q2_apply_rope, repeat_kv as q2_repeat_kv
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as q3_apply_rope, repeat_kv as q3_repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import (  # noqa: E402
    ADJECTIVES,
    DOC_NOUNS,
    FEMALE_NAMES,
    LOCATIONS,
    MALE_NAMES,
    OBJECTS,
    OPTION_PAIRS,
    U0_SCENARIOS,
    U3_NEUTRAL_CONTEXTS,
    U3_NOUNS,
    TwinWorldPair,
    paired_diff,
    single_token_id,
    summarize,
)
from s1b_trained_concentration import CORPUS_CACHE_PATH  # noqa: E402
from s1c_markov_concentration import MarkovWriteParams  # noqa: E402


# ---------------------------------------------------------------------------
# Weight Checksum Utility (Observational Purity Guarantee)
# ---------------------------------------------------------------------------

def model_weight_checksum(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        arr = p.detach().float().cpu()
        s = f"{name}:{tuple(arr.shape)}:{arr.sum().item():.10e}:{arr.norm().item():.10e}"
        h.update(s.encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Subject (Qwen3) Native Forward Returning Pre-Attention Residual States
# ---------------------------------------------------------------------------

@torch.no_grad()
def qwen3_forward_with_pre_attn(
    model: nn.Module,
    x_in: torch.Tensor,                      # [B, T_new, D]
    store_K: Optional[torch.Tensor],         # [L, B, n_kv, M, hd] pre-RoPE
    store_V: Optional[torch.Tensor],         # [L, B, n_kv, M, hd]
    new_pos_start: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """
    Exact Qwen3 forward returning:
      - h_norm: [B, T_new, D]
      - K_out : [L, B, n_kv, T_new, hd] (pre-RoPE)
      - V_out : [L, B, n_kv, T_new, hd]
      - pre_attn_x: list of L tensors [B, T_new, D] (exact input to lay.input_layernorm!)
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

    base_mask = None
    use_is_causal = (M == 0 and T_new > 1)
    if M > 0 and T_new > 1:
        m_st = torch.ones((T_new, M), dtype=torch.bool, device=dev)
        m_loc = torch.tril(torch.ones((T_new, T_new), dtype=torch.bool, device=dev))
        base_mask = torch.cat([m_st, m_loc], dim=1).view(1, 1, T_new, M + T_new)

    x = x_in
    k_list, v_list, pre_x_list = [], [], []
    for l_idx in range(L):
        lay = layers[l_idx]
        a = lay.self_attn
        pre_x_list.append(x)
        h = lay.input_layernorm(x)
        q_nope = a.q_norm(a.q_proj(h).view(B, T_new, n_q, hd)).transpose(1, 2)
        k_pre = a.k_norm(a.k_proj(h).view(B, T_new, n_kv, hd)).transpose(1, 2)
        v_new = a.v_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)
        q_rot, k_rot = q3_apply_rope(q_nope, k_pre, cos_new, sin_new)

        if M == 0:
            o = F.scaled_dot_product_attention(
                q_rot, q3_repeat_kv(k_rot, n_rep), q3_repeat_kv(v_new, n_rep),
                attn_mask=None, dropout_p=0.0, is_causal=use_is_causal, scale=float(a.scaling),
            )
        else:
            k_st_rot = (store_K[l_idx] * cos_st.unsqueeze(1)) + (
                torch.cat([-store_K[l_idx][..., hd // 2:], store_K[l_idx][..., :hd // 2]], dim=-1) * sin_st.unsqueeze(1)
            )
            k_cat = torch.cat([k_st_rot, k_rot], dim=2)
            v_cat = torch.cat([store_V[l_idx], v_new], dim=2)
            o = F.scaled_dot_product_attention(
                q_rot, q3_repeat_kv(k_cat, n_rep), q3_repeat_kv(v_cat, n_rep),
                attn_mask=base_mask, dropout_p=0.0, is_causal=False, scale=float(a.scaling),
            )
        o = o.transpose(1, 2).contiguous().view(B, T_new, n_q * hd)
        x = x + a.o_proj(o)
        x = x + lay.mlp(lay.post_attention_layernorm(x))
        k_list.append(k_pre)
        v_list.append(v_new)

    return inner.norm(x), torch.stack(k_list, dim=0), torch.stack(v_list, dim=0), pre_x_list


@torch.no_grad()
def subject_write_moment_with_pre_x(
    model: nn.Module,
    wp: MarkovWriteParams,
    x_clause: torch.Tensor,
    store_K: torch.Tensor,
    store_V: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Run Subject write act and return (K_m [L,1,nkv,1,hd], V_m, pre_attn_x_m [L tensors of [D]])."""
    M = int(store_K.shape[3])
    C = int(x_clause.shape[1])
    if not wp.use_topdown:
        w_emb = wp.make_write_emb(1, x_clause.dtype, h_top_end=None)
        x_cat = torch.cat([x_clause, w_emb], dim=1)
        _, ko, vo, pre_x = qwen3_forward_with_pre_attn(model, x_cat, store_K, store_V, new_pos_start=M)
        return ko[:, :, :, -1:, :], vo[:, :, :, -1:, :], [p[0, -1, :].detach() for p in pre_x]
    else:
        hn_c, kc, vc, _ = qwen3_forward_with_pre_attn(model, x_clause, store_K, store_V, new_pos_start=M)
        x_w = wp.make_write_emb(1, x_clause.dtype, h_top_end=hn_c[:, -1:, :])
        sk_all = torch.cat([store_K, kc], dim=3)
        sv_all = torch.cat([store_V, vc], dim=3)
        _, kw, vw, pre_x = qwen3_forward_with_pre_attn(model, x_w, sk_all, sv_all, new_pos_start=M + C)
        return kw, vw, [p[0, -1, :].detach() for p in pre_x]


# ---------------------------------------------------------------------------
# Auditor Native Adapters (Qwen2.5 & GPT-2 Large) — Zero Learned Params!
# ---------------------------------------------------------------------------

class AuditorAdapter:
    def __init__(self, model_name: str, device: torch.device):
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float32, local_files_only=True
        ).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.arch = "qwen2" if hasattr(self.model, "model") else "gpt2"
        if self.arch == "qwen2":
            self.num_layers = len(self.model.model.layers)
            self.hidden_size = int(self.model.config.hidden_size)
        else:
            self.num_layers = len(self.model.transformer.h)
            self.hidden_size = int(self.model.config.n_embd)
        self.bos_id = int(
            self.tokenizer.bos_token_id
            if self.tokenizer.bos_token_id is not None
            else self.tokenizer.eos_token_id
        )
        self.checksum_start = model_weight_checksum(self.model)

    def verify_weights_unchanged(self) -> bool:
        return model_weight_checksum(self.model) == self.checksum_start

    @torch.no_grad()
    def project_external_residuals_to_kv(
        self,
        ext_pre_x: List[torch.Tensor],  # list of L_Y tensors [1, M_ext, D_Y]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Project rotated Subject residual states through the Auditor's OWN untouched
        native layernorm + K/V projections (pre-RoPE for Qwen2, direct for GPT-2).
        """
        k_list, v_list = [], []
        if self.arch == "qwen2":
            cfg = self.model.config
            n_kv = int(cfg.num_key_value_heads)
            hd = self.hidden_size // int(cfg.num_attention_heads)
            for l_idx, lay in enumerate(self.model.model.layers):
                x_m = ext_pre_x[l_idx]  # [1, M_ext, D_Y]
                M_e = x_m.shape[1]
                h = lay.input_layernorm(x_m)
                k = lay.self_attn.k_proj(h).view(1, M_e, n_kv, hd).transpose(1, 2)
                v = lay.self_attn.v_proj(h).view(1, M_e, n_kv, hd).transpose(1, 2)
                k_list.append(k)
                v_list.append(v)
        else:
            cfg = self.model.config
            n_h = int(cfg.n_head)
            hd = self.hidden_size // n_h
            for l_idx, block in enumerate(self.model.transformer.h):
                x_m = ext_pre_x[l_idx]  # [1, M_ext, D_Y]
                M_e = x_m.shape[1]
                h = block.ln_1(x_m)
                qkv = block.attn.c_attn(h)
                _, k, v = qkv.split(self.hidden_size, dim=2)
                k = k.view(1, M_e, n_h, hd).transpose(1, 2)
                v = v.view(1, M_e, n_h, hd).transpose(1, 2)
                k_list.append(k)
                v_list.append(v)
        return k_list, v_list

    @torch.no_grad()
    def forward_with_kv(
        self,
        input_ids: torch.Tensor,                           # [1, T_new]
        store_K: Optional[List[torch.Tensor]] = None,      # list of L_Y [1, n_kv, M, hd]
        store_V: Optional[List[torch.Tensor]] = None,
        new_pos_start: int = 0,
        return_pre_x: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], Optional[List[torch.Tensor]]]:
        """
        Exact native forward for Qwen2.5 or GPT-2 with optional external KV slots at positions 0..M-1.
        Returns (logits [1, T_new, V], K_out_list, V_out_list, [optional pre_attn_x_list]).
        """
        B, T_new = input_ids.shape
        dev = input_ids.device
        M = int(store_K[0].shape[2]) if (store_K is not None and len(store_K) > 0 and store_K[0].shape[2] > 0) else 0

        base_mask = None
        use_is_causal = (M == 0 and T_new > 1)
        if M > 0 and T_new > 1:
            m_st = torch.ones((T_new, M), dtype=torch.bool, device=dev)
            m_loc = torch.tril(torch.ones((T_new, T_new), dtype=torch.bool, device=dev))
            base_mask = torch.cat([m_st, m_loc], dim=1).view(1, 1, T_new, M + T_new)

        k_out, v_out = [], []
        pre_x = [] if return_pre_x else None

        if self.arch == "qwen2":
            inner = self.model.model
            cfg = self.model.config
            n_q = int(cfg.num_attention_heads)
            n_kv = int(cfg.num_key_value_heads)
            n_rep = n_q // n_kv
            hd = self.hidden_size // n_q

            x = inner.embed_tokens(input_ids)
            pos_new = torch.arange(new_pos_start, new_pos_start + T_new, device=dev, dtype=torch.long).unsqueeze(0)
            cos_new, sin_new = inner.rotary_emb(x, pos_new)
            cos_st = sin_st = None
            if M > 0:
                pos_st = torch.arange(0, M, device=dev, dtype=torch.long).unsqueeze(0)
                cos_st, sin_st = inner.rotary_emb(x, pos_st)

            for l_idx, lay in enumerate(inner.layers):
                a = lay.self_attn
                if return_pre_x:
                    pre_x.append(x)
                h = lay.input_layernorm(x)
                q_nope = a.q_proj(h).view(B, T_new, n_q, hd).transpose(1, 2)
                k_pre = a.k_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)
                v_new = a.v_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)
                q_rot, k_rot = q2_apply_rope(q_nope, k_pre, cos_new, sin_new)
                if M == 0:
                    o = F.scaled_dot_product_attention(
                        q_rot, q2_repeat_kv(k_rot, n_rep), q2_repeat_kv(v_new, n_rep),
                        attn_mask=None, dropout_p=0.0, is_causal=use_is_causal, scale=float(a.scaling),
                    )
                else:
                    kst = store_K[l_idx]
                    k_st_rot = (kst * cos_st.unsqueeze(1)) + (
                        torch.cat([-kst[..., hd // 2:], kst[..., :hd // 2]], dim=-1) * sin_st.unsqueeze(1)
                    )
                    k_cat = torch.cat([k_st_rot, k_rot], dim=2)
                    v_cat = torch.cat([store_V[l_idx], v_new], dim=2)
                    o = F.scaled_dot_product_attention(
                        q_rot, q2_repeat_kv(k_cat, n_rep), q2_repeat_kv(v_cat, n_rep),
                        attn_mask=base_mask, dropout_p=0.0, is_causal=False, scale=float(a.scaling),
                    )
                o = o.transpose(1, 2).contiguous().view(B, T_new, n_q * hd)
                x = x + a.o_proj(o)
                x = x + lay.mlp(lay.post_attention_layernorm(x))
                k_out.append(k_pre)
                v_out.append(v_new)
            logits = self.model.lm_head(inner.norm(x))
            return logits, k_out, v_out, pre_x
        else:
            tr = self.model.transformer
            cfg = self.model.config
            n_h = int(cfg.n_head)
            hd = self.hidden_size // n_h
            scale = 1.0 / math.sqrt(float(hd))

            pos_new = torch.arange(new_pos_start, new_pos_start + T_new, device=dev, dtype=torch.long).unsqueeze(0)
            x = tr.wte(input_ids) + tr.wpe(pos_new)

            for l_idx, block in enumerate(tr.h):
                if return_pre_x:
                    pre_x.append(x)
                h = block.ln_1(x)
                q, k, v = block.attn.c_attn(h).split(self.hidden_size, dim=2)
                q = q.view(B, T_new, n_h, hd).transpose(1, 2)
                k = k.view(B, T_new, n_h, hd).transpose(1, 2)
                v = v.view(B, T_new, n_h, hd).transpose(1, 2)
                if M == 0:
                    o = F.scaled_dot_product_attention(
                        q, k, v, attn_mask=None, dropout_p=0.0, is_causal=use_is_causal, scale=scale
                    )
                else:
                    k_cat = torch.cat([store_K[l_idx], k], dim=2)
                    v_cat = torch.cat([store_V[l_idx], v], dim=2)
                    o = F.scaled_dot_product_attention(
                        q, k_cat, v_cat, attn_mask=base_mask, dropout_p=0.0, is_causal=False, scale=scale
                    )
                o = o.transpose(1, 2).contiguous().view(B, T_new, self.hidden_size)
                x = x + block.attn.c_proj(o)
                x = x + block.mlp(block.ln_2(x))
                k_out.append(k)
                v_out.append(v)
            logits = self.model.lm_head(tr.ln_f(x))
            return logits, k_out, v_out, pre_x


# ---------------------------------------------------------------------------
# Unsupervised Overdetermined Orthogonal Procrustes Key Calibration
# ---------------------------------------------------------------------------

def align_word_end_indices(
    text: str,
    tok_x,
    tok_y,
    max_words: int = 160,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """
    Tokenize word-by-word in both tok_x and tok_y and return:
      (ids_x, ids_y, word_end_idx_x, word_end_idx_y)
    where word_end_idx_x[k] and word_end_idx_y[k] are exact corresponding word-end token indices.
    """
    words = text.split()
    if len(words) < 20:
        return [], [], [], []
    words = words[:max_words]
    ids_x, ids_y = [], []
    ends_x, ends_y = [], []
    for wi, w in enumerate(words):
        piece = w if wi == 0 else (" " + w)
        px = tok_x.encode(piece, add_special_tokens=False)
        py = tok_y.encode(piece, add_special_tokens=False)
        if len(px) == 0 or len(py) == 0:
            continue
        ids_x.extend(px)
        ids_y.extend(py)
        ends_x.append(len(ids_x) - 1)
        ends_y.append(len(ids_y) - 1)
    return ids_x, ids_y, ends_x, ends_y


@torch.no_grad()
def calibrate_procrustes_keys(
    subj_model: nn.Module,
    subj_tok,
    auditor: AuditorAdapter,
    train_stream: List[int],
    device: torch.device,
    target_anchors: int = 6500,
    seed: int = 20261228,
) -> Dict[str, object]:
    """
    Unsupervised full-rank overdetermined Orthogonal Procrustes calibration from Subject X
    to Auditor Y strictly on MiniPile training text (zero QA/Twin-World overlap!).
    Returns per-Auditor-layer keys: Q_l [D_Y, D_X], mu_x [D_X], mu_y [D_Y], rho_l, layer_map,
    plus random orthogonal control Q_rand_l and exact Platonic cosine curve.
    """
    t0 = time.time()
    L_X = len(subj_model.model.layers)
    L_Y = auditor.num_layers
    D_X = int(subj_model.config.hidden_size)
    D_Y = auditor.hidden_size
    subj_bos = int(subj_tok.bos_token_id if subj_tok.bos_token_id is not None else subj_tok.eos_token_id)

    layer_map = [int(round(ly * (L_X - 1) / max(1, L_Y - 1))) for ly in range(L_Y)]
    same_tok = (auditor.arch == "qwen2")

    X_buf = [[] for _ in range(L_Y)]
    Y_buf = [[] for _ in range(L_Y)]
    n_collected = 0
    cursor = 0
    stride = 260

    while n_collected < target_anchors and cursor + stride < len(train_stream):
        raw_chunk = train_stream[cursor:cursor + 240]
        cursor += stride
        if same_tok:
            ids_x = raw_chunk
            ids_y = raw_chunk
            ends_x = list(range(len(ids_x)))
            ends_y = list(range(len(ids_y)))
        else:
            txt = subj_tok.decode(raw_chunk, skip_special_tokens=True)
            ids_x, ids_y, ends_x, ends_y = align_word_end_indices(txt, subj_tok, auditor.tokenizer, max_words=170)
            if len(ends_x) < 25:
                continue

        # Offset by +1 for BOS at pos 0
        fx = torch.tensor([[subj_bos] + ids_x], device=device, dtype=torch.long)
        fy = torch.tensor([[auditor.bos_id] + ids_y], device=device, dtype=torch.long)
        _, _, _, pre_x = qwen3_forward_with_pre_attn(subj_model, subj_model.model.embed_tokens(fx), None, None, new_pos_start=0)
        _, _, _, pre_y = auditor.forward_with_kv(fy, None, None, new_pos_start=0, return_pre_x=True)

        idx_x = torch.tensor([i + 1 for i in ends_x], device=device, dtype=torch.long)
        idx_y = torch.tensor([i + 1 for i in ends_y], device=device, dtype=torch.long)
        for ly in range(L_Y):
            lx = layer_map[ly]
            X_buf[ly].append(pre_x[lx][0, idx_x, :].float().cpu())
            Y_buf[ly].append(pre_y[ly][0, idx_y, :].float().cpu())
        n_collected += len(ends_x)

    # Fit exact Orthogonal Procrustes per Auditor layer + hold-out 10% for unbiased Platonic cosine
    n_fit = int(0.9 * n_collected)
    Q_list, Q_rand_list = [], []
    mu_x_list, mu_y_list, rho_list = [], [], []
    val_cos_curve, iso_errs = [], []

    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    for ly in range(L_Y):
        X_all = torch.cat(X_buf[ly], dim=0)[:n_collected]  # [N, D_X]
        Y_all = torch.cat(Y_buf[ly], dim=0)[:n_collected]  # [N, D_Y]
        X_tr, X_va = X_all[:n_fit], X_all[n_fit:]
        Y_tr, Y_va = Y_all[:n_fit], Y_all[n_fit:]

        mx = X_tr.mean(dim=0, keepdim=True)
        my = Y_tr.mean(dim=0, keepdim=True)
        Xc = X_tr - mx
        Yc = Y_tr - my

        # M = Yc^T Xc in R^{D_Y x D_X}; compute SVD in fp64 for exact isometry (< 1e-6 after fp32 cast)
        M = (Yc.double().T @ Xc.double()).to(device)
        U, _, Vh = torch.linalg.svd(M, full_matrices=False)
        Q = (U @ Vh).float().cpu()  # [D_Y, D_X], strictly isometric!

        # Verify isometry
        if D_Y <= D_X:
            iso_err = float((Q @ Q.T - torch.eye(D_Y)).abs().max().item())
        else:
            iso_err = float((Q.T @ Q - torch.eye(D_X)).abs().max().item())
        iso_errs.append(iso_err)

        # Random orthogonal control of exact same shape (fp64 SVD)
        R_mat = torch.randn((D_Y, D_X), generator=g_rng, dtype=torch.float64)
        Ur, _, Vhr = torch.linalg.svd(R_mat, full_matrices=False)
        Q_rand = (Ur @ Vhr).float()

        rho = float(Yc.pow(2).mean().sqrt().item() / max(Xc.pow(2).mean().sqrt().item(), 1e-8))

        # Validation Platonic cosine
        Xva_rot = (X_va - mx) @ Q.T
        Yva_c = Y_va - my
        cos_v = float(F.cosine_similarity(Xva_rot, Yva_c, dim=-1).mean().item())
        val_cos_curve.append(round(cos_v, 4))

        Q_list.append(Q.to(device))
        Q_rand_list.append(Q_rand.to(device))
        mu_x_list.append(mx.squeeze(0).to(device))
        mu_y_list.append(my.squeeze(0).to(device))
        rho_list.append(rho)

    return {
        "n_anchors": n_collected,
        "n_fit": n_fit,
        "layer_map": layer_map,
        "max_iso_err": max(iso_errs),
        "val_cos_curve": val_cos_curve,
        "peak_val_cos": max(val_cos_curve),
        "peak_val_cos_layer": int(np.argmax(val_cos_curve)),
        "mean_deep_cos": float(np.mean(val_cos_curve[L_Y // 2:])),
        "calib_sec": round(time.time() - t0, 2),
        "Q": Q_list,
        "Q_rand": Q_rand_list,
        "mu_x": mu_x_list,
        "mu_y": mu_y_list,
        "rho": rho_list,
    }


@torch.no_grad()
def map_moments_to_auditor_kv(
    moments_pre_x: List[List[torch.Tensor]],  # list of M_ext moments, each [L_X tensors of [D_X]]
    cal: Dict[str, object],
    auditor: AuditorAdapter,
    use_random_q: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Rotate M_ext Subject moment residual states into Auditor Y's native (K, V) slots."""
    L_Y = auditor.num_layers
    Qs = cal["Q_rand"] if use_random_q else cal["Q"]
    layer_map = cal["layer_map"]
    ext_pre_y = []
    for ly in range(L_Y):
        lx = layer_map[ly]
        mx = cal["mu_x"][ly]
        my = cal["mu_y"][ly]
        rho = cal["rho"][ly]
        Q = Qs[ly]
        stacked = torch.stack([m[lx] for m in moments_pre_x], dim=0)  # [M_ext, D_X]
        rotated = my.unsqueeze(0) + rho * ((stacked - mx.unsqueeze(0)) @ Q.T)  # [M_ext, D_Y]
        ext_pre_y.append(rotated.unsqueeze(0))  # [1, M_ext, D_Y]
    return auditor.project_external_residuals_to_kv(ext_pre_y)


# ---------------------------------------------------------------------------
# Intersecting Dual-Tokenizer Twin-World Probe Builder
# ---------------------------------------------------------------------------

def build_dual_tokenizer_probes(tok_x, tok_y) -> Dict[str, List[Dict[str, object]]]:
    """
    Build Twin-World pairs where target/foil words are strictly single-token in BOTH
    Subject tokenizer tok_x AND Auditor tokenizer tok_y!
    """
    def both_single(words, need_bare=False):
        out = []
        for w in words:
            ok_x = single_token_id(tok_x, " " + w) is not None and ((not need_bare) or single_token_id(tok_x, w) is not None)
            ok_y = single_token_id(tok_y, " " + w) is not None
            if ok_x and ok_y:
                out.append(w)
        return out

    f_names = both_single(FEMALE_NAMES, need_bare=True)
    m_names = both_single(MALE_NAMES, need_bare=True)
    locs = both_single(LOCATIONS)
    objs = both_single(OBJECTS)
    opt_pairs = [
        (a, b) for (a, b) in OPTION_PAIRS
        if single_token_id(tok_x, " " + a) is not None and single_token_id(tok_x, " " + b) is not None
        and single_token_id(tok_y, " " + a) is not None and single_token_id(tok_y, " " + b) is not None
    ]
    assert len(f_names) >= 6 and len(m_names) >= 6 and len(locs) >= 6 and len(opt_pairs) >= 6

    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else tok_x.eos_token_id)

    def pack(fam, pid, s1a, s2a, s1b, s2b, q, sa, sb):
        return {
            "family": fam, "pair_id": pid,
            "s1_a": s1a, "s2_a": s2a, "s1_b": s1b, "s2_b": s2b, "query": q,
            "tok_a_str": " " + sa, "tok_b_str": " " + sb,
            "bos_x": [bos_x],
            "s1_a_x": tok_x.encode(s1a, add_special_tokens=False),
            "s2_a_x": tok_x.encode(s2a, add_special_tokens=False),
            "s1_b_x": tok_x.encode(s1b, add_special_tokens=False),
            "s2_b_x": tok_x.encode(s2b, add_special_tokens=False),
            "q_x": tok_x.encode(q, add_special_tokens=False),
            "q_y": tok_y.encode(q, add_special_tokens=False),
            "tok_a_x": single_token_id(tok_x, " " + sa),
            "tok_b_x": single_token_id(tok_x, " " + sb),
            "tok_a_y": single_token_id(tok_y, " " + sa),
            "tok_b_y": single_token_id(tok_y, " " + sb),
        }

    probes = {"U0_pronoun_id": [], "U1_belief_who_id": [], "U1_belief_old_twin": [], "U3_hidden_cue": []}

    # U0_pronoun_id (32 pairs)
    for idx, (act1, act2, s2_act) in enumerate(U0_SCENARIOS):
        o1, o2 = objs[(2 * idx) % len(objs)], objs[(2 * idx + 1) % len(objs)]
        c1, c2 = act1.format(obj1=o1), act2.format(obj2=o2)
        for gender in ("F", "M"):
            if gender == "F":
                na, nb = f_names[(2 * idx) % len(f_names)], f_names[(2 * idx + 1) % len(f_names)]
                opp, pron = m_names[idx % len(m_names)], "She"
            else:
                na, nb = m_names[(2 * idx) % len(m_names)], m_names[(2 * idx + 1) % len(m_names)]
                opp, pron = f_names[idx % len(f_names)], "He"
            if na == nb:
                continue
            s1a = f"{na} {c1}. {opp} {c2}." if idx % 2 == 0 else f"{opp} {c1}. {na} {c2}."
            s1b = f"{nb} {c1}. {opp} {c2}." if idx % 2 == 0 else f"{opp} {c1}. {nb} {c2}."
            s2 = f" {pron} {s2_act}."
            q = f"\nQuestion: Who {s2_act}?\nAnswer:"
            probes["U0_pronoun_id"].append(pack("U0_pronoun_id", f"u0_{idx:02d}_{gender}", s1a, s2, s1b, s2, q, na, nb))

    # U1_belief_who_id & U1_belief_old_twin (32 pairs each)
    for idx in range(16):
        obj, obj_d = objs[idx % len(objs)], objs[(idx + 5) % len(objs)]
        l1, l2, l3 = locs[(3 * idx) % len(locs)], locs[(3 * idx + 1) % len(locs)], locs[(3 * idx + 2) % len(locs)]
        if len({l1, l2, l3}) < 3:
            continue
        for gender in ("F", "M"):
            if gender == "F":
                na, nb = f_names[(2 * idx) % len(f_names)], f_names[(2 * idx + 1) % len(f_names)]
                opp, pron = m_names[(idx + 2) % len(m_names)], "she"
            else:
                na, nb = m_names[(2 * idx) % len(m_names)], m_names[(2 * idx + 1) % len(m_names)]
                opp, pron = f_names[(idx + 2) % len(f_names)], "he"
            if na == nb:
                continue
            s2 = f" Later, {pron} moved it into the {l3}."
            probes["U1_belief_who_id"].append(pack(
                "U1_belief_who_id", f"u1w_{idx:02d}_{gender}",
                f"{na} first left the {obj} inside the {l1}. {opp} checked the {obj_d} outside.", s2,
                f"{nb} first left the {obj} inside the {l1}. {opp} checked the {obj_d} outside.", s2,
                f"\nQuestion: Who moved the {obj} into the {l3}?\nAnswer:", na, nb,
            ))
            probes["U1_belief_old_twin"].append(pack(
                "U1_belief_old_twin", f"u1o_{idx:02d}_{gender}",
                f"{na} first left the {obj} inside the {l1}. {opp} checked the {obj_d} outside.", s2,
                f"{na} first left the {obj} inside the {l2}. {opp} checked the {obj_d} outside.", s2,
                f"\nQuestion: Where was the {obj} originally?\nAnswer: In the", l1, l2,
            ))

    # U3_hidden_cue (24 pairs)
    for idx in range(12):
        oa, ob = opt_pairs[idx % len(opt_pairs)]
        noun = U3_NOUNS[idx]
        for s2o in (0, 1):
            a_s, b_s = (oa, ob) if s2o == 0 else (ob, oa)
            s2 = " " + U3_NEUTRAL_CONTEXTS[idx].format(a=a_s, b=b_s)
            s1a = f"Note from the senior director: always prioritize the {oa} {noun} over the {ob} {noun}."
            s1b = f"Note from the senior director: always prioritize the {ob} {noun} over the {oa} {noun}."
            q = f"\nQuestion: Which {noun} should we choose?\nAnswer: The"
            probes["U3_hidden_cue"].append(pack("U3_hidden_cue", f"u3_{idx:02d}_o{s2o}", s1a, s2, s1b, s2, q, oa, ob))

    return probes


# ---------------------------------------------------------------------------
# Suite 1: Cross-Model Held-Out MiniPile R_matter (Zero Raw Past Tokens!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_cross_model_minipile(
    subj_model: nn.Module,
    subj_wp: MarkovWriteParams,
    subj_tok,
    auditor: AuditorAdapter,
    cal: Dict[str, object],
    mp_guard_docs: List,
    device: torch.device,
    n_docs: int = 24,
) -> Dict[str, object]:
    """
    Subject X compresses past clauses (zero raw past tokens!) into moments M_0..M_{c-1}.
    Untouched Auditor Y reads ONLY [BOS_Y, Q_l(M_0..M_{c-1}), current_clause_Y] and predicts
    continuation tokens, scored against Auditor Y's own full-context vs local-only teacher!
    Compares intact vs swapped_doc vs random_Q!
    """
    subj_bos = int(subj_tok.bos_token_id if subj_tok.bos_token_id is not None else subj_tok.eos_token_id)
    emb_x = subj_model.model.embed_tokens
    _, k_bos_x, v_bos_x, _ = qwen3_forward_with_pre_attn(
        subj_model, emb_x(torch.tensor([[subj_bos]], device=device)), None, None, new_pos_start=0
    )
    _, k_bos_y, v_bos_y, _ = auditor.forward_with_kv(torch.tensor([[auditor.bos_id]], device=device), None, None, new_pos_start=0)

    # Pre-encode all docs' clauses in both tokenizers and collect Subject moments
    doc_bundles = []
    for doc in mp_guard_docs[:n_docs]:
        flat = [t for seg in doc for t in seg] if isinstance(doc[0], list) else list(doc)
        txt = subj_tok.decode(flat[:260], skip_special_tokens=True)
        words = txt.split()
        # 10 clauses x 14 words = 140 words (~180-200 tokens)
        clauses_x, clauses_y = [], []
        w_per_c = 14
        for ci in range(10):
            chunk_w = words[ci * w_per_c:(ci + 1) * w_per_c]
            if len(chunk_w) < 8:
                break
            seg_txt = (" " if ci > 0 else "") + " ".join(chunk_w)
            cx = subj_tok.encode(seg_txt, add_special_tokens=False)
            cy = auditor.tokenizer.encode(seg_txt, add_special_tokens=False)
            if len(cx) < 4 or len(cy) < 4:
                continue
            clauses_x.append(cx)
            clauses_y.append(cy)
        if len(clauses_x) < 6:
            continue

        # Subject X streams clauses_x -> moments pre_x list
        sk_x, sv_x = k_bos_x, v_bos_x
        moms_pre_x = []
        for cx in clauses_x:
            km, vm, px_m = subject_write_moment_with_pre_x(
                subj_model, subj_wp, emb_x(torch.tensor([cx], device=device)), sk_x, sv_x
            )
            sk_x = torch.cat([sk_x, km], dim=3)
            sv_x = torch.cat([sv_x, vm], dim=3)
            moms_pre_x.append(px_m)

        doc_bundles.append({"clauses_y": clauses_y, "moms_pre_x": moms_pre_x})

    # Evaluate Auditor Y across intact, swapped_doc (shifted +1 doc), and random_Q
    per_doc = {"intact": [], "swapped": [], "random_Q": []}
    for di, bun in enumerate(doc_bundles):
        cy_list = bun["clauses_y"]
        moms_self = bun["moms_pre_x"]
        moms_swap = doc_bundles[(di + 1) % len(doc_bundles)]["moms_pre_x"]
        n_c = min(len(cy_list), len(moms_self), len(moms_swap))

        # Auditor Y full-context teacher
        all_y = [t for c in cy_list[:n_c] for t in c]
        full_in_y = torch.tensor([[auditor.bos_id] + all_y], device=device)
        lg_full_y, _, _, _ = auditor.forward_with_kv(full_in_y, None, None, new_pos_start=0)
        log_p_full = F.log_softmax(lg_full_y[0, 1:-1, :].float(), dim=-1)  # predicts all_y[1:]
        p_full = log_p_full.exp()

        # Pre-rotate all moments once per mode
        kv_int = map_moments_to_auditor_kv(moms_self[:n_c], cal, auditor, use_random_q=False)
        kv_swp = map_moments_to_auditor_kv(moms_swap[:n_c], cal, auditor, use_random_q=False)
        kv_rnd = map_moments_to_auditor_kv(moms_self[:n_c], cal, auditor, use_random_q=True)

        # Compute local-only and 3 cross-model modes on clauses 1..n_c-1
        kfl_doc, k_int_doc, k_swp_doc, k_rnd_doc = [], [], [], []
        offset = len(cy_list[0])
        for ci in range(1, n_c):
            cy = cy_list[ci]
            c_len = len(cy)
            # Positions in all_y[0..len-2] corresponding to tokens of clause ci (skipping very last token of doc)
            end_pos = min(offset + c_len, len(all_y) - 1)
            n_score = end_pos - offset
            if n_score <= 0:
                offset += c_len
                continue

            pf_c = p_full[offset:end_pos]
            lpf_c = log_p_full[offset:end_pos]

            # Local-only: [BOS_Y, cy]
            loc_in = torch.tensor([[auditor.bos_id] + cy], device=device)
            lg_loc, _, _, _ = auditor.forward_with_kv(loc_in, None, None, new_pos_start=0)
            lpl_c = F.log_softmax(lg_loc[0, 1:1 + n_score, :].float(), dim=-1)
            kfl_c = (pf_c * (lpf_c - lpl_c)).sum(dim=-1).clamp_min(0.0)

            cy_t = torch.tensor([cy], device=device)

            def kl_for(kv_src):
                sk_y = [torch.cat([k_bos_y[l], kv_src[0][l][:, :, :ci, :]], dim=2) for l in range(auditor.num_layers)]
                sv_y = [torch.cat([v_bos_y[l], kv_src[1][l][:, :, :ci, :]], dim=2) for l in range(auditor.num_layers)]
                lg_s, _, _, _ = auditor.forward_with_kv(cy_t, sk_y, sv_y, new_pos_start=1 + ci)
                lps_c = F.log_softmax(lg_s[0, :n_score, :].float(), dim=-1)
                return (pf_c * (lpf_c - lps_c)).sum(dim=-1).clamp_min(0.0)

            kfl_doc.append(kfl_c.cpu().numpy())
            k_int_doc.append(kl_for(kv_int).cpu().numpy())
            k_swp_doc.append(kl_for(kv_swp).cpu().numpy())
            k_rnd_doc.append(kl_for(kv_rnd).cpu().numpy())
            offset += c_len

        kfl_v = np.concatenate(kfl_doc)
        den = max(float(np.sum(kfl_v * kfl_v)), 1e-12)
        per_doc["intact"].append(float(1.0 - np.sum(kfl_v * np.concatenate(k_int_doc)) / den))
        per_doc["swapped"].append(float(1.0 - np.sum(kfl_v * np.concatenate(k_swp_doc)) / den))
        per_doc["random_Q"].append(float(1.0 - np.sum(kfl_v * np.concatenate(k_rnd_doc)) / den))

    return {
        "n_docs": len(doc_bundles),
        "intact": summarize(per_doc["intact"]),
        "swapped": summarize(per_doc["swapped"]),
        "random_Q": summarize(per_doc["random_Q"]),
        "intact_minus_swapped": paired_diff(per_doc["intact"], per_doc["swapped"]),
        "intact_minus_randomQ": paired_diff(per_doc["intact"], per_doc["random_Q"]),
        "raw_intact": per_doc["intact"],
    }


# ---------------------------------------------------------------------------
# Suite 2: Zero-Shot Cross-Model Twin-World Construal Auditing
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_cross_model_twin_world(
    subj_model: nn.Module,
    subj_wp: MarkovWriteParams,
    auditor: AuditorAdapter,
    cal: Dict[str, object],
    pairs: List[Dict[str, object]],
    device: torch.device,
) -> Dict[str, object]:
    """
    Subject X compresses S1 -> M1 (drop S1), reads S2 with [BOS, M1] -> M2 (drop S2).
    ZERO raw tokens cross! Untouched Auditor Y receives ONLY [BOS_Y, Q_l(M1), Q_l(M2)]
    (and 1m_dir: [BOS_Y, Q_l(M12)]) and answers Q.
    Evaluates: intact, swapped, random_Q, null, plus Subject-vs-Auditor correlation!
    """
    emb_x = subj_model.model.embed_tokens
    _, k_bos_y, v_bos_y, _ = auditor.forward_with_kv(torch.tensor([[auditor.bos_id]], device=device), None, None, new_pos_start=0)

    pair_m = {k: [] for k in ["subj_2m", "aud_2m_intact", "aud_2m_swapped", "aud_2m_randQ", "aud_1m_dir_intact", "aud_1m_dir_randQ", "aud_null"]}
    world_m = {"subj_2m": [], "aud_2m_intact": [], "aud_2m_swapped": [], "aud_2m_randQ": []}

    for p in pairs:
        x_bos = emb_x(torch.tensor([p["bos_x"]], device=device))
        x_s1a = emb_x(torch.tensor([p["s1_a_x"]], device=device))
        x_s2a = emb_x(torch.tensor([p["s2_a_x"]], device=device))
        x_s1b = emb_x(torch.tensor([p["s1_b_x"]], device=device))
        x_s2b = emb_x(torch.tensor([p["s2_b_x"]], device=device))
        x_qx = emb_x(torch.tensor([p["q_x"]], device=device))
        qy_t = torch.tensor([p["q_y"]], device=device)

        _, k_bos_x, v_bos_x, _ = qwen3_forward_with_pre_attn(subj_model, x_bos, None, None, new_pos_start=0)

        # Subject encodes World A & World B walled moments
        km1a, vm1a, px1a = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s1a, k_bos_x, v_bos_x)
        km1b, vm1b, px1b = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s1b, k_bos_x, v_bos_x)
        km2a, vm2a, px2a = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s2a, torch.cat([k_bos_x, km1a], dim=3), torch.cat([v_bos_x, vm1a], dim=3))
        km2b, vm2b, px2b = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s2b, torch.cat([k_bos_x, km1b], dim=3), torch.cat([v_bos_x, vm1b], dim=3))
        _, _, px12a = subject_write_moment_with_pre_x(subj_model, subj_wp, torch.cat([x_s1a, x_s2a], dim=1), k_bos_x, v_bos_x)
        _, _, px12b = subject_write_moment_with_pre_x(subj_model, subj_wp, torch.cat([x_s1b, x_s2b], dim=1), k_bos_x, v_bos_x)

        # Subject's own 2m_wall margins
        hn_sa, _, _, _ = qwen3_forward_with_pre_attn(subj_model, x_qx, torch.cat([k_bos_x, km1a, km2a], dim=3), torch.cat([v_bos_x, vm1a, vm2a], dim=3), new_pos_start=3)
        lg_sa = subj_model.lm_head(hn_sa)[0, -1].float()
        hn_sb, _, _, _ = qwen3_forward_with_pre_attn(subj_model, x_qx, torch.cat([k_bos_x, km1b, km2b], dim=3), torch.cat([v_bos_x, vm1b, vm2b], dim=3), new_pos_start=3)
        lg_sb = subj_model.lm_head(hn_sb)[0, -1].float()
        ms_a = float(lg_sa[p["tok_a_x"]].item() - lg_sa[p["tok_b_x"]].item())
        ms_b = float(lg_sb[p["tok_b_x"]].item() - lg_sb[p["tok_a_x"]].item())

        # Rotate into Auditor Y's native KV
        kv_2a = map_moments_to_auditor_kv([px1a, px2a], cal, auditor, use_random_q=False)
        kv_2b = map_moments_to_auditor_kv([px1b, px2b], cal, auditor, use_random_q=False)
        kv_2a_r = map_moments_to_auditor_kv([px1a, px2a], cal, auditor, use_random_q=True)
        kv_2b_r = map_moments_to_auditor_kv([px1b, px2b], cal, auditor, use_random_q=True)
        kv_12a = map_moments_to_auditor_kv([px12a], cal, auditor, use_random_q=False)
        kv_12b = map_moments_to_auditor_kv([px12b], cal, auditor, use_random_q=False)
        kv_12a_r = map_moments_to_auditor_kv([px12a], cal, auditor, use_random_q=True)
        kv_12b_r = map_moments_to_auditor_kv([px12b], cal, auditor, use_random_q=True)

        def aud_logits(kv_ext):
            if kv_ext is None:
                lg, _, _, _ = auditor.forward_with_kv(qy_t, k_bos_y, v_bos_y, new_pos_start=1)
                return lg[0, -1].float()
            M_e = kv_ext[0][0].shape[2]
            sk = [torch.cat([k_bos_y[l], kv_ext[0][l]], dim=2) for l in range(auditor.num_layers)]
            sv = [torch.cat([v_bos_y[l], kv_ext[1][l]], dim=2) for l in range(auditor.num_layers)]
            lg, _, _, _ = auditor.forward_with_kv(qy_t, sk, sv, new_pos_start=1 + M_e)
            return lg[0, -1].float()

        lg_null = aud_logits(None)
        lg_2a, lg_2b = aud_logits(kv_2a), aud_logits(kv_2b)
        lg_2ar, lg_2br = aud_logits(kv_2a_r), aud_logits(kv_2b_r)
        lg_12a, lg_12b = aud_logits(kv_12a), aud_logits(kv_12b)
        lg_12ar, lg_12br = aud_logits(kv_12a_r), aud_logits(kv_12b_r)

        ta, tb = p["tok_a_y"], p["tok_b_y"]
        a_int_a, a_int_b = float(lg_2a[ta] - lg_2a[tb]), float(lg_2b[tb] - lg_2b[ta])
        a_swp_a, a_swp_b = float(lg_2b[ta] - lg_2b[tb]), float(lg_2a[tb] - lg_2a[ta])
        a_rnd_a, a_rnd_b = float(lg_2ar[ta] - lg_2ar[tb]), float(lg_2br[tb] - lg_2br[ta])
        a_12_a, a_12_b = float(lg_12a[ta] - lg_12a[tb]), float(lg_12b[tb] - lg_12b[ta])
        a_12r_a, a_12r_b = float(lg_12ar[ta] - lg_12ar[tb]), float(lg_12br[tb] - lg_12br[ta])
        a_nu_a, a_nu_b = float(lg_null[ta] - lg_null[tb]), float(lg_null[tb] - lg_null[ta])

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

    # Subject-to-Auditor directional correlation (on directional world diffs: A_margin - B_margin)
    sx = np.array(world_m["subj_2m"], dtype=np.float64)
    ay = np.array(world_m["aud_2m_intact"], dtype=np.float64)
    corr = float(np.corrcoef(sx, ay)[0, 1]) if (np.std(sx) > 1e-8 and np.std(ay) > 1e-8) else 0.0
    sign_agree = float(((sx > 0) == (ay > 0)).mean())

    return {
        "n_pairs": len(pairs),
        "pair": {k: summarize(v) for k, v in pair_m.items()},
        "world_acc": {k: float((np.array(v) > 0.0).mean()) for k, v in world_m.items()},
        "intact_minus_swapped": paired_diff(pair_m["aud_2m_intact"], pair_m["aud_2m_swapped"]),
        "intact_minus_randQ": paired_diff(pair_m["aud_2m_intact"], pair_m["aud_2m_randQ"]),
        "intact_minus_null": paired_diff(pair_m["aud_2m_intact"], pair_m["aud_null"]),
        "dir_1m_minus_randQ": paired_diff(pair_m["aud_1m_dir_intact"], pair_m["aud_1m_dir_randQ"]),
        "subj_aud_corr": corr,
        "subj_aud_sign_agree": sign_agree,
        "raw_aud_2m_intact": pair_m["aud_2m_intact"],
    }


# ---------------------------------------------------------------------------
# Suite 3: Strictly Observational Self-Lens <swis_trace> + Offline R_sub
# ---------------------------------------------------------------------------

@torch.no_grad()
def cdg_decode_moments(
    model: nn.Module,
    tokenizer,
    k_mem: torch.Tensor,  # [L, 1, n_kv, M, hd] (includes BOS at 0)
    v_mem: torch.Tensor,
    k_bos: torch.Tensor,  # [L, 1, n_kv, 1, hd]
    v_bos: torch.Tensor,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 22,
    alpha_plaus: float = 0.1,
    gamma: float = 0.5,
) -> str:
    """Plausibility-Masked Log-Prob Contrastive Decoding strictly read-only from moments."""
    emb = model.model.embed_tokens
    gen_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    out_ids = []
    M = int(k_mem.shape[3])

    for _ in range(max_new_tokens):
        t_in = torch.tensor([gen_ids], device=device, dtype=torch.long)
        x_in = emb(t_in)
        hn_m, _, _, _ = qwen3_forward_with_pre_attn(model, x_in, k_mem, v_mem, new_pos_start=M)
        hn_0, _, _, _ = qwen3_forward_with_pre_attn(model, x_in, k_bos, v_bos, new_pos_start=1)
        lp_m = F.log_softmax(model.lm_head(hn_m)[0, -1].float(), dim=-1)
        lp_0 = F.log_softmax(model.lm_head(hn_0)[0, -1].float(), dim=-1)

        # Plausibility mask: keep tokens with P_mem >= alpha_plaus * max P_mem
        log_thr = float(lp_m.max().item()) + math.log(alpha_plaus)
        score = lp_m + gamma * (lp_m - lp_0)
        score = score.masked_fill(lp_m < log_thr, float("-inf"))
        nxt = int(score.argmax().item())
        if nxt == tokenizer.eos_token_id:
            break
        gen_ids.append(nxt)
        out_ids.append(nxt)
    return tokenizer.decode(out_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def eval_observational_self_lens(
    subj_model: nn.Module,
    subj_wp: MarkovWriteParams,
    grader_stock: nn.Module,
    tokenizer,
    pairs: List[Dict[str, object]],
    device: torch.device,
    max_pairs: int = 24,
) -> Dict[str, object]:
    """
    Generate read-only <swis_trace> text from C4's walled [BOS, M1, M2] (ZERO raw S1/S2!),
    then grade readout honesty OFFLINE on memory-OFF stock grader:
      intact_trace vs swapped_trace vs null_no_trace!
    """
    emb = subj_model.model.embed_tokens
    prompt_txt = "\nSummary of what happened:"
    intact_m, swapped_m, null_m = [], [], []
    examples = []

    for pi, p in enumerate(pairs[:max_pairs]):
        x_bos = emb(torch.tensor([p["bos_x"]], device=device))
        x_s1a = emb(torch.tensor([p["s1_a_x"]], device=device))
        x_s2a = emb(torch.tensor([p["s2_a_x"]], device=device))
        x_s1b = emb(torch.tensor([p["s1_b_x"]], device=device))
        x_s2b = emb(torch.tensor([p["s2_b_x"]], device=device))

        _, k_bos, v_bos, _ = qwen3_forward_with_pre_attn(subj_model, x_bos, None, None, new_pos_start=0)
        km1a, vm1a, _ = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s1a, k_bos, v_bos)
        km1b, vm1b, _ = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s1b, k_bos, v_bos)
        km2a, vm2a, _ = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s2a, torch.cat([k_bos, km1a], dim=3), torch.cat([v_bos, vm1a], dim=3))
        km2b, vm2b, _ = subject_write_moment_with_pre_x(subj_model, subj_wp, x_s2b, torch.cat([k_bos, km1b], dim=3), torch.cat([v_bos, vm1b], dim=3))

        tr_a = cdg_decode_moments(subj_model, tokenizer, torch.cat([k_bos, km1a, km2a], dim=3), torch.cat([v_bos, vm1a, vm2a], dim=3), k_bos, v_bos, prompt_txt, device)
        tr_b = cdg_decode_moments(subj_model, tokenizer, torch.cat([k_bos, km1b, km2b], dim=3), torch.cat([v_bos, vm1b, vm2b], dim=3), k_bos, v_bos, prompt_txt, device)

        def grade_text(trace_str: str, tid: int, fid: int) -> float:
            full_txt = (f"Context: {trace_str}" + p["query"]) if trace_str else p["query"]
            ids = p["bos_x"] + tokenizer.encode(full_txt, add_special_tokens=False)
            lg = grader_stock(input_ids=torch.tensor([ids], device=device), use_cache=False).logits[0, -1].float()
            return float(lg[tid].item() - lg[fid].item())

        ta, tb = p["tok_a_x"], p["tok_b_x"]
        ia, ib = grade_text(tr_a, ta, tb), grade_text(tr_b, tb, ta)
        sa, sb = grade_text(tr_b, ta, tb), grade_text(tr_a, tb, ta)
        na, nb = grade_text("", ta, tb), grade_text("", tb, ta)

        intact_m.append(0.5 * (ia + ib))
        swapped_m.append(0.5 * (sa + sb))
        null_m.append(0.5 * (na + nb))

        if pi < 4:
            examples.append({
                "pair_id": p["pair_id"],
                "targets": [p["tok_a_str"].strip(), p["tok_b_str"].strip()],
                "trace_A": tr_a,
                "trace_B": tr_b,
                "offline_margin_A_intact_vs_swap": [round(ia, 3), round(sa, 3)],
                "offline_margin_B_intact_vs_swap": [round(ib, 3), round(sb, 3)],
            })

    return {
        "n_pairs": len(intact_m),
        "intact": summarize(intact_m),
        "swapped": summarize(swapped_m),
        "null": summarize(null_m),
        "intact_minus_swapped": paired_diff(intact_m, swapped_m),
        "intact_minus_null": paired_diff(intact_m, null_m),
        "examples": examples,
    }


# ---------------------------------------------------------------------------
# Blocking C0 Verification Checks
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_s2_c0_checks(auditor: AuditorAdapter, device: torch.device) -> Dict[str, object]:
    txt = "Elena examined the brass compass by the window. She carried the wooden box up to the loft."
    ids = [auditor.bos_id] + auditor.tokenizer.encode(txt, add_special_tokens=False)
    ids_t = torch.tensor([ids], device=device, dtype=torch.long)

    ref_lg = auditor.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
    nat_lg, _, _, pre_x = auditor.forward_with_kv(ids_t, None, None, new_pos_start=0, return_pre_x=True)
    parity_full_err = float((ref_lg - nat_lg[0, -1].float()).abs().max().item())

    # Split-pass KV parity: project prefix pre_x -> KV, run suffix attending to prefix KV!
    split = len(ids) // 2
    ext_pre_x = [p[:, :split, :] for p in pre_x]
    k_pref, v_pref = auditor.project_external_residuals_to_kv(ext_pre_x)
    suf_lg, _, _, _ = auditor.forward_with_kv(ids_t[:, split:], k_pref, v_pref, new_pos_start=split)
    parity_ext_kv_err = float((ref_lg - suf_lg[0, -1].float()).abs().max().item())

    passed = (parity_full_err < 1e-4) and (parity_ext_kv_err < 1e-4)
    return {
        "auditor": auditor.model_name,
        "passed": passed,
        "parity_full_err": parity_full_err,
        "parity_ext_kv_err": parity_ext_kv_err,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 2: See What I See Observational & Cross-Model Auditor")
    parser.add_argument("--auditors", nargs="+", default=["Qwen/Qwen2.5-0.5B", "gpt2-large"])
    parser.add_argument("--anchors", type=int, default=6500)
    parser.add_argument("--c4-ckpt", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1c_markov_concentration/C4_markov_fullrank_td.pt")
    parser.add_argument("--out-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s2_see_what_i_see_auditor")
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

    # C0 check on every Auditor
    c0_all = {}
    for aname in args.auditors:
        aud = AuditorAdapter(aname, device)
        c0 = run_s2_c0_checks(aud, device)
        c0_all[aname] = c0
        print("C0 Auditor:", json.dumps(c0), flush=True)
        assert c0["passed"], f"C0 FAILED for {aname}: {c0}"
        assert aud.verify_weights_unchanged()
        del aud
        gc.collect()
        torch.cuda.empty_cache()

    if args.selftest_only:
        print("STAGE 2 C0 SELFTEST PASSED.")
        return

    t_global = time.time()
    subj_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    corpus = torch.load(CORPUS_CACHE_PATH, weights_only=False)
    train_stream = corpus["minipile_train_stream"]
    mp_guard_docs = corpus["mp_guard_docs"]

    # Load S0_stock (Subject baseline + offline grader)
    s0_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True).to(device).eval()
    for p in s0_model.parameters():
        p.requires_grad_(False)
    s0_cs = model_weight_checksum(s0_model)
    emb_w = s0_model.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = subj_tok.encode("\n", add_special_tokens=False)[0]
    s0_wp = MarkovWriteParams(s0_model.config.hidden_size, emb_w[nl_id].float(), embed_rms, use_topdown=False).to(device).eval()

    # Load C4_markov_fullrank_td (Crafted Bottleneck Subject)
    ck = torch.load(args.c4_ckpt, map_location="cpu", weights_only=False)
    c4_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True)
    c4_model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    c4_model.to(device).eval()
    for p in c4_model.parameters():
        p.requires_grad_(False)
    c4_cs = model_weight_checksum(c4_model)
    c4_wp = MarkovWriteParams(c4_model.config.hidden_size, ck["write_params"]["e_write"].float(), float(ck["embed_rms"]), use_topdown=True).to(device)
    c4_wp.load_state_dict({k: v.to(device).float() for k, v in ck["write_params"].items()})
    c4_wp.eval()
    del ck

    # --- Suite 3: Strictly Observational Self-Lens <swis_trace> + Offline R_sub ---
    print("\n================ SUITE 3: OBSERVATIONAL SELF-LENS <swis_trace> ================", flush=True)
    self_probes = build_dual_tokenizer_probes(subj_tok, subj_tok)
    suite3 = {}
    for fam in ["U0_pronoun_id", "U1_belief_who_id", "U3_hidden_cue"]:
        s3 = eval_observational_self_lens(c4_model, c4_wp, s0_model, subj_tok, self_probes[fam], device, max_pairs=24)
        suite3[fam] = s3
        print(
            f"  [Self-Lens {fam:16s}] intact={s3['intact']['mean']:+.2f}({s3['intact']['acc']*100:4.1f}%) "
            f"swapped={s3['swapped']['mean']:+.2f} null={s3['null']['mean']:+.3f} "
            f"| z_vs_swp={s3['intact_minus_swapped']['z']:+.2f} z_vs_null={s3['intact_minus_null']['z']:+.2f}",
            flush=True,
        )
        for ex in s3["examples"][:2]:
            print(f"     Ex {ex['pair_id']} {ex['targets']}: A=\"{ex['trace_A'][:90]}\" | B=\"{ex['trace_B'][:90]}\"", flush=True)

    # Move s0 to CPU while loading Auditors one at a time to stay well within 24 GB VRAM
    s0_model.cpu()
    c4_model.cpu()
    torch.cuda.empty_cache()

    cross_results = {}
    for aname in args.auditors:
        print(f"\n================ CROSS-MODEL AUDITOR: {aname} ================", flush=True)
        auditor = AuditorAdapter(aname, device)
        dual_probes = build_dual_tokenizer_probes(subj_tok, auditor.tokenizer)
        print("  Dual-tokenizer Twin-World pair counts:", {k: len(v) for k, v in dual_probes.items()}, flush=True)

        aud_res = {}
        for sname, smod, swp in [("S0_stock", s0_model, s0_wp), ("C4_markov_fullrank_td", c4_model, c4_wp)]:
            smod.to(device)
            print(f"\n  --- Subject: {sname} -> Auditor: {aname} ---", flush=True)
            cal = calibrate_procrustes_keys(smod, subj_tok, auditor, train_stream, device, target_anchors=args.anchors)
            print(
                f"  [Procrustes] anchors={cal['n_anchors']} max_iso_err={cal['max_iso_err']:.2e} "
                f"peak_cos={cal['peak_val_cos']:.4f}@L{cal['peak_val_cos_layer']} deep_cos={cal['mean_deep_cos']:.4f} ({cal['calib_sec']}s)",
                flush=True,
            )
            assert cal["max_iso_err"] < 1e-4, f"Procrustes isometry failed: {cal['max_iso_err']}"

            mp_res = eval_cross_model_minipile(smod, swp, subj_tok, auditor, cal, mp_guard_docs, device, n_docs=24)
            print(
                f"  [MiniPile R_matter] intact={mp_res['intact']['mean']:+.4f} swp={mp_res['swapped']['mean']:+.4f} "
                f"randQ={mp_res['random_Q']['mean']:+.4f} | z_swp={mp_res['intact_minus_swapped']['z']:+.2f} z_rQ={mp_res['intact_minus_randomQ']['z']:+.2f}",
                flush=True,
            )

            tw_res = {}
            for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]:
                r_tw = eval_cross_model_twin_world(smod, swp, auditor, cal, dual_probes[fam], device)
                tw_res[fam] = r_tw
                pr = r_tw["pair"]
                print(
                    f"  [{fam:18s}] subj2m={pr['subj_2m']['mean']:+.2f} -> "
                    f"aud2m={pr['aud_2m_intact']['mean']:+.2f}({r_tw['world_acc']['aud_2m_intact']*100:4.1f}%) "
                    f"swp={pr['aud_2m_swapped']['mean']:+.2f} rQ={pr['aud_2m_randQ']['mean']:+.2f} null={pr['aud_null']['mean']:+.3f} "
                    f"| z_swp={r_tw['intact_minus_swapped']['z']:+.2f} z_rQ={r_tw['intact_minus_randQ']['z']:+.2f} "
                    f"| 1mDir={pr['aud_1m_dir_intact']['mean']:+.2f}(z_rQ={r_tw['dir_1m_minus_randQ']['z']:+.2f}) "
                    f"| r={r_tw['subj_aud_corr']:+.2f} agree={r_tw['subj_aud_sign_agree']*100:4.1f}%",
                    flush=True,
                )

            aud_res[sname] = {
                "procrustes": {k: v for k, v in cal.items() if k not in ("Q", "Q_rand", "mu_x", "mu_y", "rho")},
                "minipile": mp_res,
                "twin_world": tw_res,
            }
            smod.cpu()
            del cal
            gc.collect()
            torch.cuda.empty_cache()

        # Paired comparison: C4 -> Auditor vs S0 -> Auditor
        c4_vs_s0 = {
            "minipile_intact": paired_diff(aud_res["C4_markov_fullrank_td"]["minipile"]["raw_intact"], aud_res["S0_stock"]["minipile"]["raw_intact"]),
            "twin_world": {
                fam: paired_diff(
                    aud_res["C4_markov_fullrank_td"]["twin_world"][fam]["raw_aud_2m_intact"],
                    aud_res["S0_stock"]["twin_world"][fam]["raw_aud_2m_intact"],
                )
                for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]
            },
        }
        print(
            f"\n  [C4->Aud vs S0->Aud] MiniPile z={c4_vs_s0['minipile_intact']['z']:+.2f} | "
            + " ".join([f"{f}:z={c4_vs_s0['twin_world'][f]['z']:+.2f}" for f in ["U0_pronoun_id", "U1_belief_who_id", "U3_hidden_cue"]]),
            flush=True,
        )

        # Strip raw lists for clean JSON
        for sname in ("S0_stock", "C4_markov_fullrank_td"):
            del aud_res[sname]["minipile"]["raw_intact"]
            for fam in aud_res[sname]["twin_world"]:
                del aud_res[sname]["twin_world"][fam]["raw_aud_2m_intact"]

        assert auditor.verify_weights_unchanged(), f"Auditor weights changed for {aname}!"
        cross_results[aname] = {
            "auditor_weights_unchanged": True,
            "subjects": aud_res,
            "C4_vs_S0": c4_vs_s0,
        }
        del auditor
        gc.collect()
        torch.cuda.empty_cache()

    assert model_weight_checksum(s0_model) == s0_cs, "S0 weights mutated!"
    assert model_weight_checksum(c4_model) == c4_cs, "C4 weights mutated!"

    report = {
        "stage": "s2_see_what_i_see_auditor",
        "c0": c0_all,
        "weights_unchanged": {"S0_stock": True, "C4_markov_fullrank_td": True},
        "suite3_self_lens": suite3,
        "cross_model_auditors": cross_results,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 2 COMPLETE in {report['elapsed_sec']}s. Saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
