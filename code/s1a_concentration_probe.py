#!/usr/bin/env python3
"""
Stage 1a — Diffuse-to-Critical Concentration Probe ("See What I See")

Tests the Diffuse-to-Critical Concentration Conjecture without weight training across
our 4 locally-cached stock models (Qwen3-0.6B-Base, Qwen2.5-0.5B, gpt2-large, gpt2-medium):

  Exp 1 — Frozen Top-Down Re-Entry Operators (curing Too-Late Closure):
    Appends ONE single concentrated re-entry position at T_ctx seeded from top-layer
    closure at '.' (h_top / p_top), testing:
      - re_null_token  : Wright control (plain '.' embedding, attends to [BOS, S1, S2])
      - re_raw_resid   : Norm-matched raw top-layer residual h_top -> L0
      - re_soft_embed  : Manifold-aligned softmax(logits/1.0) @ E -> L0
      - re_sharp_embed : Concentrated manifold softmax(logits/0.3) @ E -> L0
      - re_sharp_blind : Same seed, but BLIND to S1 & S2 during write ([BOS] only!)
      - Multi-step recirculation (k = 1, 2, 3) on re_sharp_embed

  Exp 2 — Tug-of-War Criticality Sweep (raw S1_A vs Donor Construal from World B):
    Sweeps S1 bypass attenuation delta_b in {0, 1, 2, 3, 4, 6, 8} (subtracting -delta_b
    from raw S1_A logits while keeping BOS, Donor, and Q self-attention strictly at 0.0!)
    comparing:
      - diffuse_s2_all  (all ~9 tokens of S2_B)
      - natural_s2_cls  (single natural '.' token of S2_B)
      - conc_re_sharp   (single concentrated re_sharp_embed slot of World B)

  Exp 3 — Geometric Density & Cross-Layer Cohesion Microscope:
    Computes exact Twin-World construal vectors Delta_h_l = h_l^(A) - h_l^(B) across
    all layers 0..L-1 for natural s2_closure vs re_null_token vs re_sharp_embed:
      - Layer-wise SNR (||Delta_h_l|| / ||h_l||) in lower & upper halves
      - Cross-layer directional cohesion (adjacent & global all-pairs cosine)
      - Effective dimensionality (Participation Ratio) across pairs & scale
"""

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import (  # noqa: E402
    ClampedRunner,
    TwinWorldPair,
    build_4d_query_mask,
    build_twin_probes,
    clone_kv_to_cache,
    compute_ccr,
    extract_kv_list,
    paired_diff,
    splice_kv,
    summarize,
)


def build_4d_biased_mask(
    t_ctx: int,
    t_q: int,
    zero_ctx_indices: Sequence[int],
    biased_ctx_indices: Sequence[int],
    bias_value: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Additive 4D mask [1, 1, t_q, t_ctx + t_q]:
      - zero_ctx_indices   -> 0.0
      - biased_ctx_indices -> bias_value (e.g. -delta_b on raw S1_A)
      - all other ctx cols -> -inf
      - causal query block -> 0.0 (lower tri) / -inf (upper tri)
    """
    neg_inf = float("-inf")
    mask = torch.full((1, 1, t_q, t_ctx + t_q), neg_inf, device=device, dtype=dtype)
    if len(zero_ctx_indices) > 0:
        mask[:, :, :, torch.tensor(zero_ctx_indices, device=device, dtype=torch.long)] = 0.0
    if len(biased_ctx_indices) > 0:
        mask[:, :, :, torch.tensor(biased_ctx_indices, device=device, dtype=torch.long)] = float(bias_value)
    causal = torch.triu(torch.full((t_q, t_q), neg_inf, device=device, dtype=dtype), diagonal=1)
    mask[:, :, :, t_ctx:] = causal
    return mask


class ConcentrationRunner(ClampedRunner):
    def __init__(self, model_name: str, device: str = "cuda", dtype: torch.dtype = torch.float32):
        super().__init__(model_name, device=device, dtype=dtype)
        self.embed_weight = self.model.get_input_embeddings().weight.detach()  # [V, D]
        # Mean RMS norm of real token embeddings (for norm-matched raw residual injection)
        self.embed_rms = float(self.embed_weight.float().pow(2).mean(dim=-1).sqrt().mean().item())
        self.softcap = getattr(self.model.config, "final_logit_softcapping", None)
        # Neutral period token id for Wright control
        p_ids = self.tokenizer.encode(".", add_special_tokens=False)
        self.period_id = int(p_ids[0]) if len(p_ids) > 0 else int(self.tokenizer.eos_token_id)

    @torch.no_grad()
    def top_closure_logits_and_h(self, hiddens: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [V], normed_h_top [D]) at the final token of encoded context."""
        h_last = hiddens[-1][-1:, :]  # [1, D] output of final layer L-1
        h_norm = self._final_norm(h_last)
        logits = self.model.lm_head(h_norm)[0].float()
        if self.softcap is not None and self.softcap > 0:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits, h_norm[0].detach()

    @torch.no_grad()
    def make_reentry_seed(self, mode: str, logits: torch.Tensor, h_norm: torch.Tensor) -> torch.Tensor:
        """Build [1, 1, D] input embedding seed for a single concentrated re-entry step."""
        if mode == "re_null_token":
            emb = self.embed_weight[self.period_id]
        elif mode == "re_raw_resid":
            rms = h_norm.float().pow(2).mean().sqrt().clamp_min(1e-8)
            emb = (h_norm.float() * (self.embed_rms / rms)).to(self.dtype)
        elif mode == "re_soft_embed":
            probs = torch.softmax(logits.float() / 1.0, dim=-1).to(self.dtype)
            emb = probs @ self.embed_weight
        elif mode in ("re_sharp_embed", "re_sharp_blind"):
            probs = torch.softmax(logits.float() / 0.3, dim=-1).to(self.dtype)
            emb = probs @ self.embed_weight
        else:
            raise ValueError(f"Unknown re-entry mode: {mode}")
        return emb.view(1, 1, -1)

    @torch.no_grad()
    def append_reentry_step(
        self,
        kv_base: List[Tuple[torch.Tensor, torch.Tensor]],
        seed_emb: torch.Tensor,
        visible_ctx_during_write: Sequence[int],
        need_hidden: bool = False,
    ):
        """
        Run ONE forward step at position t_ctx using inputs_embeds=seed_emb and
        strictly masked context visibility visible_ctx_during_write.
        Returns (new_kv_list [len t_ctx+1], hiddens_at_re [L+1 list of [D]], logits_at_re [V]).
        """
        t_ctx = kv_base[0][0].shape[2]
        pos_ids = torch.tensor([[t_ctx]], device=self.device, dtype=torch.long)
        cache_pos = torch.tensor([t_ctx], device=self.device, dtype=torch.long)
        cache = clone_kv_to_cache(kv_base)
        m_write = build_4d_query_mask(t_ctx, 1, visible_ctx_during_write, self.device, self.dtype)
        masks = {l: m_write for l in range(self.num_layers)}

        with self._per_layer_mask_hooks(masks):
            out = self.model(
                inputs_embeds=seed_emb,
                past_key_values=cache,
                position_ids=pos_ids,
                cache_position=cache_pos,
                use_cache=True,
                output_hidden_states=need_hidden,
            )
        new_kv = extract_kv_list(out.past_key_values)
        logits_re = out.logits[0, -1, :].float()
        h_re = [h[0, -1, :].detach() for h in out.hidden_states] if need_hidden else None
        return new_kv, h_re, logits_re

    @torch.no_grad()
    def append_external_slot(
        self,
        kv_base: List[Tuple[torch.Tensor, torch.Tensor]],
        kv_donor_extended: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Append ONLY the final (re-entry) slot from kv_donor_extended onto kv_base (length t_ctx -> t_ctx+1)."""
        out = []
        for (kb, vb), (kd, vd) in zip(kv_base, kv_donor_extended):
            kn = torch.cat([kb, kd[:, :, -1:, :]], dim=2)
            vn = torch.cat([vb, vd[:, :, -1:, :]], dim=2)
            out.append((kn, vn))
        return out

    @torch.no_grad()
    def run_s1a_c0_checks(self, sample_pair: TwinWorldPair) -> Dict[str, object]:
        base_c0 = self.run_c0_checks(sample_pair)
        ctx_ids = sample_pair.bos_ids + sample_pair.s1_a_ids + sample_pair.s2_a_ids
        t_ctx = len(ctx_ids)
        t_q = len(sample_pair.q_ids)
        s1_start = len(sample_pair.bos_ids)
        s2_start = s1_start + len(sample_pair.s1_a_ids)
        s1_abs = list(range(s1_start, s2_start))
        s2_abs = list(range(s2_start, t_ctx))

        # 1. inputs_embeds parity vs input_ids
        ids_t = torch.tensor([ctx_ids], device=self.device, dtype=torch.long)
        out_id = self.model(input_ids=ids_t, use_cache=False).logits[0, -1].float()
        emb_t = self.model.get_input_embeddings()(ids_t)
        out_em = self.model(inputs_embeds=emb_t, use_cache=False).logits[0, -1].float()
        inputs_embeds_err = float((out_id - out_em).abs().max().item())

        # 2. Re-entry 1-slot zero-leak check (corrupt S1 AND S2 with +/-50)
        kv_base, hids = self.encode_context(ctx_ids, need_hidden=True)
        logits_top, h_norm = self.top_closure_logits_and_h(hids)
        seed = self.make_reentry_seed("re_sharp_embed", logits_top, h_norm)
        kv_ext, _, _ = self.append_reentry_step(kv_base, seed, list(range(t_ctx)))

        m_1slot = build_4d_query_mask(t_ctx + 1, t_q, [0, t_ctx], self.device, self.dtype)
        q_clean = self.query_with_masks(kv_ext, sample_pair.q_ids, {l: m_1slot for l in range(self.num_layers)})

        g = torch.Generator(device=self.device).manual_seed(999)
        kv_ext_corrupt = []
        for (k, v) in kv_ext:
            kc, vc = k.clone(), v.clone()
            kc[:, :, 1:t_ctx, :] = torch.randn(kc[:, :, 1:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            vc[:, :, 1:t_ctx, :] = torch.randn(vc[:, :, 1:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            kv_ext_corrupt.append((kc, vc))
        q_corrupt = self.query_with_masks(kv_ext_corrupt, sample_pair.q_ids, {l: m_1slot for l in range(self.num_layers)})
        reentry_zero_leak_err = float((q_clean - q_corrupt).abs().max().item())

        # 3. Blind write zero-leak check (corrupt S1+S2 during write -> 0.0 diff on re slot!)
        kv_base_corrupt = []
        for (k, v) in kv_base:
            kc, vc = k.clone(), v.clone()
            kc[:, :, 1:t_ctx, :] = torch.randn(kc[:, :, 1:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            vc[:, :, 1:t_ctx, :] = torch.randn(vc[:, :, 1:t_ctx, :].shape, generator=g, device=self.device, dtype=self.dtype) * 50.0
            kv_base_corrupt.append((kc, vc))
        kv_b1, _, _ = self.append_reentry_step(kv_base, seed, [0])
        kv_b2, _, _ = self.append_reentry_step(kv_base_corrupt, seed, [0])
        blind_write_leak_err = max(
            float((kv_b1[l][0][:, :, -1, :] - kv_b2[l][0][:, :, -1, :]).abs().max().item())
            + float((kv_b1[l][1][:, :, -1, :] - kv_b2[l][1][:, :, -1, :]).abs().max().item())
            for l in range(self.num_layers)
        )

        # 4. Bias monotonic sanity (delta_b=0 == unbiased; delta_b=50 == donor_only)
        m_unbiased = build_4d_query_mask(t_ctx, t_q, [0] + s1_abs + s2_abs, self.device, self.dtype)
        m_b0 = build_4d_biased_mask(t_ctx, t_q, [0] + s2_abs, s1_abs, 0.0, self.device, self.dtype)
        m_b50 = build_4d_biased_mask(t_ctx, t_q, [0] + s2_abs, s1_abs, -50.0, self.device, self.dtype)
        m_s2only = build_4d_query_mask(t_ctx, t_q, [0] + s2_abs, self.device, self.dtype)
        q_unb = self.query_with_masks(kv_base, sample_pair.q_ids, {l: m_unbiased for l in range(self.num_layers)})
        q_b0 = self.query_with_masks(kv_base, sample_pair.q_ids, {l: m_b0 for l in range(self.num_layers)})
        q_b50 = self.query_with_masks(kv_base, sample_pair.q_ids, {l: m_b50 for l in range(self.num_layers)})
        q_s2 = self.query_with_masks(kv_base, sample_pair.q_ids, {l: m_s2only for l in range(self.num_layers)})
        bias0_err = float((q_unb - q_b0).abs().max().item())
        bias50_err = float((q_b50 - q_s2).abs().max().item())

        passed = (
            base_c0["passed"]
            and inputs_embeds_err < 1e-4
            and reentry_zero_leak_err == 0.0
            and blind_write_leak_err == 0.0
            and bias0_err == 0.0
            and bias50_err < 1e-4
        )
        return {
            "passed": passed,
            "base_c0": base_c0,
            "inputs_embeds_err": inputs_embeds_err,
            "reentry_zero_leak_err": reentry_zero_leak_err,
            "blind_write_leak_err": blind_write_leak_err,
            "bias0_err": bias0_err,
            "bias50_err": bias50_err,
        }


# ---------------------------------------------------------------------------
# Geometric Density & Cohesion Computation
# ---------------------------------------------------------------------------

def compute_geometry_metrics(
    h_pairs_a: List[List[torch.Tensor]],  # [N_pairs][L] each [D] (layer outputs 0..L-1)
    h_pairs_b: List[List[torch.Tensor]],
    num_layers: int,
) -> Dict[str, object]:
    """
    For Twin-World pairs (A, B) at a single token position:
      - SNR_l = ||h_l^A - h_l^B|| / (0.5 * (||h_l^A|| + ||h_l^B||))
      - adj_cos = mean_l cos(dh_l, dh_{l+1})
      - global_cos = mean_{l1 < l2} cos(dh_{l1}, dh_{l2})
      - PR_l = Participation Ratio of N x D matrix of dh_l across pairs
    """
    n_p = len(h_pairs_a)
    mid = num_layers // 2
    snr_per_pair_lo = []
    snr_per_pair_hi = []
    snr_layer_accum = np.zeros(num_layers, dtype=np.float64)
    adj_cos_per_pair = []
    glob_cos_per_pair = []

    dh_by_layer = [[] for _ in range(num_layers)]

    for i in range(n_p):
        dhs = []
        snrs = []
        for l in range(num_layers):
            ha = h_pairs_a[i][l].float().cpu().numpy()
            hb = h_pairs_b[i][l].float().cpu().numpy()
            dh = ha - hb
            denom = 0.5 * (np.linalg.norm(ha) + np.linalg.norm(hb)) + 1e-12
            snr = float(np.linalg.norm(dh) / denom)
            snrs.append(snr)
            snr_layer_accum[l] += snr
            dhs.append(dh)
            dh_by_layer[l].append(dh)
        snr_per_pair_lo.append(float(np.mean(snrs[:mid])))
        snr_per_pair_hi.append(float(np.mean(snrs[mid:])))

        # Normalize dh across layers for directional cohesion
        mat = np.stack(dhs, axis=0)  # [L, D]
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
        u = mat / norms
        cmat = u @ u.T  # [L, L]
        adj = [float(cmat[l, l + 1]) for l in range(num_layers - 1)]
        tri_i, tri_j = np.triu_indices(num_layers, k=1)
        adj_cos_per_pair.append(float(np.mean(adj)))
        glob_cos_per_pair.append(float(np.mean(cmat[tri_i, tri_j])))

    # Participation ratio per quartile
    pr_by_layer = []
    for l in range(num_layers):
        X = np.stack(dh_by_layer[l], axis=0)  # [N, D]
        X = X - X.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(X, compute_uv=False)
        lam = sv ** 2
        s_lam = float(lam.sum())
        pr = float((s_lam ** 2) / (float((lam ** 2).sum()) + 1e-18)) if s_lam > 1e-12 else 0.0
        pr_by_layer.append(pr)

    return {
        "snr_lower": summarize(snr_per_pair_lo),
        "snr_upper": summarize(snr_per_pair_hi),
        "snr_per_layer": [round(float(x / n_p), 5) for x in snr_layer_accum],
        "adj_cohesion": summarize(adj_cos_per_pair),
        "global_cohesion": summarize(glob_cos_per_pair),
        "pr_lower_mean": float(np.mean(pr_by_layer[:mid])),
        "pr_upper_mean": float(np.mean(pr_by_layer[mid:])),
        "raw": {
            "snr_lower": snr_per_pair_lo,
            "snr_upper": snr_per_pair_hi,
            "adj_cohesion": adj_cos_per_pair,
            "global_cohesion": glob_cos_per_pair,
        },
    }


# ---------------------------------------------------------------------------
# Main Stage 1a Evaluation Per Family
# ---------------------------------------------------------------------------

REENTRY_MODES = ["re_null_token", "re_raw_resid", "re_soft_embed", "re_sharp_embed", "re_sharp_blind"]
BIAS_GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]


def evaluate_stage1a_family(
    runner: ConcentrationRunner,
    pairs: List[TwinWorldPair],
    run_sweep: bool = True,
    run_multistep: bool = True,
) -> Dict[str, object]:
    L = runner.num_layers
    mid = L // 2

    # Reference Stage 0 baselines
    ref_pair = {"full": [], "s2_all": [], "s2_cls": []}
    # Re-entry 1-slot & Tug-of-War results
    re_pair = {m: {"slot_all": [], "slot_low": [], "slot_up": [], "tug0": []} for m in REENTRY_MODES}
    re_world_acc = {m: [] for m in REENTRY_MODES}
    # Multi-step k = 1, 2, 3 (on re_sharp_embed, querying ONLY final slot k)
    ms_pair = {1: [], 2: [], 3: []}
    # Criticality sweeps: donor -> delta_b -> pair margins
    sweep_donors = ["diffuse_s2_all", "natural_s2_cls", "conc_re_sharp"]
    sweep_pair = {d: {b: [] for b in BIAS_GRID} for d in sweep_donors}

    # Hidden states for geometry microscope (on natural '.', re_null_token, re_sharp_embed)
    geom_h = {
        "natural_cls": ([], []),
        "re_null_token": ([], []),
        "re_sharp_embed": ([], []),
    }

    for pair in pairs:
        ctx_a = pair.bos_ids + pair.s1_a_ids + pair.s2_a_ids
        ctx_b = pair.bos_ids + pair.s1_b_ids + pair.s2_b_ids
        t_ctx = len(ctx_a)
        t_q = len(pair.q_ids)
        s1_start = len(pair.bos_ids)
        s2_start = s1_start + len(pair.s1_a_ids)
        s1_abs = list(range(s1_start, s2_start))
        s2_abs = list(range(s2_start, t_ctx))
        cls_abs = [t_ctx - 1]

        kv_a, hid_a = runner.encode_context(ctx_a, need_hidden=True)
        kv_b, hid_b = runner.encode_context(ctx_b, need_hidden=True)
        logits_top_a, hnorm_a = runner.top_closure_logits_and_h(hid_a)
        logits_top_b, hnorm_b = runner.top_closure_logits_and_h(hid_b)

        # Geometry: natural closure '.' hidden states across layers 0..L-1 (hid[1..L])
        geom_h["natural_cls"][0].append([hid_a[l + 1][-1].detach() for l in range(L)])
        geom_h["natural_cls"][1].append([hid_b[l + 1][-1].detach() for l in range(L)])

        # Build re-entry extended KVs for all 5 modes on World A & World B
        ext_a, ext_b = {}, {}
        for mode in REENTRY_MODES:
            vis_write = [0] if mode == "re_sharp_blind" else list(range(t_ctx))
            need_h = mode in ("re_null_token", "re_sharp_embed")
            sa = runner.make_reentry_seed(mode, logits_top_a, hnorm_a)
            sb = runner.make_reentry_seed(mode, logits_top_b, hnorm_b)
            kva_e, ha_e, _ = runner.append_reentry_step(kv_a, sa, vis_write, need_hidden=need_h)
            kvb_e, hb_e, _ = runner.append_reentry_step(kv_b, sb, vis_write, need_hidden=need_h)
            ext_a[mode] = kva_e
            ext_b[mode] = kvb_e
            if need_h:
                geom_h[mode][0].append(ha_e[1:])  # layers 0..L-1
                geom_h[mode][1].append(hb_e[1:])

        # Common masks
        m_full = build_4d_query_mask(t_ctx, t_q, list(range(t_ctx)), runner.device, runner.dtype)
        m_s2 = build_4d_query_mask(t_ctx, t_q, [0] + s2_abs, runner.device, runner.dtype)
        m_cls = build_4d_query_mask(t_ctx, t_q, [0] + cls_abs, runner.device, runner.dtype)

        m_re_1slot = build_4d_query_mask(t_ctx + 1, t_q, [0, t_ctx], runner.device, runner.dtype)
        m_re_bos = build_4d_query_mask(t_ctx + 1, t_q, [0], runner.device, runner.dtype)
        m_re_tug0 = build_4d_query_mask(t_ctx + 1, t_q, [0] + s1_abs + [t_ctx], runner.device, runner.dtype)

        # Spliced KVs for Tug-of-War
        kv_a_s2b = splice_kv(kv_a, kv_b, s2_start)
        kv_b_s2a = splice_kv(kv_b, kv_a, s2_start)

        # Evaluate both directions (A: tgt=A, foil=B; B: tgt=B, foil=A)
        pw_ref = {k: [] for k in ref_pair}
        pw_re = {m: {k: [] for k in re_pair[m]} for m in REENTRY_MODES}
        pw_ms = {1: [], 2: [], 3: []}
        pw_sw = {d: {b: [] for b in BIAS_GRID} for d in sweep_donors}

        worlds = [
            (kv_a, kv_a_s2b, ext_a, ext_b, logits_top_a, hnorm_a, pair.tok_a_id, pair.tok_b_id),
            (kv_b, kv_b_s2a, ext_b, ext_a, logits_top_b, hnorm_b, pair.tok_b_id, pair.tok_a_id),
        ]
        for kv_self, kv_tug_s2, e_self, e_other, lg_top, hn_top, tid, fid in worlds:
            def mg(kv, mdict) -> float:
                lg = runner.query_with_masks(kv, pair.q_ids, mdict)
                return float(lg[tid].item() - lg[fid].item())

            pw_ref["full"].append(mg(kv_self, {l: m_full for l in range(L)}))
            pw_ref["s2_all"].append(mg(kv_self, {l: m_s2 for l in range(L)}))
            pw_ref["s2_cls"].append(mg(kv_self, {l: m_cls for l in range(L)}))

            for mode in REENTRY_MODES:
                v_all = mg(e_self[mode], {l: m_re_1slot for l in range(L)})
                v_low = mg(e_self[mode], {l: (m_re_1slot if l < mid else m_re_bos) for l in range(L)})
                v_up = mg(e_self[mode], {l: (m_re_1slot if l >= mid else m_re_bos) for l in range(L)})
                # Tug-of-war: raw S1_self + re_slot_other (S2 masked out so it's 1-on-1 raw S1 vs 1 concentrated slot!)
                kv_tug_re = runner.append_external_slot(kv_self, e_other[mode])
                v_tug = mg(kv_tug_re, {l: m_re_tug0 for l in range(L)})

                pw_re[mode]["slot_all"].append(v_all)
                pw_re[mode]["slot_low"].append(v_low)
                pw_re[mode]["slot_up"].append(v_up)
                pw_re[mode]["tug0"].append(v_tug)
                re_world_acc[mode].append(1.0 if v_all > 0.0 else 0.0)

            # Multi-step frozen recirculation k = 1, 2, 3 on re_sharp_embed
            if run_multistep:
                pw_ms[1].append(pw_re["re_sharp_embed"]["slot_all"][-1])
                # Step 2: compute logits at re_1 (already in e_self['re_sharp_embed']) -> seed re_2
                kv_cur = e_self["re_sharp_embed"]
                # Run step 2 from re_1's top-layer logits
                # Recompute step 1 logits cleanly via 1-step forward? We can get logits from append_reentry_step directly!
                seed1 = runner.make_reentry_seed("re_sharp_embed", lg_top, hn_top)
                kv1, _, lg1 = runner.append_reentry_step(kv_self, seed1, list(range(t_ctx)))
                seed2 = runner.make_reentry_seed("re_sharp_embed", lg1, hn_top)
                kv2, _, lg2 = runner.append_reentry_step(kv1, seed2, list(range(t_ctx + 1)))
                m_k2 = build_4d_query_mask(t_ctx + 2, t_q, [0, t_ctx + 1], runner.device, runner.dtype)
                pw_ms[2].append(mg(kv2, {l: m_k2 for l in range(L)}))

                seed3 = runner.make_reentry_seed("re_sharp_embed", lg2, hn_top)
                kv3, _, _ = runner.append_reentry_step(kv2, seed3, list(range(t_ctx + 2)))
                m_k3 = build_4d_query_mask(t_ctx + 3, t_q, [0, t_ctx + 2], runner.device, runner.dtype)
                pw_ms[3].append(mg(kv3, {l: m_k3 for l in range(L)}))

            # Criticality sweep (attenuating raw S1_self by -delta_b while keeping donor at 0.0)
            if run_sweep:
                kv_tug_re_sharp = runner.append_external_slot(kv_self, e_other["re_sharp_embed"])
                for db in BIAS_GRID:
                    mb_s2 = build_4d_biased_mask(t_ctx, t_q, [0] + s2_abs, s1_abs, -db, runner.device, runner.dtype)
                    mb_cls = build_4d_biased_mask(t_ctx, t_q, [0] + cls_abs, s1_abs, -db, runner.device, runner.dtype)
                    mb_re = build_4d_biased_mask(t_ctx + 1, t_q, [0, t_ctx], s1_abs, -db, runner.device, runner.dtype)
                    pw_sw["diffuse_s2_all"][db].append(mg(kv_tug_s2, {l: mb_s2 for l in range(L)}))
                    pw_sw["natural_s2_cls"][db].append(mg(kv_tug_s2, {l: mb_cls for l in range(L)}))
                    pw_sw["conc_re_sharp"][db].append(mg(kv_tug_re_sharp, {l: mb_re for l in range(L)}))

        for k in ref_pair:
            ref_pair[k].append(0.5 * (pw_ref[k][0] + pw_ref[k][1]))
        for m in REENTRY_MODES:
            for k in re_pair[m]:
                re_pair[m][k].append(0.5 * (pw_re[m][k][0] + pw_re[m][k][1]))
        if run_multistep:
            for k in (1, 2, 3):
                ms_pair[k].append(0.5 * (pw_ms[k][0] + pw_ms[k][1]))
        if run_sweep:
            for d in sweep_donors:
                for db in BIAS_GRID:
                    sweep_pair[d][db].append(0.5 * (pw_sw[d][db][0] + pw_sw[d][db][1]))

    zeros = [0.0] * len(pairs)
    full_m = float(np.mean(ref_pair["full"]))

    reentry_summary = {}
    for m in REENTRY_MODES:
        sa = summarize(re_pair[m]["slot_all"])
        sl = summarize(re_pair[m]["slot_low"])
        su = summarize(re_pair[m]["slot_up"])
        tg = summarize(re_pair[m]["tug0"])
        ccr = compute_ccr(re_pair[m]["slot_all"], ref_pair["full"], zeros)
        cdr0 = (full_m - tg["mean"]) / (2.0 * full_m) if abs(full_m) > 1e-6 else float("nan")
        sup = sa["mean"] / (sl["mean"] + su["mean"]) if abs(sl["mean"] + su["mean"]) > 1e-3 else float("nan")
        reentry_summary[m] = {
            "slot_all": sa,
            "slot_world_acc": float(np.mean(re_world_acc[m])),
            "slot_low": sl,
            "slot_up": su,
            "super_additivity_half": sup,
            "ccr_1slot": ccr,
            "tug0": tg,
            "cdr0": cdr0,
            "vs_s2_cls": paired_diff(re_pair[m]["slot_all"], ref_pair["s2_cls"]),
            "vs_re_null": paired_diff(re_pair[m]["slot_all"], re_pair["re_null_token"]["slot_all"]),
        }

    # Summarize criticality curves
    sweep_summary = {}
    if run_sweep:
        for d in sweep_donors:
            curve = []
            for db in BIAS_GRID:
                m_val = float(np.mean(sweep_pair[d][db]))
                cdr = (full_m - m_val) / (2.0 * full_m) if abs(full_m) > 1e-6 else float("nan")
                curve.append({"delta_b": db, "tug_margin": m_val, "cdr": cdr})
            # Critical threshold delta_b where CDR crosses 0.50 (linear interpolation)
            db50 = None
            max_slope = 0.0
            for i in range(len(curve) - 1):
                c0, c1 = curve[i]["cdr"], curve[i + 1]["cdr"]
                b0, b1 = curve[i]["delta_b"], curve[i + 1]["delta_b"]
                slope = (c1 - c0) / (b1 - b0)
                if slope > max_slope:
                    max_slope = slope
                if db50 is None and c0 <= 0.5 <= c1 and (c1 - c0) > 1e-6:
                    db50 = b0 + (0.5 - c0) * (b1 - b0) / (c1 - c0)
            if db50 is None and curve[0]["cdr"] >= 0.5:
                db50 = 0.0
            sweep_summary[d] = {
                "curve": curve,
                "delta_b_50": db50,
                "max_slope_per_nat": max_slope,
            }

    # Geometry comparisons
    geom_res = {
        k: compute_geometry_metrics(geom_h[k][0], geom_h[k][1], L)
        for k in ("natural_cls", "re_null_token", "re_sharp_embed")
    }
    geom_tests = {
        "sharp_vs_nat_snr_lower": paired_diff(geom_res["re_sharp_embed"]["raw"]["snr_lower"], geom_res["natural_cls"]["raw"]["snr_lower"]),
        "sharp_vs_nat_snr_upper": paired_diff(geom_res["re_sharp_embed"]["raw"]["snr_upper"], geom_res["natural_cls"]["raw"]["snr_upper"]),
        "sharp_vs_nat_adj_cohesion": paired_diff(geom_res["re_sharp_embed"]["raw"]["adj_cohesion"], geom_res["natural_cls"]["raw"]["adj_cohesion"]),
        "sharp_vs_nat_glob_cohesion": paired_diff(geom_res["re_sharp_embed"]["raw"]["global_cohesion"], geom_res["natural_cls"]["raw"]["global_cohesion"]),
        "sharp_vs_null_glob_cohesion": paired_diff(geom_res["re_sharp_embed"]["raw"]["global_cohesion"], geom_res["re_null_token"]["raw"]["global_cohesion"]),
    }
    # Strip raw per-pair arrays before returning compact JSON
    for k in geom_res:
        del geom_res[k]["raw"]

    return {
        "n_pairs": len(pairs),
        "ref": {k: summarize(v) for k, v in ref_pair.items()},
        "reentry": reentry_summary,
        "reentry_sharp_vs_raw_resid": paired_diff(re_pair["re_sharp_embed"]["slot_all"], re_pair["re_raw_resid"]["slot_all"]),
        "reentry_sharp_vs_s2_all": paired_diff(re_pair["re_sharp_embed"]["slot_all"], ref_pair["s2_all"]),
        "multistep": (
            {
                "k1": summarize(ms_pair[1]),
                "k2": summarize(ms_pair[2]),
                "k3": summarize(ms_pair[3]),
                "k3_minus_k1": paired_diff(ms_pair[3], ms_pair[1]),
            }
            if run_multistep else None
        ),
        "criticality_sweep": sweep_summary if run_sweep else None,
        "geometry": geom_res,
        "geometry_tests": geom_tests,
    }


def run_model(model_name: str, out_dir: Path, device: str) -> Dict[str, object]:
    t0 = time.time()
    slug = model_name.replace("/", "__")
    m_dir = out_dir / slug
    m_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== STAGE 1a: {model_name} ====================", flush=True)
    runner = ConcentrationRunner(model_name, device=device, dtype=torch.float32)
    probes = build_twin_probes(runner.tokenizer)

    c0 = runner.run_s1a_c0_checks(probes["U0_pronoun_id"][0])
    print(f"C0 Checks: passed={c0['passed']} emb_err={c0['inputs_embeds_err']:.2e} re_leak={c0['reentry_zero_leak_err']} blind_leak={c0['blind_write_leak_err']} b0={c0['bias0_err']} b50={c0['bias50_err']:.2e}", flush=True)
    if not c0["passed"]:
        raise RuntimeError(f"C0 FAILED for {model_name}: {c0}")

    fam_res = {}
    for fam in ["U0_pronoun_id", "U1_belief_who_id", "U3_hidden_cue"]:
        ft0 = time.time()
        do_sw = fam in ("U0_pronoun_id", "U3_hidden_cue")
        do_ms = fam == "U0_pronoun_id"
        res = evaluate_stage1a_family(runner, probes[fam], run_sweep=do_sw, run_multistep=do_ms)
        fam_res[fam] = res
        rf = res["ref"]
        re = res["reentry"]
        print(
            f"  [{fam:16s}] ref: full={rf['full']['mean']:+.2f} s2_all={rf['s2_all']['mean']:+.2f} s2_cls={rf['s2_cls']['mean']:+.2f} ({time.time()-ft0:.1f}s)",
            flush=True,
        )
        for m in REENTRY_MODES:
            rm = re[m]
            print(
                f"     {m:15s}: 1slot={rm['slot_all']['mean']:+.2f}({rm['slot_world_acc']*100:4.1f}%,CCR={rm['ccr_1slot']['ccr']:+.2f}) "
                f"low={rm['slot_low']['mean']:+.2f} up={rm['slot_up']['mean']:+.2f} | "
                f"tug0={rm['tug0']['mean']:+.2f}(CDR={rm['cdr0']:+.2f}) | z_vs_cls={rm['vs_s2_cls']['z']:+.1f} z_vs_null={rm['vs_re_null']['z']:+.1f}",
                flush=True,
            )
        if do_ms and res["multistep"]:
            ms = res["multistep"]
            print(
                f"     multistep(sharp): k1={ms['k1']['mean']:+.2f} -> k2={ms['k2']['mean']:+.2f} -> k3={ms['k3']['mean']:+.2f} (k3-k1 z={ms['k3_minus_k1']['z']:+.2f})",
                flush=True,
            )
        if do_sw and res["criticality_sweep"]:
            sw = res["criticality_sweep"]
            for d in ["diffuse_s2_all", "natural_s2_cls", "conc_re_sharp"]:
                cdrs = " ".join([f"{pt['delta_b']:.0f}:{pt['cdr']:+.2f}" for pt in sw[d]["curve"]])
                print(f"     sweep[{d:14s}] db50={sw[d]['delta_b_50']} slope={sw[d]['max_slope_per_nat']:.3f} | {cdrs}", flush=True)
        gm = res["geometry"]
        gt = res["geometry_tests"]
        print(
            f"     geom(SNR_lo/hi | globCos): nat={gm['natural_cls']['snr_lower']['mean']:.4f}/{gm['natural_cls']['snr_upper']['mean']:.4f}|{gm['natural_cls']['global_cohesion']['mean']:+.3f} "
            f"vs sharp={gm['re_sharp_embed']['snr_lower']['mean']:.4f}/{gm['re_sharp_embed']['snr_upper']['mean']:.4f}|{gm['re_sharp_embed']['global_cohesion']['mean']:+.3f} "
            f"(z_lo={gt['sharp_vs_nat_snr_lower']['z']:+.1f}, z_gCos={gt['sharp_vs_nat_glob_cohesion']['z']:+.1f})",
            flush=True,
        )

    w_ok = runner.verify_weights_unchanged()
    assert w_ok, "Observational purity violated!"
    report = {
        "stage": "s1a_concentration_probe",
        "model_name": model_name,
        "num_layers": runner.num_layers,
        "weights_unchanged": w_ok,
        "c0": c0,
        "families": fam_res,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(m_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description="Stage 1a Diffuse-to-Critical Concentration Probe")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen3-0.6B-Base",
            "Qwen/Qwen2.5-0.5B",
            "gpt2-large",
            "gpt2-medium",
        ],
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--out-dir",
        default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1a_concentration_probe",
    )
    parser.add_argument("--selftest-only", action="store_true")
    args = parser.parse_args()

    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        except Exception:
            pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.selftest_only:
        for m in args.models:
            r = ConcentrationRunner(m, device=args.device, dtype=torch.float32)
            p = build_twin_probes(r.tokenizer)
            c0 = r.run_s1a_c0_checks(p["U0_pronoun_id"][0])
            print(f"C0[{m}]:", json.dumps({k: v for k, v in c0.items() if k != "base_c0"}))
            assert c0["passed"], f"C0 FAILED: {c0}"
            assert r.verify_weights_unchanged()
            del r
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print("ALL STAGE 1a C0 SELFTESTS PASSED.")
        return

    summary = {}
    for m in args.models:
        rep = run_model(m, out_dir, args.device)
        summary[m] = {
            "num_layers": rep["num_layers"],
            "c0_passed": rep["c0"]["passed"],
            "weights_unchanged": rep["weights_unchanged"],
            "elapsed_sec": rep["elapsed_sec"],
            "families": rep["families"],
        }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSTAGE 1a COMPLETE. Summary saved to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
