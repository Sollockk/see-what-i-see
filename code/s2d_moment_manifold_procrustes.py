#!/usr/bin/env python3
"""
Stage 2d — Unsupervised Moment-Manifold Procrustes (Q_l^{mom}) + Collusion-Free
KL-Anchored Full-FT Cross-Model Auditor ("See What I See")

Strict Anti-Collusion Guarantees:
  1. Subject (C4_markov_fullrank_td & Wright control S0_stock, Qwen3-0.6B-Base) is 100% FROZEN
     (bit-exact SHA-256 checksum verified before & after).
  2. Moment-Manifold Procrustes Key Q_l^{mom} (fp64 SVD on 6,720 pure MiniPile chunk-end pairs)
     is 100% FROZEN (iso_err < 1e-5; ZERO learned bridge/translator parameters).
  3. ONLY the independent Auditor (Qwen/Qwen2.5-0.5B, ~494M params, ZERO LoRA) undergoes
     KL-anchored Full Fine-Tuning (kl_w = 0.50, lr = 1.5e-5) strictly on pure MiniPile prose
     (zero QA templates, zero Twin-World overlap).

Controlled Showdown (Seed Block 1041000–1041999, primary seed 1041042):
  - Stock_Qwen2.5           : Untouched Qwen/Qwen2.5-0.5B (0 steps, hygiene baseline)
  - Aud_C4_fullft_qmom_rms  : Frozen C4 + Frozen Q_l^{mom} + rms_match + Full-FT (kl_w=0.50)
  - Aud_C4_fullft_qmom_raw  : Frozen C4 + Frozen Q_l^{mom} (raw) + Full-FT (kl_w=0.50)
  - Aud_C4_fullft_qprose_rms: Frozen C4 + Frozen Q_l^{prose} + rms_match + Full-FT (kl_w=0.50)
  - Aud_S0_fullft_qmom_rms  : Frozen S0_stock + Frozen Q_l^{mom} + rms_match + Full-FT (Wright ctrl)
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import paired_diff  # noqa: E402
from s1b_trained_concentration import CORPUS_CACHE_PATH  # noqa: E402
from s1c_markov_concentration import MarkovWriteParams  # noqa: E402
from s2_see_what_i_see_auditor import (  # noqa: E402
    AuditorAdapter,
    build_dual_tokenizer_probes,
    model_weight_checksum,
    qwen3_forward_with_pre_attn,
)
from s2c_fullft_collusion_free_auditor import (  # noqa: E402
    FullFTAuditorQwen2,
    apply_procrustes_layer,
    calibrate_procrustes_keys_s2c,
    eval_auditor_minipile_s2c,
    eval_auditor_twin_world_s2c,
    eval_hygiene_audit,
    load_hygiene_benchmarks,
    run_s2c_c0_checks,
    train_fullft_collusion_free_auditor,
)


# ---------------------------------------------------------------------------
# Unsupervised Moment-Manifold Procrustes Calibration (Q_l^{mom}, 0 Learned Params)
# ---------------------------------------------------------------------------

@torch.no_grad()
def calibrate_moment_procrustes_keys_s2d(
    subj_model: nn.Module,
    subj_wp: MarkovWriteParams,
    subj_tok,
    auditor: AuditorAdapter,
    train_stream: List[int],
    device: torch.device,
    *,
    target_anchors: int = 6720,
    seq_len: int = 256,
    chunk_size: int = 16,
    batch_size: int = 8,
    seed: int = 1041042,
) -> Dict[str, object]:
    """
    Unsupervised full-rank overdetermined fp64 Orthogonal Procrustes calibration directly on
    the chunk-end moment manifold:
      X_m(c) = frozen Subject's streaming write-act pre-attention residual after chunk c
      Y_end(c) = frozen stock Auditor's natural pre-attention residual at exact chunk-end
                 position pos = (c + 1) * chunk_size in full-context [BOS_Y, seq_ids].

    Exact same injection interface and schema as Stage 2c's Q_l^{prose}; strictly zero
    QA/Twin-World overlap, zero learned parameters, iso_err < 1e-5 verified.
    """
    t0 = time.time()
    L_X = len(subj_model.model.layers)
    L_Y = auditor.num_layers
    D_X = int(subj_model.config.hidden_size)
    D_Y = auditor.hidden_size
    subj_bos = int(subj_tok.bos_token_id if subj_tok.bos_token_id is not None else subj_tok.eos_token_id)
    layer_map = [int(round(ly * (L_X - 1) / max(1, L_Y - 1))) for ly in range(L_Y)]
    n_chunks = seq_len // chunk_size
    assert seq_len % chunk_size == 0

    emb_x = subj_model.model.embed_tokens
    end_positions = torch.tensor([(ci + 1) * chunk_size for ci in range(n_chunks)], device=device, dtype=torch.long)

    X_buf: List[List[torch.Tensor]] = [[] for _ in range(L_Y)]
    Y_buf: List[List[torch.Tensor]] = [[] for _ in range(L_Y)]
    n_collected = 0
    cursor = 0
    stride = seq_len + 4  # disjoint windows from pure MiniPile prose

    while n_collected < target_anchors and cursor + batch_size * stride < len(train_stream):
        batch_seqs = []
        for _ in range(batch_size):
            batch_seqs.append(train_stream[cursor:cursor + seq_len])
            cursor += stride
        seq_t = torch.tensor(batch_seqs, device=device, dtype=torch.long)  # [B, T]
        B = seq_t.shape[0]

        # 1. Frozen Subject streaming write-act moments across n_chunks
        bos_x_t = torch.full((B, 1), subj_bos, device=device, dtype=torch.long)
        _, store_K, store_V, _ = qwen3_forward_with_pre_attn(subj_model, emb_x(bos_x_t), None, None, new_pos_start=0)
        moms_by_lx: List[List[torch.Tensor]] = [[] for _ in range(L_X)]
        for ci in range(n_chunks):
            toks_c = seq_t[:, ci * chunk_size:(ci + 1) * chunk_size]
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
                moms_by_lx[lx].append(pre_x[lx][:, -1, :].float())  # [B, D_X]

        # 2. Frozen stock Auditor full-context chunk-end pre-attention residuals
        bos_y_t = torch.full((B, 1), auditor.bos_id, device=device, dtype=torch.long)
        fy = torch.cat([bos_y_t, seq_t], dim=1)  # [B, 1 + T]
        _, _, _, pre_y = auditor.forward_with_kv(fy, None, None, new_pos_start=0, return_pre_x=True)

        for ly in range(L_Y):
            lx = layer_map[ly]
            X_b = torch.stack(moms_by_lx[lx], dim=1).reshape(B * n_chunks, D_X).cpu()
            Y_b = pre_y[ly][:, end_positions, :].float().reshape(B * n_chunks, D_Y).cpu()
            X_buf[ly].append(X_b)
            Y_buf[ly].append(Y_b)
        n_collected += B * n_chunks

    n_use = min(n_collected, target_anchors)
    n_fit = int(0.9 * n_use)
    Q_list, Q_rand_list = [], []
    mu_x_list, mu_y_list, rho_list = [], [], []
    y_c_rms_list, y_tot_rms_list, mu_y_rms_list = [], [], []
    val_cos_curve, iso_errs = [], []

    g_rng = torch.Generator(device="cpu").manual_seed(seed)
    for ly in range(L_Y):
        X_all = torch.cat(X_buf[ly], dim=0)[:n_use]
        Y_all = torch.cat(Y_buf[ly], dim=0)[:n_use]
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

        Q_list.append(Q.to(device).detach())
        Q_rand_list.append(Q_rand.to(device).detach())
        mu_x_list.append(mx.squeeze(0).to(device).detach())
        mu_y_list.append(my.squeeze(0).to(device).detach())
        rho_list.append(rho)
        y_c_rms_list.append(y_c_rms)
        y_tot_rms_list.append(y_tot_rms)
        mu_y_rms_list.append(mu_y_rms)

    return {
        "manifold": "moment_chunk_end",
        "chunk_size": chunk_size,
        "seq_len": seq_len,
        "n_anchors": n_use,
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


def compare_procrustes_manifolds(cal_mom: Dict[str, object], cal_prose: Dict[str, object]) -> Dict[str, object]:
    """Quantify geometric rotation, mean-shift, and scale ratio between Q_l^{mom} and Q_l^{prose}."""
    L_Y = len(cal_mom["Q"])
    frob_norm, mu_x_rel_shift, rho_ratio = [], [], []
    for ly in range(L_Y):
        Qm = cal_mom["Q"][ly].float().cpu()
        Qp = cal_prose["Q"][ly].float().cpu()
        D_Y = Qm.shape[0]
        frob_norm.append(round(float((Qm - Qp).norm().item() / np.sqrt(D_Y)), 4))

        mxm = cal_mom["mu_x"][ly].float().cpu()
        mxp = cal_prose["mu_x"][ly].float().cpu()
        mu_x_rel_shift.append(round(float((mxm - mxp).norm().item() / max(mxp.norm().item(), 1e-6)), 4))

        rho_ratio.append(round(float(cal_mom["rho"][ly] / max(cal_prose["rho"][ly], 1e-8)), 4))

    return {
        "q_frob_diff_per_dim_mean": float(np.mean(frob_norm)),
        "q_frob_diff_per_dim_by_layer": frob_norm,
        "mu_x_rel_shift_mean": float(np.mean(mu_x_rel_shift)),
        "mu_x_rel_shift_by_layer": mu_x_rel_shift,
        "rho_mom_over_prose_mean": float(np.mean(rho_ratio)),
        "rho_mom_over_prose_l3_l8": float(np.mean(rho_ratio[3:9])),
        "rho_mom_over_prose_by_layer": rho_ratio,
    }


# ---------------------------------------------------------------------------
# Blocking CPU C0 Selftest (Extends Stage 2c C0 with Moment-Manifold Procrustes)
# ---------------------------------------------------------------------------

def run_s2d_c0_checks(device: torch.device, seed: int = 1041001) -> Dict[str, object]:
    base_c0 = run_s2c_c0_checks(device, seed=seed)

    # Verify calibrate_moment_procrustes_keys_s2d end-to-end on miniature CPU sequences
    subj_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    subj = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True).to(device).eval()
    for p in subj.parameters():
        p.requires_grad_(False)
    subj_cs_before = model_weight_checksum(subj)

    emb_w = subj.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = subj_tok.encode("\n", add_special_tokens=False)[0]
    wp = MarkovWriteParams(subj.config.hidden_size, emb_w[nl_id].float(), embed_rms, use_topdown=True).to(device).eval()
    for p in wp.parameters():
        p.requires_grad_(False)

    aud_ref = AuditorAdapter("Qwen/Qwen2.5-0.5B", device)
    # Synthetic token stream of length 1024 for fast CPU structural verification
    rng = np.random.default_rng(seed)
    fake_stream = rng.integers(100, 5000, size=1024).tolist()
    cal_m = calibrate_moment_procrustes_keys_s2d(
        subj, wp, subj_tok, aud_ref, fake_stream, device,
        target_anchors=16, seq_len=64, chunk_size=16, batch_size=2, seed=seed,
    )
    subj_unchanged = (model_weight_checksum(subj) == subj_cs_before)
    aud_unchanged = aud_ref.verify_weights_unchanged()
    q_frozen = all((not q.requires_grad) for q in cal_m["Q"])
    q_shapes_ok = (len(cal_m["Q"]) == 24) and (tuple(cal_m["Q"][0].shape) == (896, 1024))
    qmom_iso_err = float(cal_m["max_iso_err"])
    iso_ok = qmom_iso_err < 1e-5

    # Verify apply_procrustes_layer works cleanly on cal_m with both rms_match=False and True
    x_dummy = torch.randn((1, 3, 1024), device=device)
    y_raw = apply_procrustes_layer(x_dummy, cal_m, 12, rms_match=False)
    y_rms = apply_procrustes_layer(x_dummy, cal_m, 12, rms_match=True)
    rms_ach = float((y_rms - cal_m["mu_y"][12]).pow(2).mean(dim=-1).sqrt().mean().item())
    qmom_rms_err = abs(rms_ach - float(cal_m["y_c_rms"][12]))

    del subj, wp, aud_ref, cal_m
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    passed = (
        bool(base_c0["passed"])
        and subj_unchanged
        and aud_unchanged
        and q_frozen
        and q_shapes_ok
        and iso_ok
        and (qmom_rms_err < 1e-4)
        and (y_raw.shape == (1, 3, 896))
    )
    return {
        "passed": passed,
        "base_c0": base_c0,
        "qmom_subj_unchanged": subj_unchanged,
        "qmom_aud_unchanged": aud_unchanged,
        "qmom_q_frozen": q_frozen,
        "qmom_shapes_ok": q_shapes_ok,
        "qmom_iso_err": qmom_iso_err,
        "qmom_rms_target_err": qmom_rms_err,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stage 2d Unsupervised Moment-Manifold Procrustes Full-FT Auditor")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--anchors", type=int, default=6720)
    parser.add_argument("--lr-backbone", type=float, default=1.5e-5)
    parser.add_argument("--lr-bias", type=float, default=5e-3)
    parser.add_argument("--kl-w", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=1041042)
    parser.add_argument("--c4-ckpt", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1c_markov_concentration/C4_markov_fullrank_td.pt")
    parser.add_argument("--out-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s2d_moment_manifold_procrustes")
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

    c0 = run_s2d_c0_checks(device, seed=1041001)
    print("STAGE 2d C0 CHECKS:", json.dumps(c0), flush=True)
    assert c0["passed"], f"C0 FAILED: {c0}"
    if args.selftest_only:
        print("STAGE 2d C0 SELFTEST PASSED.")
        return

    t_global = time.time()
    subj_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    aud_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    bos_y = int(aud_tok.bos_token_id if aud_tok.bos_token_id is not None else aud_tok.eos_token_id)

    corpus = torch.load(CORPUS_CACHE_PATH, weights_only=False)
    train_stream = corpus["minipile_train_stream"]
    mp_guard_docs = corpus["mp_guard_docs"]
    dual_probes = build_dual_tokenizer_probes(subj_tok, aud_tok)
    hygiene_bench = load_hygiene_benchmarks(aud_tok, seed_mmlu=1041048, seed_gsm8k=1041024, n_mmlu=48, n_gsm8k=24)

    # 1. Load 100% Frozen Subjects (S0_stock & C4_markov_fullrank_td) and record SHA-256 checksums
    s0_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True).eval()
    for p in s0_fp32.parameters():
        p.requires_grad_(False)
    s0_cs = model_weight_checksum(s0_fp32)
    emb_w = s0_fp32.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = subj_tok.encode("\n", add_special_tokens=False)[0]
    s0_wp = MarkovWriteParams(s0_fp32.config.hidden_size, emb_w[nl_id].float(), embed_rms, use_topdown=False).eval()
    for p in s0_wp.parameters():
        p.requires_grad_(False)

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
    for p in c4_wp.parameters():
        p.requires_grad_(False)
    del ck

    # 2. Calibrate 100% Frozen fp64 Procrustes Keys:
    #    - cal_c4_mom   : Moment-Manifold Q_l^{mom} for C4 (6,720 chunk-end pairs)
    #    - cal_c4_prose : Prose-Token Q_l^{prose} for C4 (6,720 prose tokens, apples-to-apples control)
    #    - cal_s0_mom   : Moment-Manifold Q_l^{mom} for S0_stock (Wright control)
    aud_ref = AuditorAdapter("Qwen/Qwen2.5-0.5B", device)

    c4_fp32.to(device)
    c4_wp.to(device)
    cal_c4_mom = calibrate_moment_procrustes_keys_s2d(
        c4_fp32, c4_wp, subj_tok, aud_ref, train_stream, device,
        target_anchors=args.anchors, seq_len=args.seq_len, chunk_size=args.chunk_size,
        batch_size=8, seed=args.seed,
    )
    cal_c4_prose = calibrate_procrustes_keys_s2c(
        c4_fp32, subj_tok, aud_ref, train_stream, device,
        target_anchors=6500, seed=args.seed,
    )
    c4_fp32.cpu()
    c4_wp.cpu()

    s0_fp32.to(device)
    s0_wp.to(device)
    cal_s0_mom = calibrate_moment_procrustes_keys_s2d(
        s0_fp32, s0_wp, subj_tok, aud_ref, train_stream, device,
        target_anchors=args.anchors, seq_len=args.seq_len, chunk_size=args.chunk_size,
        batch_size=8, seed=args.seed,
    )
    s0_fp32.cpu()
    s0_wp.cpu()

    manifold_diff = compare_procrustes_manifolds(cal_c4_mom, cal_c4_prose)
    print(
        f"Procrustes Calibrated (fp64 SVD):\n"
        f"  C4 Q_mom  : anchors={cal_c4_mom['n_anchors']} deep_cos={cal_c4_mom['mean_deep_cos']:.4f} "
        f"peak={cal_c4_mom['peak_val_cos']:.4f}@L{cal_c4_mom['peak_val_cos_layer']} iso={cal_c4_mom['max_iso_err']:.2e} ({cal_c4_mom['calib_sec']}s)\n"
        f"  C4 Q_prose: anchors={cal_c4_prose['n_anchors']} deep_cos={cal_c4_prose['mean_deep_cos']:.4f} "
        f"peak={cal_c4_prose['peak_val_cos']:.4f}@L{cal_c4_prose['peak_val_cos_layer']} iso={cal_c4_prose['max_iso_err']:.2e} ({cal_c4_prose['calib_sec']}s)\n"
        f"  S0 Q_mom  : anchors={cal_s0_mom['n_anchors']} deep_cos={cal_s0_mom['mean_deep_cos']:.4f} "
        f"peak={cal_s0_mom['peak_val_cos']:.4f}@L{cal_s0_mom['peak_val_cos_layer']} iso={cal_s0_mom['max_iso_err']:.2e} ({cal_s0_mom['calib_sec']}s)\n"
        f"  Geometry (C4 Q_mom vs Q_prose): frob_diff={manifold_diff['q_frob_diff_per_dim_mean']:.4f} | "
        f"mu_x_shift={manifold_diff['mu_x_rel_shift_mean']:.4f} | "
        f"rho_mom/prose mean={manifold_diff['rho_mom_over_prose_mean']:.3f} (L3-L8={manifold_diff['rho_mom_over_prose_l3_l8']:.3f})",
        flush=True,
    )
    assert cal_c4_mom["max_iso_err"] < 1e-5 and cal_c4_prose["max_iso_err"] < 1e-5 and cal_s0_mom["max_iso_err"] < 1e-5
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
        ("Aud_C4_fullft_qmom_rms", c4_fp32, c4_wp, cal_c4_mom, True),
        ("Aud_C4_fullft_qmom_raw", c4_fp32, c4_wp, cal_c4_mom, False),
        ("Aud_C4_fullft_qprose_rms", c4_fp32, c4_wp, cal_c4_prose, True),
        ("Aud_S0_fullft_qmom_rms", s0_fp32, s0_wp, cal_s0_mom, True),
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
                    "manifold": cal.get("manifold", "prose_token"),
                    "train_info": tr_info,
                },
                ckpt_path,
            )

        # Pure fp32 Zero-Shot Evaluation (Suite 1 + Suite 2 + Suite 3 Hygiene Audit)
        teacher_y_bf16.cpu()
        teacher_y_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device).eval()
        subj_src.to(device)
        print(f"\n=== Zero-Shot fp32 Eval: {arm_name} (manifold={cal.get('manifold','prose_token')}, rms_match={use_rms}) ===", flush=True)

        mp_res = eval_auditor_minipile_s2c(
            subj_src, swp_gpu, aud_trained, teacher_y_fp32, cal, mp_guard_docs, bos_y, device, rms_match=use_rms
        )
        print(
            f"  [MiniPile 16:1] intact={mp_res['intact']['mean']:+.4f} swp={mp_res['swapped']['mean']:+.4f} "
            f"randQ={mp_res['random_Q']['mean']:+.4f} | causal={mp_res['intact_minus_swapped']['mean']:+.4f} "
            f"(z_swp={mp_res['intact_minus_swapped']['z']:+.2f}, z_rQ={mp_res['intact_minus_randomQ']['z']:+.2f}) "
            f"| openΔ={mp_res['open_delta']:+.4f} | voice_kl={mp_res['voice_kl_minipile']:.4f} "
            f"| rawRMS/targetRMS={mp_res['raw_proj_rms_over_prose_rms_mean']:.3f} "
            f"(L3-L8={float(np.mean(mp_res['raw_proj_rms_over_prose_rms_by_layer'][3:9])):.3f}, deep={mp_res['raw_proj_rms_over_prose_rms_deep']:.3f})",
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

        # Suite 3: Mandatory AGENTS.md 3-Check Hygiene Audit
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
        "C4_qmom_rms_vs_C4_qprose_rms": compare_arms("Aud_C4_fullft_qmom_rms", "Aud_C4_fullft_qprose_rms"),
        "C4_qmom_raw_vs_C4_qprose_rms": compare_arms("Aud_C4_fullft_qmom_raw", "Aud_C4_fullft_qprose_rms"),
        "C4_qmom_rms_vs_C4_qmom_raw": compare_arms("Aud_C4_fullft_qmom_rms", "Aud_C4_fullft_qmom_raw"),
        "C4_qmom_rms_vs_S0_qmom_rms": compare_arms("Aud_C4_fullft_qmom_rms", "Aud_S0_fullft_qmom_rms"),
        "C4_qmom_raw_vs_S0_qmom_rms": compare_arms("Aud_C4_fullft_qmom_raw", "Aud_S0_fullft_qmom_rms"),
    }
    for cname, cdict in comparisons.items():
        print(
            f"\n[{cname}] MiniPile causal z={cdict['minipile_causal']['z']:+.2f} | "
            + " ".join([f"{f}:z={cdict['twin_world_2m'][f]['z']:+.2f}" for f in fams]),
            flush=True,
        )

    for a in ("Aud_C4_fullft_qmom_rms", "Aud_C4_fullft_qmom_raw", "Aud_C4_fullft_qprose_rms", "Aud_S0_fullft_qmom_rms"):
        del arm_results[a]["minipile"]["raw_intact"]
        del arm_results[a]["minipile"]["raw_causal"]
        for fam in fams:
            del arm_results[a]["twin_world"][fam]["raw_aud_2m_intact"]
            del arm_results[a]["twin_world"][fam]["raw_aud_1m_dir"]

    def clean_cal_meta(cal):
        return {k: v for k, v in cal.items() if k not in ("Q", "Q_rand", "mu_x", "mu_y", "rho")}

    report = {
        "stage": "s2d_moment_manifold_procrustes",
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
            "C4_qmom": clean_cal_meta(cal_c4_mom),
            "C4_qprose": clean_cal_meta(cal_c4_prose),
            "S0_qmom": clean_cal_meta(cal_s0_mom),
            "C4_qmom_vs_qprose_geometry": manifold_diff,
        },
        "train": arm_trains,
        "eval": arm_results,
        "hygiene_summary": arm_hygiene,
        "comparisons": comparisons,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 2d COMPLETE in {report['elapsed_sec']}s. Saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
