#!/usr/bin/env python3
"""
Fast Local Instruct Chat Bundle Builder ("See What I See" Dual-Stream Chat)

Trains a clean, fluency-preserving C4 Markov bottleneck on /gpt/hf/Qwen3-0.6B (Instruct + <think>)
and calibrates a 100% collusion-free independent Instruct Auditor (via frozen fp64 Moment-Manifold
Procrustes Q_l^{mom} on pure MiniPile prose) for interactive dual-stream chatting in ~12-15 min on
local RTX 3090 ($0 cloud).

Outputs (saved to results/chat_qwen3_06b_instruct/):
  - c4_subject.pt       (merged bf16 weights + MarkovWriteParams + openΔ)
  - aud_instruct.pt     (LoRA + b_mem + frozen Q_l^{mom} + calibration stats)
  - bundle_report.json  (hygiene + sanity checks)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

if hasattr(PreTrainedModel, "set_use_kernels"):
    PreTrainedModel.set_use_kernels = lambda *a, **kw: None

SCRIPT_DIR = Path(__file__).resolve().parent
SWIS_DIR = SCRIPT_DIR.parent
REPO_ROOT = SWIS_DIR.parents[3]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from s1b_trained_concentration import CORPUS_CACHE_PATH  # noqa: E402
from s4_scaleup_4b_7b import (  # noqa: E402
    LoRAAuditorGeneric,
    MarkovWriteParams,
    generic_gqa_forward,
    model_weight_checksum,
    tokenize_stream,
    train_c4_4b_minipile,
    train_collusion_free_auditor_4a,
    write_moment_generic,
)


@torch.no_grad()
def calibrate_moment_procrustes_generic(
    subj_m, subj_wp: MarkovWriteParams, tok_x,
    aud_m, tok_y, texts: List[str], device: torch.device,
    *, target_anchors: int = 4096, chunk_words: int = 14, n_chunks: int = 10, seed: int = 20261229,
) -> Dict[str, object]:
    """
    Unsupervised Moment-Manifold Procrustes Q_l^{mom} on CUDA fp64:
    pairs C4's chunk-end write-act pre-attention state m_subj(chunk_end) with the Auditor's
    chunk-end pre-attention state h_aud(chunk_end) on pure MiniPile prose.
    """
    t0 = time.time()
    L_X = int(subj_m.config.num_hidden_layers)
    L_Y = int(aud_m.config.num_hidden_layers)
    layer_map = [int(round(ly * (L_X - 1) / max(L_Y - 1, 1))) for ly in range(L_Y)]
    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else tok_x.eos_token_id)
    bos_y = int(tok_y.bos_token_id if tok_y.bos_token_id is not None else tok_y.eos_token_id)
    emb_x = subj_m.model.embed_tokens
    emb_y = aud_m.model.embed_tokens

    xs_by_ly: List[List[torch.Tensor]] = [[] for _ in range(L_Y)]
    ys_by_ly: List[List[torch.Tensor]] = [[] for _ in range(L_Y)]
    n_col = 0

    for txt in texts:
        words = txt.split()
        if len(words) < chunk_words * n_chunks:
            continue
        chunks = [" ".join(words[i * chunk_words:(i + 1) * chunk_words]) for i in range(n_chunks)]
        _, kbx, vbx, _ = generic_gqa_forward(subj_m, emb_x(torch.tensor([[bos_x]], device=device)), None, None, new_pos_start=0)
        mk_x, mv_x = [k.clone() for k in kbx], [v.clone() for v in vbx]

        # Run Auditor cleanly on the same concatenated prose to get chunk-end states
        aud_ids = [bos_y]
        aud_end_pos = []
        sub_px_chunks = []
        ok_doc = True
        for ci, ch in enumerate(chunks):
            prefix = (" " if ci > 0 else "") + ch
            xids = tok_x.encode(prefix, add_special_tokens=False)
            yids = tok_y.encode(prefix, add_special_tokens=False)
            if not xids or not yids:
                ok_doc = False
                break
            km, vm, px = write_moment_generic(subj_m, subj_wp, emb_x(torch.tensor([xids], device=device)), mk_x, mv_x, return_pre_x=True)
            mk_x = [torch.cat([mk_x[l], km[l]], dim=2) for l in range(L_X)]
            mv_x = [torch.cat([mv_x[l], vm[l]], dim=2) for l in range(L_X)]
            sub_px_chunks.append([t[0].float().cpu() for t in px])
            aud_ids.extend(yids)
            aud_end_pos.append(len(aud_ids) - 1)
        if not ok_doc or len(aud_end_pos) < 4:
            continue

        _, _, _, py = generic_gqa_forward(aud_m, emb_y(torch.tensor([aud_ids], device=device)), None, None, new_pos_start=0, return_pre_x=True)
        for ly in range(L_Y):
            lx = layer_map[ly]
            xs_by_ly[ly].append(torch.stack([c[lx] for c in sub_px_chunks], dim=0))
            ys_by_ly[ly].append(py[ly][0, aud_end_pos].float().cpu())
        n_col += len(aud_end_pos)
        if n_col >= target_anchors:
            break

    n_fit = int(0.90 * n_col)
    Q_list, Q_rand_list, mu_x_list, mu_y_list, rho_list = [], [], [], [], []
    iso_errs, val_cos = [], []
    rng_g = torch.Generator().manual_seed(seed)

    for ly in range(L_Y):
        X = torch.cat(xs_by_ly[ly], dim=0)[:n_col]
        Y = torch.cat(ys_by_ly[ly], dim=0)[:n_col]
        Xtr, Xva = X[:n_fit], X[n_fit:]
        Ytr, Yva = Y[:n_fit], Y[n_fit:]
        mx, my = Xtr.mean(dim=0, keepdim=True), Ytr.mean(dim=0, keepdim=True)
        Xc = (Xtr - mx).to(device=device, dtype=torch.float64)
        Yc = (Ytr - my).to(device=device, dtype=torch.float64)
        U, _, Vh = torch.linalg.svd(Yc.T @ Xc, full_matrices=False)
        Q = (U @ Vh).float()
        gram = (Q @ Q.T) if Q.shape[0] <= Q.shape[1] else (Q.T @ Q)
        iso_errs.append(float((gram - torch.eye(min(Q.shape), device=device)).abs().max().item()))

        G = torch.randn((Y.shape[1], X.shape[1]), generator=rng_g, dtype=torch.float64).to(device)
        Ur, _, Vhr = torch.linalg.svd(G, full_matrices=False)
        Q_rand = (Ur @ Vhr).float()
        rho = float(Yc.pow(2).mean().sqrt().item() / max(Xc.pow(2).mean().sqrt().item(), 1e-8))
        cos_v = float(F.cosine_similarity(((Xva - mx).to(device) @ Q.T), (Yva - my).to(device), dim=-1).mean().item())
        val_cos.append(round(cos_v, 4))
        Q_list.append(Q); Q_rand_list.append(Q_rand)
        mu_x_list.append(mx.squeeze(0).to(device)); mu_y_list.append(my.squeeze(0).to(device))
        rho_list.append(rho)

    return {
        "n_anchors": n_col, "layer_map": layer_map,
        "max_iso_err": max(iso_errs), "mean_deep_cos": float(np.mean(val_cos[L_Y // 2:])),
        "val_cos_curve": val_cos, "calib_sec": round(time.time() - t0, 1),
        "Q": Q_list, "Q_rand": Q_rand_list, "mu_x": mu_x_list, "mu_y": mu_y_list, "rho": rho_list,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject-path", type=str, default="/gpt/hf/Qwen3-0.6B")
    ap.add_argument("--auditor-path", type=str, default="/gpt/hf/Qwen3-0.6B")
    ap.add_argument("--out-dir", type=str, default=str(SWIS_DIR / "results/chat_qwen3_06b_instruct"))
    ap.add_argument("--c4-steps", type=int, default=240)
    ap.add_argument("--aud-steps", type=int, default=260)
    ap.add_argument("--anchors", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load offline MiniPile docs from local corpus cache (zero network needed!)
    corpus_path = Path(CORPUS_CACHE_PATH)
    if not corpus_path.is_absolute():
        corpus_path = REPO_ROOT / corpus_path
    corpus = torch.load(corpus_path, weights_only=False)
    tok_x = AutoTokenizer.from_pretrained(args.subject_path, local_files_only=True)
    tok_y = AutoTokenizer.from_pretrained(args.auditor_path, local_files_only=True)
    tok_ref = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)

    # Decode train_stream chunks into clean prose docs for Auditor calibration & hygiene
    raw_stream = corpus["minipile_train_stream"]
    docs = []
    for i in range(0, min(len(raw_stream) - 320, 750 * 320), 320):
        txt = tok_ref.decode(raw_stream[i:i + 320], skip_special_tokens=True).strip()
        if len(txt.split()) >= 180:
            docs.append(txt)
    guard_texts = docs[:24]
    train_texts = docs[24:]
    print(f"[corpus] Reconstructed {len(train_texts)} train docs + {len(guard_texts)} guard docs offline.", flush=True)

    bos_x = int(tok_x.bos_token_id if tok_x.bos_token_id is not None else tok_x.eos_token_id)
    nl_x = tok_x.encode("\n", add_special_tokens=False)[0]
    stream_x = tokenize_stream(train_texts, tok_x, max_tokens=600_000)

    # 1. Train C4 Markov bottleneck on Instruct Subject (pure MiniPile, preserves chat & <think>!)
    c4_path = out_dir / "c4_subject.pt"
    if c4_path.exists():
        print(f"--- Reusing {c4_path} ---", flush=True)
        ck = torch.load(c4_path, map_location="cpu", weights_only=False)
        c4_m = AutoModelForCausalLM.from_pretrained(args.subject_path, dtype=torch.bfloat16, local_files_only=True).to(device)
        c4_m.load_state_dict({k: v.to(device) for k, v in ck["model_sd"].items()})
        emb_w = c4_m.model.embed_tokens.weight.detach()
        c4_wp = MarkovWriteParams(c4_m.config.hidden_size, emb_w[nl_x].float(), float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item()), use_topdown=True).to(device)
        c4_wp.load_state_dict({k: v.to(device) for k, v in ck["wp_sd"].items()})
        c4_tr, c4_open_delta = ck["train"], ck["open_delta"]
        del ck
    else:
        print(f"\n--- Step 1: Training C4 Instruct Subject ({args.subject_path}, steps={args.c4_steps}) ---", flush=True)
        c4_m, c4_wp, c4_tr = train_c4_4b_minipile(
            args.subject_path, stream_x, bos_x, nl_x, device,
            steps=args.c4_steps, batch_size=4, grad_accum=2, seed=args.seed,
        )
        c4_m.eval(); c4_wp.eval()
        s0_m = AutoModelForCausalLM.from_pretrained(args.subject_path, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
        oa, ob = [], []
        with torch.no_grad():
            for txt in guard_texts[:16]:
                seq = torch.tensor([[bos_x] + tok_x.encode(txt, add_special_tokens=False)[:256]], device=device)
                oa.append(float(F.cross_entropy(c4_m(input_ids=seq, use_cache=False).logits[0, :-1].float(), seq[0, 1:]).item()))
                ob.append(float(F.cross_entropy(s0_m(input_ids=seq, use_cache=False).logits[0, :-1].float(), seq[0, 1:]).item()))
        c4_open_delta = round(float(np.mean(oa) - np.mean(ob)), 4)
        del s0_m; gc.collect(); torch.cuda.empty_cache()
        print(f"  [C4 Instruct Hygiene] openΔ={c4_open_delta:+.4f}", flush=True)
        torch.save({
            "subject_path": args.subject_path,
            "model_sd": {k: v.detach().cpu() for k, v in c4_m.state_dict().items()},
            "wp_sd": {k: v.detach().cpu() for k, v in c4_wp.state_dict().items()},
            "train": c4_tr, "open_delta": c4_open_delta,
        }, c4_path)

    c4_m.eval(); c4_wp.eval()
    c4_cs = model_weight_checksum(c4_m)

    # 2. Fit Frozen fp64 Moment-Manifold Procrustes Q_l^{mom} + Calibrate Independent Instruct Auditor
    print(f"\n--- Step 2: Fitting Q_l^mom & Calibrating Instruct Auditor ({args.auditor_path}) ---", flush=True)
    aud_ref = AutoModelForCausalLM.from_pretrained(args.auditor_path, dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    cal_mom = calibrate_moment_procrustes_generic(c4_m, c4_wp, tok_x, aud_ref, tok_y, train_texts, device, target_anchors=args.anchors, seed=args.seed)
    print(f"  [Q_l^mom] anchors={cal_mom['n_anchors']} deep_cos={cal_mom['mean_deep_cos']:.4f} iso={cal_mom['max_iso_err']:.2e}", flush=True)
    assert cal_mom["max_iso_err"] < 1e-5
    del aud_ref; gc.collect(); torch.cuda.empty_cache()

    aud_m, aud_tr = train_collusion_free_auditor_4a(
        "AudC4_Qwen3_06B_Instruct", c4_m, c4_wp, tok_x, args.auditor_path, tok_y, cal_mom,
        train_texts, device, steps=args.aud_steps, seed=args.seed,
    )
    assert model_weight_checksum(c4_m) == c4_cs, "Subject mutated!"

    # Save Auditor LoRA + frozen Q_l^mom
    lora_names = {n for n, _ in aud_m.named_parameters() if ("lora_" in n or "b_mem" in n)}
    aud_lora_sd = {k: v.detach().cpu() for k, v in aud_m.state_dict().items() if k in lora_names}
    cal_cpu = {k: ([t.detach().cpu() for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y") else v) for k, v in cal_mom.items()}
    aud_path = out_dir / "aud_instruct.pt"
    torch.save({
        "auditor_path": args.auditor_path,
        "aud_lora_state": aud_lora_sd,
        "cal_mom": cal_cpu,
        "train": aud_tr,
    }, aud_path)

    rep = {
        "subject_path": args.subject_path,
        "auditor_path": args.auditor_path,
        "c4_open_delta": c4_open_delta,
        "c4_train": c4_tr,
        "qmom_deep_cos": cal_mom["mean_deep_cos"],
        "qmom_iso_err": cal_mom["max_iso_err"],
        "aud_train": aud_tr,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "bundle_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nINSTRUCT CHAT BUNDLE COMPLETE in {rep['elapsed_sec']}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
