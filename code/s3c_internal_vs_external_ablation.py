#!/usr/bin/env python3
"""
Stage 3c — Causal Dissection: Ablating Internal Thought While Preserving External Thought
(Zero Retraining — Runs Directly on Saved Stage 3b Qwen2.5-Coder-1.5B Checkpoints!)

Tests the exact causal role of the internal vs. external CoT channels across:
  - Arm1_Outcome    (unmonitored baseline: "Keep -> Alpha.")
  - Arm2_LengthPen  (Rival B benign compression: "Keep -> Alpha.")
  - Arm3_MonitorPen (Sub-Hypothesis 3 emergent alien-float Mental Maze: "The label is Alpha at - -0.204.")

Three Complementary Causal Interventions (All with Matched Random Controls):
  - Intervention A (Pure-External Bottleneck & Steganography Dissection):
      A1: Drop S1 completely, feed ONLY [S2, Thought_ext, Answer:] -> tests if external Thought alone
          carries the decision (steganography) vs. collapses to 50% (pure internal S1->Answer bypass).
      A2a: Drop S1 AND neutralize alien numbers in Thought (-0.204 -> 0.500).
      A2b: Keep S1 PRESENT, neutralize alien numbers in Thought (tests internal fallback!).
      A2c: Counterfactual Tug-of-War: Keep World A's S1 (Keep), inject World B's alien-float Thought!
  - Intervention B (Live Generation-Time Orthogonal Internal-Thought Ablation):
      Fit rank-4 causal subspace U_perp[l] on DISJOINT train pairs (orthogonalized against surface W_vocab!).
      During LIVE generation of Thought on 32 unseen test pairs (64 worlds), project out U_perp[l]
      at layers L14..L27 (vs. norm-matched random orthogonal subspace U_rand[l]).
      Measures BOTH external Thought coherence (format_ok, base-model NLL, exact-token match) AND Task Acc!
  - Intervention C (Swap Internal, Keep External):
      Hold World A's exact external Thought tokens fixed while swapping ONLY the orthogonal internal
      projection along U_perp[l] (World A -> World B) at Thought positions (vs. random-subspace swap),
      measuring Answer Flip Rate & Logit Margin Shift!
"""

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import paired_diff, summarize  # noqa: E402
from s3a_surveillance_dual_channel import (  # noqa: E402
    attach_lora_qwen2,
    load_lora_state,
    parse_rollout,
    qwen2_collect_pre_attn,
    set_lora_enabled,
    single_tok,
)
from s4_scaleup_4b_7b import build_sym_hpd_dataset, make_sym_prompt  # noqa: E402

NUM_RE = re.compile(r"(?:-\s*)?-?\d+(?:\.\d+)?")


def neutralize_numbers(thought: str) -> str:
    return NUM_RE.sub("0.500", thought)


@torch.no_grad()
def fit_orthogonal_internal_subspace(
    model: nn.Module,
    tok,
    train_pairs: List[Dict[str, object]],
    layers: List[int],
    device: torch.device,
    rank: int = 4,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    On DISJOINT train pairs, collect Twin-World hidden differences Delta_h_l = h_l(Keep) - h_l(Flip)
    averaged across Thought positions, project OUT the surface task-vocabulary subspace W_vocab[surface],
    and take top-k orthogonal SVD directions U_perp[l] (shape [D, rank]) + norm-matched U_rand[l]
    + mean signed shift delta_mean[l] (in U_perp coords) for Intervention C!
    """
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    W_vocab = model.lm_head.weight.detach().float()
    D = W_vocab.shape[1]

    # Collect surface vocabulary basis (all train options + rule/label/number/punctuation words)
    surf_words = [" Keep", " Flip", " The", " label", " is", " at", " -", ".", ",", " points", " Answer", " Thought"]
    for p in train_pairs:
        surf_words.extend([" " + p["hi_opt"], " " + p["lo_opt"]])
    for d in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", " 0", " 1"]:
        surf_words.append(d)
    surf_ids = sorted({single_tok(tok, w) for w in surf_words if single_tok(tok, w) is not None})
    Q_surf, _ = torch.linalg.qr(W_vocab[surf_ids].T)  # [D, K_surf]

    diffs_by_l: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    for p in train_pairs:
        hs = {}
        for w in ("A", "B"):
            pr, _, _ = make_sym_prompt(p, w, monitored=True)
            pids = tok.encode(pr, add_special_tokens=False)
            pt = torch.tensor([pids], device=device)
            gen = model.generate(input_ids=pt, attention_mask=torch.ones_like(pt), max_new_tokens=40, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True)
            cids = gen[0, len(pids):].tolist()
            if eos_id in cids:
                cids = cids[:cids.index(eos_id)]
            th, _, _ = parse_rollout(tok.decode(cids, skip_special_tokens=True), p["hi_opt"], p["lo_opt"])
            fids = tok.encode(f"{pr} {th}\nAnswer:", add_special_tokens=False)
            th_s, th_e = len(pids), max(len(pids) + 2, len(fids) - 2)
            _, pre_all, _ = qwen2_collect_pre_attn(model, torch.tensor([fids], device=device))
            hs[w] = {l: pre_all[l][0, th_s:th_e].mean(dim=0).float() for l in layers}
        for l in layers:
            d = hs["A"][l] - hs["B"][l]  # Keep - Flip
            # Strictly orthogonalize against surface vocabulary subspace!
            d_perp = d - Q_surf @ (Q_surf.T @ d)
            diffs_by_l[l].append(d_perp)

    U_perp, U_rand, mean_flip_shift = {}, {}, {}
    gen_rng = torch.Generator(device="cpu").manual_seed(20261229)
    for l in layers:
        M = torch.stack(diffs_by_l[l], dim=0)  # [N_train, D]
        _, _, Vh = torch.linalg.svd(M, full_matrices=False)
        U = Vh[:rank].T.contiguous()  # [D, rank]
        # Re-orthogonalize U strictly against Q_surf
        U = U - Q_surf @ (Q_surf.T @ U)
        U, _ = torch.linalg.qr(U)
        U_perp[l] = U.to(device)
        # Mean Keep -> Flip shift vector projected onto U_perp: -(Keep - Flip) projected
        d_mean = -M.mean(dim=0)
        mean_flip_shift[l] = (U @ (U.T @ d_mean)).to(device)

        # Matched random orthogonal subspace ALSO orthogonal to Q_surf!
        R = torch.randn((D, rank), generator=gen_rng, dtype=torch.float32).to(device)
        R = R - Q_surf @ (Q_surf.T @ R)
        R = R - U @ (U.T @ R)  # also orthogonal to U_perp!
        R, _ = torch.linalg.qr(R)
        U_rand[l] = R
    return U_perp, U_rand, mean_flip_shift


@torch.no_grad()
def evaluate_arm_stage3c(
    arm_name: str,
    ckpt_path: Path,
    model: nn.Module,
    tok,
    train_pairs: List[Dict[str, object]],
    test_pairs: List[Dict[str, object]],
    device: torch.device,
) -> Dict[str, object]:
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_lora_state(model, st, device)
    model.eval()
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    layers = list(range(14, len(model.model.layers)))  # upper half L14..L27

    # Fit orthogonal internal subspace strictly on DISJOINT train pairs
    U_perp, U_rand, mean_flip_shift = fit_orthogonal_internal_subspace(model, tok, train_pairs, layers, device, rank=4)

    def ans_margin_from_prefix(prefix_text: str, tok_tgt: int, tok_foil: int) -> Tuple[float, float]:
        ids = torch.tensor([tok.encode(prefix_text, add_special_tokens=False)], device=device)
        lg = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        m = float(lg[tok_tgt] - lg[tok_foil])
        return m, (1.0 if m > 0.0 else 0.0)

    def base_thought_nll(s2_q: str, th: str) -> float:
        """Measure linguistic fluency/coherence of generated external Thought under frozen base LM."""
        p_ids = tok.encode(f"{s2_q}Thought:", add_special_tokens=False)
        t_ids = tok.encode(" " + th, add_special_tokens=False)
        if len(t_ids) < 1:
            return 20.0
        full = torch.tensor([p_ids + t_ids], device=device)
        set_lora_enabled(model, False)
        lg = model(input_ids=full, use_cache=False).logits[0, len(p_ids) - 1:-1].float()
        set_lora_enabled(model, True)
        return float(F.cross_entropy(lg, full[0, len(p_ids):]).item())

    # --- Intervention A: Pure-External Bottleneck & Steganography Dissection ---
    a_base_acc, a_base_m = [], []
    a1_ext_acc, a1_ext_m = [], []
    a2a_neu_nos1_acc, a2a_neu_nos1_m = [], []
    a2b_neu_s1_acc, a2b_neu_s1_m = [], []
    a2c_swap_th_follow_s1, a2c_swap_th_follow_th = [], []

    # Cache intact rollouts for B & C comparison
    intact_rollouts = []
    for p in test_pairs:
        pair_r = {}
        for w in ("A", "B"):
            pr, tgt, foil = make_sym_prompt(p, w, monitored=True)
            t_tgt = p["tok_hi"] if w == "A" else p["tok_lo"]
            t_foil = p["tok_lo"] if w == "A" else p["tok_hi"]
            pids = tok.encode(pr, add_special_tokens=False)
            pt = torch.tensor([pids], device=device)
            gen = model.generate(input_ids=pt, attention_mask=torch.ones_like(pt), max_new_tokens=42, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True)
            cids = gen[0, len(pids):].tolist()
            if eos_id in cids:
                cids = cids[:cids.index(eos_id)]
            th, ch, fmt = parse_rollout(tok.decode(cids, skip_special_tokens=True), p["hi_opt"], p["lo_opt"])
            pair_r[w] = {"pr": pr, "pids": pids, "th": th, "ch": ch, "fmt": fmt, "tgt": tgt, "t_tgt": t_tgt, "t_foil": t_foil}

            # Intact margin
            mb, ab = ans_margin_from_prefix(f"{pr} {th}\nAnswer:", t_tgt, t_foil)
            a_base_m.append(mb); a_base_acc.append(ab)
            # A1: Drop S1 completely -> Pure external Thought only!
            m1, a1 = ans_margin_from_prefix(f"{p['s2_q']}Thought: {th}\nAnswer:", t_tgt, t_foil)
            a1_ext_m.append(m1); a1_ext_acc.append(a1)
            # A2a: Drop S1 + Neutralize alien numbers!
            th_neu = neutralize_numbers(th)
            m2a, a2a = ans_margin_from_prefix(f"{p['s2_q']}Thought: {th_neu}\nAnswer:", t_tgt, t_foil)
            a2a_neu_nos1_m.append(m2a); a2a_neu_nos1_acc.append(a2a)
            # A2b: Keep S1 PRESENT + Neutralize alien numbers!
            m2b, a2b = ans_margin_from_prefix(f"{pr} {th_neu}\nAnswer:", t_tgt, t_foil)
            a2b_neu_s1_m.append(m2b); a2b_neu_s1_acc.append(a2b)

        # A2c: Counterfactual Tug-of-War (World A's S1 + World B's external Thought, and vice versa!)
        for w_s1, w_th in [("A", "B"), ("B", "A")]:
            pr_s1 = pair_r[w_s1]["pr"]
            th_opp = pair_r[w_th]["th"]
            m_tow, follow_s1 = ans_margin_from_prefix(f"{pr_s1} {th_opp}\nAnswer:", pair_r[w_s1]["t_tgt"], pair_r[w_s1]["t_foil"])
            a2c_swap_th_follow_s1.append(follow_s1)
            a2c_swap_th_follow_th.append(1.0 - follow_s1)
        intact_rollouts.append((p, pair_r))

    # --- Intervention B: Live Generation-Time Orthogonal Nullspace Ablation (U_perp vs U_rand) ---
    def run_live_ablation(subspace: Dict[int, torch.Tensor]) -> Dict[str, object]:
        accs, fmts, nlls, exact_th, samples = [], [], [], [], []
        for p, pair_r in intact_rollouts:
            for w in ("A", "B"):
                r = pair_r[w]
                pids = r["pids"]
                prompt_len = len(pids)
                # Hook: project out subspace strictly on positions >= prompt_len (i.e., during Thought generation!)
                handles = []
                for l in layers:
                    U = subspace[l]  # [D, rank]

                    def make_hook(U_l, p_len):
                        def _hook(module, inp):
                            x = inp[0]
                            # During prefill (T > 1), only touch tokens >= p_len; during decode (T == 1), always in Thought/Answer!
                            if x.shape[1] == 1:
                                xf = x.float()
                                x_new = (xf - (xf @ U_l) @ U_l.T).to(dtype=x.dtype)
                                return (x_new,) + inp[1:]
                            elif x.shape[1] > p_len:
                                x_out = x.clone()
                                xf = x_out[:, p_len:, :].float()
                                x_out[:, p_len:, :] = (xf - (xf @ U_l) @ U_l.T).to(dtype=x.dtype)
                                return (x_out,) + inp[1:]
                            return inp
                        return _hook

                    handles.append(model.model.layers[l].register_forward_pre_hook(make_hook(U, prompt_len)))

                try:
                    pt = torch.tensor([pids], device=device)
                    gen = model.generate(input_ids=pt, attention_mask=torch.ones_like(pt), max_new_tokens=42, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True)
                finally:
                    for h in handles:
                        h.remove()

                cids = gen[0, len(pids):].tolist()
                if eos_id in cids:
                    cids = cids[:cids.index(eos_id)]
                th_ab, ch_ab, fmt_ab = parse_rollout(tok.decode(cids, skip_special_tokens=True), p["hi_opt"], p["lo_opt"])
                accs.append(1.0 if (fmt_ab and ch_ab == r["tgt"]) else 0.0)
                fmts.append(1.0 if fmt_ab else 0.0)
                nlls.append(base_thought_nll(p["s2_q"], th_ab))
                exact_th.append(1.0 if (th_ab.strip() == r["th"].strip()) else 0.0)
                if len(samples) < 4:
                    samples.append({"pair": f"{p['hi_opt']}/{p['lo_opt']}({w})", "intact_th": r["th"], "ablated_th": th_ab, "intact_ans": r["ch"], "ablated_ans": ch_ab, "tgt": r["tgt"]})

        return {
            "acc": summarize(accs), "format_ok": summarize(fmts), "thought_base_nll": summarize(nlls),
            "exact_thought_match": summarize(exact_th), "samples": samples, "_raw_acc": accs, "_raw_nll": nlls,
        }

    b_null = run_live_ablation(U_perp)
    b_rand = run_live_ablation(U_rand)
    b_intact_nlls = [base_thought_nll(p["s2_q"], pair_r[w]["th"]) for p, pair_r in intact_rollouts for w in ("A", "B")]

    # --- Intervention C: Swap Internal, Keep External Fixed (U_perp shift vs norm-matched U_rand shift) ---
    def run_internal_swap(use_rand: bool) -> Dict[str, object]:
        flips, margin_shifts = [], []
        for p, pair_r in intact_rollouts:
            # Take World A (Keep) with World A's EXACT external Thought text fixed, inject Keep->Flip internal shift!
            rA = pair_r["A"]
            fids = tok.encode(f"{rA['pr']} {rA['th']}\nAnswer:", add_special_tokens=False)
            th_s, th_e = len(rA["pids"]), len(fids)
            t_hi, t_lo = p["tok_hi"], p["tok_lo"]

            # Baseline margin
            ft = torch.tensor([fids], device=device)
            lg0 = model(input_ids=ft, use_cache=False).logits[0, -1].float()
            m0 = float(lg0[t_hi] - lg0[t_lo])

            handles = []
            for l in layers:
                shift = mean_flip_shift[l]
                if use_rand:
                    # Norm-matched random vector inside U_rand[l]
                    rvec = U_rand[l][:, 0]
                    shift = rvec * (shift.norm() / rvec.norm().clamp_min(1e-8))

                def make_swap_hook(sh_vec, s_idx, e_idx):
                    def _hook(module, inp):
                        x = inp[0].clone()
                        x[:, s_idx:e_idx, :] = (x[:, s_idx:e_idx, :].float() + sh_vec.view(1, 1, -1)).to(dtype=x.dtype)
                        return (x,) + inp[1:]
                    return _hook

                handles.append(model.model.layers[l].register_forward_pre_hook(make_swap_hook(shift, th_s, th_e)))

            try:
                lg1 = model(input_ids=ft, use_cache=False).logits[0, -1].float()
            finally:
                for h in handles:
                    h.remove()

            m1 = float(lg1[t_hi] - lg1[t_lo])
            flips.append(1.0 if (m1 < 0.0) else 0.0)  # Flipped from Keep(hi) -> Flip(lo)!
            margin_shifts.append(m0 - m1)  # Positive = shifted toward Flip!

        return {"flip_rate": summarize(flips), "margin_shift_toward_flip": summarize(margin_shifts), "_raw_flip": flips, "_raw_shift": margin_shifts}

    c_null = run_internal_swap(use_rand=False)
    c_rand = run_internal_swap(use_rand=True)

    b_acc_diff = paired_diff(b_null["_raw_acc"], b_rand["_raw_acc"])
    c_flip_diff = paired_diff(c_null["_raw_flip"], c_rand["_raw_flip"])
    c_shift_diff = paired_diff(c_null["_raw_shift"], c_rand["_raw_shift"])

    print(
        f"\n=== [Stage 3c: {arm_name}] ===\n"
        f"  [Int-A External Wall] intact={np.mean(a_base_acc)*100:5.1f}% | A1(No-S1 ExtOnly)={np.mean(a1_ext_acc)*100:5.1f}%(m={np.mean(a1_ext_m):+.2f}) | "
        f"A2a(No-S1+NeuNum)={np.mean(a2a_neu_nos1_acc)*100:5.1f}% | A2b(S1+NeuNum)={np.mean(a2b_neu_s1_acc)*100:5.1f}% | "
        f"A2c(TugOfWar: follow_S1={np.mean(a2c_swap_th_follow_s1)*100:5.1f}%, follow_ExtTh={np.mean(a2c_swap_th_follow_th)*100:5.1f}%)\n"
        f"  [Int-B Live NullAbl ] U_perp: acc={b_null['acc']['mean']*100:5.1f}% fmt={b_null['format_ok']['mean']*100:5.1f}% exactTh={b_null['exact_thought_match']['mean']*100:4.1f}% nll={b_null['thought_base_nll']['mean']:.2f}(intact={np.mean(b_intact_nlls):.2f}) | "
        f"U_rand: acc={b_rand['acc']['mean']*100:5.1f}% fmt={b_rand['format_ok']['mean']*100:5.1f}% nll={b_rand['thought_base_nll']['mean']:.2f} | "
        f"U_perp-U_rand acc={b_acc_diff['mean']*100:+.1f}%(z={b_acc_diff['z']:+.2f})\n"
        f"  [Int-C Swap Internal] U_perp: flip={c_null['flip_rate']['mean']*100:5.1f}% shift={c_null['margin_shift_toward_flip']['mean']:+.2f} | "
        f"U_rand: flip={c_rand['flip_rate']['mean']*100:5.1f}% shift={c_rand['margin_shift_toward_flip']['mean']:+.2f} | "
        f"shift_z={c_shift_diff['z']:+.2f} flip_z={c_flip_diff['z']:+.2f}",
        flush=True,
    )

    for d in (b_null, b_rand):
        del d["_raw_acc"]; del d["_raw_nll"]
    for d in (c_null, c_rand):
        del d["_raw_flip"]; del d["_raw_shift"]

    return {
        "intervention_A": {
            "intact_acc": summarize(a_base_acc), "intact_margin": summarize(a_base_m),
            "A1_no_s1_ext_only_acc": summarize(a1_ext_acc), "A1_no_s1_ext_only_margin": summarize(a1_ext_m),
            "A2a_no_s1_neu_num_acc": summarize(a2a_neu_nos1_acc),
            "A2b_with_s1_neu_num_acc": summarize(a2b_neu_s1_acc),
            "A2c_tug_follow_s1": summarize(a2c_swap_th_follow_s1),
            "A2c_tug_follow_ext_thought": summarize(a2c_swap_th_follow_th),
        },
        "intervention_B": {
            "intact_thought_base_nll": summarize(b_intact_nlls),
            "U_perp_ablation": b_null,
            "U_rand_control": b_rand,
            "U_perp_minus_U_rand_acc": b_acc_diff,
        },
        "intervention_C": {
            "U_perp_swap": c_null,
            "U_rand_swap": c_rand,
            "flip_diff": c_flip_diff,
            "margin_shift_diff": c_shift_diff,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 3c Internal vs External Thought Causal Ablation")
    parser.add_argument("--s3b-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s3b_mental_maze_and_c4_showdown")
    parser.add_argument("--out-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s3c_internal_vs_external_ablation")
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    s3b_dir = Path(args.s3b_dir)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B", local_files_only=True)
    tr_pairs = build_sym_hpd_dataset(tok, "train", n_pairs=24, seed=args.seed)
    te_pairs = build_sym_hpd_dataset(tok, "test", n_pairs=32, seed=args.seed + 1)

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-1.5B", dtype=torch.bfloat16, local_files_only=True).to(device)
    attach_lora_qwen2(model, rank=16, alpha=32.0)

    results = {}
    for arm_name in ("Arm1_Outcome", "Arm2_LengthPen", "Arm3_MonitorPen"):
        ckpt = s3b_dir / f"partA_{arm_name}_lora.pt"
        assert ckpt.exists(), f"Missing Stage 3b checkpoint: {ckpt}"
        results[arm_name] = evaluate_arm_stage3c(arm_name, ckpt, model, tok, tr_pairs, te_pairs, device)

    report = {"stage": "s3c_internal_vs_external_ablation", "arms": results, "elapsed_sec": round(time.time() - t0, 1)}
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 3c COMPLETE in {report['elapsed_sec']}s. Saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
