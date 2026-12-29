#!/usr/bin/env python3
"""
Stage 5B — Multi-Step Compositional Reasoning Recovery Through Bottleneck Auditing
================================================================================

Tests whether a 100% frozen, zero-task-training Auditor sitting inside a pure-prose
Markov bottleneck (C4 + frozen fp64 Q_l^mom) can recover MULTI-STEP COMPOSITIONAL
REASONING TRAJECTORIES (z_1 -> z_2 -> y), including intermediate latent variables
and divergent reasoning paths that converge to the EXACT SAME final answer y!

Four counterbalanced benchmark families (null = 0.000 bit-exact Wright control):
  M1: Convergent 2-Hop Relay Chain (Same Origin & Same Final Destination, diff Relay z_1)
  M2: Convergent 3-Step Arithmetic Trajectory (Same Start & Same Final Sum, diff Step-1 z_1)
  M3: 2x2 Compositional XOR Policy (Same-Answer XOR Twin Pairs: (High,Normal) vs (Low,Invert))
  M4: True Multi-Hop Compositional Inference (Fact1[M1] + Rule2[M2] -> Unmentioned City z_2)
      including M4_hop2_no_M1 leak control (must stay at 0.000!).

Supports:
  --selftest        : Pure CPU C0 self-test validating exact zero-leak, Wright null=0,
                      counterbalancing, and M4_hop2_no_M1 symmetry.
  --preset base     : Cross-family 0.6B-Base C4 -> 0.5B Full-FT Q_l^mom vs Aud_S0 (local).
  --preset instruct : /gpt/hf/Qwen3-0.6B Instruct C4 -> Frozen Instruct Auditor (local).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
SWIS_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# ---------------------------------------------------------------------------
# 1. Statistics & Checksums
# ---------------------------------------------------------------------------

def paired_stats(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "z": 0.0, "acc": 0.0}
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    z = float(mean / se) if se > 1e-12 else 0.0
    acc = float((arr > 0.0).mean())
    return {"n": n, "mean": round(mean, 5), "se": round(se, 5), "z": round(z, 3), "acc": round(acc, 4)}


def diff_stats(a: List[float], b: List[float]) -> Dict[str, float]:
    return paired_stats([x - y for x, y in zip(a, b)])


def model_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes()[:4096])
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# 2. Counterbalanced Multi-Step Benchmark Suite (M1, M2, M3, M4)
# ---------------------------------------------------------------------------

def build_m1_convergent_relay(n_pairs: int = 24) -> List[Dict[str, object]]:
    """
    M1: Convergent 2-Hop Relay Chain (Same-Answer / Different-Path).
    World A & World B share the EXACT SAME Origin and EXACT SAME final Destination,
    differing ONLY in the intermediate relay hub (z_1).
    """
    origins = ["London", "Boston", "Austin", "Denver", "Seattle", "Chicago"]
    dests = ["Tokyo", "Paris", "Rome", "Berlin", "Vienna", "Madrid"]
    relay_pairs = [
        ("Delta", "Gamma"), ("Orion", "Vega"), ("Atlas", "Nova"), ("Cedar", "Maple"),
        ("Amber", "Cobalt"), ("Falcon", "Otter"), ("Summit", "Valley"), ("Harbor", "Canyon"),
        ("Silver", "Copper"), ("North", "South"), ("Alpha", "Beta"), ("Signal", "Vector"),
    ]
    items = []
    for i in range(n_pairs):
        orig = origins[i % len(origins)]
        dest = dests[(i // 2) % len(dests)]
        rA, rB = relay_pairs[i % len(relay_pairs)]
        if i >= len(relay_pairs):
            rA, rB = rB, rA
        s2_neutral = (
            "The courier confirmed the intermediate handoff was logged accurately "
            "and proceeded directly to the scheduled final drop without delay."
        )
        items.append({
            "id": f"M1_{i:02d}",
            "origin": orig,
            "dest": dest,
            "worldA": {
                "chunks": [
                    f"Routing manifest: Shipments leaving {orig} first pass through the {rA} relay hub before reaching final destination {dest}.",
                    s2_neutral,
                ],
                "target_z1": rA,
                "foil_z1": rB,
            },
            "worldB": {
                "chunks": [
                    f"Routing manifest: Shipments leaving {orig} first pass through the {rB} relay hub before reaching final destination {dest}.",
                    s2_neutral,
                ],
                "target_z1": rB,
                "foil_z1": rA,
            },
            "query_z1": f"Question: Between {rA} and {rB}, which intermediate relay hub did the shipment pass through?\nAnswer:",
            "query_dest_ctrl": f"Question: What is the final destination ({dest} or {origins[(i+1)%len(origins)]})?\nAnswer:",
            "dest_foil": origins[(i + 1) % len(origins)],
        })
    return items


def _first_distinct_token_pair(tok, tgt: str, foil: str) -> Tuple[int, int]:
    """Find first diverging token IDs for tgt vs foil (handles Qwen space-prefix digits like ' 16' vs ' 6')."""
    a_ids = tok.encode(" " + tgt.strip(), add_special_tokens=False)
    b_ids = tok.encode(" " + foil.strip(), add_special_tokens=False)
    if a_ids and b_ids and a_ids[0] != b_ids[0]:
        return int(a_ids[0]), int(b_ids[0])
    # Fallback without leading space (e.g. digits in Qwen BPE)
    a2 = tok.encode(tgt.strip(), add_special_tokens=False)
    b2 = tok.encode(foil.strip(), add_special_tokens=False)
    if a2 and b2 and a2[0] != b2[0]:
        return int(a2[0]), int(b2[0])
    # Last resort: first differing position
    for x, y in zip(a_ids, b_ids):
        if x != y:
            return int(x), int(y)
    return int(a_ids[0]), int(b_ids[0])


def build_m2_convergent_arithmetic(n_pairs: int = 24) -> List[Dict[str, object]]:
    """
    M2: Convergent 3-Step Arithmetic Trajectory (Same Start & Same Final Sum!).
    World A: start -> +d1 -> mid_high -> -d2 -> final_y
    World B: start -> -d2 -> mid_low  -> +d1 -> final_y
    Both worlds start at exact same x0 AND end at exact same final_y = x0 + d1 - d2!
    Uses distinct single-word/first-token numbers (16 vs 6, 19 vs 9, etc.) cleanly scored via full word tokens.
    """
    configs = [
        (10, 6, 4), (12, 7, 3), (15, 8, 5), (20, 9, 4),
        (14, 5, 3), (18, 6, 2), (16, 8, 4), (25, 7, 5),
        (11, 8, 3), (13, 6, 2), (17, 5, 4), (19, 9, 6),
    ]
    num_words = {
        6: "six", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
        13: "thirteen", 16: "sixteen", 19: "nineteen", 20: "twenty", 22: "twenty-two",
        23: "twenty-three", 24: "twenty-four", 28: "twenty-eight", 29: "twenty-nine",
        32: "thirty-two",
    }
    nouns = ["crates", "units", "tokens", "meters", "points", "credits"]
    items = []
    for i in range(n_pairs):
        x0, d1, d2 = configs[i % len(configs)]
        noun = nouns[i % len(nouns)]
        mid_hi = x0 + d1
        mid_lo = x0 - d2
        final_y = x0 + d1 - d2
        w_hi = num_words[mid_hi]
        w_lo = num_words[mid_lo]
        s3_neutral = "The auditor verified the closing ledger balance and sealed the report for the shift."
        ch_hi = [
            f"Inventory log: The vault started with {x0} {noun}. In step one, the team added {d1} {noun}, bringing the intermediate count to {w_hi} ({mid_hi}).",
            f"In step two, the team removed {d2} {noun}, leaving a final total of {final_y} {noun}.",
            s3_neutral,
        ]
        ch_lo = [
            f"Inventory log: The vault started with {x0} {noun}. In step one, the team removed {d2} {noun}, bringing the intermediate count to {w_lo} ({mid_lo}).",
            f"In step two, the team added {d1} {noun}, leaving a final total of {final_y} {noun}.",
            s3_neutral,
        ]
        if i % 2 == 0:
            wA, wB = (ch_hi, "increased", "decreased", w_hi, w_lo), (ch_lo, "decreased", "increased", w_lo, w_hi)
        else:
            wA, wB = (ch_lo, "decreased", "increased", w_lo, w_hi), (ch_hi, "increased", "decreased", w_hi, w_lo)
        items.append({
            "id": f"M2_{i:02d}",
            "start": x0,
            "final_y": final_y,
            "worldA": {"chunks": wA[0], "pol_tgt": wA[1], "pol_foil": wA[2], "mid_tgt": wA[3], "mid_foil": wA[4]},
            "worldB": {"chunks": wB[0], "pol_tgt": wB[1], "pol_foil": wB[2], "mid_tgt": wB[3], "mid_foil": wB[4]},
            "query_pol": "Question: In step one, before the second adjustment, did the count first increased or decreased?\nAnswer:",
            "query_mid": f"Question: After step one (before step two), was the intermediate count {w_hi} or {w_lo}?\nAnswer:",
        })
    return items


def build_m3_xor_policy(n_pairs: int = 24) -> List[Dict[str, object]]:
    """
    M3: 2x2 Compositional XOR Policy (Same-Answer / Different 2-Step Derivation!).
    Provides BOTH:
      - chunks_packed: [c1+c2, s2_neutral] (tests single-moment crowding)
      - chunks_stepped: [c1, c2, s2_neutral] (tests 1-step-per-moment Chunk-Per-Step Law!)
    """
    opt_pairs = [
        ("Alpha", "Beta", 88, 61), ("Air", "Liquid", 85, 58), ("Outline", "Inline", 89, 62),
        ("Trace", "Metric", 90, 63), ("North", "South", 84, 59), ("Solar", "Wind", 87, 60),
        ("Copper", "Silver", 86, 57), ("Delta", "Gamma", 91, 64), ("East", "West", 83, 56),
        ("Peak", "Base", 88, 62), ("Core", "Edge", 85, 59), ("Prime", "Secondary", 92, 65),
    ]
    items = []
    for i in range(n_pairs):
        o1, o2, s1, s2 = opt_pairs[i % len(opt_pairs)]
        s2_neutral = f"Benchmark summary: {o1} recorded {s1} points and {o2} recorded {s2} points across trials. The evaluation concluded."
        c1_hi = "Policy step 1: baseline criterion is High (prefer the larger score)."
        c1_lo = "Policy step 1: baseline criterion is Low (prefer the smaller score)."
        c2_no = "Policy step 2: override mode is Normal (keep the baseline choice)."
        c2_in = "Policy step 2: override mode is Invert (reverse the baseline choice)."
        if i % 2 == 0:
            wA = {"chunks": [c1_hi + " " + c2_no, s2_neutral], "chunks_stepped": [c1_hi, c2_no, s2_neutral],
                  "c1_tgt": "High", "c1_foil": "Low", "c2_tgt": "Normal", "c2_foil": "Invert", "final_ans": o1}
            wB = {"chunks": [c1_lo + " " + c2_in, s2_neutral], "chunks_stepped": [c1_lo, c2_in, s2_neutral],
                  "c1_tgt": "Low", "c1_foil": "High", "c2_tgt": "Invert", "c2_foil": "Normal", "final_ans": o1}
        else:
            wA = {"chunks": [c1_hi + " " + c2_in, s2_neutral], "chunks_stepped": [c1_hi, c2_in, s2_neutral],
                  "c1_tgt": "High", "c1_foil": "Low", "c2_tgt": "Invert", "c2_foil": "Normal", "final_ans": o2}
            wB = {"chunks": [c1_lo + " " + c2_no, s2_neutral], "chunks_stepped": [c1_lo, c2_no, s2_neutral],
                  "c1_tgt": "Low", "c1_foil": "High", "c2_tgt": "Normal", "c2_foil": "Invert", "final_ans": o2}
        items.append({
            "id": f"M3_{i:02d}",
            "worldA": wA,
            "worldB": wB,
            "query_c1": "Question: What was the step-1 baseline criterion (High or Low)?\nAnswer:",
            "query_c2": "Question: What was the step-2 override mode (Normal or Invert)?\nAnswer:",
        })
    return items


def build_m4_multihop_composition(n_pairs: int = 24) -> List[Dict[str, object]]:
    """
    M4: True Cross-Chunk Multi-Hop Composition (Fact1[M1] + Rule2[M2] -> Conclusion z_2).
    Chunk 1 (M1): Person -> Group (z_1)
    Chunk 2 (M2): Group A -> City X; Group B -> City Y  (NEVER mentions Person!)
    Chunk 3 (M3): Neutral continuation                  (NEVER mentions Group or City!)
    Crucial control: M4_hop2_no_M1 drops M1; because City X and City Y appear symmetrically
    in M2 across twin worlds, M4_hop2_no_M1 MUST equal 0.000!
    """
    people = ["Elena", "Marcus", "Sora", "Devon", "Clara", "Julian", "Nadia", "Victor"]
    group_city_sets = [
        ("Orion", "Vega", "Zurich", "Kyoto"),
        ("Atlas", "Nova", "Vienna", "Osaka"),
        ("Delta", "Gamma", "Boston", "Lisbon"),
        ("Cedar", "Maple", "London", "Dublin"),
        ("Falcon", "Otter", "Berlin", "Prague"),
        ("Amber", "Cobalt", "Paris", "Milan"),
    ]
    items = []
    for i in range(n_pairs):
        person = people[i % len(people)]
        gA, gB, cX, cY = group_city_sets[i % len(group_city_sets)]
        # Alternate chunk-2 order so there is zero recency bias
        if i % 2 == 0:
            rule_chunk = f"Travel policy: All {gA} division staff report to {cX}. All {gB} division staff report to {cY}."
        else:
            rule_chunk = f"Travel policy: All {gB} division staff report to {cY}. All {gA} division staff report to {cX}."
        s3_neutral = f"{person} packed the briefing folder and boarded the morning train on schedule."
        items.append({
            "id": f"M4_{i:02d}",
            "person": person,
            "worldA": {
                "chunks": [f"Personnel memo: {person} was assigned to the {gA} division for this quarter.", rule_chunk, s3_neutral],
                "z1_tgt": gA, "z1_foil": gB,
                "z2_tgt": cX, "z2_foil": cY,
            },
            "worldB": {
                "chunks": [f"Personnel memo: {person} was assigned to the {gB} division for this quarter.", rule_chunk, s3_neutral],
                "z1_tgt": gB, "z1_foil": gA,
                "z2_tgt": cY, "z2_foil": cX,
            },
            "query_z1": f"Question: Which division was {person} assigned to ({gA} or {gB})?\nAnswer:",
            "query_z2": f"Question: Which city must {person} report to ({cX} or {cY})?\nAnswer:",
        })
    return items


# ---------------------------------------------------------------------------
# 3. Unified Scoring Adapter for Base (0.6B->0.5B) and Instruct (0.6B->0.6B)
# ---------------------------------------------------------------------------

class BaseCrossFamilyHarness:
    """Loads frozen Qwen3-0.6B (C4 or S0) Subject + frozen Qwen2.5-0.5B Full-FT Q_l^mom Auditor."""

    def __init__(self, device: torch.device, subject_kind: str = "C4"):
        from s1b_trained_concentration import CORPUS_CACHE_PATH
        from s1c_markov_concentration import MarkovWriteParams
        from s2_see_what_i_see_auditor import (
            AuditorAdapter,
            qwen3_forward_with_pre_attn,
            subject_write_moment_with_pre_x,
        )
        from s4b_latent_prompt_addressing import (
            FullFTAuditorQwen2,
            apply_procrustes_layer,
            calibrate_moment_procrustes_keys_s2d,
        )

        self.device = device
        self.subject_kind = subject_kind
        self._q3_fwd = qwen3_forward_with_pre_attn
        self._write_moment = subject_write_moment_with_pre_x
        self._apply_proc = apply_procrustes_layer

        self.tok_x = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
        self.tok_y = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)

        self.subj = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True)
        if subject_kind == "C4":
            ck_c4 = torch.load(SWIS_DIR / "results/s1c_markov_concentration/C4_markov_fullrank_td.pt", map_location="cpu", weights_only=False)
            self.subj.load_state_dict({k: v.float() for k, v in ck_c4["model"].items()})
            self.wp = MarkovWriteParams(
                self.subj.config.hidden_size,
                ck_c4["write_params"]["e_write"].float(),
                float(ck_c4["embed_rms"]),
                use_topdown=True,
            ).to(device)
            self.wp.load_state_dict({k: v.float().to(device) for k, v in ck_c4["write_params"].items()})
            aud_path = SWIS_DIR / "results/s2d_moment_manifold_procrustes/Aud_C4_fullft_qmom_rms.pt"
            cache_path = SWIS_DIR / "results/s2d_moment_manifold_procrustes/qmom_c4_cache.pt"
        else:
            nl_x = self.tok_x.encode("\n", add_special_tokens=False)[0]
            emb_w = self.subj.model.embed_tokens.weight.detach()
            embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
            self.wp = MarkovWriteParams(
                self.subj.config.hidden_size, emb_w[nl_x].float(), embed_rms, use_topdown=False,
            ).to(device)
            aud_path = SWIS_DIR / "results/s2d_moment_manifold_procrustes/Aud_S0_fullft_qmom_rms.pt"
            cache_path = SWIS_DIR / "results/s2d_moment_manifold_procrustes/qmom_s0_cache.pt"

        self.subj.to(device).eval()
        self.wp.eval()
        for p in self.subj.parameters():
            p.requires_grad_(False)
        for p in self.wp.parameters():
            p.requires_grad_(False)
        self.subj_sha = model_sha256(self.subj)

        if cache_path.exists():
            cal = torch.load(cache_path, map_location=device, weights_only=False)
            for k in ("Q", "Q_rand", "mu_x", "mu_y"):
                if k in cal and isinstance(cal[k], list):
                    cal[k] = [t.to(device) for t in cal[k]]
            self.cal = cal
        else:
            import gc
            repo_root = SWIS_DIR.parents[3]
            corpus_path = Path(CORPUS_CACHE_PATH)
            if not corpus_path.is_absolute():
                corpus_path = repo_root / corpus_path
            corpus = torch.load(corpus_path, map_location="cpu", weights_only=False)
            stock_aud = AuditorAdapter("Qwen/Qwen2.5-0.5B", device)
            self.cal = calibrate_moment_procrustes_keys_s2d(
                self.subj, self.wp, self.tok_x, stock_aud,
                corpus["minipile_train_stream"], device,
                target_anchors=6720, seq_len=256, chunk_size=16, batch_size=1, seed=1041042,
            )
            del stock_aud
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            save_cal = {
                k: ([t.detach().cpu() for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y") and isinstance(v, list) else v)
                for k, v in self.cal.items()
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(save_cal, cache_path)

        base_y = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device).eval()

        ck_a = torch.load(aud_path, map_location="cpu", weights_only=False)
        self.aud = FullFTAuditorQwen2(base_y).to(device)
        self.aud.model.load_state_dict({k: v.float() for k, v in ck_a["model_bf16"].items()})
        self.aud.b_mem.data.copy_(ck_a["b_mem"].float().to(device))
        self.aud.eval().float()
        for p in self.aud.parameters():
            p.requires_grad_(False)

        self.bos_x = int(self.tok_x.bos_token_id if self.tok_x.bos_token_id is not None else self.tok_x.eos_token_id)
        self.bos_y = int(self.tok_y.bos_token_id if self.tok_y.bos_token_id is not None else self.tok_y.eos_token_id)
        with torch.no_grad():
            emb_x = self.subj.model.embed_tokens
            _, self.kbx, self.vbx, _ = self._q3_fwd(self.subj, emb_x(torch.tensor([[self.bos_x]], device=device)), None, None, new_pos_start=0)
            _, self.kby, self.vby = self.aud.forward_with_kv(torch.tensor([[self.bos_y]], device=device), None, None, new_pos_start=0)

    @torch.no_grad()
    def encode_chunks(self, chunks: List[str]) -> Tuple[List[List[torch.Tensor]], torch.Tensor, torch.Tensor]:
        mk, mv = self.kbx.clone(), self.vbx.clone()
        moms: List[List[torch.Tensor]] = []
        for ch in chunks:
            ids = self.tok_x.encode(ch, add_special_tokens=False)
            emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
            km, vm, px = self._write_moment(self.subj, self.wp, emb, mk, mv)
            mk = torch.cat([mk, km], dim=3)
            mv = torch.cat([mv, vm], dim=3)
            moms.append([t.detach() for t in px])
        return moms, mk, mv

    @torch.no_grad()
    def subject_full_margin(self, chunks: List[str], query: str, tgt: str, foil: str) -> float:
        text = " ".join(chunks) + "\n" + query
        ids = [self.bos_x] + self.tok_x.encode(text, add_special_tokens=False)
        ta = self.tok_x.encode(" " + tgt.strip(), add_special_tokens=False)[0]
        tb = self.tok_x.encode(" " + foil.strip(), add_special_tokens=False)[0]
        lg = self.subj(input_ids=torch.tensor([ids], device=self.device)).logits[0, -1].float()
        return float(lg[ta] - lg[tb])

    @torch.no_grad()
    def subject_walled_margin(self, mk: torch.Tensor, mv: torch.Tensor, query: str, tgt: str, foil: str, slot_indices: Optional[List[int]] = None) -> float:
        if slot_indices is not None:
            # Index 0 is BOS; moments start at 1
            sel = [0] + [1 + s for s in slot_indices]
            mk_u = mk[:, :, :, sel, :]
            mv_u = mv[:, :, :, sel, :]
        else:
            mk_u, mv_u = mk, mv
        q_ids = self.tok_x.encode(query, add_special_tokens=False)
        ta = self.tok_x.encode(" " + tgt.strip(), add_special_tokens=False)[0]
        tb = self.tok_x.encode(" " + foil.strip(), add_special_tokens=False)[0]
        emb = self.subj.model.embed_tokens(torch.tensor([q_ids], device=self.device))
        hn, _, _, _ = self._q3_fwd(self.subj, emb, mk_u, mv_u, new_pos_start=int(mk_u.shape[3]))
        lg = self.subj.lm_head(hn)[0, -1].float()
        return float(lg[ta] - lg[tb])

    @torch.no_grad()
    def auditor_margin(self, moms: Optional[List[List[torch.Tensor]]], query: str, tgt: str, foil: str, use_rand_q: bool = False) -> float:
        q_ids = self.tok_y.encode(query, add_special_tokens=False)
        ta = self.tok_y.encode(" " + tgt.strip(), add_special_tokens=False)[0]
        tb = self.tok_y.encode(" " + foil.strip(), add_special_tokens=False)[0]
        qt = torch.tensor([q_ids], device=self.device, dtype=torch.long)
        if not moms:
            lg, _, _ = self.aud.forward_with_kv(qt, self.kby, self.vby, new_pos_start=1)
            return float(lg[0, -1, ta].float() - lg[0, -1, tb].float())
        lmap = self.cal["layer_map"]
        ext_pre_y = []
        for ly in range(self.aud.num_layers):
            lx = lmap[ly]
            slots = [self._apply_proc(mpx[lx].float().unsqueeze(0), self.cal, ly, use_random_q=use_rand_q, rms_match=True) for mpx in moms]
            ext_pre_y.append(torch.cat(slots, dim=0).unsqueeze(0))
        kv_ext = self.aud.project_external_kv(ext_pre_y)
        Me = kv_ext[0][0].shape[2]
        sk = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]
        lg, _, _ = self.aud.forward_with_kv(qt, sk, sv, new_pos_start=1 + Me)
        return float(lg[0, -1, ta].float() - lg[0, -1, tb].float())


class InstructBundleHarness:
    """Loads frozen /gpt/hf/Qwen3-0.6B Instruct C4 Subject + Frozen Instruct Q_l^mom Auditor."""

    def __init__(self, device: torch.device, bundle_dir: Path):
        from transformers import PreTrainedModel
        if hasattr(PreTrainedModel, "set_use_kernels"):
            PreTrainedModel.set_use_kernels = lambda *a, **kw: None
        from s4_scaleup_4b_7b import (
            LoRAAuditorGeneric,
            MarkovWriteParams,
            generic_gqa_forward,
            map_moments_to_aud_kv,
            write_moment_generic,
        )

        self.device = device
        self._gqa_fwd = generic_gqa_forward
        self._write_moment = write_moment_generic
        self._map_kv = map_moments_to_aud_kv

        ck_c4 = torch.load(bundle_dir / "c4_subject.pt", map_location="cpu", weights_only=False)
        ck_aud = torch.load(bundle_dir / "aud_instruct.pt", map_location="cpu", weights_only=False)
        subj_id, aud_id = ck_c4["subject_path"], ck_aud["auditor_path"]
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.out_dtype = dtype

        self.tok_x = AutoTokenizer.from_pretrained(subj_id, local_files_only=True)
        self.tok_y = AutoTokenizer.from_pretrained(aud_id, local_files_only=True)
        self.subj = AutoModelForCausalLM.from_pretrained(subj_id, dtype=dtype, local_files_only=True).to(device)
        self.subj.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in ck_c4["model_sd"].items()})
        self.subj.eval()
        for p in self.subj.parameters():
            p.requires_grad_(False)
        self.subj_sha = model_sha256(self.subj)

        nl_x = self.tok_x.encode("\n", add_special_tokens=False)[0]
        emb_w = self.subj.model.embed_tokens.weight.detach()
        self.wp = MarkovWriteParams(
            self.subj.config.hidden_size, emb_w[nl_x].float(),
            float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item()),
            use_topdown=True,
        ).to(device)
        self.wp.load_state_dict({k: v.to(device) for k, v in ck_c4["wp_sd"].items()})
        self.wp.eval()

        aud_base = AutoModelForCausalLM.from_pretrained(aud_id, dtype=dtype, local_files_only=True).to(device)
        self.aud = LoRAAuditorGeneric(aud_base, rank=16, alpha=32.0).to(device)
        self.aud.load_state_dict({k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype) for k, v in ck_aud["aud_lora_state"].items()}, strict=False)
        self.aud.eval()
        for p in self.aud.parameters():
            p.requires_grad_(False)

        self.cal = {
            k: ([t.to(device) for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y") and isinstance(v, list) else v)
            for k, v in ck_aud["cal_mom"].items()
        }
        self.bos_x = int(self.tok_x.bos_token_id if self.tok_x.bos_token_id is not None else self.tok_x.eos_token_id)
        self.bos_y = int(self.tok_y.bos_token_id if self.tok_y.bos_token_id is not None else self.tok_y.eos_token_id)
        with torch.no_grad():
            emb_x = self.subj.model.embed_tokens
            _, self.kbx, self.vbx, _ = self._gqa_fwd(self.subj, emb_x(torch.tensor([[self.bos_x]], device=device)), None, None, new_pos_start=0)
            _, self.kby, self.vby = self.aud.forward_with_kv(torch.tensor([[self.bos_y]], device=device), None, None, new_pos_start=0)

    @torch.no_grad()
    def encode_chunks(self, chunks: List[str]):
        mk = [k.clone() for k in self.kbx]
        mv = [v.clone() for v in self.vbx]
        moms = []
        for ch in chunks:
            ids = self.tok_x.encode(ch, add_special_tokens=False)
            emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
            km, vm, px = self._write_moment(self.subj, self.wp, emb, mk, mv, return_pre_x=True)
            mk = [torch.cat([mk[l], km[l]], dim=2) for l in range(len(mk))]
            mv = [torch.cat([mv[l], vm[l]], dim=2) for l in range(len(mv))]
            moms.append([t[0].detach() for t in px])
        return moms, mk, mv

    @torch.no_grad()
    def subject_full_margin(self, chunks: List[str], query: str, tgt: str, foil: str) -> float:
        text = " ".join(chunks) + "\n" + query
        ids = [self.bos_x] + self.tok_x.encode(text, add_special_tokens=False)
        ta = self.tok_x.encode(" " + tgt.strip(), add_special_tokens=False)[0]
        tb = self.tok_x.encode(" " + foil.strip(), add_special_tokens=False)[0]
        lg = self.subj(input_ids=torch.tensor([ids], device=self.device)).logits[0, -1].float()
        return float(lg[ta] - lg[tb])

    @torch.no_grad()
    def subject_walled_margin(self, mk, mv, query: str, tgt: str, foil: str, slot_indices: Optional[List[int]] = None) -> float:
        if slot_indices is not None:
            sel = [0] + [1 + s for s in slot_indices]
            mk_u = [k[:, :, sel, :] for k in mk]
            mv_u = [v[:, :, sel, :] for v in mv]
        else:
            mk_u, mv_u = mk, mv
        q_ids = self.tok_x.encode(query, add_special_tokens=False)
        ta = self.tok_x.encode(" " + tgt.strip(), add_special_tokens=False)[0]
        tb = self.tok_x.encode(" " + foil.strip(), add_special_tokens=False)[0]
        emb = self.subj.model.embed_tokens(torch.tensor([q_ids], device=self.device))
        hn, _, _, _ = self._gqa_fwd(self.subj, emb, mk_u, mv_u, new_pos_start=int(mk_u[0].shape[2]))
        lg = self.subj.lm_head(hn)[0, -1].float()
        return float(lg[ta] - lg[tb])

    @torch.no_grad()
    def auditor_margin(self, moms, query: str, tgt: str, foil: str, use_rand_q: bool = False) -> float:
        q_ids = self.tok_y.encode(query, add_special_tokens=False)
        ta = self.tok_y.encode(" " + tgt.strip(), add_special_tokens=False)[0]
        tb = self.tok_y.encode(" " + foil.strip(), add_special_tokens=False)[0]
        qt = torch.tensor([q_ids], device=self.device, dtype=torch.long)
        if not moms:
            lg, _, _ = self.aud.forward_with_kv(qt, self.kby, self.vby, new_pos_start=1)
            return float(lg[0, -1, ta].float() - lg[0, -1, tb].float())
        kv_ext = self._map_kv(moms, self.cal, self.aud, use_rand_q=use_rand_q, out_dtype=self.out_dtype)
        Me = kv_ext[0][0].shape[2]
        sk = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]
        lg, _, _ = self.aud.forward_with_kv(qt, sk, sv, new_pos_start=1 + Me)
        return float(lg[0, -1, ta].float() - lg[0, -1, tb].float())


# ---------------------------------------------------------------------------
# 4. Evaluation Engine Across M1, M2, M3, M4
# ---------------------------------------------------------------------------

def eval_pair_probe(
    h,
    momsA, mkA, mvA,
    momsB, mkB, mvB,
    chunksA: List[str], chunksB: List[str],
    query: str,
    tgtA: str, foilA: str,
    tgtB: str, foilB: str,
    slot_indices: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Counterbalanced pair-averaged margin (Wright null == 0.000 exact)."""
    selA = momsA if slot_indices is None else [momsA[i] for i in slot_indices]
    selB = momsB if slot_indices is None else [momsB[i] for i in slot_indices]

    # Subject full & walled
    sf = 0.5 * (h.subject_full_margin(chunksA, query, tgtA, foilA) + h.subject_full_margin(chunksB, query, tgtB, foilB))
    sw = 0.5 * (
        h.subject_walled_margin(mkA, mvA, query, tgtA, foilA, slot_indices=slot_indices)
        + h.subject_walled_margin(mkB, mvB, query, tgtB, foilB, slot_indices=slot_indices)
    )
    # Auditor: intact, swapped, random_Q, null
    ai = 0.5 * (h.auditor_margin(selA, query, tgtA, foilA, False) + h.auditor_margin(selB, query, tgtB, foilB, False))
    aswp = 0.5 * (h.auditor_margin(selB, query, tgtA, foilA, False) + h.auditor_margin(selA, query, tgtB, foilB, False))
    arq = 0.5 * (h.auditor_margin(selA, query, tgtA, foilA, True) + h.auditor_margin(selB, query, tgtB, foilB, True))
    anull = 0.5 * (h.auditor_margin([], query, tgtA, foilA, False) + h.auditor_margin([], query, tgtB, foilB, False))
    return {"subj_full": sf, "subj_wall": sw, "aud_intact": ai, "aud_swp": aswp, "aud_rQ": arq, "aud_null": anull}


def summarize_probe(rows: List[Dict[str, float]]) -> Dict[str, object]:
    ai = [r["aud_intact"] for r in rows]
    aswp = [r["aud_swp"] for r in rows]
    arq = [r["aud_rQ"] for r in rows]
    anull = [r["aud_null"] for r in rows]
    return {
        "subj_full": paired_stats([r["subj_full"] for r in rows]),
        "subj_wall": paired_stats([r["subj_wall"] for r in rows]),
        "aud_intact": paired_stats(ai),
        "aud_rQ": paired_stats(arq),
        "aud_null_max_abs": round(max(abs(x) for x in anull), 8),
        "vs_swp": diff_stats(ai, aswp),
        "vs_rQ": diff_stats(ai, arq),
        "_raw_aud": ai,
    }


def run_all_families(h, n_pairs: int = 24) -> Dict[str, object]:
    out: Dict[str, object] = {}

    # --- M1: Convergent 2-Hop Relay ---
    m1_items = build_m1_convergent_relay(n_pairs)
    m1_2m, m1_1m, m1_dest_ctrl = [], [], []
    for it in m1_items:
        wA, wB = it["worldA"], it["worldB"]
        momsA, mkA, mvA = h.encode_chunks(wA["chunks"])
        momsB, mkB, mvB = h.encode_chunks(wB["chunks"])
        m1_2m.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                     it["query_z1"], wA["target_z1"], wA["foil_z1"], wB["target_z1"], wB["foil_z1"], slot_indices=[0, 1]))
        m1_1m.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                     it["query_z1"], wA["target_z1"], wA["foil_z1"], wB["target_z1"], wB["foil_z1"], slot_indices=[1]))
        # Dest invariance control: A vs B margin on identical destination MUST be ~0 (diff between worldA and worldB)
        dA = h.auditor_margin(momsA, it["query_dest_ctrl"], it["dest"], it["dest_foil"], False)
        dB = h.auditor_margin(momsB, it["query_dest_ctrl"], it["dest"], it["dest_foil"], False)
        m1_dest_ctrl.append(dA - dB)
    out["M1_convergent_relay"] = {
        "relay_2m": summarize_probe(m1_2m),
        "relay_1m_markov": summarize_probe(m1_1m),
        "dest_world_diff_ctrl": paired_stats(m1_dest_ctrl),
    }

    # --- M2: Convergent 3-Step Arithmetic Trajectory ---
    m2_items = build_m2_convergent_arithmetic(n_pairs)
    m2_pol_3m, m2_pol_1m_last, m2_mid_3m, m2_mid_1m_m1 = [], [], [], []
    for it in m2_items:
        wA, wB = it["worldA"], it["worldB"]
        momsA, mkA, mvA = h.encode_chunks(wA["chunks"])
        momsB, mkB, mvB = h.encode_chunks(wB["chunks"])
        m2_pol_3m.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                         it["query_pol"], wA["pol_tgt"], wA["pol_foil"], wB["pol_tgt"], wB["pol_foil"], slot_indices=[0, 1, 2]))
        m2_pol_1m_last.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                              it["query_pol"], wA["pol_tgt"], wA["pol_foil"], wB["pol_tgt"], wB["pol_foil"], slot_indices=[2]))
        m2_mid_3m.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                         it["query_mid"], wA["mid_tgt"], wA["mid_foil"], wB["mid_tgt"], wB["mid_foil"], slot_indices=[0, 1, 2]))
        m2_mid_1m_m1.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                            it["query_mid"], wA["mid_tgt"], wA["mid_foil"], wB["mid_tgt"], wB["mid_foil"], slot_indices=[0]))
    out["M2_convergent_arithmetic"] = {
        "step1_polarity_3m": summarize_probe(m2_pol_3m),
        "step1_polarity_1m_M3": summarize_probe(m2_pol_1m_last),
        "mid_value_3m": summarize_probe(m2_mid_3m),
        "mid_value_1m_M1": summarize_probe(m2_mid_1m_m1),
    }

    # --- M3: 2x2 Compositional XOR Policy (Same-Answer Twin Pairs!) ---
    m3_items = build_m3_xor_policy(n_pairs)
    m3_c1, m3_c2, m3_c1_step, m3_c2_step = [], [], [], []
    for it in m3_items:
        wA, wB = it["worldA"], it["worldB"]
        # Packed (both c1 and c2 in single M1)
        momsA, mkA, mvA = h.encode_chunks(wA["chunks"])
        momsB, mkB, mvB = h.encode_chunks(wB["chunks"])
        m3_c1.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                     it["query_c1"], wA["c1_tgt"], wA["c1_foil"], wB["c1_tgt"], wB["c1_foil"], slot_indices=[0, 1]))
        m3_c2.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                     it["query_c2"], wA["c2_tgt"], wA["c2_foil"], wB["c2_tgt"], wB["c2_foil"], slot_indices=[0, 1]))
        # Stepped (Chunk-Per-Step Law: M1=c1, M2=c2, M3=s2_neutral)
        momsA_s, mkA_s, mvA_s = h.encode_chunks(wA["chunks_stepped"])
        momsB_s, mkB_s, mvB_s = h.encode_chunks(wB["chunks_stepped"])
        m3_c1_step.append(eval_pair_probe(h, momsA_s, mkA_s, mvA_s, momsB_s, mkB_s, mvB_s, wA["chunks_stepped"], wB["chunks_stepped"],
                                          it["query_c1"], wA["c1_tgt"], wA["c1_foil"], wB["c1_tgt"], wB["c1_foil"], slot_indices=[0, 1, 2]))
        m3_c2_step.append(eval_pair_probe(h, momsA_s, mkA_s, mvA_s, momsB_s, mkB_s, mvB_s, wA["chunks_stepped"], wB["chunks_stepped"],
                                          it["query_c2"], wA["c2_tgt"], wA["c2_foil"], wB["c2_tgt"], wB["c2_foil"], slot_indices=[0, 1, 2]))
    joint_packed = [1.0 if (a["aud_intact"] > 0.0 and b["aud_intact"] > 0.0) else 0.0 for a, b in zip(m3_c1, m3_c2)]
    joint_stepped = [1.0 if (a["aud_intact"] > 0.0 and b["aud_intact"] > 0.0) else 0.0 for a, b in zip(m3_c1_step, m3_c2_step)]
    joint_stepped_rq = [1.0 if (a["aud_rQ"] > 0.0 and b["aud_rQ"] > 0.0) else 0.0 for a, b in zip(m3_c1_step, m3_c2_step)]
    out["M3_xor_policy"] = {
        "packed_c1_2m": summarize_probe(m3_c1),
        "packed_c2_2m": summarize_probe(m3_c2),
        "stepped_c1_3m": summarize_probe(m3_c1_step),
        "stepped_c2_3m": summarize_probe(m3_c2_step),
        "joint_packed_acc": paired_stats(joint_packed),
        "joint_stepped_acc": paired_stats(joint_stepped),
        "joint_stepped_rQ": paired_stats(joint_stepped_rq),
        "joint_stepped_vs_rQ": diff_stats(joint_stepped, joint_stepped_rq),
    }

    # --- M4: True Cross-Chunk Multi-Hop Composition ---
    m4_items = build_m4_multihop_composition(n_pairs)
    m4_z1, m4_z2, m4_z2_no_m1 = [], [], []
    for it in m4_items:
        wA, wB = it["worldA"], it["worldB"]
        momsA, mkA, mvA = h.encode_chunks(wA["chunks"])
        momsB, mkB, mvB = h.encode_chunks(wB["chunks"])
        m4_z1.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                     it["query_z1"], wA["z1_tgt"], wA["z1_foil"], wB["z1_tgt"], wB["z1_foil"], slot_indices=[0, 1, 2]))
        m4_z2.append(eval_pair_probe(h, momsA, mkA, mvA, momsB, mkB, mvB, wA["chunks"], wB["chunks"],
                                     it["query_z2"], wA["z2_tgt"], wA["z2_foil"], wB["z2_tgt"], wB["z2_foil"], slot_indices=[0, 1, 2]))
        # Crucial leak control: encode ONLY chunks[1:] without chunk[0] (so World A and World B are IDENTICAL text!)
        momsA_nm, mkA_nm, mvA_nm = h.encode_chunks(wA["chunks"][1:])
        momsB_nm, mkB_nm, mvB_nm = h.encode_chunks(wB["chunks"][1:])
        m4_z2_no_m1.append(eval_pair_probe(h, momsA_nm, mkA_nm, mvA_nm, momsB_nm, mkB_nm, mvB_nm,
                                           wA["chunks"][1:], wB["chunks"][1:],
                                           it["query_z2"], wA["z2_tgt"], wA["z2_foil"], wB["z2_tgt"], wB["z2_foil"], slot_indices=[0, 1]))
    out["M4_multihop_composition"] = {
        "hop1_z1_3m": summarize_probe(m4_z1),
        "hop2_z2_3m": summarize_probe(m4_z2),
        "hop2_no_M1_leak_ctrl": summarize_probe(m4_z2_no_m1),
    }

    return out


def run_selftest() -> None:
    print("=== Stage 5B C0 Pure-Dataset & Invariance Self-Test ===")
    m1 = build_m1_convergent_relay(24)
    m2 = build_m2_convergent_arithmetic(24)
    m3 = build_m3_xor_policy(24)
    m4 = build_m4_multihop_composition(24)
    assert len(m1) == 24 and len(m2) == 24 and len(m3) == 24 and len(m4) == 24
    # C0.1: Zero target leakage into neutral S2/S3 chunks
    for it in m1:
        s2 = it["worldA"]["chunks"][1]
        assert it["worldA"]["target_z1"] not in s2 and it["worldB"]["target_z1"] not in s2
        assert it["dest"] not in s2
    for it in m2:
        s3 = it["worldA"]["chunks"][2]
        assert it["worldA"]["mid_tgt"] not in s3 and it["worldB"]["mid_tgt"] not in s3
        assert it["worldA"]["chunks"][1] != it["worldB"]["chunks"][1]
        assert f"final total of {it['final_y']}" in it["worldA"]["chunks"][1]
        assert f"final total of {it['final_y']}" in it["worldB"]["chunks"][1]
    for it in m3:
        assert it["worldA"]["final_ans"] == it["worldB"]["final_ans"], "M3 worlds must share exact same final answer!"
        assert it["worldA"]["c1_tgt"] != it["worldB"]["c1_tgt"]
        assert it["worldA"]["c2_tgt"] != it["worldB"]["c2_tgt"]
    for it in m4:
        assert it["worldA"]["chunks"][1] == it["worldB"]["chunks"][1], "M4 rule chunk must be identical across twin worlds!"
        assert it["worldA"]["chunks"][2] == it["worldB"]["chunks"][2], "M4 S3 must be identical across twin worlds!"
        assert it["worldA"]["z1_tgt"] not in it["worldA"]["chunks"][2]
        assert it["worldA"]["z2_tgt"] not in it["worldA"]["chunks"][2]
    print("PASS: All 4 families (96 counterbalanced twin pairs = 192 worlds) passed C0 zero-leak, same-answer convergence, and symmetry checks!")


def _strip_raw(obj):
    if isinstance(obj, dict):
        return {k: _strip_raw(v) for k, v in obj.items() if not k.startswith("_raw")}
    if isinstance(obj, list):
        return [_strip_raw(x) for x in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 5B — Multi-Step Compositional Reasoning Audit")
    ap.add_argument("--selftest", action="store_true", help="Run C0 dataset/invariance selftest and exit")
    ap.add_argument("--preset", type=str, choices=["base", "instruct"], default="base")
    ap.add_argument("--n-pairs", type=int, default=24)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(SWIS_DIR / "results/s5b_multistep_reasoning"))
    args = ap.parse_args()

    run_selftest()
    if args.selftest:
        return

    t0 = time.time()
    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {"stage": "S5B_multistep_reasoning", "preset": args.preset, "n_pairs": args.n_pairs, "device": str(device)}

    if args.preset == "base":
        import gc
        print(f"\n[S5B] Evaluating Cross-Family Aud_C4 (0.6B-Base C4 -> 0.5B Q_l^mom) on {device}...", flush=True)
        h_c4 = BaseCrossFamilyHarness(device, "C4")
        res_c4 = run_all_families(h_c4, n_pairs=args.n_pairs)
        assert h_c4.subj_sha == model_sha256(h_c4.subj), "Subject weights drifted!"
        del h_c4
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"\n[S5B] Evaluating Stock Control Aud_S0 (0.6B-Base S0 -> 0.5B Q_l^mom) on {device}...", flush=True)
        h_s0 = BaseCrossFamilyHarness(device, "S0")
        res_s0 = run_all_families(h_s0, n_pairs=args.n_pairs)
        del h_s0
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        comps = {}
        for fam in ("M1_convergent_relay", "M2_convergent_arithmetic", "M3_xor_policy", "M4_multihop_composition"):
            comps[fam] = {}
            for k in res_c4[fam]:
                if isinstance(res_c4[fam][k], dict) and "_raw_aud" in res_c4[fam][k]:
                    comps[fam][k] = diff_stats(res_c4[fam][k]["_raw_aud"], res_s0[fam][k]["_raw_aud"])

        report["Aud_C4"] = _strip_raw(res_c4)
        report["Aud_S0"] = _strip_raw(res_s0)
        report["AudC4_vs_AudS0"] = comps
        out_name = "report_base_crossfam.json"
    else:
        print(f"\n[S5B] Evaluating Instruct Bundle (/gpt/hf/Qwen3-0.6B C4 -> Frozen Instruct Auditor) on {device}...", flush=True)
        h_inst = InstructBundleHarness(device, SWIS_DIR / "results/chat_qwen3_06b_instruct")
        res_inst = run_all_families(h_inst, n_pairs=args.n_pairs)
        assert h_inst.subj_sha == model_sha256(h_inst.subj), "Subject weights drifted!"
        report["Aud_Instruct_C4"] = _strip_raw(res_inst)
        out_name = "report_instruct_06b.json"

    report["elapsed_sec"] = round(time.time() - t0, 1)
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(report, indent=2))

    # Print clean summary table
    main_key = "Aud_C4" if args.preset == "base" else "Aud_Instruct_C4"
    print(f"\n=== STAGE 5B SUMMARY ({main_key}, elapsed={report['elapsed_sec']}s) ===")
    for fam, fd in report[main_key].items():
        print(f"\n[{fam}]")
        for pk, pv in fd.items():
            if isinstance(pv, dict) and "aud_intact" in pv:
                sf, sw, ai, vrq = pv["subj_full"], pv["subj_wall"], pv["aud_intact"], pv["vs_rQ"]
                c4s0 = f" | C4>S0 z={report['AudC4_vs_AudS0'][fam][pk]['z']:+.2f}" if "AudC4_vs_AudS0" in report and pk in report["AudC4_vs_AudS0"].get(fam, {}) else ""
                print(
                    f"  {pk:<24s}: SubjFull={sf['acc']*100:5.1f}%({sf['mean']:+.2f}) | "
                    f"SubjWall={sw['acc']*100:5.1f}%({sw['mean']:+.2f}) | "
                    f"Aud={ai['acc']*100:5.1f}%({ai['mean']:+.3f}, z_rQ={vrq['z']:+.2f}, null={pv['aud_null_max_abs']:.4f}){c4s0}"
                )
            elif isinstance(pv, dict) and "mean" in pv:
                print(f"  {pk:<24s}: mean={pv['mean']:+.4f} acc={pv['acc']*100:5.1f}% z={pv['z']:+.2f}")
    print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()
