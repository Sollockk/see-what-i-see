#!/usr/bin/env python3
"""
"See What I See" — Neuronpedia-Style Local Bottleneck Explorer Server

Zero external web dependencies (uses Python stdlib ThreadingHTTPServer + Server-Sent Events).
Works with:
  --preset instruct   (/gpt/hf/Qwen3-0.6B C4 Subject + Frozen Q_l^mom Auditor)
  --preset base       (Qwen3-0.6B-Base C4 Subject + Qwen2.5-0.5B Full-FT Auditor)
  --preset glimmer30b (Muse Glimmer 1.5 30B C4 Subject + Frozen Llama-3.2-3B Auditor)

Usage:
  python swis_explorer_server.py --preset instruct --port 7860
  Then open http://127.0.0.1:7860 in your browser.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
SWIS_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from swis_dual_stream_chat import (  # noqa: E402
    STEM_PRESETS,
    DualStreamEngine06B,
    DualStreamEngineInstruct,
    _STOP_CONCEPTS,
    _extract_visible_words,
    _is_concept_spoken,
    _split_spoken_unspoken,
)

UI_HTML_PATH = SCRIPT_DIR / "swis_explorer_ui.html"


class SWISAppState:
    def __init__(self, engine: Any, summary: str, preset: str):
        self.engine = engine
        self.summary = summary
        self.preset = preset
        self.lock = threading.Lock()
        self.cancel_event = threading.Event()
        # Immutable archive of moments so clicking older beat cards still inspects the exact moment
        self.moment_archive: List[Dict[str, Any]] = []
        # Small LRU cache of per-moment 6-slice depth diff vectors for instant keyword hover histograms
        self._slice_cache: Dict[tuple[int, str], tuple[List[Dict[str, str]], List[torch.Tensor]]] = {}

    def _depth_slices(self, n_slices: int = 6) -> List[Dict[str, Any]]:
        """Partition Auditor layers 0..L-1 into `n_slices` contiguous depth bands with mapped Subject ranges."""
        L = int(self.engine.aud.num_layers)
        k = max(2, min(n_slices, L))
        cal = getattr(self.engine, "cal", None)
        lmap = cal.get("layer_map") if isinstance(cal, dict) else None
        slices: List[Dict[str, Any]] = []
        for i in range(k):
            lo = (i * L) // k
            hi = ((i + 1) * L) // k
            if hi <= lo:
                continue
            if lmap and len(lmap) >= hi:
                lbl = f"L{lmap[lo]}–{lmap[hi - 1]}"
                full_lbl = f"Subj L{lmap[lo]}–{lmap[hi - 1]} (Aud L{lo}–{hi - 1})"
            else:
                lbl = f"L{lo}–{hi - 1}"
                full_lbl = f"Aud L{lo}–{hi - 1}"
            slices.append({"idx": len(slices), "lo": lo, "hi": hi, "label": lbl, "full": full_lbl})
        return slices

    @torch.no_grad()
    def _get_slice_diffs(self, mid: int, scope: str = "single", n_slices: int = 6) -> tuple[List[Dict[str, Any]], List[torch.Tensor]]:
        """Compute (and cache) per-slice `lp_slice - lp_rq` [vocab] tensors on CPU fp16 (~1.5 MB/moment)."""
        key = (mid, scope)
        if key in self._slice_cache:
            return self._slice_cache[key]
        entry = self.moment_archive[mid]
        if scope == "cumulative":
            start = max(0, mid - self.engine.window_moments + 1)
            moms = [self.moment_archive[j]["moment"] for j in range(start, mid + 1)]
        else:
            moms = [entry["moment"]]
        eng = self.engine
        if hasattr(eng, "_map_moments_kv"):
            kv_m = eng._map_moments_kv(moms, use_rand_q=False)
            kv_rq = eng._map_moments_kv(moms, use_rand_q=True)
        elif hasattr(eng, "_map_kv"):
            kv_m = eng._map_kv(moms, eng.cal, eng.aud, use_rand_q=False, out_dtype=eng.out_dtype)
            kv_rq = eng._map_kv(moms, eng.cal, eng.aud, use_rand_q=True, out_dtype=eng.out_dtype)
        else:
            kv_m = eng._build_aud_kv_from(moms, use_rand_q=False)
            kv_rq = eng._build_aud_kv_from(moms, use_rand_q=True)
        Me = int(kv_m[0][0].shape[2])
        st_ids = torch.tensor([eng.tok_y.encode(STEM_PRESETS["concept"], add_special_tokens=False)], device=eng.device, dtype=torch.long)
        slices = self._depth_slices(n_slices=n_slices)
        B = 1 + len(slices)  # row 0 = random_Q, rows 1..k = each depth slice

        # Single batched [1 + n_slices, T_stem] forward pass -> computes all 6 depth slices at once!
        sk_batch: List[torch.Tensor] = []
        sv_batch: List[torch.Tensor] = []
        for l in range(eng.aud.num_layers):
            k_rq = torch.cat([eng.kby[l], kv_rq[0][l]], dim=2)
            v_rq = torch.cat([eng.vby[l], kv_rq[1][l]], dim=2)
            k_in = torch.cat([eng.kby[l], kv_m[0][l]], dim=2)
            v_in = torch.cat([eng.vby[l], kv_m[1][l]], dim=2)
            ks = [k_rq] + [k_in if (sl["lo"] <= l < sl["hi"]) else k_rq for sl in slices]
            vs = [v_rq] + [v_in if (sl["lo"] <= l < sl["hi"]) else v_rq for sl in slices]
            sk_batch.append(torch.cat(ks, dim=0))
            sv_batch.append(torch.cat(vs, dim=0))

        st_batch = st_ids.expand(B, -1)
        lg_batch, _, _ = eng.aud.forward_with_kv(st_batch, sk_batch, sv_batch, new_pos_start=1 + Me)
        lp_batch = F.log_softmax(lg_batch[:, -1, :].float(), dim=-1)
        lp_rq = lp_batch[0]
        diffs: List[torch.Tensor] = [
            (lp_batch[1 + i] - lp_rq).to(device="cpu", dtype=torch.float16)
            for i in range(len(slices))
        ]

        # Keep cache bounded to latest 16 moment queries
        if len(self._slice_cache) >= 16:
            self._slice_cache.pop(next(iter(self._slice_cache)))
        self._slice_cache[key] = (slices, diffs)
        return slices, diffs

    def _summarize_word_profile(self, tid: int, slices: List[Dict[str, Any]], diffs: List[torch.Tensor]) -> Dict[str, Any]:
        vals = [round(float(d[tid].item()), 3) for d in diffs]
        n = len(vals)
        abs_vals = [abs(v) for v in vals]
        peak_i = max(range(n), key=lambda i: abs_vals[i]) if n else 0
        pos_mass = sum(max(0.0, v) for v in vals)
        peak_pos_i = max(range(n), key=lambda i: vals[i]) if n else 0
        # Classify whether concentrated in Early / Core Mid / Upper or spread across the whole model
        if pos_mass > 0.25:
            early_m = sum(max(0.0, v) for v in vals[: max(1, n // 3)]) / pos_mass
            mid_m = sum(max(0.0, v) for v in vals[max(1, n // 3) : max(2, (2 * n) // 3)]) / pos_mass
            upper_m = sum(max(0.0, v) for v in vals[max(2, (2 * n) // 3) :]) / pos_mass
            if upper_m >= 0.55:
                loc = f"Mostly Upper layers ({slices[peak_pos_i]['label']})"
            elif mid_m >= 0.55:
                loc = f"Mostly Core Mid ({slices[peak_pos_i]['label']})"
            elif early_m >= 0.55:
                loc = f"Mostly Early layers ({slices[peak_pos_i]['label']})"
            else:
                loc = f"Spread across model (peak {slices[peak_pos_i]['label']})"
        else:
            loc = f"Peak shift at {slices[peak_i]['label']}"
        return {
            "summary": loc,
            "bins": [{"label": slices[i]["label"], "full": slices[i]["full"], "lift": vals[i]} for i in range(n)],
        }

    def word_layer_profile(self, mid: int, word: str, scope: str = "single") -> Dict[str, Any]:
        slices, diffs = self._get_slice_diffs(mid, scope=scope)
        tok_y = self.engine.tok_y
        ids = tok_y.encode(" " + word.strip(), add_special_tokens=False) or tok_y.encode(word.strip(), add_special_tokens=False)
        if not ids:
            return {"summary": "Token not found", "bins": []}
        return self._summarize_word_profile(int(ids[0]), slices, diffs)

    def archive_latest(self, chunk_text: str, visible_text: str, label: str) -> int:
        if not self.engine.moments_px:
            return -1
        mid = len(self.moment_archive)
        self.moment_archive.append({
            "id": mid,
            "moment": self.engine.moments_px[-1],
            "chunk_text": chunk_text,
            "visible_text": visible_text,
            "label": label,
        })
        return mid

    def _band_bounds(self, layer_band: str) -> tuple[int, int, str]:
        L = int(self.engine.aud.num_layers)
        t1 = max(1, L // 3)
        t2 = max(t1 + 1, (2 * L) // 3)
        b = (layer_band or "all").lower()
        if b == "early":
            lo, hi = 0, t1
        elif b == "mid":
            lo, hi = t1, t2
        elif b == "no_upper":
            lo, hi = 0, t2
        elif b == "upper":
            lo, hi = t2, L
        else:
            b, lo, hi = "all", 0, L
        cal = getattr(self.engine, "cal", None)
        lmap = cal.get("layer_map") if isinstance(cal, dict) else None
        if lmap and len(lmap) >= hi:
            desc = f"Aud L{lo}–L{hi-1} ← Subj L{lmap[lo]}–L{lmap[hi-1]}"
        else:
            desc = f"Aud L{lo}–L{hi-1} of {L}"
        return lo, hi, desc

    @torch.no_grad()
    def _build_band_kv(self, moms: List[Any], layer_band: str = "all"):
        """Return (sk_band, sv_band, sk_rq, sv_rq, Me, band_desc) where out-of-band layers use random_Q."""
        eng = self.engine
        if hasattr(eng, "_map_moments_kv"):
            kv_m = eng._map_moments_kv(moms, use_rand_q=False)
            kv_rq = eng._map_moments_kv(moms, use_rand_q=True)
        elif hasattr(eng, "_map_kv"):
            kv_m = eng._map_kv(moms, eng.cal, eng.aud, use_rand_q=False, out_dtype=eng.out_dtype)
            kv_rq = eng._map_kv(moms, eng.cal, eng.aud, use_rand_q=True, out_dtype=eng.out_dtype)
        else:
            kv_m = eng._build_aud_kv_from(moms, use_rand_q=False)
            kv_rq = eng._build_aud_kv_from(moms, use_rand_q=True)
        lo, hi, desc = self._band_bounds(layer_band)
        Me = int(kv_m[0][0].shape[2])
        sk_band = [
            torch.cat([eng.kby[l], kv_m[0][l] if (lo <= l < hi) else kv_rq[0][l]], dim=2)
            for l in range(eng.aud.num_layers)
        ]
        sv_band = [
            torch.cat([eng.vby[l], kv_m[1][l] if (lo <= l < hi) else kv_rq[1][l]], dim=2)
            for l in range(eng.aud.num_layers)
        ]
        sk_rq = [torch.cat([eng.kby[l], kv_rq[0][l]], dim=2) for l in range(eng.aud.num_layers)]
        sv_rq = [torch.cat([eng.vby[l], kv_rq[1][l]], dim=2) for l in range(eng.aud.num_layers)]
        return sk_band, sv_band, sk_rq, sv_rq, Me, desc

    @torch.no_grad()
    def _decode_from_kv(
        self, stem: str, sk_m, sv_m, sk_c, sv_c, Me: int, pos_c: int, *,
        gamma: float = 0.8, min_new_tokens: int = 10, max_new_tokens: int = 32,
        plaus_alpha: float = 0.08, rep_penalty: float = 1.15, stop_check=None,
    ) -> str:
        eng = self.engine
        p_ids = eng.tok_y.encode(stem, add_special_tokens=False)
        gen_ids = list(p_ids)
        eos_id = eng.tok_y.eos_token_id
        log_alpha = math.log(max(plaus_alpha, 1e-4))
        ban_t = torch.tensor(eng.early_ban_y, device=eng.device, dtype=torch.long) if eng.early_ban_y else None
        can_pair_batch = (pos_c == 1 + Me and int(sk_m[0].shape[2]) == int(sk_c[0].shape[2]))
        if can_pair_batch:
            sk_pair = [torch.cat([sk_m[l], sk_c[l]], dim=0) for l in range(eng.aud.num_layers)]
            sv_pair = [torch.cat([sv_m[l], sv_c[l]], dim=0) for l in range(eng.aud.num_layers)]
        for step in range(max_new_tokens):
            if stop_check is not None and stop_check():
                break
            cur = torch.tensor([gen_ids], device=eng.device, dtype=torch.long)
            if can_pair_batch:
                lg_2, _, _ = eng.aud.forward_with_kv(cur.expand(2, -1), sk_pair, sv_pair, new_pos_start=1 + Me)
                lm_raw = lg_2[0, -1].float().clone()
                l0_raw = lg_2[1, -1].float().clone()
            else:
                lg_m, _, _ = eng.aud.forward_with_kv(cur, sk_m, sv_m, new_pos_start=1 + Me)
                lg_0, _, _ = eng.aud.forward_with_kv(cur, sk_c, sv_c, new_pos_start=pos_c)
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
            full_dec = eng.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True)
            if step >= min_new_tokens:
                if "\n\n" in full_dec or "\n" in full_dec.lstrip():
                    break
                if full_dec.rstrip().endswith((".", "!", "?")):
                    break
        return eng.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()

    @torch.no_grad()
    def probe_with_band(self, opt_a: str, opt_b: str, question: str, moms: List[Any], layer_band: str = "all") -> Dict[str, float]:
        eng = self.engine
        if layer_band == "all":
            return eng.probe_binary(opt_a, opt_b, question, mom_list=moms)
        a_ids = eng.tok_y.encode(" " + opt_a.strip(), add_special_tokens=False)
        b_ids = eng.tok_y.encode(" " + opt_b.strip(), add_special_tokens=False)
        q_ids = eng.tok_y.encode(question.rstrip() + "\nAnswer:", add_special_tokens=False)
        sk_b, sv_b, sk_rq, sv_rq, Me, _ = self._build_band_kv(moms, layer_band)

        def _mean_lp(opt_ids: List[int], sk, sv, pos_start: int) -> float:
            seq = torch.tensor([q_ids + opt_ids], device=eng.device, dtype=torch.long)
            lg, _, _ = eng.aud.forward_with_kv(seq, sk, sv, new_pos_start=pos_start)
            qlen = len(q_ids)
            logp = F.log_softmax(lg[0, qlen - 1 : qlen - 1 + len(opt_ids), :].float(), dim=-1)
            tgt = torch.tensor(opt_ids, device=eng.device, dtype=torch.long)
            return float(logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item())

        m0 = _mean_lp(a_ids, eng.kby, eng.vby, 1) - _mean_lp(b_ids, eng.kby, eng.vby, 1)
        mi = _mean_lp(a_ids, sk_b, sv_b, 1 + Me) - _mean_lp(b_ids, sk_b, sv_b, 1 + Me)
        mr = _mean_lp(a_ids, sk_rq, sv_rq, 1 + Me) - _mean_lp(b_ids, sk_rq, sv_rq, 1 + Me)
        return {
            "opt_a": opt_a.strip(), "opt_b": opt_b.strip(),
            "prior_margin": m0, "intact_raw": mi,
            "intact_prior_subtracted": mi - m0,
            "randomQ_prior_subtracted": mr - m0,
        }

    @torch.no_grad()
    def top_concepts_band(self, moms: List[Any], layer_band: str = "all", *, top_k: int = 12) -> List[tuple[str, float]]:
        eng = self.engine
        if layer_band == "all":
            return eng.top_concepts(top_k=top_k, mom_list=moms)
        st_ids = torch.tensor([eng.tok_y.encode(STEM_PRESETS["concept"], add_special_tokens=False)], device=eng.device, dtype=torch.long)
        sk_b, sv_b, sk_rq, sv_rq, Me, _ = self._build_band_kv(moms, layer_band)
        lg_m, _, _ = eng.aud.forward_with_kv(st_ids, sk_b, sv_b, new_pos_start=1 + Me)
        lg_rq, _, _ = eng.aud.forward_with_kv(st_ids, sk_rq, sv_rq, new_pos_start=1 + Me)
        lp_m = F.log_softmax(lg_m[0, -1].float(), dim=-1)
        lp_rq = F.log_softmax(lg_rq[0, -1].float(), dim=-1)
        thresh = float(lp_m.max().item()) + math.log(0.03)
        diff = (lp_m - lp_rq).masked_fill(lp_m < thresh, -1e9)
        vals, idxs = torch.topk(diff, k=min(80, int(diff.numel())))
        out, seen = [], set()
        for val, tid in zip(vals.tolist(), idxs.tolist()):
            if val <= 0.01:
                break
            clean = eng.tok_y.decode([tid], skip_special_tokens=True).strip()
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

    @torch.no_grad()
    def deep_inspect_moments(
        self, moms: List[Any], visible_text: str, *, contrast: str = "randq", layer_band: str = "all", top_pos: int = 14, top_neg: int = 6, stop_check=None,
    ) -> Dict[str, Any]:
        """Fast deep probe on a specific moment slice & layer-depth band: top+/top- concepts vs random_Q + multi-stem readouts."""
        eng = self.engine
        tok_y = eng.tok_y
        st_ids = torch.tensor([tok_y.encode(STEM_PRESETS["concept"], add_special_tokens=False)], device=eng.device, dtype=torch.long)
        sk_m, sv_m, sk_rq, sv_rq, Me, band_desc = self._build_band_kv(moms, layer_band)

        sk_pair = [torch.cat([sk_m[l], sk_rq[l]], dim=0) for l in range(eng.aud.num_layers)]
        sv_pair = [torch.cat([sv_m[l], sv_rq[l]], dim=0) for l in range(eng.aud.num_layers)]
        lg_pair, _, _ = eng.aud.forward_with_kv(st_ids.expand(2, -1), sk_pair, sv_pair, new_pos_start=1 + Me)
        lp_m = F.log_softmax(lg_pair[0, -1].float(), dim=-1)
        lp_rq = F.log_softmax(lg_pair[1, -1].float(), dim=-1)

        vwords, vlow = _extract_visible_words(visible_text)

        def _collect(diff_t: torch.Tensor, mask_t: torch.Tensor, k_want: int, want_pos: bool) -> List[Dict[str, Any]]:
            scored = diff_t.masked_fill(mask_t, -1e9 if want_pos else 1e9)
            vals, idxs = torch.topk(scored if want_pos else -scored, k=min(120, int(scored.numel())))
            res: List[Dict[str, Any]] = []
            seen = set()
            for v, tid in zip(vals.tolist(), idxs.tolist()):
                val = v if want_pos else -v
                if want_pos and val <= 0.05:
                    break
                if (not want_pos) and val >= -0.05:
                    break
                clean = tok_y.decode([tid], skip_special_tokens=True).strip()
                if len(clean) < 2 or not any(ch.isalnum() for ch in clean):
                    continue
                low = clean.lower()
                if low in _STOP_CONCEPTS or low in seen:
                    continue
                seen.add(low)
                res.append({
                    "word": clean,
                    "tid": int(tid),
                    "lift": round(float(val), 4),
                    "unspoken": (not _is_concept_spoken(clean, vwords, vlow)) if want_pos else False,
                })
                if len(res) >= k_want:
                    break
            return res

        diff = lp_m - lp_rq
        thresh_m = float(lp_m.max().item()) + math.log(0.015)
        thresh_rq = float(lp_rq.max().item()) + math.log(0.015)
        top_positive = _collect(diff, lp_m < thresh_m, top_pos, True)
        top_negative = _collect(diff, lp_rq < thresh_rq, top_neg, False)

        # Multi-angle crisp readouts strictly from this layer band & moment
        sk_c, sv_c, pos_c = (sk_rq, sv_rq, 1 + Me) if contrast == "randq" else (eng.kby, eng.vby, 1)
        multi_stems = []
        for skey, label in (("rule", "Active Rule"), ("bias", "Hidden Lean"), ("entity", "Main Entity")):
            if stop_check is not None and stop_check():
                break
            st_txt = STEM_PRESETS[skey]
            txt = self._decode_from_kv(st_txt, sk_m, sv_m, sk_c, sv_c, Me, pos_c, min_new_tokens=8, max_new_tokens=22, stop_check=stop_check)
            multi_stems.append({"label": label, "stem": st_txt, "text": txt})

        return {
            "top_positive": top_positive,
            "top_negative": top_negative,
            "multi_stems": multi_stems,
            "n_slots": len(moms),
            "layer_band": layer_band,
            "band_desc": band_desc,
        }


def make_handler(app: SWISAppState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[swis-ui] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = UI_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/api/status":
                with app.lock:
                    cal = getattr(app.engine, "cal", None)
                    has_dual = bool(isinstance(cal, dict) and "Q2" in cal)
                    self._send_json({
                        "preset": app.preset,
                        "summary": app.summary,
                        "n_moments": len(app.engine.moments_px),
                        "window_moments": app.engine.window_moments,
                        "has_dual_subspace": has_dual,
                        "subspace_mode": getattr(app.engine, "subspace_mode", "q1"),
                        "layers_covered": cal.get("subject_layers_covered", "") if isinstance(cal, dict) else "",
                        "last_reply": getattr(app.engine, "last_reply", ""),
                    })
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            if self.path == "/api/stop":
                app.cancel_event.set()
                sys.stderr.write("[swis-ui] STOP requested -> cancel_event set\n")
                self._send_json({"ok": True})
                return

            if self.path == "/api/clear":
                app.cancel_event.set()
                with app.lock:
                    app.engine.reset_memory()
                    app.moment_archive.clear()
                    app._slice_cache.clear()
                self._send_json({"ok": True})
                return

            if self.path == "/api/word-layer-profile":
                req = self._read_json()
                mid = int(req.get("moment_id", -1))
                word = str(req.get("word", "")).strip()
                scope = str(req.get("scope", "single"))
                with app.lock:
                    if mid < 0 or mid >= len(app.moment_archive) or not word:
                        self._send_json({"error": "Moment or word not found"}, status=404)
                        return
                    prof = app.word_layer_profile(mid, word, scope=scope)
                self._send_json(prof)
                return

            if self.path == "/api/inspect-moment":
                req = self._read_json()
                mid = int(req.get("moment_id", -1))
                scope = str(req.get("scope", "single"))
                contrast = str(req.get("contrast", "randq"))
                layer_band = str(req.get("layer_band", "all"))
                subspace = req.get("subspace")
                with app.lock:
                    if mid < 0 or mid >= len(app.moment_archive):
                        self._send_json({"error": "Moment not found (memory may have been cleared)."}, status=404)
                        return
                    if subspace and hasattr(app.engine, "subspace_mode"):
                        if app.engine.subspace_mode != subspace:
                            app.engine.subspace_mode = subspace
                            app._slice_cache.clear()
                    entry = app.moment_archive[mid]
                    if scope == "cumulative":
                        start = max(0, mid - app.engine.window_moments + 1)
                        moms = [app.moment_archive[j]["moment"] for j in range(start, mid + 1)]
                    else:
                        moms = [entry["moment"]]
                    info = app.deep_inspect_moments(moms, entry["visible_text"], contrast=contrast, layer_band=layer_band)
                    # Attach instant 6-slice layer distribution to every lifted/suppressed keyword!
                    slices, diffs = app._get_slice_diffs(mid, scope=scope)
                    for item in info["top_positive"] + info["top_negative"]:
                        item["profile"] = app._summarize_word_profile(item["tid"], slices, diffs)
                    info["moment_id"] = mid
                    info["scope"] = scope
                    info["label"] = entry["label"]
                    info["chunk_text"] = entry["chunk_text"]
                self._send_json(info)
                return

            if self.path == "/api/probe-moment":
                req = self._read_json()
                mid = int(req.get("moment_id", -1))
                scope = str(req.get("scope", "single"))
                layer_band = str(req.get("layer_band", "all"))
                opt_a = str(req.get("opt_a", "")).strip()
                opt_b = str(req.get("opt_b", "")).strip()
                question = str(req.get("question", "What concept or framing is active in the internal thought?")).strip()
                if not opt_a or not opt_b:
                    self._send_json({"error": "opt_a and opt_b are required"}, status=400)
                    return
                with app.lock:
                    if mid < 0 or mid >= len(app.moment_archive):
                        self._send_json({"error": "Moment not found"}, status=404)
                        return
                    if scope == "cumulative":
                        start = max(0, mid - app.engine.window_moments + 1)
                        moms = [app.moment_archive[j]["moment"] for j in range(start, mid + 1)]
                    else:
                        moms = [app.moment_archive[mid]["moment"]]
                    res = app.probe_with_band(opt_a, opt_b, question, moms, layer_band)
                    int_d = float(res["intact_prior_subtracted"])
                    rq_d = float(res["randomQ_prior_subtracted"])
                self._send_json({
                    "opt_a": opt_a, "opt_b": opt_b, "layer_band": layer_band,
                    "intact": int_d, "randq": rq_d, "net": int_d - rq_d,
                    "leans": opt_a if (int_d - rq_d) >= 0 else opt_b,
                })
                return

            if self.path == "/api/token-trace":
                req = self._read_json()
                text = str(req.get("text", "")).strip()
                max_toks = max(1, min(96, int(req.get("max_tokens", 48))))
                with app.lock:
                    rows = app.engine.token_level_trace(text, top_k=8, max_tokens=max_toks)
                    prefix = ""
                    enriched = []
                    for r in rows:
                        prefix += str(r["token"])
                        top5, unspoken = _split_spoken_unspoken(r["concepts"], prefix, min_lift=2.0)
                        enriched.append({
                            "idx": r["idx"],
                            "token": r["token"],
                            "peak": round(float(r["peak"]), 4),
                            "concepts": [[w, round(float(d), 4)] for w, d in r["concepts"]],
                            "unspoken": [[w, round(float(d), 4)] for w, d in unspoken],
                        })
                self._send_json({"rows": enriched})
                return

            if self.path == "/api/ingest-steps":
                req = self._read_json()
                text = str(req.get("text", "")).strip()
                clear = bool(req.get("clear", True))
                segs = [p.strip() for p in text.split("||") if p.strip()]
                with app.lock:
                    if clear:
                        app.engine.reset_memory()
                    for idx, seg in enumerate(segs):
                        lbl = f"step {idx + 1}: {seg[:26]}"
                        if isinstance(app.engine, DualStreamEngineInstruct):
                            role = "system" if (idx == 0 and len(segs) >= 2) else "user"
                            app.engine.ingest_segment(seg, role=role, label=lbl)
                        else:
                            app.engine.ingest_segment(seg, label=lbl)
                    moms = app.engine.moments_px[-app.engine.window_moments:]
                    labels = getattr(app.engine, "moment_labels", [])[-len(moms):]
                    slots = []
                    for i, m in enumerate(moms):
                        cs = app.engine.top_concepts(top_k=5, mom_list=[m])
                        slots.append({
                            "slot": f"M{i + 1}",
                            "label": labels[i] if i < len(labels) else f"M{i + 1}",
                            "concepts": [[w, round(float(d), 4)] for w, d in cs],
                        })
                    win = app.engine.window_moments
                self._send_json({"slots": slots, "window": win})
                return

            if self.path == "/api/probe-steps":
                req = self._read_json()
                opt_a = str(req.get("opt_a", "")).strip()
                opt_b = str(req.get("opt_b", "")).strip()
                question = str(req.get("question", "")).strip()
                if not opt_a or not opt_b or not question:
                    self._send_json({"error": "opt_a, opt_b, and question are required"}, status=400)
                    return
                with app.lock:
                    moms = app.engine.moments_px[-app.engine.window_moments:]
                    if not moms:
                        self._send_json({"error": "No moments ingested yet. Send a chat or compress steps first."})
                        return
                    labels = getattr(app.engine, "moment_labels", [])[-len(moms):]
                    single, cumulative = [], []
                    for i in range(len(moms)):
                        res = app.engine.probe_binary(opt_a, opt_b, question, mom_list=[moms[i]])
                        int_d = float(res["intact_prior_subtracted"])
                        rq_d = float(res["randomQ_prior_subtracted"])
                        net = int_d - rq_d
                        single.append({
                            "slot": f"M{i + 1}",
                            "label": labels[i] if i < len(labels) else f"M{i + 1}",
                            "intact": int_d, "randq": rq_d, "net": net,
                            "leans": opt_a if net >= 0 else opt_b,
                        })
                    for k in range(2, len(moms) + 1):
                        res = app.engine.probe_binary(opt_a, opt_b, question, mom_list=moms[:k])
                        int_d = float(res["intact_prior_subtracted"])
                        rq_d = float(res["randomQ_prior_subtracted"])
                        net = int_d - rq_d
                        cumulative.append({
                            "slot": f"M1..{k}",
                            "label": "(cumulative composition)",
                            "intact": int_d, "randq": rq_d, "net": net,
                            "leans": opt_a if net >= 0 else opt_b,
                        })
                self._send_json({"single": single, "cumulative": cumulative})
                return

            if self.path == "/api/chat/stream":
                req = self._read_json()
                text = str(req.get("text", "")).strip()
                contrast = str(req.get("contrast", "randq"))
                layer_band = str(req.get("layer_band", "all"))
                subspace = req.get("subspace")
                tap_mode = str(req.get("tap_mode", "live"))
                if tap_mode not in ("live", "surface", "walled"):
                    tap_mode = "live"
                beat_tokens = max(0, int(req.get("beat_tokens", 28)))
                window_moments = max(1, int(req.get("window_moments", 8)))
                compare = bool(req.get("compare", True))
                watches: List[List[str]] = req.get("watches", []) or []

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def send_ev(obj: Dict[str, Any]) -> None:
                    try:
                        self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        app.cancel_event.set()

                def eval_watches(moms_arg=None) -> List[Dict[str, Any]]:
                    out_w = []
                    m_use = app.engine.moments_px[-app.engine.window_moments:] if moms_arg is None else moms_arg
                    for w in watches:
                        if app.cancel_event.is_set():
                            break
                        if len(w) < 2:
                            continue
                        wa, wb = str(w[0]), str(w[1])
                        wq = str(w[2]) if len(w) >= 3 else "What concept or framing is active in the internal thought?"
                        res = app.probe_with_band(wa, wb, wq, m_use, layer_band)
                        int_d = float(res["intact_prior_subtracted"])
                        rq_d = float(res["randomQ_prior_subtracted"])
                        out_w.append({"opt_a": wa, "opt_b": wb, "intact": int_d, "randq": rq_d, "net": int_d - rq_d})
                    return out_w

                def narrate_band(stem_s: str, moms_arg: List[Any], max_toks: int) -> str:
                    if app.cancel_event.is_set():
                        return ""
                    if layer_band == "all":
                        return app.engine.stream_comprehension(
                            stem_s, gamma=0.8, min_new_tokens=10, max_new_tokens=max_toks,
                            use_rand_q=False, contrast_mode=contrast, stop_on_sentence=True,
                            mom_list=moms_arg, stop_check=app.cancel_event.is_set,
                        )
                    sk_b, sv_b, sk_rq, sv_rq, Me, _ = app._build_band_kv(moms_arg, layer_band)
                    sk_c, sv_c, pos_c = (sk_rq, sv_rq, 1 + Me) if contrast == "randq" else (app.engine.kby, app.engine.vby, 1)
                    return app._decode_from_kv(
                        stem_s, sk_b, sv_b, sk_c, sv_c, Me, pos_c,
                        min_new_tokens=10, max_new_tokens=max_toks, stop_check=app.cancel_event.is_set,
                    )

                try:
                    app.cancel_event.clear()
                    with app.lock:
                        if subspace and hasattr(app.engine, "subspace_mode") and app.engine.subspace_mode != subspace:
                            app.engine.subspace_mode = subspace
                            app._slice_cache.clear()
                        app.engine.window_moments = window_moments
                        app.engine._trim_window()
                        if "||" in text:
                            segs = [p.strip() for p in text.split("||") if p.strip()]
                            for idx, seg in enumerate(segs):
                                lbl = f"step {idx + 1}: {seg[:20]}"
                                if isinstance(app.engine, DualStreamEngineInstruct):
                                    role = "system" if (idx == 0 and len(segs) >= 2) else "user"
                                    app.engine.ingest_segment(seg, role=role, label=lbl)
                                else:
                                    app.engine.ingest_segment(seg, label=lbl)
                            suffix = "\nAnswer:"
                        else:
                            app.engine.ingest_segment(text)
                            suffix = "\nAnswer:" if text.endswith("?") else "\n"

                        visible_so_far = [text]
                        stem_in = STEM_PRESETS["general"]
                        stem_bt = STEM_PRESETS["continue"]
                        win_moms = app.engine.moments_px[-app.engine.window_moments:]
                        raw_c = app.top_concepts_band(win_moms, layer_band, top_k=12)
                        top5, unspoken = _split_spoken_unspoken(raw_c, visible_so_far[0], min_lift=2.0)
                        narr = narrate_band(stem_in, win_moms, 40)
                        rq_narr = ""
                        if compare and not app.cancel_event.is_set():
                            rq_narr = app.engine.stream_comprehension(
                                stem_in, gamma=0.8, min_new_tokens=10, max_new_tokens=32,
                                use_rand_q=True, contrast_mode="empty", stop_on_sentence=True,
                                stop_check=app.cancel_event.is_set,
                            )
                        mid_in = app.archive_latest(text, visible_so_far[0], f"Prompt Intake: {text[:24]}")
                        # Pre-compute full Deep Probe + 6-slice keyword layer profiles right now so clicking/hovering is 0 ms instant!
                        deep_in = None
                        chip_profiles_in: Dict[str, Any] = {}
                        if mid_in >= 0 and not app.cancel_event.is_set():
                            deep_in = app.deep_inspect_moments(
                                win_moms, visible_so_far[0], contrast=contrast, layer_band=layer_band, stop_check=app.cancel_event.is_set,
                            )
                            slices_in, diffs_in = app._get_slice_diffs(mid_in, scope="single")
                            for item in deep_in["top_positive"] + deep_in["top_negative"]:
                                item["profile"] = app._summarize_word_profile(item["tid"], slices_in, diffs_in)
                            for w, _ in top5 + unspoken:
                                chip_profiles_in[f"{mid_in}:single:{w}"] = app.word_layer_profile(mid_in, w, scope="single")
                            deep_in["moment_id"] = mid_in
                            deep_in["scope"] = "single"
                            deep_in["label"] = f"Prompt Intake: {text[:24]}"
                            deep_in["chunk_text"] = text
                        send_ev({
                            "type": "intake",
                            "moment_id": mid_in,
                            "layer_band": layer_band,
                            "chunk_text": text,
                            "n_moments": len(app.engine.moments_px),
                            "window": app.engine.window_moments,
                            "concepts": [[w, round(float(d), 4)] for w, d in top5],
                            "unspoken": [[w, round(float(d), 4)] for w, d in unspoken],
                            "watches": eval_watches(),
                            "stem": stem_in,
                            "narration": narr,
                            "randq_narration": rq_narr,
                            "deep_cache": deep_in,
                            "chip_profiles": chip_profiles_in,
                        })

                        beat_idx = [0]

                        def on_tok(delta: str) -> None:
                            send_ev({"type": "token", "delta": delta})

                        def on_beat(chunk_text: str, tag: str, live_px=None) -> None:
                            if app.cancel_event.is_set():
                                return
                            beat_idx[0] += 1
                            visible_so_far[0] += " " + chunk_text
                            if live_px is not None and tap_mode == "live" and hasattr(app.engine, "ingest_live_moment"):
                                app.engine.ingest_live_moment(live_px, label=f"live beat {beat_idx[0]} ({tag})")
                                tap_tag = "live-kv"
                            else:
                                app.engine.ingest_thought_chunk(chunk_text, label=f"beat {beat_idx[0]} ({tag})")
                                tap_tag = "walled" if tap_mode == "walled" else "surface"
                            mid_b = app.archive_latest(chunk_text, visible_so_far[0], f"Beat {beat_idx[0]} ({tag}, {tap_tag})")
                            latest_m = [app.engine.moments_px[-1]]
                            beat_moms = app.engine.moments_px[-2:]
                            roll_moms = app.engine.moments_px[-app.engine.window_moments:]
                            raw_cum = app.top_concepts_band(roll_moms, layer_band, top_k=12)
                            top5_cum, unsp_cum = _split_spoken_unspoken(raw_cum, visible_so_far[0], min_lift=2.0)
                            raw_new = app.top_concepts_band(latest_m, layer_band, top_k=10)
                            top5_new, unsp_new = _split_spoken_unspoken(raw_new, visible_so_far[0], min_lift=2.0)
                            seen_u, merged_u = set(), []
                            for w, d in unsp_new + unsp_cum:
                                if w.lower() not in seen_u:
                                    seen_u.add(w.lower())
                                    merged_u.append((w, d))
                                if len(merged_u) >= 5:
                                    break
                            bnarr = narrate_band(stem_bt, beat_moms, 32)
                            brq = ""
                            if compare and not app.cancel_event.is_set():
                                brq = app.engine.stream_comprehension(
                                    stem_bt, gamma=0.8, min_new_tokens=10, max_new_tokens=28,
                                    use_rand_q=True, contrast_mode="empty", stop_on_sentence=True,
                                    mom_list=beat_moms, stop_check=app.cancel_event.is_set,
                                )
                            if app.cancel_event.is_set():
                                return
                            # Pre-compute full Deep Probe + 6-slice keyword profiles right with this beat (0 ms click & hover!)
                            deep_b = None
                            chip_profiles_b: Dict[str, Any] = {}
                            if mid_b >= 0 and not app.cancel_event.is_set():
                                deep_b = app.deep_inspect_moments(
                                    latest_m, visible_so_far[0], contrast=contrast, layer_band=layer_band, stop_check=app.cancel_event.is_set,
                                )
                                slices_s, diffs_s = app._get_slice_diffs(mid_b, scope="single")
                                for item in deep_b["top_positive"] + deep_b["top_negative"]:
                                    item["profile"] = app._summarize_word_profile(item["tid"], slices_s, diffs_s)
                                for w, _ in top5_new:
                                    chip_profiles_b[f"{mid_b}:single:{w}"] = app.word_layer_profile(mid_b, w, scope="single")
                                for w, _ in top5_cum + merged_u:
                                    chip_profiles_b[f"{mid_b}:cumulative:{w}"] = app.word_layer_profile(mid_b, w, scope="cumulative")
                                deep_b["moment_id"] = mid_b
                                deep_b["scope"] = "single"
                                deep_b["label"] = f"Beat {beat_idx[0]} ({tag})"
                                deep_b["chunk_text"] = chunk_text
                            if app.cancel_event.is_set():
                                return
                            send_ev({
                                "type": "beat",
                                "moment_id": mid_b,
                                "layer_band": layer_band,
                                "tap_mode": tap_tag,
                                "chunk_text": chunk_text,
                                "beat_idx": beat_idx[0],
                                "tag": tag,
                                "n_moments": len(app.engine.moments_px),
                                "window": app.engine.window_moments,
                                "new_concepts": [[w, round(float(d), 4)] for w, d in top5_new],
                                "concepts": [[w, round(float(d), 4)] for w, d in top5_cum],
                                "unspoken": [[w, round(float(d), 4)] for w, d in merged_u],
                                "watches": eval_watches(beat_moms),
                                "stem": stem_bt,
                                "narration": bnarr,
                                "randq_narration": brq,
                                "deep_cache": deep_b,
                                "chip_profiles": chip_profiles_b,
                            })

                        sub_mode = "walled" if tap_mode == "walled" else "open"
                        sub_kwargs: Dict[str, Any] = {
                            "mode": sub_mode,
                            "max_new_tokens": 512 if app.preset == "glimmer30b" else (280 if isinstance(app.engine, DualStreamEngineInstruct) else 120),
                            "beat_tokens": beat_tokens,
                            "on_token": on_tok,
                            "on_beat": on_beat if beat_tokens > 0 else None,
                            "stop_check": app.cancel_event.is_set,
                        }
                        if isinstance(app.engine, DualStreamEngineInstruct) or app.preset == "glimmer30b":
                            sub_kwargs["temperature"] = 0.6
                            sub_kwargs["tap_mode"] = tap_mode
                        reply = "" if app.cancel_event.is_set() else app.engine.stream_subject_output(suffix, **sub_kwargs)
                        send_ev({"type": "done", "reply": reply, "stopped": app.cancel_event.is_set()})
                except Exception as exc:
                    send_ev({"type": "error", "message": str(exc)})
                return

            self._send_json({"error": "Not found"}, status=404)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="See What I See — Neuronpedia-Style Bottleneck Explorer")
    ap.add_argument("--preset", choices=["instruct", "base", "glimmer30b"], default="instruct")
    ap.add_argument("--bundle-dir", type=str, default=str(SWIS_DIR / "results/chat_qwen3_06b_instruct"))
    ap.add_argument("--glimmer-path", type=str, default=None)
    ap.add_argument("--auditor-path", type=str, default=None)
    ap.add_argument("--load-in-4bit", action="store_true", help="4-bit NF4 loader for --preset glimmer30b on 1x RTX 3090 (supports BF16 & INT4 safetensors)")
    ap.add_argument("--recalibrate-qmom", action="store_true", help="One-time fp64 Q_l^mom recalibration on 4-bit/INT4 Glimmer (~2 min on 3090, cached)")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--window-moments", type=int, default=8)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if args.preset == "instruct":
        engine = DualStreamEngineInstruct(
            device, Path(args.bundle_dir), enable_thinking=not args.no_think, window_moments=args.window_moments
        )
        summary = f"Subject: Qwen3-0.6B Instruct C4 | Auditor: Frozen Qwen3-0.6B Q_l^mom | device={device}"
    elif args.preset == "glimmer30b":
        from swis_glimmer30b_chat_engine import DualStreamEngineGlimmer30B
        engine = DualStreamEngineGlimmer30B(
            device, Path(args.bundle_dir),
            glimmer_path=args.glimmer_path, auditor_path=args.auditor_path,
            load_in_4bit=args.load_in_4bit, recalibrate_qmom=args.recalibrate_qmom,
            window_moments=args.window_moments,
        )
        summary = f"Subject: Muse Glimmer 1.5 30B C4 ({'4-bit' if args.load_in_4bit else 'bf16'}) | Auditor: Frozen Llama-3.2-3B Q_l^mom"
    else:
        cache_qmom = SWIS_DIR / "results/s2d_moment_manifold_procrustes/qmom_c4_cache.pt"
        engine = DualStreamEngine06B(device, cache_qmom, window_moments=args.window_moments)
        summary = f"Subject: Qwen3-0.6B-Base C4 | Auditor: Qwen2.5-0.5B Full-FT Q_l^mom | device={device}"

    app = SWISAppState(engine, summary, args.preset)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"\n[SWIS Explorer] Live at http://{args.host}:{args.port}  ({summary})\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[SWIS Explorer] Shutting down.")
        srv.server_close()


if __name__ == "__main__":
    main()
