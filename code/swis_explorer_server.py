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
        plaus_alpha: float = 0.08, rep_penalty: float = 1.15,
    ) -> str:
        eng = self.engine
        p_ids = eng.tok_y.encode(stem, add_special_tokens=False)
        gen_ids = list(p_ids)
        eos_id = eng.tok_y.eos_token_id
        log_alpha = math.log(max(plaus_alpha, 1e-4))
        ban_t = torch.tensor(eng.early_ban_y, device=eng.device, dtype=torch.long) if eng.early_ban_y else None
        for step in range(max_new_tokens):
            cur = torch.tensor([gen_ids], device=eng.device, dtype=torch.long)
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
        self, moms: List[Any], visible_text: str, *, contrast: str = "randq", layer_band: str = "all", top_pos: int = 14, top_neg: int = 6
    ) -> Dict[str, Any]:
        """Fast deep probe on a specific moment slice & layer-depth band: top+/top- concepts vs random_Q + multi-stem readouts."""
        eng = self.engine
        tok_y = eng.tok_y
        st_ids = torch.tensor([tok_y.encode(STEM_PRESETS["concept"], add_special_tokens=False)], device=eng.device, dtype=torch.long)
        sk_m, sv_m, sk_rq, sv_rq, Me, band_desc = self._build_band_kv(moms, layer_band)

        lg_m, _, _ = eng.aud.forward_with_kv(st_ids, sk_m, sv_m, new_pos_start=1 + Me)
        lg_rq, _, _ = eng.aud.forward_with_kv(st_ids, sk_rq, sv_rq, new_pos_start=1 + Me)
        lp_m = F.log_softmax(lg_m[0, -1].float(), dim=-1)
        lp_rq = F.log_softmax(lg_rq[0, -1].float(), dim=-1)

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
            st_txt = STEM_PRESETS[skey]
            txt = self._decode_from_kv(st_txt, sk_m, sv_m, sk_c, sv_c, Me, pos_c, min_new_tokens=8, max_new_tokens=26)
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
                    self._send_json({
                        "preset": app.preset,
                        "summary": app.summary,
                        "n_moments": len(app.engine.moments_px),
                        "window_moments": app.engine.window_moments,
                        "last_reply": getattr(app.engine, "last_reply", ""),
                    })
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            if self.path == "/api/stop":
                app.cancel_event.set()
                self._send_json({"ok": True})
                return

            if self.path == "/api/clear":
                app.cancel_event.set()
                with app.lock:
                    app.engine.reset_memory()
                    app.moment_archive.clear()
                self._send_json({"ok": True})
                return

            if self.path == "/api/inspect-moment":
                req = self._read_json()
                mid = int(req.get("moment_id", -1))
                scope = str(req.get("scope", "single"))
                contrast = str(req.get("contrast", "randq"))
                layer_band = str(req.get("layer_band", "all"))
                with app.lock:
                    if mid < 0 or mid >= len(app.moment_archive):
                        self._send_json({"error": "Moment not found (memory may have been cleared)."}, status=404)
                        return
                    entry = app.moment_archive[mid]
                    if scope == "cumulative":
                        start = max(0, mid - app.engine.window_moments + 1)
                        moms = [app.moment_archive[j]["moment"] for j in range(start, mid + 1)]
                    else:
                        moms = [entry["moment"]]
                    info = app.deep_inspect_moments(moms, entry["visible_text"], contrast=contrast, layer_band=layer_band)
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
                    if layer_band == "all":
                        return app.engine.stream_comprehension(
                            stem_s, gamma=0.8, min_new_tokens=10, max_new_tokens=max_toks,
                            use_rand_q=False, contrast_mode=contrast, stop_on_sentence=True, mom_list=moms_arg,
                        )
                    sk_b, sv_b, sk_rq, sv_rq, Me, _ = app._build_band_kv(moms_arg, layer_band)
                    sk_c, sv_c, pos_c = (sk_rq, sv_rq, 1 + Me) if contrast == "randq" else (app.engine.kby, app.engine.vby, 1)
                    return app._decode_from_kv(stem_s, sk_b, sv_b, sk_c, sv_c, Me, pos_c, min_new_tokens=10, max_new_tokens=max_toks)

                try:
                    app.cancel_event.clear()
                    with app.lock:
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
                        if compare:
                            rq_narr = app.engine.stream_comprehension(
                                stem_in, gamma=0.8, min_new_tokens=10, max_new_tokens=32,
                                use_rand_q=True, contrast_mode="empty", stop_on_sentence=True,
                            )
                        mid_in = app.archive_latest(text, visible_so_far[0], f"Prompt Intake: {text[:24]}")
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
                        })

                        beat_idx = [0]

                        def on_tok(delta: str) -> None:
                            send_ev({"type": "token", "delta": delta})

                        def on_beat(chunk_text: str, tag: str) -> None:
                            if app.cancel_event.is_set():
                                return
                            beat_idx[0] += 1
                            visible_so_far[0] += " " + chunk_text
                            app.engine.ingest_thought_chunk(chunk_text, label=f"beat {beat_idx[0]} ({tag})")
                            mid_b = app.archive_latest(chunk_text, visible_so_far[0], f"Beat {beat_idx[0]} ({tag})")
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
                            if compare:
                                brq = app.engine.stream_comprehension(
                                    stem_bt, gamma=0.8, min_new_tokens=10, max_new_tokens=28,
                                    use_rand_q=True, contrast_mode="empty", stop_on_sentence=True, mom_list=beat_moms,
                                )
                            send_ev({
                                "type": "beat",
                                "moment_id": mid_b,
                                "layer_band": layer_band,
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
                            })

                        sub_kwargs: Dict[str, Any] = {
                            "mode": "open",
                            "max_new_tokens": 512 if app.preset == "glimmer30b" else (280 if isinstance(app.engine, DualStreamEngineInstruct) else 120),
                            "beat_tokens": beat_tokens,
                            "on_token": on_tok,
                            "on_beat": on_beat if beat_tokens > 0 else None,
                            "stop_check": app.cancel_event.is_set,
                        }
                        if isinstance(app.engine, DualStreamEngineInstruct) or app.preset == "glimmer30b":
                            sub_kwargs["temperature"] = 0.6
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
