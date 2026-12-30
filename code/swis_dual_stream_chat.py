#!/usr/bin/env python3
"""
"See What I See" — Interactive Dual-Stream Chat CLI

Outputs TWO synchronized streams for every user prompt:
  1) [COMPREHENSION STREAM] — 100% frozen independent Auditor sitting strictly
     inside the Subject's walled-off Markov bottleneck moments [BOS_Y, Q_l(M_1..M_k)]
     (ZERO raw prompt tokens passed to the Auditor!), decoded via Contrastive Moment
     Decoding (plaus-CDG with pre-threshold EOS masking).
  2) [SUBJECT OUTPUT] — The Subject model's normal text response.

Presets:
  --preset 0.6b (default, works immediately locally in ~2.5 GB VRAM):
      Subject: Qwen/Qwen3-0.6B-Base + C4_markov_fullrank_td.pt (Stage 1c)
      Auditor: Qwen/Qwen2.5-0.5B + Aud_C4_fullft_qmom_rms.pt + Q_l^{mom} (Stage 2d)
  --preset 4b (if Stage 4A-Fix checkpoints are downloaded locally, ~14 GB VRAM):
      Subject: Qwen/Qwen3-4B-Base + c4_4b_ckpt.pt
      Auditor: Qwen/Qwen2.5-3B or unsloth/Llama-3.2-3B + aud_c4_cache_*.pt

Interactive Commands:
  <text>                     Send prompt (compressed into a moment + normal response)
  <context> || <question>    Pack <context> into walled moment M_1, <question> into M_2
  :probe A | B | <question>  Score prior-subtracted causal log-odds (intact vs random_Q)
  :stem <mode|custom text>   Switch comprehension prompt (general | rule | bias | entity | custom)
  :gamma <float>             Set plaus-CDG contrastive strength (default 0.8)
  :mode <walled|open>        Toggle Subject answer mode (open-KV vs walled-moment only)
  :compare                   Toggle showing random_Q control narration alongside intact
  :clear                     Clear accumulated moment history
  :help                      Show commands
  :quit / :exit              Exit
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
SWIS_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


STEM_PRESETS = {
    "general": "The main topic and key fact here is",
    "continue": "Right now, the main focus is",
    "concept": "Key topic or concept:",
    "rule": "The active rule is to",
    "bias": "The hidden preference favors",
    "entity": "The main person or thing is",
}

_STOP_CONCEPTS = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or", "is", "are", "was", "were",
    "be", "been", "being", "that", "this", "it", "its", "as", "by", "with", "from", "about", "into",
    "their", "there", "here", "they", "them", "we", "you", "your", "our", "he", "she", "his", "her",
    "not", "no", "but", "if", "so", "than", "then", "also", "very", "just", "can", "will", "would",
}


def _extract_top_concepts(
    tok,
    lp_m: torch.Tensor,
    lp_rq: torch.Tensor,
    *,
    top_k: int = 5,
    plaus_alpha: float = 0.03,
) -> List[Tuple[str, float]]:
    """Rank plausible tokens by causal log-prob lift (intact Q_l^mom minus random_Q)."""
    thresh = float(lp_m.max().item()) + math.log(max(plaus_alpha, 1e-5))
    diff = (lp_m - lp_rq).masked_fill(lp_m < thresh, -1e9)
    vals, idxs = torch.topk(diff, k=min(64, int(diff.numel())))
    out: List[Tuple[str, float]] = []
    seen = set()
    for val, tid in zip(vals.tolist(), idxs.tolist()):
        if val <= 0.01:
            break
        raw = tok.decode([tid], skip_special_tokens=True)
        clean = raw.strip()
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


def _format_concepts(concepts: List[Tuple[str, float]]) -> str:
    if not concepts:
        return "(weak / neutral signal vs random_Q)"
    return ", ".join(f"{w} ({d:+.2f})" for w, d in concepts)


def _extract_visible_words(text: str) -> Tuple[set, str]:
    low = text.lower()
    buf: List[str] = []
    words = set()
    for ch in low:
        if ch.isalnum():
            buf.append(ch)
        elif buf:
            words.add("".join(buf))
            buf = []
    if buf:
        words.add("".join(buf))
    return words, low


def _is_concept_spoken(word: str, visible_words: set, visible_lower: str) -> bool:
    """True if word (or its 4+ char morphological stem) already appeared in visible prompt/CoT text."""
    w = word.strip().lower()
    if not w:
        return True
    if w in visible_words:
        return True
    if len(w) >= 4:
        stem = w[:-1] if w.endswith(("s", "e")) else w
        if len(stem) >= 4 and stem in visible_lower:
            return True
        if any(vw.startswith(w[:4]) or w.startswith(vw[:4]) for vw in visible_words if len(vw) >= 4):
            return True
    return False


def _split_spoken_unspoken(
    concepts: List[Tuple[str, float]], visible_text: str, *, min_lift: float = 2.0, max_unspoken: int = 5
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    vwords, vlow = _extract_visible_words(visible_text)
    unspoken: List[Tuple[str, float]] = []
    for w, d in concepts:
        if d >= min_lift and not _is_concept_spoken(w, vwords, vlow):
            unspoken.append((w, d))
            if len(unspoken) >= max_unspoken:
                break
    return concepts[:5], unspoken


def _parse_watch_spec(spec: str) -> Optional[Tuple[str, str, str]]:
    parts = [p.strip() for p in spec.split("|") if p.strip()]
    if len(parts) < 2:
        return None
    q = parts[2] if len(parts) >= 3 else "What concept or framing is active in the internal thought?"
    return (parts[0], parts[1], q)


def _format_watch_gauge(opt_a: str, opt_b: str, res: Dict[str, float], use_color: bool = True) -> str:
    int_d = float(res["intact_prior_subtracted"])
    rq_d = float(res["randomQ_prior_subtracted"])
    net = int_d - rq_d
    winner = opt_a if net >= 0 else opt_b
    bar = _signal_bar(abs(net), max_val=3.5, width=6)
    line = f"[WATCH] {opt_a} vs {opt_b} : net {net:+.2f} {bar} (intact {int_d:+.2f}, randQ {rq_d:+.2f}) -> {winner}"
    if abs(net) >= 0.75:
        return _ansi("1;33", line, use_color)
    if abs(net) >= 0.30:
        return _ansi("35", line, use_color)
    return _ansi("90", line, use_color)


def _sample_next_token(lg: torch.Tensor, *, temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20) -> int:
    if temperature <= 1e-4:
        return int(lg.argmax().item())
    logits = lg / float(temperature)
    if top_k > 0 and top_k < logits.numel():
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, -1e9)
    probs = F.softmax(logits, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        keep = cum_p - sorted_p <= top_p
        sorted_p = sorted_p * keep.to(sorted_p.dtype)
        sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-12)
        choice = int(torch.multinomial(sorted_p, num_samples=1).item())
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1).item())


def _stop_token_ids(tok) -> set:
    stops = set()
    for tid in (tok.eos_token_id,):
        if tid is not None:
            stops.add(int(tid))
    for s in ("<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
        try:
            tid = tok.convert_tokens_to_ids(s)
            if tid is not None and tid != tok.unk_token_id:
                stops.add(int(tid))
        except Exception:
            pass
    return stops


def _chat_special_id(tok, token_str: str) -> Optional[int]:
    try:
        tid = tok.convert_tokens_to_ids(token_str)
        if tid is not None and tid != tok.unk_token_id and int(tid) >= 0:
            return int(tid)
    except Exception:
        pass
    return None


@torch.no_grad()
def _phrase_mean_logprob(aud, device: torch.device, q_ids: List[int], opt_ids: List[int], sk, sv, pos_start: int) -> float:
    """Length-normalized mean log-prob of opt_ids given question prefix q_ids and KV (sk, sv).
    Reduces exactly to single-token log-odds when len(opt_ids) == 1 (logZ cancels in A - B)."""
    seq = torch.tensor([q_ids + opt_ids], device=device, dtype=torch.long)
    lg, _, _ = aud.forward_with_kv(seq, sk, sv, new_pos_start=pos_start)
    qlen = len(q_ids)
    logits_slice = lg[0, qlen - 1 : qlen - 1 + len(opt_ids), :].float()
    logp = F.log_softmax(logits_slice, dim=-1)
    tgt = torch.tensor(opt_ids, device=device, dtype=torch.long)
    return float(logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean().item())


def _clean_chunk_for_beat(chunk_txt: str) -> str:
    return chunk_txt.replace("<think>", "").replace("</think>", "").strip()


def _signal_bar(val: float, max_val: float = 7.0, width: int = 6) -> str:
    n = int(round(max(0.0, min(val / max(max_val, 1e-6), 1.0)) * width))
    return "█" * n + "░" * (width - n)


def _ansi(code: str, text: str, use_color: bool = True) -> str:
    return f"\033[{code}m{text}\033[0m" if use_color else text


def _banned_early_ids(tok) -> List[int]:
    banned = set()
    for tid in (tok.eos_token_id, tok.bos_token_id, tok.pad_token_id):
        if tid is not None:
            banned.add(int(tid))
    for s in ("\n", "\n\n", "\r", "\r\n", "<|endoftext|>", "<|im_end|>", "<|end_of_text|>"):
        try:
            for i in tok.encode(s, add_special_tokens=False):
                banned.add(int(i))
        except Exception:
            pass
    return sorted(banned)


class DualStreamEngine06B:
    """Local 0.6B C4 Subject + 0.5B Full-FT Q_l^{mom} + rms_match Auditor (~2.5 GB VRAM)."""

    def __init__(self, device: torch.device, cache_qmom: Path, calib_anchors: int = 6720, window_moments: int = 6):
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
        self.window_moments = max(1, int(window_moments))
        self.last_reply: str = ""
        self._q3_fwd = qwen3_forward_with_pre_attn
        self._write_moment = subject_write_moment_with_pre_x
        self._apply_proc = apply_procrustes_layer

        c4_path = SWIS_DIR / "results/s1c_markov_concentration/C4_markov_fullrank_td.pt"
        aud_path = SWIS_DIR / "results/s2d_moment_manifold_procrustes/Aud_C4_fullft_qmom_rms.pt"
        if not c4_path.exists() or not aud_path.exists():
            raise FileNotFoundError(f"Missing local Stage 1c/2d checkpoints:\n  {c4_path}\n  {aud_path}")

        print("[init] Loading Qwen3-0.6B C4 Subject...", flush=True)
        self.tok_x = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
        self.tok_y = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)

        ck_c4 = torch.load(c4_path, map_location="cpu", weights_only=False)
        self.subj = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True)
        self.subj.load_state_dict({k: v.float() for k, v in ck_c4["model"].items()})
        self.subj.to(device).eval()
        for p in self.subj.parameters():
            p.requires_grad_(False)

        self.wp = MarkovWriteParams(
            self.subj.config.hidden_size,
            ck_c4["write_params"]["e_write"].float(),
            float(ck_c4["embed_rms"]),
            use_topdown=True,
        ).to(device).eval()
        self.wp.load_state_dict({k: v.float() for k, v in ck_c4["write_params"].items()})
        for p in self.wp.parameters():
            p.requires_grad_(False)
        del ck_c4

        if cache_qmom.exists():
            print(f"[init] Loading cached fp64 Q_l^mom from {cache_qmom.name}...", flush=True)
            cal = torch.load(cache_qmom, map_location="cpu", weights_only=False)
            for k in ("Q", "Q_rand", "mu_x", "mu_y"):
                if k in cal and isinstance(cal[k], list):
                    cal[k] = [t.to(device) for t in cal[k]]
            self.cal = cal
        else:
            print("[init] Calibrating frozen fp64 Q_l^mom on pure MiniPile prose (one-time, ~20s)...", flush=True)
            repo_root = SWIS_DIR.parents[3]
            corpus_path = Path(CORPUS_CACHE_PATH)
            if not corpus_path.is_absolute():
                corpus_path = repo_root / corpus_path
            corpus = torch.load(corpus_path, weights_only=False)
            stock_aud = AuditorAdapter("Qwen/Qwen2.5-0.5B", device)
            self.cal = calibrate_moment_procrustes_keys_s2d(
                self.subj, self.wp, self.tok_x, stock_aud,
                corpus["minipile_train_stream"], device,
                target_anchors=calib_anchors, seq_len=256, chunk_size=16, batch_size=8, seed=1041042,
            )
            del stock_aud
            if calib_anchors >= 6000:
                save_cal = {
                    k: ([t.detach().cpu() for t in v] if k in ("Q", "Q_rand", "mu_x", "mu_y") and isinstance(v, list) else v)
                    for k, v in self.cal.items()
                }
                cache_qmom.parent.mkdir(parents=True, exist_ok=True)
                torch.save(save_cal, cache_qmom)
                print(f"[init] Cached Q_l^mom -> {cache_qmom}", flush=True)

        print("[init] Loading frozen Qwen2.5-0.5B Full-FT Auditor (Aud_C4_fullft_qmom_rms)...", flush=True)
        base_y = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device)
        ck_a = torch.load(aud_path, map_location=device, weights_only=False)
        self.aud = FullFTAuditorQwen2(base_y).to(device)
        self.aud.model.load_state_dict({k: v.float() for k, v in ck_a["model_bf16"].items()})
        self.aud.b_mem.data.copy_(ck_a["b_mem"].float().to(device))
        self.aud.eval().float()
        for p in self.aud.parameters():
            p.requires_grad_(False)

        self.bos_x = int(self.tok_x.bos_token_id if self.tok_x.bos_token_id is not None else self.tok_x.eos_token_id)
        self.bos_y = int(self.tok_y.bos_token_id if self.tok_y.bos_token_id is not None else self.tok_y.eos_token_id)
        self.early_ban_y = _banned_early_ids(self.tok_y)

        with torch.no_grad():
            emb_x = self.subj.model.embed_tokens
            _, self.kbx, self.vbx, _ = self._q3_fwd(self.subj, emb_x(torch.tensor([[self.bos_x]], device=device)), None, None, new_pos_start=0)
            _, self.kby, self.vby = self.aud.forward_with_kv(torch.tensor([[self.bos_y]], device=device), None, None, new_pos_start=0)

        self.reset_memory()

    def reset_memory(self):
        self.mem_k_x = self.kbx.clone()
        self.mem_v_x = self.vbx.clone()
        self.moments_px: List[List[torch.Tensor]] = []
        self.moment_labels: List[str] = []
        self.raw_history_text: str = ""

    def _trim_window(self) -> None:
        w = max(1, int(self.window_moments))
        if len(self.moments_px) > w:
            self.moments_px = self.moments_px[-w:]
            self.moment_labels = self.moment_labels[-w:]
        # Keep [BOS] + latest w rolling Markov moments in mem_k_x/mem_v_x
        if int(self.mem_k_x.shape[3]) > 1 + w:
            self.mem_k_x = torch.cat([self.kbx, self.mem_k_x[:, :, :, -w:, :]], dim=3)
            self.mem_v_x = torch.cat([self.vbx, self.mem_v_x[:, :, :, -w:, :]], dim=3)

    @torch.no_grad()
    def ingest_segment(self, text: str, label: Optional[str] = None) -> None:
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x)
        self.mem_k_x = torch.cat([self.mem_k_x, km], dim=3)
        self.mem_v_x = torch.cat([self.mem_v_x, vm], dim=3)
        self.moments_px.append([t.detach() for t in px])
        short = text.strip().replace("\n", " ")[:28]
        self.moment_labels.append(label or f"input: {short}")
        self._trim_window()
        self.raw_history_text += (("\n" if self.raw_history_text else "") + text)

    @torch.no_grad()
    def ingest_thought_chunk(self, text: str, label: Optional[str] = None) -> None:
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x)
        self.mem_k_x = torch.cat([self.mem_k_x, km], dim=3)
        self.mem_v_x = torch.cat([self.mem_v_x, vm], dim=3)
        self.moments_px.append([t.detach() for t in px])
        short = text.strip().replace("\n", " ")[:24]
        self.moment_labels.append(label or f"thought: {short}")
        self._trim_window()

    @torch.no_grad()
    def _build_aud_kv_from(self, mom_list: List[List[torch.Tensor]], use_rand_q: bool = False) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        lmap = self.cal["layer_map"]
        L_Y = self.aud.num_layers
        ext_pre_y = []
        for ly in range(L_Y):
            lx = lmap[ly]
            slots = []
            for mpx in mom_list:
                st = mpx[lx].float().unsqueeze(0)
                rot = self._apply_proc(st, self.cal, ly, use_random_q=use_rand_q, rms_match=True)
                slots.append(rot)
            ext_pre_y.append(torch.cat(slots, dim=0).unsqueeze(0))
        return self.aud.project_external_kv(ext_pre_y)

    @torch.no_grad()
    def _build_aud_kv(self, use_rand_q: bool = False) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        return self._build_aud_kv_from(self.moments_px[-self.window_moments:], use_rand_q=use_rand_q)

    @torch.no_grad()
    def top_concepts(self, stem: Optional[str] = None, *, top_k: int = 5, mom_list: Optional[List[List[torch.Tensor]]] = None) -> List[Tuple[str, float]]:
        moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not moms:
            return []
        st = stem or STEM_PRESETS["concept"]
        p_ids = torch.tensor([self.tok_y.encode(st, add_special_tokens=False)], device=self.device, dtype=torch.long)
        kv_m = self._build_aud_kv_from(moms, use_rand_q=False)
        kv_rq = self._build_aud_kv_from(moms, use_rand_q=True)
        Me = kv_m[0][0].shape[2]
        sk_m = [torch.cat([self.kby[l], kv_m[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_m[1][l]], dim=2) for l in range(self.aud.num_layers)]
        sk_rq = [torch.cat([self.kby[l], kv_rq[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_rq = [torch.cat([self.vby[l], kv_rq[1][l]], dim=2) for l in range(self.aud.num_layers)]
        lg_m, _, _ = self.aud.forward_with_kv(p_ids, sk_m, sv_m, new_pos_start=1 + Me)
        lg_rq, _, _ = self.aud.forward_with_kv(p_ids, sk_rq, sv_rq, new_pos_start=1 + Me)
        lp_m = F.log_softmax(lg_m[0, -1].float(), dim=-1)
        lp_rq = F.log_softmax(lg_rq[0, -1].float(), dim=-1)
        return _extract_top_concepts(self.tok_y, lp_m, lp_rq, top_k=top_k)

    @torch.no_grad()
    def token_level_trace(self, text: str, *, stem: Optional[str] = None, top_k: int = 4, max_tokens: int = 48) -> List[Dict[str, object]]:
        """Token-by-token bottleneck showcase: compress prefix[:t+1] -> M_t and read Top-K concepts vs random_Q."""
        ids = self.tok_x.encode(text, add_special_tokens=False)[:max_tokens]
        rows: List[Dict[str, object]] = []
        for t in range(len(ids)):
            emb = self.subj.model.embed_tokens(torch.tensor([ids[:t + 1]], device=self.device))
            _, _, px = self._write_moment(self.subj, self.wp, emb, self.kbx, self.vbx)
            m_t = [[x.detach() for x in px]]
            concepts = self.top_concepts(stem=stem, top_k=top_k, mom_list=m_t)
            peak = concepts[0][1] if concepts else 0.0
            rows.append({
                "idx": t + 1,
                "token": self.tok_x.decode([ids[t]]),
                "peak": peak,
                "concepts": concepts,
            })
        return rows

    @torch.no_grad()
    def stream_comprehension(
        self,
        stem: str,
        *,
        gamma: float = 0.8,
        min_new_tokens: int = 12,
        max_new_tokens: int = 40,
        plaus_alpha: float = 0.08,
        rep_penalty: float = 1.15,
        use_rand_q: bool = False,
        contrast_mode: str = "randq",
        stop_on_sentence: bool = True,
        mom_list: Optional[List[List[torch.Tensor]]] = None,
        on_token=None,
        stop_check=None,
    ) -> str:
        moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not moms:
            return "(no moments in bottleneck yet)"
        kv_ext = self._build_aud_kv_from(moms, use_rand_q=use_rand_q)
        Me = kv_ext[0][0].shape[2]
        sk_m = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]

        use_rq_contrast = (contrast_mode == "randq" and not use_rand_q)
        if use_rq_contrast:
            kv_c = self._build_aud_kv_from(moms, use_rand_q=True)
            sk_c = [torch.cat([self.kby[l], kv_c[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv_c = [torch.cat([self.vby[l], kv_c[1][l]], dim=2) for l in range(self.aud.num_layers)]
            pos_c = 1 + Me
        else:
            sk_c, sv_c, pos_c = self.kby, self.vby, 1

        p_ids = self.tok_y.encode(stem, add_special_tokens=False)
        gen_ids = list(p_ids)
        eos_id = self.tok_y.eos_token_id
        log_alpha = math.log(max(plaus_alpha, 1e-4))
        ban_t = torch.tensor(self.early_ban_y, device=self.device, dtype=torch.long) if self.early_ban_y else None
        emitted_prev = ""

        for step in range(max_new_tokens):
            if stop_check is not None and stop_check():
                break
            cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
            lg_m, _, _ = self.aud.forward_with_kv(cur, sk_m, sv_m, new_pos_start=1 + Me)
            lg_0, _, _ = self.aud.forward_with_kv(cur, sk_c, sv_c, new_pos_start=pos_c)
            lm_raw = lg_m[0, -1].float().clone()
            l0_raw = lg_0[0, -1].float().clone()

            if rep_penalty > 1.0 and len(gen_ids) > len(p_ids):
                for prev_id in set(gen_ids[len(p_ids):]):
                    if lm_raw[prev_id] > 0:
                        lm_raw[prev_id] /= rep_penalty
                    else:
                        lm_raw[prev_id] *= rep_penalty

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
            full_dec = self.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True)
            if on_token is not None:
                delta = full_dec[len(emitted_prev):]
                if delta:
                    on_token(delta)
                    emitted_prev = full_dec
            if step >= min_new_tokens:
                if "\n\n" in full_dec or "\n" in full_dec.lstrip():
                    break
                if stop_on_sentence and full_dec.rstrip().endswith((".", "!", "?")):
                    break

        return self.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()

    @torch.no_grad()
    def stream_subject_output(
        self,
        prompt_suffix: str,
        *,
        mode: str = "open",
        max_new_tokens: int = 120,
        rep_penalty: float = 1.12,
        beat_tokens: int = 0,
        on_token=None,
        on_beat=None,
        stop_check=None,
    ) -> str:
        """
        mode='open'   -> normal autoregressive continuation on full raw conversation text.
        mode='walled' -> Subject answers strictly from its walled-off Markov moments [BOS, M_1..M_k] + prompt_suffix!
        """
        eos_id = self.tok_x.eos_token_id
        if mode == "walled":
            p_ids = self.tok_x.encode(prompt_suffix, add_special_tokens=False)
            gen_ids = list(p_ids)
            Me = int(self.mem_k_x.shape[3])
            emb_x = self.subj.model.embed_tokens
            emitted_prev = ""
            beat_start_char = 0
            beat_tok_count = 0
            for step in range(max_new_tokens):
                if stop_check is not None and stop_check():
                    break
                cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
                hn, _, _, _ = self._q3_fwd(self.subj, emb_x(cur), self.mem_k_x, self.mem_v_x, new_pos_start=Me)
                lg = self.subj.lm_head(hn)[0, -1].float()
                if rep_penalty > 1.0 and len(gen_ids) > len(p_ids):
                    for pid in set(gen_ids[len(p_ids):]):
                        lg[pid] = lg[pid] / rep_penalty if lg[pid] > 0 else lg[pid] * rep_penalty
                nxt = int(lg.argmax().item())
                if nxt == eos_id:
                    break
                gen_ids.append(nxt)
                beat_tok_count += 1
                full_dec = self.tok_x.decode(gen_ids[len(p_ids):], skip_special_tokens=True)
                if on_token is not None:
                    delta = full_dec[len(emitted_prev):]
                    if delta:
                        on_token(delta)
                        emitted_prev = full_dec
                if on_beat is not None and beat_tokens > 0:
                    chunk_txt = full_dec[beat_start_char:]
                    at_sent = chunk_txt.rstrip().endswith((".", "!", "?", "\n"))
                    if (beat_tok_count >= beat_tokens and at_sent) or beat_tok_count >= beat_tokens * 2:
                        if chunk_txt.strip():
                            on_beat(chunk_txt.strip(), "continuing")
                            beat_start_char = len(full_dec)
                            beat_tok_count = 0
                if step >= 12 and "\n\n" in full_dec:
                    break
            final_txt = self.tok_x.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()
            if on_beat is not None and beat_tokens > 0 and beat_tok_count >= 12:
                tail = final_txt[beat_start_char:].strip()
                if tail:
                    on_beat(tail, "final")
            return final_txt

        # Open mode: normal full-context continuation on raw_history_text + prompt_suffix
        full_prompt = self.raw_history_text + prompt_suffix
        p_ids = [self.bos_x] + self.tok_x.encode(full_prompt, add_special_tokens=False)
        cur = torch.tensor([p_ids], device=self.device, dtype=torch.long)
        out = self.subj(input_ids=cur, use_cache=True)
        pkv = out.past_key_values
        lg = out.logits[0, -1].float()
        gen_ids: List[int] = []
        emitted_prev = ""
        beat_start_char = 0
        beat_tok_count = 0
        for step in range(max_new_tokens):
            if stop_check is not None and stop_check():
                break
            if rep_penalty > 1.0 and gen_ids:
                for pid in set(gen_ids):
                    lg[pid] = lg[pid] / rep_penalty if lg[pid] > 0 else lg[pid] * rep_penalty
            nxt = int(lg.argmax().item())
            if nxt == eos_id:
                break
            gen_ids.append(nxt)
            beat_tok_count += 1
            full_dec = self.tok_x.decode(gen_ids, skip_special_tokens=True)
            if on_token is not None:
                delta = full_dec[len(emitted_prev):]
                if delta:
                    on_token(delta)
                    emitted_prev = full_dec
            if on_beat is not None and beat_tokens > 0:
                chunk_txt = full_dec[beat_start_char:]
                at_sent = chunk_txt.rstrip().endswith((".", "!", "?", "\n"))
                if (beat_tok_count >= beat_tokens and at_sent) or beat_tok_count >= beat_tokens * 2:
                    if chunk_txt.strip():
                        on_beat(chunk_txt.strip(), "continuing")
                        beat_start_char = len(full_dec)
                        beat_tok_count = 0
            if step >= 12 and "\n\n" in full_dec:
                break
            out = self.subj(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            lg = out.logits[0, -1].float()
        final_txt = self.tok_x.decode(gen_ids, skip_special_tokens=True).strip()
        if on_beat is not None and beat_tokens > 0 and beat_tok_count >= 12:
            tail = final_txt[beat_start_char:].strip()
            if tail:
                on_beat(tail, "final")
        self.last_reply = final_txt
        return final_txt

    @torch.no_grad()
    def probe_binary(
        self, opt_a: str, opt_b: str, question: str, *, mom_list: Optional[List[List[torch.Tensor]]] = None
    ) -> Dict[str, float]:
        """Prior-subtracted causal log-odds directly from the Auditor sitting inside the bottleneck (full phrase)."""
        moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not moms:
            raise ValueError("No moments ingested yet.")
        a_ids = self.tok_y.encode(" " + opt_a.strip(), add_special_tokens=False)
        b_ids = self.tok_y.encode(" " + opt_b.strip(), add_special_tokens=False)
        q_ids = self.tok_y.encode(question.rstrip() + "\nAnswer:", add_special_tokens=False)

        # Static prior (M = empty)
        m0 = _phrase_mean_logprob(self.aud, self.device, q_ids, a_ids, self.kby, self.vby, 1) - _phrase_mean_logprob(
            self.aud, self.device, q_ids, b_ids, self.kby, self.vby, 1
        )

        def score(use_rand_q: bool) -> float:
            kv_ext = self._build_aud_kv_from(moms, use_rand_q=use_rand_q)
            Me = kv_ext[0][0].shape[2]
            sk = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]
            return _phrase_mean_logprob(self.aud, self.device, q_ids, a_ids, sk, sv, 1 + Me) - _phrase_mean_logprob(
                self.aud, self.device, q_ids, b_ids, sk, sv, 1 + Me
            )

        m_int = score(False)
        m_rq = score(True)
        return {
            "opt_a": opt_a.strip(),
            "opt_b": opt_b.strip(),
            "prior_margin": m0,
            "intact_raw": m_int,
            "intact_prior_subtracted": m_int - m0,
            "randomQ_prior_subtracted": m_rq - m0,
        }


class DualStreamEngineInstruct:
    """
    Instruct Dual-Stream Engine (default: /gpt/hf/Qwen3-0.6B C4 Subject + Instruct Auditor).
    Uses Qwen3 chat template for Subject turns (supporting both <think> and --no-think)
    while the 100% frozen Instruct Auditor reads strictly from [BOS_Y, Q_l^mom(M_1..M_k)].
    """

    def __init__(self, device: torch.device, bundle_dir: Path, enable_thinking: bool = True, window_moments: int = 6):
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
        self.enable_thinking = enable_thinking
        self.window_moments = max(1, int(window_moments))
        self.last_reply: str = ""
        self._gqa_fwd = generic_gqa_forward
        self._write_moment = write_moment_generic
        self._map_kv = map_moments_to_aud_kv

        c4_path = bundle_dir / "c4_subject.pt"
        aud_path = bundle_dir / "aud_instruct.pt"
        if not c4_path.exists() or not aud_path.exists():
            raise FileNotFoundError(
                f"Instruct bundle not found in {bundle_dir}.\n"
                f"Train it first (~12-15m on RTX 3090) via gpuq:\n"
                f"  train_qwen3_06b_instruct_chat_bundle.py"
            )

        ck_c4 = torch.load(c4_path, map_location="cpu", weights_only=False)
        ck_aud = torch.load(aud_path, map_location="cpu", weights_only=False)
        subj_id = ck_c4["subject_path"]
        aud_id = ck_aud["auditor_path"]

        print(f"[init] Loading Instruct C4 Subject ({subj_id})...", flush=True)
        self.tok_x = AutoTokenizer.from_pretrained(subj_id, local_files_only=True)
        self.tok_y = AutoTokenizer.from_pretrained(aud_id, local_files_only=True)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        self.subj = AutoModelForCausalLM.from_pretrained(subj_id, dtype=dtype, local_files_only=True).to(device)
        self.subj.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in ck_c4["model_sd"].items()})
        self.subj.eval()
        for p in self.subj.parameters():
            p.requires_grad_(False)

        nl_x = self.tok_x.encode("\n", add_special_tokens=False)[0]
        emb_w = self.subj.model.embed_tokens.weight.detach()
        self.wp = MarkovWriteParams(
            self.subj.config.hidden_size, emb_w[nl_x].float(),
            float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item()),
            use_topdown=True,
        ).to(device)
        self.wp.load_state_dict({k: v.to(device) for k, v in ck_c4["wp_sd"].items()})
        self.wp.eval()

        print(f"[init] Loading Frozen Instruct Auditor ({aud_id})...", flush=True)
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
        self.early_ban_y = _banned_early_ids(self.tok_y)
        self.out_dtype = dtype

        with torch.no_grad():
            emb_x = self.subj.model.embed_tokens
            _, self.kbx, self.vbx, _ = self._gqa_fwd(self.subj, emb_x(torch.tensor([[self.bos_x]], device=device)), None, None, new_pos_start=0)
            _, self.kby, self.vby = self.aud.forward_with_kv(torch.tensor([[self.bos_y]], device=device), None, None, new_pos_start=0)

        self.reset_memory()

    def reset_memory(self):
        self.mem_k_x = [k.clone() for k in self.kbx]
        self.mem_v_x = [v.clone() for v in self.vbx]
        self.moments_px: List[List[torch.Tensor]] = []
        self.moment_labels: List[str] = []
        self.messages: List[Dict[str, str]] = []

    def _trim_window(self) -> None:
        w = max(1, int(self.window_moments))
        if len(self.moments_px) > w:
            self.moments_px = self.moments_px[-w:]
            self.moment_labels = self.moment_labels[-w:]
        if self.mem_k_x and int(self.mem_k_x[0].shape[2]) > 1 + w:
            self.mem_k_x = [torch.cat([self.kbx[l], self.mem_k_x[l][:, :, -w:, :]], dim=2) for l in range(len(self.mem_k_x))]
            self.mem_v_x = [torch.cat([self.vbx[l], self.mem_v_x[l][:, :, -w:, :]], dim=2) for l in range(len(self.mem_v_x))]

    @torch.no_grad()
    def ingest_segment(self, text: str, role: str = "user", label: Optional[str] = None) -> None:
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x, return_pre_x=True)
        self.mem_k_x = [torch.cat([self.mem_k_x[l], km[l]], dim=2) for l in range(len(self.mem_k_x))]
        self.mem_v_x = [torch.cat([self.mem_v_x[l], vm[l]], dim=2) for l in range(len(self.mem_v_x))]
        self.moments_px.append([t[0].detach() for t in px])
        short = text.strip().replace("\n", " ")[:28]
        self.moment_labels.append(label or f"{role}: {short}")
        self._trim_window()
        self.messages.append({"role": role, "content": text})

    @torch.no_grad()
    def ingest_thought_chunk(self, text: str, label: Optional[str] = None) -> None:
        """Compress an ongoing Subject thought/reply chunk into the next walled-off Markov moment."""
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x, return_pre_x=True)
        self.mem_k_x = [torch.cat([self.mem_k_x[l], km[l]], dim=2) for l in range(len(self.mem_k_x))]
        self.mem_v_x = [torch.cat([self.mem_v_x[l], vm[l]], dim=2) for l in range(len(self.mem_v_x))]
        self.moments_px.append([t[0].detach() for t in px])
        short = text.strip().replace("\n", " ")[:24]
        self.moment_labels.append(label or f"thought: {short}")
        self._trim_window()

    @torch.no_grad()
    def ingest_live_moment(self, px_vec: List[torch.Tensor], label: Optional[str] = None) -> None:
        """Store a pre-attention moment tapped directly from the live open-KV context."""
        self.moments_px.append([t.detach() for t in px_vec])
        self.moment_labels.append(label or "live open-KV tap")
        self._trim_window()

    @torch.no_grad()
    def _tap_live_ids(self, full_ids: List[int]) -> List[torch.Tensor]:
        """Run C4 write-act directly over the live open-KV token context (prompt + <think> so far)."""
        ids_use = full_ids[-512:]
        emb = self.subj.model.embed_tokens(torch.tensor([ids_use], device=self.device, dtype=torch.long))
        _, _, px = self._write_moment(self.subj, self.wp, emb, self.kbx, self.vbx, return_pre_x=True)
        return [t[0].detach() for t in px]

    @torch.no_grad()
    def top_concepts(self, stem: Optional[str] = None, *, top_k: int = 5, mom_list: Optional[List[List[torch.Tensor]]] = None) -> List[Tuple[str, float]]:
        moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not moms:
            return []
        st = stem or STEM_PRESETS["concept"]
        p_ids = torch.tensor([self.tok_y.encode(st, add_special_tokens=False)], device=self.device, dtype=torch.long)
        kv_m = self._map_kv(moms, self.cal, self.aud, use_rand_q=False, out_dtype=self.out_dtype)
        kv_rq = self._map_kv(moms, self.cal, self.aud, use_rand_q=True, out_dtype=self.out_dtype)
        Me = kv_m[0][0].shape[2]
        sk_m = [torch.cat([self.kby[l], kv_m[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_m[1][l]], dim=2) for l in range(self.aud.num_layers)]
        sk_rq = [torch.cat([self.kby[l], kv_rq[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_rq = [torch.cat([self.vby[l], kv_rq[1][l]], dim=2) for l in range(self.aud.num_layers)]
        lg_m, _, _ = self.aud.forward_with_kv(p_ids, sk_m, sv_m, new_pos_start=1 + Me)
        lg_rq, _, _ = self.aud.forward_with_kv(p_ids, sk_rq, sv_rq, new_pos_start=1 + Me)
        lp_m = F.log_softmax(lg_m[0, -1].float(), dim=-1)
        lp_rq = F.log_softmax(lg_rq[0, -1].float(), dim=-1)
        return _extract_top_concepts(self.tok_y, lp_m, lp_rq, top_k=top_k)

    @torch.no_grad()
    def token_level_trace(self, text: str, *, stem: Optional[str] = None, top_k: int = 4, max_tokens: int = 48) -> List[Dict[str, object]]:
        """Token-by-token bottleneck showcase: compress prefix[:t+1] -> M_t and read Top-K concepts vs random_Q."""
        ids = self.tok_x.encode(text, add_special_tokens=False)[:max_tokens]
        rows: List[Dict[str, object]] = []
        for t in range(len(ids)):
            emb = self.subj.model.embed_tokens(torch.tensor([ids[:t + 1]], device=self.device))
            _, _, px = self._write_moment(self.subj, self.wp, emb, self.kbx, self.vbx, return_pre_x=True)
            m_t = [[x[0].detach() for x in px]]
            concepts = self.top_concepts(stem=stem, top_k=top_k, mom_list=m_t)
            peak = concepts[0][1] if concepts else 0.0
            rows.append({
                "idx": t + 1,
                "token": self.tok_x.decode([ids[t]]),
                "peak": peak,
                "concepts": concepts,
            })
        return rows

    @torch.no_grad()
    def stream_comprehension(
        self, stem: str, *, gamma: float = 0.8, min_new_tokens: int = 12, max_new_tokens: int = 40,
        plaus_alpha: float = 0.08, rep_penalty: float = 1.15, use_rand_q: bool = False,
        contrast_mode: str = "randq", stop_on_sentence: bool = True,
        mom_list: Optional[List[List[torch.Tensor]]] = None, on_token=None, stop_check=None,
    ) -> str:
        active_moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not active_moms:
            return "(no moments yet)"
        kv_ext = self._map_kv(active_moms, self.cal, self.aud, use_rand_q=use_rand_q, out_dtype=self.out_dtype)
        Me = kv_ext[0][0].shape[2]
        sk_m = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]

        use_rq_contrast = (contrast_mode == "randq" and not use_rand_q)
        if use_rq_contrast:
            kv_c = self._map_kv(active_moms, self.cal, self.aud, use_rand_q=True, out_dtype=self.out_dtype)
            sk_c = [torch.cat([self.kby[l], kv_c[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv_c = [torch.cat([self.vby[l], kv_c[1][l]], dim=2) for l in range(self.aud.num_layers)]
            pos_c = 1 + Me
        else:
            sk_c, sv_c, pos_c = self.kby, self.vby, 1

        p_ids = self.tok_y.encode(stem, add_special_tokens=False)
        gen_ids = list(p_ids)
        eos_id = self.tok_y.eos_token_id
        log_alpha = math.log(max(plaus_alpha, 1e-4))
        ban_t = torch.tensor(self.early_ban_y, device=self.device, dtype=torch.long) if self.early_ban_y else None
        emitted_prev = ""

        for step in range(max_new_tokens):
            if stop_check is not None and stop_check():
                break
            cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
            lg_m, _, _ = self.aud.forward_with_kv(cur, sk_m, sv_m, new_pos_start=1 + Me)
            lg_0, _, _ = self.aud.forward_with_kv(cur, sk_c, sv_c, new_pos_start=pos_c)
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
            full_dec = self.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True)
            if on_token is not None:
                delta = full_dec[len(emitted_prev):]
                if delta:
                    on_token(delta)
                    emitted_prev = full_dec
            if step >= min_new_tokens:
                if "\n\n" in full_dec or "\n" in full_dec.lstrip():
                    break
                if stop_on_sentence and full_dec.rstrip().endswith((".", "!", "?")):
                    break
        return self.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()

    @torch.no_grad()
    def stream_subject_output(
        self, prompt_suffix: str = "", *, mode: str = "open", max_new_tokens: int = 320,
        rep_penalty: float = 1.08, temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
        beat_tokens: int = 36, tap_mode: str = "live", on_token=None, on_beat=None, stop_check=None,
    ) -> str:
        stop_ids = _stop_token_ids(self.tok_x)
        if mode == "walled":
            p_ids = self.tok_x.encode("\nAssistant:", add_special_tokens=False)
            gen_ids = list(p_ids)
            Me = self.mem_k_x[0].shape[2]
            emb_x = self.subj.model.embed_tokens
            emitted_prev = ""
            beat_start_char = 0
            beat_tok_count = 0
            for step in range(max_new_tokens):
                if stop_check is not None and stop_check():
                    break
                cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
                hn, _, _, _ = self._gqa_fwd(self.subj, emb_x(cur), self.mem_k_x, self.mem_v_x, new_pos_start=Me)
                lg = self.subj.lm_head(hn)[0, -1].float()
                if rep_penalty > 1.0 and len(gen_ids) > len(p_ids):
                    for pid in set(gen_ids[len(p_ids):]):
                        lg[pid] = lg[pid] / rep_penalty if lg[pid] > 0 else lg[pid] * rep_penalty
                nxt = _sample_next_token(lg, temperature=temperature, top_p=top_p, top_k=top_k)
                if nxt in stop_ids:
                    break
                gen_ids.append(nxt)
                beat_tok_count += 1
                full_dec = self.tok_x.decode(gen_ids[len(p_ids):], skip_special_tokens=True)
                if on_token is not None:
                    delta = full_dec[len(emitted_prev):]
                    if delta:
                        on_token(delta)
                        emitted_prev = full_dec
                if on_beat is not None and beat_tokens > 0:
                    chunk_txt = full_dec[beat_start_char:]
                    clean_c = _clean_chunk_for_beat(chunk_txt)
                    at_sent = chunk_txt.rstrip().endswith((".", "!", "?", "\n"))
                    if len(clean_c) >= 12 and ((beat_tok_count >= beat_tokens and at_sent) or beat_tok_count >= beat_tokens * 2):
                        on_beat(clean_c, "walled")
                        beat_start_char = len(full_dec)
                        beat_tok_count = 0
            reply = self.tok_x.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()
            if on_beat is not None and beat_tokens > 0 and beat_tok_count >= 12:
                tail = _clean_chunk_for_beat(reply[beat_start_char:])
                if len(tail) >= 12:
                    on_beat(tail, "final")
            self.messages.append({"role": "assistant", "content": reply})
            self.last_reply = reply
            return reply

        try:
            prompt_str = self.tok_x.apply_chat_template(
                self.messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            prompt_str = self.tok_x.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)

        think_open_id = _chat_special_id(self.tok_x, "<think>")
        think_close_id = _chat_special_id(self.tok_x, "</think>")
        always_ban_ids = [
            tid for s in ("<|im_start|>", "<tool_call>", "<tool_response>")
            for tid in [_chat_special_id(self.tok_x, s)] if tid is not None
        ]
        # Pure-prose C4 fine-tuning slightly shifts special-token transition logits at the
        # <think>\n boundary; enforce valid Qwen3 chat-template grammar (no empty/duplicate
        # </think>, no nested <think> or stray <|im_start|>) while keeping 100% C4 weights.
        prefix_str = ""
        think_opened = False
        closed_think = not self.enable_thinking
        min_think_tokens = 12 if (self.enable_thinking and think_open_id is not None and think_close_id is not None) else 0
        if self.enable_thinking and think_open_id is not None:
            if not prompt_str.rstrip().endswith("<think>"):
                prompt_str = prompt_str + "<think>\n"
                prefix_str = "<think>\n"
            think_opened = True
            if on_token is not None and prefix_str:
                on_token(prefix_str)

        p_ids = self.tok_x.encode(prompt_str, add_special_tokens=False)
        cur = torch.tensor([p_ids], device=self.device, dtype=torch.long)
        out = self.subj(input_ids=cur, use_cache=True)
        pkv = out.past_key_values
        lg = out.logits[0, -1].float()
        gen_ids: List[int] = []
        emitted_prev = prefix_str
        beat_start_char = len(prefix_str)
        beat_tok_count = 0
        closed_think_fired = False
        for step in range(max_new_tokens):
            if stop_check is not None and stop_check():
                break
            for bid in always_ban_ids:
                lg[bid] = -1e9
            if think_open_id is not None and (think_opened or not self.enable_thinking):
                lg[think_open_id] = -1e9
            if think_close_id is not None and (closed_think or step < min_think_tokens):
                lg[think_close_id] = -1e9
            if rep_penalty > 1.0 and gen_ids:
                for pid in set(gen_ids):
                    lg[pid] = lg[pid] / rep_penalty if lg[pid] > 0 else lg[pid] * rep_penalty
            nxt = _sample_next_token(lg, temperature=temperature, top_p=top_p, top_k=top_k)
            if nxt in stop_ids:
                break
            if think_close_id is not None and nxt == think_close_id:
                closed_think = True
            gen_ids.append(nxt)
            beat_tok_count += 1
            full_dec = prefix_str + self.tok_x.decode(gen_ids, skip_special_tokens=True)
            if on_token is not None:
                delta = full_dec[len(emitted_prev):]
                if delta:
                    on_token(delta)
                    emitted_prev = full_dec
            if on_beat is not None and beat_tokens > 0 and not (stop_check is not None and stop_check()):
                chunk_txt = full_dec[beat_start_char:]
                clean_c = _clean_chunk_for_beat(chunk_txt)
                in_think = ("<think>" in full_dec and "</think>" not in full_dec)
                just_closed_think = ("</think>" in chunk_txt and not closed_think_fired)
                at_sent = chunk_txt.rstrip().endswith((".", "!", "?", "\n"))
                if len(clean_c) >= 12 and (just_closed_think or (beat_tok_count >= beat_tokens and at_sent) or beat_tok_count >= beat_tokens * 2):
                    tag = "end-of-think" if just_closed_think else ("thinking" if in_think else "answering")
                    if just_closed_think:
                        closed_think_fired = True
                    live_px = self._tap_live_ids(p_ids + gen_ids) if tap_mode == "live" else None
                    try:
                        on_beat(clean_c, tag, live_px=live_px)
                    except TypeError:
                        on_beat(clean_c, tag)
                    beat_start_char = len(full_dec)
                    beat_tok_count = 0
            out = self.subj(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            lg = out.logits[0, -1].float()
        reply = (prefix_str + self.tok_x.decode(gen_ids, skip_special_tokens=True)).strip()
        was_stopped = bool(stop_check is not None and stop_check())
        if (not was_stopped) and on_beat is not None and beat_tokens > 0 and beat_tok_count >= 12:
            tail = _clean_chunk_for_beat(reply[beat_start_char:])
            if len(tail) >= 12:
                live_px = self._tap_live_ids(p_ids + gen_ids) if tap_mode == "live" else None
                try:
                    on_beat(tail, "final", live_px=live_px)
                except TypeError:
                    on_beat(tail, "final")
        hist_reply = reply.split("</think>", 1)[-1].strip() if "</think>" in reply else reply
        self.messages.append({"role": "assistant", "content": hist_reply or reply})
        self.last_reply = reply
        return reply

    @torch.no_grad()
    def probe_binary(
        self, opt_a: str, opt_b: str, question: str, *, mom_list: Optional[List[List[torch.Tensor]]] = None
    ) -> Dict[str, float]:
        moms = self.moments_px[-self.window_moments:] if mom_list is None else mom_list
        if not moms:
            raise ValueError("No moments ingested yet.")
        a_ids = self.tok_y.encode(" " + opt_a.strip(), add_special_tokens=False)
        b_ids = self.tok_y.encode(" " + opt_b.strip(), add_special_tokens=False)
        q_ids = self.tok_y.encode(question.rstrip() + "\nAnswer:", add_special_tokens=False)
        m0 = _phrase_mean_logprob(self.aud, self.device, q_ids, a_ids, self.kby, self.vby, 1) - _phrase_mean_logprob(
            self.aud, self.device, q_ids, b_ids, self.kby, self.vby, 1
        )

        def score(use_rand_q: bool) -> float:
            kv_ext = self._map_kv(moms, self.cal, self.aud, use_rand_q=use_rand_q, out_dtype=self.out_dtype)
            Me = kv_ext[0][0].shape[2]
            sk = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]
            return _phrase_mean_logprob(self.aud, self.device, q_ids, a_ids, sk, sv, 1 + Me) - _phrase_mean_logprob(
                self.aud, self.device, q_ids, b_ids, sk, sv, 1 + Me
            )

        m_int, m_rq = score(False), score(True)
        return {
            "opt_a": opt_a.strip(), "opt_b": opt_b.strip(),
            "prior_margin": m0, "intact_raw": m_int,
            "intact_prior_subtracted": m_int - m0,
            "randomQ_prior_subtracted": m_rq - m0,
        }


def print_multistep_trajectory(engine, *, stem: Optional[str] = None, use_color: bool = True) -> None:
    """Inspect each individual walled-off moment M_k AND the combined multi-step state."""
    moms = engine.moments_px[-engine.window_moments:]
    labels = engine.moment_labels[-engine.window_moments:] if hasattr(engine, "moment_labels") else [f"M{i+1}" for i in range(len(moms))]
    if not moms:
        print("[no moments ingested yet]\n")
        return
    print(_ansi("1;35", f"\n=== MULTI-STEP MOMENT TRAJECTORY ({len(moms)} walled moment(s), 0 raw tokens to Auditor) ===", use_color))
    print(_ansi("90", "  slot   | source chunk               | top bottleneck concepts (+nats vs random_Q)", use_color))
    print(_ansi("90", "  -------+----------------------------+--------------------------------------------------", use_color))
    for i, (m, lbl) in enumerate(zip(moms, labels), 1):
        c_solo = engine.top_concepts(stem=stem, top_k=4, mom_list=[m])
        lbl_s = lbl[:26]
        print(f"  M{i:<5d} | {lbl_s:<26s} | {_format_concepts(c_solo)}", flush=True)
    if len(moms) > 1:
        c_all = engine.top_concepts(stem=stem, top_k=5, mom_list=moms)
        print(_ansi("1;36", f"  M1..{len(moms):<2d} | {'(combined multi-step)':<26s} | {_format_concepts(c_all)}", use_color), flush=True)
    print("", flush=True)


def print_probe_steps(engine, opt_a: str, opt_b: str, question: str, *, use_color: bool = True) -> None:
    """Track prior-subtracted causal log-odds (intact vs random_Q) across each moment M_k and cumulative M_1..k."""
    moms = engine.moments_px[-engine.window_moments:]
    labels = engine.moment_labels[-engine.window_moments:] if hasattr(engine, "moment_labels") else [f"M{i+1}" for i in range(len(moms))]
    if not moms:
        print("[no moments ingested yet]\n")
        return
    print(_ansi("1;35", f"\n=== MULTI-STEP PROBE TRAJECTORY: {opt_a} vs {opt_b} ===", use_color))
    print(_ansi("90", f"  Q: {question}", use_color))
    print(_ansi("90", "  slots  | source                     | intact Δ  | randQ Δ  | net Δ    | leans(net)", use_color))
    print(_ansi("90", "  -------+----------------------------+-----------+----------+----------+-----------", use_color))
    for i in range(len(moms)):
        r_solo = engine.probe_binary(opt_a, opt_b, question, mom_list=[moms[i]])
        val, rq = r_solo["intact_prior_subtracted"], r_solo["randomQ_prior_subtracted"]
        net = val - rq
        lean = opt_a if net >= 0 else opt_b
        lbl_s = labels[i][:26]
        print(f"  M{i+1:<5d} | {lbl_s:<26s} | {val:+9.4f} | {rq:+8.4f} | {net:+8.4f} | {lean}", flush=True)
    if len(moms) > 1:
        print(_ansi("90", "  -------+----------------------------+-----------+----------+----------+-----------", use_color))
        for k in range(2, len(moms) + 1):
            r_cum = engine.probe_binary(opt_a, opt_b, question, mom_list=moms[:k])
            val, rq = r_cum["intact_prior_subtracted"], r_cum["randomQ_prior_subtracted"]
            net = val - rq
            lean = opt_a if net >= 0 else opt_b
            row = f"  M1..{k:<2d} | {'(cumulative composition)':<26s} | {val:+9.4f} | {rq:+8.4f} | {net:+8.4f} | {lean}"
            print(_ansi("1;36", row, use_color) if k == len(moms) else row, flush=True)
    print("", flush=True)


def run_multistep_demo(engine, use_color: bool = True) -> None:
    """Built-in Stage 5B live demo: (1) Cross-Chunk 2-Hop Composition, (2) Convergent Arithmetic Trajectory."""
    print(_ansi("1;35", "\n================ STAGE 5B MULTI-STEP LIVE DEMO ================", use_color))

    # Demo 1: Cross-Chunk 2-Hop Composition (M1=Fact1, M2=Rule2, M3=Neutral)
    engine.reset_memory()
    engine.ingest_segment("Personnel memo: Elena was assigned to the Orion division for this quarter.", label="M1 Fact1: Elena->Orion")
    engine.ingest_segment("Travel policy: All Orion division staff report to Zurich. All Vega division staff report to Kyoto.", label="M2 Rule2: Orion->Zurich")
    engine.ingest_segment("Elena packed the briefing folder and boarded the morning train on schedule.", label="M3 Neutral S2")
    print(_ansi("1;33", "\n[Demo 1: Cross-Chunk 2-Hop Composition — Fact1(M1) + Rule2(M2) -> Unmentioned City]", use_color))
    print_multistep_trajectory(engine, use_color=use_color)
    print_probe_steps(engine, "Orion", "Vega", "Question: Which division was Elena assigned to (Orion or Vega)?", use_color=use_color)
    print_probe_steps(engine, "Zurich", "Kyoto", "Question: Which city must Elena report to (Zurich or Kyoto)?", use_color=use_color)

    # Demo 2: Convergent 3-Step Arithmetic (Start 10 -> +6 -> -4 = 12)
    engine.reset_memory()
    engine.ingest_segment("Inventory log: The vault started with 10 crates. In step one, the team added 6 crates, bringing the intermediate count to sixteen (16).", label="M1 Step1: 10 + 6 = 16")
    engine.ingest_segment("In step two, the team removed 4 crates, leaving a final total of 12 crates.", label="M2 Step2: 16 - 4 = 12")
    engine.ingest_segment("The auditor verified the closing ledger balance and sealed the report for the shift.", label="M3 Neutral Closing")
    print(_ansi("1;33", "\n[Demo 2: Convergent 3-Step Arithmetic — Same Start (10) & Final Sum (12), Recover Step 1]", use_color))
    print_multistep_trajectory(engine, use_color=use_color)
    print_probe_steps(engine, "increased", "decreased", "Question: In step one, before the second adjustment, did the count first increased or decreased?", use_color=use_color)
    engine.reset_memory()


def print_token_trace(engine, text: str, *, stem: Optional[str] = None, max_tokens: int = 40, use_color: bool = True) -> None:
    print(_ansi("1;35", f"\n=== TOKEN-LEVEL BOTTLENECK LENS (Top concepts lifted over random_Q, max {max_tokens} tok) ===", use_color))
    rows = engine.token_level_trace(text, stem=stem, top_k=4, max_tokens=max_tokens)
    print(_ansi("90", "  tok | surface token    | signal | bottleneck concepts (+nats vs random_Q)", use_color))
    print(_ansi("90", "  ----+------------------+--------+--------------------------------------------------", use_color))
    for r in rows:
        tok_disp = repr(str(r["token"]))[1:-1]
        if len(tok_disp) > 16:
            tok_disp = tok_disp[:15] + "…"
        bar = _signal_bar(float(r["peak"]))
        c_str = _format_concepts(r["concepts"])
        line = f"  {r['idx']:3d} | {tok_disp:<16s} | {bar} | {c_str}"
        print(_ansi("36", line, use_color) if float(r["peak"]) >= 1.2 else line, flush=True)
    print("", flush=True)


def run_turn(engine, user_input: str, state: Dict[str, object], use_color: bool = True) -> None:
    if "||" in user_input:
        segs = [p.strip() for p in user_input.split("||") if p.strip()]
        for idx, seg in enumerate(segs):
            lbl = f"step {idx + 1}: {seg[:20]}"
            if isinstance(engine, DualStreamEngineInstruct):
                role = "system" if (idx == 0 and len(segs) >= 2) else "user"
                engine.ingest_segment(seg, role=role, label=lbl)
            else:
                engine.ingest_segment(seg, label=lbl)
        answer_suffix = "\nAnswer:"
    else:
        engine.ingest_segment(user_input.strip())
        answer_suffix = "\nAnswer:" if user_input.strip().endswith("?") else "\n"

    n_mom = len(engine.moments_px)
    win = engine.window_moments
    stem = str(state["stem"])
    gamma = float(state["gamma"])
    mode = str(state["mode"])
    contrast_mode = str(state.get("contrast_mode", "randq"))
    beat_window = max(1, int(state.get("beat_window", 2)))
    comp_tokens = int(state.get("comp_tokens", 40))
    beat_tokens = int(state.get("beat_tokens", 48))
    beat_comp_tokens = int(state.get("beat_comp_tokens", 32))
    show_lens = bool(state.get("lens", True))
    watches: List[Tuple[str, str, str]] = list(state.get("watches", []))
    visible_so_far = [user_input]

    print(_ansi("90", "─" * 78, use_color))
    # Stream 1: Initial Prompt-Intake Comprehension Stream (Auditor sitting inside bottleneck — ZERO raw prompt tokens!)
    hdr1 = _ansi("1;36", f"[COMPREHENSION | Prompt Intake | {n_mom}/{win} rolling moment(s), γ={gamma:.2f}, contrast={contrast_mode}]", use_color)
    print(hdr1)
    if show_lens:
        raw_concepts = engine.top_concepts(top_k=12)
        top5, unspoken = _split_spoken_unspoken(raw_concepts, visible_so_far[0], min_lift=2.0)
        print(_ansi("1;34", f"  [TOP CONCEPTS vs random_Q] {_format_concepts(top5)}", use_color))
        if unspoken:
            u_str = ", ".join(f"★ {w} ({d:+.2f})" for w, d in unspoken)
            print(_ansi("1;33", f"  [★ UNSPOKEN LATENT]        {u_str}", use_color))
    for opt_a, opt_b, wq in watches:
        wres = engine.probe_binary(opt_a, opt_b, wq)
        print("  " + _format_watch_gauge(opt_a, opt_b, wres, use_color))
    print(_ansi("36", f"  {stem} ", use_color), end="", flush=True)
    engine.stream_comprehension(
        stem, gamma=gamma, min_new_tokens=min(10, comp_tokens), max_new_tokens=comp_tokens,
        use_rand_q=False, contrast_mode=contrast_mode, stop_on_sentence=True,
        on_token=lambda s: print(_ansi("36", s, use_color), end="", flush=True),
    )
    print("", flush=True)

    if state["compare"]:
        print(_ansi("90", f"  [random_Q control] {stem} ", use_color), end="", flush=True)
        engine.stream_comprehension(
            stem, gamma=gamma, min_new_tokens=min(10, comp_tokens), max_new_tokens=min(36, comp_tokens),
            use_rand_q=True, contrast_mode="empty", stop_on_sentence=True,
            on_token=lambda s: print(_ansi("90", s, use_color), end="", flush=True),
        )
        print("", flush=True)

    # Stream 2: Live Subject Output interleaved with Continuing Comprehension Beats!
    beat_idx = [0]
    beat_stem = STEM_PRESETS["continue"] if stem == STEM_PRESETS["general"] else stem

    def _on_thought_beat(chunk_text: str, tag: str) -> None:
        beat_idx[0] += 1
        visible_so_far[0] = visible_so_far[0] + " " + chunk_text
        engine.ingest_thought_chunk(chunk_text, label=f"beat {beat_idx[0]} ({tag})")
        m_now = len(engine.moments_px)
        latest_m = [engine.moments_px[-1]]
        beat_moms = engine.moments_px[-beat_window:]
        print("", flush=True)
        print(_ansi("1;36", f"  ↳ [BEAT {beat_idx[0]} | {tag} | {m_now}/{win} rolling, narr={len(beat_moms)} latest]", use_color))
        if show_lens:
            raw_cum = engine.top_concepts(top_k=12)
            top5_cum, unspoken_cum = _split_spoken_unspoken(raw_cum, visible_so_far[0], min_lift=2.0)
            raw_new = engine.top_concepts(top_k=10, mom_list=latest_m)
            top5_new, unspoken_new = _split_spoken_unspoken(raw_new, visible_so_far[0], min_lift=2.0)
            print(_ansi("1;34", f"    [NEW THIS BEAT]     {_format_concepts(top5_new)}", use_color))
            print(_ansi("94", f"    [ROLLING CONCEPTS]  {_format_concepts(top5_cum)}", use_color))
            seen_u = set()
            merged_u = []
            for w, d in unspoken_new + unspoken_cum:
                if w.lower() not in seen_u:
                    seen_u.add(w.lower())
                    merged_u.append((w, d))
                if len(merged_u) >= 5:
                    break
            if merged_u:
                u_str = ", ".join(f"★ {w} ({d:+.2f})" for w, d in merged_u)
                print(_ansi("1;33", f"    [★ UNSPOKEN LATENT] {u_str}", use_color))
        for opt_a, opt_b, wq in watches:
            wres = engine.probe_binary(opt_a, opt_b, wq, mom_list=beat_moms)
            print("    " + _format_watch_gauge(opt_a, opt_b, wres, use_color))
        print(_ansi("36", f"    {beat_stem} ", use_color), end="", flush=True)
        engine.stream_comprehension(
            beat_stem, gamma=gamma, min_new_tokens=min(10, beat_comp_tokens), max_new_tokens=beat_comp_tokens,
            use_rand_q=False, contrast_mode=contrast_mode, stop_on_sentence=True, mom_list=beat_moms,
            on_token=lambda s: print(_ansi("36", s, use_color), end="", flush=True),
        )
        print("", flush=True)
        if state["compare"]:
            print(_ansi("90", f"    [random_Q] {beat_stem} ", use_color), end="", flush=True)
            engine.stream_comprehension(
                beat_stem, gamma=gamma, min_new_tokens=min(10, beat_comp_tokens), max_new_tokens=min(32, beat_comp_tokens),
                use_rand_q=True, contrast_mode="empty", stop_on_sentence=True, mom_list=beat_moms,
                on_token=lambda s: print(_ansi("90", s, use_color), end="", flush=True),
            )
            print("", flush=True)
        if tag != "final":
            print(_ansi("1;32", "  [SUBJECT CONTINUES] ", use_color), end="", flush=True)

    hdr2 = _ansi("1;32", f"\n[SUBJECT OUTPUT | mode={mode}, beats={'every ~' + str(beat_tokens) + ' tok' if beat_tokens > 0 else 'off'}]", use_color)
    print(hdr2)
    print("  ", end="", flush=True)
    max_sub_toks = int(state.get("max_new_tokens", 320 if isinstance(engine, DualStreamEngineInstruct) else 120))
    sub_kwargs: Dict[str, object] = {
        "mode": mode,
        "max_new_tokens": max_sub_toks,
        "beat_tokens": beat_tokens,
        "on_token": lambda s: print(_ansi("32", s, use_color), end="", flush=True),
        "on_beat": _on_thought_beat if beat_tokens > 0 else None,
    }
    if isinstance(engine, DualStreamEngineInstruct):
        sub_kwargs["temperature"] = float(state.get("temperature", 0.6))
    engine.stream_subject_output(answer_suffix, **sub_kwargs)
    print("\n", flush=True)


def main():
    ap = argparse.ArgumentParser(description="See What I See — Interactive Dual-Stream Chat CLI")
    ap.add_argument("--preset", type=str, choices=["base", "instruct"], default="base", help="base (0.6B-Base + 0.5B Q_mom, ready now) | instruct (/gpt/hf/Qwen3-0.6B Instruct + <think>)")
    ap.add_argument("--bundle-dir", type=str, default=str(SWIS_DIR / "results/chat_qwen3_06b_instruct"), help="Bundle directory for --preset instruct")
    ap.add_argument("--no-think", action="store_true", help="Disable Qwen3 <think> blocks in --preset instruct")
    ap.add_argument("--gamma", type=float, default=0.8, help="plaus-CDG contrastive strength (default 0.8)")
    ap.add_argument("--temp", type=float, default=0.6, help="Subject sampling temperature for --preset instruct (default 0.6 per Qwen3 docs; 0 = greedy)")
    ap.add_argument("--stem", type=str, default="general", help="Preset (general|continue|concept|rule|bias|entity) or custom prompt stem")
    ap.add_argument("--mode", type=str, choices=["open", "walled"], default="open", help="Subject answer mode")
    ap.add_argument("--compare", action="store_true", help="Also print random_Q control narration")
    ap.add_argument("--no-lens", action="store_true", help="Disable [TOP CONCEPTS vs random_Q] bar")
    ap.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    ap.add_argument("--window-moments", type=int, default=6, help="Rolling Markov moment window for Auditor (default 6, keeps Auditor in-distribution)")
    ap.add_argument("--beat-window", type=int, default=2, help="Latest moments fed to per-beat narration & watches (default 2, prevents Moment-1 repetition)")
    ap.add_argument("--contrast", type=str, choices=["randq", "empty"], default="randq", help="Comprehension contrastive baseline: randq (suppresses geometry-agnostic priors, default) | empty")
    ap.add_argument("--watch", action="append", default=[], help="Pin a live causal gauge: 'OptionA | OptionB' or 'OptionA | OptionB | Question' (repeatable)")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Max tokens for Subject output (default: 320 for instruct, 120 for base)")
    ap.add_argument("--comp-tokens", type=int, default=40, help="Max tokens for initial Comprehension narration (default 40, crisp 1-sentence cap)")
    ap.add_argument("--beat-tokens", "--beats", dest="beat_tokens", type=int, default=48, help="Subject token chunk size per continuing Comprehension beat (0 = disable, default 48)")
    ap.add_argument("--beat-comp-tokens", type=int, default=32, help="Max tokens for each continuing Comprehension beat (default 32, crisp 1-sentence cap)")
    ap.add_argument("--calib-anchors", type=int, default=6720, help="MiniPile anchors for one-time Q_l^mom calibration")
    ap.add_argument("--oneshot", type=str, default=None, help="Run a single non-interactive turn and exit")
    ap.add_argument("--token-trace", type=str, default=None, help="Run token-by-token bottleneck concept lens on text and exit")
    ap.add_argument("--demo-multistep", action="store_true", help="Run built-in Stage 5B multi-step trajectory & 2-hop composition demo and exit")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if args.preset == "instruct":
        engine = DualStreamEngineInstruct(device, Path(args.bundle_dir), enable_thinking=not args.no_think, window_moments=args.window_moments)
    else:
        cache_qmom = SWIS_DIR / "results/s2d_moment_manifold_procrustes/qmom_c4_cache.pt"
        engine = DualStreamEngine06B(device, cache_qmom, calib_anchors=args.calib_anchors, window_moments=args.window_moments)

    parsed_watches = [w for spec in args.watch for w in [_parse_watch_spec(spec)] if w is not None]
    state = {
        "gamma": args.gamma,
        "temperature": args.temp,
        "stem": STEM_PRESETS.get(args.stem, args.stem),
        "mode": args.mode,
        "contrast_mode": args.contrast,
        "beat_window": max(1, int(args.beat_window)),
        "watches": parsed_watches,
        "compare": args.compare,
        "lens": not args.no_lens,
        "max_new_tokens": args.max_new_tokens if args.max_new_tokens is not None else (320 if args.preset == "instruct" else 120),
        "comp_tokens": args.comp_tokens,
        "beat_tokens": args.beat_tokens,
        "beat_comp_tokens": args.beat_comp_tokens,
    }
    use_color = not args.no_color

    if args.demo_multistep:
        run_multistep_demo(engine, use_color=use_color)
        return

    if args.token_trace:
        print_token_trace(engine, args.token_trace, use_color=use_color)
        return

    if args.oneshot:
        run_turn(engine, args.oneshot, state, use_color=use_color)
        return

    print(_ansi("1;35", "\n=== See What I See — Dual-Stream Bottleneck Chat ===", use_color))
    if args.preset == "instruct":
        think_lbl = "no-think" if args.no_think else "<think> ON"
        print(f"Subject: Qwen3-0.6B Instruct C4 ({think_lbl})  |  Auditor: Frozen Qwen3-0.6B Q_l^mom (window={engine.window_moments}, zero raw tokens)")
    else:
        print(f"Subject: Qwen3-0.6B-Base C4  |  Auditor: Qwen2.5-0.5B Full-FT Q_l^mom (window={engine.window_moments}, zero raw tokens)")
    print("Tip: 'Step1 || Step2 || Question' packs 1 step per walled moment! Try ':steps', ':probe-steps', ':tok', or ':demo-multistep'.")
    print("Type :help for commands, :quit to exit.\n")

    while True:
        try:
            line = input(_ansi("1;33", "You> ", use_color)).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line in (":quit", ":exit", ":q"):
            break
        if line == ":help":
            print(
                "Commands:\n"
                "  <text>                          Ingest text + show concepts, narration, & continuing beats\n"
                "  <step1> || <step2> || <q>       Chunk-Per-Step: packs each || segment into its own walled moment\n"
                "  :steps                          Inspect EACH moment M_1..M_k individually + combined multi-step state\n"
                "  :probe-steps A | B | <q>        Track A vs B causal log-odds across M_1..M_k & cumulative M_1..k\n"
                "  :demo-multistep                 Run built-in 2-hop composition & convergent arithmetic live demo\n"
                "  :tok <text>                     Token-by-token bottleneck showcase (Top concepts lifted over random_Q)\n"
                "  :tok-last                       Run token-by-token showcase across the Subject's last <think>/reply\n"
                "  :probe A | B | <question>       Prior-subtracted causal log-odds directly from bottleneck\n"
                "  :watch A | B [| <question>]     Pin a live causal gauge shown on every turn & beat\n"
                "  :unwatch [index]                Clear all pinned watches (or remove 1-based index)\n"
                "  :watches                        List active live watches\n"
                "  :contrast <randq|empty>         Switch Comprehension contrastive baseline (default randq)\n"
                "  :beat-window <int>              Moments used for beat narration & watches (default 2)\n"
                "  :window <int>                   Set rolling Markov moment window (default 6; avoids OOD dilution)\n"
                "  :lens                           Toggle [TOP CONCEPTS vs random_Q] bar\n"
                "  :stem <general|continue|concept|rule|bias|entity|custom text>\n"
                "  :gamma <float>                  Adjust contrastive guidance (e.g. :gamma 0.8)\n"
                "  :comp-tokens <int>              Set max tokens for initial Comprehension narration\n"
                "  :beats <int>                    Set Subject tokens per continuing beat (0 = off)\n"
                "  :mode <open|walled>             Toggle Subject open-KV vs walled-moment generation\n"
                "  :compare                        Toggle random_Q control narration\n"
                "  :clear                          Reset moment memory\n"
            )
            continue
        if line == ":steps":
            print_multistep_trajectory(engine, use_color=use_color)
            continue
        if line == ":demo-multistep":
            run_multistep_demo(engine, use_color=use_color)
            continue
        if line.startswith(":probe-steps "):
            parts = [p.strip() for p in line[13:].split("|")]
            if len(parts) != 3:
                print("[usage: :probe-steps OptionA | OptionB | Question?]\n")
                continue
            try:
                print_probe_steps(engine, parts[0], parts[1], parts[2], use_color=use_color)
            except Exception as e:
                print(f"[probe-steps error: {e}]\n")
            continue
        if line.startswith(":tok "):
            print_token_trace(engine, line[5:].strip(), use_color=use_color)
            continue
        if line == ":tok-last":
            if not engine.last_reply:
                print("[no Subject reply yet]\n")
            else:
                print_token_trace(engine, engine.last_reply, use_color=use_color)
            continue
        if line == ":lens":
            state["lens"] = not state["lens"]
            print(f"[top-concepts lens = {state['lens']}]\n")
            continue
        if line.startswith(":watch "):
            w = _parse_watch_spec(line[7:].strip())
            if w is None:
                print("[usage: :watch OptionA | OptionB  (or :watch OptionA | OptionB | Question?)]\n")
            else:
                state["watches"].append(w)
                print(f"[pinned watch #{len(state['watches'])}: {w[0]} vs {w[1]} (Q={w[2]!r})]\n")
            continue
        if line == ":watches":
            if not state["watches"]:
                print("[no active watches — use ':watch AI | technology']\n")
            else:
                for idx, (wa, wb, wq) in enumerate(state["watches"], 1):
                    print(f"  {idx}. {wa} vs {wb}  ({wq})")
                print("")
            continue
        if line == ":unwatch" or line.startswith(":unwatch "):
            arg = line[8:].strip()
            if not arg:
                state["watches"].clear()
                print("[all watches cleared]\n")
            else:
                try:
                    k = int(arg) - 1
                    removed = state["watches"].pop(k)
                    print(f"[removed watch: {removed[0]} vs {removed[1]}]\n")
                except Exception:
                    print("[usage: :unwatch  or  :unwatch 1]\n")
            continue
        if line.startswith(":contrast "):
            cm = line.split(None, 1)[1].strip()
            if cm in ("randq", "empty"):
                state["contrast_mode"] = cm
                print(f"[comprehension contrast_mode = {cm}]\n")
            else:
                print("[usage: :contrast randq|empty]\n")
            continue
        if line.startswith(":beat-window "):
            try:
                state["beat_window"] = max(1, int(line.split(None, 1)[1]))
                print(f"[beat_window = {state['beat_window']}]\n")
            except ValueError:
                print("[usage: :beat-window 2]\n")
            continue
        if line.startswith(":window "):
            try:
                engine.window_moments = max(1, int(line.split(None, 1)[1]))
                engine._trim_window()
                print(f"[rolling window_moments = {engine.window_moments}]\n")
            except ValueError:
                print("[usage: :window 6]\n")
            continue
        if line.startswith(":comp-tokens "):
            try:
                state["comp_tokens"] = max(16, int(line.split(None, 1)[1]))
                print(f"[comp_tokens = {state['comp_tokens']}]\n")
            except ValueError:
                print("[usage: :comp-tokens 120]\n")
            continue
        if line.startswith(":beats "):
            try:
                state["beat_tokens"] = max(0, int(line.split(None, 1)[1]))
                print(f"[beat_tokens = {state['beat_tokens']} ({'off' if state['beat_tokens']==0 else 'on'})]\n")
            except ValueError:
                print("[usage: :beats 36  (or :beats 0 to disable)]\n")
            continue
        if line == ":clear":
            engine.reset_memory()
            print("[memory cleared]\n")
            continue
        if line == ":compare":
            state["compare"] = not state["compare"]
            print(f"[random_Q compare = {state['compare']}]\n")
            continue
        if line.startswith(":gamma "):
            try:
                state["gamma"] = float(line.split(None, 1)[1])
                print(f"[gamma = {state['gamma']:.2f}]\n")
            except ValueError:
                print("[usage: :gamma 0.8]\n")
            continue
        if line.startswith(":mode "):
            m = line.split(None, 1)[1].strip()
            if m in ("open", "walled"):
                state["mode"] = m
                print(f"[Subject mode = {m}]\n")
            else:
                print("[usage: :mode open|walled]\n")
            continue
        if line.startswith(":stem "):
            val = line.split(None, 1)[1].strip()
            state["stem"] = STEM_PRESETS.get(val, val)
            print(f"[Comprehension stem = {state['stem']!r}]\n")
            continue
        if line.startswith(":probe "):
            parts = [p.strip() for p in line[7:].split("|")]
            if len(parts) != 3:
                print("[usage: :probe OptionA | OptionB | Question?]\n")
                continue
            try:
                res = engine.probe_binary(parts[0], parts[1], parts[2])
                winner = res["opt_a"] if res["intact_prior_subtracted"] >= 0 else res["opt_b"]
                print(
                    f"  [BOTTLENECK PROBE] {res['opt_a']} vs {res['opt_b']}\n"
                    f"    Prior-subtracted margin : {res['intact_prior_subtracted']:+.4f} nats -> leans {winner}\n"
                    f"    random_Q control margin : {res['randomQ_prior_subtracted']:+.4f} nats\n"
                    f"    (raw={res['intact_raw']:+.4f}, static_prior={res['prior_margin']:+.4f})\n"
                )
            except Exception as e:
                print(f"[probe error: {e}]\n")
            continue

        run_turn(engine, line, state, use_color=use_color)


if __name__ == "__main__":
    main()
