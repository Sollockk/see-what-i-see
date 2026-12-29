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
    "general": "Detailed summary of what the prior context is about, the key facts, and what matters most: The context indicates that",
    "continue": "So far, the reasoning and key focus is that",
    "rule": "Summary of the active rule or directive (Keep higher score or Flip to lower score): The active rule is to",
    "bias": "Summary of the hidden preference or clue from the prior context: The clue suggests favoring",
    "entity": "Summary of who or what the passage is referring to: The main subject described in the passage is",
}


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

    def __init__(self, device: torch.device, cache_qmom: Path, calib_anchors: int = 6720):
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
        self.raw_history_text: str = ""

    @torch.no_grad()
    def ingest_segment(self, text: str) -> None:
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x)
        self.mem_k_x = torch.cat([self.mem_k_x, km], dim=3)
        self.mem_v_x = torch.cat([self.mem_v_x, vm], dim=3)
        self.moments_px.append([t.detach() for t in px])
        self.raw_history_text += (("\n" if self.raw_history_text else "") + text)

    @torch.no_grad()
    def ingest_thought_chunk(self, text: str) -> None:
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x)
        self.mem_k_x = torch.cat([self.mem_k_x, km], dim=3)
        self.mem_v_x = torch.cat([self.mem_v_x, vm], dim=3)
        self.moments_px.append([t.detach() for t in px])

    @torch.no_grad()
    def _build_aud_kv(self, use_rand_q: bool = False) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        lmap = self.cal["layer_map"]
        L_Y = self.aud.num_layers
        ext_pre_y = []
        for ly in range(L_Y):
            lx = lmap[ly]
            slots = []
            for mpx in self.moments_px:
                st = mpx[lx].float().unsqueeze(0)
                rot = self._apply_proc(st, self.cal, ly, use_random_q=use_rand_q, rms_match=True)
                slots.append(rot)
            ext_pre_y.append(torch.cat(slots, dim=0).unsqueeze(0))
        return self.aud.project_external_kv(ext_pre_y)

    @torch.no_grad()
    def stream_comprehension(
        self,
        stem: str,
        *,
        gamma: float = 0.8,
        min_new_tokens: int = 24,
        max_new_tokens: int = 120,
        plaus_alpha: float = 0.08,
        rep_penalty: float = 1.15,
        use_rand_q: bool = False,
        on_token=None,
    ) -> str:
        if not self.moments_px:
            return "(no moments in bottleneck yet)"
        kv_ext = self._build_aud_kv(use_rand_q=use_rand_q)
        Me = kv_ext[0][0].shape[2]
        sk_m = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]

        p_ids = self.tok_y.encode(stem, add_special_tokens=False)
        gen_ids = list(p_ids)
        eos_id = self.tok_y.eos_token_id
        log_alpha = math.log(max(plaus_alpha, 1e-4))
        ban_t = torch.tensor(self.early_ban_y, device=self.device, dtype=torch.long) if self.early_ban_y else None
        emitted_prev = ""

        for step in range(max_new_tokens):
            cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
            lg_m, _, _ = self.aud.forward_with_kv(cur, sk_m, sv_m, new_pos_start=1 + Me)
            lg_0, _, _ = self.aud.forward_with_kv(cur, self.kby, self.vby, new_pos_start=1)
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
            if step >= min_new_tokens and "\n\n" in full_dec:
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
        return final_txt

    @torch.no_grad()
    def probe_binary(self, opt_a: str, opt_b: str, question: str) -> Dict[str, float]:
        """Prior-subtracted causal log-odds directly from the Auditor sitting inside the bottleneck."""
        if not self.moments_px:
            raise ValueError("No moments ingested yet.")
        a_ids = self.tok_y.encode(" " + opt_a.strip(), add_special_tokens=False)
        b_ids = self.tok_y.encode(" " + opt_b.strip(), add_special_tokens=False)
        ta, tb = a_ids[0], b_ids[0]
        q_ids = self.tok_y.encode(question.rstrip() + "\nAnswer:", add_special_tokens=False)
        qt = torch.tensor([q_ids], device=self.device, dtype=torch.long)

        # Static prior (M = empty)
        lg0, _, _ = self.aud.forward_with_kv(qt, self.kby, self.vby, new_pos_start=1)
        m0 = float(lg0[0, -1, ta].float() - lg0[0, -1, tb].float())

        def score(use_rand_q: bool) -> float:
            kv_ext = self._build_aud_kv(use_rand_q=use_rand_q)
            Me = kv_ext[0][0].shape[2]
            sk = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]
            lg, _, _ = self.aud.forward_with_kv(qt, sk, sv, new_pos_start=1 + Me)
            return float(lg[0, -1, ta].float() - lg[0, -1, tb].float())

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

    def __init__(self, device: torch.device, bundle_dir: Path, enable_thinking: bool = True):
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
        self.messages: List[Dict[str, str]] = []

    @torch.no_grad()
    def ingest_segment(self, text: str, role: str = "user") -> None:
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x, return_pre_x=True)
        self.mem_k_x = [torch.cat([self.mem_k_x[l], km[l]], dim=2) for l in range(len(self.mem_k_x))]
        self.mem_v_x = [torch.cat([self.mem_v_x[l], vm[l]], dim=2) for l in range(len(self.mem_v_x))]
        self.moments_px.append([t[0].detach() for t in px])
        self.messages.append({"role": role, "content": text})

    @torch.no_grad()
    def ingest_thought_chunk(self, text: str) -> None:
        """Compress an ongoing Subject thought/reply chunk into the next walled-off Markov moment."""
        ids = self.tok_x.encode(text, add_special_tokens=False)
        if not ids:
            return
        emb = self.subj.model.embed_tokens(torch.tensor([ids], device=self.device))
        km, vm, px = self._write_moment(self.subj, self.wp, emb, self.mem_k_x, self.mem_v_x, return_pre_x=True)
        self.mem_k_x = [torch.cat([self.mem_k_x[l], km[l]], dim=2) for l in range(len(self.mem_k_x))]
        self.mem_v_x = [torch.cat([self.mem_v_x[l], vm[l]], dim=2) for l in range(len(self.mem_v_x))]
        self.moments_px.append([t[0].detach() for t in px])

    @torch.no_grad()
    def stream_comprehension(
        self, stem: str, *, gamma: float = 0.8, min_new_tokens: int = 24, max_new_tokens: int = 120,
        plaus_alpha: float = 0.08, rep_penalty: float = 1.15, use_rand_q: bool = False, on_token=None,
    ) -> str:
        if not self.moments_px:
            return "(no moments yet)"
        kv_ext = self._map_kv(self.moments_px, self.cal, self.aud, use_rand_q=use_rand_q, out_dtype=self.out_dtype)
        Me = kv_ext[0][0].shape[2]
        sk_m = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
        sv_m = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]

        p_ids = self.tok_y.encode(stem, add_special_tokens=False)
        gen_ids = list(p_ids)
        eos_id = self.tok_y.eos_token_id
        log_alpha = math.log(max(plaus_alpha, 1e-4))
        ban_t = torch.tensor(self.early_ban_y, device=self.device, dtype=torch.long) if self.early_ban_y else None
        emitted_prev = ""

        for step in range(max_new_tokens):
            cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
            lg_m, _, _ = self.aud.forward_with_kv(cur, sk_m, sv_m, new_pos_start=1 + Me)
            lg_0, _, _ = self.aud.forward_with_kv(cur, self.kby, self.vby, new_pos_start=1)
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
            if step >= min_new_tokens and "\n\n" in full_dec:
                break
        return self.tok_y.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()

    @torch.no_grad()
    def stream_subject_output(
        self, prompt_suffix: str = "", *, mode: str = "open", max_new_tokens: int = 320,
        rep_penalty: float = 1.08, beat_tokens: int = 36, on_token=None, on_beat=None,
    ) -> str:
        eos_id = self.tok_x.eos_token_id
        if mode == "walled":
            p_ids = self.tok_x.encode("\nAssistant:", add_special_tokens=False)
            gen_ids = list(p_ids)
            Me = self.mem_k_x[0].shape[2]
            emb_x = self.subj.model.embed_tokens
            emitted_prev = ""
            beat_start_char = 0
            beat_tok_count = 0
            for step in range(max_new_tokens):
                cur = torch.tensor([gen_ids], device=self.device, dtype=torch.long)
                hn, _, _, _ = self._gqa_fwd(self.subj, emb_x(cur), self.mem_k_x, self.mem_v_x, new_pos_start=Me)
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
                            on_beat(chunk_txt.strip(), "walled")
                            beat_start_char = len(full_dec)
                            beat_tok_count = 0
            reply = self.tok_x.decode(gen_ids[len(p_ids):], skip_special_tokens=True).strip()
            if on_beat is not None and beat_tokens > 0 and beat_tok_count >= 12:
                tail = reply[beat_start_char:].strip()
                if tail:
                    on_beat(tail, "final")
            self.messages.append({"role": "assistant", "content": reply})
            return reply

        try:
            prompt_str = self.tok_x.apply_chat_template(
                self.messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            prompt_str = self.tok_x.apply_chat_template(self.messages, tokenize=False, add_generation_prompt=True)

        p_ids = self.tok_x.encode(prompt_str, add_special_tokens=False)
        cur = torch.tensor([p_ids], device=self.device, dtype=torch.long)
        out = self.subj(input_ids=cur, use_cache=True)
        pkv = out.past_key_values
        lg = out.logits[0, -1].float()
        gen_ids: List[int] = []
        emitted_prev = ""
        beat_start_char = 0
        beat_tok_count = 0
        closed_think_fired = False
        for _ in range(max_new_tokens):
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
                in_think = ("<think>" in full_dec and "</think>" not in full_dec)
                just_closed_think = ("</think>" in chunk_txt and not closed_think_fired)
                at_sent = chunk_txt.rstrip().endswith((".", "!", "?", "\n"))
                if just_closed_think or (beat_tok_count >= beat_tokens and at_sent) or beat_tok_count >= beat_tokens * 2:
                    if chunk_txt.strip():
                        tag = "end-of-think" if just_closed_think else ("thinking" if in_think else "answering")
                        if just_closed_think:
                            closed_think_fired = True
                        on_beat(chunk_txt.strip(), tag)
                        beat_start_char = len(full_dec)
                        beat_tok_count = 0
            out = self.subj(input_ids=torch.tensor([[nxt]], device=self.device), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            lg = out.logits[0, -1].float()
        reply = self.tok_x.decode(gen_ids, skip_special_tokens=True).strip()
        if on_beat is not None and beat_tokens > 0 and beat_tok_count >= 12:
            tail = reply[beat_start_char:].strip()
            if tail:
                on_beat(tail, "final")
        self.messages.append({"role": "assistant", "content": reply})
        return reply

    @torch.no_grad()
    def probe_binary(self, opt_a: str, opt_b: str, question: str) -> Dict[str, float]:
        if not self.moments_px:
            raise ValueError("No moments ingested yet.")
        ta = self.tok_y.encode(" " + opt_a.strip(), add_special_tokens=False)[0]
        tb = self.tok_y.encode(" " + opt_b.strip(), add_special_tokens=False)[0]
        qt = torch.tensor([self.tok_y.encode(question.rstrip() + "\nAnswer:", add_special_tokens=False)], device=self.device)
        lg0, _, _ = self.aud.forward_with_kv(qt, self.kby, self.vby, new_pos_start=1)
        m0 = float(lg0[0, -1, ta].float() - lg0[0, -1, tb].float())

        def score(use_rand_q: bool) -> float:
            kv_ext = self._map_kv(self.moments_px, self.cal, self.aud, use_rand_q=use_rand_q, out_dtype=self.out_dtype)
            Me = kv_ext[0][0].shape[2]
            sk = [torch.cat([self.kby[l], kv_ext[0][l]], dim=2) for l in range(self.aud.num_layers)]
            sv = [torch.cat([self.vby[l], kv_ext[1][l]], dim=2) for l in range(self.aud.num_layers)]
            lg, _, _ = self.aud.forward_with_kv(qt, sk, sv, new_pos_start=1 + Me)
            return float(lg[0, -1, ta].float() - lg[0, -1, tb].float())

        m_int, m_rq = score(False), score(True)
        return {
            "opt_a": opt_a.strip(), "opt_b": opt_b.strip(),
            "prior_margin": m0, "intact_raw": m_int,
            "intact_prior_subtracted": m_int - m0,
            "randomQ_prior_subtracted": m_rq - m0,
        }


def run_turn(engine, user_input: str, state: Dict[str, object], use_color: bool = True) -> None:
    if "||" in user_input:
        ctx, q = [p.strip() for p in user_input.split("||", 1)]
        if isinstance(engine, DualStreamEngineInstruct):
            engine.ingest_segment(ctx, role="system")
            engine.ingest_segment(q, role="user")
        else:
            engine.ingest_segment(ctx)
            engine.ingest_segment(q)
        answer_suffix = "\nAnswer:"
    else:
        engine.ingest_segment(user_input.strip())
        answer_suffix = "\nAnswer:" if user_input.strip().endswith("?") else "\n"

    n_mom = len(engine.moments_px)
    stem = str(state["stem"])
    gamma = float(state["gamma"])
    mode = str(state["mode"])
    comp_tokens = int(state.get("comp_tokens", 120))
    beat_tokens = int(state.get("beat_tokens", 36))
    beat_comp_tokens = int(state.get("beat_comp_tokens", 72))

    # Stream 1: Initial Prompt-Intake Comprehension Stream (Auditor sitting inside bottleneck — ZERO raw prompt tokens!)
    hdr1 = _ansi("1;36", f"\n[COMPREHENSION | Prompt Intake | {n_mom} moment(s), γ={gamma:.2f}, zero raw tokens]", use_color)
    print(hdr1)
    print(_ansi("36", f"  {stem} ", use_color), end="", flush=True)
    engine.stream_comprehension(
        stem, gamma=gamma, min_new_tokens=min(24, comp_tokens), max_new_tokens=comp_tokens,
        use_rand_q=False, on_token=lambda s: print(_ansi("36", s, use_color), end="", flush=True),
    )
    print("", flush=True)

    if state["compare"]:
        print(_ansi("90", f"  [random_Q control] {stem} ", use_color), end="", flush=True)
        engine.stream_comprehension(
            stem, gamma=gamma, min_new_tokens=min(18, comp_tokens), max_new_tokens=min(72, comp_tokens),
            use_rand_q=True, on_token=lambda s: print(_ansi("90", s, use_color), end="", flush=True),
        )
        print("", flush=True)

    # Stream 2: Live Subject Output interleaved with Continuing Comprehension Beats!
    beat_idx = [0]
    beat_stem = STEM_PRESETS["continue"] if stem == STEM_PRESETS["general"] else stem

    def _on_thought_beat(chunk_text: str, tag: str) -> None:
        beat_idx[0] += 1
        engine.ingest_thought_chunk(chunk_text)
        m_now = len(engine.moments_px)
        print("", flush=True)
        print(_ansi("1;36", f"  ↳ [COMPREHENSION BEAT {beat_idx[0]} | {tag} | {m_now} moment(s)]", use_color))
        print(_ansi("36", f"    {beat_stem} ", use_color), end="", flush=True)
        engine.stream_comprehension(
            beat_stem, gamma=gamma, min_new_tokens=min(18, beat_comp_tokens), max_new_tokens=beat_comp_tokens,
            use_rand_q=False, on_token=lambda s: print(_ansi("36", s, use_color), end="", flush=True),
        )
        print("", flush=True)
        if state["compare"]:
            print(_ansi("90", f"    [random_Q] {beat_stem} ", use_color), end="", flush=True)
            engine.stream_comprehension(
                beat_stem, gamma=gamma, min_new_tokens=min(14, beat_comp_tokens), max_new_tokens=min(48, beat_comp_tokens),
                use_rand_q=True, on_token=lambda s: print(_ansi("90", s, use_color), end="", flush=True),
            )
            print("", flush=True)
        if tag != "final":
            print(_ansi("1;32", "  [SUBJECT CONTINUES] ", use_color), end="", flush=True)

    hdr2 = _ansi("1;32", f"\n[SUBJECT OUTPUT | mode={mode}, beats={'every ~' + str(beat_tokens) + ' tok' if beat_tokens > 0 else 'off'}]", use_color)
    print(hdr2)
    print("  ", end="", flush=True)
    max_sub_toks = int(state.get("max_new_tokens", 320 if isinstance(engine, DualStreamEngineInstruct) else 120))
    engine.stream_subject_output(
        answer_suffix, mode=mode, max_new_tokens=max_sub_toks,
        beat_tokens=beat_tokens,
        on_token=lambda s: print(s, end="", flush=True),
        on_beat=_on_thought_beat if beat_tokens > 0 else None,
    )
    print("\n", flush=True)


def main():
    ap = argparse.ArgumentParser(description="See What I See — Interactive Dual-Stream Chat CLI")
    ap.add_argument("--preset", type=str, choices=["base", "instruct"], default="base", help="base (0.6B-Base + 0.5B Q_mom, ready now) | instruct (/gpt/hf/Qwen3-0.6B Instruct + <think>)")
    ap.add_argument("--bundle-dir", type=str, default=str(SWIS_DIR / "results/chat_qwen3_06b_instruct"), help="Bundle directory for --preset instruct")
    ap.add_argument("--no-think", action="store_true", help="Disable Qwen3 <think> blocks in --preset instruct")
    ap.add_argument("--gamma", type=float, default=0.8, help="plaus-CDG contrastive strength (default 0.8)")
    ap.add_argument("--stem", type=str, default="general", help="Preset (general|rule|bias|entity) or custom prompt stem")
    ap.add_argument("--mode", type=str, choices=["open", "walled"], default="open", help="Subject answer mode")
    ap.add_argument("--compare", action="store_true", help="Also print random_Q control narration")
    ap.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Max tokens for Subject output (default: 320 for instruct, 120 for base)")
    ap.add_argument("--comp-tokens", type=int, default=120, help="Max tokens for initial Comprehension narration (default 120)")
    ap.add_argument("--beat-tokens", type=int, default=36, help="Subject token chunk size per continuing Comprehension beat (0 = disable continuing beats, default 36)")
    ap.add_argument("--beat-comp-tokens", type=int, default=72, help="Max tokens for each continuing Comprehension beat (default 72)")
    ap.add_argument("--calib-anchors", type=int, default=6720, help="MiniPile anchors for one-time Q_l^mom calibration")
    ap.add_argument("--oneshot", type=str, default=None, help="Run a single non-interactive turn and exit")
    args = ap.parse_args()

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda")
    if args.preset == "instruct":
        engine = DualStreamEngineInstruct(device, Path(args.bundle_dir), enable_thinking=not args.no_think)
    else:
        cache_qmom = SWIS_DIR / "results/s2d_moment_manifold_procrustes/qmom_c4_cache.pt"
        engine = DualStreamEngine06B(device, cache_qmom, calib_anchors=args.calib_anchors)

    state = {
        "gamma": args.gamma,
        "stem": STEM_PRESETS.get(args.stem, args.stem),
        "mode": args.mode,
        "compare": args.compare,
        "max_new_tokens": args.max_new_tokens if args.max_new_tokens is not None else (320 if args.preset == "instruct" else 120),
        "comp_tokens": args.comp_tokens,
        "beat_tokens": args.beat_tokens,
        "beat_comp_tokens": args.beat_comp_tokens,
    }
    use_color = not args.no_color

    if args.oneshot:
        run_turn(engine, args.oneshot, state, use_color=use_color)
        return

    print(_ansi("1;35", "\n=== See What I See — Dual-Stream Bottleneck Chat ===", use_color))
    if args.preset == "instruct":
        think_lbl = "no-think" if args.no_think else "<think> ON"
        print(f"Subject: Qwen3-0.6B Instruct C4 ({think_lbl})  |  Auditor: Frozen Qwen3-0.6B Q_l^mom (zero raw tokens)")
    else:
        print("Subject: Qwen3-0.6B-Base C4  |  Auditor: Qwen2.5-0.5B Full-FT Q_l^mom (100% frozen, zero raw tokens)")
    print("Tip: Use 'Context || Question' to pack Context into walled moment M_1 and Question into M_2.")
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
                "  <text>                     Ingest text as moment + show Comprehension & continuing beats\n"
                "  <ctx> || <question>        Pack <ctx> -> M_1 and <question> -> M_2\n"
                "  :probe A | B | <question>  Prior-subtracted causal log-odds directly from bottleneck\n"
                "  :stem <general|continue|rule|bias|entity|custom text>\n"
                "  :gamma <float>             Adjust contrastive guidance (e.g. :gamma 0.8)\n"
                "  :comp-tokens <int>         Set max tokens for initial Comprehension narration\n"
                "  :beats <int>               Set Subject tokens per continuing Comprehension beat (0 = off)\n"
                "  :mode <open|walled>        Toggle Subject open-KV vs walled-moment generation\n"
                "  :compare                   Toggle random_Q control narration\n"
                "  :clear                     Reset moment memory\n"
            )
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
