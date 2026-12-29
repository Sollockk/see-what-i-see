#!/usr/bin/env python3
"""
Stage 1c — Markov Running-Present Concentration ("See What I See")

Tests the two exact structural fixes diagnosed by Stage 1b's honest falsifier F-S1B:
  1. Markov Rolling Moment-Drop (p_markov = 0.5, K_max = 4):
     Drops earlier moments M_0..M_{c-1} at random chunk boundaries so EVERY write act M_c
     must be ready to absorb what still matters from M_{c-1} + chunk_c into ONE single
     concentrated running-present bottleneck!
  2. Full-Rank Born-Zero Gated Top-Down Bridge (C4 vs C3):
     x_write = e_write + tanh(alpha_td) * (g_td * RMSMatch(h_top_end, embed_rms))
     Zero low-rank bottleneck (full D = 1024 rank!), born-zero at alpha_td = 0.0!
  3. Light Open-KV Fluency Anchor (every 4th step, weight = 0.25) to lock in full-context
     margins (U3_hidden_cue = +2.40) and open-context MiniPile fluency (openΔ < +0.05).

Controlled Arms evaluated strictly zero-shot in pure IEEE-754 fp32:
  - S0_stock             : Untouched Qwen/Qwen3-0.6B-Base
  - C1_append_ref        : Loaded from Stage 1b (append-only baseline, 400 steps)
  - C3_markov_plain      : Markov rolling drop (p=0.5) + plain e_write (1,024 params)
  - C4_markov_fullrank_td: Markov rolling drop (p=0.5) + full-rank gated top-down bridge (2,049 params)
"""

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import (  # noqa: E402
    TwinWorldPair,
    build_twin_probes,
    compute_ccr,
    paired_diff,
    summarize,
)
from s1a_concentration_probe import compute_geometry_metrics  # noqa: E402
from s1b_trained_concentration import (  # noqa: E402
    BIAS_GRID,
    CORPUS_CACHE_PATH,
    ConcentrationWriteParams,
    compute_teacher_targets,
    native_qwen3_forward,
)


# ---------------------------------------------------------------------------
# Full-Rank Born-Zero Gated Top-Down Write Params (C3 vs C4)
# ---------------------------------------------------------------------------

class MarkovWriteParams(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        init_write: torch.Tensor,
        embed_rms: float,
        use_topdown: bool = False,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embed_rms = float(embed_rms)
        self.use_topdown = bool(use_topdown)
        self.e_write = nn.Parameter(init_write.detach().float().clone())
        if self.use_topdown:
            self.alpha_td = nn.Parameter(torch.zeros(1, dtype=torch.float32))
            self.g_td = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        else:
            self.alpha_td = None
            self.g_td = None

    def make_write_emb(
        self,
        batch_size: int,
        dtype: torch.dtype,
        h_top_end: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = self.e_write.to(dtype=dtype).view(1, 1, self.hidden_size).expand(batch_size, 1, self.hidden_size)
        if self.use_topdown and h_top_end is not None:
            hf = h_top_end.float()
            rms = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            h_matched = hf * (self.embed_rms / rms)
            delta = torch.tanh(self.alpha_td) * (self.g_td.view(1, 1, -1) * h_matched)
            return base + delta.to(dtype=dtype)
        return base


# ---------------------------------------------------------------------------
# Streaming Forward with Markov Rolling Moment-Drop
# ---------------------------------------------------------------------------

def stream_markov_forward(
    model: nn.Module,
    write_params: MarkovWriteParams,
    seq_ids: torch.Tensor,         # [B, T]
    bos_id: int,
    *,
    chunk_size: int = 16,
    p_markov: float = 0.5,
    k_max: int = 4,
    rng: Optional[random.Random] = None,
    always_markov: bool = False,
    always_append: bool = False,
    use_ckpt: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Stream seq_ids in chunks of chunk_size.
    After chunk c writes M_c:
      - If always_markov or (not always_append and rng.random() < p_markov):
          store becomes ONLY [BOS, M_c] (Markov collapse — all prior moments dropped!)
      - Else:
          append M_c, capped to [BOS] + last k_max moments (or uncapped if always_append).
    """
    B, T = seq_ids.shape
    dev = seq_ids.device
    emb_fn = model.model.embed_tokens

    bos_t = torch.full((B, 1), bos_id, device=dev, dtype=torch.long)
    bos_x = emb_fn(bos_t)
    _, bos_K, bos_V = native_qwen3_forward(model, bos_x, None, None, new_pos_start=0)
    store_K, store_V = bos_K, bos_V

    chunk_logits = []
    n_chunks = T // chunk_size
    assert T % chunk_size == 0

    for c_idx in range(n_chunks):
        toks_c = seq_ids[:, c_idx * chunk_size:(c_idx + 1) * chunk_size]
        x_c = emb_fn(toks_c)
        M = int(store_K.shape[3])

        if not write_params.use_topdown:
            w_emb = write_params.make_write_emb(B, x_c.dtype, h_top_end=None)
            x_cat = torch.cat([x_c, w_emb], dim=1)

            def _step_c3(xc, sk, sv, m_pos=M):
                hn, ko, vo = native_qwen3_forward(model, xc, sk, sv, new_pos_start=m_pos)
                return hn[:, :-1, :], ko[:, :, :, -1:, :], vo[:, :, :, -1:, :]

            if use_ckpt and torch.is_grad_enabled():
                hn_c, kw, vw = grad_checkpoint(_step_c3, x_cat, store_K, store_V, use_reentrant=False)
            else:
                hn_c, kw, vw = _step_c3(x_cat, store_K, store_V)
        else:
            erms = write_params.embed_rms

            def _step_c4(xc, sk, sv, ew, a_td, g_td, m_pos=M, c_len=chunk_size, e_rms=erms):
                hn_c, kc, vc = native_qwen3_forward(model, xc, sk, sv, new_pos_start=m_pos)
                hf = hn_c[:, -1:, :].float()
                rms = hf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
                h_m = hf * (e_rms / rms)
                delta = torch.tanh(a_td) * (g_td.view(1, 1, -1) * h_m)
                x_w = ew.to(dtype=xc.dtype).view(1, 1, -1).expand(xc.shape[0], 1, -1) + delta.to(dtype=xc.dtype)
                sk_all = torch.cat([sk, kc], dim=3)
                sv_all = torch.cat([sv, vc], dim=3)
                _, kw, vw = native_qwen3_forward(model, x_w, sk_all, sv_all, new_pos_start=m_pos + c_len)
                return hn_c, kw, vw

            if use_ckpt and torch.is_grad_enabled():
                hn_c, kw, vw = grad_checkpoint(
                    _step_c4,
                    x_c, store_K, store_V,
                    write_params.e_write, write_params.alpha_td, write_params.g_td,
                    use_reentrant=False,
                )
            else:
                hn_c, kw, vw = _step_c4(
                    x_c, store_K, store_V,
                    write_params.e_write, write_params.alpha_td, write_params.g_td,
                )

        chunk_logits.append(model.lm_head(hn_c))

        # Store update: Markov drop vs rolling append
        do_drop = always_markov or ((not always_append) and (rng is not None) and (rng.random() < p_markov))
        if do_drop:
            store_K = torch.cat([bos_K, kw], dim=3)
            store_V = torch.cat([bos_V, vw], dim=3)
        else:
            store_K = torch.cat([store_K, kw], dim=3)
            store_V = torch.cat([store_V, vw], dim=3)
            if (not always_append) and (store_K.shape[3] > 1 + k_max):
                store_K = torch.cat([bos_K, store_K[:, :, :, -k_max:, :]], dim=3)
                store_V = torch.cat([bos_V, store_V[:, :, :, -k_max:, :]], dim=3)

    return torch.cat(chunk_logits, dim=1), store_K, store_V


# ---------------------------------------------------------------------------
# Blocking C0 Verification Checks (Including Markov Chain Grad & B=8 VRAM!)
# ---------------------------------------------------------------------------

def run_s1c_c0_checks(model: nn.Module, tokenizer, device: torch.device) -> Dict[str, object]:
    model.eval()
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)
    emb_w = model.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    init_w = emb_w[nl_id].float().clone()
    D = model.config.hidden_size

    sample = tokenizer.encode("Elena studied the brass compass in silence. Marcus repaired the iron lantern. She placed it inside the cedar drawer before dawn.", add_special_tokens=False)
    seq_48 = torch.tensor([(sample * 4)[:48]], device=device, dtype=torch.long)

    # 1. Stock parity
    with torch.no_grad():
        full_ids = torch.tensor([[bos_id] + sample], device=device, dtype=torch.long)
        ref_lg = model(input_ids=full_ids, use_cache=False).logits[0, -1].float()
        hn, _, _ = native_qwen3_forward(model, model.model.embed_tokens(full_ids), None, None, new_pos_start=0)
        stock_parity_err = float((ref_lg - model.lm_head(hn)[0, -1].float()).abs().max().item())

    # 2. C4 born-zero == C3 parity + zero write leak into chunk 0
    c3 = MarkovWriteParams(D, init_w, embed_rms, use_topdown=False).to(device)
    c4 = MarkovWriteParams(D, init_w, embed_rms, use_topdown=True).to(device)
    with torch.no_grad():
        lg3, k3, v3 = stream_markov_forward(model, c3, seq_48, bos_id, chunk_size=16, always_markov=True, use_ckpt=False)
        lg4, k4, v4 = stream_markov_forward(model, c4, seq_48, bos_id, chunk_size=16, always_markov=True, use_ckpt=False)
        c4_born_zero_err = float(max((lg3 - lg4).abs().max().item(), (k3 - k4).abs().max().item(), (v3 - v4).abs().max().item()))

        c3_p = copy.deepcopy(c3)
        c3_p.e_write.data += 10.0
        lg3_p, _, _ = stream_markov_forward(model, c3_p, seq_48, bos_id, chunk_size=16, always_markov=True, use_ckpt=False)
        no_write_leak_err = float((lg3[:, :16, :] - lg3_p[:, :16, :]).abs().max().item())

    # 3. End-to-end Markov chain gradient test:
    # Loss ONLY on chunk 2 (indices 32..47), where M_0 was DROPPED after chunk 1!
    # Gradient must flow chunk 2 -> M_1 -> M_0 -> alpha_td & e_write!
    for p in model.parameters():
        p.requires_grad_(False)
    for p in c4.parameters():
        p.requires_grad_(True)
    lg_g, _, _ = stream_markov_forward(model, c4, seq_48, bos_id, chunk_size=16, always_markov=True, use_ckpt=True)
    loss_c2 = lg_g[:, 32:, :].pow(2).mean()
    loss_c2.backward()
    grad_ew = float(c4.e_write.grad.norm().item()) if c4.e_write.grad is not None else 0.0
    grad_alpha = float(c4.alpha_td.grad.norm().item()) if c4.alpha_td.grad is not None else 0.0
    c4.zero_grad()

    passed = (
        stock_parity_err < 1e-4
        and c4_born_zero_err < 1e-4
        and no_write_leak_err == 0.0
        and grad_ew > 0.0
        and grad_alpha > 0.0
    )
    return {
        "passed": passed,
        "embed_rms": round(embed_rms, 5),
        "stock_parity_err": stock_parity_err,
        "c4_born_zero_err": c4_born_zero_err,
        "no_write_leak_err": no_write_leak_err,
        "markov_grad_ew": grad_ew,
        "markov_grad_alpha": grad_alpha,
    }


# ---------------------------------------------------------------------------
# Training Loop (Markov Rolling Drop + Periodic Open-KV Fluency Anchor)
# ---------------------------------------------------------------------------

def train_markov_arm(
    arm_name: str,
    use_topdown: bool,
    train_stream: List[int],
    teacher: nn.Module,
    tokenizer,
    device: torch.device,
    *,
    steps: int = 400,
    batch_size: int = 4,
    grad_accum: int = 2,
    seq_len: int = 256,
    chunk_size: int = 16,
    p_markov: float = 0.5,
    k_max: int = 4,
    anchor_every: int = 4,
    anchor_weight: float = 0.25,
    lr_cortex: float = 2e-5,
    lr_act: float = 2e-3,
    seed: int = 20261228,
) -> Tuple[nn.Module, MarkovWriteParams, Dict[str, object]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B-Base",
        dtype=torch.bfloat16,
        local_files_only=True,
    ).to(device)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)

    emb_w = model.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    init_w = emb_w[nl_id].float().clone()
    write_params = MarkovWriteParams(
        model.config.hidden_size, init_w, embed_rms, use_topdown=use_topdown
    ).to(device)

    opt = torch.optim.AdamW(
        [
            {"params": list(model.parameters()), "lr": lr_cortex, "weight_decay": 0.01},
            {"params": list(write_params.parameters()), "lr": lr_act, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    def lr_mult(step: int) -> float:
        warmup = 25
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    max_start = len(train_stream) - seq_len - 2
    history = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n--- Training {arm_name} (td={use_topdown}, p_markov={p_markov}, steps={steps}, B={batch_size}x{grad_accum}, T={seq_len}) ---",
        flush=True,
    )
    for step in range(steps):
        mult = lr_mult(step)
        opt.param_groups[0]["lr"] = lr_cortex * mult
        opt.param_groups[1]["lr"] = lr_act * mult

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        anc_val = 0.0
        r_num_acc = 0.0
        r_den_acc = 0.0

        for acc_i in range(grad_accum):
            starts = [rng.randint(0, max_start) for _ in range(batch_size)]
            batch_ids = torch.tensor(
                [train_stream[s:s + seq_len] for s in starts],
                device=device,
                dtype=torch.long,
            )

            log_p_full, p_full, kl_fl = compute_teacher_targets(teacher, batch_ids, bos_id, chunk_size=chunk_size)
            w_m = 0.15 + 0.85 * (kl_fl / (kl_fl.mean(dim=-1, keepdim=True) + 1e-6))

            logits_st, _, _ = stream_markov_forward(
                model, write_params, batch_ids, bos_id,
                chunk_size=chunk_size, p_markov=p_markov, k_max=k_max, rng=rng, use_ckpt=True,
            )
            log_p_st = F.log_softmax(logits_st[:, :-1, :].float(), dim=-1)
            kl_fs = (p_full * (log_p_full - log_p_st)).sum(dim=-1)
            loss = (w_m * kl_fs).mean()

            # Light Open-KV fluency anchor every anchor_every steps (128-tok prefix, first microbatch)
            if anchor_every > 0 and (step % anchor_every == 0) and acc_i == 0:
                pref = batch_ids[:, :128]
                bos_col = torch.full((batch_size, 1), bos_id, device=device, dtype=torch.long)
                open_in = torch.cat([bos_col, pref], dim=1)
                open_x = model.model.embed_tokens(open_in)

                def _open_fwd(ox):
                    hn, _, _ = native_qwen3_forward(model, ox, None, None, new_pos_start=0)
                    return hn[:, 1:-1, :]

                hn_open = grad_checkpoint(_open_fwd, open_x, use_reentrant=False)
                lg_open = model.lm_head(hn_open).float()
                log_p_open = F.log_softmax(lg_open, dim=-1)
                kl_anc = (p_full[:, :127, :] * (log_p_full[:, :127, :] - log_p_open)).sum(dim=-1).mean()
                loss = loss + anchor_weight * kl_anc
                anc_val = float(kl_anc.item())

            (loss / float(grad_accum)).backward()
            step_loss += float(loss.item()) / float(grad_accum)

            with torch.no_grad():
                mask_after_c0 = torch.zeros_like(kl_fl)
                mask_after_c0[:, chunk_size - 1:] = 1.0
                r_num_acc += (kl_fl * kl_fs * mask_after_c0).sum().item()
                r_den_acc += (kl_fl * kl_fl * mask_after_c0).sum().item()
            del log_p_full, p_full, kl_fl, logits_st, log_p_st, kl_fs, loss

        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(write_params.parameters()), 1.0)
        opt.step()

        if step in (0, 49, 99, 199, 299, steps - 1):
            with torch.no_grad():
                r_batch = 1.0 - (r_num_acc / max(r_den_acc, 1e-8))
                a_td = float(torch.tanh(write_params.alpha_td).item()) if use_topdown else 0.0
                g_rms = float(write_params.g_td.pow(2).mean().sqrt().item()) if use_topdown else 0.0
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
            rec = {
                "step": step + 1,
                "loss": round(step_loss, 4),
                "r_batch": round(r_batch, 4),
                "anc_kl": round(anc_val, 4),
                "tanh_alpha_td": round(a_td, 4),
                "g_td_rms": round(g_rms, 4),
                "vram_gb": round(vram_gb, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  step {step+1:3d}/{steps} | loss={rec['loss']:.4f} | r_batch={rec['r_batch']:+.3f} "
                f"| tanh(a_td)={rec['tanh_alpha_td']:+.4f} g_rms={rec['g_td_rms']:.3f} | vram={rec['vram_gb']:.1f}GB | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    del opt
    gc.collect()
    torch.cuda.empty_cache()

    model.eval().float()
    for p in model.parameters():
        p.requires_grad_(False)
    write_params.eval()

    return model, write_params, {"elapsed_sec": round(time.time() - t0, 2), "history": history}


# ---------------------------------------------------------------------------
# Zero-Shot Evaluation (MiniPile Append + Strict Markov + Twin-World + Tug + Geom)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_minipile_both_modes(
    model: nn.Module,
    write_params,
    teacher_fp32: nn.Module,
    mp_guard_docs: List,
    bos_id: int,
    device: torch.device,
    chunk_size: int = 16,
    n_docs: int = 32,
    doc_len: int = 256,
) -> Dict[str, float]:
    kfs_app, kfs_mkv, kfl_all = [], [], []
    open_arm, open_ref = [], []

    for doc in mp_guard_docs[:n_docs]:
        flat = [t for seg in doc for t in seg] if isinstance(doc[0], list) else list(doc)
        seq = torch.tensor([flat[:doc_len]], device=device, dtype=torch.long)

        full_in = torch.cat([torch.tensor([[bos_id]], device=device), seq], dim=1)
        lg_arm_o = model(input_ids=full_in, use_cache=False).logits[:, :-1, :].float()
        lg_ref_o = teacher_fp32(input_ids=full_in, use_cache=False).logits[:, :-1, :].float()
        open_arm.append(float(F.cross_entropy(lg_arm_o.reshape(-1, lg_arm_o.size(-1)), seq.reshape(-1)).item()))
        open_ref.append(float(F.cross_entropy(lg_ref_o.reshape(-1, lg_ref_o.size(-1)), seq.reshape(-1)).item()))

        log_p_full, p_full, kl_fl = compute_teacher_targets(teacher_fp32, seq, bos_id, chunk_size=chunk_size)

        # Append mode (all prior moments kept)
        lg_app, _, _ = stream_markov_forward(model, write_params, seq, bos_id, chunk_size=chunk_size, always_append=True, use_ckpt=False)
        kl_app = (p_full * (log_p_full - F.log_softmax(lg_app[:, :-1, :].float(), dim=-1))).sum(dim=-1).clamp_min(0.0)

        # Strict Markov 1-moment mode (ONLY latest M_{c-1} kept!)
        lg_mkv, _, _ = stream_markov_forward(model, write_params, seq, bos_id, chunk_size=chunk_size, always_markov=True, use_ckpt=False)
        kl_mkv = (p_full * (log_p_full - F.log_softmax(lg_mkv[:, :-1, :].float(), dim=-1))).sum(dim=-1).clamp_min(0.0)

        kfs_app.append(kl_app[0, chunk_size - 1:].cpu().numpy())
        kfs_mkv.append(kl_mkv[0, chunk_size - 1:].cpu().numpy())
        kfl_all.append(kl_fl[0, chunk_size - 1:].cpu().numpy())

    kfl = np.concatenate(kfl_all)
    ka = np.concatenate(kfs_app)
    km = np.concatenate(kfs_mkv)
    thr = float(np.quantile(kfl, 0.90))
    t10 = kfl >= thr

    def r_fn(ks, mask=None):
        if mask is None:
            return float(1.0 - np.sum(kfl * ks) / max(np.sum(kfl * kfl), 1e-12))
        return float(1.0 - np.sum(kfl[mask] * ks[mask]) / max(np.sum(kfl[mask] * kfl[mask]), 1e-12))

    return {
        "r_matter_append": r_fn(ka),
        "r_t10_append": r_fn(ka, t10),
        "r_matter_markov1": r_fn(km),
        "r_t10_markov1": r_fn(km, t10),
        "open_nll_arm": float(np.mean(open_arm)),
        "open_nll_ref": float(np.mean(open_ref)),
        "open_delta": float(np.mean(open_arm) - np.mean(open_ref)),
    }


@torch.no_grad()
def write_one_moment_markov(
    model: nn.Module,
    write_params: MarkovWriteParams,
    x_clause: torch.Tensor,
    store_K: torch.Tensor,
    store_V: torch.Tensor,
    return_all_hiddens: bool = False,
):
    M = int(store_K.shape[3])
    C = int(x_clause.shape[1])
    if not write_params.use_topdown:
        w_emb = write_params.make_write_emb(1, x_clause.dtype, h_top_end=None)
        x_cat = torch.cat([x_clause, w_emb], dim=1)
        out = native_qwen3_forward(model, x_cat, store_K, store_V, new_pos_start=M, return_all_hiddens=return_all_hiddens)
        if return_all_hiddens:
            _, ko, vo, ah = out
            return ko[:, :, :, -1:, :], vo[:, :, :, -1:, :], [h[0, -1, :].detach() for h in ah]
        _, ko, vo = out
        return ko[:, :, :, -1:, :], vo[:, :, :, -1:, :], None
    else:
        hn_c, kc, vc = native_qwen3_forward(model, x_clause, store_K, store_V, new_pos_start=M)
        x_w = write_params.make_write_emb(1, x_clause.dtype, h_top_end=hn_c[:, -1:, :])
        sk_all = torch.cat([store_K, kc], dim=3)
        sv_all = torch.cat([store_V, vc], dim=3)
        out = native_qwen3_forward(model, x_w, sk_all, sv_all, new_pos_start=M + C, return_all_hiddens=return_all_hiddens)
        if return_all_hiddens:
            _, kw, vw, ah = out
            return kw, vw, [h[0, -1, :].detach() for h in ah]
        _, kw, vw = out
        return kw, vw, None


@torch.no_grad()
def eval_twin_world_markov(
    model: nn.Module,
    write_params: MarkovWriteParams,
    pairs: List[TwinWorldPair],
    device: torch.device,
    run_sweep: bool = True,
) -> Dict[str, object]:
    L = len(model.model.layers)
    mid = L // 2
    emb = model.model.embed_tokens

    metrics = {k: [] for k in ["full", "1mom_walled", "1mom_low", "1mom_up", "2mom_walled", "1mom_direct", "tug_same0", "tug_opp0"]}
    world_acc = {k: [] for k in ["full", "1mom_walled", "2mom_walled", "1mom_direct"]}
    sweep_same = {b: [] for b in BIAS_GRID}
    sweep_opp = {b: [] for b in BIAS_GRID}
    geom_m2_a, geom_m2_b = [], []

    for pair in pairs:
        x_bos = emb(torch.tensor([pair.bos_ids], device=device))
        x_s1a = emb(torch.tensor([pair.s1_a_ids], device=device))
        x_s2a = emb(torch.tensor([pair.s2_a_ids], device=device))
        x_s1b = emb(torch.tensor([pair.s1_b_ids], device=device))
        x_s2b = emb(torch.tensor([pair.s2_b_ids], device=device))
        x_q = emb(torch.tensor([pair.q_ids], device=device))

        _, k_bos, v_bos = native_qwen3_forward(model, x_bos, None, None, new_pos_start=0)
        _, k_s1a, v_s1a = native_qwen3_forward(model, x_s1a, k_bos, v_bos, new_pos_start=1)
        _, k_s1b, v_s1b = native_qwen3_forward(model, x_s1b, k_bos, v_bos, new_pos_start=1)
        k_bos_s1a, v_bos_s1a = torch.cat([k_bos, k_s1a], dim=3), torch.cat([v_bos, v_s1a], dim=3)
        k_bos_s1b, v_bos_s1b = torch.cat([k_bos, k_s1b], dim=3), torch.cat([v_bos, v_s1b], dim=3)

        _, k_s2af, v_s2af = native_qwen3_forward(model, x_s2a, k_bos_s1a, v_bos_s1a, new_pos_start=int(k_bos_s1a.shape[3]))
        _, k_s2bf, v_s2bf = native_qwen3_forward(model, x_s2b, k_bos_s1b, v_bos_s1b, new_pos_start=int(k_bos_s1b.shape[3]))
        k_full_a, v_full_a = torch.cat([k_bos_s1a, k_s2af], dim=3), torch.cat([v_bos_s1a, v_s2af], dim=3)
        k_full_b, v_full_b = torch.cat([k_bos_s1b, k_s2bf], dim=3), torch.cat([v_bos_s1b, v_s2bf], dim=3)

        # Walled Markov pipeline: S1 -> M1 (drop raw S1); [BOS, M1] + S2 -> M2 (drop M1 & raw S2)
        km1_a, vm1_a, _ = write_one_moment_markov(model, write_params, x_s1a, k_bos, v_bos)
        km1_b, vm1_b, _ = write_one_moment_markov(model, write_params, x_s1b, k_bos, v_bos)
        km2_a, vm2_a, hm2_a = write_one_moment_markov(
            model, write_params, x_s2a, torch.cat([k_bos, km1_a], dim=3), torch.cat([v_bos, vm1_a], dim=3), return_all_hiddens=True
        )
        km2_b, vm2_b, hm2_b = write_one_moment_markov(
            model, write_params, x_s2b, torch.cat([k_bos, km1_b], dim=3), torch.cat([v_bos, vm1_b], dim=3), return_all_hiddens=True
        )
        geom_m2_a.append(hm2_a)
        geom_m2_b.append(hm2_b)

        km12_a, vm12_a, _ = write_one_moment_markov(model, write_params, torch.cat([x_s1a, x_s2a], dim=1), k_bos, v_bos)
        km12_b, vm12_b, _ = write_one_moment_markov(model, write_params, torch.cat([x_s1b, x_s2b], dim=1), k_bos, v_bos)

        def q_margin(sk, sv, tid, fid, depth_mask=None, bias_cols=None, bias_val=0.0) -> float:
            hn, _, _ = native_qwen3_forward(
                model, x_q, sk, sv, new_pos_start=int(sk.shape[3]),
                depth_keep_mask=depth_mask, store_bias_cols=bias_cols, store_bias_val=bias_val,
            )
            lg = model.lm_head(hn)[0, -1].float()
            return float(lg[tid].item() - lg[fid].item())

        pw = {k: [] for k in metrics}
        pw_s = {b: [] for b in BIAS_GRID}
        pw_o = {b: [] for b in BIAS_GRID}
        s1_cols = list(range(1, int(k_bos_s1a.shape[3])))

        worlds = [
            (k_full_a, v_full_a, k_bos_s1a, v_bos_s1a, km1_a, vm1_a, km2_a, vm2_a, km2_b, vm2_b, km12_a, vm12_a, pair.tok_a_id, pair.tok_b_id),
            (k_full_b, v_full_b, k_bos_s1b, v_bos_s1b, km1_b, vm1_b, km2_b, vm2_b, km2_a, vm2_a, km12_b, vm12_b, pair.tok_b_id, pair.tok_a_id),
        ]
        for kf, vf, ks1, vs1, km1, vm1, km2, vm2, km2_o, vm2_o, km12, vm12, tid, fid in worlds:
            v_full = q_margin(kf, vf, tid, fid)
            sk_1m, sv_1m = torch.cat([k_bos, km2], dim=3), torch.cat([v_bos, vm2], dim=3)
            v_1m = q_margin(sk_1m, sv_1m, tid, fid)
            v_lo = q_margin(sk_1m, sv_1m, tid, fid, depth_mask=(0, mid))
            v_hi = q_margin(sk_1m, sv_1m, tid, fid, depth_mask=(mid, L))
            v_2m = q_margin(torch.cat([k_bos, km1, km2], dim=3), torch.cat([v_bos, vm1, vm2], dim=3), tid, fid)
            v_1d = q_margin(torch.cat([k_bos, km12], dim=3), torch.cat([v_bos, vm12], dim=3), tid, fid)

            sk_same, sv_same = torch.cat([ks1, km2], dim=3), torch.cat([vs1, vm2], dim=3)
            sk_opp, sv_opp = torch.cat([ks1, km2_o], dim=3), torch.cat([vs1, vm2_o], dim=3)
            v_ts0 = q_margin(sk_same, sv_same, tid, fid)
            v_to0 = q_margin(sk_opp, sv_opp, tid, fid)

            pw["full"].append(v_full)
            pw["1mom_walled"].append(v_1m)
            pw["1mom_low"].append(v_lo)
            pw["1mom_up"].append(v_hi)
            pw["2mom_walled"].append(v_2m)
            pw["1mom_direct"].append(v_1d)
            pw["tug_same0"].append(v_ts0)
            pw["tug_opp0"].append(v_to0)
            for k, val in [("full", v_full), ("1mom_walled", v_1m), ("2mom_walled", v_2m), ("1mom_direct", v_1d)]:
                world_acc[k].append(1.0 if val > 0.0 else 0.0)

            if run_sweep:
                for db in BIAS_GRID:
                    if db == 0.0:
                        pw_s[db].append(v_ts0)
                        pw_o[db].append(v_to0)
                    else:
                        pw_s[db].append(q_margin(sk_same, sv_same, tid, fid, bias_cols=s1_cols, bias_val=-db))
                        pw_o[db].append(q_margin(sk_opp, sv_opp, tid, fid, bias_cols=s1_cols, bias_val=-db))

        for k in metrics:
            metrics[k].append(0.5 * (pw[k][0] + pw[k][1]))
        if run_sweep:
            for db in BIAS_GRID:
                sweep_same[db].append(0.5 * (pw_s[db][0] + pw_s[db][1]))
                sweep_opp[db].append(0.5 * (pw_o[db][0] + pw_o[db][1]))

    zeros = [0.0] * len(pairs)
    same0_m = float(np.mean(metrics["tug_same0"]))
    opp0_m = float(np.mean(metrics["tug_opp0"]))
    cdr_causal_0 = (same0_m - opp0_m) / (2.0 * same0_m) if abs(same0_m) > 1e-6 else float("nan")

    sweep_curve, db50, max_slope = None, None, 0.0
    if run_sweep:
        sweep_curve = []
        for db in BIAS_GRID:
            ms, mo = float(np.mean(sweep_same[db])), float(np.mean(sweep_opp[db]))
            cdr_abs = (ms - mo) / (2.0 * same0_m) if abs(same0_m) > 1e-6 else float("nan")
            cdr_rel = (ms - mo) / (2.0 * ms) if abs(ms) > 1e-6 else float("nan")
            sweep_curve.append({"delta_b": db, "tug_same": round(ms, 4), "tug_opp": round(mo, 4), "cdr_causal_abs": round(cdr_abs, 4), "cdr_causal_rel": round(cdr_rel, 4)})
        for i in range(len(sweep_curve) - 1):
            c0, c1 = sweep_curve[i]["cdr_causal_rel"], sweep_curve[i + 1]["cdr_causal_rel"]
            b0, b1 = sweep_curve[i]["delta_b"], sweep_curve[i + 1]["delta_b"]
            max_slope = max(max_slope, (c1 - c0) / (b1 - b0))
            if db50 is None and c0 <= 0.5 <= c1 and (c1 - c0) > 1e-6:
                db50 = b0 + (0.5 - c0) * (b1 - b0) / (c1 - c0)
        if db50 is None and sweep_curve[0]["cdr_causal_rel"] >= 0.5:
            db50 = 0.0

    geom = compute_geometry_metrics(geom_m2_a, geom_m2_b, L)
    raw_geom = geom.pop("raw")
    sum_m = {k: summarize(v) for k, v in metrics.items()}

    return {
        "n_pairs": len(pairs),
        "margins": sum_m,
        "world_acc": {k: float(np.mean(v)) for k, v in world_acc.items()},
        "ccr": {
            "1mom_walled": compute_ccr(metrics["1mom_walled"], metrics["full"], zeros),
            "2mom_walled": compute_ccr(metrics["2mom_walled"], metrics["full"], zeros),
            "1mom_direct": compute_ccr(metrics["1mom_direct"], metrics["full"], zeros),
        },
        "tug_causal": {
            "same0_mean": same0_m,
            "opp0_mean": opp0_m,
            "cdr_causal_0": cdr_causal_0,
            "same_minus_opp_0": paired_diff(metrics["tug_same0"], metrics["tug_opp0"]),
            "delta_b_50_rel": db50,
            "max_slope_rel": max_slope,
            "curve": sweep_curve,
        },
        "geometry_m2": geom,
        "raw_pair": {
            "1mom_walled": metrics["1mom_walled"],
            "2mom_walled": metrics["2mom_walled"],
            "1mom_direct": metrics["1mom_direct"],
            "tug_diff0": [a - b for a, b in zip(metrics["tug_same0"], metrics["tug_opp0"])],
            "snr_lower": raw_geom["snr_lower"],
            "snr_upper": raw_geom["snr_upper"],
            "global_cohesion": raw_geom["global_cohesion"],
        },
    }


def evaluate_arm(
    arm_name: str,
    model: nn.Module,
    write_params: MarkovWriteParams,
    teacher_fp32: nn.Module,
    probes: Dict[str, List[TwinWorldPair]],
    mp_guard_docs: List,
    bos_id: int,
    device: torch.device,
) -> Dict[str, object]:
    t0 = time.time()
    print(f"\n=== Zero-Shot Eval (fp32): {arm_name} ===", flush=True)
    mp = eval_minipile_both_modes(model, write_params, teacher_fp32, mp_guard_docs, bos_id, device)
    print(
        f"  [MiniPile 16:1] append R={mp['r_matter_append']:+.4f} (t10={mp['r_t10_append']:+.4f}) "
        f"| markov1 R={mp['r_matter_markov1']:+.4f} (t10={mp['r_t10_markov1']:+.4f}) "
        f"| openΔ={mp['open_delta']:+.4f}",
        flush=True,
    )
    fams = {}
    for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]:
        res = eval_twin_world_markov(model, write_params, probes[fam], device, run_sweep=(fam in ("U0_pronoun_id", "U3_hidden_cue")))
        fams[fam] = res
        mg, tc, gm = res["margins"], res["tug_causal"], res["geometry_m2"]
        print(
            f"  [{fam:18s}] full={mg['full']['mean']:+.2f} | "
            f"1m_wall={mg['1mom_walled']['mean']:+.2f}({res['world_acc']['1mom_walled']*100:4.1f}%,CCR={res['ccr']['1mom_walled']['ccr']:+.2f},lo={mg['1mom_low']['mean']:+.2f}/up={mg['1mom_up']['mean']:+.2f}) | "
            f"2m_wall={mg['2mom_walled']['mean']:+.2f}(CCR={res['ccr']['2mom_walled']['ccr']:+.2f}) | "
            f"1m_dir={mg['1mom_direct']['mean']:+.2f} | "
            f"CDR_c0={tc['cdr_causal_0']:+.3f}(z={tc['same_minus_opp_0']['z']:+.1f},db50={tc['delta_b_50_rel']}) | "
            f"SNR={gm['snr_lower']['mean']:.3f}/{gm['snr_upper']['mean']:.3f} gCos={gm['global_cohesion']['mean']:+.3f} PR={gm['pr_lower_mean']:.1f}/{gm['pr_upper_mean']:.1f}",
            flush=True,
        )
    return {"arm": arm_name, "minipile": mp, "families": fams, "eval_sec": round(time.time() - t0, 1)}


def main():
    parser = argparse.ArgumentParser(description="Stage 1c Markov Running-Present Concentration")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--p-markov", type=float, default=0.5)
    parser.add_argument("--k-max", type=int, default=4)
    parser.add_argument("--lr-cortex", type=float, default=2e-5)
    parser.add_argument("--lr-act", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--out-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1c_markov_concentration")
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
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    bos_id = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id)

    stock_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True).to(device)
    stock_fp32.eval()
    for p in stock_fp32.parameters():
        p.requires_grad_(False)

    c0 = run_s1c_c0_checks(stock_fp32, tokenizer, device)
    print("STAGE 1c C0 CHECKS:", json.dumps(c0), flush=True)
    if not c0["passed"]:
        raise RuntimeError(f"C0 FAILED: {c0}")
    if args.selftest_only:
        # Also verify B=8, T=256 training step VRAM fits cleanly on RTX 3090
        m_tmp = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16, local_files_only=True).to(device)
        m_tmp.train()
        emb_w = m_tmp.model.embed_tokens.weight.detach()
        erms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
        wp_tmp = MarkovWriteParams(m_tmp.config.hidden_size, emb_w[0].float(), erms, use_topdown=True).to(device)
        torch.cuda.reset_peak_memory_stats(device)
        dummy = torch.randint(10, 1000, (args.batch_size, args.seq_len), device=device, dtype=torch.long)
        lg, _, _ = stream_markov_forward(m_tmp, wp_tmp, dummy, bos_id, chunk_size=args.chunk_size, always_markov=True, use_ckpt=True)
        lg.pow(2).mean().backward()
        vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        print(f"B={args.batch_size}, T={args.seq_len} C4 peak VRAM (with stock_fp32 also loaded!): {vram:.2f} GB")
        print("STAGE 1c C0 SELFTEST PASSED.")
        return

    corpus = torch.load(CORPUS_CACHE_PATH, weights_only=False)
    train_stream = corpus["minipile_train_stream"]
    mp_guard_docs = corpus["mp_guard_docs"]
    probes = build_twin_probes(tokenizer)

    # Evaluate S0_stock & Stage 1b C1_append_ref (for exact apples-to-apples Markov1 & paired z!)
    emb_w = stock_fp32.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = tokenizer.encode("\n", add_special_tokens=False)[0]
    init_w = emb_w[nl_id].float().clone()
    s0_wp = MarkovWriteParams(stock_fp32.config.hidden_size, init_w, embed_rms, use_topdown=False).to(device)
    eval_s0 = evaluate_arm("S0_stock", stock_fp32, s0_wp, stock_fp32, probes, mp_guard_docs, bos_id, device)

    c1_ckpt_path = Path("experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1b_trained_concentration/C1_write_act.pt")
    eval_c1_ref = None
    if c1_ckpt_path.exists():
        ck = torch.load(c1_ckpt_path, map_location="cpu", weights_only=False)
        m_c1 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True)
        m_c1.load_state_dict({k: v.float() for k, v in ck["model"].items()})
        m_c1.to(device).eval()
        wp_c1 = MarkovWriteParams(m_c1.config.hidden_size, ck["write_params"]["e_write"].float(), embed_rms, use_topdown=False).to(device)
        eval_c1_ref = evaluate_arm("C1_append_ref", m_c1, wp_c1, stock_fp32, probes, mp_guard_docs, bos_id, device)
        del m_c1, wp_c1, ck
        gc.collect()
        torch.cuda.empty_cache()

    stock_fp32.cpu()
    torch.cuda.empty_cache()

    teacher_bf16 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16, local_files_only=True).to(device)
    teacher_bf16.eval()
    for p in teacher_bf16.parameters():
        p.requires_grad_(False)

    # Train C3_markov_plain
    m_c3, wp_c3, tr_c3 = train_markov_arm(
        "C3_markov_plain", False, train_stream, teacher_bf16, tokenizer, device,
        steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum, seq_len=args.seq_len, chunk_size=args.chunk_size,
        p_markov=args.p_markov, k_max=args.k_max, lr_cortex=args.lr_cortex, lr_act=args.lr_act, seed=args.seed,
    )
    torch.save({"model": {k: v.cpu().to(torch.bfloat16) for k, v in m_c3.state_dict().items()}, "write_params": {k: v.cpu() for k, v in wp_c3.state_dict().items()}, "use_topdown": False, "embed_rms": embed_rms}, out_dir / "C3_markov_plain.pt")
    m_c3.cpu()
    wp_c3.cpu()
    torch.cuda.empty_cache()

    # Train C4_markov_fullrank_td
    m_c4, wp_c4, tr_c4 = train_markov_arm(
        "C4_markov_fullrank_td", True, train_stream, teacher_bf16, tokenizer, device,
        steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum, seq_len=args.seq_len, chunk_size=args.chunk_size,
        p_markov=args.p_markov, k_max=args.k_max, lr_cortex=args.lr_cortex, lr_act=args.lr_act, seed=args.seed,
    )
    torch.save({"model": {k: v.cpu().to(torch.bfloat16) for k, v in m_c4.state_dict().items()}, "write_params": {k: v.cpu() for k, v in wp_c4.state_dict().items()}, "use_topdown": True, "embed_rms": embed_rms}, out_dir / "C4_markov_fullrank_td.pt")

    del teacher_bf16
    gc.collect()
    torch.cuda.empty_cache()
    stock_fp32.to(device)

    eval_c4 = evaluate_arm("C4_markov_fullrank_td", m_c4, wp_c4, stock_fp32, probes, mp_guard_docs, bos_id, device)
    del m_c4, wp_c4
    gc.collect()
    torch.cuda.empty_cache()

    m_c3.to(device)
    wp_c3.to(device)
    eval_c3 = evaluate_arm("C3_markov_plain", m_c3, wp_c3, stock_fp32, probes, mp_guard_docs, bos_id, device)
    del m_c3, wp_c3
    gc.collect()
    torch.cuda.empty_cache()

    # Paired comparisons
    comparisons = {}
    for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]:
        r0 = eval_s0["families"][fam]["raw_pair"]
        r3 = eval_c3["families"][fam]["raw_pair"]
        r4 = eval_c4["families"][fam]["raw_pair"]
        comp = {
            "C3_vs_S0": {k: paired_diff(r3[k], r0[k]) for k in r0},
            "C4_vs_S0": {k: paired_diff(r4[k], r0[k]) for k in r0},
            "C4_vs_C3": {k: paired_diff(r4[k], r3[k]) for k in r0},
        }
        if eval_c1_ref is not None:
            r1 = eval_c1_ref["families"][fam]["raw_pair"]
            comp["C3_vs_C1"] = {k: paired_diff(r3[k], r1[k]) for k in r0}
            comp["C4_vs_C1"] = {k: paired_diff(r4[k], r1[k]) for k in r0}
        comparisons[fam] = comp

    for ev in [eval_s0, eval_c3, eval_c4] + ([eval_c1_ref] if eval_c1_ref else []):
        for fam in ev["families"]:
            del ev["families"][fam]["raw_pair"]

    report = {
        "stage": "s1c_markov_concentration",
        "c0": c0,
        "config": vars(args),
        "train": {"C3_markov_plain": tr_c3, "C4_markov_fullrank_td": tr_c4},
        "eval": {
            "S0_stock": eval_s0,
            "C1_append_ref": eval_c1_ref,
            "C3_markov_plain": eval_c3,
            "C4_markov_fullrank_td": eval_c4,
        },
        "comparisons": comparisons,
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 1c COMPLETE. Report saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
