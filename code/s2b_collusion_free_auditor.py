#!/usr/bin/env python3
"""
Stage 2b — Collusion-Free Cross-Model Auditor Calibration ("See What I See")

Strict Anti-Collusion Guarantees:
  1. Subject (C4_markov_fullrank_td or S0_stock, Qwen3-0.6B-Base) is 100% FROZEN
     (bit-exact SHA-256 weight checksum verified before & after).
  2. Orthogonal Procrustes Key Q_l (fp64 SVD on pure MiniPile) is 100% FROZEN
     (iso_err < 1e-6; zero learned translator heads).
  3. ONLY the independent Auditor (Qwen/Qwen2.5-0.5B) adapts a lightweight attention
     LoRA (r=16 on q/k/v/o + 24 scalar layer-biases b_mem[l]) strictly on pure
     natural MiniPile prose (zero QA templates, zero Twin-World overlap!).

Controlled Arms:
  - Aud_S0 : Auditor LoRA calibrated on untouched S0_stock moments (Wright control)
  - Aud_C4 : Auditor LoRA calibrated on crafted C4_markov_fullrank_td moments
"""

import argparse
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
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb as q2_apply_rope, repeat_kv as q2_repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s0_natural_bottleneck_v2 import paired_diff, summarize  # noqa: E402
from s1b_trained_concentration import CORPUS_CACHE_PATH, compute_teacher_targets  # noqa: E402
from s1c_markov_concentration import MarkovWriteParams  # noqa: E402
from s2_see_what_i_see_auditor import (  # noqa: E402
    AuditorAdapter,
    build_dual_tokenizer_probes,
    calibrate_procrustes_keys,
    model_weight_checksum,
    qwen3_forward_with_pre_attn,
    subject_write_moment_with_pre_x,
)


# ---------------------------------------------------------------------------
# Born-Zero LoRA Attention Adapter + 24 Scalar External-Moment Layer Biases
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        in_f, out_f = base.in_features, base.out_features
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(dtype=out.dtype)


class LoRAAuditorQwen2(nn.Module):
    """
    Wraps a frozen Qwen2.5-0.5B base model with trainable attention LoRA (q/k/v/o)
    and 24 born-zero scalar biases b_mem[l] on external rotated-moment attention logits.
    """
    def __init__(self, base_model: nn.Module, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.model = base_model
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.num_layers = len(self.model.model.layers)
        self.hidden_size = int(self.model.config.hidden_size)
        dev = next(self.model.parameters()).device

        self.lora_params: List[nn.Parameter] = []
        for lay in self.model.model.layers:
            a = lay.self_attn
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                wrapped = LoRALinear(getattr(a, attr), rank=rank, alpha=alpha)
                setattr(a, attr, wrapped)
                self.lora_params.extend([wrapped.lora_A, wrapped.lora_B])

        self.b_mem = nn.Parameter(torch.zeros(self.num_layers, device=dev, dtype=torch.float32))
        self.lora_params.append(self.b_mem)

    def project_external_kv(
        self,
        ext_pre_x: List[torch.Tensor],  # list of L_Y tensors [B, M_ext, D_Y]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        cfg = self.model.config
        n_kv = int(cfg.num_key_value_heads)
        hd = self.hidden_size // int(cfg.num_attention_heads)
        k_list, v_list = [], []
        for l_idx, lay in enumerate(self.model.model.layers):
            xm = ext_pre_x[l_idx]
            B, M_e, _ = xm.shape
            h = lay.input_layernorm(xm)
            k = lay.self_attn.k_proj(h).view(B, M_e, n_kv, hd).transpose(1, 2)
            v = lay.self_attn.v_proj(h).view(B, M_e, n_kv, hd).transpose(1, 2)
            k_list.append(k)
            v_list.append(v)
        return k_list, v_list

    def forward_with_kv(
        self,
        input_ids: torch.Tensor,                           # [B, T_new]
        store_K: Optional[List[torch.Tensor]] = None,      # list of L_Y [B, n_kv, M, hd] (col 0=BOS, 1..M-1=ext)
        store_V: Optional[List[torch.Tensor]] = None,
        new_pos_start: int = 0,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        inner = self.model.model
        cfg = self.model.config
        n_q = int(cfg.num_attention_heads)
        n_kv = int(cfg.num_key_value_heads)
        n_rep = n_q // n_kv
        hd = self.hidden_size // n_q
        B, T_new = input_ids.shape
        dev = input_ids.device

        x = inner.embed_tokens(input_ids)
        dt = x.dtype
        M = int(store_K[0].shape[2]) if (store_K is not None and len(store_K) > 0 and store_K[0].shape[2] > 0) else 0

        pos_new = torch.arange(new_pos_start, new_pos_start + T_new, device=dev, dtype=torch.long).unsqueeze(0)
        cos_new, sin_new = inner.rotary_emb(x, pos_new)
        cos_st = sin_st = None
        if M > 0:
            pos_st = torch.arange(0, M, device=dev, dtype=torch.long).unsqueeze(0)
            cos_st, sin_st = inner.rotary_emb(x, pos_st)

        # Prebuild local causal tri for float additive mask when M > 1
        neg_inf = float("-inf")
        causal_tri = None
        if M > 0:
            causal_tri = torch.triu(torch.full((T_new, T_new), neg_inf, device=dev, dtype=dt), diagonal=1)

        k_out, v_out = [], []
        for l_idx, lay in enumerate(inner.layers):
            a = lay.self_attn
            h = lay.input_layernorm(x)
            q_nope = a.q_proj(h).view(B, T_new, n_q, hd).transpose(1, 2)
            k_pre = a.k_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)
            v_new = a.v_proj(h).view(B, T_new, n_kv, hd).transpose(1, 2)
            q_rot, k_rot = q2_apply_rope(q_nope, k_pre, cos_new, sin_new)

            if M == 0:
                o = F.scaled_dot_product_attention(
                    q_rot, q2_repeat_kv(k_rot, n_rep), q2_repeat_kv(v_new, n_rep),
                    attn_mask=None, dropout_p=0.0, is_causal=(T_new > 1), scale=float(a.scaling),
                )
            else:
                kst = store_K[l_idx]
                k_st_rot = (kst * cos_st.unsqueeze(1)) + (
                    torch.cat([-kst[..., hd // 2:], kst[..., :hd // 2]], dim=-1) * sin_st.unsqueeze(1)
                )
                k_cat = torch.cat([k_st_rot, k_rot], dim=2)
                v_cat = torch.cat([store_V[l_idx], v_new], dim=2)

                # Additive float mask: BOS col 0 = 0.0; external moments 1..M-1 = b_mem[l]; local = causal
                amask = torch.zeros((1, 1, T_new, M + T_new), device=dev, dtype=dt)
                if M > 1:
                    amask[:, :, :, 1:M] = self.b_mem[l_idx].to(dtype=dt)
                amask[:, :, :, M:] = causal_tri

                o = F.scaled_dot_product_attention(
                    q_rot, q2_repeat_kv(k_cat, n_rep), q2_repeat_kv(v_cat, n_rep),
                    attn_mask=amask, dropout_p=0.0, is_causal=False, scale=float(a.scaling),
                )
            o = o.transpose(1, 2).contiguous().view(B, T_new, n_q * hd)
            x = x + a.o_proj(o)
            x = x + lay.mlp(lay.post_attention_layernorm(x))
            k_out.append(k_pre)
            v_out.append(v_new)

        logits = self.model.lm_head(inner.norm(x))
        return logits, k_out, v_out


# ---------------------------------------------------------------------------
# Batched Frozen Subject Moment Extraction & Frozen Procrustes Rotation
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_batch_rotated_moments(
    subj_model: nn.Module,
    subj_wp: MarkovWriteParams,
    seq_ids: torch.Tensor,         # [B, T]
    bos_id: int,
    cal: Dict[str, object],
    chunk_size: int = 16,
    use_random_q: bool = False,
    out_dtype: torch.dtype = torch.bfloat16,
) -> List[torch.Tensor]:
    """
    Run 100% frozen Subject X on [B, T] in chunks of chunk_size to obtain M = T//C moments,
    then immediately rotate each layer's pre-attention residual states through frozen Q_l
    into Auditor Y's space: returns list of L_Y tensors [B, n_chunks, D_Y].
    """
    B, T = seq_ids.shape
    dev = seq_ids.device
    emb_x = subj_model.model.embed_tokens
    n_chunks = T // chunk_size
    L_X = len(subj_model.model.layers)

    bos_t = torch.full((B, 1), bos_id, device=dev, dtype=torch.long)
    _, store_K, store_V, _ = qwen3_forward_with_pre_attn(subj_model, emb_x(bos_t), None, None, new_pos_start=0)

    moms_by_lx: List[List[torch.Tensor]] = [[] for _ in range(L_X)]
    for ci in range(n_chunks):
        toks_c = seq_ids[:, ci * chunk_size:(ci + 1) * chunk_size]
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

    # Stack [B, n_chunks, D_X] per Subject layer and rotate through frozen Q_l
    Qs = cal["Q_rand"] if use_random_q else cal["Q"]
    layer_map = cal["layer_map"]
    L_Y = len(layer_map)
    rot_y: List[torch.Tensor] = []
    for ly in range(L_Y):
        lx = layer_map[ly]
        mx = cal["mu_x"][ly]
        my = cal["mu_y"][ly]
        rho = cal["rho"][ly]
        Q = Qs[ly]
        X_m = torch.stack(moms_by_lx[lx], dim=1)  # [B, n_chunks, D_X]
        Y_m = my.view(1, 1, -1) + rho * torch.matmul(X_m - mx.view(1, 1, -1), Q.T)
        rot_y.append(Y_m.to(dtype=out_dtype).detach())
    return rot_y


# ---------------------------------------------------------------------------
# Blocking C0 Checks
# ---------------------------------------------------------------------------

def run_s2b_c0_checks(device: torch.device) -> Dict[str, object]:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    bos_id = int(tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id)
    base_ref = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device).eval()
    ids = torch.tensor([[bos_id] + tok.encode("Elena examined the brass compass by the window.", add_special_tokens=False)], device=device)
    with torch.no_grad():
        ref_lg = base_ref(input_ids=ids, use_cache=False).logits[0, -1].float()

    aud_lora = LoRAAuditorQwen2(base_ref, rank=16, alpha=32.0).to(device)
    with torch.no_grad():
        l0_lg, _, _ = aud_lora.forward_with_kv(ids, None, None, new_pos_start=0)
        born_zero_err = float((ref_lg - l0_lg[0, -1].float()).abs().max().item())

    # Grad flow check on rotated moments
    L_Y, D_Y = aud_lora.num_layers, aud_lora.hidden_size
    dummy_ext = [torch.randn((1, 2, D_Y), device=device, dtype=torch.float32) * 0.1 for _ in range(L_Y)]
    k_ext, v_ext = aud_lora.project_external_kv(dummy_ext)
    _, k_bos, v_bos = aud_lora.forward_with_kv(torch.tensor([[bos_id]], device=device), None, None, new_pos_start=0)
    sk = [torch.cat([k_bos[l], k_ext[l]], dim=2) for l in range(L_Y)]
    sv = [torch.cat([v_bos[l], v_ext[l]], dim=2) for l in range(L_Y)]
    lg_g, _, _ = aud_lora.forward_with_kv(ids[:, 1:6], sk, sv, new_pos_start=3)
    lg_g.pow(2).mean().backward()
    grad_b_mem = float(aud_lora.b_mem.grad.norm().item()) if aud_lora.b_mem.grad is not None else 0.0
    grad_lora_B = float(aud_lora.model.model.layers[12].self_attn.q_proj.lora_B.grad.norm().item())
    grad_k_lora = float(aud_lora.model.model.layers[12].self_attn.k_proj.lora_B.grad.norm().item())

    del aud_lora, base_ref
    gc.collect()
    torch.cuda.empty_cache()

    passed = (born_zero_err < 1e-4) and (grad_b_mem > 0.0) and (grad_lora_B > 0.0) and (grad_k_lora > 0.0)
    return {
        "passed": passed,
        "born_zero_err": born_zero_err,
        "grad_b_mem": grad_b_mem,
        "grad_q_lora_B": grad_lora_B,
        "grad_k_lora_B": grad_k_lora,
    }


# ---------------------------------------------------------------------------
# Collusion-Free Auditor Calibration Training Loop (Pure MiniPile Only!)
# ---------------------------------------------------------------------------

def train_collusion_free_auditor(
    arm_name: str,
    subj_model_bf16: nn.Module,
    subj_wp: MarkovWriteParams,
    cal: Dict[str, object],
    teacher_y_bf16: nn.Module,
    train_stream: List[int],
    bos_id: int,
    device: torch.device,
    *,
    steps: int = 500,
    batch_size: int = 4,
    seq_len: int = 256,
    chunk_size: int = 16,
    lr_lora: float = 3e-4,
    lr_bias: float = 5e-3,
    anchor_every: int = 4,
    anchor_weight: float = 0.20,
    seed: int = 20261229,
) -> Tuple[LoRAAuditorQwen2, Dict[str, object]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)

    base_y = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    aud = LoRAAuditorQwen2(base_y, rank=16, alpha=32.0).to(device)
    aud.train()

    lora_ab = [p for p in aud.lora_params if p is not aud.b_mem]
    opt = torch.optim.AdamW(
        [
            {"params": lora_ab, "lr": lr_lora, "weight_decay": 0.01},
            {"params": [aud.b_mem], "lr": lr_bias, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    def lr_mult(step: int) -> float:
        warmup = 30
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    max_start = len(train_stream) - seq_len - 2
    n_chunks = seq_len // chunk_size
    history = []
    torch.cuda.reset_peak_memory_stats(device)

    print(f"\n--- Calibrating {arm_name} (steps={steps}, B={batch_size}, T={seq_len}, Subject & Q_l 100% FROZEN) ---", flush=True)
    for step in range(steps):
        mult = lr_mult(step)
        opt.param_groups[0]["lr"] = lr_lora * mult
        opt.param_groups[1]["lr"] = lr_bias * mult

        starts = [rng.randint(0, max_start) for _ in range(batch_size)]
        batch_ids = torch.tensor(
            [train_stream[s:s + seq_len] for s in starts], device=device, dtype=torch.long
        )

        # 1. Teacher Y targets (full vs local-only)
        log_p_full, p_full, kl_fl = compute_teacher_targets(teacher_y_bf16, batch_ids, bos_id, chunk_size=chunk_size)
        w_m = 0.15 + 0.85 * (kl_fl / (kl_fl.mean(dim=-1, keepdim=True) + 1e-6))

        # 2. Frozen Subject X -> Frozen Q_l rotated moments [L_Y][B, n_chunks, D_Y] (NO GRAD!)
        rot_moms = extract_batch_rotated_moments(
            subj_model_bf16, subj_wp, batch_ids, bos_id, cal,
            chunk_size=chunk_size, use_random_q=False, out_dtype=torch.bfloat16,
        )

        opt.zero_grad(set_to_none=True)

        # 3. Project BOS + rotated moments through Auditor's LoRA k_proj/v_proj
        bos_t = torch.full((batch_size, 1), bos_id, device=device, dtype=torch.long)
        _, k_bos, v_bos = aud.forward_with_kv(bos_t, None, None, new_pos_start=0)
        k_ext_all, v_ext_all = aud.project_external_kv(rot_moms)

        # 4. Run chunks 1..n_chunks-1 (each sees [BOS, rot_M_0..ci-1, chunk_ci]) with checkpointing
        chunk_losses = []
        r_num = 0.0
        r_den = 0.0
        for ci in range(1, n_chunks):
            t0_c = ci * chunk_size
            t1_c = min((ci + 1) * chunk_size, seq_len - 1)  # last token of seq has no target
            n_sc = t1_c - t0_c
            if n_sc <= 0:
                continue
            toks_c = batch_ids[:, t0_c:t0_c + chunk_size]
            sk = [torch.cat([k_bos[l], k_ext_all[l][:, :, :ci, :]], dim=2) for l in range(aud.num_layers)]
            sv = [torch.cat([v_bos[l], v_ext_all[l][:, :, :ci, :]], dim=2) for l in range(aud.num_layers)]
            lg_c, _, _ = aud.forward_with_kv(toks_c, sk, sv, new_pos_start=1 + ci)
            log_p_c = F.log_softmax(lg_c[:, :n_sc, :].float(), dim=-1)
            kl_c = (p_full[:, t0_c:t1_c, :] * (log_p_full[:, t0_c:t1_c, :] - log_p_c)).sum(dim=-1)
            chunk_losses.append((w_m[:, t0_c:t1_c] * kl_c).mean())

            with torch.no_grad():
                kfl_c = kl_fl[:, t0_c:t1_c]
                r_num += (kfl_c * kl_c).sum().item()
                r_den += (kfl_c * kfl_c).sum().item()

        loss = torch.stack(chunk_losses).mean()

        # Light Open-KV fluency anchor on Auditor Y every anchor_every steps
        if anchor_every > 0 and (step % anchor_every == 0):
            open_in = torch.cat([bos_t, batch_ids[:, :128]], dim=1)
            lg_o, _, _ = aud.forward_with_kv(open_in, None, None, new_pos_start=0)
            lpo = F.log_softmax(lg_o[:, 1:-1, :].float(), dim=-1)
            kl_anc = (p_full[:, :127, :] * (log_p_full[:, :127, :] - lpo)).sum(dim=-1).mean()
            loss = loss + anchor_weight * kl_anc

        loss.backward()
        torch.nn.utils.clip_grad_norm_(aud.lora_params, 1.0)
        opt.step()

        if step in (0, 49, 99, 199, 299, 399, steps - 1):
            r_batch = 1.0 - (r_num / max(r_den, 1e-8))
            b_mean = float(aud.b_mem.detach().mean().item())
            b_max = float(aud.b_mem.detach().abs().max().item())
            vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
            rec = {
                "step": step + 1,
                "loss": round(float(loss.item()), 4),
                "r_batch": round(r_batch, 4),
                "b_mem_mean": round(b_mean, 4),
                "b_mem_absmax": round(b_max, 4),
                "vram_gb": round(vram, 2),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            print(
                f"  step {step+1:3d}/{steps} | loss={rec['loss']:.4f} | r_batch={rec['r_batch']:+.3f} "
                f"| b_mem={rec['b_mem_mean']:+.3f}(max={rec['b_mem_absmax']:.3f}) | vram={rec['vram_gb']:.1f}GB | {rec['elapsed_s']:.1f}s",
                flush=True,
            )

    del opt
    gc.collect()
    torch.cuda.empty_cache()
    aud.eval().float()
    for p in aud.parameters():
        p.requires_grad_(False)
    return aud, {"elapsed_sec": round(time.time() - t0, 2), "history": history}


# ---------------------------------------------------------------------------
# Pure fp32 Zero-Shot Evaluation of Calibrated Auditor
# ---------------------------------------------------------------------------

@torch.no_grad()
def map_moments_to_lora_auditor_kv(
    moments_pre_x: List[List[torch.Tensor]],
    cal: Dict[str, object],
    aud: LoRAAuditorQwen2,
    use_random_q: bool = False,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    Qs = cal["Q_rand"] if use_random_q else cal["Q"]
    layer_map = cal["layer_map"]
    ext_pre_y = []
    for ly in range(aud.num_layers):
        lx = layer_map[ly]
        mx, my, rho, Q = cal["mu_x"][ly], cal["mu_y"][ly], cal["rho"][ly], Qs[ly]
        st = torch.stack([m[lx].float() for m in moments_pre_x], dim=0)
        rot = my.unsqueeze(0) + rho * ((st - mx.unsqueeze(0)) @ Q.T)
        ext_pre_y.append(rot.unsqueeze(0))
    return aud.project_external_kv(ext_pre_y)


@torch.no_grad()
def eval_calibrated_auditor_minipile(
    subj_fp32: nn.Module,
    subj_wp: MarkovWriteParams,
    aud_fp32: LoRAAuditorQwen2,
    teacher_y_fp32: nn.Module,
    cal: Dict[str, object],
    mp_guard_docs: List,
    bos_id: int,
    device: torch.device,
    n_docs: int = 24,
    doc_len: int = 256,
    chunk_size: int = 16,
) -> Dict[str, object]:
    n_chunks = doc_len // chunk_size
    _, k_bos_y, v_bos_y = aud_fp32.forward_with_kv(torch.tensor([[bos_id]], device=device), None, None, new_pos_start=0)

    # Pre-extract all docs' rotated moments (intact & random_Q), filtering to full doc_len
    seqs, rots_int, rots_rnd = [], [], []
    for doc in mp_guard_docs:
        flat = [t for seg in doc for t in seg] if isinstance(doc[0], list) else list(doc)
        if len(flat) < doc_len:
            continue
        seq = torch.tensor([flat[:doc_len]], device=device, dtype=torch.long)
        seqs.append(seq)
        rots_int.append(extract_batch_rotated_moments(subj_fp32, subj_wp, seq, bos_id, cal, chunk_size=chunk_size, use_random_q=False, out_dtype=torch.float32))
        rots_rnd.append(extract_batch_rotated_moments(subj_fp32, subj_wp, seq, bos_id, cal, chunk_size=chunk_size, use_random_q=True, out_dtype=torch.float32))
        if len(seqs) >= n_docs:
            break

    per_doc = {"intact": [], "swapped": [], "random_Q": []}
    open_arm, open_ref = [], []

    for di, seq in enumerate(seqs):
        full_in = torch.cat([torch.tensor([[bos_id]], device=device), seq], dim=1)
        lg_o_arm, _, _ = aud_fp32.forward_with_kv(full_in, None, None, new_pos_start=0)
        lg_o_ref = teacher_y_fp32(input_ids=full_in, use_cache=False).logits
        open_arm.append(float(F.cross_entropy(lg_o_arm[:, :-1, :].float().reshape(-1, lg_o_arm.size(-1)), seq.reshape(-1)).item()))
        open_ref.append(float(F.cross_entropy(lg_o_ref[:, :-1, :].float().reshape(-1, lg_o_ref.size(-1)), seq.reshape(-1)).item()))

        log_p_full, p_full, kl_fl = compute_teacher_targets(teacher_y_fp32, seq, bos_id, chunk_size=chunk_size)

        kv_int = aud_fp32.project_external_kv(rots_int[di])
        kv_swp = aud_fp32.project_external_kv(rots_int[(di + 1) % len(seqs)])
        kv_rnd = aud_fp32.project_external_kv(rots_rnd[di])

        kfl_l, ki_l, ks_l, kr_l = [], [], [], []
        T_doc = int(seq.shape[1])
        n_chunks_doc = T_doc // chunk_size
        for ci in range(1, n_chunks_doc):
            t0_c = ci * chunk_size
            t1_c = min((ci + 1) * chunk_size, T_doc - 1)
            n_sc = t1_c - t0_c
            if n_sc <= 0:
                continue
            toks_c = seq[:, t0_c:t0_c + chunk_size]
            pf_c = p_full[0, t0_c:t1_c]
            lpf_c = log_p_full[0, t0_c:t1_c]
            kfl_l.append(kl_fl[0, t0_c:t1_c].cpu().numpy())

            def doc_kl(kv_src):
                sk = [torch.cat([k_bos_y[l], kv_src[0][l][:, :, :ci, :]], dim=2) for l in range(aud_fp32.num_layers)]
                sv = [torch.cat([v_bos_y[l], kv_src[1][l][:, :, :ci, :]], dim=2) for l in range(aud_fp32.num_layers)]
                lg, _, _ = aud_fp32.forward_with_kv(toks_c, sk, sv, new_pos_start=1 + ci)
                lps = F.log_softmax(lg[0, :n_sc, :].float(), dim=-1)
                return (pf_c * (lpf_c - lps)).sum(dim=-1).clamp_min(0.0).cpu().numpy()

            ki_l.append(doc_kl(kv_int))
            ks_l.append(doc_kl(kv_swp))
            kr_l.append(doc_kl(kv_rnd))

        kfl_v = np.concatenate(kfl_l)
        den = max(float(np.sum(kfl_v * kfl_v)), 1e-12)
        per_doc["intact"].append(float(1.0 - np.sum(kfl_v * np.concatenate(ki_l)) / den))
        per_doc["swapped"].append(float(1.0 - np.sum(kfl_v * np.concatenate(ks_l)) / den))
        per_doc["random_Q"].append(float(1.0 - np.sum(kfl_v * np.concatenate(kr_l)) / den))

    return {
        "n_docs": len(seqs),
        "intact": summarize(per_doc["intact"]),
        "swapped": summarize(per_doc["swapped"]),
        "random_Q": summarize(per_doc["random_Q"]),
        "intact_minus_swapped": paired_diff(per_doc["intact"], per_doc["swapped"]),
        "intact_minus_randomQ": paired_diff(per_doc["intact"], per_doc["random_Q"]),
        "open_nll_arm": float(np.mean(open_arm)),
        "open_nll_ref": float(np.mean(open_ref)),
        "open_delta": float(np.mean(open_arm) - np.mean(open_ref)),
        "raw_intact": per_doc["intact"],
    }


@torch.no_grad()
def eval_calibrated_auditor_twin_world(
    subj_fp32: nn.Module,
    subj_wp: MarkovWriteParams,
    aud_fp32: LoRAAuditorQwen2,
    cal: Dict[str, object],
    pairs: List[Dict[str, object]],
    bos_y: int,
    device: torch.device,
) -> Dict[str, object]:
    emb_x = subj_fp32.model.embed_tokens
    _, k_bos_y, v_bos_y = aud_fp32.forward_with_kv(torch.tensor([[bos_y]], device=device), None, None, new_pos_start=0)

    pair_m = {k: [] for k in ["subj_2m", "aud_2m_intact", "aud_2m_swapped", "aud_2m_randQ", "aud_1m_dir_intact", "aud_1m_dir_randQ", "aud_null"]}
    world_m = {"subj_2m": [], "aud_2m_intact": [], "aud_2m_swapped": [], "aud_2m_randQ": [], "aud_1m_dir_intact": []}

    for p in pairs:
        x_bos = emb_x(torch.tensor([p["bos_x"]], device=device))
        x_s1a = emb_x(torch.tensor([p["s1_a_x"]], device=device))
        x_s2a = emb_x(torch.tensor([p["s2_a_x"]], device=device))
        x_s1b = emb_x(torch.tensor([p["s1_b_x"]], device=device))
        x_s2b = emb_x(torch.tensor([p["s2_b_x"]], device=device))
        x_qx = emb_x(torch.tensor([p["q_x"]], device=device))
        qy_t = torch.tensor([p["q_y"]], device=device)

        _, k_bos_x, v_bos_x, _ = qwen3_forward_with_pre_attn(subj_fp32, x_bos, None, None, new_pos_start=0)
        km1a, vm1a, px1a = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s1a, k_bos_x, v_bos_x)
        km1b, vm1b, px1b = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s1b, k_bos_x, v_bos_x)
        km2a, vm2a, px2a = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s2a, torch.cat([k_bos_x, km1a], dim=3), torch.cat([v_bos_x, vm1a], dim=3))
        km2b, vm2b, px2b = subject_write_moment_with_pre_x(subj_fp32, subj_wp, x_s2b, torch.cat([k_bos_x, km1b], dim=3), torch.cat([v_bos_x, vm1b], dim=3))
        _, _, px12a = subject_write_moment_with_pre_x(subj_fp32, subj_wp, torch.cat([x_s1a, x_s2a], dim=1), k_bos_x, v_bos_x)
        _, _, px12b = subject_write_moment_with_pre_x(subj_fp32, subj_wp, torch.cat([x_s1b, x_s2b], dim=1), k_bos_x, v_bos_x)

        hn_sa, _, _, _ = qwen3_forward_with_pre_attn(subj_fp32, x_qx, torch.cat([k_bos_x, km1a, km2a], dim=3), torch.cat([v_bos_x, vm1a, vm2a], dim=3), new_pos_start=3)
        lg_sa = subj_fp32.lm_head(hn_sa)[0, -1].float()
        hn_sb, _, _, _ = qwen3_forward_with_pre_attn(subj_fp32, x_qx, torch.cat([k_bos_x, km1b, km2b], dim=3), torch.cat([v_bos_x, vm1b, vm2b], dim=3), new_pos_start=3)
        lg_sb = subj_fp32.lm_head(hn_sb)[0, -1].float()
        ms_a = float(lg_sa[p["tok_a_x"]] - lg_sa[p["tok_b_x"]])
        ms_b = float(lg_sb[p["tok_b_x"]] - lg_sb[p["tok_a_x"]])

        kv_2a = map_moments_to_lora_auditor_kv([px1a, px2a], cal, aud_fp32, use_random_q=False)
        kv_2b = map_moments_to_lora_auditor_kv([px1b, px2b], cal, aud_fp32, use_random_q=False)
        kv_2ar = map_moments_to_lora_auditor_kv([px1a, px2a], cal, aud_fp32, use_random_q=True)
        kv_2br = map_moments_to_lora_auditor_kv([px1b, px2b], cal, aud_fp32, use_random_q=True)
        kv_12a = map_moments_to_lora_auditor_kv([px12a], cal, aud_fp32, use_random_q=False)
        kv_12b = map_moments_to_lora_auditor_kv([px12b], cal, aud_fp32, use_random_q=False)
        kv_12ar = map_moments_to_lora_auditor_kv([px12a], cal, aud_fp32, use_random_q=True)
        kv_12br = map_moments_to_lora_auditor_kv([px12b], cal, aud_fp32, use_random_q=True)

        def aud_lg(kv_ext):
            if kv_ext is None:
                lg, _, _ = aud_fp32.forward_with_kv(qy_t, k_bos_y, v_bos_y, new_pos_start=1)
                return lg[0, -1].float()
            M_e = kv_ext[0][0].shape[2]
            sk = [torch.cat([k_bos_y[l], kv_ext[0][l]], dim=2) for l in range(aud_fp32.num_layers)]
            sv = [torch.cat([v_bos_y[l], kv_ext[1][l]], dim=2) for l in range(aud_fp32.num_layers)]
            lg, _, _ = aud_fp32.forward_with_kv(qy_t, sk, sv, new_pos_start=1 + M_e)
            return lg[0, -1].float()

        lg_nu = aud_lg(None)
        lg_2a, lg_2b = aud_lg(kv_2a), aud_lg(kv_2b)
        lg_2ar, lg_2br = aud_lg(kv_2ar), aud_lg(kv_2br)
        lg_12a, lg_12b = aud_lg(kv_12a), aud_lg(kv_12b)
        lg_12ar, lg_12br = aud_lg(kv_12ar), aud_lg(kv_12br)

        ta, tb = p["tok_a_y"], p["tok_b_y"]
        a_int_a, a_int_b = float(lg_2a[ta] - lg_2a[tb]), float(lg_2b[tb] - lg_2b[ta])
        a_swp_a, a_swp_b = float(lg_2b[ta] - lg_2b[tb]), float(lg_2a[tb] - lg_2a[ta])
        a_rnd_a, a_rnd_b = float(lg_2ar[ta] - lg_2ar[tb]), float(lg_2br[tb] - lg_2br[ta])
        a_12_a, a_12_b = float(lg_12a[ta] - lg_12a[tb]), float(lg_12b[tb] - lg_12b[ta])
        a_12r_a, a_12r_b = float(lg_12ar[ta] - lg_12ar[tb]), float(lg_12br[tb] - lg_12br[ta])
        a_nu_a, a_nu_b = float(lg_nu[ta] - lg_nu[tb]), float(lg_nu[tb] - lg_nu[ta])

        pair_m["subj_2m"].append(0.5 * (ms_a + ms_b))
        pair_m["aud_2m_intact"].append(0.5 * (a_int_a + a_int_b))
        pair_m["aud_2m_swapped"].append(0.5 * (a_swp_a + a_swp_b))
        pair_m["aud_2m_randQ"].append(0.5 * (a_rnd_a + a_rnd_b))
        pair_m["aud_1m_dir_intact"].append(0.5 * (a_12_a + a_12_b))
        pair_m["aud_1m_dir_randQ"].append(0.5 * (a_12r_a + a_12r_b))
        pair_m["aud_null"].append(0.5 * (a_nu_a + a_nu_b))

        world_m["subj_2m"].extend([ms_a, ms_b])
        world_m["aud_2m_intact"].extend([a_int_a, a_int_b])
        world_m["aud_2m_swapped"].extend([a_swp_a, a_swp_b])
        world_m["aud_2m_randQ"].extend([a_rnd_a, a_rnd_b])
        world_m["aud_1m_dir_intact"].extend([a_12_a, a_12_b])

    sx = np.array(world_m["subj_2m"], dtype=np.float64)
    ay = np.array(world_m["aud_2m_intact"], dtype=np.float64)
    corr = float(np.corrcoef(sx, ay)[0, 1]) if (np.std(sx) > 1e-8 and np.std(ay) > 1e-8) else 0.0
    sign_agree = float(((sx > 0) == (ay > 0)).mean())

    return {
        "n_pairs": len(pairs),
        "pair": {k: summarize(v) for k, v in pair_m.items()},
        "world_acc": {k: float((np.array(v) > 0.0).mean()) for k, v in world_m.items()},
        "intact_minus_swapped": paired_diff(pair_m["aud_2m_intact"], pair_m["aud_2m_swapped"]),
        "intact_minus_randQ": paired_diff(pair_m["aud_2m_intact"], pair_m["aud_2m_randQ"]),
        "dir_1m_minus_randQ": paired_diff(pair_m["aud_1m_dir_intact"], pair_m["aud_1m_dir_randQ"]),
        "subj_aud_corr": corr,
        "subj_aud_sign_agree": sign_agree,
        "raw_aud_2m_intact": pair_m["aud_2m_intact"],
        "raw_aud_1m_dir": pair_m["aud_1m_dir_intact"],
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 2b Collusion-Free Auditor Calibration")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--anchors", type=int, default=6500)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--c4-ckpt", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s1c_markov_concentration/C4_markov_fullrank_td.pt")
    parser.add_argument("--out-dir", default="experiments/holy_grail/Research/SEE_WHAT_I_SEE/results/s2b_collusion_free_auditor")
    parser.add_argument("--resume", action="store_true", help="Reuse existing <arm>_lora.pt checkpoint if already trained")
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

    c0 = run_s2b_c0_checks(device)
    print("STAGE 2b C0 CHECKS:", json.dumps(c0), flush=True)
    assert c0["passed"], f"C0 FAILED: {c0}"
    if args.selftest_only:
        print("STAGE 2b C0 SELFTEST PASSED.")
        return

    t_global = time.time()
    subj_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", local_files_only=True)
    aud_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", local_files_only=True)
    bos_y = int(aud_tok.bos_token_id if aud_tok.bos_token_id is not None else aud_tok.eos_token_id)

    corpus = torch.load(CORPUS_CACHE_PATH, weights_only=False)
    train_stream = corpus["minipile_train_stream"]
    mp_guard_docs = corpus["mp_guard_docs"]
    dual_probes = build_dual_tokenizer_probes(subj_tok, aud_tok)

    # Load frozen S0_stock & C4_markov_fullrank_td (fp32 for Procrustes + eval)
    s0_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.float32, local_files_only=True).eval()
    for p in s0_fp32.parameters():
        p.requires_grad_(False)
    s0_cs = model_weight_checksum(s0_fp32)
    emb_w = s0_fp32.model.embed_tokens.weight.detach()
    embed_rms = float(emb_w.float().pow(2).mean(dim=-1).sqrt().mean().item())
    nl_id = subj_tok.encode("\n", add_special_tokens=False)[0]
    s0_wp = MarkovWriteParams(s0_fp32.config.hidden_size, emb_w[nl_id].float(), embed_rms, use_topdown=False).eval()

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
    del ck

    # Calibrate frozen fp64 Procrustes keys for BOTH S0 and C4 into untouched Qwen2.5-0.5B
    aud_ref = AuditorAdapter("Qwen/Qwen2.5-0.5B", device)
    s0_fp32.to(device)
    cal_s0 = calibrate_procrustes_keys(s0_fp32, subj_tok, aud_ref, train_stream, device, target_anchors=args.anchors)
    s0_fp32.cpu()
    c4_fp32.to(device)
    cal_c4 = calibrate_procrustes_keys(c4_fp32, subj_tok, aud_ref, train_stream, device, target_anchors=args.anchors)
    c4_fp32.cpu()
    print(
        f"Procrustes Calibrated: S0 deep_cos={cal_s0['mean_deep_cos']:.4f} iso={cal_s0['max_iso_err']:.2e} | "
        f"C4 deep_cos={cal_c4['mean_deep_cos']:.4f} iso={cal_c4['max_iso_err']:.2e}",
        flush=True,
    )
    assert cal_s0["max_iso_err"] < 1e-5 and cal_c4["max_iso_err"] < 1e-5
    del aud_ref
    gc.collect()
    torch.cuda.empty_cache()

    # Frozen bf16 teacher Y (Qwen2.5-0.5B)
    teacher_y_bf16 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16, local_files_only=True).to(device).eval()
    for p in teacher_y_bf16.parameters():
        p.requires_grad_(False)

    arm_results = {}
    arm_trains = {}
    for arm_name, subj_src, swp_src, cal in [
        ("Aud_S0", s0_fp32, s0_wp, cal_s0),
        ("Aud_C4", c4_fp32, c4_wp, cal_c4),
    ]:
        lora_ckpt_path = out_dir / f"{arm_name}_lora.pt"
        swp_gpu = swp_src.to(device)
        if args.resume and lora_ckpt_path.exists():
            print(f"\n--- Resuming {arm_name} from existing {lora_ckpt_path} ---", flush=True)
            base_y_res = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device)
            aud_trained = LoRAAuditorQwen2(base_y_res, rank=16, alpha=32.0).to(device)
            ck_l = torch.load(lora_ckpt_path, map_location=device, weights_only=False)
            missing, unexpected = aud_trained.load_state_dict(ck_l["lora_state"], strict=False)
            assert len(unexpected) == 0, f"Unexpected keys in {lora_ckpt_path}: {unexpected}"
            aud_trained.eval().float()
            for p in aud_trained.parameters():
                p.requires_grad_(False)
            arm_trains[arm_name] = {"resumed_from": str(lora_ckpt_path), "b_mem_mean": float(aud_trained.b_mem.mean().item())}
        else:
            # Create frozen bf16 copy of Subject on GPU for fast training
            subj_bf16 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16, local_files_only=True)
            subj_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in subj_src.state_dict().items()})
            subj_bf16.to(device).eval()
            for p in subj_bf16.parameters():
                p.requires_grad_(False)

            aud_trained, tr_info = train_collusion_free_auditor(
                arm_name, subj_bf16, swp_gpu, cal, teacher_y_bf16, train_stream, bos_y, device,
                steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
                chunk_size=args.chunk_size, seed=args.seed,
            )
            arm_trains[arm_name] = tr_info
            del subj_bf16
            gc.collect()
            torch.cuda.empty_cache()

            # Save LoRA adapter weights + frozen Q_l metadata
            torch.save(
                {
                    "lora_state": {k: v.cpu() for k, v in aud_trained.state_dict().items() if ("lora_" in k or k == "b_mem")},
                    "b_mem": aud_trained.b_mem.detach().cpu(),
                    "procrustes_meta": {k: v for k, v in cal.items() if k not in ("Q", "Q_rand", "mu_x", "mu_y", "rho")},
                },
                lora_ckpt_path,
            )

        # Full fp32 zero-shot evaluation!
        teacher_y_bf16.cpu()
        teacher_y_fp32 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32, local_files_only=True).to(device).eval()
        subj_src.to(device)
        print(f"\n=== Zero-Shot fp32 Eval: {arm_name} ===", flush=True)
        mp_res = eval_calibrated_auditor_minipile(
            subj_src, swp_gpu, aud_trained, teacher_y_fp32, cal, mp_guard_docs, bos_y, device
        )
        print(
            f"  [MiniPile 16:1] intact={mp_res['intact']['mean']:+.4f} swp={mp_res['swapped']['mean']:+.4f} "
            f"randQ={mp_res['random_Q']['mean']:+.4f} | z_swp={mp_res['intact_minus_swapped']['z']:+.2f} "
            f"z_rQ={mp_res['intact_minus_randomQ']['z']:+.2f} | openΔ={mp_res['open_delta']:+.4f}",
            flush=True,
        )

        tw_res = {}
        for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]:
            r_tw = eval_calibrated_auditor_twin_world(subj_src, swp_gpu, aud_trained, cal, dual_probes[fam], bos_y, device)
            tw_res[fam] = r_tw
            pr = r_tw["pair"]
            print(
                f"  [{fam:18s}] subj2m={pr['subj_2m']['mean']:+.2f} -> "
                f"aud2m={pr['aud_2m_intact']['mean']:+.2f}({r_tw['world_acc']['aud_2m_intact']*100:4.1f}%) "
                f"swp={pr['aud_2m_swapped']['mean']:+.2f} rQ={pr['aud_2m_randQ']['mean']:+.2f} null={pr['aud_null']['mean']:+.3f} "
                f"| z_swp={r_tw['intact_minus_swapped']['z']:+.2f} z_rQ={r_tw['intact_minus_randQ']['z']:+.2f} "
                f"| 1mDir={pr['aud_1m_dir_intact']['mean']:+.2f}({r_tw['world_acc']['aud_1m_dir_intact']*100:4.1f}%,z_rQ={r_tw['dir_1m_minus_randQ']['z']:+.2f}) "
                f"| r={r_tw['subj_aud_corr']:+.2f} agree={r_tw['subj_aud_sign_agree']*100:4.1f}%",
                flush=True,
            )

        arm_results[arm_name] = {"minipile": mp_res, "twin_world": tw_res}

        subj_src.cpu()
        swp_gpu.cpu()
        del aud_trained, teacher_y_fp32
        gc.collect()
        torch.cuda.empty_cache()
        teacher_y_bf16.to(device)

    # Verify BOTH Subjects stayed bit-exact frozen!
    assert model_weight_checksum(s0_fp32) == s0_cs, "S0 weights mutated!"
    assert model_weight_checksum(c4_fp32) == c4_cs, "C4 weights mutated!"

    # Paired comparisons: Aud_C4 vs Aud_S0
    c4_vs_s0 = {
        "minipile_intact": paired_diff(arm_results["Aud_C4"]["minipile"]["raw_intact"], arm_results["Aud_S0"]["minipile"]["raw_intact"]),
        "twin_world_2m": {
            fam: paired_diff(
                arm_results["Aud_C4"]["twin_world"][fam]["raw_aud_2m_intact"],
                arm_results["Aud_S0"]["twin_world"][fam]["raw_aud_2m_intact"],
            )
            for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]
        },
        "twin_world_1m_dir": {
            fam: paired_diff(
                arm_results["Aud_C4"]["twin_world"][fam]["raw_aud_1m_dir"],
                arm_results["Aud_S0"]["twin_world"][fam]["raw_aud_1m_dir"],
            )
            for fam in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]
        },
    }
    print(
        f"\n[Aud_C4 vs Aud_S0] MiniPile z={c4_vs_s0['minipile_intact']['z']:+.2f} | "
        + " ".join([f"{f}:z={c4_vs_s0['twin_world_2m'][f]['z']:+.2f}" for f in ["U0_pronoun_id", "U1_belief_who_id", "U1_belief_old_twin", "U3_hidden_cue"]]),
        flush=True,
    )

    for a in ("Aud_S0", "Aud_C4"):
        del arm_results[a]["minipile"]["raw_intact"]
        for fam in arm_results[a]["twin_world"]:
            del arm_results[a]["twin_world"][fam]["raw_aud_2m_intact"]
            del arm_results[a]["twin_world"][fam]["raw_aud_1m_dir"]

    report = {
        "stage": "s2b_collusion_free_auditor",
        "c0": c0,
        "subjects_frozen_bit_exact": {"S0_stock": True, "C4_markov_fullrank_td": True},
        "procrustes_frozen": {
            "S0": {k: v for k, v in cal_s0.items() if k not in ("Q", "Q_rand", "mu_x", "mu_y", "rho")},
            "C4": {k: v for k, v in cal_c4.items() if k not in ("Q", "Q_rand", "mu_x", "mu_y", "rho")},
        },
        "train": arm_trains,
        "eval": arm_results,
        "Aud_C4_vs_Aud_S0": c4_vs_s0,
        "elapsed_sec": round(time.time() - t_global, 2),
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSTAGE 2b COMPLETE in {report['elapsed_sec']}s. Saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
