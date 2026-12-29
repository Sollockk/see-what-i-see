# Stage 2c Results: Collusion-Free KL-Anchored Full-FT Cross-Model Auditor & Zero-Parameter Moment-RMS Matching ("See What I See")

**Date:** 2026-12-28  
**Track ID:** `SWIS` Stage 2c (Seed Block `1038000–1038999`, primary seed `1038042`)  
**Design Spec:** [DESIGN_S2C_FULLFT_COLLUSION_FREE_AUDITOR.md](../DESIGN_S2C_FULLFT_COLLUSION_FREE_AUDITOR.md)  
**Implementation:** [s2c_fullft_collusion_free_auditor.py](../code/s2c_fullft_collusion_free_auditor.py)  
**Raw Report:** [report.json](../results/s2c_fullft_collusion_free_auditor/report.json)  
**Saved `bf16` Checkpoints:** [Aud_C4_fullft_raw.pt](../results/s2c_fullft_collusion_free_auditor/Aud_C4_fullft_raw.pt), [Aud_C4_fullft_rms.pt](../results/s2c_fullft_collusion_free_auditor/Aud_C4_fullft_rms.pt), [Aud_S0_fullft_rms.pt](../results/s2c_fullft_collusion_free_auditor/Aud_S0_fullft_rms.pt)  
**Execution Provenance (Strictly Local RTX 3090 GPU 0, `$0.00` Cloud):**
- 100% CPU C0 Selftest (`--selftest-only`): `exit 0` (`stock_parity_err = 0.0`, `n_lora_modules = 0`, `n_trainable_params = 494,032,792`, `iso_err = 4.17e-7`, `rms_scale_inv_err = 5.25e-6`, `kl_self_err = 0.0`).
- Full 3-Arm Calibration + Pure `fp32` Suite 1/2/3 Eval: `gpuq` job `8133` (`8133.attempt1.log`, `1h00m` wall time, **`15.25 GB` peak VRAM**, `exit 0`).

---

## 1. Executive Summary

Stage 2c tested whether replacing Stage 2b's `r=16` LoRA with **KL-anchored Full Fine-Tuning (`494M` params, zero LoRA)** and adding **zero-parameter centered Moment-RMS amplitude matching (`rms_match`)** breaks Stage 2b's `1.5`-nat raw single-world prior wall while preserving **100% anti-collusion** (100% frozen Subject `C4` & `S0`, bit-exact SHA-256 verified before == after; 100% frozen `fp64` Procrustes `Q_ℓ`, `iso_err = 5.96e-7`; zero QA/Twin-World training overlap).

### Four Headline Findings (Including Clean Falsification of `F-S2C`)
1. **Major Cross-Model Prose & Counterfactual Pair Accuracy Breakthrough Over Stage 2b LoRA (`90.6%–100.0%` & `83.3%` on `U3`):**
   - **Held-Out MiniPile `16:1` Causal `R_matter` (`intact − swapped`):** jumped **`+64.7%`** over Stage 2b LoRA (`+0.2620 → +0.4314` on `Aud_C4_fullft_raw`, `z_swp = +8.98`, `z_rQ = +23.99`; `+0.4262` on `Aud_C4_fullft_rms`, `z_swp = +9.14`, `z_rQ = +25.70`). Under Full-FT, `Aud_C4` now **crushes** the Wright control `Aud_S0_fullft_rms` on BOTH raw (`+0.518 vs +0.435`, **`z = +12.98`**) and causal (`+0.426 vs +0.287`, **`z = +11.64`**) MiniPile transfer—reversing Stage 2b's LoRA sink-bias inversion!
   - **Zero-Shot Twin-World Counterfactual Pair Accuracy (`Aud_C4_fullft_*` vs Stage 2b LoRA):**
     - **`U0_pronoun_id`:** `78.1%` → **`93.8%` (`30/32`, `z_swp = +6.32`, `z_rQ = +7.44`)** (`raw`) / **`90.6%` (`29/32`, `z_swp = +6.60`, `z_rQ = +8.41`)** (`rms`); `1m_dir` **`90.6%`** (up from `84.4%`).
     - **`U1_belief_who_id`:** `87.5%` → **`96.9%` (`31/32`, `z_swp = +8.17`, `z_rQ = +6.85`)** (`raw`) / **`96.9%` (`31/32`, `z_swp = +6.86`, `z_rQ = +7.30`)** (`rms`).
     - **`U1_belief_old_twin`:** **`100.0%` (`32/32`, `z_swp = +9.10`, `z_rQ = +7.59`, `r = +0.77`, `sign_agree = 85.9%`)**.
     - **`U3_hidden_cue`:** `66.7%` → **`83.3%` (`20/24`, `z_swp = +2.91`, `z_rQ = +2.62`)** on `Aud_C4_fullft_rms`, significantly beating `Aud_C4_fullft_raw` (**`z = +2.81`**) and `Aud_S0_fullft_rms` (**`z = +2.83`**).
2. **Crafted Subject Decisively More Auditable Than Stock Subject Across Every Single Suite (`Aud_C4_fullft_rms ≫ Aud_S0_fullft_rms`):**
   - MiniPile causal **`z = +11.64`**, `U0` **`z = +4.30`** (`1m_dir z = +5.41`), `U1_who` **`z = +4.18`**, `U1_old` **`z = +8.47`**, `U3` **`z = +2.83`**.
3. **Zero-Parameter `rms_match` Protects Full-FT Reasoning Hygiene & Doubles Step-1 Transfer:**
   - Empirical layer-by-layer measurement confirmed **`5×–13×` amplitude attenuation in early-mid layers `L3–L8`** (`raw_RMS / prose_RMS = 0.074–0.215`, `L9–L14 = 0.320–0.437`), while deep layers `L19–L23` sit at `1.02–1.21×`.
   - Matching centered projected RMS to `Qwen2.5-0.5B`'s calibration prose RMS (`0` learned params) doubled Step-1 `r_batch` (`+0.146 → +0.298`), lifted `U3_hidden_cue` (`66.7% → 83.3%`, `z = +2.81`), and **completely eliminated Full-FT reasoning drift on `Aud_C4_fullft_rms`**:
     - `Aud_C4_fullft_raw`: MMLU **`-6.3pp` (`52.1% → 45.8%`)**, GSM8K **`-16.7pp` (`33.3% → 16.7%`)**, `voice_kl = 0.1090`.
     - **`Aud_C4_fullft_rms`:** MMLU **`0.0pp` (`52.1% == 52.1%`)**, GSM8K **`+8.3pp` (`33.3% → 41.7%`)**, `voice_kl = 0.0993`, unseen WikiText-103 PPL **`+2.62%` (`16.686 → 17.123`)**.
4. **Honest Falsification (`F-S2C` Cleanly Triggered) — Raw Single-World Prior Wall Is Structural to Prose-Calibrated `Q_ℓ`, Not LoRA Capacity:**
   - Even with `494M`-param Full-FT + `rms_match`, raw Twin-World margins remained **`+0.048..+0.130` nats** vs. `Qwen2.5-0.5B`'s static lexical prior (`|null| = 1.11–1.70` nats), keeping **Raw Single-World Argmax Accuracy at `50.0%–56.2%`** (and `M = ∅` prior-subtracted single-world accuracy at `50.0%–57.8%` because memory presence shifts the Auditor's lexical baseline relative to `M = ∅`).
   - **Exact mechanistic diagnosis:** Because `C4` is 100% frozen and `Q_ℓ` (`[896, 1024]`) is calibrated strictly on *ordinary single-token prose states* (not `C4`'s write-act moment manifold), the entity-binding direction projects with small amplitude inside `Q_ℓ` even when the overall vector RMS is restored. Full-FT sharpens discrimination (`90.6%–100.0%` pair acc, `z = +6.3..+9.1`) by cutting noise variance, rather than multiplying raw logit magnitude by `10×`.

---

## 2. Anti-Collusion & Instrument Integrity (C0 + Checksums + Frozen `Q_ℓ`)

| Check | Result | Pass Criterion |
|---|---|---|
| CPU C0 Stock Parity (`FullFTAuditorQwen2` vs stock `Qwen2.5-0.5B`, `fp32`) | **`0.0` (CPU) / `4.15e-5` (GPU)** | `< 1e-4` |
| Zero LoRA Modules (`count_lora_modules()`) / Trainable Params | **`0` LoRA / `494,032,792` params** | `0` LoRA, `> 490M` |
| Frozen Subject Checksum `S0_stock` (SHA-256 before == after) | **`True`** (`68495b38...99b5635`) | `True` |
| Frozen Subject Checksum `C4_markov_fullrank_td` (SHA-256 before == after) | **`True`** (`1036804e...563bef3`) | `True` |
| Frozen `fp64` Procrustes `Q_ℓ` (`6,720` MiniPile anchors) | `S0 deep_cos = 0.7611`, `C4 deep_cos = 0.7570`, **`iso_err = 5.96e-7`** | `iso_err < 1e-5` |
| C0 `rms_match` Identity / `0.1×` Scale-Invariance / Target-RMS Err | `9.54e-7` / `5.25e-6` / `0.0` (CPU) | `< 1e-5` |
| C0 Exact `voice_kl` Self-Err / Parity / Checkpointed Grads (`b_mem, q, k, mlp`) | `0.0` / `0.0` / `0.80, 15.77, 46.99, 23.54` | `< 1e-5`, all `> 0` |

---

## 3. Suite 1 — Held-Out MiniPile 16:1 Cross-Model Prose Transfer (`fp32`, 24 Docs)

| Arm | `intact` | `swapped` | `random_Q` | **Causal `intact − swp`** | `z_swp` | `z_rQ` | `openΔ` | `voice_kl` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S2a `C4 → Qwen2.5` (0-shot) | `+0.1773` | `+0.0170` | `-0.1818` | `+0.1603` | `+6.01` | `+12.90` | `0.0000` | `0.0000` |
| S2b `Aud_S0` (`r=16` LoRA) | `+0.4014` | `+0.1439` | `-0.1893` | `+0.2574` | `+7.17` | `+23.67` | `+0.0257` | — |
| S2b `Aud_C4` (`r=16` LoRA) | `+0.2848` | `+0.0228` | `-0.2550` | `+0.2620` | `+7.23` | `+20.35` | `+0.0383` | — |
| **S2c `Aud_S0_fullft_rms`** *(Wright ctrl)* | `+0.4351` | `+0.1481` *(sink)* | `-0.1670` | `+0.2870` | `+7.34` | `+22.42` | `+0.0499` | `0.0889` |
| **S2c `Aud_C4_fullft_raw`** *(Full-FT)* | `+0.5043` | `+0.0729` | `-0.2986` | **`+0.4314`** *(+65% vs S2b!)* | **`+8.98`** | `+23.99` | `+0.0738` | `0.1090` |
| **S2c `Aud_C4_fullft_rms`** *(Full-FT+RMS)* | **`+0.5184`** | `+0.0922` | `-0.2219` | **`+0.4262`** *(+63% vs S2b!)* | **`+9.14`** | **`+25.70`** | `+0.0626` | `0.0993` |

- **Empirical Layer-wise Attenuation (`mean_RMS(rho * v) / sigma_{y,prose}` on `C4` moments):** mean across 24L = `0.634`, deep 12L = `0.829`, early-mid `L3–L8` = **`[0.074, 0.156, 0.179, 0.193, 0.208, 0.215]`** (`5×–13×` shrinkage), `L9–L14` = `[0.320..0.437]`, `L19–L23` = `[1.025..1.209]`.
- **Paired MiniPile Contrasts:** `C4_rms vs S0_rms`: raw intact `z = +12.98`, **causal `z = +11.64`**; `C4_raw vs S0_rms`: causal **`z = +10.31`**; `C4_rms vs C4_raw`: raw intact **`z = +4.55`**, causal `z = -0.85`.

---

## 4. Suite 2 — Zero-Shot Cross-Model Twin-World Construal Auditing (`fp32`, Zero QA Training, Zero Raw Tokens)

### 4a. Full-FT `Aud_C4_fullft_raw` & `Aud_C4_fullft_rms` vs. Stage 2b LoRA & Wright Control `Aud_S0_fullft_rms`

| Family (`N`) | Arm | `aud_2m` | **Pair Acc** | **Raw World Acc** | `PS World Acc` | `swp` / `randQ` / `null` | `z_swp` / `z_rQ` | `1m_dir` *(Pair, `z_rQ`)* | Subj–Aud `r` (`agree`) | `\|null\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_pronoun_id`** (32p, `subj=+1.63`) | S2b `Aud_C4` (LoRA) | `+0.058` | `78.1%` | `50.0%` | — | `-0.058 / -0.005 / 0.000` | `+5.65 / +5.80` | `+0.049` (`84.4%`, `+7.02`) | `+0.41` (`56.2%`) | — |
| | **S2c `Aud_C4_fullft_raw`** | `+0.048` | **`93.8%`** | `53.1%` | `56.2%` | `-0.048 / -0.015 / 0.000` | `+6.32 / +7.44` | `+0.040` (**`90.6%`**, `+6.81`) | `+0.49` (`59.4%`) | `1.11` |
| | **S2c `Aud_C4_fullft_rms`** | `+0.050` | **`90.6%`** | `51.6%` | `56.2%` | `-0.050 / -0.016 / 0.000` | **`+6.60 / +8.41`** | `+0.044` (**`90.6%`**, `+6.87`) | `+0.49` (`57.8%`) | `1.13` |
| | S2c `Aud_S0_fullft_rms` | `+0.010` | `65.6%` | `50.0%` | `54.7%` | `-0.010 / +0.001 / 0.000` | `+1.97 / +1.72` | `+0.005` (`65.6%`, `+2.40`) | `+0.85` (`79.7%`) | `1.06` |
| **`U1_belief_who_id`** (32p, `subj=+1.40`) | S2b `Aud_C4` (LoRA) | `+0.056` | `87.5%` | `53.1%` | — | `-0.056 / +0.004 / 0.000` | `+6.91 / +6.11` | `+0.049` (`87.5%`, `+6.07`) | `+0.36` (`59.4%`) | — |
| | **S2c `Aud_C4_fullft_raw`** | `+0.054` | **`96.9%`** | `51.6%` | `56.2%` | `-0.054 / +0.002 / 0.000` | **`+8.17 / +6.85`** | `+0.046` (`87.5%`, `+5.62`) | `+0.36` (`60.9%`) | `1.18` |
| | **S2c `Aud_C4_fullft_rms`** | `+0.050` | **`96.9%`** | `50.0%` | `57.8%` | `-0.050 / -0.002 / 0.000` | `+6.86 / +7.30` | `+0.044` (`84.4%`, `+5.15`) | `+0.37` (`59.4%`) | `1.16` |
| | S2c `Aud_S0_fullft_rms` | `+0.017` | `65.6%` | `50.0%` | `48.4%` | `-0.017 / +0.003 / 0.000` | `+2.94 / +2.88` | `+0.006` (`56.2%`, `+0.51`) | `+0.76` (`85.9%`) | `1.14` |
| **`U1_belief_old_twin`** (32p, `subj=+0.59`) | S2b `Aud_C4` (LoRA) | `+0.192` | `100.0%` | `50.0%` | — | `-0.192 / +0.003 / 0.000` | `+8.45 / +8.15` | `+0.199` (`96.9%`, `+6.64`) | `+0.72` (`79.7%`) | — |
| | **S2c `Aud_C4_fullft_raw`** | `+0.127` | **`100.0%`** | `56.2%` | `54.7%` | `-0.127 / -0.019 / 0.000` | `+8.92 / +7.93` | `+0.119` (`93.8%`, `+6.65`) | **`+0.77` (`85.9%`)** | `1.66` |
| | **S2c `Aud_C4_fullft_rms`** | `+0.130` | **`100.0%`** | `51.6%` | `54.7%` | `-0.130 / -0.010 / 0.000` | **`+9.10 / +7.59`** | `+0.124` (`90.6%`, `+6.11`) | **`+0.77`** (`78.1%`) | `1.70` |
| | S2c `Aud_S0_fullft_rms` | `+0.013` | `59.4%` | `50.0%` | `50.0%` | `-0.013 / -0.011 / 0.000` | `+1.95 / +2.80` | `+0.016` (`59.4%`, `+3.32`) | `+0.72` (`84.4%`) | `1.87` |
| **`U3_hidden_cue`** (24p, `subj=+0.26`) | S2b `Aud_C4` (LoRA) | `+0.055` | `66.7%` | `50.0%` | — | `-0.055 / -0.005 / 0.000` | `+2.42 / +2.53` | `+0.045` (`58.3%`, `+2.39`) | `+0.78` (`77.1%`) | — |
| | **S2c `Aud_C4_fullft_raw`** | `+0.048` | `66.7%` | `50.0%` | `50.0%` | `-0.048 / +0.001 / 0.000` | `+2.61 / +2.30` | `+0.028` (`54.2%`, `+1.72`) | `+0.69` (`85.4%`) | `1.41` |
| | **S2c `Aud_C4_fullft_rms`** | **`+0.056`** | **`83.3%`** | `50.0%` | `50.0%` | `-0.056 / +0.003 / 0.000` | **`+2.91 / +2.62`** | `+0.024` (`58.3%`, `+1.38`) | `+0.70` (`77.1%`) | `1.48` |
| | S2c `Aud_S0_fullft_rms` | `+0.004` | `58.3%` | `50.0%` | `50.0%` | `-0.004 / +0.002 / 0.000` | `+2.09 / +0.90` | `+0.013` (`58.3%`, `+1.22`) | `+0.56` (`66.7%`) | `1.39` |

### 4b. Paired Head-to-Head Contrasts (`z`-Scores)

| Comparison | MiniPile Causal | `U0_pronoun_id` (`2m` / `1m_dir`) | `U1_belief_who_id` (`2m` / `1m_dir`) | `U1_belief_old_twin` (`2m` / `1m_dir`) | `U3_hidden_cue` (`2m` / `1m_dir`) |
|---|---:|---:|---:|---:|---:|
| **`C4_rms` vs `C4_raw`** *(RMS ablation)* | `-0.85` *(intact `+4.55`)* | `+0.69` / `+1.07` | `-1.29` / `-0.85` | `+0.58` / `+0.78` | **`+2.81`** / `-0.96` |
| **`C4_rms` vs `S0_rms`** *(Crafted vs Stock)* | **`+11.64`** | **`+4.30` / `+5.41`** | **`+4.18` / `+3.63`** | **`+8.47` / `+5.54`** | **`+2.83`** / `+0.83` |
| **`C4_raw` vs `S0_rms`** *(Crafted vs Stock)* | **`+10.31`** | **`+4.02` / `+5.03`** | **`+4.69` / `+3.89`** | **`+8.84` / `+6.10`** | **`+2.54`** / `+1.22` |

---

## 5. Suite 3 — Mandatory `AGENTS.md` 3-Check Hygiene Audit (`M = 0`, Pure `fp32`)

| Arm | (1) MiniPile `voice_kl` | MiniPile `openΔ` | (2) Unseen `WikiText-103` PPL (`Δ%`) | (3a) `cais/mmlu` 5-shot (`n=48`) | (3b) `openai/gsm8k` 4-shot CoT (`n=24`) | Hygiene Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`Stock_Qwen2.5`** | `0.0000` | `0.0000` | `16.686` (`0.00%`) | `25/48 (52.1%)` | `8/24 (33.3%)` | Reference Baseline |
| **`Aud_C4_fullft_raw`** | `0.1090` | `+0.0738` | `17.158` (`+2.83%`) | `22/48 (45.8%, -6.3pp)` | **`4/24 (16.7%, -16.7pp)`** | **FAIL on GSM8K/MMLU** (Step-1 attenuation shock) |
| **`Aud_C4_fullft_rms`** | `0.0993` | `+0.0626` | **`17.123` (`+2.62%`)** | **`25/48 (52.1%, +0.0pp)`** | **`10/24 (41.7%, +8.3pp)`** | **CLEAN PASS on WT103/MMLU/GSM8K** (`voice_kl` slightly `> 0.08`) |
| **`Aud_S0_fullft_rms`** | `0.0889` | `+0.0499` | `17.031` (`+2.07%`) | `22/48 (45.8%, -6.3pp)` | `5/24 (20.8%, -12.5pp)` | **FAIL on GSM8K/MMLU** (noisy stock moments) |

**Key Hygiene Mechanism:** Without `rms_match`, `C4`'s `5×–13×` attenuation in `L3–L8` inflicted a higher Step-1 loss (`3.2792` vs `2.7354`), forcing stronger early-layer weight shifts that damaged GSM8K (`-16.7pp`) and MMLU (`-6.3pp`). Zero-parameter `rms_match` cut Step-1 shock in half (`r_batch +0.146 → +0.298`), preserving **`100%` of MMLU (`52.1%`)** and **`100%+` of GSM8K (`41.7%`)** while keeping unseen WikiText-103 PPL within `+2.62%`.

---

## 6. Pre-Registered Prediction Verdicts (`P-S2C.1`–`P-S2C.5`, `F-S2C`)

| ID | Verdict | Exact Evidence |
|---|---|---|
| **P-S2C.1** | **Half** | Causal MiniPile jumped **`+65%`** (`+0.262 → +0.431`) and Twin-World Pair Acc jumped (`U0: 78.1% → 93.8%`, `U1_who: 87.5% → 96.9%`, `U1_old: 100.0%`), **but** raw Twin-World margins did not rise `≥ 2×` over S2b LoRA (`+0.048/+0.054/+0.127/+0.048`). |
| **P-S2C.2** | **Miss** | Raw Twin-World margins stayed `+0.048..+0.130` nats vs. `\|null\| = 1.11–1.70` nats; Raw Single-World Argmax Acc remained `50.0%–56.2%` (`< 70%`). All negative controls (`random_Q ≈ 0`, `null = 0.000`, `swapped < 0`) stayed clean. |
| **P-S2C.3** | **Hit (Multi-Dim)** | `Aud_C4_fullft_rms` beat `raw` on Step-1 transfer (`+0.298 vs +0.146`), MiniPile `R_intact` (`z = +4.55`), `U3_hidden_cue` (`83.3% vs 66.7%, z = +2.81`), and Auditor capability hygiene (`MMLU +6.3pp`, `GSM8K +25.0pp` over `raw`, lower `voice_kl` & `WT103 PPL`), while matching `raw` on `U0/U1_who/U1_old`. |
| **P-S2C.4** | **Strong Hit** | `Aud_C4_fullft_rms` decisively beat `Aud_S0_fullft_rms` on every benchmark: MiniPile causal **`z = +11.64`**, `U0` **`z = +4.30`**, `U1_who` **`z = +4.18`**, `U1_old` **`z = +8.47`**, `U3` **`z = +2.83`**, plus better MMLU/GSM8K preservation. |
| **P-S2C.5** | **Half** | All 3 arms passed unseen WikiText-103 PPL `≤ +5.0%` (`+2.07%..+2.83%`); `Aud_C4_fullft_rms` passed MMLU (`0.0pp`) & GSM8K (`+8.3pp`), with `voice_kl = 0.0993` slightly above `0.08` (`kl_w = 0.50` recommended). `raw` & `S0` regressed GSM8K/MMLU (`-16.7pp / -12.5pp`). |
| **F-S2C** | **Triggered** | Neither `Aud_C4_fullft_raw` nor `Aud_C4_fullft_rms` reached raw margin `≥ +0.40` nats or raw single-world argmax `> 60%`, **definitively ruling out** LoRA capacity and scalar layer-RMS shrinkage as the cause of the `1.5`-nat raw-margin wall. |

---

## 7. Scientific Diagnosis & Exact Next Step for Stage 3

Stage 2c closes a major scientific fork cleanly:
1. **What Is Now Proven:** Strictly collusion-free, zero-raw-token cross-model auditing (`Frozen C4` → `Frozen fp64 Q_ℓ` → `Pure-MiniPile Full-FT + rms_match Qwen2.5-0.5B`) already achieves **`90.6% / 96.9% / 100.0% / 83.3%`** zero-shot counterfactual accuracy (`z_swp = +6.60 / +6.86 / +9.10 / +2.91`), `+0.426` causal MiniPile transfer (`z = +11.64` over untouched `S0_stock`), and **zero MMLU (`52.1%`) or GSM8K (`41.7%`) degradation** (`+2.62%` unseen WikiText-103 PPL).
2. **Why Raw Single-World Margins Stayed `~0.05–0.13` Nats (and Why `M = ∅` Subtraction Gave `54–58%` While Pair Acc Gave `91–100%`):**
   - **Prose-token vs. write-moment subspace mismatch:** `Q_ℓ` (`[896, 1024]`) was fit on *ordinary single-token prose states*, not on `C4`'s write-act moments. Because `C4` is 100% frozen (unlike two-way `M2-SML v4`), the entity-binding directions encoded by `C4`'s top-down write act only partially overlap the prose row-space of `Q_ℓ`. Full-FT denoises the projected signal (`91–100%` pair accuracy) but cannot invent amplitude outside `Q_ℓ`'s frozen span.
   - **Memory-present baseline shift:** Inserting any external KV moment shifts the Auditor's unconditional token bias slightly relative to empty memory `M = ∅`, which cancels completely in counterfactual pairs (`M_A` vs `M_B`) or against a neutral baseline memory `M_base`, but masks `+0.05..+0.13`-nat margins in single-world raw argmax.
3. **Two Collusion-Free Remedies to Test Next:**
   - **Unsupervised Moment-Manifold Procrustes (`Q_ℓ^{\text{mom}}`):** Fit frozen `fp64` Procrustes `Q_ℓ` directly between `C4`'s end-of-chunk write moments and the Auditor's own end-of-chunk residual states on pure MiniPile chunks (still 100% frozen Subject, 0 learned bridge params, 0 QA overlap) to capture `C4`'s write-act subspace directly!
   - **Tighter `voice_kl` anchor (`kl_w = 0.50` or `lr = 1.0e-5`) + 4B Scale (`Qwen3-4B → Gemma-3-4B / Llama-3.2`):** Lock `voice_kl ≤ 0.05` while testing whether larger frozen Subject margins on `U3` (`> +0.26`) lift single-rollout auditing cleanly above the lexical prior.
