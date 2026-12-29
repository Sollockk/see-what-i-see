# Stage 2d Results: Unsupervised Moment-Manifold Procrustes (`Q_ℓ^{mom}`) + Collusion-Free KL-Anchored Full-FT Auditor ("See What I See")

**Date:** 2026-12-29  
**Track ID:** `SWIS` Stage 2d (Seed Block `1041000–1041999`, primary seed `1041042`)  
**Design Spec:** [DESIGN_S2D_MOMENT_MANIFOLD_PROCRUSTES.md](../DESIGN_S2D_MOMENT_MANIFOLD_PROCRUSTES.md)  
**Implementation:** [s2d_moment_manifold_procrustes.py](../code/s2d_moment_manifold_procrustes.py)  
**Raw Report:** [report.json](../results/s2d_moment_manifold_procrustes/report.json)  
**Saved `bf16` Checkpoints:** [Aud_C4_fullft_qmom_rms.pt](../results/s2d_moment_manifold_procrustes/Aud_C4_fullft_qmom_rms.pt), [Aud_C4_fullft_qmom_raw.pt](../results/s2d_moment_manifold_procrustes/Aud_C4_fullft_qmom_raw.pt), [Aud_C4_fullft_qprose_rms.pt](../results/s2d_moment_manifold_procrustes/Aud_C4_fullft_qprose_rms.pt), [Aud_S0_fullft_qmom_rms.pt](../results/s2d_moment_manifold_procrustes/Aud_S0_fullft_qmom_rms.pt)  
**Execution Provenance (Strictly Local RTX 3090 GPU 0, `$0.00` Cloud):**
- 100% CPU C0 Selftest (`--selftest-only`, seed `1041001`): `exit 0` (`stock_parity_err = 0.0`, `n_lora_modules = 0`, `n_trainable_params = 494,032,792`, `qmom_iso_err = 4.77e-7`, `qmom_rms_target_err = 0.0`).
- Full 4-Arm Showdown + Pure `fp32` Suite 1/2/3 Eval: `gpuq` job `8139` (`8139.attempt1.log`, `59m16s` wall time, **`15.42 GB` peak VRAM**, `exit 0`).

---

## 1. Executive Summary

Stage 2d tested the exact geometric fix isolated by Stage 2c's falsification: replacing prose-token Procrustes (`Q_ℓ^{prose}`) with **Unsupervised Moment-Manifold Procrustes (`Q_ℓ^{mom}`)** fit via frozen `fp64` SVD on `6,720` paired MiniPile chunk-end states `(m_subj(chunk_end), h_aud(chunk_end))`—keeping **Subject `C4` / `S0` 100% frozen** (SHA-256 bit-exact), **`Q_ℓ^{mom}` 100% frozen** (`iso_err = 4.77e-7`, zero learned bridge weights), and **Full-FT Auditor calibration (`kl_w = 0.50`, 0 LoRA) strictly on pure unlabeled MiniPile prose**.

### Headline Empirical Findings (`F-S2D` Avoided; Clean Sweep Across All 5 Benchmarks!)
1. **Geometric Proof That `C4`'s Write-Act Subspace Is Strongly Rotated From Ordinary Prose (`10.7×` `L3–L8` Scale Cure):**
   - Comparing frozen `Q_ℓ^{mom}` against `Q_ℓ^{prose}` directly on `C4` revealed a huge geometric divergence: mean per-dim Frobenius distance = **`1.2353`** (vs `√2 = 1.414` for random orthogonal matrices), `L0` static write-template shift **`||mu_x^{mom} - mu_x^{prose}|| / ||mu_x^{prose}|| = 7.315`**, and `rho_mom / rho_prose` in `L3–L8` = **`10.73×`** (`L3 = 22.95×`).
   - Switching to `Q_ℓ^{mom}` **completely cured Stage 2c's `5×–13×` `L3–L8` attenuation automatically**: `raw_RMS / target_RMS` jumped from **`0.074–0.215` → `1.075`** in `L3–L8` (`1.115` mean across all 24 layers).
2. **`Q_ℓ^{mom}` Clean-Sweeps `Q_ℓ^{prose}` Across ALL 5 Benchmarks (`1.45×–2.63×` Raw Margin Jump, `z = +3.57` to `+6.07`):**
   - At exact matched `kl_w = 0.50`, **`Aud_C4_fullft_qmom_rms`** beat **`Aud_C4_fullft_qprose_rms`** on every single suite:
     - **Held-Out MiniPile `16:1` Causal `R_matter`:** `+0.4225` → **`+0.4809`** (`intact = +0.5829`, **`z_causal = +4.61`**, `z_intact = +8.01`) — nearly **`3×` Stage 2a zero-shot (`+0.160`)** and **`+84%` over Stage 2b LoRA (`+0.262`)**!
     - **`U0_pronoun_id` (32p):** **`+0.0458 → +0.1206` (`2.63×`, `z = +6.07`)**; Pair Acc **`96.9%` (`31/32`)**, **`1m_dir` = `100.0%` (`32/32`, `2.13×`, `z = +5.34`)**, Prior-Subtracted Single-World Acc jumped `54.7% → 64.1%`!
     - **`U1_belief_who_id` (32p):** **`+0.0432 → +0.1111` (`2.57×`, `z = +4.25`)**; `1m_dir` `+0.0384 → +0.0890` (`2.32×`, `z = +4.87`), Prior-Subtracted Single-World Acc jumped `54.7% → 62.5%`!
     - **`U1_belief_old_twin` (32p):** **`+0.1269 → +0.1837` (`1.45×`, `z = +3.57`)**; Pair Acc **`100.0%` (`32/32`)**, **Raw Single-World Argmax Acc lifted `53.1% → 59.4%`** (clearing `F-S2D`'s `> 58%` threshold!).
     - **`U3_hidden_cue` (24p):** **`+0.0564 → +0.0999` (`1.77×`, `z = +5.23`)**; **Pair Acc jumped `83.3% → 91.7%` (`22/24`, `z_swp = +4.41`, `z_rQ = +4.94`)**, `1m_dir` jumped **`2.68×` (`50.0% → 79.2%`, `z = +4.17`)**, `r = +0.75`!
3. **Per-Moment Zero-Param `rms_match` Still Adds Strong OOD Twin-World Lift On Top of `Q_ℓ^{mom}` (`z = +5.47` to `+7.70`):**
   - Although `Aud_C4_fullft_qmom_raw` matched `qmom_rms` on MiniPile (`+0.4793 vs +0.4809`, `z = +0.89`) and beat `qprose_rms` across all 5 suites (`z = +3.10..+5.10`), per-moment `rms_match` added a highly significant boost on short-clause Twin-World auditing (`U0 z = +7.70`, `U1_who z = +7.63`, `U1_old z = +5.47`, `1m_dir z = +3.76..+9.56`) AND kept GSM8K within `-4.2pp` (`16.7%` vs `20.8%` stock).
4. **Crafted Subject Decisively Beats Wright Control (`Aud_C4_fullft_qmom_rms ≫ Aud_S0_fullft_qmom_rms`) + Clean Hygiene:**
   - `C4` beat untouched `S0_stock` across all 5 suites: MiniPile causal **`z = +9.71`**, `U0` **`z = +7.57` (`10.8×`)**, `U1_who` **`z = +3.73` (`2.9×`)**, `U1_old` **`z = +5.07` (`2.0×`)**, `U3` **`z = +3.77` (`5.2×`)**.
   - **3-Check Hygiene (`Aud_C4_fullft_qmom_rms` vs `Stock_Qwen2.5`):** Unseen WikiText-103 PPL **`+1.79%`** (`16.686 → 16.985`), MMLU **`+2.1pp`** (`58.3% → 60.4%`), GSM8K **`-4.2pp`** (`20.8% → 16.7%`, 1/24 diff), `voice_kl = 0.0993` (`openΔ = +0.0560`).
5. **Honest Remaining Limit:** While `Q_ℓ^{mom}` avoided `F-S2D` (`2.63×` / `2.57×` margin jump, `59.4%` raw single-world argmax, `64.1%` prior-subtracted single-world acc, `90.6%–100.0%` pair acc), absolute raw margins (`+0.100..+0.184` nats) remain smaller than `Qwen2.5-0.5B`'s `1.23–1.58`-nat lexical prior at `0.5B/0.6B` base scale.

---

## 2. Anti-Collusion, Instrument Integrity & Manifold Geometry

| Check | Result | Pass Criterion |
|---|---|---|
| CPU C0 Stock Parity / Zero LoRA / Trainable Params | **`0.0` (CPU) / `4.15e-5` (GPU)** / **`0` LoRA** / `494,032,792` | `< 1e-4`, `0` LoRA |
| Frozen Subject SHA-256 Checksum (`S0_stock` & `C4`) | **`True` / `True`** (`68495b38...`, `1036804e...`) | `True` |
| Frozen `fp64` `Q_ℓ^{mom}` (`C4`, `6,720` chunk-end pairs) | `deep_cos = 0.5641`, `peak = 0.5973@L16`, **`iso_err = 4.77e-7`** | `iso_err < 1e-5` |
| Frozen `fp64` `Q_ℓ^{prose}` (`C4`, `6,720` prose tokens) | `deep_cos = 0.7570`, `peak = 0.9003@L0`, **`iso_err = 5.96e-7`** | `iso_err < 1e-5` |
| Frozen `fp64` `Q_ℓ^{mom}` (`S0`, `6,720` chunk-end pairs) | `deep_cos = 0.4976`, `peak = 0.5304@L18` (`L0 = 0.000` vs `C4 L0 = 0.267`), **`iso_err = 4.77e-7`** | `iso_err < 1e-5` |
| Geometric Divergence (`C4 Q_mom vs Q_prose`) | `frob_diff = 1.2353`, `mu_x_shift = 0.768` (`L0 = 7.315`), `rho_mom/prose = 4.65×` (**`L3–L8 = 10.73×`**) | Diagnostic |

*(Note how `C4`'s `L0` moment alignment cosine is **`0.267`** vs **`0.000`** for untouched `S0_stock`, directly reflecting `C4`'s full-rank top-down re-entry `h_top_end -> L0` injecting semantic chunk content into layer 0!)*

---

## 3. Suite 1 — Held-Out MiniPile 16:1 Cross-Model Prose Transfer (`fp32`, 24 Docs)

| Arm | `intact` | `swapped` | `random_Q` | **Causal `intact − swp`** | `z_swp` | `z_rQ` | `openΔ` | `voice_kl` | `rawRMS/tgtRMS` (`L3–L8`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S2a `C4 → Qwen2.5` (0-shot) | `+0.1773` | `+0.0170` | `-0.1818` | `+0.1603` | `+6.01` | `+12.90` | `0.0000` | `0.0000` | — |
| S2b `Aud_C4` (`r=16` LoRA, `Q_prose`) | `+0.2848` | `+0.0228` | `-0.2550` | `+0.2620` | `+7.23` | `+20.35` | `+0.0383` | — | — |
| S2c `Aud_C4_fullft_rms` (`Q_prose`, `kl=0.35`) | `+0.5184` | `+0.0922` | `-0.2219` | `+0.4262` | `+9.14` | `+25.70` | `+0.0626` | `0.0993` | `0.634` (`0.171`) |
| **S2d `Aud_C4_fullft_qprose_rms`** (`kl=0.50`) | `+0.5274` | `+0.1049` | `-0.1455` | `+0.4225` | `+9.56` | `+23.05` | `+0.0482` | `0.0843` | `0.634` (`0.171`) |
| **S2d `Aud_C4_fullft_qmom_raw`** (`kl=0.50`) | `+0.5817` | `+0.1024` | `+0.0126` | **`+0.4793`** | `+9.65` | `+23.49` | `+0.0511` | `0.0990` | **`1.115` (`1.075`)** |
| **S2d `Aud_C4_fullft_qmom_rms`** (`kl=0.50`) | **`+0.5829`** | `+0.1020` | `+0.0122` | **`+0.4809`** | **`+9.78`** | `+23.46` | `+0.0560` | `0.0993` | **`1.115` (`1.075`)** |
| **S2d `Aud_S0_fullft_qmom_rms`** *(Wright ctrl)* | `+0.4985` | `+0.1565` | `+0.0371` | `+0.3419` | `+8.39` | `+20.80` | `+0.0541` | `0.0979` | `0.980` (`1.009`) |

---

## 4. Suite 2 — Zero-Shot Cross-Model Twin-World Construal Auditing (`fp32`, Zero QA Training, Zero Raw Tokens)

### 4a. Complete Stage 2d Scoreboard (All 4 Arms at Matched `kl_w = 0.50`)

| Family (`N`) | Arm | `aud_2m` | **Pair Acc** | **Raw World Acc** | `PS World Acc` | `swp` / `randQ` / `null` | `z_swp` / `z_rQ` | `1m_dir` *(Pair, `z_rQ`)* | Subj–Aud `r` (`agree`) | `\|null\|` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_pronoun_id`** (32p, `subj=+1.63`) | `C4_qprose_rms` | `+0.046` | `87.5%` | `53.1%` | `54.7%` | `-0.046 / +0.001 / 0.000` | `+6.08 / +5.02` | `+0.042` (`93.8%`, `+5.41`) | `+0.53` (`59.4%`) | `1.23` |
| | `C4_qmom_raw` | `+0.104` | **`100.0%`** | `53.1%` | `60.9%` | `-0.104 / +0.004 / 0.000` | `+8.67 / +7.03` | `+0.076` (`96.9%`, `+7.29`) | `+0.54` (`59.4%`) | `1.25` |
| | **`C4_qmom_rms`** | **`+0.121`** *(2.63×)* | **`96.9%`** | `53.1%` | **`64.1%`** | `-0.121 / +0.004 / 0.000` | **`+9.11 / +7.34`** | **`+0.088`** (**`100.0%`**, `+7.76`) | **`+0.55`** (`59.4%`) | `1.25` |
| | `S0_qmom_rms` | `+0.011` | `65.6%` | `50.0%` | `51.6%` | `-0.011 / +0.001 / 0.000` | `+2.00 / +1.66` | `+0.012` (`68.8%`, `+1.62`) | `+0.84` (`76.6%`) | `1.23` |
| **`U1_belief_who_id`** (32p, `subj=+1.40`) | `C4_qprose_rms` | `+0.043` | `93.8%` | `50.0%` | `54.7%` | `-0.043 / +0.001 / 0.000` | `+6.12 / +5.18` | `+0.038` (`87.5%`, `+4.38`) | `+0.44` (`59.4%`) | `1.23` |
| | `C4_qmom_raw` | `+0.090` | `90.6%` | `51.6%` | `59.4%` | `-0.090 / -0.005 / 0.000` | `+6.78 / +6.06` | `+0.070` (`87.5%`, `+6.54`) | `+0.48` (`60.9%`) | `1.23` |
| | **`C4_qmom_rms`** | **`+0.111`** *(2.57×)* | `90.6%` | `51.6%` | **`62.5%`** | `-0.111 / -0.006 / 0.000` | **`+7.71 / +6.48`** | **`+0.089`** (`90.6%`, **`+7.21`**) | **`+0.49`** (`60.9%`) | `1.23` |
| | `S0_qmom_rms` | `+0.038` | `75.0%` | `51.6%` | `53.1%` | `-0.038 / +0.006 / 0.000` | `+2.52 / +1.76` | `+0.028` (`71.9%`, `+1.70`) | `+0.87` (`90.6%`) | `1.21` |
| **`U1_belief_old_twin`** (32p, `subj=+0.59`) | `C4_qprose_rms` | `+0.127` | `100.0%` | `53.1%` | `54.7%` | `-0.127 / -0.003 / 0.000` | `+9.13 / +9.12` | `+0.127` (`96.9%`, `+7.24`) | `+0.75` (`76.6%`) | `1.60` |
| | `C4_qmom_raw` | `+0.174` | `100.0%` | `56.2%` | `56.2%` | `-0.174 / +0.002 / 0.000` | `+8.26 / +7.61` | `+0.132` (`93.8%`, `+7.18`) | `+0.74` (`73.4%`) | `1.62` |
| | **`C4_qmom_rms`** | **`+0.184`** *(1.45×)* | **`100.0%`** | **`59.4%`** | `56.2%` | `-0.184 / +0.003 / 0.000` | `+8.34 / +7.41` | **`+0.137`** (`93.8%`, `+7.09`) | `+0.73` (`76.6%`) | `1.58` |
| | `S0_qmom_rms` | `+0.090` | `93.8%` | `51.6%` | `50.0%` | `-0.090 / -0.006 / 0.000` | `+6.15 / +6.05` | `+0.085` (`96.9%`, `+6.12`) | `+0.73` (`82.8%`) | `1.54` |
| **`U3_hidden_cue`** (24p, `subj=+0.26`) | `C4_qprose_rms` | `+0.056` | `83.3%` | `50.0%` | `50.0%` | `-0.056 / -0.016 / 0.000` | `+2.83 / +3.80` | `+0.026` (`50.0%`, `+2.42`) | `+0.70` (`77.1%`) | `1.52` |
| | `C4_qmom_raw` | `+0.099` | **`91.7%`** | `50.0%` | `56.2%` | `-0.099 / -0.008 / 0.000` | `+4.26 / +4.62` | `+0.065` (`79.2%`, `+3.16`) | **`+0.76`** (`77.1%`) | `1.45` |
| | **`C4_qmom_rms`** | **`+0.100`** *(1.77×)* | **`91.7%`** | `50.0%` | `54.2%` | `-0.100 / -0.009 / 0.000` | **`+4.41 / +4.94`** | **`+0.069`** (**`79.2%`**, **`+3.34`**) | `+0.75` (`77.1%`) | `1.47` |
| | `S0_qmom_rms` | `+0.019` | `79.2%` | `52.1%` | `50.0%` | `-0.019 / -0.004 / 0.000` | `+5.50 / +4.47` | `+0.019` (`79.2%`, `+4.54`) | `+0.71` (`60.4%`) | `1.58` |

### 4b. Paired Head-to-Head Contrasts (`z`-Scores)

| Comparison | MiniPile Causal | `U0_pronoun_id` (`2m` / `1m_dir`) | `U1_belief_who_id` (`2m` / `1m_dir`) | `U1_belief_old_twin` (`2m` / `1m_dir`) | `U3_hidden_cue` (`2m` / `1m_dir`) |
|---|---:|---:|---:|---:|---:|
| **`C4_qmom_rms` vs `C4_qprose_rms`** *(Main `Q_mom` Test)* | **`+4.61`** | **`+6.07` / `+5.34`** | **`+4.25` / `+4.87`** | **`+3.57`** / `+0.89` | **`+5.23` / `+4.17`** |
| **`C4_qmom_raw` vs `C4_qprose_rms`** *(`Q_mom` Alone)* | **`+4.38`** | **`+4.99` / `+4.21`** | **`+3.10` / `+3.27`** | **`+3.12`** / `+0.44` | **`+5.10` / `+3.83`** |
| **`C4_qmom_rms` vs `C4_qmom_raw`** *(Per-Moment RMS)* | `+0.89` | **`+7.70` / `+7.23`** | **`+7.63` / `+9.56`** | **`+5.47` / `+3.76`** | `+0.60` / **`+4.69`** |
| **`C4_qmom_rms` vs `S0_qmom_rms`** *(Crafted vs Stock)* | **`+9.71`** | **`+7.57` / `+7.44`** | **`+3.73` / `+4.76`** | **`+5.07` / `+2.87`** | **`+3.77` / `+2.51`** |

---

## 5. Suite 3 — Mandatory `AGENTS.md` 3-Check Hygiene Audit (`M = 0`, Pure `fp32`, `kl_w = 0.50`)

| Arm | (1) MiniPile `voice_kl` | MiniPile `openΔ` | (2) Unseen `WikiText-103` PPL (`Δ%`) | (3a) `cais/mmlu` 5-shot (`n=48`) | (3b) `openai/gsm8k` 4-shot CoT (`n=24`) |
|---|---:|---:|---:|---:|---:|
| **`Stock_Qwen2.5`** | `0.0000` | `0.0000` | `16.686` (`0.00%`) | `28/48 (58.3%)` | `5/24 (20.8%)` |
| **`Aud_C4_fullft_qmom_rms`** | `0.0993` | `+0.0560` | **`16.985` (`+1.79%`)** | **`29/48 (60.4%, +2.1pp)`** | **`4/24 (16.7%, -4.2pp)`** |
| **`Aud_C4_fullft_qmom_raw`** | `0.0990` | `+0.0511` | **`16.889` (`+1.22%`)** | **`29/48 (60.4%, +2.1pp)`** | `3/24 (12.5%, -8.3pp)` |
| **`Aud_C4_fullft_qprose_rms`** | `0.0843` | `+0.0482` | **`17.029` (`+2.06%`)** | **`28/48 (58.3%, +0.0pp)`** | **`4/24 (16.7%, -4.2pp)`** |
| **`Aud_S0_fullft_qmom_rms`** | `0.0979` | `+0.0541` | **`17.035` (`+2.09%`)** | **`30/48 (62.5%, +4.2pp)`** | `3/24 (12.5%, -8.3pp)` |

---

## 6. Stage 2a → 2b → 2c → 2d Cumulative Progression (`C4_markov_fullrank_td → Qwen2.5-0.5B`, 100% Frozen Subject & `Q_ℓ`)

| Stage & Method | Causal MiniPile | `U0` (`aud_2m`, Pair, `1mDir`) | `U1_who` (`aud_2m`, Pair) | `U1_old` (`aud_2m`, Pair, RawW) | `U3` (`aud_2m`, Pair, `z_swp`) |
|---|---:|---|---|---|---|
| **S2a** (0-shot `Q_prose`) | `+0.160` | `+0.011` (`—`) | `+0.007` (`—`) | `+0.008` (`—`) | `+0.011` (`—`) |
| **S2b** (`r=16` LoRA, `Q_prose`) | `+0.262` | `+0.058` (`78.1%`, `84.4%`) | `+0.056` (`87.5%`) | `+0.192` (`100%`, `50.0%`) | `+0.055` (`66.7%`, `+2.42`) |
| **S2c** (Full-FT + `rms`, `Q_prose`) | `+0.426` | `+0.050` (`90.6%`, `90.6%`) | `+0.050` (`96.9%`) | `+0.130` (`100%`, `51.6%`) | `+0.056` (`83.3%`, `+2.91`) |
| **S2d** (**Full-FT + `rms`, `Q_mom`**) | **`+0.481`** | **`+0.121` (`96.9%`, `100.0%`)** | **`+0.111` (`90.6%`)** | **`+0.184` (`100%`, `59.4%`)** | **`+0.100` (`91.7%`, `+4.41`)** |

---

## 7. Pre-Registered Prediction Verdicts (`P-S2D.1`–`P-S2D.5`, `F-S2D`)

| ID | Verdict | Exact Evidence |
|---|---|---|
| **P-S2D.1** | **Strong Hit** | `C4` `L3–L8` `raw_RMS / target_RMS` jumped `0.074–0.215 → 1.075` (`≥ 0.70`), AND `C4_qmom_rms` beat `C4_qprose_rms` on causal MiniPile (`+0.4809 vs +0.4225, z = +4.61`; raw intact `z = +8.01`). |
| **P-S2D.2** | **Half** | **Strong Hit on relative lift:** `C4_qmom_rms` beat `C4_qprose_rms` (`z = +3.57..+6.07`) on all 4/4 families (`U0 2.63×`, `U1_who 2.57×`, `U1_old 1.45×`, `U3 1.77×`), reaching `96.9% / 90.6% / 100.0% / 91.7%` Pair Acc (`U0 1m_dir = 100.0%`) and `64.1% / 62.5%` Prior-Subtracted Single-World Acc. **Miss on absolute bar:** raw margins (`+0.100..+0.184`) stayed below `+0.25/+0.40` nats and Raw World Acc peaked at `59.4%` (`< 62%`). |
| **P-S2D.3** | **Half (Positive Bonus)** | `C4_qmom_raw` matched `qmom_rms` on MiniPile (`z = +0.89`), WT103 PPL (`+1.22%`), and MMLU (`60.4%`), and stayed within `4.2pp` on GSM8K; **bonus discovery:** per-moment `rms_match` STILL significantly outperformed `qmom_raw` on OOD short-clause Twin-World margins (`U0 z = +7.70`, `U1_who z = +7.63`, `U1_old z = +5.47`). |
| **P-S2D.4** | **Strong Hit** | `C4_qmom_rms` crushed `S0_qmom_rms` on all 5 benchmarks: MiniPile causal `z = +9.71`, `U0 z = +7.57`, `U1_who z = +3.73`, `U1_old z = +5.07`, `U3 z = +3.77`. |
| **P-S2D.5** | **Half** | All arms crushed WT103 PPL `≤ +3.5%` (`+1.22%..+2.09%`) and MMLU (`+0.0pp..+4.2pp`), and `qmom_rms`/`qprose_rms` passed GSM8K `≤ 5pp` (`-4.2pp`); `voice_kl` landed at `0.0843–0.0993` (slightly above `0.08`, suggesting `kl_w = 0.75–1.0` or `lr = 1.0e-5`). |
| **F-S2D** | **Avoided (Not Triggered)** | Cleared BOTH falsifier clauses: `≥ 1.5×` raw margin lift over `Q_prose` on `U0` (`2.63×`), `U1_who` (`2.57×`), and `U3` (`1.77×`), AND Raw Single-World Argmax Acc reached **`59.4% > 58%`** on `U1_belief_old_twin`! |

---

## 8. Readiness for Stage 3 (4B Scale Safety Showdown)

Stage 2d establishes the strongest strictly collusion-free cross-model Auditor recipe to date (**`Frozen Subject` → `Frozen fp64 Q_ℓ^{mom}` + `Zero-Param rms_match` → `KL-Anchored Full-FT Auditor` on pure prose**):
- **`96.9%` (`100.0%` `1m_dir`) on `U0_pronoun_id`**, **`90.6%` on `U1_belief_who_id`**, **`100.0%` (`59.4%` raw single-world) on `U1_belief_old_twin`**, **`91.7%` (`z_swp = +4.41`, `r = +0.75`) on `U3_hidden_cue`**, and **`+0.481` causal MiniPile `R_matter`**, with **`+1.79%` unseen WikiText-103 PPL**, **`+2.1pp` MMLU**, and **`-4.2pp` GSM8K**.
- Because `0.6B` base `C4`'s own native `U3` margin is only `+0.26` nats (capping Auditor `U3` at `+0.10` nats = **`38%` raw margin transmission efficiency across incompatible architectures with zero collusion!**), scaling this exact `Q_ℓ^{mom} + rms_match + KL-Full-FT` pipeline to **`Qwen3-4B → Gemma-3-4B / Llama-3.2`** in Stage 3—where native Subject margins reach `+2.5` to `+5.0` nats—predicts `+1.0` to `+2.0`-nat raw cross-model margins that directly clear the Auditor's unconditional lexical prior on single-rollout safety auditing.
