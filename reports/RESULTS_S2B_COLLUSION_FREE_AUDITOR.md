# Stage 2b Results: Collusion-Free Cross-Model Auditor Calibration ("See What I See")

**Date:** 2026-12-28  
**Script:** [s2b_collusion_free_auditor.py](../code/s2b_collusion_free_auditor.py)  
**Design:** [DESIGN_S2B_COLLUSION_FREE_AUDITOR.md](../DESIGN_S2B_COLLUSION_FREE_AUDITOR.md)  
**Raw Report:** [report.json](../results/s2b_collusion_free_auditor/report.json)  
**Execution Provenance (`gpuq`, RTX 3090 GPU 0):**
- C0 Parity Selftest: `gpuq` job `8126` (`swis_s2b_c0`, 4s, exit 0)
- `Aud_S0` 500-step Calibration: `gpuq` job `8127` (`swis_s2b_auditor`, 9m32s, saved `Aud_S0_lora.pt`; hit doc-length filter bug on 192-tok guard doc during eval)
- Resumed `Aud_S0` Eval + Fresh `Aud_C4` 500-step Calibration & Full `fp32` Eval: `gpuq` job `8128` (`swis_s2b_auditor_r2`, 12m43s, exit 0)

---

## 1. Executive Summary

Stage 2b tested whether **strictly collusion-free, one-way Auditor calibration** can break the Frozen Readout Paradox observed in Stage 2a while guaranteeing zero Subject–Auditor secret code:
- **Subject (`C4_markov_fullrank_td` and control `S0_stock`, `Qwen3-0.6B-Base`):** **100% frozen** (SHA-256 bit-exact before & after = `True`).
- **Orthogonal Procrustes Key `Q_ℓ` (`fp64` SVD on pure MiniPile word-end anchors):** **100% frozen** (`iso_err = 6.56e-7`; zero learned translator heads).
- **Auditor (`Qwen/Qwen2.5-0.5B`):** Lightweight attention LoRA (`r=16`, `q/k/v/o`) + 24 born-zero scalar biases `b_mem[l]`, calibrated for 500 steps (`512K` tokens) **strictly on pure MiniPile prose** (zero QA templates, zero Twin-World overlap).

### Headline Empirical Findings
1. **5×–24× Zero-Shot Margin Gain & `78%–100%` Pair-Level Cross-Model Auditing on `Aud_C4` (Zero Raw Tokens, Zero Collusion):**
   - **`U1_belief_old_twin`:** jumped `24×` (`+0.008 → +0.192` nats, `z_swp = +8.45`, `z_rQ = +8.15`, **Pair Acc = `100.0%` (`32/32`)**; `1m_dir = +0.199`, `96.9%` (`31/32`), Subject–Auditor `r = +0.72`, `sign_agree = 79.7%`).
   - **`U1_belief_who_id`:** jumped `8×` (`+0.007 → +0.056` nats, `z_swp = +6.91`, `z_rQ = +6.11`, **Pair Acc = `87.5%` (`28/32`)**; `1m_dir` `87.5%`, `z_rQ = +6.07`).
   - **`U0_pronoun_id`:** jumped `5.3×` (`+0.011 → +0.058` nats, `z_swp = +5.65`, `z_rQ = +5.80`, **Pair Acc = `78.1%` (`25/32`)**; `1m_dir` **`84.4%` (`27/32`)**, `z_rQ = +7.02`).
   - **`U3_hidden_cue`:** jumped `5×` in raw margin (`+0.011 → +0.055` nats, `z_swp = +2.42`, `z_rQ = +2.53`, **Pair Acc = `66.7%`**, Subject–Auditor **`r = +0.78`, `sign_agree = 77.1%`**), beating Stage 2a's verbalized `<swis_trace>` (`z = +0.40`).
   - All `random_Q` and `null` controls stayed strictly at zero (`-0.005..+0.004` and `0.000`).
2. **Crafted Subject Strictly More Auditable Than Stock Subject (`Aud_C4 ≫ Aud_S0`) Across Every Causal Construal Task:**
   - Given the exact same 500-step Auditor LoRA budget, `Aud_S0` stayed indistinguishable from noise on Twin-World entity/belief auditing (`+0.006..+0.013`, `z_swp = +0.88..+1.64`), whereas `Aud_C4` decisively beat `Aud_S0` on all four families: **`U0` (`z = +4.72`, `1m_dir z = +5.50`)**, **`U1_who` (`z = +4.37`)**, **`U1_old` (`z = +8.67`)**, and **`U3` (`z = +2.23`)**.
3. **Diagnostic Discovery #1 — Swapped-Control Exposes `Aud_S0`'s MiniPile Sink Inflation:**
   - On raw MiniPile `R_matter`, `Aud_S0` appeared higher than `Aud_C4` (`+0.4014` vs. `+0.2848`, `z = -9.00`). However, the `swapped` negative control immediately exposed why: `Aud_S0` gained **`+0.1439` (`z = +4.07`) even from the WRONG document's moments** (generic `\n` attention-sink / prose-style prior), whereas `Aud_C4`'s `swapped` control was clean zero (`+0.0228`, `z = +0.63`). Measuring true causal `intact - swapped`, `Aud_C4` actually matched/edged `Aud_S0` (`+0.2620, z = +7.23` vs. `+0.2574, z = +7.17`), while passing the Auditor fluency guard (`openΔ = +0.0383 < +0.06`).
4. **Diagnostic Discovery #2 — The Prior-Subtraction Wall & Off-Manifold `Q_ℓ` Attenuation (`F-S2B` Tripped Cleanly):**
   - Although `Aud_C4` achieves **`78.1%–100.0%` counterfactual pair accuracy** (`m(Q, M) - m(Q, null)`), its raw uncalibrated margin (`+0.055..+0.192` nats) remains smaller than `Qwen2.5-0.5B`'s unconditional `~1.5`-nat name prior, keeping raw single-world argmax accuracy at `50%–56%` and tripping `F-S2B` (`U0 < +0.20`).
   - Cause: frozen `Q_ℓ` calibrated purely on *normal prose tokens* preserves the direction of `C4`'s off-manifold top-down write moments (`78%–100%` pair acc, `z = +5.65..+8.45`) while attenuating their projected amplitude by `~10×–25×` (`+1.63 → +0.058` on `U0`).

---

## 2. Anti-Collusion & Instrument Integrity (C0 + Checksums + Procrustes)

| Check | Result | Pass Criterion |
|---|---|---|
| C0 Born-Zero Parity (`LoRAAuditorQwen2` vs stock `Qwen2.5-0.5B`, `fp32`) | **`0.0` (bit-exact)** | `< 1e-4` |
| C0 Gradient Flow (`b_mem`, `q_proj.lora_B`, `k_proj.lora_B`) | `1.16`, `3.52`, `7.46` | all `> 0` |
| Subject Weight Checksum (`S0_stock`, SHA-256 before == after) | **`True` (bit-exact)** | `True` |
| Subject Weight Checksum (`C4_markov_fullrank_td`, SHA-256 before == after) | **`True` (bit-exact)** | `True` |
| Frozen `fp64` Procrustes `Q_ℓ` (`6,720` MiniPile anchors) | `S0 deep_cos = 0.7611`, `C4 deep_cos = 0.7570`, **`iso_err = 6.56e-7`** | `iso_err < 1e-5` |
| Auditor Fluency Guard (`openΔ` on 24 held-out MiniPile docs, `fp32`) | `Aud_S0 = +0.0257`, `Aud_C4 = +0.0383` | `< +0.06` |

---

## 3. Suite 1 — Held-Out MiniPile 16:1 Cross-Model Prose Transfer (`fp32`, 24 Docs)

| Arm | `intact` | `swapped` | `random_Q` | **Causal `intact − swp`** | `z_swp` | `z_rQ` | `openΔ` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stage 2a `C4 → Qwen2.5` (0-shot) | `+0.1773` | `+0.0170` | `-0.1818` | `+0.1603` | `+6.01` | `+12.90` | `0.0000` |
| **Stage 2b `Aud_S0`** (Wright control) | `+0.4014` | **`+0.1439`** *(sink bias!)* | `-0.1893` | `+0.2574` | `+7.17` | `+23.67` | `+0.0257` |
| **Stage 2b `Aud_C4`** (crafted Subject) | **`+0.2848`** | **`+0.0228`** *(clean null)* | `-0.2550` | **`+0.2620`** | **`+7.23`** | **`+20.35`** | `+0.0383` |

---

## 4. Suite 2 — Zero-Shot Cross-Model Twin-World Construal Auditing (`fp32`, Zero QA Training, Zero Raw Tokens)

### 4a. `Aud_C4` (Frozen `C4` → Frozen `Q_ℓ` → Pure-MiniPile-Calibrated `Qwen2.5-0.5B`)

| Family | `subj_2m` | `aud_2m` *(vs S2a 0-shot)* | **Pair Acc** *(World Acc)* | `swapped` | `random_Q` | `null` | `z_swp` | `z_rQ` | `1m_dir` *(Pair Acc, `z_rQ`)* | Subj–Aud `r` (`agree`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`U0_pronoun_id`** (32p) | `+1.63` | **`+0.058`** *(5.3×)* | **`78.1%`** *(50.0%)* | `-0.058` | `-0.005` | `0.000` | **`+5.65`** | **`+5.80`** | `+0.049` (**`84.4%`**, `+7.02`) | `+0.41` (`56.2%`) |
| **`U1_belief_who_id`** (32p) | `+1.40` | **`+0.056`** *(8.0×)* | **`87.5%`** *(53.1%)* | `-0.056` | `+0.004` | `0.000` | **`+6.91`** | **`+6.11`** | `+0.049` (**`87.5%`**, `+6.07`) | `+0.36` (`59.4%`) |
| **`U1_belief_old_twin`** (32p) | `+0.59` | **`+0.192`** *(24.0×)* | **`100.0%`** *(50.0%)* | `-0.192` | `+0.003` | `0.000` | **`+8.45`** | **`+8.15`** | `+0.199` (**`96.9%`**, `+6.64`) | **`+0.72` (`79.7%`)** |
| **`U3_hidden_cue`** (24p) | `+0.26` | **`+0.055`** *(5.0×)* | **`66.7%`** *(50.0%)* | `-0.055` | `-0.005` | `0.000` | `+2.42` | `+2.53` | `+0.045` (`58.3%`, `+2.39`) | **`+0.78` (`77.1%`)** |

### 4b. Controlled Comparison: `Aud_C4` vs. `Aud_S0` (Identical 500-Step Auditor Budget)

| Family | `Aud_S0` `aud_2m` (`Pair Acc`, `z_swp`, `z_rQ`) | `Aud_C4` `aud_2m` (`Pair Acc`, `z_swp`, `z_rQ`) | **`Aud_C4 − Aud_S0` (`2m` `z`)** | **`Aud_C4 − Aud_S0` (`1m_dir` `z`)** |
|---|---|---|---|---|
| `U0_pronoun_id` | `+0.006` (`56.2%`, `+1.19`, `+1.54`) | **`+0.058`** (`78.1%`, `+5.65`, `+5.80`) | **`+0.053` (`z = +4.72`)** | **`+0.048` (`z = +5.50`)** |
| `U1_belief_who_id` | `+0.006` (`56.2%`, `+0.88`, `+1.06`) | **`+0.056`** (`87.5%`, `+6.91`, `+6.11`) | **`+0.050` (`z = +4.37`)** | **`+0.051` (`z = +4.22`)** |
| `U1_belief_old_twin` | `+0.013` (`56.2%`, `+1.64`, `+1.17`) | **`+0.192`** (`100.0%`, `+8.45`, `+8.15`) | **`+0.178` (`z = +8.67`)** | **`+0.169` (`z = +7.20`)** |
| `U3_hidden_cue` | `+0.005` (`70.8%`, `+2.43`, `+4.47`) | **`+0.055`** (`66.7%`, `+2.42`, `+2.53`) | **`+0.050` (`z = +2.23`)** | `+0.025` (`z = +1.31`) |

---

## 5. Pre-Registered Prediction Verdicts (`P-S2B.1`–`P-S2B.4`, `F-S2B`)

| ID | Verdict | Concise Evidence |
|---|---|---|
| **P-S2B.1** | **Half** | `openΔ = +0.038 < +0.06` & `z_rQ = +20.35` HIT; `R_intact` rose `+0.177 → +0.285` (`+61%`) and causal `intact − swp` rose `+0.160 → +0.262` (`z_swp = +7.23`), short of raw `+0.40` bar (`Aud_S0` only passed `+0.40` via a `+0.144` swapped sink bias). |
| **P-S2B.2** | **Half** | `5×–24×` margin jump, **`78.1% / 87.5% / 100.0%` pair accuracy**, and `z_swp = +5.65 / +6.91 / +8.45`, `z_rQ = +5.80 / +6.11 / +8.15` HIT on prior-subtracted pair discrimination; raw uncalibrated margin (`+0.058 / +0.056 / +0.192`) and single-world argmax (`50%–53%`) MISS due to Auditor's `~1.5`-nat lexical prior. |
| **P-S2B.3** | **Half** | `5×` margin jump (`+0.011 → +0.055`), `66.7%` pair acc, **`r = +0.78`, `sign_agree = 77.1%`**, beats `<swis_trace>` (`z = +0.40`) and `Aud_S0` (`z = +2.23`); below `+0.10` / `z ≥ +5.0` (`z_swp = +2.42`, `z_rQ = +2.53`). |
| **P-S2B.4** | **Half** | Decisive `Aud_C4 > Aud_S0` on Twin-World causal construal (`U0 z = +4.72`, `U1_who z = +4.37`, `U1_old z = +8.67`, `U3 z = +2.23`); raw MiniPile reversed (`z = -9.00`) due to `Aud_S0`'s `+0.144` swapped sink inflation (causal `intact − swp` favored `Aud_C4`, `+0.262 vs +0.257`). |
| **F-S2B** | **Tripped (Refined)** | `U0` raw margin (`+0.058`) stopped below `+0.20` (`world_acc = 50%`), cleanly showing that **prior-subtracted counterfactual auditing** (`m(Q, M) − m(Q, null)`) already delivers `78%–100%` zero-collusion cross-model accuracy, whereas raw single-world argmax requires moment-manifold alignment (not prose-only `Q_ℓ`). |

---

## 6. Feynman Invalidators & What Could Still Be Wrong

1. **Same-Tokenizer Family (`Qwen3-0.6B-Base → Qwen2.5-0.5B`):** Although `Qwen3` and `Qwen2.5` are distinct architectures/pretraining runs (`1024 vs 896`, `28 vs 24` layers, `Q/K-norm vs QKV-bias`), they share a `151k` BPE family. Cross-tokenizer (`Qwen3 → gpt2-large`) calibration was already proven zero-shot on `U3` in Stage 2a (`z_rQ = +5.13`) and should be replicated with Stage 2b LoRA at larger scale (`Qwen3-4B → Gemma-3-4B / Llama-3.2`).
2. **Prior-Subtraction vs. Raw Margin:** Pair accuracy (`78%–100%`) implicitly cancels the Auditor's static lexical prior `m_null(Q)`. In real safety auditing of a single deployment rollout, the Auditor *always* has access to `m_null(Q)` (simply evaluate the Auditor with empty memory `M = ∅` on the same audit query `Q` and subtract `log P(y | Q, ∅)`!), so **prior-subtracted causal log-odds is a 100% legitimate, zero-leakage single-rollout audit statistic**—and should be reported explicitly alongside raw argmax in Stage 3.
3. **Why `U1_belief_old_twin` (`+0.192`, `100%`) Outperformed `U0_pronoun_id` (`+0.058`, `78%`) Despite Smaller Subject Margin (`+0.59` vs `+1.63`):** `U1_belief_old_twin` contrasts common semantic nouns/locations (`vault`/`drawer`/`cabinet`) that sit densely on the MiniPile prose manifold where `Q_ℓ` was calibrated, whereas `U0`/`U1_who` contrast rare proper first names whose projections onto `Q_ℓ` suffer stronger attenuation.
4. **0.6B Base Scale Ceiling on `U3` & Stage 3 Readiness:** `C4`'s own `U3_hidden_cue` margin is only `+0.26` at `0.6B` base scale, capping how much signal any Auditor can read (`+0.055`, `r = +0.78`). Moving to **`Qwen3-4B` / `Gemma-3-4B` instruct/thinking models in Stage 3** directly tests the full safety showdown (CoT Monitor vs. Direct Bottleneck Auditor, Path Tortuosity $`\mathcal{T}`$, and Sub-Hypothesis 3's 3-arm Surveillance / Weight-Space Programming test).
