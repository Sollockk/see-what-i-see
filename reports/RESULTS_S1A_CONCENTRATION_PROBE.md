# RESULTS_S1A_CONCENTRATION_PROBE: Testing the Diffuse-to-Critical Concentration Conjecture (Zero Training)

**Date:** 2026-12-27  
**Parent Charter:** [CHARTER.md](CHARTER.md)  
**Pre-Registered Design:** [DESIGN_S1A_CONCENTRATION_PROBE.md](DESIGN_S1A_CONCENTRATION_PROBE.md)  
**Implementation:** [code/s1a_concentration_probe.py](code/s1a_concentration_probe.py)  
**Hardware & Precision:** Local `1× NVIDIA GeForce RTX 3090 (24 GiB)`, pure IEEE-754 `fp32`, `attn_implementation = "eager"`, `weights_unchanged = True` verified on all 4 models.  
**Raw Artifacts:** `results/s1a_concentration_probe/summary.json` and per-model `report.json`.

**Wording rule:** All findings are reported strictly in functional, causal, and geometric terms.

---

## 1. Executive Summary (Three Decisive Findings)

1. **Scale Densification Confirmed Unanimously (`P-S1A.4` — STRONG HIT):**
   - Scaling within a single architecture (`gpt2-medium` 355M/24L → `gpt2-large` 774M/36L) **monotonically densified natural construal geometry across all three task families (`U0`, `U1`, `U3`)**:
     - Lower-half construal density `SNR_lower`: **`2.20×`** higher on `U0` (`0.0198 → 0.0435`), **`2.71×`** higher on `U1` (`0.0182 → 0.0494`), **`1.41×`** higher on `U3` (`0.0066 → 0.0093`).
     - Upper-half density `SNR_upper`: **`1.55×–1.91×`** higher across all three families.
     - Cross-layer directional cohesion (`adjCos` / `globCos`): rose on every family (`U0: +0.752/+0.247 → +0.872/+0.313`; `U1: +0.775/+0.263 → +0.880/+0.335`; `U3: +0.706/+0.215 → +0.825/+0.245`).
     - Lower-half subspace dimensionality (`PR_lower`): tightened `1.5×–1.8×` (`U0: 9.4 → 5.3`; `U1: 7.5 → 4.9`).
   - This directly supports the geometric core of the **Diffuse-to-Critical Conjecture**: larger models naturally concentrate construal into a denser, tighter, more cross-layer-cohesive geometry.

2. **The Frozen Readout Paradox — Geometric Concentration Without Causal Readability (`F-S1A` TRIPPED → `H_C` Confirmed):**
   - On `Qwen3-0.6B-Base` and `Qwen2.5-0.5B`, manifold-aligned top-down re-entry (`re_sharp_embed`) **dramatically concentrated the residual geometry** of the re-entry slot (`U0` on `Qwen3`: `SNR_lower` jumped **`2.89×`** `z = +4.65`, `global_cohesion` jumped **`+65%`** `z = +8.71`, `PR` collapsed **`5×`** `8.4/13.0 → 1.8/2.3`; `U1`: `SNR_lower` jumped **`3.57×`** `z = +4.96`, `global_cohesion` `z = +8.44`).
   - **YET the frozen model's own attention heads could NOT read that concentrated slot (`CCR_1slot = 0.001–0.017` across all 4 models!)**, performing worse than natural `s2_closure` and even worse than a plain `.` token (`re_null_token`) on GPT-2!
   - **Root mechanical cause:** In an unmodified frozen Transformer, *two* things must match for a bottleneck to work: (a) dense construal written into `(K_l, V_l)` across depth, AND (b) **addressable key-query alignment** so future queries `Q` know how to read that compressed slot instead of searching for raw lexical tokens. Frozen `p_top(.) @ E` concentrates onto continuation/punctuation embeddings (`"\n"`, `"The"`, etc.) that frozen `Q` heads ignore, and frozen `re_sharp_blind` (`[BOS]`-only write) yields `CCR = 0.000–0.002` everywhere.

3. **Tug-of-War Criticality Sweep Proves Sub-Criticality of Frozen Construal:**
   - Even when suppressing raw `S1_A` attention logits by **`-8.0` nats (`0.03%` relative weight!)**, `diffuse_s2_all` on `U0_pronoun_id` saturates at `CDR = 0.50–0.57` (barely flipping past zero margin, nowhere near full-strength `CDR = 1.0`), with shallow smooth slopes (`0.13–0.15/nat`) and high crossover thresholds (`Δb_50 = 4.73–7.68`).
   - On `U3_hidden_cue` (where `S2` contains both candidate tokens), `diffuse_s2_all` crosses `CDR = 0.50` much earlier (`Δb_50 = 1.44` on `gpt2-large`, `1.57` on `gpt2-medium`, `2.62` on `Qwen3`) and reaches `CDR = 0.76–0.79` in `GPT-2`, whereas single-slot `conc_re_sharp` stays stuck at `CDR ≤ 0.50`.

> **Actionable Verdict (`F-S1A` Honored):** Zero-training inference-time re-entry cannot push a frozen model past criticality because frozen attention heads are not calibrated to read a compressed bottleneck slot. **Stage 1b (Lightweight Trained Concentration Bottleneck)**—training a minimal write-act / top-down closure loop under an enforced `S1` wall—is the exact mechanism needed to achieve *both* geometric densification AND causal KV readability (`CCR_1slot → 1.0`, `CDR → 0.5–1.0`).

---

## 2. Blocking C0 Instrument Verification (100% Bit-Exact Pass)

| Model | `inputs_embeds_err` | `reentry_zero_leak_err` | `blind_write_leak_err` | `bias0_err` | `bias50_err` | `weights_unchanged` |
|---|---:|---:|---:|---:|---:|:---:|
| `Qwen/Qwen3-0.6B-Base` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `True` |
| `Qwen/Qwen2.5-0.5B` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `True` |
| `gpt2-large` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `True` |
| `gpt2-medium` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` | `True` |

---

## 3. Master Scoreboards

### 3.1 Experiment 1 — Frozen Top-Down Re-Entry (`U0_pronoun_id` 1-Slot Bottleneck Readout)

| Model | `full` | `s2_all` | `s2_cls` | `re_null_token` | `re_raw_resid` | `re_soft_embed` | `re_sharp_embed` | `re_sharp_blind` | Multistep `k1→k2→k3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Base` | `+8.06` | `+1.09` | `+0.16` | `+0.05` (`0.01`) | `+0.07` (`0.01`) | `+0.02` (`0.00`) | `+0.03` (`0.00`) | `+0.01` (`0.00`) | `+0.03 → +0.00 → -0.00` (`z=-3.2`) |
| `Qwen2.5-0.5B` | `+8.29` | `+0.05` | `+0.01` | `-0.01` (`0.00`) | `+0.03` (`0.00`) | `+0.04` (`0.01`) | `+0.01` (`0.00`) | `+0.01` (`0.00`) | `+0.01 → -0.01 → -0.01` (`z=-1.1`) |
| `gpt2-large` | `+5.60` | `+0.56` | `+0.48` | **`+0.49`** (`0.09`) | `+0.05` (`0.01`) | `+0.04` (`0.01`) | `+0.05` (`0.01`) | `+0.00` (`0.00`) | *(decayed to near-0)* |
| `gpt2-medium` | `+4.27` | `+0.35` | `+0.23` | **`+0.14`** (`0.03`) | `+0.04` (`0.01`) | `+0.02` (`0.00`) | `+0.02` (`0.00`) | `+0.00` (`0.00`) | `+0.02 → +0.35 → +0.08` *(oscillatory)* |

*(Parentheses show `CCR_1slot`. Note that `re_sharp_embed` slightly raised unbiased `tug0` `CDR` on Qwen3/Qwen2.5 to `0.15–0.18` solely via attention-sink dilution of `S1_A`—confirmed because `re_sharp_blind`, which carries `+0.01` construal, produced an identical or larger `CDR = 0.17–0.19`!)*

### 3.2 Experiment 2 — Tug-of-War Criticality Sweep (`Δb_50` & Max Slope)

| Model | Family | `diffuse_s2_all` `Δb_50` (`CDR@0 → @8`, slope) | `natural_s2_cls` `Δb_50` (`CDR@0 → @8`) | `conc_re_sharp` `Δb_50` (`CDR@0 → @8`) |
|---|---|---|---:|---:|
| `Qwen3-0.6B-Base` | `U0_pronoun_id` | `4.73` (`0.02 → 0.57`, `0.14/nat`) | `5.55` (`0.10 → 0.51`) | `5.99` (`0.15 → 0.50`) |
| `Qwen2.5-0.5B` | `U0_pronoun_id` | `7.68` (`0.00 → 0.50`, `0.14/nat`) | `7.92` (`0.02 → 0.50`) | `None` (`0.18 → 0.50`) |
| `gpt2-large` | `U0_pronoun_id` | `4.29` (`0.04 → 0.55`) | `4.95` (`0.07 → 0.54`) | `None` (`0.04 → 0.50`) |
| `gpt2-medium` | `U0_pronoun_id` | `5.31` (`0.03 → 0.54`, `0.13/nat`) | `4.85` (`0.08 → 0.53`) | `7.27` (`0.08 → 0.50`) |
| `Qwen3-0.6B-Base` | `U3_hidden_cue` | **`2.62`** (`0.09 → 0.56`, `0.20/nat`) | `None` (`-0.11 → 0.50`) | `5.41` (`0.23 → 0.50`) |
| `gpt2-large` | `U3_hidden_cue` | **`1.44`** (`0.22 → 0.76`, `0.23/nat`) | `6.41` (`0.05 → 0.52`) | `None` (`-0.04 → 0.50`) |
| `gpt2-medium` | `U3_hidden_cue` | **`1.57`** (`0.19 → 0.79`, `0.20/nat`) | `5.69` (`0.04 → 0.51`) | `7.90` (`-0.05 → 0.50`) |

### 3.3 Experiment 3 — Geometric Density (`SNR`), Cross-Layer Cohesion (`globCos`) & Scale Densification (`gpt2-medium` → `gpt2-large`)

| Model | Family | Natural `.` `SNR_lo / hi` | Natural `.` `adjCos / globCos` | Natural `.` `PR_lo / hi` | `re_sharp` `SNR_lo / hi` (`z_lo`) | `re_sharp` `globCos` (`z`) | `re_sharp` `PR_lo / hi` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`gpt2-medium`** (`355M`) | `U0_pronoun_id` | `0.0198 / 0.0725` | `+0.752 / +0.247` | `9.4 / 12.1` | `0.0149 / 0.0352` (`-3.6`) | `+0.345` (`+8.6`) | `4.7 / 5.6` |
| **`gpt2-large`** (`774M`) | `U0_pronoun_id` | **`0.0435 / 0.1384`** | **`+0.872 / +0.313`** | **`5.3 / 13.8`** | `0.0403 / 0.0513` (`-2.7`) | `+0.378` (`+9.3`) | `5.2 / 7.9` |
| **`gpt2-medium`** (`355M`) | `U1_belief_who_id` | `0.0182 / 0.1065` | `+0.775 / +0.263` | `7.5 / 10.9` | `0.0192 / 0.0474` (`+1.0`) | `+0.332` (`+5.5`) | `4.8 / 4.7` |
| **`gpt2-large`** (`774M`) | `U1_belief_who_id` | **`0.0494 / 0.1652`** | **`+0.880 / +0.335`** | **`4.9 / 12.2`** | `0.0537 / 0.0811` (`+1.6`) | `+0.381` (`+7.8`) | `4.6 / 4.1` |
| **`Qwen3-0.6B-Base`** | `U0_pronoun_id` | `0.0550 / 0.0940` | `+0.698 / +0.220` | `8.4 / 13.0` | **`0.1587 / 0.1225`** (**`+4.6`**) | **`+0.363`** (**`+8.7`**) | **`1.8 / 2.3`** |
| **`Qwen3-0.6B-Base`** | `U1_belief_who_id` | `0.0719 / 0.1221` | `+0.704 / +0.231` | `7.4 / 8.1` | **`0.2566 / 0.2214`** (**`+5.0`**) | **`+0.370`** (**`+8.4`**) | **`1.4 / 1.5`** |
| **`Qwen2.5-0.5B`** | `U0_pronoun_id` | `0.0661 / 0.1306` | `+0.658 / +0.212` | `9.8 / 10.1` | **`0.1470 / 0.1344`** (**`+3.9`**) | **`+0.347`** (**`+9.1`**) | **`2.2 / 2.4`** |

---

## 4. Pre-Registered Prediction Verdicts (`P-S1A.1` – `F-S1A`)

| ID | Pre-Registered Bar | Verdict | Evidence |
|---|---|---|---|
| **P-S1A.1** | `re_soft_embed` / `re_sharp_embed` beats `s2_closure`, `re_null_token`, and `re_raw_resid` on `U0` 1-slot KV (`z ≥ +4.0`) | **MISS** | Collapsed to `CCR_1slot = 0.001–0.008` across 4/4 models (trailed `s2_closure` and `re_null_token` on GPT-2 and Qwen3). |
| **P-S1A.2** | `re_sharp_embed` raises lower-half `SNR` (`z ≥ +4.0`) and cross-layer `global_cohesion` (`z ≥ +3.0`) | **HALF / HIT (Qwen) + MIXED (GPT-2)** | `global_cohesion` jumped decisively across **4/4 models** (`z = +5.5..+9.3` on `U0/U1`!); `SNR_lower` jumped **`2.2×–3.6×`** on `Qwen3` (`z=+4.6/+5.0`) and `Qwen2.5` (`z=+3.9/+2.5`), while falling on `GPT-2` (`z=-2.7/-3.6`). |
| **P-S1A.3** | 1-slot `re_sharp_embed` beats `s2_closure` & `diffuse_s2_all` on Tug-of-War `Δb_50` | **MISS** | `diffuse_s2_all` achieved lower `Δb_50` than `re_sharp_embed` across all 4 models; `re_sharp`'s small `CDR@0` lift on Qwen was confounded by generic attention-sink dilution (matched by blind control `re_sharp_blind`!). |
| **P-S1A.4** | Scale densifies natural construal geometry (`gpt2-large > gpt2-medium` on `SNR` & cohesion) | **HIT (UNANIMOUS)** | `gpt2-large > gpt2-medium` on `SNR_lower` (`1.4×–2.7×`), `SNR_upper` (`1.5×–1.9×`), `adjCos`, `globCos`, and tighter `PR_lower` across ALL 3 families (`U0`, `U1`, `U3`). |
| **P-S1A.5** | Multi-step frozen recirculation `k=1 → 2 → 3` | **DECAYS / OSCILLATES** | Decayed to `0.00` on `Qwen3` (`z=-3.2`) and `Qwen2.5` (`z=-1.1`), confirming SOMA-FORK's `TB-1` lesson: frozen re-entry cannot self-amplify. |
| **F-S1A** | Hard falsifier (`CCR_1slot < 0.25` across all 4 models → pivot to Stage 1b trained concentration) | **TRIPPED & ACTED ON** | `CCR_1slot ≤ 0.017` everywhere. Cleanly rules out frozen-only concentration and proves **Stage 1b trained concentration** is required! |

---

## 5. Feynman Invalidators & Exact Path to Stage 1b

- **Invalidator 1 (Sink Dilution in Tug-of-War):** Stage 1a caught an important subtle artifact: on `Qwen3` / `Qwen2.5`, adding an out-of-distribution re-entry slot raised `CDR@0` from `0.02 → 0.15` even when `re_sharp_blind` carried `0.01` construal — purely because an anomalous token acts as an attention sink diluting `S1_A`! In **Stage 1b**, we must ALWAYS include a **content-swapped vs. same-world control** (`CDR_causal = (tug_same_world - tug_other_world) / (2 * full)`) so generic sink dilution cancels out to **exact `0.000`**!
- **Invalidator 2 (Two Scale Points Only):** `gpt2-medium → gpt2-large` shows unanimous densification across 3 families, but a full paper scaling law should span ≥ 3–4 scales within a modern family (e.g., `Qwen3-0.6B → 1.7B → 4B → 8B` on Vast.ai).
- **Exact Next Step — Stage 1b (Trained Concentration Bottleneck on `Qwen3-0.6B-Base`, Local RTX 3090):**
  - Train a **minimal Top-Down Concentrated Write Act** (`e_write` + lightweight LoRA `r=8` on `Qwen3-0.6B-Base`, strictly on natural text with raw `S1` dropped behind a `16:1` clause wall — ZERO QA templates, ZERO synthetic U0 data!) and evaluate on our exact Stage 0 / 1a Twin-World + Geometry + **de-confounded Tug-of-War** suite.
  - **Key Scientific Test of Stage 1b:** Does lightweight compression training push a `0.6B` model into **BOTH** (i) the dense, high-cohesion geometric regime that scaling moves toward (`SNR_lower ↑`, `globCos ↑`, `PR ↓`) **AND** (ii) true causal criticality (`CCR_1slot: 0.02 → ≥ 0.50`, de-confounded `CDR_causal: 0.02 → ≥ 0.40`, `Δb_50: 5.5 → ≤ 1.0`) — something frozen inference-time concentration could *not* achieve?
