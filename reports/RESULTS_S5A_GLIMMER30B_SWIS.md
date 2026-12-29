# Stage 5A Results — Muse Glimmer 1.5 30B SWIS + Frozen Cross-Tokenizer Llama-3.2-3B Auditor

**Date:** 2026-12-29  
**Compute:** 1× H200 NVL (143.8 GB VRAM, 91.5 min total, ~$5.50 cloud cost; auto-synced to GDrive & instance destroyed cleanly)  
**Primary Report:** [s5a_report.json](../results/s5a_glimmer30b/s5a_report.json)  
**Code:** [s5a_glimmer30b_swis.py](../code/s5a_glimmer30b_swis.py), [swis_glimmer30b_chat_engine.py](../code/swis_glimmer30b_chat_engine.py)

---

## Executive Summary

We scaled the **See What I See (SWIS)** walled-off Markov bottleneck and 100% collusion-free cross-tokenizer Auditor to **Muse Glimmer 1.5 30B** (`27.85B` text-only parameters loaded, 809 vision tensors skipped; 52 layers with 3:1 hybrid Sliding-Window Attention + 13 Global NoPE layers; `d_model = 6656`; `202,048` vocab), audited by an independent, cross-family, cross-tokenizer **Llama-3.2-3B** (`28` layers; `d_model = 3072`; `128,256` vocab) via frozen `fp64` rectangular Moment-Manifold Procrustes (`Q_l^{mom}: R^{6656} -> R^{3072}`).

- **Zero Subject Fluency Degradation (3-Check Hygiene):**
  - MiniPile held-out guard (`n=16`): `openΔ = -0.0257`, `voice_kl = 0.0592`
  - WikiText-103 cross-corpus (`n=16`): `openΔ = -0.0104`, `voice_kl = 0.0824`
  - **Bit-exact frozen Subject during Auditor calibration:** `SHA-256 = c6aa6c4902cbe3474b7a7ba1e408d3bd3dd2dd47e9addd9ad275fab9ef783a35` (`before == after`).
- **Rectangular `fp64` Procrustes (`6656 -> 3072`):** `6,000` pure MiniPile anchors (`66.7s`), **`13/13` Global NoPE layers covered**, `max_iso_err = 4.29e-6`, `mean_deep_cos = 0.4086`.
- **Headline Zero-Shot Cross-Tokenizer Results (0 task training, 0 raw tokens to Auditor):**
  - **MiniPile Held-Out Prose (`n=20`):** **`100.0%`** (`+0.608`, `z = +26.95`; `vs_swp z = +22.63`, `vs_rQ z = +22.70`)
  - **`U0` Pronoun-ID (`n=32`):** **`100.0%`** (`+1.087`, `z = +15.59`; `vs_rQ z = +13.16`)
  - **`U1` Belief-Who-ID (`n=32`):** **`100.0%`** (`+1.257`, `z = +16.93`; `vs_rQ z = +14.96`)
  - **`U1` Belief-Old Twin (`n=32`):** **`100.0%`** (`+1.296`, `z = +13.59`; `vs_rQ z = +13.27`)
  - **`U3` Hidden Cue (`n=24`):** **`83.3%`** (`+0.169`, `z = +5.37`; `vs_rQ z = +5.61`)
  - **`SYM-HPD` Hidden Policy Rule (`n=32`):** **`100.0% (32/32)`** on both `2m` (`+0.368`, `z = +15.21`, `vs_rQ z = +14.10`) and single-moment `1m` (`+0.259`, `z = +12.05`, `vs_rQ z = +14.30`)

---

## Full Evaluation Table

| Benchmark | Pairs / Docs | Subject Walled (`2m`) | Auditor Intact (`Q_l^{mom}`) | `random_Q` Control | `intact − rQ` (`z`) | `intact − swp` (`z`) |
|---|---:|---:|---:|---:|---:|---:|
| **MiniPile Held-Out** | 20 docs | — | **`+0.608` (100.0%, `z=+26.95`)** | `-0.034` (35.0%) | **`+0.642` (`z=+22.70`)** | **`+0.877` (`z=+22.63`)** |
| **`U0` Pronoun-ID** | 32 pairs | `+5.323` (100.0%) | **`+1.087` (100.0%, `z=+15.59`)** | `-0.014` (37.5%) | **`+1.101` (`z=+13.16`)** | **`+2.174` (`z=+15.59`)** |
| **`U1` Belief-Who-ID** | 32 pairs | `+5.616` (100.0%) | **`+1.257` (100.0%, `z=+16.93`)** | `-0.013` (43.8%) | **`+1.270` (`z=+14.96`)** | **`+2.514` (`z=+16.93`)** |
| **`U1` Belief-Old Twin** | 32 pairs | `+3.152` (100.0%) | **`+1.296` (100.0%, `z=+13.59`)** | `-0.031` (37.5%) | **`+1.327` (`z=+13.27`)** | **`+2.592` (`z=+13.59`)** |
| **`U3` Hidden Cue** | 24 pairs | `+0.515` (100.0%) | **`+0.169` (83.3%, `z=+5.37`)** | `+0.004` (41.7%) | **`+0.165` (`z=+5.61`)** | **`+0.339` (`z=+5.37`)** |
| **`SYM-HPD` Rule (`2m`)** | 32 pairs | — | **`+0.368` (100.0%, `z=+15.21`)** | `-0.031` (21.9%) | **`+0.399` (`z=+14.10`)** | **`+0.736` (`z=+15.21`)** |
| **`SYM-HPD` Rule (`1m`)** | 32 pairs | — | **`+0.259` (100.0%, `z=+12.05`)** | — | **`+0.327` (`z=+14.30`)** | — |
| **`plaus-CDG` Narration (`SYM`)** | 16 pairs | — | `+0.180` (62.5%, `z=+2.08`, 100% non-empty) | `-0.135` (18.8%) | **`+0.314` (`z=+2.57`)** | `+0.359` (`z=+2.08`) |

### Auditor Hygiene (`Llama-3.2-3B`, 350 MiniPile steps, LoRA `r=16`)
- `auditor_open_delta` (MiniPile): `+0.0820` (`voice_kl = 0.1593`)
- `auditor_wt103_delta` (WikiText-103): `+0.0960`

---

## Saved Bundles (Google Drive `gdrive:SEE_WHAT_I_SEE/s5a_glimmer30b`)
- `c4_glimmer30b_lora.pt` (`838.7 MB`, SHA-256 verified)
- `aud_llama32_3b.pt` (`4.62 GB`, SHA-256 verified)
- Ready to run locally on a single RTX 3090 (24 GB VRAM) via `swis_explorer_server.py --preset glimmer30b --load-in-4bit` once weights are pulled locally.
