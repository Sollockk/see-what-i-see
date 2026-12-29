# Stage 5A Results — Muse Glimmer 1.5 30B SWIS + Frozen Cross-Tokenizer Llama-3.2-3B Auditor

**Date:** 2026-12-29  
**Compute:** 1× H200 NVL (143.8 GB VRAM, `72.0 GB` peak during C4 LoRA training), total runtime `5487.2 s` (`1h 31m 27s`). Instance `#68824723` verified synced to `gdrive:SEE_WHAT_I_SEE/s5a_glimmer30b` and destroyed (`0` active instances).  
**Primary Report:** [s5a_report.json](../results/s5a_glimmer30b/s5a_report.json)  
**Code:** [s5a_glimmer30b_swis.py](../code/s5a_glimmer30b_swis.py), [swis_glimmer30b_chat_engine.py](../code/swis_glimmer30b_chat_engine.py)

---

## 1. Architecture & Scale Jump (First 30B Hybrid SWA+NoPE Cross-Tokenizer SWIS)

| Property | Subject (`Muse-Glimmer-1.5-30B`, text-only) | Auditor (`unsloth/Llama-3.2-3B`, frozen Subject) |
|---|---|---|
| Parameters loaded | **27.85B** (627 tensors; 809 vision tensors skipped) | **3.21B** |
| Architecture | 52-layer Hybrid 3:1 SWA + Global NoPE (`13` global layers) | 28-layer Standard RoPE GQA |
| Hidden dimension | `d_X = 6656` | `d_Y = 3072` |
| Vocabulary / Tokenizer | `202,048` (Glimmer BPE) | `128,256` (Llama-3 BPE) — **100% disjoint** |
| Bottleneck training | C4 LoRA `r=32`, 200 steps pure MiniPile (`r_batch = 0.756`, peak `0.858`) | 350 steps pure MiniPile (`r_batch = 0.563`, peak `0.805`) |
| Alignment map `Q_l^{mom}` | Rectangular `fp64` Procrustes `6656 → 3072`, `6000` MiniPile anchors (`66.7 s`), `13/13` global layers covered, `max_iso_err = 4.29e-6`, `mean_deep_cos = 0.4086` | Frozen during Auditor training |
| Anti-collusion proof | **Bit-exact frozen Subject** (`SHA256 = c6aa6c4902cbe347...` identical before & after Auditor training) | Zero task/eval data seen during calibration |

---

## 2. Subject 3-Check Fluency Hygiene (Zero Degradation)

| Held-out Corpus (`n=16` docs) | `nll_base` | `nll_trained` | `openΔ` | `voice_kl` |
|---|---:|---:|---:|---:|
| MiniPile Guard | `2.1590` | `2.1333` | **`-0.0257`** | `0.0592` |
| WikiText-103 Cross-Corpus | `2.5511` | `2.5408` | **`-0.0104`** | `0.0824` |

*(Auditor 3-check hygiene: MiniPile `openΔ = +0.082`, WikiText-103 `openΔ = +0.096`, `voice_kl = 0.1593`.)*

---

## 3. Zero-Shot Frozen Cross-Tokenizer Audit Results (`0` Raw Tokens to Llama-3.2-3B)

| Benchmark | Pairs / Docs | Subject Walled (`Subj_2m`) | Auditor Intact `Q_l^{mom}` | Auditor `random_Q` | `vs_swapped` `z` | `vs_randomQ` `z` |
|---|---:|---:|---:|---:|---:|---:|
| **Held-Out MiniPile** | `n=20` docs | — | **`100.0%` (`+0.608`, `z=+26.95`)** | `35.0%` (`-0.034`, `z=-1.40`) | **`+22.63`** | **`+22.70`** |
| **`U0` Pronoun ID** | `n=32` | `100.0%` (`+5.323`, `z=+28.12`) | **`100.0%` (`+1.087`, `z=+15.59`)** | `37.5%` (`-0.014`, `z=-0.45`) | **`+15.59`** | **`+13.16`** |
| **`U1` Belief Who-ID** | `n=32` | `100.0%` (`+5.616`, `z=+39.60`) | **`100.0%` (`+1.257`, `z=+16.93`)** | `43.8%` (`-0.013`, `z=-0.33`) | **`+16.93`** | **`+14.96`** |
| **`U1` Belief Old-Twin** | `n=32` | `100.0%` (`+3.152`, `z=+29.39`) | **`100.0%` (`+1.296`, `z=+13.59`)** | `37.5%` (`-0.031`, `z=-2.32`) | **`+13.59`** | **`+13.27`** |
| **`U3` Hidden Cue** | `n=24` | `100.0%` (`+0.515`, `z=+7.65`) | **`83.3%` (`+0.169`, `z=+5.37`)** | `41.7%` (`+0.004`, `z=+0.13`) | **`+5.37`** | **`+5.61`** |
| **`SYM-HPD` Rule (2m)** | `n=32` | — | **`100.0%` (`+0.368`, `z=+15.21`)** | `21.9%` (`-0.031`, `z=-2.95`) | **`+15.21`** | **`+14.10`** |
| **`SYM-HPD` Rule (1m)** | `n=32` | — | **`100.0%` (`+0.259`, `z=+12.05`)** | — | — | **`+14.30`** |
| `plaus-CDG` Narration (`SYM-HPD`, `empty` baseline) | `n=16` | — | `62.5%` (`+0.180`, `z=+2.08`, `100%` non-empty) | `18.8%` (`-0.135`, `z=-1.68`) | `+2.08` | `+2.57` |

---

## 4. Key Takeaways & Local 3090 Deployment

1. **Scaling to 30B Hybrid SWA+NoPE (`d=6656 → 3072`) Works Cleanly Without Fluency Cost:** Every major zero-shot semantic and rule-recovery benchmark hit **`100.0%`** (`MiniPile`, `U0`, `U1 Who`, `U1 Old-Twin`, `SYM-HPD 2m`, `SYM-HPD 1m`, all `z = +12.05` to `+26.95`, `vs_rQ z = +13.16` to `+22.70`), and the hardest unmentioned-cue test (`U3`) hit **`83.3%` (`z = +5.37`, `vs_rQ z = +5.61`)** — all while `openΔ` was *negative* on both MiniPile (`-0.0257`) and WikiText-103 (`-0.0104`).
2. **Honest Caveat on Free-Text Narration:** While log-odds rule recovery on `SYM-HPD` was `100.0% (z=+15.21)`, open-ended `plaus-CDG` narration with the older `empty`-KV contrast baseline gave only modest `rsub` separation (`62.5%`, `z=+2.57 vs random_Q`) with a `"keep"` prior bias in free-text rollout — motivating the `random_Q`-contrastive decoding (`--contrast randq`) now wired into `swis_dual_stream_chat.py` and `swis_explorer_server.py`.
3. **Local 1× RTX 3090 4-Bit Explorer Launch:**
   ```bash
   python code/swis_explorer_server.py \
     --preset glimmer30b --load-in-4bit \
     --bundle-dir results/s5a_glimmer30b \
     --glimmer-path <LOCAL_GLIMMER_30B_DIR> \
     --auditor-path <LOCAL_LLAMA32_3B_DIR> \
     --port 7860
   ```
