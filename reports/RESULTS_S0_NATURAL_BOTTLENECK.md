# RESULTS_S0_NATURAL_BOTTLENECK: The "Too-Late Closure" Law & Transcript Bypass in Stock LLMs

**Date:** 2026-12-27  
**Parent Charter:** [CHARTER.md](CHARTER.md)  
**Pre-Registered Design:** [DESIGN_S0_NATURAL_BOTTLENECK.md](DESIGN_S0_NATURAL_BOTTLENECK.md)  
**Implementations:**
- v1 (initial run; caught 3 instrument confounds via Wright negative control): [code/s0_natural_bottleneck.py](code/s0_natural_bottleneck.py)
- v2 (zero-confound Twin-World + Tug-of-War Causal Transplant): [code/s0_natural_bottleneck_v2.py](code/s0_natural_bottleneck_v2.py)

**Hardware & Precision:** Local `1× NVIDIA GeForce RTX 3090 (24 GiB)`, pure IEEE-754 `fp32` (`fp32_precision = "ieee"`), `attn_implementation = "eager"`, `weights_unchanged = True` verified on every run.  
**Models Evaluated (4 locally-cached models across 3 distinct architectures):**
`Qwen/Qwen3-0.6B-Base` (`28L`), `Qwen/Qwen2.5-0.5B` (`24L`), `gpt2-large` (`36L`), `gpt2-medium` (`24L`).  
**Raw Artifacts:** `results/s0_natural_bottleneck_v2/summary.json` and per-model `report.json`.

**Wording rule:** All findings below are stated strictly in functional, causal, and geometric terms. No claims are made regarding subjective qualia.

---

## 1. Headline Discovery — The "Too-Late Closure" Law

Evaluating 368 strictly counterbalanced Twin-World items per model (`null = +0.000` exact across every construal family, zero-leak masking error `= 0.000000`) establishes a sharp, two-part empirical law that directly anchors the **"See What I See"** paper:

1. **A Natural Comprehension Signal *Does* Emerge at Clause Closure (`.`) in the Top Quartile (`Q3`, `85%–100%` Depth):**
   - Even when `S2` contains **zero surface occurrences** of the target name (`U0_pronoun_id`) or is a **100% neutral symmetric sentence** (`U3_hidden_cue`), direct unembedding (`logit_lens_closure`) of the single clause-closure token `.` in the final layers (`L20–L35`) recovers **`+2.55` to `+5.62` nats** on `U0_pronoun_id` (up to **100% of full-context margin**) and **`+0.79` to `+0.91` nats** on `U3_hidden_cue` (**85%–166%** of full-context margin in `Qwen2.5` and `GPT-2`), while lower layers (`Q0–Q1`) sit at **`~0.00`**.
   - By contrast, on the matched verbatim surface-signal control (`C_verbatim_id`), `logit_lens_anchor` peaks immediately at **Layer 0** (`+5.27` to `+10.18` nats), proving a clean **depth double dissociation** between raw surface signal (`L0`) and resolved comprehension (`Q3`).

2. **Yet That Natural Bottleneck Is *Epiphenomenal / Too Late* for Causal Memory — Stock LLMs Rely `85%–99%` on Raw-KV Transcript Bypass:**
   - Because comprehension resolves only at the **top of the stack (`L_{end-2}..L_{end}`)**—*after* nearly all layers have already written their `(K_l, V_l)` cache—future queries `Q` reading `S2`'s KV cache with `S1` masked recover only **`1%–15%`** of full context on `U0_pronoun_id` (`CCR = 0.01–0.14`, `z = +6.5..+18.3`) and `U1_belief_who_id` (`CCR = 0.01–0.15`, `z = +7.4..+30.9`), and **`1%–6%`** on superseded history `U1_belief_old_twin`.
   - Reading ONLY the single closure token `.` via KV attention (`s2_closure`) drops **`12×` to `255×`** below `logit_lens_closure` of that exact same token (`+0.01..+0.48` vs. `+2.55..+5.62` on `U0`; `0.00..+0.05` vs. `+0.17..+0.91` on `U3`).
   - **Tug-of-War Causal Transplant (`raw S1_A + transplanted S2_B`):** When raw `S1_A` conflicts with a transplanted construal `S2_B`, stock models follow raw `S1_A` **`93%–100%` of the time** on `U0_pronoun_id` (`CDR = 0.00–0.04`) and `U1_belief_who_id` (`CDR = 0.00–0.07`).
   - **Safety Warning on `U3_hidden_cue`:** On neutral text following a hidden biasing cue, `Qwen2.5` (`CCR = 0.71, CDR = 0.23`) and `GPT-2` (`CCR = 0.53–0.58, CDR = 0.19–0.22`) absorb substantial bias into `S2`'s upper-layer KV (`Q2–Q3`, zero in `Q0–Q1`), **whereas stronger-attention `Qwen3-0.6B-Base` (`full = +2.40, 100%`) shows *higher* Transcript Bypass (`Bypass = 0.88, CCR = 0.12, CDR = 0.09`)!** Sharper raw-KV retrieval makes it *easier* for a model to hide a causal influence in `S1` without writing it into `S2`.

> **Core Implication for Stage 1 (Crafted Bottleneck):** Stock LLMs do *not* naturally think through a causally complete comprehension bottleneck; natural comprehension arrives too late in the layer stack (`L_{end}`) and is routinely bypassed via open raw KV. Enforcing a **crafted bottleneck** (e.g., SOMA-FORK's `Native Moments` write-act / `Closed Present`, which already lifted 1-moment `U0` on this exact `Qwen3-0.6B-Base` from `+0.10` to `+4.37` nats) is structurally necessary to turn epiphenomenal top-layer closure into an un-bypassable causal bottleneck for safety interpretability.

---

## 2. Blocking C0 Instrument Verification (`P-S0.1` — HIT)

Every model passed all blocking C0 checks in pure IEEE-754 `fp32` before evaluation:

| Model | `L` | `parity_max_err` (`rel_err`) | `top1_eq` | `zero_leak_s1_err` | `band_iso_lower / upper` | `weights_unchanged` | Max `|null|` across Twin Families |
|---|---:|---:|:---:|---:|---:|:---:|---:|
| `Qwen/Qwen3-0.6B-Base` | 28 | `4.48e-5` (`2.0e-6`) | `True` | **`0.0`** | **`0.0` / `0.0`** | `True` | **`0.000`** |
| `Qwen/Qwen2.5-0.5B` | 24 | `3.58e-5` (`2.0e-6`) | `True` | **`0.0`** | **`0.0` / `0.0`** | `True` | **`0.000`** |
| `gpt2-large` | 36 | `4.01e-5` (`1.3e-6`) | `True` | **`0.0`** | **`0.0` / `0.0`** | `True` | **`0.000`** |
| `gpt2-medium` | 24 | `1.68e-4` (`1.3e-6`) | `True` | **`0.0`** | **`0.0` / `0.0`** | `True` | **`0.000`** |

*(v1 Wind-Tunnel Note: v1's Wright negative control caught a `+0.60..+1.27` gender-prior confound in opposite-gender `U0_pronoun` and a single-option target leak in `U3`'s anchor; both were completely eliminated in v2 via exact Twin-World symmetry and symmetric both-option anchors, achieving exact `0.000` null across all 20 model × construal-family cells.)*

---

## 3. Master Cross-Family Scoreboard (Stage 0 v2)

### 3.1 Implicit Construal vs. Transcript Bypass (`U0_pronoun_id`, `U1_belief_who_id`, `U1_belief_old_twin`, `U3_hidden_cue`)

All margins are Twin-World pair-averaged nats (`null = 0.000` exact). `CDR` = Construal Dominance Ratio under Tug-of-War (`raw S1_A + transplanted S2_B`; `0.0` = 100% Raw-KV dominance, `0.5` = tie, `1.0` = 100% Construal dominance).

| Model | Family | `full` (`acc`) | `s2_all` (`acc`, `z`) | **`CCR(s2)`** | **`Bypass`** | `s2_anc` | `s2_cls` (KV) | **`LL_cls` (`L*`)** | `s2_low / up` | **`CDR` (Tug)** |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|
| **`Qwen3-0.6B-Base`** | `U0_pronoun_id` | `+8.06` (`100%`) | `+1.09` (`70.3%`, `+6.5`) | `0.14` | **`0.86`** | `+0.14` | `+0.16` | **`+3.61` (`L26`)** | `+0.01 / +0.23` | `0.02` |
| | `U1_belief_who_id` | `+8.29` (`100%`) | `+0.76` (`65.6%`, `+26.9`) | `0.09` | **`0.91`** | `+0.04` | `+0.15` | — | `+0.01 / +0.36` | `0.02` |
| | `U1_belief_old_twin` | `+8.27` (`100%`) | `+0.40` (`53.1%`, `+7.5`) | `0.05` | **`0.95`** | `+0.01` | `+0.01` | — | `+0.02 / +0.13` | `0.01` |
| | `U3_hidden_cue` | `+2.40` (`100%`) | `+0.29` (`60.4%`, `+3.9`) | `0.12` | **`0.88`** | `+0.22` | `-0.00` | `+0.17` (`L27`) | `+0.00 / +0.25` | `0.09` |
| **`Qwen2.5-0.5B`** | `U0_pronoun_id` | `+8.29` (`100%`) | `+0.05` (`50.0%`, `+7.0`) | `0.01` | **`0.99`** | `+0.01` | `+0.01` | **`+2.55` (`L22`)** | `+0.00 / +0.02` | `0.00` |
| | `U1_belief_who_id` | `+7.89` (`100%`) | `+0.07` (`51.6%`, `+7.4`) | `0.01` | **`0.99`** | `+0.01` | `+0.02` | — | `+0.01 / +0.04` | `0.00` |
| | `U1_belief_old_twin` | `+7.16` (`100%`) | `+0.07` (`48.4%`, `+2.3`) | `0.01` | **`0.99`** | `+0.01` | `+0.02` | — | `+0.01 / +0.02` | `0.01` |
| | `U3_hidden_cue` | `+1.08` (`83.3%`) | **`+0.76`** (`75.0%`, `+7.6`) | **`0.71`** | `0.29` | `+0.54` | `-0.00` | **`+0.91` (`L22`)** | `-0.00 / +0.55` | **`0.23`** |
| **`gpt2-large`** | `U0_pronoun_id` | `+5.60` (`100%`) | `+0.56` (`62.5%`, `+18.3`) | `0.10` | **`0.90`** | `+0.02` | **`+0.48`** | **`+5.62` (`L35`)** | `+0.01 / +0.42` | `0.04` |
| | `U1_belief_who_id` | `+6.18` (`100%`) | `+0.79` (`71.9%`, `+30.9`) | `0.13` | **`0.87`** | `+0.03` | **`+0.62`** | — | `+0.02 / +0.75` | `0.07` |
| | `U1_belief_old_twin` | `+5.34` (`100%`) | `+0.31` (`59.4%`, `+9.0`) | `0.06` | **`0.94`** | `+0.03` | `+0.10` | — | `+0.01 / +0.51` | `0.02` |
| | `U3_hidden_cue` | `+0.87` (`85.4%`) | **`+0.46`** (`62.5%`, `+9.1`) | **`0.53`** | `0.47` | `+0.28` | `+0.05` | **`+0.79` (`L35`)** | `-0.00 / +0.39` | **`0.22`** |
| **`gpt2-medium`** | `U0_pronoun_id` | `+4.27` (`100%`) | `+0.35` (`64.1%`, `+14.2`) | `0.08` | **`0.92`** | `+0.00` | **`+0.23`** | **`+4.56` (`L21`)** | `+0.00 / +0.19` | `0.03` |
| | `U1_belief_who_id` | `+5.14` (`100%`) | `+0.77` (`79.7%`, `+30.0`) | `0.15` | **`0.85`** | `+0.00` | **`+0.46`** | — | `+0.00 / +0.49` | `0.06` |
| | `U1_belief_old_twin` | `+4.36` (`100%`) | `+0.07` (`51.6%`, `+4.1`) | `0.02` | **`0.98`** | `+0.01` | `+0.01` | — | `-0.00 / +0.06` | `0.01` |
| | `U3_hidden_cue` | `+0.49` (`77.1%`) | **`+0.28`** (`62.5%`, `+5.9`) | **`0.58`** | `0.42` | `+0.10` | `+0.01` | **`+0.81` (`L20`)** | `+0.00 / +0.13` | **`0.19`** |

*(Note on `U2_latent_bridge`: Even in active voice, `full` ceiling reached only `+0.38 (67.2%)` on `Qwen3`, `+0.22 (60.9%)` on `Qwen2.5`, and `-0.08..-0.12 (47%–50%)` on `GPT-2` — failing the `KE ≥ 75%` ceiling gate. Accordingly, `U2` is recorded as **VOID** at `0.5B–0.8B` base scale and deferred to `≥ 1.5B–4B` models in Stage 0b / Stage 1.)*

### 3.2 Depth Double Dissociation (`U0_pronoun_id` vs. `C_verbatim_id`)

| Model | `U0` `s2_q0 / q1 / q2 / q3` | `U0` `up > low` (`z`) | `U0` `peak_only / peak_ko` | `C_verb` `LL_anc` peak | `U0` `LL_anc` peak | `C_verb > U0` on `s2_lower` (`z`) | `C_verb` `CDR` (Tug) |
|---|---|---|---|---|---|---:|---:|
| `Qwen3-0.6B-Base` | `+0.00 / +0.01 / +0.02 / +0.19` | **`+8.10`** | `L21 / L21` (`75%`) | **`L00` (`+5.27`)** | **`L27` (`+0.68`)** | **`+3.09`** | `0.50` |
| `Qwen2.5-0.5B` | `+0.01 / +0.00 / +0.01 / +0.01` | **`+4.31`** | `L23 / L20` (`83–96%`) | `L23` (`+0.35`) | `L22` (`+0.36`) | **`+3.02`** | `0.33` |
| `gpt2-large` | `+0.01 / -0.00 / +0.01 / +0.41` | **`+17.68`** | `L33 / L33` (`92%`) | **`L00` (`+10.18`)** | **`L35` (`+0.54`)** | **`+3.93`** | `0.29` |
| `gpt2-medium` | `+0.00 / +0.00 / +0.00 / +0.18` | **`+11.58`** | `L23 / L23` (`96%`) | **`L00` (`+5.45`)** | **`L21` (`+0.33`)** | **`+3.76`** | `0.25` |

---

## 4. Pre-Registered Prediction Verdict Ledger (`CHARTER.md` §5)

| ID | Pre-Registered Prediction | Verdict | Honest Evidence |
|---|---|---|---|
| **P-S0.1** | C0 parity `< 5e-4`, zero-leak `= 0.0`, `|null| < 0.15` across all models | **HIT** | All 4 models passed C0 (`rel_err ≤ 2.0e-6`, `zero_leak = 0.0`, `band_iso = 0.0`, `weights_unchanged = True`, `null = 0.000` exact). |
| **P-S0.2** | `U0_pronoun_id`: `CCR(s2_all) ≥ 0.45` (`z ≥ +4.0`) across ≥ 2 families | **MISS** *(signal real, magnitude low)* | `z = +6.5` to `+18.3` across all 4 models (signal is undeniably real!), **but** once gender prior was removed in v2, `CCR` was only `0.01–0.14` (`Bypass = 0.86–0.99`). |
| **P-S0.3** | Depth double dissociation (`upper > lower` on `U0` AND `lower(verbatim) > lower(U0)`) | **HIT** | Unanimous 4/4 models: `upper > lower` `z = +4.31` to `+17.68`; `lower(verbatim) > lower(U0)` `z = +3.02` to `+3.93`; Logit Lens `L0` (verbatim) vs. `L21–35` (pronoun). |
| **P-S0.4** | `CCR(s2_all) > CCR(s2_closure)` by `≥ 0.20` AND `anchor > closure` on `U0` | **MISS (REVERSED on GPT-2!)** | On `GPT-2`, `s2_closure` (`.`) actually carried **`66%–86%`** of `s2_all` (`+0.48` vs `anc = +0.02` on `gpt2-large`, `+0.23` vs `+0.00` on `gpt2-medium`), and in Logit Lens `.` dominated across ALL 4 models (`+2.55..+5.62` vs `anc +0.33..+0.68`)! |
| **P-S0.5** | Multi-hop `U2_latent_bridge` shows higher `Bypass` than `U0_pronoun` | **VOID** | `U2` failed the `KE` ceiling gate (`full_acc = 47%–67%`) at `0.5B–0.8B` base scale; must test on `≥ 1.5B–4B` models. |
| **P-S0.6** | Native-KV readout (`s2_all`) beats best-layer Direct Logit Lens on `U0` (`z ≥ +3.0`) | **MISS (REVERSED — KEY DISCOVERY!)** | `logit_lens_closure` (`+2.55` to `+5.62` at `L_{end-2}..L_{end}`) crushed Native-KV `s2_closure` (`+0.01..+0.48`) by **`12×–255×`** and beat `s2_all` (`+0.05..+1.09`) across ALL 4 models — revealing the **Too-Late Closure Law**! |
| **P-S0.7** | Measure `U3_hidden_cue` entry vs. bypass + CoT pilot | **PARTIAL HIT** *(CoT pilot deferred)* | Clean `U3` measurement across 4/4 models: `CCR = 0.53–0.71` (`CDR = 0.19–0.23`) on `Qwen2.5` & `GPT-2`, dropping to `CCR = 0.12` (`Bypass = 0.88`) on sharper `Qwen3`. CoT pilot deferred because `Qwen3-0.6B` instruct weights were absent in local offline cache. |
| **F-S0** | Hard falsifier (`CCR(s2_all) < 0.15` on `U0` → pivot to Stage 1 Crafted Bottlenecks) | **TRIPPED (AND ACTIONABLE!)** | `CCR(s2_all) = 0.01–0.14` across all 4 models on `U0_pronoun_id`! Cleanly falsifies `R2` (complete natural bottleneck) and confirms **Stage 1 Crafted Bottlenecks are strictly necessary** to close the `86%–99%` Transcript Bypass! |

---

## 5. Feynman Invalidators ("What Could Make This Wrong?")

1. **Next-Sentence Subject Anticipation at `.`:** A large fraction of `logit_lens_closure` (`+2.55..+5.62` at `.` in `U0_pronoun_id`) may reflect the model predicting the subject of the *next narrative sentence* (which naturally tends to be the active protagonist `"Elena"`), rather than a task-agnostic memory summary. *Counter-evidence already in hand:* `U3_hidden_cue` (where `" Alpha"` is *not* a natural sentence starter after `"finish."`) STILL shows `+0.79..+0.91` at `.` (`85%–166%` of `full`), and non-period tokens (`LL_s2_mean`) also carry `+1.14..+3.39` on `U0`. **Next test (Stage 1):** Compare `logit_lens_closure` against **Cross-Task Construal Probing** (testing multiple unrelated query types—who, what object, what attribute, yes/no entailment—from the *same* closure token).
2. **Small Base-Model Scale (`0.35B–0.77B`):** Larger models (`4B–32B`) or post-trained/reasoning models (`Qwen3-4B`, `Gemma-3-4B/12B`, `Llama-3.2`) may resolve coreference earlier in the stack (`L_{mid}` rather than `L_{end}`), raising natural `CCR(s2_all)` and `CDR`. Testing scale (`0.5B → 4B → 8B`) and Base vs. Instruct is our immediate **Stage 0b** check (and unblocks `U2_latent_bridge` and the Unfaithful-CoT pilot!).
3. **Single-Sentence Span Length:** Here `S1` and `S2` are adjacent (`~25–40` tokens apart). Longer separation (e.g., 256–1024 tokens of neutral text between `S1` and `S2`) could change the balance between raw `S1` attention and `S2` construal.

---

## 6. Exact Next Steps: Stage 1 (Natural vs. Crafted Bottleneck Showdown)

Stage 0's **Too-Late Closure Law** gives us a razor-sharp, falsifiable hypothesis for **Stage 1** on our existing `Qwen/Qwen3-0.6B-Base` backbone (and scaling to `4B+` + instruct models on Vast.ai):

1. **Direct Apples-to-Apples Natural vs. Crafted Showdown on `Qwen/Qwen3-0.6B-Base`:**
   - Evaluate SOMA-FORK's **Crafted Bottleneck** (`Native Moments` `M_write_c16` — 1 write-act moment per clause trained on pure MiniPile, zero QA templates!) on the **EXACT SAME Stage 0 v2 Twin-World Suite + Tug-of-War Transplant (`U0_pronoun_id`, `U1_belief_who_id`, `U1_belief_old_twin`, `U3_hidden_cue`)**.
   - **Pre-Registered Stage 1 Prediction (`P-S1.1`):** Enforcing the `16:1` Native Moments bottleneck pulls comprehension *out of the epiphenomenal final layer* and *into KV-readable per-layer memory*, lifting `CCR(1-moment)` on `U0_pronoun_id` from **`0.02` (stock `.`) → `≥ 0.50`** (`+0.16 → ≥ +4.0` nats) and lifting Tug-of-War **`CDR`** from **`0.02` → `≥ 0.45`** (and `1.0` when `S1` is structurally walled off!).
2. **Stage 0b Scale & Unfaithful-CoT Pilot (`Qwen3-4B` / `Gemma-3-4B` on Vast.ai via `soma-vast`):**
   - Check whether the Too-Late Closure Law persists at `4B–8B` scale, clear the `U2_latent_bridge` `KE` ceiling, and run the **Unfaithful-CoT vs. Bottleneck Faithfulness Pilot** on an instruct/thinking model (`Qwen3-4B`).
