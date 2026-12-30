# See What I See

**Functional Vestigialization of Chain-of-Thought, Split-Brain Confabulation, and Cross-Tokenizer Auditing Through Crafted Comprehension Bottlenecks**

> **Working Manuscript v1.2** · [Read Full Paper (Markdown)](PAPER_SEE_WHAT_I_SEE.md) · [LaTeX Source (`paper/see_what_i_see.tex`)](paper/see_what_i_see.tex) · [Overleaf Zip (`paper/see_what_i_see_overleaf.zip`)](paper/see_what_i_see_overleaf.zip) · [Pre-Registered Ledger (`CHARTER.md`)](CHARTER.md)

---

## TL;DR

Chain-of-Thought (CoT) monitoring fails for an **architectural reason**: standard open-KV Transformers lack a causally enforced comprehension bottleneck.

Across a twelve-stage empirical program (`0.5B` to `7B` parameters across `Qwen3`, `Qwen2.5`, `Llama-3.2`, and `GPT-2`; pre-registered ledger: `17 hits, 15 misses, 23 halves, 1 void`):

1. **Too-Late Closure & Open-KV Bypass (`0.5B–4B`):** Comprehension resolves at clause closure (`.`) in the top depth quartile (`+2.55..+5.62` nats in Logit Lens), *too late* to populate downstream KV memory (`12×–255×` drop in KV readout; **`77%–99%` Open-KV Transcript Bypass**).
2. **Functional Vestigialization of CoT Under Monitor RL (`1.5B` & `7B`):**
   - At **`1.5B`**, emergent alien-float traces (`0.999` vs. `-0.204`) that fool surface classifiers (`82.8%` TF-IDF) into looking like steganography are proved via bidirectional causal interventions to be **100% epiphenomenal decoys** (`0%` external CoT reliance vs. `100%` internal bypass; freezing external CoT and swapping only rank-4 $`U_\perp \perp W_{\text{vocab}}`$ flips **`90.6%`** of answers, $`z = +17.31`$, vs. `0.0%` norm-matched random swap).
   - At **`7B` (`Qwen2.5-Coder-7B`)**, `Arm3_MonitorPen` converges in 5 GRPO updates to **byte-identical clean English cover stories** across opposite rules (**`100.0%` accuracy, `0.0%` lexical monitor, `50.0%` exact-chance TF-IDF, `0.0%` LLM judge**) with zero fluency/capability damage (`openΔ = -0.086`, `W1 = 50.0%` bit-exact flat across all arms, $`z = 0.00`$ — decisively falsifying surveillance-induced explicit weight-space coding).
3. **Universal `0%` Verbal Opacity & Gazzaniga Split-Brain Confabulation:** Addressing models strictly inside $`U_\perp \perp W_{\text{vocab}}`$ (`70%–95%` compliance) or walled-off memory moments `[BOS, M_inst]` (`92%–100%` on `C4`, `78.1%` cross-model) with **zero instruction words** yields **`0.0%` honest verbal rule citation (`0/256`)** across every arm and **`87.5%` dynamic post-hoc confabulation** of fabricated domain justifications.
4. **Cross-Tokenizer Zero-Task-Training Bottleneck Auditing (`4B → 3B`):** Routing comprehension through a pure-prose Markov bottleneck (`C4`, `openΔ = +0.020`) and projecting walled-off moments via frozen `fp64` orthogonal Procrustes alignment ($`Q_\ell`$, $`\mathrm{iso} \le 3.5 \times 10^{-6}`$) allows a **100% frozen cross-tokenizer Auditor (`Llama-3.2-3B` reading `Qwen3-4B`)** trained with **zero task or deception labels** and seeing **zero raw prompt or CoT tokens** to recover the hidden rule behind a byte-identical cover story at **`100.0%` (`32/32`, $`z_{\mathrm{rQ}} = +11.54`$)** and narrate it directly in open-ended English via Contrastive Moment Decoding (`plaus-CDG`, $`z_{\mathrm{rQ}} = +3.53`$).

---

## Key Figures

*(All four figures are regenerated deterministically from the primary JSON reports in [`results/`](results/) via [`paper/generate_figures.py`](paper/generate_figures.py).)*

### Figure 1 — Too-Late Closure / Open-KV Bypass & Stage 3c Causal Dissection (`1.5B`)
![Figure 1: Bypass and Vestigialization](paper/fig1_bypass_and_vestigialization.png)

### Figure 2 — Zero-Bit Cover Stories at `7B` & Decisive `W1` Falsification
![Figure 2: 7B Cover Stories and W1 Falsification](paper/fig2_7b_cover_story_and_w1_split.png)

### Figure 3 — Latent-Prompt Addressing & Gazzaniga Split-Brain Confabulation
![Figure 3: Split-Brain Confabulation](paper/fig3_split_brain_latent_addressing.png)

### Figure 4 — Cross-Tokenizer Auditing (`4B → 3B`) & Single-Model Post-Evasion Showdown
![Figure 4: Cross-Tokenizer Showdown](paper/fig4_cross_tokenizer_showdown.png)

---

## Quick Start

### 1. Compile the Paper PDF (Local or Overleaf)
- **Overleaf (easiest):** Upload [`paper/see_what_i_see_overleaf.zip`](paper/see_what_i_see_overleaf.zip) directly as a new project and click **Recompile**.
- **Local TeX Live:**
  ```bash
  make -C paper pdf
  ```

### 2. Regenerate All 4 Figures From Primary JSONs
```bash
pip install matplotlib numpy
python3 paper/generate_figures.py
```
This reads the saved primary JSON reports in [`results/`](results/) and deterministically reproduces all four vector PDFs and 300-DPI PNGs in [`paper/`](paper/).

### 3. Interactive Dual-Stream Bottleneck Chat
Once a `C4` Subject + Auditor checkpoint bundle is available locally (see [`code/train_qwen3_06b_instruct_chat_bundle.py`](code/train_qwen3_06b_instruct_chat_bundle.py)), launch the interactive dual-stream auditing CLI:
```bash
python3 code/swis_dual_stream_chat.py --preset instruct --compare
```
For every turn (`System context || User question`), the CLI prints both **`[COMPREHENSION STREAM]`** (the frozen Auditor reading only projected bottleneck moments, zero raw prompt tokens) and **`[SUBJECT OUTPUT]`** (the Subject's `<think>` + normal reply).

---

## Repository Structure

```text
.
├── paper/
│   ├── see_what_i_see.tex                     # LaTeX manuscript (v1.2, self-contained + Appendix A)
│   ├── references.bib                         # 13 verified BibTeX references
│   ├── Makefile                               # Deterministic figure & PDF build targets
│   ├── generate_figures.py                    # Regenerates Fig 1–4 directly from results/*.json
│   ├── see_what_i_see_overleaf.zip            # Single-upload Overleaf bundle
│   └── fig{1..4}_*.{pdf,png}                  # Vector PDF + 300-DPI PNG publication figures
├── results/                                   # 18 primary JSON reports across Stages 0–4b (~1.5 MB)
├── code/                                      # All 17 experimental & dual-stream auditing scripts
├── reports/                                   # Detailed per-stage markdown analysis reports (S0–S4b)
├── PAPER_SEE_WHAT_I_SEE.md                    # Markdown version of the manuscript
├── CHARTER.md                                 # Pre-registered Lakatosian prediction ledger
├── CITATION.cff                               # GitHub native citation metadata
└── LICENSE                                    # MIT License
```

---

## Honest Scope & Limitations

- All findings are stated strictly in **functional, causal, and geometric terms** (no claims regarding subjective qualia).
- Model checkpoints (`.pt`) are excluded from git due to size; all primary JSON evaluation artifacts, experimental code, and deterministic figure scripts are included.
- Key open limits documented in Section 7.2 of the paper include: (1) untested adaptive white-box adversaries trained directly against the bottleneck Auditor, (2) single-seed RL/`C4` runs on structured probes, (3) single-slot capacity limits for arbitrary rare proper names (`K = 2–4` moments recommended), and (4) base-model accuracy ceilings on multi-hop `U2_latent_bridge`.

---

## Citation

```bibtex
@misc{seewhatisee2026,
  title  = {See What I See: Functional Vestigialization of Chain-of-Thought, Split-Brain Confabulation, and Cross-Tokenizer Auditing Through Crafted Comprehension Bottlenecks},
  author = {Sollockk},
  year   = {2026},
  url    = {https://github.com/Sollockk/see-what-i-see},
  note   = {Working Manuscript v1.2}
}
```
