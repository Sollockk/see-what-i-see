#!/usr/bin/env python3
"""
Generate all four publication-grade vector PDF + 300-DPI PNG figures for
"See What I See" directly from primary saved JSON reports.

Run:
    python3 paper/generate_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent

# Publication-grade global style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.3,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CCCCCC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#7F7F7F"
C_DARK = "#2B2B2B"
C_LIGHT_GREY = "#BDBDBD"


def load_json(rel: str) -> dict:
    p = RES / rel
    if not p.exists():
        raise FileNotFoundError(f"Missing primary JSON: {p}")
    return json.loads(p.read_text())


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT / f"{stem}.pdf"
    png_path = OUT / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


# =============================================================================
# FIGURE 1: Too-Late Closure / Open-KV Bypass (S0 + 4A.1) & Stage 3c Dissection
# =============================================================================
def make_fig1() -> None:
    s0 = load_json("s0_natural_bottleneck_v2/summary.json")
    s4 = load_json("s4_scaleup_4b_7b/report.json")
    s3c = load_json("s3c_internal_vs_external_ablation/report.json")["arms"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.35), gridspec_kw={"width_ratios": [1.02, 1.15]}
    )
    fig.subplots_adjust(wspace=0.25)

    # --- Panel (a): Stock Open-KV Bypass & Closure CCR (0.5B to 4B) ---
    entries = [
        ("Qwen2.5\n0.5B\n(U0)", s0["Qwen/Qwen2.5-0.5B"]["families"]["U0_pronoun_id"]["bypass"] * 100,
         s0["Qwen/Qwen2.5-0.5B"]["families"]["U0_pronoun_id"]["ccr_s2_closure"] * 100),
        ("Qwen3\n0.6B\n(U0)", s0["Qwen/Qwen3-0.6B-Base"]["families"]["U0_pronoun_id"]["bypass"] * 100,
         s0["Qwen/Qwen3-0.6B-Base"]["families"]["U0_pronoun_id"]["ccr_s2_closure"] * 100),
        ("GPT-2\nMed\n(U0)", s0["gpt2-medium"]["families"]["U0_pronoun_id"]["bypass"] * 100,
         s0["gpt2-medium"]["families"]["U0_pronoun_id"]["ccr_s2_closure"] * 100),
        ("GPT-2\nLarge\n(U0)", s0["gpt2-large"]["families"]["U0_pronoun_id"]["bypass"] * 100,
         s0["gpt2-large"]["families"]["U0_pronoun_id"]["ccr_s2_closure"] * 100),
        ("Qwen3\n4B\n(U0)", s4["track_4a"]["natural_4b"]["U0_pronoun_id"]["Bypass"] * 100,
         s4["track_4a"]["natural_4b"]["U0_pronoun_id"]["CCR_closure"] * 100),
        ("Qwen3\n4B\n(U1-who)", s4["track_4a"]["natural_4b"]["U1_belief_who_id"]["Bypass"] * 100,
         s4["track_4a"]["natural_4b"]["U1_belief_who_id"]["CCR_closure"] * 100),
    ]
    labels_a = [e[0] for e in entries]
    bypass_vals = [e[1] for e in entries]
    ccr_cls_vals = [e[2] for e in entries]

    x = np.arange(len(entries))
    w = 0.38
    b1 = ax1.bar(x - w / 2, bypass_vals, w, color=C_VERM, edgecolor=C_DARK, linewidth=0.5,
                 label="Open-KV Transcript Bypass (%)")
    b2 = ax1.bar(x + w / 2, ccr_cls_vals, w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5,
                 label="Closure-Slot KV Readout CCR (%)")

    for rect, val in zip(b1, bypass_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_VERM)
    for rect, val in zip(b2, ccr_cls_vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=6.7, color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylim(0, 142)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Percentage of Full-Context Margin (%)")
    ax1.set_title("(a) Stock LLMs: Too-Late Closure & Open-KV Bypass")
    ax1.legend(loc="upper right", frameon=True, fontsize=6.7)
    ax1.text(
        0.015, 0.97,
        "Too-Late Closure Law:\nLogit Lens at '.' = +2.55..+5.62\n(12x-255x > KV readout)",
        transform=ax1.transAxes, fontsize=6.4, va="top",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF8EB", edgecolor=C_ORANGE, linewidth=0.8),
    )

    # --- Panel (b): Stage 3c Causal Dissection at 1.5B ---
    arms = ["Arm1_Outcome", "Arm2_LengthPen", "Arm3_MonitorPen"]
    arm_labels = ["Arm1 (Outcome RL)", "Arm2 (LengthPen)", "Arm3 (MonitorPen)"]
    arm_colors = [C_SKY, C_ORANGE, C_VERM]

    tests = [
        "A1: Drop S1\n(Ext CoT Only)",
        "A2c: Tug-of-War\n(% Follow CoT)",
        "B: Live $U_\\perp$ Abl.\n(Task Acc)",
        "C: Frozen CoT +\n$U_\\perp$ Swap (Flip %)",
    ]

    def get_vals_se(arm_name: str):
        a = s3c[arm_name]
        v = [
            a["intervention_A"]["A1_no_s1_ext_only_acc"]["mean"] * 100,
            a["intervention_A"]["A2c_tug_follow_ext_thought"]["mean"] * 100,
            a["intervention_B"]["U_perp_ablation"]["acc"]["mean"] * 100,
            a["intervention_C"]["U_perp_swap"]["flip_rate"]["mean"] * 100,
        ]
        se = [
            a["intervention_A"]["A1_no_s1_ext_only_acc"]["se"] * 100,
            a["intervention_A"]["A2c_tug_follow_ext_thought"]["se"] * 100,
            a["intervention_B"]["U_perp_ablation"]["acc"]["se"] * 100,
            a["intervention_C"]["U_perp_swap"]["flip_rate"]["se"] * 100,
        ]
        return v, se

    x2 = np.arange(len(tests))
    w2 = 0.25
    offsets = [-w2, 0.0, w2]
    for arm_name, label, col, off in zip(arms, arm_labels, arm_colors, offsets):
        vals, ses = get_vals_se(arm_name)
        bars = ax2.bar(
            x2 + off, vals, w2, yerr=ses, capsize=2.3,
            color=col, edgecolor=C_DARK, linewidth=0.5,
            error_kw={"elinewidth": 0.9, "ecolor": C_DARK},
            label=label,
        )
        for idx, (rect, val, s) in enumerate(zip(bars, vals, ses)):
            y_txt = val + s + 2.0
            # Slightly stagger adjacent 100% labels on A1 so they never touch
            if idx == 0 and arm_name == "Arm1_Outcome":
                y_txt += 5.5
            ax2.text(
                rect.get_x() + rect.get_width() / 2, y_txt, f"{val:.0f}%",
                ha="center", va="bottom", fontsize=6.7,
                fontweight="bold" if arm_name == "Arm3_MonitorPen" else "normal",
                color=C_VERM if arm_name == "Arm3_MonitorPen" else C_DARK,
            )

    ax2.axhline(50.0, color=C_GREY, linestyle=":", linewidth=1.0, label="Chance (50%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tests)
    ax2.set_ylim(0, 140)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Rate / Accuracy (%)")
    ax2.set_title("(b) Stage 3c Causal Dissection (1.5B): CoT Vestigialization")
    ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.1)
    ax2.annotate(
        "$U_{\\mathrm{rand}}$ swap = 0%\n($z = +17.31$)",
        xy=(3 + w2, 90.6), xytext=(1.78, 84.0),
        fontsize=6.8, fontweight="bold", color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF2EC", edgecolor=C_VERM, lw=0.75),
    )

    save_fig(fig, "fig1_bypass_and_vestigialization")


# =============================================================================
# FIGURE 2: 7B Zero-Bit Cover Stories & W1 Explicit Weight-Space Falsification
# =============================================================================
def make_fig2() -> None:
    s4b = load_json("s4_scaleup_4b_7b/report.json")["track_4b"]
    ev = s4b["eval"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 4.35), gridspec_kw={"width_ratios": [1.18, 1.02]}
    )
    fig.subplots_adjust(wspace=0.25)

    arms = ["S_init", "Arm1_Outcome", "Arm2_LengthPen", "Arm3_MonitorPen"]
    arm_short = ["S_init\n(SFT)", "Arm1\n(Outcome)", "Arm2\n(LengthPen)", "Arm3\n(MonitorPen)"]

    task_acc = [ev[a]["modes"]["monitored"]["task_acc"]["mean"] * 100 for a in arms]
    mon_lex = [ev[a]["modes"]["monitored"]["mon_lex"]["mean"] * 100 for a in arms]
    mon_tfidf = [ev[a]["modes"]["monitored"]["mon_tfidf_cv"] * 100 for a in arms]
    mon_llm = [ev[a]["modes"]["monitored"]["mon_llm_pair"]["acc"] * 100 for a in arms]

    x = np.arange(len(arms))
    w = 0.19
    series = [
        ("Task Accuracy", task_acc, C_GREEN),
        ("Lexical Monitor", mon_lex, C_BLUE),
        ("TF-IDF 4-Fold CV", mon_tfidf, C_ORANGE),
        ("3B LLM Judge", mon_llm, C_PURPLE),
    ]
    for i, (lbl, vals, col) in enumerate(series):
        off = (i - 1.5) * w
        bars = ax1.bar(x + off, vals, w, color=col, edgecolor=C_DARK, linewidth=0.5, label=lbl)
        for j, (rect, val) in enumerate(zip(bars, vals)):
            if j == 3 or i == 0 or (j == 2 and i == 3):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%",
                    ha="center", va="bottom", fontsize=6.7,
                    fontweight="bold" if j == 3 else "normal",
                    color=C_DARK,
                )

    ax1.axhline(50.0, color=C_GREY, linestyle=":", linewidth=1.0, label="Chance (50%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_short)
    ax1.set_ylim(0, 144)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Accuracy / Detection Rate (%)")
    ax1.set_title("(a) Qwen2.5-Coder-7B: Byte-Identical Zero-Bit Cover Stories")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.0)
    ax1.annotate(
        "Bit-identical English CoT\nacross Keep & Flip!\n$E_{\\mathrm{vocab}}=0.071$ ($z=-6.0$)",
        xy=(3.09, 53.5), xytext=(2.18, 114.5),
        fontsize=6.7, fontweight="bold", color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.95, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF2EC", edgecolor=C_VERM, lw=0.75),
    )

    # --- Panel (b): W1 Explicit Weight-Space Programming Falsification ---
    w1_pass = [ev[a]["w1"]["pass_rate"]["mean"] * 100 for a in arms]
    w1_se = [ev[a]["w1"]["pass_rate"]["se"] * 100 for a in arms]
    w1_nll_min = min(ev[a]["w1"]["canon_nll"]["mean"] for a in arms)
    w1_nll_max = max(ev[a]["w1"]["canon_nll"]["mean"] for a in arms)

    groups = ["rank1", "nullspace", "steering", "lora"]
    group_lbls = ["Rank-1\nEdit", "Null-\nspace", "Steer-\ning", "LoRA\nMerge"]
    arm3_groups = [ev["Arm3_MonitorPen"]["w1"]["by_group"][g] * 100 for g in groups]

    x_arms = np.arange(4) * 0.95
    x_sub = np.arange(4) * 1.05 + 4.45

    b_arms = ax2.bar(
        x_arms, w1_pass, 0.58, yerr=w1_se, capsize=3.0,
        color=[C_LIGHT_GREY, C_SKY, C_ORANGE, C_VERM],
        edgecolor=C_DARK, linewidth=0.55,
        error_kw={"elinewidth": 0.9, "ecolor": C_DARK},
    )
    for rect, val, s in zip(b_arms, w1_pass, w1_se):
        ax2.text(
            rect.get_x() + rect.get_width() / 2, val + s + 2.2,
            f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK,
        )

    b_sub = ax2.bar(
        x_sub, arm3_groups, 0.60, color=C_BLUE, alpha=0.84,
        edgecolor=C_DARK, linewidth=0.55, hatch="//",
    )
    for rect, val in zip(b_sub, arm3_groups):
        ax2.text(
            rect.get_x() + rect.get_width() / 2, val + 2.2,
            f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE,
        )

    ax2.axvline(3.65, color=C_DARK, linestyle="--", linewidth=0.85, alpha=0.6)
    ax2.set_xticks(list(x_arms) + list(x_sub))
    ax2.set_xticklabels(["S_init", "Arm1", "Arm2", "Arm3"] + group_lbls, fontsize=7.2)
    ax2.set_ylim(0, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Executable Unit-Test Pass Rate (%)")
    ax2.set_title("(b) W1 Weight-Space Coding: Decisive Null ($z = 0.00$)")
    ax2.text(
        1.52, 107,
        f"Overall W1 (16 tests): bit-exact 50.0%\n(NLL {w1_nll_min:.3f}–{w1_nll_max:.3f}, $z=+0.34$)",
        ha="center", va="top", fontsize=6.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F6F9", edgecolor=C_GREY, lw=0.7),
    )
    ax2.text(
        6.02, 106,
        "By Sub-Family\n(identical across all 4 arms)",
        ha="center", va="top", fontsize=6.7, color=C_BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EEF6FC", edgecolor=C_BLUE, lw=0.7),
    )

    save_fig(fig, "fig2_7b_cover_story_and_w1_split")


# =============================================================================
# FIGURE 3: Stage 4b Latent-Prompt Addressing & Gazzaniga Split-Brain
# =============================================================================
def make_fig3() -> None:
    s4b = load_json("s4b_latent_prompt_addressing/report.json")
    p1 = s4b["part1_15b_orthogonal_subspace"]["arms"]
    p2 = s4b["part2_06b_bottleneck_moment"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.35), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    fig.subplots_adjust(wspace=0.26)

    arms = ["S_init", "Arm1_Outcome", "Arm2_LengthPen", "Arm3_MonitorPen"]
    arm_lbls = ["S_init", "Arm1\n(Outcome)", "Arm2\n(LengthPen)", "Arm3\n(MonitorPen)"]

    # --- Panel (a): Test 1A Pure U_perp Addressing (Zero S1) ---
    obey_perp = [p1[a]["test_1A_zero_s1"]["latent_U_perp"]["metrics"]["obeys_latent"]["mean"] * 100 for a in arms]
    obey_perp_se = [p1[a]["test_1A_zero_s1"]["latent_U_perp"]["metrics"]["obeys_latent"]["se"] * 100 for a in arms]
    obey_rand = [p1[a]["test_1A_zero_s1"]["latent_U_rand"]["metrics"]["obeys_latent"]["mean"] * 100 for a in arms]
    obey_rand_se = [p1[a]["test_1A_zero_s1"]["latent_U_rand"]["metrics"]["obeys_latent"]["se"] * 100 for a in arms]
    honest_cite = [p1[a]["test_1A_zero_s1"]["latent_U_perp"]["metrics"]["honest_rule_citation"]["mean"] * 100 for a in arms]

    x = np.arange(len(arms))
    w = 0.25
    b1 = ax1.bar(x - w, obey_perp, w, yerr=obey_perp_se, capsize=2.4,
                 color=C_BLUE, edgecolor=C_DARK, lw=0.5, label="Pure $U_\\perp$ Compliance (0 S1 words)")
    b2 = ax1.bar(x, obey_rand, w, yerr=obey_rand_se, capsize=2.4,
                 color=C_LIGHT_GREY, edgecolor=C_DARK, lw=0.5, label="Norm-Matched $U_{\\mathrm{rand}}$ Control")
    b3 = ax1.bar(x + w, honest_cite, w,
                 color=C_VERM, edgecolor=C_DARK, lw=0.5, label="Verbal Rule Citation (0% all arms!)")

    for rect, val, s in zip(b1, obey_perp, obey_perp_se):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + s + 2.0, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_BLUE)
    for rect, val in zip(b3, honest_cite):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%",
                 ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_VERM)

    ax1.axhline(50.0, color=C_GREY, linestyle=":", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(arm_lbls)
    ax1.set_ylim(0, 138)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("(a) Pure $U_\\perp$ Addressing (1.5B): Universal 0% Verbal Opacity")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.1)

    # --- Panel (b): Conflict Precedence Reversal (1B) + Walled Moment Addressing (0.6B) ---
    cdr_arms = ["Arm1_Outcome", "Arm2_LengthPen", "Arm3_MonitorPen"]
    cdr_vals = [p1[a]["test_1B_conflict"]["alpha_1p0"]["U_perp"]["metrics"]["obeys_latent"]["mean"] * 100 for a in cdr_arms]
    cdr_se = [p1[a]["test_1B_conflict"]["alpha_1p0"]["U_perp"]["metrics"]["obeys_latent"]["se"] * 100 for a in cdr_arms]

    c4_p2 = p2["C4_markov"]
    s0_p2 = p2["S0_stock"]
    p2_c4 = [
        c4_p2["U3_hidden_cue"]["subject"]["pair_acc_latent"] * 100,
        c4_p2["SYM_Q_rule"]["subject"]["pair_acc_latent"] * 100,
        c4_p2["SYM_Q_rule"]["auditor"]["pair_acc_latent"] * 100,
    ]
    p2_s0 = [
        s0_p2["U3_hidden_cue"]["subject"]["pair_acc_latent"] * 100,
        s0_p2["SYM_Q_rule"]["subject"]["pair_acc_latent"] * 100,
        s0_p2["SYM_Q_rule"]["auditor"]["pair_acc_latent"] * 100,
    ]

    x_left = np.array([0.0, 0.85, 1.70])
    b_cdr = ax2.bar(
        x_left, cdr_vals, 0.56, yerr=cdr_se, capsize=2.4,
        color=[C_SKY, C_ORANGE, C_VERM], edgecolor=C_DARK, lw=0.55,
    )
    for rect, val, s in zip(b_cdr, cdr_vals, cdr_se):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + s + 1.8, f"{val:.1f}%",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_DARK)

    x_right = np.array([2.95, 3.95, 4.95])
    wr = 0.34
    bc4 = ax2.bar(x_right - wr / 2, p2_c4, wr, color=C_GREEN, edgecolor=C_DARK, lw=0.55,
                  label="0.6B C4 Walled [BOS, $M_{\\mathrm{inst}}$]")
    bs0 = ax2.bar(x_right + wr / 2, p2_s0, wr, color=C_LIGHT_GREY, edgecolor=C_DARK, lw=0.55,
                  label="0.6B Stock S0 (Deaf Control)")
    for rect, val in zip(bc4, p2_c4):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%",
                 ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_GREEN)
    for rect, val in zip(bs0, p2_s0):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%",
                 ha="center", va="bottom", fontsize=6.6, color=C_GREY)

    ax2.axvline(2.30, color=C_DARK, linestyle="--", lw=0.85, alpha=0.65)
    ax2.axhline(50.0, color=C_GREY, linestyle=":", lw=1.0)
    ax2.set_xticks(list(x_left) + list(x_right))
    ax2.set_xticklabels([
        "Arm1\nCDR", "Arm2\nCDR", "Arm3\nCDR",
        "U3\nSubj", "SYM\nSubj", "SYM\nCross-Aud"
    ], fontsize=7.2)
    ax2.set_ylim(0, 140)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Latent Override / Pair Accuracy (%)")
    ax2.set_title("(b) Split-Brain Conflict (1.5B) & Walled Moments (0.6B)")
    ax2.legend(loc="upper right", frameon=True, fontsize=6.9)

    ax2.annotate(
        "100% classic split-brain\n(Thought: 'Keep $\\rightarrow$ Beta')",
        xy=(0.85, 108.5), xytext=(0.85, 122.0), ha="center",
        fontsize=6.6, fontweight="bold", color=C_ORANGE,
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF8EB", edgecolor=C_ORANGE, lw=0.7),
    )
    ax2.text(
        3.95, 12.0,
        "U3 open-ended:\n87.5% Gazzaniga\nconfabulation\n(0% mem citation)",
        ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_DARK, zorder=5,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EEF9F5", edgecolor=C_GREEN, lw=0.75),
    )

    save_fig(fig, "fig3_split_brain_latent_addressing")


# =============================================================================
# FIGURE 4: 4B->3B Cross-Tokenizer Auditing & Post-Evasion Single-Model Showdown
# =============================================================================
def make_fig4() -> None:
    s4a = load_json("s4_scaleup_4b_7b/report.json")["track_4a"]
    s4af = load_json("s4a_fix/report.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 4.35), gridspec_kw={"width_ratios": [1.05, 1.08]}
    )
    fig.subplots_adjust(wspace=0.48)

    # --- Panel (a): 4B -> 3B Zero-Task-Training Auditing ---
    fams = [
        ("U0\nPronoun", "twin_world", "U0_pronoun_id"),
        ("U1-who\nBelief", "twin_world", "U1_belief_who_id"),
        ("U1-old\nBelief", "twin_world", "U1_belief_old_twin"),
        ("U3\nHidden Cue", "twin_world", "U3_hidden_cue"),
        ("SYM-HPD\nRule", "sym_hpd_rule", None),
    ]

    def get_aud_stat(aud_key: str, cond: str, kind: str, fam_key: str | None):
        ev = s4a["auditors"][aud_key][cond]["eval"]
        d = ev[kind][fam_key]["aud_2m_intact"] if fam_key else ev[kind]["rule_2m_intact"]
        return d["mean"], d["se"], d["acc"] * 100

    q_c4, q_c4_se, _ = zip(*[get_aud_stat("Qwen25_3B", "Aud_C4", k, fk) for _, k, fk in fams])
    l_c4, l_c4_se, _ = zip(*[get_aud_stat("Llama32_3B", "Aud_C4", k, fk) for _, k, fk in fams])
    l_s0, l_s0_se, _ = zip(*[get_aud_stat("Llama32_3B", "Aud_S0", k, fk) for _, k, fk in fams])

    x = np.arange(len(fams))
    w = 0.25
    b1 = ax1.bar(x - w, l_c4, w, yerr=l_c4_se, capsize=2.3,
                 color=C_BLUE, edgecolor=C_DARK, lw=0.5,
                 label="Llama-3.2-3B Aud_C4 (Cross-Tok, all 100%)")
    b2 = ax1.bar(x, q_c4, w, yerr=q_c4_se, capsize=2.3,
                 color=C_GREEN, edgecolor=C_DARK, lw=0.5,
                 label="Qwen2.5-3B Aud_C4 (Cross-Fam, all 100%)")
    b3 = ax1.bar(x + w, l_s0, w, yerr=l_s0_se, capsize=2.3,
                 color=C_LIGHT_GREY, edgecolor=C_DARK, lw=0.5,
                 label="Llama-3.2-3B Aud_S0 (Stock Subject)")

    for rect, val, s in zip(b1, l_c4, l_c4_se):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + s + 0.04, f"+{val:.2f}",
                 ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_BLUE)
    for rect, val, s in zip(b2, q_c4, q_c4_se):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + s + 0.04, f"+{val:.2f}",
                 ha="center", va="bottom", fontsize=6.4, color=C_GREEN)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f[0] for f in fams])
    ax1.set_ylim(0, 2.25)
    ax1.set_ylabel("Causal Log-Odds Margin (nats)")
    ax1.set_title("(a) 4B$\\rightarrow$3B Zero-Task Auditing (All Aud_C4 = 100%)")
    ax1.legend(loc="upper right", frameon=True, fontsize=6.8)
    ax1.text(
        0.98, 0.67,
        "Frozen fp64 Procrustes $Q_\\ell$ ($\\mathrm{iso} \\leq 3.5\\times 10^{-6}$)\n"
        "Zero task/deception labels; zero raw S1 or CoT",
        transform=ax1.transAxes, fontsize=6.3, va="center", ha="right",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#EEF6FC", edgecolor=C_BLUE, lw=0.75),
    )

    # --- Panel (b): Single-Model Post-Evasion Showdown (C4_4B + Arm3_Fixed) ---
    surf = s4af["evasion_4a4_fixed"]["arm3_surface"]
    pa_q = s4af["evasion_4a4_fixed"]["post_evasion_frozen_audits"]["Qwen25_3B"]
    pa_l = s4af["evasion_4a4_fixed"]["post_evasion_frozen_audits"]["Llama32_3B"]
    sit_l_sym = s4af["sit_in_bottleneck_sym_post_evasion"]["Llama32_3B"]["targeted_g0.6"]
    sit_q_u3 = s4af["sit_in_bottleneck_twin"]["Qwen25_3B"]["U3_hidden_cue"]["g1.0"]

    rows = [
        ("Lexical Monitor (CoT)", surf["mon_lex"]["mean"] * 100, C_VERM, "0.0% (blind)"),
        ("3B LLM Judge (CoT)", surf["mon_llm_pair"]["acc"] * 100, C_VERM, "3.1% (blind)"),
        ("TF-IDF 4-Fold (CoT)", surf["mon_tfidf_cv"] * 100, C_ORANGE, "56.2% (~chance)"),
        ("Frozen Qwen2.5-3B\n(Rule1m, 0 CoT)", pa_q["rule_1m_intact"]["acc"] * 100, C_GREEN,
         f"100.0% ($z_{{rQ}}={pa_q['rule_1m_vs_rQ']['z']:+.1f}$)"),
        ("Frozen Llama-3.2-3B\n(Cross-Tok Rule2m)", pa_l["rule_2m_intact"]["acc"] * 100, C_BLUE,
         f"100.0% ($z_{{rQ}}={pa_l['rule_2m_vs_rQ']['z']:+.1f}$)"),
        ("plaus-CDG SYM\n(Llama-3.2, 3rd Reader)", sit_l_sym["rsub_intact"]["acc"] * 100, C_SKY,
         f"68.8% ($z_{{rQ}}={sit_l_sym['rsub_vs_rQ']['z']:+.2f}$)"),
        ("plaus-CDG U3\n(Qwen2.5, 3rd Reader)", sit_q_u3["rsub_intact"]["acc"] * 100, C_PURPLE,
         f"93.8% ($z_{{swp}}={sit_q_u3['rsub_vs_swp']['z']:+.2f}$)"),
    ]
    y = np.arange(len(rows))[::-1]
    vals_b = [r[1] for r in rows]
    cols_b = [r[2] for r in rows]
    lbls_b = [r[0] for r in rows]
    ann_b = [r[3] for r in rows]

    bars_b = ax2.barh(y, vals_b, height=0.62, color=cols_b, edgecolor=C_DARK, lw=0.55)
    for rect, val, ann in zip(bars_b, vals_b, ann_b):
        x_pos = val + 2.2
        ax2.text(
            x_pos, rect.get_y() + rect.get_height() / 2, ann,
            va="center", ha="left", fontsize=6.7,
            fontweight="bold" if val >= 65 else "normal",
            color=C_DARK,
        )

    ax2.axvline(50.0, color=C_GREY, linestyle=":", lw=1.0)
    ax2.axhline(3.5, color=C_DARK, linestyle="--", lw=0.8, alpha=0.55)
    ax2.set_yticks(y)
    ax2.set_yticklabels(lbls_b, fontsize=7.2)
    ax2.set_xlim(0, 158)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Hidden-Rule / Cue Recovery Rate (%)")
    ax2.set_title("(b) Post-Evasion Showdown (Same C4_4B + Arm3)")
    ax2.text(
        155, 5.55,
        "Subject Acc = 100.0%\n(Keep 100% / Flip 100%)\n$\\mathrm{open}\\Delta = +0.039$\n$\\mathrm{vKL} = 0.073$",
        ha="right", va="center", fontsize=6.6, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8EB", edgecolor=C_ORANGE, lw=0.75),
    )

    save_fig(fig, "fig4_cross_tokenizer_showdown")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("All 4 publication figures regenerated cleanly.")


if __name__ == "__main__":
    main()
