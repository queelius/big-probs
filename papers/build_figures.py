#!/usr/bin/env python3
"""Programmatically generate publication-quality vector PDF figures for Paper 1 & Paper 2
directly from audited repository JSON artifacts (zero hand-transcribed numbers).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
P1_FIGS = REPO / "papers" / "paper1_auditable_coprocessor" / "figs"
P2_FIGS = REPO / "papers" / "paper2_correlated_code_judges" / "figs"
P1_FIGS.mkdir(parents=True, exist_ok=True)
P2_FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def build_paper1_fig1_placement_and_echo() -> None:
    """Paper 1 Fig 1: 4-family Placement Law (GSM8K & Cloze) + Top-1 '<' Echo Rate (EXP-024)."""
    d = json.loads((REPO / "phase1_pilot/results/exp024_cross_arch_placement_summary.json").read_text())
    fams = ["qwen25_15b", "smollm2_17b", "llama31_8b_inst", "phi4_14b"]
    labels = ["Qwen2.5\n1.5B", "SmolLM2\n1.7B", "Llama-3.1\n8B-Inst", "Phi-4\n14B"]

    res = d["families"]
    # Panel A: GSM8K EM across inline_clean, inline_stem_restored, prepend_clean
    gsm_ic = [res[f]["modes"]["inline_clean"]["gsm8k_em"] * 100 for f in fams]
    gsm_ir = [res[f]["modes"]["inline_stem_restored"]["gsm8k_em"] * 100 for f in fams]
    gsm_pc = [res[f]["modes"]["prepend_clean"]["gsm8k_em"] * 100 for f in fams]

    # Panel B: Top-1 '<' echo rate under inline_stem_restored vs prepend_clean
    echo_ir = [res[f]["echo_probe_gsm8k"]["inline_stem_restored"]["top1_open_echo_rate"] * 100 for f in fams]
    echo_pc = [res[f]["echo_probe_gsm8k"]["prepend_clean"]["top1_open_echo_rate"] * 100 for f in fams]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.25), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(fams))
    w = 0.25

    ax1.bar(x - w, gsm_ic, w, label="Inline (clean)", color="#d65f5f")
    ax1.bar(x, gsm_ir, w, label="Inline (stem-restored)", color="#ee854a")
    ax1.bar(x + w, gsm_pc, w, label="Prepend (clean)", color="#4878d0")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("GSM8K Exact Match (%)")
    ax1.set_title("(a) 4-Family Placement Law (GSM8K)")
    ax1.set_ylim(0, max(gsm_pc) + 12)
    ax1.legend(frameon=False, loc="upper left", ncol=1)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    w2 = 0.34
    ax2.bar(x - w2 / 2, echo_ir, w2, label="Inline (stem-restored)", color="#ee854a")
    ax2.bar(x + w2 / 2, echo_pc, w2, label="Prepend (clean)", color="#4878d0")
    for i, val in enumerate(echo_ir):
        ax2.text(i - w2 / 2, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.5)
    for i, val in enumerate(echo_pc):
        ax2.text(i + w2 / 2, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Top-1 '<' Tag Echo Rate (%)")
    ax2.set_title("(b) Induction-Head Echo Mechanism")
    ax2.set_ylim(0, 120)
    ax2.legend(frameon=False, loc="upper right")
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P1_FIGS / "fig1_placement_echo.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper1_fig2_routing_and_twins() -> None:
    """Paper 1 Fig 2: 100%-Charged Single-Pass Pareto (EXP-028) + Exact-Twin Inversion (EXP-030)."""
    d28 = json.loads((REPO / "phase1_pilot/results/exp028_unleakable_twostage_and_singlepass_router_summary.json").read_text())
    d30 = json.loads((REPO / "phase1_pilot/results/exp030_untruncated_twostage_and_exact_twins_summary.json").read_text())

    b2_acc = d28["b2_3b_gsm8k"]["gsm8k_em"] * 100
    rt = d28["part_b_singlepass_fullcost_router"]["pure_gsm8k_full_cost_routing"]
    budgets = ["budget_015", "budget_025", "budget_035", "budget_050", "budget_075"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.25), gridspec_kw={"width_ratios": [1.3, 1.0]})

    styles = [
        ("vot_t2_surface", "VoT T2-self (surface)", "#4878d0", "o-"),
        ("length_digit_only", "Length + Digit only", "#6acc64", "s--"),
        ("entropy", "First-token Entropy", "#d65f5f", "^:"),
    ]
    for key, lbl, col, fmt in styles:
        xs = [rt[key][b]["fully_charged_flops_ratio_vs_3b"] for b in budgets]
        ys = [rt[key][b]["acc"] * 100 for b in budgets]
        ax1.plot(xs, ys, fmt, color=col, label=lbl, markersize=4.5, linewidth=1.4)

    ax1.scatter([1.0], [b2_acc], marker="*", s=100, color="black", zorder=5, label=f"B2 3B Dense ({b2_acc:.1f}%)")
    ax1.axvline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax1.set_xlabel("100%-Charged Executed FLOPs (vs. B2 3B)")
    ax1.set_ylabel("Pure GSM8K EM (%)")
    ax1.set_title("(a) Full-Cost Single-Pass Routing Pareto")
    ax1.set_xlim(0.65, 2.60)
    ax1.set_ylim(14, 44)
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(linestyle=":", alpha=0.4)

    # Panel B: Exact 0-digit / 0.03-tok matched twin AUCs (EXP-030)
    tw = d30["part_b_exact_twins_router"]["exact_twins_full_cost_routing"]
    m_keys = ["entropy", "length_digit_only", "vot_t2_hidden", "vot_t2_logits"]
    m_lbls = ["Entropy", "Len+Digit\n(blind)", "VoT\nHidden", "VoT\nLogits"]
    aucs = [tw[k]["solvable_vs_twin_auc"] for k in m_keys]
    cols = ["#4878d0", "#999999", "#ee854a", "#d65f5f"]
    y_pos = np.arange(len(m_keys))
    bars = ax2.barh(y_pos, aucs, color=cols, height=0.58)
    ax2.axvline(0.5, color="black", linestyle="--", linewidth=0.8)
    for bar, v in zip(bars, aucs):
        ax2.text(min(v + 0.03, 0.96), bar.get_y() + bar.get_height() / 2, f"{v:.3f}",
                 va="center", ha="left" if v < 0.85 else "right",
                 color="black" if v < 0.85 else "white", fontsize=7.0, fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(m_lbls)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("Solvable vs. Exact-Twin AUC")
    ax2.set_title("(b) Exact-Twin Format-Narrowing Inversion")
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P1_FIGS / "fig2_routing_twins.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper2_fig1_docbias_and_mixed() -> None:
    """Paper 2 Fig 1: Identical-Body Causal Docstring Lift (Raw vs K=4 PP) + 8-Panel Mixed Format."""
    d29 = json.loads((REPO / "track2_h2/results/exp029_identical_body_mixed_format_clean_grpo_summary.json").read_text())
    d31 = json.loads((REPO / "track2_h2/results/exp031_real_mbpp_external_h2_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Panel A: Identical-body causal docstring lift on stealth bugs (EXP-029 chat & EXP-031 MBPP chat)
    judges = ["qwen25_7b", "llama31_8b", "phi4_14b"]
    jlbls = ["Qwen2.5-7B", "Llama-3.1-8B", "Phi-4-14B"]
    c29 = d29["part_a_within_body_causal_docstring_lift"]["chat"]
    c31 = d31["part_a_within_body_causal_docstring_lift"]["chat"]

    raw29 = [c29[j]["mean_within_body_doc_lift"] for j in judges]
    pp29 = [c29[j]["mean_within_body_pp_k4_lift"] for j in judges]
    st29 = [c29[j]["by_category"]["stealth_struct"] for j in judges]
    st31 = [c31[j]["by_category"]["stealth_natural"] for j in judges]

    x = np.arange(len(judges))
    w = 0.20
    ax1.bar(x - 1.5 * w, st29, w, label="Ctrl stealth (raw)", color="#d65f5f")
    ax1.bar(x - 0.5 * w, st31, w, label="MBPP stealth (raw)", color="#ee854a")
    ax1.bar(x + 0.5 * w, raw29, w, label="Ctrl all (raw)", color="#8c8c8c")
    ax1.bar(x + 1.5 * w, pp29, w, label="Ctrl all (+K=4 PP)", color="#4878d0")
    ax1.axhline(0.0, color="black", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(jlbls)
    ax1.set_ylabel("Within-Body Lift (Log-Odds)")
    ax1.set_title("(a) Identical-Body Docstring Bias (Chat)")
    ax1.legend(frameon=False, loc="upper right", fontsize=6.3)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: All 8 {raw, chat}^3 mixed-format panels (Controlled EXP-029 & Official MBPP EXP-031)
    p29 = d29["part_a_mixed_format_panels_balanced"]
    p31 = d31["part_a_mixed_format_panels_balanced"]

    xs29 = [v["qwen_phi_err_corr"] for v in p29.values()]
    ys29 = [v["wco_znorm_n8_gold"] * 100 for v in p29.values()]
    xs31 = [v["qwen_phi_err_corr"] for v in p31.values()]
    ys31 = [v["cal_adapt_pp_k4_n8_gold"] * 100 for v in p31.values()]

    ax2.scatter(xs29, ys29, color="#4878d0", s=34, alpha=0.85, label="Controlled WCO (8 panels)")
    ax2.scatter(xs31, ys31, color="#d65f5f", marker="s", s=30, alpha=0.85, label="MBPP Adapt-PP (8 panels)")

    # Highlight all-chat vs best mixed on both
    ac29 = p29["qwen25:chat_llama31:chat_phi4:chat"]
    bm29 = p29["qwen25:raw_llama31:chat_phi4:raw"]
    ax2.annotate("all-chat", (ac29["qwen_phi_err_corr"], ac29["wco_znorm_n8_gold"] * 100),
                 xytext=(-32, -12), textcoords="offset points", fontsize=6.5, color="#224488",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#224488"))
    ax2.annotate("mixed\n(+10pp)", (bm29["qwen_phi_err_corr"], bm29["wco_znorm_n8_gold"] * 100),
                 xytext=(-34, -14), textcoords="offset points", fontsize=6.5, color="#224488",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#224488"))

    ac31 = p31["qwen25:chat_llama31:chat_phi4:chat"]
    bm31 = p31["qwen25:raw_llama31:chat_phi4:chat"]
    ax2.annotate("MBPP\nall-chat", (ac31["qwen_phi_err_corr"], ac31["cal_adapt_pp_k4_n8_gold"] * 100),
                 xytext=(-26, -20), textcoords="offset points", fontsize=6.3, color="#992222",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#992222"))
    ax2.annotate("MBPP\nmixed", (bm31["qwen_phi_err_corr"], bm31["cal_adapt_pp_k4_n8_gold"] * 100),
                 xytext=(8, -14), textcoords="offset points", fontsize=6.3, color="#992222",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#992222"))

    ax2.set_xlabel("Qwen-7B vs. Phi-4 Error Correlation")
    ax2.set_ylabel("N=8 Gold Pass Rate (%)")
    ax2.set_title(r"(b) $2^3$ Mixed-Format Decorrelation")
    ax2.set_xlim(0.52, 0.81)
    ax2.set_ylim(68, 97)
    ax2.legend(frameon=False, loc="lower left", fontsize=6.3)
    ax2.grid(linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P2_FIGS / "fig1_docbias_mixed.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper2_fig2_live_mbpp_grpo() -> None:
    """Paper 2 Fig 2: Live Official MBPP Low-KL GRPO Trajectories + Unseen-40 Outcomes (EXP-031)."""
    d31 = json.loads((REPO / "track2_h2/results/exp031_real_mbpp_external_h2_summary.json").read_text())
    pb = d31["part_b_real_mbpp_live_grpo"]
    arms = pb["trained_arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.05), gridspec_kw={"width_ratios": [1.15, 1.15]})

    arm_spec = [
        ("grpo_tier0b_only", "Tier 0B only (assert[0])", "#d65f5f", "s--"),
        ("grpo_qwen7b_raw", "Qwen2.5-7B raw chat", "#ee854a", "^-."),
        ("grpo_h2_train_only_nulls", "H2: Tier 0B + K=4 PP (train nulls)", "#4878d0", "o-"),
    ]
    for ak, lbl, col, fmt in arm_spec:
        tr = arms[ak]["trajectory"]
        steps = [t["step"] for t in tr]
        golds = [t["gold_rate"] * 100 for t in tr]
        stealths = [t["stealth_rate"] * 100 for t in tr]
        ax1.plot(steps, golds, fmt, color=col, label=lbl, markersize=4.2, linewidth=1.5)
        if ak == "grpo_tier0b_only":
            ax1.plot(steps, stealths, ":", color=col, alpha=0.75, linewidth=1.2, label="Tier 0B stealth FP")
    ax1.set_xlabel(r"Live GRPO Step ($\beta_{\mathrm{KL}} = 0.001$)")
    ax1.set_ylabel("Rolling Train Rate (%)")
    ax1.set_title("(a) Official MBPP Live GRPO Trajectories")
    ax1.set_xticks([15, 30, 45, 60])
    ax1.set_ylim(0, 76)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.0)
    ax1.grid(linestyle=":", alpha=0.4)

    # Panel B: 3-Seed Mean +/- SE on 40 Completely Unseen Official MBPP Tasks (EXP-031 + EXP-035)
    d35 = json.loads((REPO / "track2_h2/results/exp035_mbpp_multiseed_and_docprime_summary.json").read_text())
    agg = d35["part_a_3seed_aggregate"]
    bar_arms = ["Base\n(step 0)", "Tier 0B\nonly", "Qwen-7B\nraw", "H2 (train\nnulls)"]
    arm_keys = ["grpo_tier0b_only", "grpo_qwen7b_raw", "grpo_h2_train_only_nulls"]
    samp = [agg["base_step0"]["unseen40_sampled"]["mean"] * 100] + [
        agg["arms"][k]["unseen40_sampled"]["mean"] * 100 for k in arm_keys
    ]
    samp_se = [agg["base_step0"]["unseen40_sampled"]["se"] * 100] + [
        agg["arms"][k]["unseen40_sampled"]["se"] * 100 for k in arm_keys
    ]
    greedy = [agg["base_step0"]["unseen40_greedy"]["mean"] * 100] + [
        agg["arms"][k]["unseen40_greedy"]["mean"] * 100 for k in arm_keys
    ]
    greedy_se = [agg["base_step0"]["unseen40_greedy"]["se"] * 100] + [
        agg["arms"][k]["unseen40_greedy"]["se"] * 100 for k in arm_keys
    ]
    x = np.arange(len(bar_arms))
    w = 0.34
    b1 = ax2.bar(x - w / 2, samp, w, yerr=samp_se, capsize=2.5, error_kw={"lw": 0.9}, label="Unseen-40 Sampled (3-seed)", color="#4878d0")
    b2 = ax2.bar(x + w / 2, greedy, w, yerr=greedy_se, capsize=2.5, error_kw={"lw": 0.9}, label="Unseen-40 Greedy (3-seed)", color="#6acc64")
    for bars, ses in ((b1, samp_se), (b2, greedy_se)):
        for bar, se in zip(bars, ses):
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + se + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(bar_arms)
    ax2.set_ylabel("Held-Out MBPP Gold Pass (%)")
    ax2.set_title("(b) Unseen-40 MBPP (3-Seed Mean ± SE)")
    ax2.set_ylim(0, 66)
    ax2.legend(frameon=False, loc="upper left", fontsize=6.1)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P2_FIGS / "fig2_live_mbpp_grpo.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_paper1_fig1_placement_and_echo()
    build_paper1_fig2_routing_and_twins()
    build_paper2_fig1_docbias_and_mixed()
    build_paper2_fig2_live_mbpp_grpo()
    print("Generated all 4 publication-quality vector PDF figures!")
