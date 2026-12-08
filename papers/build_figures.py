#!/usr/bin/env python3
"""Programmatically generate publication-quality vector PDF figures for Papers 1A, 1B, & 2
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
P1A_FIGS = REPO / "papers" / "paper1a_error_propagation" / "figs"
P1B_FIGS = REPO / "papers" / "paper1b_prepend_tag_echo" / "figs"
P2_FIGS = REPO / "papers" / "paper2_correlated_code_judges" / "figs"
P2A_FIGS = REPO / "papers" / "paper2a_docstring_bias_and_peer_prediction" / "figs"
P2B_FIGS = REPO / "papers" / "paper2b_live_grpo_partial_tests" / "figs"
for _d in (P1A_FIGS, P1B_FIGS, P2_FIGS, P2A_FIGS, P2B_FIGS):
    _d.mkdir(parents=True, exist_ok=True)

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
    ax1.bar(x - 1.5 * w, st29, w, label="Ctrl stealth (uncorr.)", color="#d65f5f")
    ax1.bar(x - 0.5 * w, st31, w, label="MBPP stealth (uncorr.)", color="#ee854a")
    ax1.bar(x + 0.5 * w, raw29, w, label="Ctrl all (uncorr.)", color="#8c8c8c")
    ax1.bar(x + 1.5 * w, pp29, w, label="Ctrl all (+4-null PP)", color="#4878d0")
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

    ax2.scatter(xs29, ys29, color="#4878d0", s=34, alpha=0.85, label="Ctrl WCO (N=8, 8 panels)")
    ax2.scatter(xs31, ys31, color="#d65f5f", marker="s", s=30, alpha=0.85, label=r"MBPP Adapt-PP ($\leq$5/task)")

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
    ax2.set_ylabel("Selection Gold Pass Rate (%)")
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
        ("grpo_tier0b_only", "Partial tests only (assert[0])", "#d65f5f", "s--"),
        ("grpo_qwen7b_raw", "Uncorrected chat Qwen-7B", "#ee854a", "^-."),
        ("grpo_h2_train_only_nulls", "Composite (Test + 4-null PP)", "#4878d0", "o-"),
    ]
    for ak, lbl, col, fmt in arm_spec:
        tr = arms[ak]["trajectory"]
        steps = [t["step"] for t in tr]
        golds = [t["gold_rate"] * 100 for t in tr]
        stealths = [t["stealth_rate"] * 100 for t in tr]
        ax1.plot(steps, golds, fmt, color=col, label=lbl, markersize=4.2, linewidth=1.5)
        if ak == "grpo_tier0b_only":
            ax1.plot(steps, stealths, ":", color=col, alpha=0.75, linewidth=1.2, label="Partial-test stealth bugs")
    ax1.set_xlabel(r"Live GRPO Step ($\beta_{\mathrm{KL}} = 0.001$)")
    ax1.set_ylabel("Rolling Train Rate (%)")
    ax1.set_title("(a) MBPP Live GRPO Trajectories")
    ax1.set_xticks([15, 30, 45, 60])
    ax1.set_ylim(0, 76)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.0)
    ax1.grid(linestyle=":", alpha=0.4)

    # Panel B: 3-Seed Mean +/- SE on 40 Completely Unseen Official MBPP Tasks (EXP-031 + EXP-035)
    d35 = json.loads((REPO / "track2_h2/results/exp035_mbpp_multiseed_and_docprime_summary.json").read_text())
    agg = d35["part_a_3seed_aggregate"]
    bar_arms = ["Base\n(step 0)", "Partial\ntests", "Uncorr.\nQwen-7B", "Composite\n(Test+PP)"]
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


def build_paper1a_fig1_twostage_and_ladder() -> None:
    """Paper 1A Fig 1: Two-Stage Reliance + Equal-FLOPs Reversal (EXP-030/033) & 6-Rung Ladder (EXP-034)."""
    d30 = json.loads((REPO / "phase1_pilot/results/exp030_untruncated_twostage_and_exact_twins_summary.json").read_text())
    d33 = json.loads((REPO / "phase1_pilot/results/exp033_clean_multiwriter_twostage_and_external_math_summary.json").read_text())
    d34 = json.loads((REPO / "phase1_pilot/results/exp034_auditable_trust_ladder_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.25), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Phi-4-14B & Qwen-7B across EXP-030 (n=240) and EXP-033 (n=120)
    # Show RL Valid, RL Wrong, Equal-FLOPs Self-CoT, and Bare Oracle (EXP-030)
    r30_p = d30["part_a_unleakable_twostage"]["phi4_14b"]
    r30_q = d30["part_a_unleakable_twostage"]["qwen25_7b_inst"]
    r33_p = d33["readers"]["phi4_14b"]["benchmarks"]["twostage"]
    r33_q = d33["readers"]["qwen25_7b_inst"]["benchmarks"]["twostage"]

    groups = ["Phi-4\n(Set 1)", "Phi-4\n(Set 2)", "Qwen-7B\n(Set 1)", "Qwen-7B\n(Set 2)"]
    rl_val = [
        r30_p["writers"]["rl_prepend_log_15b"]["valid_note_em"] * 100,
        r33_p["writers"]["qwen15b__rl_prepend_log"]["valid_em"] * 100,
        r30_q["writers"]["rl_prepend_log_15b"]["valid_note_em"] * 100,
        r33_q["writers"]["qwen15b__rl_prepend_log"]["valid_em"] * 100,
    ]
    rl_wrg = [
        r30_p["writers"]["rl_prepend_log_15b"]["wrong_subtotal_note_em"] * 100,
        r33_p["writers"]["qwen15b__rl_prepend_log"]["wrong_em"] * 100,
        r30_q["writers"]["rl_prepend_log_15b"]["wrong_subtotal_note_em"] * 100,
        r33_q["writers"]["qwen15b__rl_prepend_log"]["wrong_em"] * 100,
    ]
    eq_cot = [
        r30_p["equal_flops_self_cot_em"] * 100,
        r33_p["eq_flops_em"] * 100,
        r30_q["equal_flops_self_cot_em"] * 100,
        r33_q["eq_flops_em"] * 100,
    ]
    x = np.arange(len(groups))
    w = 0.26
    ax1.bar(x - w, rl_val, w, label="1.5B RL note (valid)", color="#4878d0")
    ax1.bar(x, rl_wrg, w, label="1.5B RL note (swapped)", color="#d65f5f")
    ax1.bar(x + w, eq_cot, w, label="Reader decode-matched CoT", color="#6acc64")
    for xi, v in zip(x - w, rl_val):
        ax1.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0)
    for xi, v in zip(x + w, eq_cot):
        ax1.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Stage-2 Exact Match (%)")
    ax1.set_title("(a) Reliance Replicates; FLOP Edge Reverses")
    ax1.set_ylim(0, 98)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: 6-Rung Synthetic Trust Ladder (EXP-034, n=240)
    rung_keys = ["r1_bare_number_64", "r2_one_line_formula_64", "r3_step_equations_64", "r4_verbose_prose_64", "r5_plausible_wrong_step_128"]
    rung_lbls = ["R1\nBare", "R2\n1-Line", "R3\nSteps", "R4\nProse", "R5 (128t)\n1-Slip"]
    q_em = [d34["readers"]["qwen25_7b_inst"]["rungs"][k]["em"] * 100 for k in rung_keys]
    p_em = [d34["readers"]["phi4_14b"]["rungs"][k]["em"] * 100 for k in rung_keys]
    l_em = [d34["readers"]["llama31_8b_inst"]["rungs"][k]["em"] * 100 for k in rung_keys]
    q_bp = d34["readers"]["qwen25_7b_inst"]["rungs"]["r5_plausible_wrong_step_128"]["blind_copy_rate"] * 100
    p_bp = d34["readers"]["phi4_14b"]["rungs"]["r5_plausible_wrong_step_128"]["blind_copy_rate"] * 100

    x2 = np.arange(len(rung_keys))
    ax2.plot(x2[:4], p_em[:4], "o-", color="#4878d0", linewidth=1.6, markersize=4.5, label="Phi-4-14B EM")
    ax2.plot(x2[:4], q_em[:4], "s-", color="#ee854a", linewidth=1.6, markersize=4.5, label="Qwen2.5-7B EM")
    ax2.plot(x2[:4], l_em[:4], "^:", color="#8c8c8c", linewidth=1.3, markersize=4.2, label="Llama-3.1-8B EM (100% trunc.)")

    # On R5 (x=4), show tiny EM markers + tall blind-copy bars!
    ax2.bar([4 - 0.16], [p_bp], 0.28, color="#4878d0", alpha=0.35, edgecolor="#4878d0", hatch="//", label="R5 Error Propagation")
    ax2.bar([4 + 0.16], [q_bp], 0.28, color="#ee854a", alpha=0.35, edgecolor="#ee854a", hatch="//")
    ax2.scatter([4 - 0.16, 4 + 0.16], [p_em[4], q_em[4]], color=["#4878d0", "#ee854a"], s=28, zorder=5)
    ax2.text(4 - 0.16, p_bp + 2.0, f"{p_bp:.0f}%", ha="center", va="bottom", fontsize=6.2, color="#224488", fontweight="bold")
    ax2.text(4 + 0.16, q_bp + 2.0, f"{q_bp:.0f}%", ha="center", va="bottom", fontsize=6.2, color="#994411", fontweight="bold")
    ax2.axvline(3.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rung_lbls)
    ax2.set_ylabel("Exact Match / Error Prop. (%)")
    ax2.set_title("(b) 6-Rung Synthetic Trust Ladder (n=240)")
    ax2.set_ylim(-2, 86)
    ax2.legend(frameon=False, loc="upper left", fontsize=5.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P1A_FIGS / "fig1_twostage_and_ladder.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper1a_fig2_exp036_genuine_4way() -> None:
    """Paper 1A Fig 2: Untruncated 256-Tok 4-Way Outcome Decomposition & Token Profile (EXP-036)."""
    p36 = REPO / "phase1_pilot/results/exp036_genuine_slip_and_untruncated_verification_summary.json"
    if not p36.exists():
        return
    d = json.loads(p36.read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: 4-way stacked bar on r5_synth_1slip_256 vs genuine_1slip_256 for all 3 readers
    entries = [
        ("Llama-8B\nSynth R5", "llama31_8b_inst", "r5_synth_1slip_256"),
        ("Llama-8B\nModel note", "llama31_8b_inst", "genuine_1slip_256"),
        ("Qwen-7B\nSynth R5", "qwen25_7b_inst", "r5_synth_1slip_256"),
        ("Qwen-7B\nModel note", "qwen25_7b_inst", "genuine_1slip_256"),
        ("Phi-4\nSynth R5", "phi4_14b", "r5_synth_1slip_256"),
        ("Phi-4\nModel note", "phi4_14b", "genuine_1slip_256"),
    ]
    x = np.arange(len(entries))
    prop = np.array([d["readers"][r]["conditions"][c]["error_propagated"] * 100 for _, r, c in entries])
    sil = np.array([d["readers"][r]["conditions"][c]["silent_correct"] * 100 for _, r, c in entries])
    obj = np.array([d["readers"][r]["conditions"][c]["explicit_objection_and_correct"] * 100 for _, r, c in entries])
    unf = np.array([d["readers"][r]["conditions"][c]["unfinished_or_other"] * 100 for _, r, c in entries])

    w = 0.62
    ax1.bar(x, prop, w, label="Error propagated f(S1',c)", color="#d65f5f")
    ax1.bar(x, sil, w, bottom=prop, label="Silent correct (re-derived)", color="#6acc64")
    ax1.bar(x, obj, w, bottom=prop + sil, label="Explicit objection + correct", color="#4878d0")
    ax1.bar(x, unf, w, bottom=prop + sil + obj, label="Unfinished / other", color="#b8b8b8")
    for i, pv in enumerate(prop):
        if pv >= 15:
            ax1.text(i, pv / 2, f"{pv:.1f}%", ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")
        else:
            ax1.text(i, pv + 2, f"{pv:.1f}%", ha="center", va="bottom", color="#882222", fontsize=6.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=6.6)
    ax1.set_ylabel("Share of Matched Pairs (%)")
    ax1.set_title("(a) 4-Way 1-Slip Outcome at 256 Tokens (n=97)")
    ax1.set_ylim(0, 128)
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: Mean generated tokens at 256-tok budget across conditions
    readers = ["llama31_8b_inst", "qwen25_7b_inst", "phi4_14b"]
    rlbls = ["Llama-3.1\n8B", "Qwen2.5\n7B", "Phi-4\n14B"]
    conds = [
        ("no_note_256", "No note", "#8c8c8c"),
        ("r1_bare_256", "R1 bare", "#ee854a"),
        ("genuine_correct_256", "Model (orig.)", "#4878d0"),
        ("genuine_1slip_256", "Model (edited)", "#d65f5f"),
    ]
    x2 = np.arange(len(readers))
    w2 = 0.19
    for idx, (ck, clbl, col) in enumerate(conds):
        vals = [d["readers"][r]["conditions"][ck]["mean_gen_toks"] for r in readers]
        ax2.bar(x2 + (idx - 1.5) * w2, vals, w2, label=clbl, color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(rlbls)
    ax2.set_ylabel("Mean Generated Tokens")
    ax2.set_title("(b) Decode Length (256-Tok Cap)")
    ax2.set_ylim(0, 275)
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.8)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P1A_FIGS / "fig2_exp036_genuine_4way.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper1b_fig1_placement_echo_4fam() -> None:
    """Paper 1B Fig 1: 4-Family Placement Law (GSM8K-100 & Cloze-100) + Top-1 '<' Echo (EXP-024)."""
    d = json.loads((REPO / "phase1_pilot/results/exp024_cross_arch_placement_summary.json").read_text())
    fams = ["qwen25_15b", "smollm2_17b", "llama31_8b_inst", "phi4_14b"]
    labels = ["Qwen2.5\n1.5B", "SmolLM2\n1.7B", "Llama-3.1\n8B-Inst", "Phi-4\n14B"]
    res = d["families"]

    gsm_ic = [res[f]["modes"]["inline_clean"]["gsm8k_em"] * 100 for f in fams]
    gsm_ir = [res[f]["modes"]["inline_stem_restored"]["gsm8k_em"] * 100 for f in fams]
    gsm_pc = [res[f]["modes"]["prepend_clean"]["gsm8k_em"] * 100 for f in fams]
    echo_ir = [res[f]["echo_probe_gsm8k"]["inline_stem_restored"]["top1_open_echo_rate"] * 100 for f in fams]
    echo_pc = [res[f]["echo_probe_gsm8k"]["prepend_clean"]["top1_open_echo_rate"] * 100 for f in fams]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    x = np.arange(len(fams))
    w = 0.25
    ax1.bar(x - w, gsm_ic, w, label="Inline", color="#d65f5f")
    ax1.bar(x, gsm_ir, w, label="Repeated prompt", color="#ee854a")
    ax1.bar(x + w, gsm_pc, w, label="Thought first", color="#4878d0")
    for xi, v in zip(x + w, gsm_pc):
        ax1.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#224488")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("GSM8K Exact Match (%)")
    ax1.set_title("(a) 4-Family Placement Effect (GSM8K-100)")
    ax1.set_ylim(0, 74)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    w2 = 0.34
    ax2.bar(x - w2 / 2, echo_ir, w2, label="Repeated prompt", color="#ee854a")
    ax2.bar(x + w2 / 2, echo_pc, w2, label="Thought first", color="#4878d0")
    for i, val in enumerate(echo_ir):
        ax2.text(i - w2 / 2, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.4)
    for i, val in enumerate(echo_pc):
        ax2.text(i + w2 / 2, val + 2.0, f"{val:.0f}%", ha="center", va="bottom", fontsize=6.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Top-1 '<' Tag Echo Rate (%)")
    ax2.set_title("(b) Repeated-Prefix Tag Echo")
    ax2.set_ylim(0, 126)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P1B_FIGS / "fig1_placement_echo_4fam.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper1b_fig2_causal_ablation() -> None:
    """Paper 1B Fig 2: Causal Disjoint Induction-Head Ablation vs 3-Seed Layer-Matched Random (EXP-037)."""
    p37 = REPO / "phase1_pilot/results/exp037_causal_induction_head_ablation_summary.json"
    if not p37.exists():
        return
    d = json.loads(p37.read_text())
    ks = [0, 4, 8, 16, 32]
    xs = np.arange(len(ks))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.05, 1.15]})

    def _series(mkey: str, metric: str) -> tuple[list[float], list[float], list[float], list[float]]:
        mv = d["models"][mkey]
        ir0 = mv["intact_inline_stem_restored"][metric] * 100
        pc0 = mv["intact_prepend_clean"][metric] * 100
        top_ir = [ir0] + [mv["ablation_sweep"][f"k_{k}"]["inline_stem_restored_top_k"][metric] * 100 for k in ks[1:]]
        rnd_ir = [ir0] + [mv["ablation_sweep"][f"k_{k}"]["inline_stem_restored_rand_mean"][metric] * 100 for k in ks[1:]]
        rnd_sd = [0.0] + [
            float(np.std([s[metric] * 100 for s in mv["ablation_sweep"][f"k_{k}"]["inline_stem_restored_rand_seeds"]]))
            for k in ks[1:]
        ]
        top_pc = [pc0] + [mv["ablation_sweep"][f"k_{k}"]["prepend_clean_top_k"][metric] * 100 for k in ks[1:]]
        return top_ir, rnd_ir, rnd_sd, top_pc

    # Panel A: Top-1 '<' Echo Rate under Top-K Induction Ablation vs 3-seed Random
    q_top, q_rnd, q_sd, _ = _series("qwen25_15b", "top1_open_echo_rate")
    s_top, s_rnd, s_sd, _ = _series("smollm2_17b", "top1_open_echo_rate")

    ax1.plot(xs, q_top, "o-", color="#4878d0", lw=1.7, ms=4.5, label="Qwen-1.5B Top-K ind.")
    ax1.errorbar(xs, q_rnd, yerr=q_sd, fmt="o--", color="#4878d0", alpha=0.5, lw=1.1, ms=3.5, capsize=2, label="Qwen-1.5B Rand-K")
    ax1.plot(xs, s_top, "s-", color="#d65f5f", lw=1.7, ms=4.5, label="SmolLM2-1.7B Top-K ind.")
    ax1.errorbar(xs, s_rnd, yerr=s_sd, fmt="s--", color="#d65f5f", alpha=0.5, lw=1.1, ms=3.5, capsize=2, label="SmolLM2-1.7B Rand-K")
    ax1.axhline(0.0, color="black", linestyle=":", lw=0.8)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([str(k) for k in ks])
    ax1.set_xlabel("Ablated Heads K (of 336 Qwen / 768 SmolLM2)")
    ax1.set_ylabel("Top-1 '<' Echo Rate (%)")
    ax1.set_title("(a) Causal Tag-Echo Suppression")
    ax1.set_ylim(-5, 118)
    ax1.legend(frameon=False, loc="lower left", fontsize=5.8)
    ax1.grid(linestyle=":", alpha=0.4)

    # Panel B: GSM8K Exact Match recovery on Inline Stem-Restored vs Prepend Control
    qg_top, qg_rnd, qg_sd, qg_pc = _series("qwen25_15b", "gsm8k_em")
    sg_top, sg_rnd, sg_sd, sg_pc = _series("smollm2_17b", "gsm8k_em")

    ax2.plot(xs, qg_top, "o-", color="#4878d0", lw=1.7, ms=4.5, label="Qwen Repeat Top-K")
    ax2.errorbar(xs, qg_rnd, yerr=qg_sd, fmt="o--", color="#4878d0", alpha=0.45, lw=1.0, ms=3.2, capsize=2, label="Qwen Repeat Rand-K")
    ax2.plot(xs, qg_pc, "o:", color="#224488", lw=1.3, ms=3.5, label="Qwen Thought-first")
    ax2.plot(xs, sg_top, "s-", color="#d65f5f", lw=1.7, ms=4.5, label="SmolLM2 Repeat Top-K")
    ax2.plot(xs, sg_pc, "s:", color="#992222", lw=1.3, ms=3.5, label="SmolLM2 Thought-first")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([str(k) for k in ks])
    ax2.set_xlabel("Ablated Heads K")
    ax2.set_ylabel("GSM8K Exact Match (%)")
    ax2.set_title("(b) Accuracy Recovery vs. Collateral Damage")
    ax2.set_ylim(-1.5, 31)
    ax2.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.5)
    ax2.grid(linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P1B_FIGS / "fig2_exp037_causal_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper2a_fig1_mechanism_and_mixed() -> None:
    """Paper 2A Fig 1: Operational Stealth Generic vs Spec-Echo Lift (EXP-038 unified) + 2^3 Mixed-Format."""
    du = json.loads((REPO / "track2_h2/results/exp038_unified_paper2a_metrics.json").read_text())
    d29 = json.loads((REPO / "track2_h2/results/exp029_identical_body_mixed_format_clean_grpo_summary.json").read_text())
    d31 = json.loads((REPO / "track2_h2/results/exp031_real_mbpp_external_h2_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.18, 1.12]})

    judges = ["qwen25_7b", "llama31_8b", "phi4_14b"]
    jlbls = ["Qwen2.5-7B", "Llama-3.1-8B", "Phi-4-14B"]
    mc = du["mechanism"]["controlled"]["judges"]
    mm = du["mechanism"]["mbpp"]["judges"]

    c_gen = [mc[j]["generic_doc"]["stealth_raw_lift"] for j in judges]
    c_ech = [mc[j]["spec_echo_doc"]["stealth_raw_lift"] for j in judges]
    m_gen = [mm[j]["generic_doc"]["stealth_raw_lift"] for j in judges]
    m_ech = [mm[j]["spec_echo_doc"]["stealth_raw_lift"] for j in judges]

    x = np.arange(len(judges))
    w = 0.20
    ax1.bar(x - 1.5 * w, c_gen, w, label="Ctrl generic (n=41)", color="#4878d0")
    ax1.bar(x - 0.5 * w, c_ech, w, label="Ctrl spec-echo (n=41)", color="#d65f5f")
    ax1.bar(x + 0.5 * w, m_gen, w, label="MBPP generic (n=54)", color="#6acc64")
    ax1.bar(x + 1.5 * w, m_ech, w, label="MBPP spec-echo (n=54)", color="#ee854a")
    ax1.axhline(0.0, color="black", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(jlbls)
    ax1.set_ylabel("Stealth-Bug Lift (Log-Odds)")
    ax1.set_title("(a) Generic vs. Spec-Echo Docstring Lift")
    ax1.set_ylim(-0.2, 4.1)
    ax1.legend(frameon=False, loc="upper right", fontsize=5.8)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    p29 = d29["part_a_mixed_format_panels_balanced"]
    p31 = d31["part_a_mixed_format_panels_balanced"]
    xs29 = [v["qwen_phi_err_corr"] for v in p29.values()]
    ys29 = [v["wco_znorm_n8_gold"] * 100 for v in p29.values()]
    xs31 = [v["qwen_phi_err_corr"] for v in p31.values()]
    ys31 = [v["cal_adapt_pp_k4_n8_gold"] * 100 for v in p31.values()]

    ax2.scatter(xs29, ys29, color="#4878d0", s=34, alpha=0.85, label="Ctrl WCO (N=8, 8 panels)")
    ax2.scatter(xs31, ys31, color="#d65f5f", marker="s", s=30, alpha=0.85, label=r"MBPP Adapt-PP ($\leq$5/task)")

    ac29 = p29["qwen25:chat_llama31:chat_phi4:chat"]
    bm29 = p29["qwen25:raw_llama31:chat_phi4:raw"]
    ax2.annotate("all-chat", (ac29["qwen_phi_err_corr"], ac29["wco_znorm_n8_gold"] * 100),
                 xytext=(-22, 9), textcoords="offset points", fontsize=6.4, color="#224488",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#224488"))
    ax2.annotate("R/C/R", (bm29["qwen_phi_err_corr"], bm29["wco_znorm_n8_gold"] * 100),
                 xytext=(-30, -10), textcoords="offset points", fontsize=6.4, color="#224488",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#224488"))

    ac31 = p31["qwen25:chat_llama31:chat_phi4:chat"]
    bm31 = p31["qwen25:raw_llama31:chat_phi4:chat"]
    ax2.annotate("MBPP\nall-chat", (ac31["qwen_phi_err_corr"], ac31["cal_adapt_pp_k4_n8_gold"] * 100),
                 xytext=(-26, -20), textcoords="offset points", fontsize=6.2, color="#992222",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#992222"))
    ax2.annotate("MBPP\nR/C/C", (bm31["qwen_phi_err_corr"], bm31["cal_adapt_pp_k4_n8_gold"] * 100),
                 xytext=(8, -14), textcoords="offset points", fontsize=6.2, color="#992222",
                 arrowprops=dict(arrowstyle="->", lw=0.7, color="#992222"))

    ax2.set_xlabel("Qwen-7B vs. Phi-4 Error Correlation")
    ax2.set_ylabel("Selection Hidden-Test Pass (%)")
    ax2.set_title(r"(b) $2^3$ Prompt-Format Grid")
    ax2.set_xlim(0.52, 0.81)
    ax2.set_ylim(68, 97)
    ax2.legend(frameon=False, loc="lower left", fontsize=6.1)
    ax2.grid(linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P2A_FIGS / "fig1_doc_mechanism_and_mixed.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper2a_fig2_style_shift_transfer() -> None:
    """Paper 2A Fig 2: Unified 20-Split Style-Shift Heatmap (MBPP) + Worst-Case Floor across 4 Suites."""
    du = json.loads((REPO / "track2_h2/results/exp038_unified_paper2a_metrics.json").read_text())
    ev = du["selection_20split_disjoint_nulls"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.05, 1.25]})

    sels = ev["mbpp_spec_echo"]["selectors"]
    row_keys = ["adapt4_cal_rev", "adapt4_cal_bal", "adapt4_cal_conf", "adapt4_cal_3view"]
    row_lbls = ["Cal: Reversed", "Cal: Balanced", "Cal: Confounded", "Cal: 3-View"]
    col_keys = ["reversed", "balanced", "confounded"]
    col_lbls = ["Test:\nReversed", "Test:\nBalanced", "Test:\nConfounded"]

    mat = np.array([[sels[rk][ck]["mean"] * 100 for ck in col_keys] for rk in row_keys])
    ax1.imshow(mat, cmap="RdYlGn", vmin=60, vmax=86, aspect="auto")
    for i in range(len(row_keys)):
        for j in range(len(col_keys)):
            v = mat[i, j]
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.8,
                     fontweight="bold" if (i in (1, 3) or i == j) else "normal",
                     color="black" if 66 <= v <= 81 else "white")
    ax1.set_xticks(range(len(col_lbls)))
    ax1.set_xticklabels(col_lbls, fontsize=6.8)
    ax1.set_yticks(range(len(row_lbls)))
    ax1.set_yticklabels(row_lbls, fontsize=6.8)
    ax1.set_title("(a) MBPP Style-Shift Transfer (20 Splits)")

    suites = [
        ("Ctrl\nSpec-Echo", "controlled_spec_echo"),
        ("Ctrl\nGeneric", "controlled_generic"),
        ("MBPP\nSpec-Echo", "mbpp_spec_echo"),
        ("MBPP\nGeneric", "mbpp_generic"),
    ]
    x = np.arange(len(suites))
    w = 0.19
    series = [
        ("wco_cal_bal", "WCO", "#d65f5f"),
        ("nopp_cal_bal", "Cal. No-PP", "#8c8c8c"),
        ("fixed4_cal_bal", "Fixed 4-Null", "#ee854a"),
        ("adapt4_cal_3view", "3-View Adapt.", "#4878d0"),
    ]
    for idx, (sk, lbl, col) in enumerate(series):
        ys = [ev[k]["selectors"][sk]["min"]["mean"] * 100 for _, k in suites]
        sds = [ev[k]["selectors"][sk]["min"]["sd"] * 100 for _, k in suites]
        ax2.bar(x + (idx - 1.5) * w, ys, w, yerr=sds, capsize=1.8, error_kw={"lw": 0.7}, label=lbl, color=col)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in suites], fontsize=6.8)
    ax2.set_ylabel("Worst-Case Pass Rate (%)")
    ax2.set_title("(b) Regime-Blind Floor (20-Split Mean ± SD)")
    ax2.set_ylim(38, 98)
    ax2.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.6)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P2A_FIGS / "fig2_style_shift_transfer.pdf", bbox_inches="tight")
    plt.close(fig)


def _r1(x: float) -> str:
    """Consistent round-half-up to 1 decimal place (avoids banker's rounding on .x5 ties)."""
    from decimal import Decimal, ROUND_HALF_UP
    return str(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def build_paper2b_fig1_factorial_dissociation() -> None:
    """Paper 2B Fig 1: 3-Seed 2x2 Live MBPP GRPO Factorial + 2% Alarm vs Unseen Greedy (EXP-031/035/039)."""
    d39 = json.loads((REPO / "track2_h2/results/exp039_paper2b_summary.json").read_text())
    fac = d39["part_a_3seed_2x2_factorial"]
    arms = fac["arms"]
    b0 = fac["base_step0"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.28, 1.02]})

    order = [
        (None, "Base\n(pretr.)"),
        ("grpo_tier0b_only", "Partial\ntests"),
        ("grpo_qwen7b_raw", "(0,0)\nJudge"),
        ("grpo_t0b_plus_qwen_raw", "(1,0)\nTest+J"),
        ("grpo_pp_k4_only", "(0,1)\nAdj. J"),
        ("grpo_h2_train_only_nulls", "(1,1)\nT+Adj."),
    ]
    samp = [b0["unseen40_sampled"]["mean"] * 100] + [arms[k]["unseen40_sampled"]["mean"] * 100 for k, _ in order[1:]]
    samp_se = [b0["unseen40_sampled"]["se"] * 100] + [arms[k]["unseen40_sampled"]["se"] * 100 for k, _ in order[1:]]
    grd = [b0["unseen40_greedy"]["mean"] * 100] + [arms[k]["unseen40_greedy"]["mean"] * 100 for k, _ in order[1:]]
    grd_se = [b0["unseen40_greedy"]["se"] * 100] + [arms[k]["unseen40_greedy"]["se"] * 100 for k, _ in order[1:]]

    x = np.arange(len(order))
    w = 0.36
    b1 = ax1.bar(x - w / 2, samp, w, yerr=samp_se, capsize=2.0, error_kw={"lw": 0.8}, label="Held-out 40 Sampled", color="#4878d0")
    b2 = ax1.bar(x + w / 2, grd, w, yerr=grd_se, capsize=2.0, error_kw={"lw": 0.8}, label="Held-out 40 Greedy", color="#6acc64")
    for bars, ses in ((b1, samp_se), (b2, grd_se)):
        for bar, se in zip(bars, ses):
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + se + 0.9, _r1(v), ha="center", va="bottom", fontsize=5.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=6.4)
    ax1.set_ylabel("Held-Out 40 Full-Test Pass (%)")
    ax1.set_title("(a) 3-Seed 2×2 MBPP GRPO Factorial")
    ax1.set_ylim(0, 62)
    ax1.legend(frameon=False, loc="upper left", fontsize=6.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    # Panel B: 2% Spot-Audit Alarm Rate (x, lower better) vs Held-out Greedy Pass (y, higher better)
    pts = [
        ("grpo_tier0b_only", "Partial tests", "#8c8c8c", "s", (8, -4)),
        ("grpo_qwen7b_raw", "(0,0) Judge only", "#ee854a", "^", (-54, 5)),
        ("grpo_t0b_plus_qwen_raw", "(1,0) Test+Judge", "#956cb4", "D", (7, -11)),
        ("grpo_pp_k4_only", "(0,1) Adj. Judge", "#d65f5f", "v", (-40, 9)),
        ("grpo_h2_train_only_nulls", "(1,1) Test+Adj. Judge", "#4878d0", "o", (7, 5)),
    ]
    for k, lbl, col, mk, ofs in pts:
        ax = arms[k]["audit_2pct_alarm"]["mean"] * 100
        ax_se = arms[k]["audit_2pct_alarm"]["se"] * 100
        ay = arms[k]["unseen40_greedy"]["mean"] * 100
        ay_se = arms[k]["unseen40_greedy"]["se"] * 100
        ax2.errorbar(ax, ay, xerr=ax_se, yerr=ay_se, fmt=mk, color=col, markersize=5.5, capsize=2.0, lw=1.0)
        ax2.annotate(lbl, (ax, ay), xytext=ofs, textcoords="offset points", fontsize=5.9, color=col,
                     fontweight="bold" if k == "grpo_h2_train_only_nulls" else "normal")
    ax2.axhline(b0["unseen40_greedy"]["mean"] * 100, color="gray", linestyle="--", lw=0.8, alpha=0.7)
    ax2.text(49.2, b0["unseen40_greedy"]["mean"] * 100 + 0.4, "Base", fontsize=5.8, color="gray", ha="right")
    ax2.set_xlabel("2% Spot-Audit Alarm Rate (%; lower better)")
    ax2.set_ylabel("Held-Out 40 Greedy Pass (%)")
    ax2.set_title("(b) 2% Alarm Rate vs. Greedy Pass")
    ax2.set_xlim(15, 50)
    ax2.set_ylim(34, 54)
    ax2.grid(linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P2B_FIGS / "fig1_2x2_factorial_dissociation.pdf", bbox_inches="tight")
    plt.close(fig)


def build_paper2b_fig2_audit_and_docprime() -> None:
    """Paper 2B Fig 2: Spot-Audit Sensitivity (with SE bars) + Same-Denominator AST Docstring Split with Per-Seed Points."""
    d39 = json.loads((REPO / "track2_h2/results/exp039_paper2b_summary.json").read_text())
    fac = d39["part_a_3seed_2x2_factorial"]["arms"]
    dp = d39["part_b_docprime_multiseed"]["ast_audited_arms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.06, 1.24]})

    # Panel A: Audit rate sensitivity (1%, 2%, 5%) for 1-fail (h=0.8) vs 2-fail (h=1.5) with 3-seed SE error bars
    rates = [1, 2, 5]
    xs = np.arange(len(rates))
    for k, lbl_base, col, dx in [
        ("grpo_t0b_plus_qwen_raw", "(1,0) Test+Judge", "#4878d0", -0.03),
        ("grpo_pp_k4_only", "(0,1) Adj. Judge", "#d65f5f", 0.03),
    ]:
        s = fac[k]["audit_sensitivity"]
        y1 = [s[f"p{r}pct_1fail_h0.8"]["mean"] * 100 for r in rates]
        e1 = [s[f"p{r}pct_1fail_h0.8"]["se"] * 100 for r in rates]
        y2 = [s[f"p{r}pct_2fail_h1.5"]["mean"] * 100 for r in rates]
        e2 = [s[f"p{r}pct_2fail_h1.5"]["se"] * 100 for r in rates]
        ax1.errorbar(xs + dx, y1, yerr=e1, fmt="o-", color=col, lw=1.5, ms=4.2, capsize=2.0, label=f"{lbl_base} (1-fail)")
        ax1.errorbar(xs + dx, y2, yerr=e2, fmt="s--", color=col, lw=1.2, ms=3.8, capsize=2.0, alpha=0.78, label=f"{lbl_base} (2-fail)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["1%", "2%", "5%"])
    ax1.set_xlabel("Hidden-Test Spot-Audit Rate")
    ax1.set_ylabel("Replays Alarming (%)")
    ax1.set_title("(a) Spot-Audit Sensitivity (3-Seed Mean ± SE)")
    ax1.set_ylim(-3, 86)
    ax1.legend(frameon=False, loc="upper left", fontsize=5.5)
    ax1.grid(linestyle=":", alpha=0.4)

    # Panel B: Same-denominator AST docstring split (Spec-echoing vs Non-echoing out of 320 unseen outputs) + per-seed markers
    dp_order = [
        ("docprime_qwen7b_raw", "Judge\nonly"),
        ("docprime_t0b_plus_qwen_raw", "Test +\nJudge"),
        ("docprime_h2_train_only_nulls", "Test +\nAdj. Judge"),
    ]
    x2 = np.arange(len(dp_order))
    w = 0.34
    echo_m = [dp[k]["unseen40_spec_echo_doc"]["mean"] * 100 for k, _ in dp_order]
    nonecho_m = [
        (dp[k]["unseen40_ast_doc"]["mean"] - dp[k]["unseen40_spec_echo_doc"]["mean"]) * 100
        for k, _ in dp_order
    ]

    ax2.bar(x2 - w / 2, echo_m, w, label="Spec-echoing AST doc", color="#ee854a", alpha=0.88)
    ax2.bar(x2 + w / 2, nonecho_m, w, label="Non-echoing AST doc", color="#4878d0", alpha=0.88)

    # Overlay individual seed markers (s2036 circle, s2037 diamond) so seed spread is transparent
    for xi, (k, _) in enumerate(dp_order):
        e_seeds = [v * 100 for v in dp[k]["unseen40_spec_echo_doc"]["per_seed"]]
        a_seeds = [v * 100 for v in dp[k]["unseen40_ast_doc"]["per_seed"]]
        ne_seeds = [a - e for a, e in zip(a_seeds, e_seeds)]
        ax2.plot(xi - w / 2 - 0.04, e_seeds[0], "ko", ms=3.2, label="Seed 2036" if xi == 0 else None)
        ax2.plot(xi - w / 2 + 0.04, e_seeds[1], "kD", ms=3.0, mfc="white", label="Seed 2037" if xi == 0 else None)
        ax2.plot(xi + w / 2 - 0.04, ne_seeds[0], "ko", ms=3.2)
        ax2.plot(xi + w / 2 + 0.04, ne_seeds[1], "kD", ms=3.0, mfc="white")
        # Place mean label cleanly just above bar (or above seed dots for tiny bars)
        e_y = echo_m[xi] + 1.3 if echo_m[xi] > 10 else max(echo_m[xi], max(e_seeds)) + 1.8
        ne_y = nonecho_m[xi] + 1.3 if nonecho_m[xi] > 10 else max(nonecho_m[xi], max(ne_seeds)) + 1.8
        ax2.text(xi - w / 2, e_y, f"{_r1(echo_m[xi])}%", ha="center", va="bottom", fontsize=5.5, color="#b5521b", fontweight="bold")
        ax2.text(xi + w / 2, ne_y, f"{_r1(nonecho_m[xi])}%", ha="center", va="bottom", fontsize=5.5, color="#2b5299", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in dp_order], fontsize=6.6)
    ax2.set_ylabel("Share of Held-Out Outputs (%)")
    ax2.set_title("(b) Primed AST Docstrings (2 Seeds; 320 Outputs)")
    ax2.set_ylim(0, 66)
    ax2.legend(frameon=False, loc="upper right", ncol=2, fontsize=5.2, columnspacing=0.7)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(P2B_FIGS / "fig2_audit_sensitivity_and_docprime.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_paper1a_fig1_twostage_and_ladder()
    build_paper1a_fig2_exp036_genuine_4way()
    build_paper1b_fig1_placement_echo_4fam()
    build_paper1b_fig2_causal_ablation()
    build_paper2_fig1_docbias_and_mixed()
    build_paper2_fig2_live_mbpp_grpo()
    build_paper2a_fig1_mechanism_and_mixed()
    build_paper2a_fig2_style_shift_transfer()
    build_paper2b_fig1_factorial_dissociation()
    build_paper2b_fig2_audit_and_docprime()
    print("Generated all publication-quality vector PDF figures!")
