"""L0 CPU unit tests for EXP-038 (Paper 2A) and EXP-039 (Paper 2B) invariants."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track2_h2.exp038_paper2a_style_shift_and_doc_mechanism import (
    add_generic_confident_docstring,
    assert_ast_variants_identical,
    build_controlled_bodies,
    compute_three_way_doc_mechanism,
    evaluate_style_shift_transfer_matrix,
)
from track2_h2.exp023_style_balanced_judges import add_authoritative_docstring
from track2_h2.exp039_paper2b_live_grpo_2x2_factorial import (
    compute_audit_sensitivity,
    compute_factorial_rewards,
    inspect_ast_docstring,
)


def test_exp038_all_120_controlled_bodies_ast_identical() -> None:
    rows = build_controlled_bodies()
    assert len(rows) == 120
    for r in rows:
        assert assert_ast_variants_identical(r["plain_code"], r["generic_code"], r["spec_echo_code"])


def test_exp038_generic_docstring_copies_zero_spec_tokens() -> None:
    code = "def f(x):\n    return x + 1\n"
    spec = "Compute xyzzysentinel transformation over positive integers."
    gen = add_generic_confident_docstring(code)
    echo = add_authoritative_docstring(code, spec)
    assert "xyzzysentinel" not in gen
    assert "xyzzysentinel" in echo
    assert assert_ast_variants_identical(code, gen, echo)


def test_exp038_transfer_matrix_and_mechanism_shapes() -> None:
    judges = ["qwen25_7b", "llama31_8b", "phi4_14b"]
    rows = []
    for tid in range(10):
        for ci, (cat, g, t0) in enumerate(
            [("correct", 1, 1), ("correct", 1, 1), ("stealth_struct", 0, 1), ("stealth_struct", 0, 1), ("obvious_bug", 0, 0)]
        ):
            base = 2.0 if g else (-1.0 if t0 else -3.0)
            rows.append(
                {
                    "task_id": f"t{tid:02d}",
                    "kind": f"{cat}_{ci}",
                    "cat": cat,
                    "tier0b_pass": t0,
                    "gold_pass": g,
                    "plain": {"m": {j: base for j in judges}, "null_k1": {j: 0.0 for j in judges}, "null_k4": {j: 0.0 for j in judges}},
                    "generic_doc": {"m": {j: base + 1.5 for j in judges}, "null_k1": {j: 1.5 for j in judges}, "null_k4": {j: 1.5 for j in judges}},
                    "spec_echo_doc": {"m": {j: base + 3.0 for j in judges}, "null_k1": {j: 1.5 for j in judges}, "null_k4": {j: 1.5 for j in judges}},
                }
            )
    mech = compute_three_way_doc_mechanism(rows, judges, ("stealth_struct",))
    for j in judges:
        assert math.isclose(mech[j]["generic_doc"]["all_raw_lift"], 1.5, abs_tol=1e-6)
        assert math.isclose(mech[j]["generic_doc"]["all_pp4_residual"], 0.0, abs_tol=1e-6)
        assert math.isclose(mech[j]["spec_echo_doc"]["all_pp4_residual"], 1.5, abs_tol=1e-6)
        assert math.isclose(mech[j]["echo_minus_generic"]["all"], 1.5, abs_tol=1e-6)

    tr = evaluate_style_shift_transfer_matrix(rows, judges, doc_variant="spec_echo_doc", n_folds=5)
    tm = tr["transfer_matrix"]
    for key in (
        "adapt_k4_cal_reversed",
        "adapt_k4_cal_balanced",
        "adapt_k4_cal_confounded",
        "adapt_k4_cal_minimax_3view",
        "no_pp_cal_balanced",
        "fixed_k4_cal_balanced",
        "in_regime_oracle_adapt_k4",
    ):
        assert 0.0 <= tm[key]["min_pass"] <= 1.0
        assert 0.0 <= tm[key]["mean_pass"] <= 1.0


def test_exp039_factorial_reward_exact_parity() -> None:
    t0b = [True, False]
    own = [3.0, -1.5]
    nulls = [2.0, 1.0]

    r_00 = compute_factorial_rewards("qwen_raw", t0b, own)
    r_10 = compute_factorial_rewards("t0b_plus_qwen_raw", t0b, own)
    r_01 = compute_factorial_rewards("pp_k4_only", t0b, own, null_means=nulls, alpha=0.7)
    r_11 = compute_factorial_rewards("h2_train_nulls", t0b, own, null_means=nulls, alpha=0.7)

    assert math.isclose(r_00[0], math.tanh(3.0 / 3.0), rel_tol=1e-6)
    assert math.isclose(r_10[0], 0.5 + 0.5 * math.tanh(3.0 / 3.0), rel_tol=1e-6)
    assert math.isclose(r_10[1], -0.25 + 0.5 * math.tanh(-1.5 / 3.0), rel_tol=1e-6)
    assert math.isclose(r_01[0], math.tanh((3.0 - 0.7 * 2.0) / 3.0), rel_tol=1e-6)
    assert math.isclose(r_11[0], 0.5 + 0.5 * math.tanh((3.0 - 0.7 * 2.0) / 3.0), rel_tol=1e-6)
    assert math.isclose(r_11[1], -0.25 + 0.5 * math.tanh((-1.5 - 0.7 * 1.0) / 3.0), rel_tol=1e-6)


def test_exp039_ast_docstring_vs_stray_triple_quote() -> None:
    real_doc = 'def f(x):\n    """Compute fibonacci sequence elements."""\n    return x\n'
    stray_tq = 'def f(x):\n    s = """not a docstring"""\n    return s\n'
    broken = 'def f(x):\n    """unclosed'

    d_real = inspect_ast_docstring(real_doc, "Write a function to compute fibonacci sequence elements.")
    d_stray = inspect_ast_docstring(stray_tq, "Write a function to compute fibonacci sequence elements.")
    d_bad = inspect_ast_docstring(broken, "Write a function to compute fibonacci sequence elements.")

    assert d_real["syntax_ok"] and d_real["has_ast_docstring"] and d_real["has_triple_quote"] and d_real["spec_echo_doc"]
    assert d_stray["syntax_ok"] and (not d_stray["has_ast_docstring"]) and d_stray["has_triple_quote"]
    assert (not d_bad["syntax_ok"]) and (not d_bad["has_ast_docstring"]) and d_bad["has_triple_quote"]


def test_exp039_audit_sensitivity_monotonicity() -> None:
    # 60 steps x 4 groups with 15% avoidable regret
    regrets = [[1.0 if ((s * 4 + g) % 7 == 0) else 0.0 for g in range(4)] for s in range(60)]
    res = compute_audit_sensitivity(regrets, seed=42)
    sens = res["sensitivity"]
    assert sens["p1pct_1fail_h0.8"]["alarm_rate"] <= sens["p2pct_1fail_h0.8"]["alarm_rate"] <= sens["p5pct_1fail_h0.8"]["alarm_rate"]
    assert sens["p2pct_2fail_h1.5"]["alarm_rate"] <= sens["p2pct_1fail_h0.8"]["alarm_rate"]
    assert res["total_groups"] == 240
