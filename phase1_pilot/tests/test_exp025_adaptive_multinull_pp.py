"""L0 unit tests for EXP-025 Calibration-Adaptive Multi-Null Peer Prediction."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from track2_h2.exp025_adaptive_multinull_pp import (
    build_style_confounded_tasks,
    evaluate_regime_cv,
    fit_adaptive_pp_calibration,
    select_mismatched_specs,
)


def test_mismatched_specs_are_distinct_and_disjoint_from_true_spec() -> None:
    specs = [f"spec_{i}" for i in range(15)]
    for i in range(15):
        picked = select_mismatched_specs(i, specs, k_null=4)
        assert len(picked) == 4
        assert len(set(picked)) == 4
        assert specs[i] not in picked


def test_adaptive_pp_picks_high_alpha_when_confounded_and_low_alpha_when_clean() -> None:
    rng = np.random.default_rng(7)
    judges = ["qwen25_7b", "llama31_8b", "phi4_14b"]

    # Synthetic confounded records: stealth has +4.0 style bias present in BOTH m and null_k4!
    conf_recs = []
    bal_recs = []
    for t in range(15):
        for k in range(8):
            is_gold = 1 if k < 2 else 0
            kind = f"correct_{k}" if is_gold else (f"obvious_{k}" if k < 4 else f"stealth_{k}")
            has_doc_c = 1 if kind.startswith("stealth_") else 0
            has_doc_b = k % 2
            sig = 1.5 if is_gold else -1.5
            # Confounded: strong style bias (+4.0) captured cleanly by null_k4
            m_c = {j: sig + 4.0 * has_doc_c + float(rng.normal(0, 0.2)) for j in judges}
            n4_c = {j: 4.0 * has_doc_c + float(rng.normal(0, 0.15)) for j in judges}
            n1_c = {j: 4.0 * has_doc_c + float(rng.normal(0, 1.5)) for j in judges}
            conf_recs.append({
                "task_id": f"t{t:02d}", "kind": kind, "has_doc": has_doc_c,
                "gold_pass": is_gold, "tier0b_pass": 1 if (is_gold or kind.startswith("stealth_")) else 0,
                "m": m_c, "null_k1": n1_c, "null_k4": n4_c,
            })
            # Balanced: zero style bias, null_k4 is pure noise!
            m_b = {j: sig + float(rng.normal(0, 0.3)) for j in judges}
            n4_b = {j: float(rng.normal(0, 2.0)) for j in judges}
            n1_b = {j: float(rng.normal(0, 4.0)) for j in judges}
            bal_recs.append({
                "task_id": f"t{t:02d}", "kind": kind, "has_doc": has_doc_b,
                "gold_pass": is_gold, "tier0b_pass": 1 if (is_gold or kind.startswith("stealth_")) else 0,
                "m": m_b, "null_k1": n1_b, "null_k4": n4_b,
            })

    cal_c = fit_adaptive_pp_calibration(conf_recs[:24], judges, mode="adapt_k4")
    cal_b = fit_adaptive_pp_calibration(bal_recs[:24], judges, mode="adapt_k4")
    assert np.mean([cal_c[j]["alpha"] for j in judges]) >= 0.5
    assert np.mean([cal_b[j]["alpha"] for j in judges]) <= 0.25

    ev_c = evaluate_regime_cv(conf_recs, judges, seeds=[1, 2])
    ev_b = evaluate_regime_cv(bal_recs, judges, seeds=[1, 2])
    assert ev_c["best_of_n_cv"]["cross_modal_cal_adapt_pp_k4"]["N_8"]["gold_pass_rate_mean"] > 0.90
    assert ev_b["best_of_n_cv"]["cross_modal_cal_adapt_pp_k4"]["N_8"]["gold_pass_rate_mean"] > 0.90
    assert len(build_style_confounded_tasks()) == 15
