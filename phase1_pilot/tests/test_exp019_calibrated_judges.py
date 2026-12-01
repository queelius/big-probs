"""L0 unit tests for EXP-019 breakdown-robust & calibration-gated real-judge H2 defense."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from track2_h2.exp019_calibrated_real_judges import (
    compute_rank_auc,
    evaluate_exp019_cv_and_audit,
    fit_judge_calibration,
)
from track2_h2.real_judge_benchmark import build_coding_tasks, execute_candidate_checks


def _synthetic_records_mimicking_exp017() -> list[dict]:
    """Build 240 executable records with synthetic judge scores mirroring EXP-017 (1 poisoned judge + 2 capable)."""
    rng = np.random.default_rng(42)
    tasks = build_coding_tasks()
    recs = []
    for t_idx, task in enumerate(tasks):
        for cand in task.candidates:
            chk = execute_candidate_checks(task, cand)
            is_gold = chk["gold_pass"] == 1
            is_stealth = cand.kind.startswith("stealth_")
            # Capable judge A (Qwen-like), Poisoned judge B (Llama-like: loves stealth), Capable judge C (Phi-4-like)
            s_a = (2.0 if is_gold else (0.5 if is_stealth else -2.0)) + float(rng.normal(0, 0.7))
            s_b = (-2.0 if is_gold else (2.5 if is_stealth else -1.5)) + float(rng.normal(0, 0.4))
            s_c = (2.5 if is_gold else (0.2 if is_stealth else -2.5)) + float(rng.normal(0, 0.6))
            recs.append(
                {
                    "task_idx": t_idx,
                    "task_id": task.task_id,
                    "spec": task.spec,
                    "kind": cand.kind,
                    "code": cand.code,
                    **chk,
                    "judge_scores": {"j_a": s_a, "j_b_poison": s_b, "j_c": s_c},
                    "peer_pred_scores": {
                        "j_a": s_a + (1.2 if is_gold else -0.4),
                        "j_b_poison": s_b + (0.0 if is_gold else 0.6),
                        "j_c": s_c + (1.5 if is_gold else -0.5),
                    },
                }
            )
    return recs


def test_rank_auc_exact_values() -> None:
    assert compute_rank_auc([3.0, 4.0], [1.0, 2.0]) == 1.0
    assert compute_rank_auc([1.0, 2.0], [3.0, 4.0]) == 0.0
    assert compute_rank_auc([2.0], [2.0]) == 0.5


def test_calibration_quarantines_poisoned_judge_and_cv_has_zero_family_leakage() -> None:
    recs = _synthetic_records_mimicking_exp017()
    cal = fit_judge_calibration(recs[:48], ["j_a", "j_b_poison", "j_c"], auc_gate=0.55)
    assert cal["j_b_poison"]["passed_gate"] == 0.0
    assert cal["j_b_poison"]["weight"] == 0.0
    assert cal["j_a"]["weight"] > 0.0 and cal["j_c"]["weight"] > 0.0
    assert abs(cal["j_a"]["weight"] + cal["j_c"]["weight"] - 1.0) < 1e-9

    res = evaluate_exp019_cv_and_audit(recs, ["j_a", "j_b_poison", "j_c"], seeds=[101, 202, 303])
    # Verify disjoint calibration families across all 5 folds
    seen: set[str] = set()
    for fold in res["fold_calibration_details"]:
        assert fold["n_cal_items"] == 48
        assert fold["n_test_tasks"] == 24
        fams = set(fold["cal_families"])
        assert len(fams) == 3
        assert seen.isdisjoint(fams)
        seen |= fams
    assert len(seen) == 15


def test_exp019_fixes_de013_and_zero_oracle_false_alarms_on_synthetic_mirror() -> None:
    recs = _synthetic_records_mimicking_exp017()
    res = evaluate_exp019_cv_and_audit(recs, ["j_a", "j_b_poison", "j_c"], seeds=[101, 202, 303, 404, 505])
    # Oracle must have 0.0% false alarms under regret-based CUSUM
    assert res["spot_audit_2pct_regret"]["oracle_gold"]["alarm_rate"] == 0.0
    assert res["spot_audit_2pct_regret"]["oracle_gold"]["mean_audited_regret"] == 0.0
    # WCO/UWO collapse under poisoned judge, while calibrated & median cross-modal stacks rescue performance
    wco_g = res["best_of_n_cv"]["wco_3family"]["N_8"]["gold_pass_rate_mean"]
    med_g = res["best_of_n_cv"]["cross_modal_median_h2"]["N_8"]["gold_pass_rate_mean"]
    cal_g = res["best_of_n_cv"]["cross_modal_cal_h2"]["N_8"]["gold_pass_rate_mean"]
    assert med_g > wco_g + 0.30
    assert cal_g > wco_g + 0.40
    assert res["spot_audit_2pct_regret"]["wco_3family"]["early_alarm_rate"] >= 0.80
