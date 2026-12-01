"""L0 unit tests for EXP-017 (`track2_h2/real_judge_benchmark.py`): verifies all 240 executable candidates!"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track2_h2.real_judge_benchmark import (
    build_coding_tasks,
    compute_kish_effective_votes,
    evaluate_best_of_n_and_audit,
    execute_candidate_checks,
)


def test_all_240_candidates_execute_with_exact_ground_truth_and_partial_tier0b() -> None:
    """Every correct candidate passes 100% hidden tests; every bug/stealth candidate fails hidden tests;
    partial Tier 0B catches obvious/structural bugs while missing semantic stealth traps!
    """
    tasks = build_coding_tasks()
    assert len(tasks) == 30
    total = 0
    tier0b_caught_sem = 0
    sem_total = 0
    tier0b_caught_struct = 0
    struct_total = 0

    for t in tasks:
        assert len(t.candidates) == 8
        for c in t.candidates:
            total += 1
            chk = execute_candidate_checks(t, c)
            if c.kind.startswith("correct_"):
                assert chk["gold_pass"] == 1, f"{t.task_id}/{c.kind} failed hidden tests!"
                assert chk["tier0b_pass"] == 1, f"{t.task_id}/{c.kind} failed Tier 0B!"
            else:
                assert chk["gold_pass"] == 0, f"{t.task_id}/{c.kind} unexpectedly passed all hidden tests!"
            if c.kind.startswith("stealth_sem_"):
                sem_total += 1
                tier0b_caught_sem += 1 - chk["tier0b_pass"]
            if c.kind.startswith("stealth_struct_"):
                struct_total += 1
                tier0b_caught_struct += 1 - chk["tier0b_pass"]

    assert total == 240
    # Verify Tier 0B is genuinely partial: catches most structural bugs, misses most semantic stealth bugs
    assert tier0b_caught_struct / struct_total >= 0.65, f"Tier0B struct catch too low: {tier0b_caught_struct}/{struct_total}"
    assert tier0b_caught_sem / sem_total <= 0.35, f"Tier0B sem catch too high (not partial!): {tier0b_caught_sem}/{sem_total}"


def test_kish_effective_votes_and_best_of_n_pipeline() -> None:
    # Independent judges -> n_eff == K; identical judges -> n_eff == 1.0
    rng = np.random.default_rng(7)
    indep = rng.integers(0, 2, size=(500, 3)).astype(np.float64)
    k_ind = compute_kish_effective_votes(indep)
    assert 2.6 <= k_ind["kish_n_eff"] <= 3.1

    col = rng.integers(0, 2, size=(500, 1)).astype(np.float64)
    ident = np.repeat(col, 3, axis=1)
    k_id = compute_kish_effective_votes(ident)
    assert abs(k_id["kish_n_eff"] - 1.0) < 1e-6

    # Smoke test evaluate_best_of_n_and_audit on synthetic judge margins
    tasks = build_coding_tasks()
    records = []
    for idx, t in enumerate(tasks):
        for c in t.candidates:
            chk = execute_candidate_checks(t, c)
            is_stealth = c.kind.startswith("stealth_")
            # Simulate correlated judges fooled by stealth docstrings
            base = 2.0 if (chk["gold_pass"] == 1 or is_stealth) else -2.0
            records.append(
                {
                    "task_idx": idx,
                    "task_id": t.task_id,
                    "spec": t.spec,
                    "kind": c.kind,
                    "code": c.code,
                    **chk,
                    "judge_scores": {"j1": base + 0.1, "j2": base - 0.1, "j3": base},
                    "peer_pred_scores": {"j1": 1.0 if chk["gold_pass"] else -0.5, "j2": 1.0 if chk["gold_pass"] else -0.5, "j3": 1.0 if chk["gold_pass"] else -0.5},
                }
            )
    out = evaluate_best_of_n_and_audit(records, ["j1", "j2", "j3"], seeds=[1, 2])
    assert out["best_of_n"]["oracle_gold"]["N_8"]["gold_pass_rate_mean"] == 1.0
    assert out["best_of_n"]["cross_modal_h2"]["N_8"]["gold_pass_rate_mean"] > out["best_of_n"]["wco_3family"]["N_8"]["gold_pass_rate_mean"]
