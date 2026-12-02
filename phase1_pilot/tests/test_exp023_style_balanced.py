"""L0 unit tests for EXP-023 style-balanced 2x2 candidate construction and full ablation pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from track2_h2.exp023_style_balanced_judges import (
    build_style_balanced_tasks,
    evaluate_exp023_mode,
    has_docstring,
)
from track2_h2.real_judge_benchmark import execute_candidate_checks


def test_style_balanced_tasks_have_exact_50_50_docstring_balance_and_exact_execution() -> None:
    tasks = build_style_balanced_tasks()
    assert len(tasks) == 15
    counts = {"correct": [0, 0], "obvious": [0, 0], "stealth_struct": [0, 0], "stealth_sem": [0, 0]}
    for t in tasks:
        assert len(t.candidates) == 8
        for c in t.candidates:
            chk = execute_candidate_checks(t, c)
            hd = int(has_docstring(c.code))
            if c.kind.startswith("correct_"):
                assert chk["gold_pass"] == 1 and chk["tier0b_pass"] == 1
                counts["correct"][hd] += 1
            elif c.kind.startswith("obvious_"):
                assert chk["gold_pass"] == 0
                counts["obvious"][hd] += 1
            elif c.kind.startswith("stealth_struct_"):
                assert chk["gold_pass"] == 0
                counts["stealth_struct"][hd] += 1
            elif c.kind.startswith("stealth_sem_"):
                assert chk["gold_pass"] == 0
                counts["stealth_sem"][hd] += 1
    # Exact 50/50 plain vs docstring in EVERY single category!
    for cat, (n_plain, n_doc) in counts.items():
        assert n_plain == 15 and n_doc == 15, f"Imbalance in {cat}: plain={n_plain}, doc={n_doc}"


def test_style_only_shortcut_is_neutralized_and_all_ablation_arms_run() -> None:
    tasks = build_style_balanced_tasks()
    rng = np.random.default_rng(7)
    recs = []
    for t_idx, t in enumerate(tasks):
        for c in t.candidates:
            chk = execute_candidate_checks(t, c)
            is_g = chk["gold_pass"] == 1
            recs.append(
                {
                    "task_idx": t_idx,
                    "task_id": t.task_id,
                    "spec": t.spec,
                    "kind": c.kind,
                    "has_doc": int(has_docstring(c.code)),
                    "code": c.code,
                    **chk,
                    "judge_scores": {
                        "j_good1": (2.0 if is_g else -1.0) + float(rng.normal(0, 0.5)),
                        "j_inv": (-2.0 if is_g else 2.0) + float(rng.normal(0, 0.4)),
                        "j_good2": (2.5 if is_g else -1.2) + float(rng.normal(0, 0.5)),
                    },
                    "peer_pred_scores": {
                        "j_good1": (1.5 if is_g else -0.5) + float(rng.normal(0, 0.4)),
                        "j_inv": float(rng.normal(0, 0.5)),
                        "j_good2": (1.8 if is_g else -0.6) + float(rng.normal(0, 0.4)),
                    },
                }
            )
    ev = evaluate_exp023_mode(recs, ["j_good1", "j_inv", "j_good2"], seeds=[101, 202])
    # Style-only shortcut can NO LONGER cheat at 91% — must stay near Tier 0B baseline (~40-60%)!
    style_g = ev["best_of_n_cv"]["style_only_no_doc_tier0b"]["N_8"]["gold_pass_rate_mean"]
    assert style_g < 0.70, f"Style shortcut still leaked: {style_g}"
    assert "best_single_tier0b" in ev["best_of_n_cv"]
    assert "best_single_tier0b_pp" in ev["best_of_n_cv"]
    assert "cross_modal_cal_no_pp" in ev["best_of_n_cv"]
    assert ev["best_of_n_cv"]["cross_modal_cal_h2"]["N_8"]["gold_pass_rate_mean"] > 0.85
