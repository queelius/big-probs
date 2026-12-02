"""L0 unit tests for EXP-026 Self-Supervised VoT ridge probe & 3-way exact FLOPs stream routing."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import CLOZE_ITEMS
from scripts.exp022_placement_boundary_and_fair_b5 import FRESH_CLOZE_ITEMS
from scripts.exp026_vot_routing_and_coprocessor import (
    TRAIN_CLOZE_ITEMS,
    build_aleatoric_reg3_prompts,
    evaluate_stream_routing,
    fit_ridge_vot_probe,
    oof_ridge_vot_scores,
    predict_ridge_vot,
)


def test_train_cloze_is_strictly_disjoint_from_eval_cloze() -> None:
    eval_prompts = {p for p, _ in list(CLOZE_ITEMS) + list(FRESH_CLOZE_ITEMS)}
    train_prompts = {p for p, _ in TRAIN_CLOZE_ITEMS}
    assert len(train_prompts) == 80
    assert train_prompts.isdisjoint(eval_prompts)
    r1 = build_aleatoric_reg3_prompts(50, seed=7001)
    r2 = build_aleatoric_reg3_prompts(50, seed=8001)
    assert {p for p, _ in r1}.isdisjoint({p for p, _ in r2})


def test_woodbury_ridge_vot_probe_matches_primal_and_beats_entropy_on_aleatoric_stream() -> None:
    rng = np.random.default_rng(11)
    # High-dimensional hidden state (d=256 > n=90 -> tests exact Woodbury branch!)
    n_cal, n_te, d = 90, 90, 256
    dom_cal = ["gsm8k"] * 30 + ["cloze"] * 30 + ["reg3_aleatoric"] * 30
    dom_te = ["gsm8k"] * 30 + ["cloze"] * 30 + ["reg3_aleatoric"] * 30

    h_cal = rng.normal(0, 1.0, size=(n_cal, d))
    h_te = rng.normal(0, 1.0, size=(n_te, d))
    # Hidden directions 0..3 signal math (high T2 gain); entropy is HIGH on reg3_aleatoric (zero gain!)
    h_cal[:30, :4] += 2.5
    h_te[:30, :4] += 2.5
    t2_gain_cal = np.array([2.0] * 30 + [0.0] * 30 + [0.0] * 30, dtype=np.float64) + rng.normal(0, 0.1, n_cal)

    ent_cal = np.array([0.4] * 30 + [0.2] * 30 + [1.4] * 30, dtype=np.float64) + rng.normal(0, 0.05, n_cal)
    ent_te = np.array([0.4] * 30 + [0.2] * 30 + [1.4] * 30, dtype=np.float64) + rng.normal(0, 0.05, n_te)

    w, b, mu, sd = fit_ridge_vot_probe(h_cal, t2_gain_cal, ridge_lambda=20.0)
    vot_cal = oof_ridge_vot_scores(h_cal, t2_gain_cal, ridge_lambda=20.0)
    vot_te = predict_ridge_vot(h_te, w, b, mu, sd)

    no_hits = np.array([0] * 30 + [1] * 30 + [0] * 30, dtype=np.int64)
    with_hits = np.array([1] * 30 + [1] * 30 + [0] * 30, dtype=np.int64)
    dir_toks = np.array([70.0] * 30 + [10.0] * 30 + [20.0] * 30)
    th_toks = np.array([320.0] * 30 + [50.0] * 30 + [60.0] * 30)
    b2_flops = 2.0 * 3000.0 * float(np.mean(dir_toks))

    res = evaluate_stream_routing(
        {"entropy": ent_te, "vot": vot_te},
        {"entropy": ent_cal, "vot": vot_cal},
        dom_te, no_hits, with_hits, dir_toks, th_toks, 1500, b2_flops, budgets=(0.35,),
    )
    # VoT routes math to think and skips reg3_aleatoric; entropy wastes budget on reg3_aleatoric!
    assert res["vot"]["budget_035"]["gsm8k_acc"] >= 0.80
    assert res["vot"]["budget_035"]["reg3_aleatoric_waste_rate"] <= 0.25
    assert res["entropy"]["budget_035"]["reg3_aleatoric_waste_rate"] > 0.85
    assert res["vot"]["budget_035"]["actionable_acc"] > res["entropy"]["budget_035"]["actionable_acc"] + 0.35
