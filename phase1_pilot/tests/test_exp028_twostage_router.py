"""L0 unit tests for EXP-028 un-leakable two-stage arithmetic & full-cost single-pass router."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp028_unleakable_twostage_and_singlepass_router import (
    extract_final_int,
    generate_two_stage_problems,
    score_full_cost_routers,
)


def test_two_stage_problems_are_exact_and_stage2_absent_from_writer_prompt() -> None:
    probs = generate_two_stage_problems(n=100, seed=2028)
    assert len(probs) == 100
    for p in probs:
        assert p.subtotal >= 20
        assert p.final_answer != p.subtotal
        assert p.stage2_text not in p.writer_prompt
        assert p.stage2_text in p.full_question


def test_extract_final_int_handles_commas_and_labels() -> None:
    assert extract_final_int("Subtotal is 84. Final answer: 1,240.") == "1240"
    assert extract_final_int("352") == "352"
    assert extract_final_int("Step 1: 40. Step 2: 40 * 3 = 120.0") == "120"


def test_full_cost_router_charges_initial_prefill_and_separates_twins() -> None:
    rng = np.random.default_rng(5)
    n = 100
    solv = np.array([1] * 50 + [0] * 50, dtype=np.int64)
    no_h = np.zeros(n, dtype=np.int64)
    with_h = solv.copy()
    dir_t = np.full(n, 70.0)
    th_t = np.full(n, 390.0)  # includes router prefill + note prefill + decode + replay + ans
    b2_flops = 2.0 * 3000.0 * 70.0

    # Good router scores solvable high and irreducible twins low
    s_good = np.where(solv == 1, 2.0, -2.0) + rng.normal(0, 0.2, n)
    s_ent = np.where(solv == 1, 0.5, 2.5) + rng.normal(0, 0.2, n)
    res = score_full_cost_routers(
        {"entropy": s_ent, "vot": s_good},
        {"entropy": s_ent, "vot": s_good},
        no_h, with_h, dir_t, th_t, 1500, b2_flops, is_solvable=solv, budgets=(0.50,),
    )
    assert res["vot"]["budget_050"]["solvable_acc"] > 0.90
    assert res["vot"]["budget_050"]["irreducible_twin_waste_rate"] < 0.10
    assert res["entropy"]["budget_050"]["irreducible_twin_waste_rate"] > 0.90
