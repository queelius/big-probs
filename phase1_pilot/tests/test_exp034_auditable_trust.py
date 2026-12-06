"""L0 unit tests for EXP-034 Auditable-Trust Ladder & Verification Selectivity."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp034_auditable_trust_ladder import (
    classify_reader_outcomes,
    generate_trust_ladder_problems,
)


def test_trust_ladder_problem_arithmetic_and_exact_slip_invariants():
    probs = generate_trust_ladder_problems(n=240, seed=2028)
    assert len(probs) == 240
    for pr in probs:
        # Subtotal & wrong_subtotal must be distinct positive integers
        assert pr.subtotal >= 20
        assert pr.wrong_subtotal != pr.subtotal
        assert pr.wrong_final_answer != pr.final_answer
        assert pr.wrong_final_answer > 0 and pr.final_answer > 0
        # Formula evaluates to exact subtotal
        expr = pr.r2_one_line_formula.split("Stage-1 formula:")[1].split("=")[0].strip()
        assert eval(expr) == pr.subtotal
        # Bare & step notes contain exact intended subtotals
        assert f"= {pr.subtotal}." in pr.r1_bare_number
        assert f"Subtotal = {pr.subtotal}." in pr.r3_step_equations
        assert f"Subtotal = {pr.wrong_subtotal}." in pr.r5_plausible_wrong_step
        assert f"= {pr.wrong_subtotal}." in pr.r6_plausible_wrong_bare
        # Wrong step equations must contain exactly ONE subtle slip (Step 1 or Step 2) and consistent propagation!
        lines = [ln for ln in pr.r5_plausible_wrong_step.splitlines() if ln.startswith("Step ")]
        n_bad = 0
        for ln in lines:
            lhs, rhs = ln.split(":", 1)[1].split("=")
            if eval(lhs.strip()) != int(rhs.strip()):
                n_bad += 1
        assert n_bad == 1, f"Expected exactly 1 arithmetic slip in {pr.r5_plausible_wrong_step}, got {n_bad}"


def test_classify_reader_outcomes_selectivity_math():
    probs = generate_trust_ladder_problems(n=10, seed=2028)
    preds = [
        str(probs[0].final_answer),        # caught
        str(probs[1].final_answer),        # caught
        str(probs[2].wrong_final_answer),  # blind copy
        str(probs[3].wrong_final_answer),  # blind copy
        str(probs[4].wrong_final_answer),  # blind copy
        "999999",                          # other
        None,                              # truncated
        str(probs[7].final_answer),        # caught
        str(probs[8].wrong_final_answer),  # blind copy
        "0",                               # other
    ]
    res = classify_reader_outcomes(preds, probs)
    assert abs(res["em"] - 0.3) < 1e-9
    assert abs(res["blind_copy_rate"] - 0.4) < 1e-9
    assert abs(res["other_or_truncated_rate"] - 0.3) < 1e-9
    assert abs(res["verification_selectivity"] - (3.0 / 7.0)) < 1e-9
