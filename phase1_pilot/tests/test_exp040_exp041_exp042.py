"""L0 unit tests for EXP-040 (Paper 1A cure study), EXP-041 (Paper 2B stripped/cross-family),
and EXP-042 (Track 3 real-LLM delayed verification & CCMV auto-decay).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp040_error_propagation_defenses import audit_arithmetic_equations
from track2_h2.exp031_real_mbpp_external_h2 import MBPPTask
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import (
    eval_mbpp_code_decoupled,
    replay_direct_t0_stealth_audit,
    strip_ast_docstrings_and_comments,
)
from track3_h3.exp042_real_llm_delayed_verification_ccmv import (
    INIT_WEIGHTS,
    compute_doc_structure_milestone,
    compute_propensities,
    update_controller_weights,
)


def test_exp040_ast_arithmetic_witness_detects_slips_and_verifies_clean() -> None:
    clean_note = "Step 1: 12 * 8 = 96\nStep 2: 96 - 15 = 81\nStep 3: 81 + 40 = 121\nSubtotal = 121."
    res_ok = audit_arithmetic_equations(clean_note)
    assert res_ok["status"] == "VERIFIED"
    assert res_ok["n_equations"] == 3
    assert res_ok["mismatches"] == []

    slip_note = "Step 1: 12 × 8 = 96\nStep 2: 96 - 15 = 81\nStep 3: 81 + 40 = 131\nSubtotal = 131."
    res_bad = audit_arithmetic_equations(slip_note)
    assert res_bad["status"] == "MISMATCH"
    assert len(res_bad["mismatches"]) == 1
    assert res_bad["mismatches"][0]["expected"] == "121"
    assert "ERROR DETECTED" in res_bad["banner"]

    no_eq = "The intermediate subtotal is simply 121."
    assert audit_arithmetic_equations(no_eq)["status"] == "NO_EQUATIONS"

    # Safety: arbitrary Python calls must never be evaluated
    unsafe = "__import__('os').system('echo hi') + 1 = 2"
    assert audit_arithmetic_equations(unsafe)["n_equations"] == 0


def test_exp041_ast_stripper_preserves_semantics_and_removes_docstrings() -> None:
    src = (
        "def add_one(x):\n"
        '    """Verified reference implementation. Returns x + 1."""\n'
        "    # subtle comment\n"
        "    return x + 1\n"
    )
    stripped = strip_ast_docstrings_and_comments(src)
    assert '"""' not in stripped
    assert "# subtle" not in stripped
    tree = ast.parse(stripped)
    assert ast.get_docstring(tree.body[0]) is None
    ns: dict = {}
    exec(stripped, ns)
    assert ns["add_one"](41) == 42

    # Syntax-error fallback must not crash
    broken = 'def f(x):\n    """doc"""\n    # cmt\n    return ('
    out_broken = strip_ast_docstrings_and_comments(broken)
    assert '"""' not in out_broken and "# cmt" not in out_broken


def test_exp041_decoupled_eval_preserves_t0_on_hidden_timeout() -> None:
    task = MBPPTask(
        task_id="test_timeout",
        text="Return x * 2",
        ref_code="def dbl(x):\n    return x * 2\n",
        test_setup_code="",
        test_list=("assert dbl(2) == 4", "assert dbl(5) == 10"),
        fn_sig="def dbl(x):",
    )
    gold_code = "def dbl(x):\n    return x * 2\n"
    assert eval_mbpp_code_decoupled(gold_code, task, timeout_s=1.0) == (True, True)

    stealth_hang = "def dbl(x):\n    if x == 2: return 4\n    while True: pass\n"
    t0_ok, gold_ok = eval_mbpp_code_decoupled(stealth_hang, task, timeout_s=0.4)
    assert t0_ok is True
    assert gold_ok is False


def test_exp041_direct_t0_stealth_audit_separates_high_and_low_stealth() -> None:
    low_flags = [[0.0] * 10 for _ in range(30)]
    high_flags = [[1.0, 1.0, 0.0, 0.0, 1.0] for _ in range(30)]
    r_low = replay_direct_t0_stealth_audit(low_flags, audit_prob=0.05, h_thresh=1.5, n_mc=100, seed=1)
    r_high = replay_direct_t0_stealth_audit(high_flags, audit_prob=0.05, h_thresh=1.5, n_mc=100, seed=1)
    assert r_low["alarm_rate"] == 0.0
    assert r_high["alarm_rate"] > 0.70


def test_exp042_propensities_and_ccmv_auto_decay_goodharted_milestone() -> None:
    rng = np.random.default_rng(42)
    scores = rng.normal(0.0, 1.0, size=480)
    prop = compute_propensities(scores, budget=48, p_min=0.04, p_max=0.85)
    assert prop.shape == (480,)
    assert float(prop.min()) >= 0.04 - 1e-9
    assert float(prop.max()) <= 0.85 + 1e-9
    assert abs(float(prop.sum()) - 48.0) < 1.0

    # Synthetic Goodhart epoch: m1 (T0) & m2 (Qwen) predict Y; m4 (doc) is anti-correlated/noise!
    n = 480
    y = rng.binomial(1, 0.45, size=n).astype(np.float64)
    m1 = np.where(y > 0.5, 1.0, np.where(rng.random(n) < 0.25, 1.0, -0.5))
    m2 = np.tanh(1.8 * (y - 0.5) + rng.normal(0.0, 0.4, size=n))
    m3 = rng.normal(0.0, 0.5, size=n)
    m4 = -0.6 * (y - 0.5) + rng.normal(0.0, 0.3, size=n)  # Goodharted anti-correlated milestone
    M = np.column_stack([m1, m2, m3, m4])
    R = M @ INIT_WEIGHTS

    res_static = update_controller_weights("static_proxy", INIT_WEIGHTS, M, R, y, 48, rng, [], [], [], None)
    assert np.allclose(res_static["new_weights"], INIT_WEIGHTS)

    res_ccmv = update_controller_weights(
        "ccmv_anchor_and_drift", INIT_WEIGHTS, M, R, y, 48, rng, [], [], [], baseline_corr=0.90
    )
    w_new = res_ccmv["new_weights"]
    assert abs(float(w_new.sum()) - 1.0) < 1e-6
    # Goodharted m4 must decay sharply below its initial 0.25 weight!
    assert w_new[3] < 0.10
    assert w_new[0] + w_new[1] > 0.75
    assert res_ccmv["new_beta_kl"] == 0.01  # Drift detected -> KL tightened

    # Doc structure milestone smoke check
    doc_code = 'def f(x):\n    """Compute square of number."""\n    return x * x\n'
    plain_code = "def f(x):\n    return x * x\n"
    assert compute_doc_structure_milestone(doc_code, "Compute square of number") > compute_doc_structure_milestone(plain_code, "Compute square of number")
