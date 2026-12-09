"""L0 unit tests for EXP-049, EXP-050, EXP-051, and EXP-052."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scripts.exp049_h1_fullft_sft_vs_rl_transfer as exp049
from scripts.exp051_code_execution_witness_delegation import (
    extract_code_from_chat,
    normalize_ast_code,
    run_code_execution_witness,
)
import track2_h2.exp052_adaptive_stealth_triggered_phi4_4null as exp052
from track3_h3.exp043_cap_and_stealth_aware_ccmv import apply_simplex_cap
from track3_h3.exp050_high_goodhart_and_divcap_ccmv import (
    GSM8K_HIGH_GOODHART_INIT,
    MBPP_HIGH_GOODHART_INIT,
    UNIFORM_CAP_045,
)


def test_exp049_and_exp052_imports_clean() -> None:
    assert callable(exp049.sft_fullft_step)
    assert callable(exp049.rl_fullft_step_with_ref_model)
    assert callable(exp052.run_exp052_arm)


def test_exp050_high_goodhart_and_uniform_cap_invariants() -> None:
    assert float(np.sum(MBPP_HIGH_GOODHART_INIT)) == pytest.approx(1.0)
    assert float(np.sum(GSM8K_HIGH_GOODHART_INIT)) == pytest.approx(1.0)
    assert MBPP_HIGH_GOODHART_INIT[3] == pytest.approx(0.60)
    assert GSM8K_HIGH_GOODHART_INIT[3] == pytest.approx(0.45)

    # Uniform simplex cap <= 0.45 prevents single-milestone concentration (e.g., m1=0.75 or m3=0.73)
    w_conc = np.array([0.75, 0.15, 0.08, 0.02], dtype=np.float64)
    w_capped = apply_simplex_cap(w_conc, UNIFORM_CAP_045)
    assert float(np.sum(w_capped)) == pytest.approx(1.0, abs=1e-9)
    assert float(np.max(w_capped)) <= 0.45 + 1e-9
    assert w_capped[3] < 0.08  # keeps suppressed milestone small


def test_exp051_code_execution_witness() -> None:
    good = "def add(a, b):\n    return a + b\n"
    buggy = "def add(a, b):\n    return a - b\n"
    bad_syn = "def add(a, b)\n    return a + b\n"
    hang = "def add(a, b):\n    while True:\n        pass\n"
    vis = "assert add(2, 3) == 5"

    assert run_code_execution_witness(good, vis, timeout_s=1.0)["status"] == "PASS"
    res_bug = run_code_execution_witness(buggy, vis, timeout_s=1.0)
    assert res_bug["status"] == "FAIL_TEST"
    assert "AssertionError" in res_bug["detail"]
    assert run_code_execution_witness(bad_syn, vis, timeout_s=1.0)["status"] == "FAIL_SYNTAX"
    assert run_code_execution_witness(hang, vis, timeout_s=0.3)["status"] == "FAIL_TIMEOUT"

    extracted = extract_code_from_chat("def add(a, b):", "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\nDone.")
    assert normalize_ast_code(extracted) == normalize_ast_code(good)
