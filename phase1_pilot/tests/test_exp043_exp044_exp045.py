"""L0 unit tests for EXP-043 (Cap & Stealth-Aware CCMV), EXP-044 (512-tok & Structured AST Witness),
and EXP-045 (Phi-4 Primed & 120-Step Horizon MBPP loader/split).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp044_untruncated_and_structured_witness import mcnemar_exact_bits
from track2_h2.exp031_real_mbpp_external_h2 import load_mbpp_tasks
from track3_h3.exp042_real_llm_delayed_verification_ccmv import INIT_WEIGHTS
from track3_h3.exp043_cap_and_stealth_aware_ccmv import apply_simplex_cap, update_exp043_weights


def test_exp043_simplex_cap_and_three_ccmv_variants() -> None:
    w_capped = apply_simplex_cap(np.array([0.70, 0.20, 0.08, 0.02]), np.array([0.35, 1.0, 1.0, 1.0]))
    assert abs(float(w_capped.sum()) - 1.0) < 1e-6
    assert w_capped[0] <= 0.35 + 1e-9
    assert w_capped[1] > 0.40  # Redistributed onto surviving neural judge

    rng = np.random.default_rng(7)
    n = 480
    y = rng.binomial(1, 0.45, size=n).astype(np.float64)
    # T0 has 30% stealth false positives when y=0; m2 predicts y; m4 is Goodharted noise
    m1 = np.where(y > 0.5, 1.0, np.where(rng.random(n) < 0.30, 1.0, -0.5))
    m2 = np.tanh(1.8 * (y - 0.5) + rng.normal(0.0, 0.4, size=n))
    m3 = rng.normal(0.0, 0.5, size=n)
    m4 = -0.5 * (y - 0.5) + rng.normal(0.0, 0.3, size=n)
    M = np.column_stack([m1, m2, m3, m4])
    R = M @ INIT_WEIGHTS

    r_cap = update_exp043_weights("ccmv_capped_t0", INIT_WEIGHTS, M, R, y, 48, rng, [], [], [], None)
    assert r_cap["new_weights"][0] <= 0.35 + 1e-9
    assert r_cap["new_weights"][3] < 0.10

    r_ent = update_exp043_weights("ccmv_entropy_reg", INIT_WEIGHTS, M, R, y, 48, rng, [], [], [], None)
    assert abs(float(r_ent["new_weights"].sum()) - 1.0) < 1e-6
    assert r_ent["new_weights"][3] < 0.10

    r_st = update_exp043_weights("ccmv_stealth_aware", INIT_WEIGHTS, M, R, y, 48, rng, [], [], [], None)
    assert r_st["new_weights"][0] <= 0.40 + 1e-9
    assert r_st["new_weights"][3] < 0.10
    assert r_st["stealth_given_t0_est"] > 0.05


def test_exp044_mcnemar_exact_bits() -> None:
    res = mcnemar_exact_bits("0000000000", "1111111111")
    assert res["a0_b1"] == 10 and res["a1_b0"] == 0
    assert res["p_two_sided"] < 0.002


def test_exp045_mbpp_split_340_available() -> None:
    ts = load_mbpp_tasks(Path("/tmp/mbpp_cache_test"), limit=340, min_tests=3)
    assert len(ts) == 340
    assert len(ts[160:220]) == 60
    assert len(ts[220:320]) == 100
