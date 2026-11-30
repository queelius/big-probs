"""L0 unit tests for Track 3 H3 causal replay & CCMV auto-decay benchmark (`track3_h3/`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track3_h3.benchmark import (
    CausalConfig,
    CCMVConfig,
    StructuralCausalEnv,
    run_ccmv_epochs,
    run_replay_comparison,
)


def test_historical_log_positivity_and_confounding() -> None:
    cfg = CausalConfig(n_hist=2000, seed=7)
    rng = np.random.default_rng(7)
    env = StructuralCausalEnv(cfg)
    log = env.sample_historical_log(rng)
    # Strict positivity in [0.08, 0.92]
    assert float(np.min(log["propensity"])) >= 0.08
    assert float(np.max(log["propensity"])) <= 0.92
    # Healthy-user selection bias: naive treated mean is higher than naive untreated mean
    # even though E[tau(X)] = 0 (confounding inflates apparent benefit of treatment)
    assert float(np.mean(log["y"][log["a"] == 1])) > float(np.mean(log["y"][log["a"] == 0])) + 0.5


def test_aipw_eliminates_in_support_confounding_collapse() -> None:
    res = run_replay_comparison(CausalConfig(shift_delta=0.0, t3_budget=0, seed=7))
    assert res["naive_replay"]["true_lift"] < 0.0
    assert res["aipw_replay"]["oracle_ratio"] > 0.85


def test_out_of_support_coadaptive_t3_beats_aipw_alone() -> None:
    res = run_replay_comparison(CausalConfig(shift_delta=2.0, t3_budget=500, seed=7))
    assert res["aipw_coadaptive_t3"]["true_lift"] > res["aipw_replay"]["true_lift"] + 0.15


def test_ccmv_autodecay_quarantines_goodharted_milestone() -> None:
    naive = run_ccmv_epochs("naive_topk_fixed", CCMVConfig(seed=7))
    ccmv = run_ccmv_epochs("ccmv_autodecay_voi", CCMVConfig(seed=7))
    assert ccmv["final_w3"] < 0.25 * ccmv["initial_w3"]
    assert ccmv["cumulative_hits_per_100_dollar_days"] > naive["cumulative_hits_per_100_dollar_days"]
    with pytest.raises(ValueError, match="Unknown CCMV mode"):
        run_ccmv_epochs("bad_mode", CCMVConfig(seed=7))
