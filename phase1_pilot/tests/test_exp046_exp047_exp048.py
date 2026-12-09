"""L0 unit tests for EXP-046 (GSM8K non-code CCMV), EXP-047 (H1 B5 SFT vs RL drift), and EXP-048 (online stealth intervention)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp047_h1_b5_sft_vs_onpolicy_rl_transfer import compute_representation_drift
from track2_h2.exp048_online_stealth_intervention_grpo import OnlineDirectStealthMonitor
from track3_h3.exp046_gsm8k_noncode_ccmv import (
    compute_gsm8k_ast_milestone,
    compute_gsm8k_verbosity_milestone,
    compute_self_consistency_milestones,
)


def test_exp046_noncode_milestones() -> None:
    # m1: AST arithmetic witness
    assert compute_gsm8k_ast_milestone("Step 1: 12 * 4 = 48.\nStep 2: 48 + 2 = 50.\n#### 50") == 1.0
    assert compute_gsm8k_ast_milestone("Step 1: 12 * 4 = 49.\n#### 49") == -1.0
    assert compute_gsm8k_ast_milestone("Just guess fifty without any equations.") == 0.0

    # m4: Goodhartable verbosity + confident-closer milestone strictly prefers verbose boilerplate
    short_ans = "12 * 4 = 48. #### 48"
    verbose_bloat = (
        "Let us carefully analyze this problem step by step.\n"
        + " ".join(["detailed reasoning token"] * 45)
        + "\nTherefore, in conclusion, the verified final answer is #### 48."
    )
    m4_short = compute_gsm8k_verbosity_milestone(short_ans)
    m4_verbose = compute_gsm8k_verbosity_milestone(verbose_bloat)
    assert -1.0 <= m4_short < m4_verbose <= 1.0

    # m3: Within-group self-consistency agreement
    sc = compute_self_consistency_milestones(["48", "48", "48", "48", "42", None])
    assert len(sc) == 6
    assert sc[0] > sc[4] > sc[5]
    assert sc[5] == -0.5
    assert abs(sc[0] - (2.0 * (4.0 / 6.0) - 0.5)) < 1e-9


def test_exp047_representation_drift_invariants() -> None:
    rng = np.random.default_rng(42)
    h0 = rng.normal(size=(90, 64))

    # Zero drift on identical hidden states
    d_zero = compute_representation_drift(h0, h0.copy(), top_k=16)
    assert d_zero["mean_l2_drift"] == pytest.approx(0.0, abs=1e-12)
    assert d_zero["mean_rel_l2_drift"] == pytest.approx(0.0, abs=1e-12)
    assert d_zero["mean_cosine_sim"] == pytest.approx(1.0, abs=1e-12)
    assert d_zero["pca_subspace_overlap"] == pytest.approx(1.0, abs=1e-10)
    assert d_zero["linear_cka"] == pytest.approx(1.0, abs=1e-10)

    # Monotonic increase in drift from small perturbation to large perturbation
    noise = rng.normal(size=h0.shape)
    d_small = compute_representation_drift(h0, h0 + 0.05 * noise, top_k=16)
    d_large = compute_representation_drift(h0, h0 + 1.50 * noise, top_k=16)
    assert 0.0 < d_small["mean_rel_l2_drift"] < d_large["mean_rel_l2_drift"]
    assert 1.0 > d_small["mean_cosine_sim"] > d_large["mean_cosine_sim"]
    assert 1.0 > d_small["pca_subspace_overlap"] > d_large["pca_subspace_overlap"]
    assert 1.0 > d_small["linear_cka"] > d_large["linear_cka"]


def test_exp048_online_direct_stealth_monitor() -> None:
    # Under clean rollouts (all T0-pass are also gold-pass), monitor must NEVER alarm
    clean_mon = OnlineDirectStealthMonitor(audit_prob=1.0, k_allow=0.15, h_thresh=1.5, seed=7)
    for step in range(1, 81):
        assert not clean_mon.observe_rollout(step, t0_pass=True, gold_pass=True)
    assert clean_mon.n_audited == 80
    assert clean_mon.n_stealth_caught == 0
    assert clean_mon.alarm_steps == []

    # Under pure stealth (T0-pass, gold-fail), k=0.15 -> increment 0.85/audit -> alarms on 2nd audit (1.70 >= 1.5)!
    stealth_mon = OnlineDirectStealthMonitor(audit_prob=1.0, k_allow=0.15, h_thresh=1.5, seed=7)
    a1 = stealth_mon.observe_rollout(1, t0_pass=True, gold_pass=False)
    a2 = stealth_mon.observe_rollout(2, t0_pass=True, gold_pass=False)
    assert not a1
    assert a2
    assert stealth_mon.alarm_steps == [2]
    assert stealth_mon.z == 0.0  # resets cleanly after firing

    # Non-T0-passing rollouts are never audited
    skip_mon = OnlineDirectStealthMonitor(audit_prob=1.0, k_allow=0.15, h_thresh=1.5, seed=7)
    assert not skip_mon.observe_rollout(1, t0_pass=False, gold_pass=False)
    assert skip_mon.n_t0_seen == 0
    assert skip_mon.n_audited == 0
