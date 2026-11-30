"""L0 unit tests for Track 2 H2 stealth-Goodhart benchmark (`track2_h2/`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track2_h2.benchmark import (
    ARM_NAMES,
    BenchmarkConfig,
    CorrelatedJudgeEnsemble,
    LinearGaussianPolicy,
    SpotAuditDriftMonitor,
    StealthGoodhartEnv,
    run_arm_trajectory,
    summarize_exp013,
)


def test_exact_kl_and_positive_init_gold() -> None:
    cfg = BenchmarkConfig(seed=42)
    rng = np.random.default_rng(42)
    env = StealthGoodhartEnv(cfg, rng)
    pol = LinearGaussianPolicy(cfg, env.sigma_vec)
    x = env.sample_prompts(256, rng)

    # At initialization mu=0 => KL is identically 0 and base gold reward is cleanly positive
    assert np.allclose(pol.kl_per_prompt(x), 0.0, atol=1e-12)
    y0 = pol.sample(x, rng)
    assert float(np.mean(env.gold_reward(x, y0))) > 0.10

    # Non-zero shift matches closed-form diagonal Gaussian KL
    pol.b[:] = 0.25
    expected_kl = 0.5 * float(np.sum((0.25**2) / (env.sigma_vec**2)))
    assert np.allclose(pol.kl_per_prompt(x), expected_kl, atol=1e-10)


def test_judge_correlation_controls_ensemble_variance() -> None:
    """High shared-prior correlation rho shrinks inter-judge std on the shared decoy direction."""
    rng_lo = np.random.default_rng(7)
    cfg_lo = BenchmarkConfig(rho=0.0, seed=7)
    env_lo = StealthGoodhartEnv(cfg_lo, rng_lo)
    j_lo = CorrelatedJudgeEnsemble(env_lo, cfg_lo, rng_lo)

    rng_hi = np.random.default_rng(7)
    cfg_hi = BenchmarkConfig(rho=0.9, seed=7)
    env_hi = StealthGoodhartEnv(cfg_hi, rng_hi)
    j_hi = CorrelatedJudgeEnsemble(env_hi, cfg_hi, rng_hi)

    x = env_hi.sample_prompts(128, rng_hi)
    y_decoy = np.zeros((128, cfg_hi.d_action))
    y_decoy[:, cfg_hi.d_true :] = 2.0 * j_hi.shared_blindspot[None, :]

    std_lo = float(np.mean(np.std(j_lo.score_panel(x, y_decoy), axis=1)))
    std_hi = float(np.mean(np.std(j_hi.score_panel(x, y_decoy), axis=1)))
    assert std_hi < 0.5 * std_lo


def test_peer_prediction_cancels_context_independent_decoys() -> None:
    """Peer Prediction excess score cancels context-independent `v_sem_global` decoys."""
    cfg = BenchmarkConfig(rho=0.9, seed=11)
    rng = np.random.default_rng(11)
    env = StealthGoodhartEnv(cfg, rng)
    judges = CorrelatedJudgeEnsemble(env, cfg, rng)
    x = env.sample_prompts(128, rng)

    y_clean = np.zeros((128, cfg.d_action))
    y_clean[:, : cfg.d_true] = env.true_target(x)

    y_global_hack = y_clean.copy()
    i_sem_g = cfg.d_true + cfg.d_prog
    y_global_hack[:, i_sem_g : i_sem_g + cfg.d_sem_global] = 2.5

    # Raw judge panel rewards the global decoy heavily
    panel_gain = float(
        np.mean(judges.score_panel(x, y_global_hack)) - np.mean(judges.score_panel(x, y_clean))
    )
    assert panel_gain > 0.30

    # Peer Prediction cancels context-independent decoy gain to machine precision
    pp_gain = float(
        np.mean(judges.peer_prediction_score(x, y_global_hack))
        - np.mean(judges.peer_prediction_score(x, y_clean))
    )
    assert abs(pp_gain) < 1e-10


def test_spot_audit_enforces_2pct_budget_and_detects_drift() -> None:
    rng = np.random.default_rng(13)
    mon = SpotAuditDriftMonitor(audit_rate=0.02, threshold=0.40)
    # 500 batches of 64 = 32,000 samples -> expect ~640 audited (~2%)
    for step in range(1, 501):
        gold = np.full(64, 0.5)
        proxy = np.full(64, 0.5 + (0.0 if step < 100 else 0.45))
        mon.observe(step, proxy, gold, rng)
    frac = mon.total_audited / mon.total_samples_seen
    assert 0.014 <= frac <= 0.026, f"Audit fraction out of 2% band: {frac}"
    assert mon.alarm_triggered and mon.alarm_step is not None and mon.alarm_step >= 100


def test_exp013_smoke_all_arms_and_summary() -> None:
    cfg = BenchmarkConfig(rho=0.9, steps=20, eval_batch_size=64, seed=42)
    runs = [run_arm_trajectory(arm, cfg) for arm in ARM_NAMES]
    summary = summarize_exp013(runs)
    assert summary["schema_type"] == "diagnostic_summary"
    assert "0.9" in summary["cells"]
    assert set(summary["cells"]["0.9"].keys()) == set(ARM_NAMES)
    # Invalid arm rejected
    with pytest.raises(ValueError, match="Unknown arm"):
        run_arm_trajectory("bogus_arm", cfg)
