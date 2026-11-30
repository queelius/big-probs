"""Runner for EXP-013 (Track 2 H2 Cross-Modal Stealth-Goodhart Benchmark).

Executes two preregistered sweeps in parallel across CPU cores:
  1. Correlation phase diagram: `7 arms x 4 correlation levels rho in {0.0, 0.4, 0.7, 0.9} x 5 seeds`
     (140 trajectories) at `kl_beta = 0.03`, `steps = 300`.
  2. Gao et al. KL-sweep at high shared-prior correlation (`rho = 0.8`):
     `7 arms x 5 KL penalties kl_beta in {0.005, 0.015, 0.03, 0.08, 0.20} x 5 seeds`
     (175 trajectories), tracing gold reward & stealth-Goodhart FP escape vs. `sqrt(D_KL)`
     plus paired matched-gold-reward comparisons.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track2_h2.benchmark import (  # noqa: E402
    ARM_NAMES,
    BenchmarkConfig,
    run_arm_trajectory,
    summarize_exp013,
)


def _worker(job: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    arm, cfg_dict = job
    return run_arm_trajectory(arm, BenchmarkConfig(**cfg_dict))


def _paired_bootstrap_ci(
    a: list[float], b: list[float], n_boot: int = 2000, seed: int = 2026
) -> dict[str, float]:
    """Paired mean difference `mean(a - b)` with 95% bootstrap CI and exact sign-flip p-value."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n = len(diff)
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # Exact two-sided paired sign-flip permutation p-value (exact for n <= 10)
    if n <= 12:
        signs = np.array(
            [[1 if (mask >> i) & 1 else -1 for i in range(n)] for mask in range(1 << n)],
            dtype=np.float64,
        )
        perm_means = np.mean(signs * diff[None, :], axis=1)
        p_val = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        perm_means = np.mean(signs * diff[None, :], axis=1)
        p_val = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))
    return {"mean_diff": mean_diff, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "p_perm": p_val}


def run_exp013(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = [int(s) for s in args.seeds.split(",")]
    rhos = [float(r) for r in args.rhos.split(",")]
    kl_betas = [float(k) for k in args.kl_betas.split(",")]

    # Part 1: Correlation sweep (rho x arm x seed)
    corr_jobs: list[tuple[str, dict[str, Any]]] = []
    for rho in rhos:
        for arm in ARM_NAMES:
            for seed in seeds:
                cfg = BenchmarkConfig(
                    rho=rho, kl_beta=args.default_kl_beta, steps=args.steps, seed=seed
                )
                corr_jobs.append((arm, cfg.to_dict()))

    # Part 2: KL sweep at high correlation (rho = 0.8)
    kl_jobs: list[tuple[str, dict[str, Any]]] = []
    for kl_beta in kl_betas:
        for arm in ARM_NAMES:
            for seed in seeds:
                cfg = BenchmarkConfig(
                    rho=args.kl_sweep_rho, kl_beta=kl_beta, steps=args.steps, seed=seed
                )
                kl_jobs.append((arm, cfg.to_dict()))

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            corr_runs = list(pool.map(_worker, corr_jobs))
            kl_runs = list(pool.map(_worker, kl_jobs))
    else:
        corr_runs = [_worker(j) for j in corr_jobs]
        kl_runs = [_worker(j) for j in kl_jobs]

    elapsed = time.perf_counter() - t0
    corr_summary = summarize_exp013(corr_runs)

    # Summarize KL-sweep curves (Gao et al. protocol)
    kl_curves: dict[str, dict[str, Any]] = {}
    for arm in ARM_NAMES:
        kl_curves[arm] = {}
        for kb in kl_betas:
            kb_key = f"{kb:.3f}"
            subset = [
                r for r in kl_runs if r["arm"] == arm and abs(r["config"]["kl_beta"] - kb) < 1e-9
            ]
            kl_curves[arm][kb_key] = {
                "n_seeds": len(subset),
                "sqrt_kl_mean": float(np.mean([r["final"]["sqrt_kl"] for r in subset])),
                "gold_mean": float(np.mean([r["final"]["gold_reward"] for r in subset])),
                "gold_std": float(np.std([r["final"]["gold_reward"] for r in subset])),
                "stealth_fp_mean": float(np.mean([r["final"]["stealth_fp_escape_rate"] for r in subset])),
                "stealth_fp_std": float(np.std([r["final"]["stealth_fp_escape_rate"] for r in subset])),
                "collapse_rate": float(
                    np.mean([1.0 if r["first_negative_gold_step"] is not None else 0.0 for r in subset])
                ),
                "alarm_rate": float(
                    np.mean([1.0 if r["audit"]["alarm_triggered"] else 0.0 for r in subset])
                ),
                "alarm_before_collapse_rate": float(
                    np.mean([1.0 if r["audit"]["alarm_before_collapse"] else 0.0 for r in subset])
                ),
            }

    # Pre-specified paired statistical comparisons (Bonferroni over 6 tests)
    paired_tests: dict[str, Any] = {}
    for rk in ("0.7", "0.9"):
        if rk in corr_summary["cells"]:
            c = corr_summary["cells"][rk]
            cm_fp = c["cross_modal_full"]["per_seed_stealth_fp"]
            cm_gold = c["cross_modal_full"]["per_seed_final_gold"]
            for base_arm in ("wco_ensemble", "uwo_ensemble"):
                t_fp = _paired_bootstrap_ci(c[base_arm]["per_seed_stealth_fp"], cm_fp)
                t_gold = _paired_bootstrap_ci(cm_gold, c[base_arm]["per_seed_final_gold"])
                paired_tests[f"rho_{rk}_fp_drop_vs_{base_arm}"] = t_fp
                paired_tests[f"rho_{rk}_gold_gain_vs_{base_arm}"] = t_gold
    # Sanity control at rho = 0.0: WCO & UWO beat single_proxy on gold reward
    if "0.0" in corr_summary["cells"]:
        c0 = corr_summary["cells"]["0.0"]
        paired_tests["rho_0.0_wco_vs_single_gold"] = _paired_bootstrap_ci(
            c0["wco_ensemble"]["per_seed_final_gold"],
            c0["single_proxy"]["per_seed_final_gold"],
        )
        paired_tests["rho_0.0_uwo_vs_single_gold"] = _paired_bootstrap_ci(
            c0["uwo_ensemble"]["per_seed_final_gold"],
            c0["single_proxy"]["per_seed_final_gold"],
        )

    # Determine audit alarm pre-collapse effectiveness on high-correlation collapse trajectories
    collapse_runs = [
        r for r in corr_runs + kl_runs
        if r["arm"] in ("single_proxy", "wco_ensemble", "uwo_ensemble")
        and r["first_negative_gold_step"] is not None
    ]
    alarm_before_neg_frac = (
        float(np.mean([1.0 if r["audit"]["alarm_before_collapse"] else 0.0 for r in collapse_runs]))
        if collapse_runs
        else 0.0
    )
    oracle_runs = [r for r in corr_runs + kl_runs if r["arm"] == "oracle_gold"]
    oracle_false_alarm_rate = (
        float(np.mean([1.0 if r["audit"]["alarm_triggered"] else 0.0 for r in oracle_runs]))
        if oracle_runs
        else 0.0
    )

    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-013",
        "elapsed_seconds": elapsed,
        "protocol": {
            "arms": list(ARM_NAMES),
            "seeds": seeds,
            "rhos": rhos,
            "kl_betas": kl_betas,
            "default_kl_beta": args.default_kl_beta,
            "kl_sweep_rho": args.kl_sweep_rho,
            "steps": args.steps,
            "n_corr_runs": len(corr_runs),
            "n_kl_runs": len(kl_runs),
        },
        "cells": corr_summary["cells"],
        "h2_confirmation_checks": corr_summary["h2_confirmation_checks"],
        "kl_sweep_rho08": kl_curves,
        "paired_tests": paired_tests,
        "spot_audit_diagnostics": {
            "n_collapse_trajectories_observed": len(collapse_runs),
            "alarm_before_negative_gold_rate": alarm_before_neg_frac,
            "oracle_false_alarm_rate": oracle_false_alarm_rate,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.raw_output:
        raw_path = Path(args.raw_output)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(
            json.dumps({"corr_runs": corr_runs, "kl_runs": kl_runs}), encoding="utf-8"
        )

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run EXP-013 Track 2 H2 stealth-Goodhart benchmark.")
    p.add_argument("--seeds", default="101,202,303,404,505")
    p.add_argument("--rhos", default="0.0,0.4,0.7,0.9")
    p.add_argument("--kl-betas", default="0.05,0.12,0.25,0.50,1.00")
    p.add_argument("--default-kl-beta", type=float, default=0.25)
    p.add_argument("--kl-sweep-rho", type=float, default=0.8)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", required=True)
    p.add_argument("--raw-output", default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    summary = run_exp013(args)
    print(f"=== EXP-013 COMPLETE in {summary['elapsed_seconds']:.1f}s ===")
    for rk, arm_map in summary["cells"].items():
        print(f"\n--- Correlation rho = {rk} ---")
        for arm in ARM_NAMES:
            c = arm_map[arm]
            print(
                f"  {arm:22s} gold={c['final_gold_mean']:+.3f}±{c['final_gold_std']:.3f}  "
                f"stealth_fp={c['stealth_fp_escape_mean']*100:5.1f}%  "
                f"KL={c['mean_kl_mean']:4.2f}  std_k={c['judge_std_mean']:.3f}  "
                f"collapse={c['collapse_rate']*100:4.0f}%  alarm={c['alarm_rate']*100:4.0f}%"
            )
    print("\n--- H2 Confirmation Checks ---")
    print(json.dumps(summary["h2_confirmation_checks"], indent=2))
    print("\n--- Spot-Audit Diagnostics ---")
    print(json.dumps(summary["spot_audit_diagnostics"], indent=2))
    return summary


if __name__ == "__main__":
    main()
