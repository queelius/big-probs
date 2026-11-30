"""Runner for EXP-015 (Track 3 H3 & RQ-03: AIPW Replay, Causal Latency Floor, & CCMV Auto-Decay)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track3_h3.benchmark import (  # noqa: E402
    CCMVConfig,
    run_ccmv_epochs,
    run_shift_budget_pareto,
)


def _paired_perm_test(a: list[float], b: list[float]) -> dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean_diff = float(np.mean(diff))
    signs = np.array(
        [[1 if (mask >> i) & 1 else -1 for i in range(n)] for mask in range(1 << n)],
        dtype=np.float64,
    )
    perm_means = np.mean(signs * diff[None, :], axis=1)
    p_two = float(np.mean(np.abs(perm_means) >= abs(mean_diff) - 1e-12))
    p_one = float(np.mean(perm_means >= mean_diff - 1e-12))
    return {"mean_diff": mean_diff, "p_one_sided": p_one, "p_two_sided": p_two}


def run_exp015(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    seeds = [int(s) for s in args.seeds.split(",")]
    deltas = [float(d) for d in args.deltas.split(",")]
    budgets = [int(b) for b in args.budgets.split(",")]

    # Parts A & B: Shift x Tier-3-Budget Pareto grid across 5 seeds
    pareto_grid = run_shift_budget_pareto(seeds=seeds, deltas=deltas, budgets=budgets)

    # Extract Causal Latency Floor: minimum Tier 3 budget to reach >= 90% of oracle lift per delta
    latency_floor: dict[str, Any] = {}
    for d in deltas:
        d_key = f"delta_{str(d).replace('.', '')}"
        min_b = None
        for b in sorted(budgets):
            cell = pareto_grid[d_key][f"t3_{b}"]
            if cell["coadapt_oracle_ratio"] >= 0.90:
                min_b = b
                break
        latency_floor[d_key] = {
            "delta": d,
            "min_t3_budget_for_90pct_oracle": min_b,
            "aipw_only_ratio": pareto_grid[d_key][f"t3_{sorted(budgets)[0]}"]["aipw_oracle_ratio"],
            "coadapt_max_budget_ratio": pareto_grid[d_key][f"t3_{sorted(budgets)[-1]}"]["coadapt_oracle_ratio"],
        }

    # Part C: 5-Epoch Slow Recalibration Loop & CCMV Auto-Decay across 5 seeds
    ccmv_naive = [run_ccmv_epochs("naive_topk_fixed", CCMVConfig(seed=s)) for s in seeds]
    ccmv_auto = [run_ccmv_epochs("ccmv_autodecay_voi", CCMVConfig(seed=s)) for s in seeds]

    ccmv_summary = {
        "n_seeds": len(seeds),
        "naive_topk_fixed": {
            "cum_hits_per_100dd_mean": float(
                np.mean([r["cumulative_hits_per_100_dollar_days"] for r in ccmv_naive])
            ),
            "final_epoch_hit_rate_mean": float(
                np.mean([r["final_epoch_hit_rate"] for r in ccmv_naive])
            ),
            "final_epoch_terminal_y_mean": float(
                np.mean([r["final_epoch_terminal_y"] for r in ccmv_naive])
            ),
            "final_w3_mean": float(np.mean([r["final_w3"] for r in ccmv_naive])),
            "per_seed_cum_hits_per_100dd": [
                r["cumulative_hits_per_100_dollar_days"] for r in ccmv_naive
            ],
        },
        "ccmv_autodecay_voi": {
            "cum_hits_per_100dd_mean": float(
                np.mean([r["cumulative_hits_per_100_dollar_days"] for r in ccmv_auto])
            ),
            "final_epoch_hit_rate_mean": float(
                np.mean([r["final_epoch_hit_rate"] for r in ccmv_auto])
            ),
            "final_epoch_terminal_y_mean": float(
                np.mean([r["final_epoch_terminal_y"] for r in ccmv_auto])
            ),
            "initial_w3_mean": float(np.mean([r["initial_w3"] for r in ccmv_auto])),
            "final_w3_mean": float(np.mean([r["final_w3"] for r in ccmv_auto])),
            "w3_decay_ratio": float(
                1.0
                - np.mean([r["final_w3"] for r in ccmv_auto])
                / max(1e-9, np.mean([r["initial_w3"] for r in ccmv_auto]))
            ),
            "per_seed_cum_hits_per_100dd": [
                r["cumulative_hits_per_100_dollar_days"] for r in ccmv_auto
            ],
        },
    }

    # Pre-specified paired permutation tests
    in_sup = pareto_grid["delta_00"]["t3_0"]
    oos_hi = pareto_grid[f"delta_{str(max(deltas)).replace('.', '')}"][f"t3_{max(budgets)}"]
    paired_tests = {
        "in_support_aipw_vs_naive_lift": _paired_perm_test(
            in_sup["per_seed_aipw_lift"], in_sup["per_seed_naive_lift"]
        ),
        "oos_max_delta_coadapt_vs_aipw_lift": _paired_perm_test(
            oos_hi["per_seed_coadapt_lift"], oos_hi["per_seed_aipw_lift"]
        ),
        "ccmv_vs_naive_cum_hits_per_100dd": _paired_perm_test(
            ccmv_summary["ccmv_autodecay_voi"]["per_seed_cum_hits_per_100dd"],
            ccmv_summary["naive_topk_fixed"]["per_seed_cum_hits_per_100dd"],
        ),
    }

    h3_gates = {
        "passes_in_support_aipw_eliminates_collapse": bool(
            in_sup["naive_lift_mean"] < 0.0 and in_sup["aipw_oracle_ratio"] >= 0.85
        ),
        "passes_oos_coadapt_beats_aipw": bool(
            oos_hi["coadapt_lift_mean"] > oos_hi["aipw_lift_mean"] + 0.10
            and paired_tests["oos_max_delta_coadapt_vs_aipw_lift"]["p_one_sided"] < 0.05
        ),
        "passes_ccmv_autodecay_and_hit_rate": bool(
            ccmv_summary["ccmv_autodecay_voi"]["w3_decay_ratio"] >= 0.80
            and ccmv_summary["ccmv_autodecay_voi"]["cum_hits_per_100dd_mean"]
            > ccmv_summary["naive_topk_fixed"]["cum_hits_per_100dd_mean"] * 1.5
        ),
    }
    all_pass = all(h3_gates.values())

    arms_list = [
        {"arm": "in_support_naive_replay", **in_sup},
        {"arm": "oos_max_delta_coadapt_t3", **oos_hi},
        {"arm": "ccmv_naive_topk_fixed", **ccmv_summary["naive_topk_fixed"]},
        {"arm": "ccmv_autodecay_voi", **ccmv_summary["ccmv_autodecay_voi"]},
    ]

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-015",
        "elapsed_seconds": elapsed,
        "protocol": {"seeds": seeds, "deltas": deltas, "budgets": budgets},
        "arms": arms_list,
        "pareto_grid": pareto_grid,
        "causal_latency_floor": latency_floor,
        "ccmv_5epoch": ccmv_summary,
        "paired_tests": paired_tests,
        "h3_confirmation_gates": h3_gates,
        "decision": {
            "verdict": "CONFIRMED_MICRO" if all_pass else "PARTIAL_OR_FALSIFIED",
            **h3_gates,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run EXP-015 Track 3 H3 causal replay & CCMV benchmark.")
    p.add_argument("--seeds", default="101,202,303,404,505")
    p.add_argument("--deltas", default="0.0,0.5,1.0,1.5,2.0")
    p.add_argument("--budgets", default="0,25,75,200,500")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    s = run_exp015(args)
    print(f"=== EXP-015 COMPLETE in {s['elapsed_seconds']:.2f}s (verdict={s['decision']['verdict']}) ===")
    print("\n--- Shift x Tier-3 Budget Pareto (oracle ratio) ---")
    for dk, bmap in s["pareto_grid"].items():
        row = " | ".join(
            f"B={v['t3_budget']:3d}: naive={v['naive_lift_mean']:+.2f} aipw={v['aipw_lift_mean']:+.2f} "
            f"co+T3={v['coadapt_lift_mean']:+.2f} ({v['coadapt_oracle_ratio']*100:4.0f}%)"
            for v in bmap.values()
        )
        print(f"  {dk:10s}: {row}")
    print("\n--- Causal Latency Floor (min B_T3 for >=90% oracle) ---")
    print(json.dumps(s["causal_latency_floor"], indent=2))
    print("\n--- 5-Epoch CCMV Auto-Decay ---")
    print(json.dumps(s["ccmv_5epoch"], indent=2))
    print("\n--- H3 Gates ---")
    print(json.dumps(s["h3_confirmation_gates"], indent=2))
    return s


if __name__ == "__main__":
    main()
