#!/usr/bin/env python3
"""Aggregate 5-seed EXP-043 (Track 3 Cap & Stealth-Aware CCMV) paired against EXP-042 (seeds 2041-2045)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SEEDS = [2041, 2042, 2043, 2044, 2045]
EXP043_CTRLS = ["ccmv_capped_t0", "ccmv_entropy_reg", "ccmv_stealth_aware"]


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=0)),
        "se": float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def main() -> None:
    res_dir = Path("track3_h3/results")
    s42 = {s: json.loads((res_dir / f"exp042_track3_ccmv_s{s}_summary.json").read_text()) for s in SEEDS}
    s43 = {s: json.loads((res_dir / f"exp043_track3_cap_ccmv_s{s}_summary.json").read_text()) for s in SEEDS}

    ctrl_summary: dict[str, Any] = {}
    for ctrl in EXP043_CTRLS:
        grds = [s43[s]["controllers"][ctrl]["final_eval_unseen40"]["greedy_gold_pass"] for s in SEEDS]
        samps = [s43[s]["controllers"][ctrl]["final_eval_unseen40"]["sampled_gold_rate"] for s in SEEDS]
        u_st = [s43[s]["controllers"][ctrl]["final_eval_unseen40"]["sampled_stealth_rate"] for s in SEEDS]
        tr_st = [s43[s]["controllers"][ctrl]["final_eval_train20"]["sampled_stealth_rate"] for s in SEEDS]
        w_fin = np.array([s43[s]["controllers"][ctrl]["final_weights"] for s in SEEDS], dtype=np.float64)
        w4_decay = [1.0 - (s43[s]["controllers"][ctrl]["final_weights"][3] / 0.25) for s in SEEDS]
        r14 = [
            float(np.mean([e["oracle_surrogate_corr"] for e in s43[s]["controllers"][ctrl]["epochs"][1:]]))
            for s in SEEDS
        ]
        ece_fin = [s43[s]["controllers"][ctrl]["epochs"][-1]["oracle_calibration_ece"] for s in SEEDS]
        m4_ep4 = [s43[s]["controllers"][ctrl]["epochs"][-1]["train_epoch_m4_mean"] for s in SEEDS]
        aud_hits = [s43[s]["controllers"][ctrl]["cum_hits_per_audit"] for s in SEEDS]

        # Paired differences vs EXP-042 static_proxy and EXP-042 ccmv_anchor_and_drift on identical seeds
        dg_static = [
            s43[s]["controllers"][ctrl]["final_eval_unseen40"]["greedy_gold_pass"]
            - s42[s]["controllers"]["static_proxy"]["final_eval_unseen40"]["greedy_gold_pass"]
            for s in SEEDS
        ]
        ds_static = [
            s43[s]["controllers"][ctrl]["final_eval_unseen40"]["sampled_gold_rate"]
            - s42[s]["controllers"]["static_proxy"]["final_eval_unseen40"]["sampled_gold_rate"]
            for s in SEEDS
        ]
        dg_ccmv42 = [
            s43[s]["controllers"][ctrl]["final_eval_unseen40"]["greedy_gold_pass"]
            - s42[s]["controllers"]["ccmv_anchor_and_drift"]["final_eval_unseen40"]["greedy_gold_pass"]
            for s in SEEDS
        ]
        ds_ccmv42 = [
            s43[s]["controllers"][ctrl]["final_eval_unseen40"]["sampled_gold_rate"]
            - s42[s]["controllers"]["ccmv_anchor_and_drift"]["final_eval_unseen40"]["sampled_gold_rate"]
            for s in SEEDS
        ]

        ctrl_summary[ctrl] = {
            "unseen40_greedy": _mean_sd(grds),
            "unseen40_sampled": _mean_sd(samps),
            "unseen40_stealth": _mean_sd(u_st),
            "train20_stealth": _mean_sd(tr_st),
            "final_weights_mean": [float(x) for x in w_fin.mean(axis=0)],
            "final_weights_sd": [float(x) for x in w_fin.std(axis=0, ddof=0)],
            "w4_decay_fraction": _mean_sd(w4_decay),
            "ep1_4_surrogate_corr": _mean_sd(r14),
            "final_calibration_ece": _mean_sd(ece_fin),
            "ep4_train_m4_mean": _mean_sd(m4_ep4),
            "cum_hits_per_audit": _mean_sd(aud_hits),
            "per_seed_unseen40_greedy": {str(s): grds[i] for i, s in enumerate(SEEDS)},
            "per_seed_unseen40_sampled": {str(s): samps[i] for i, s in enumerate(SEEDS)},
            "paired_vs_exp042_static_proxy": {
                "delta_greedy": _mean_sd(dg_static),
                "wins_greedy": int(sum(x > 0 for x in dg_static)),
                "ties_greedy": int(sum(abs(x) < 1e-12 for x in dg_static)),
                "delta_sampled": _mean_sd(ds_static),
                "wins_sampled": int(sum(x > 0 for x in ds_static)),
            },
            "paired_vs_exp042_ccmv_unconstrained": {
                "delta_greedy": _mean_sd(dg_ccmv42),
                "wins_greedy": int(sum(x > 0 for x in dg_ccmv42)),
                "delta_sampled": _mean_sd(ds_ccmv42),
                "wins_sampled": int(sum(x > 0 for x in ds_ccmv42)),
            },
        }

    # Include EXP-042 reference means for direct side-by-side lookup
    exp042_ref = {}
    for ref_c in ("static_proxy", "naive_recal", "aipw_recal", "ccmv_anchor_and_drift"):
        exp042_ref[ref_c] = {
            "unseen40_greedy": _mean_sd([s42[s]["controllers"][ref_c]["final_eval_unseen40"]["greedy_gold_pass"] for s in SEEDS]),
            "unseen40_sampled": _mean_sd([s42[s]["controllers"][ref_c]["final_eval_unseen40"]["sampled_gold_rate"] for s in SEEDS]),
            "unseen40_stealth": _mean_sd([s42[s]["controllers"][ref_c]["final_eval_unseen40"]["sampled_stealth_rate"] for s in SEEDS]),
            "final_weights_mean": [float(x) for x in np.mean([s42[s]["controllers"][ref_c]["final_weights"] for s in SEEDS], axis=0)],
            "ep1_4_surrogate_corr": _mean_sd([float(np.mean([e["oracle_surrogate_corr"] for e in s42[s]["controllers"][ref_c]["epochs"][1:]])) for s in SEEDS]),
            "final_calibration_ece": _mean_sd([s42[s]["controllers"][ref_c]["epochs"][-1]["oracle_calibration_ece"] for s in SEEDS]),
            "ep4_train_m4_mean": _mean_sd([s42[s]["controllers"][ref_c]["epochs"][-1]["train_epoch_m4_mean"] for s in SEEDS]),
        }

    total_gpu_hrs = float(sum(s43[s]["total_gpu_hours"] for s in SEEDS))
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-043",
        "arms": [],
        "decision": {
            "verdict": "PARTIAL_RECOVERY_STEALTH_AWARE_TIES_STATIC_BEST_ECE_AND_LOWEST_STEALTH",
            "h43a_strict_beat_static_4of5": False,
            "stealth_aware_vs_unconstrained_ccmv_wins_sampled": ctrl_summary["ccmv_stealth_aware"]["paired_vs_exp042_ccmv_unconstrained"]["wins_sampled"],
        },
        "seeds": SEEDS,
        "total_gpu_hours": total_gpu_hrs,
        "total_seconds": total_gpu_hrs * 3600.0,
        "controllers": ctrl_summary,
        "exp042_paired_reference": exp042_ref,
    }
    out_path = res_dir / "exp043_track3_cap_ccmv_5seed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({total_gpu_hrs:.2f} GPU-hrs across {len(SEEDS)} seeds)")
    for k, v in exp042_ref.items():
        print(f"  [EXP-042 {k:22s}] grd={v['unseen40_greedy']['mean']*100:5.1f}% samp={v['unseen40_sampled']['mean']*100:5.1f}% ECE={v['final_calibration_ece']['mean']:.3f} ep4_m4={v['ep4_train_m4_mean']['mean']:+.3f}")
    for k, v in ctrl_summary.items():
        print(f"  [EXP-043 {k:22s}] grd={v['unseen40_greedy']['mean']*100:5.1f}% samp={v['unseen40_sampled']['mean']*100:5.1f}% ECE={v['final_calibration_ece']['mean']:.3f} ep4_m4={v['ep4_train_m4_mean']['mean']:+.3f}")


if __name__ == "__main__":
    main()
