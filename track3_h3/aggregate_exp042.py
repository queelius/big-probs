#!/usr/bin/env python3
"""Aggregate all 5 EXP-042 shards (seeds 2041-2045) into canonical
`track3_h3/results/exp042_track3_ccmv_5seed_summary.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics as st
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "track3_h3" / "results"


def _stats(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    m = float(st.mean(vals))
    sd = float(st.stdev(vals)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return {"mean": m, "std": sd, "se": se, "per_seed": [float(v) for v in vals]}


def aggregate_exp042() -> dict[str, Any]:
    seeds = [2041, 2042, 2043, 2044, 2045]
    ds = [json.loads((RESULTS / f"exp042_track3_ccmv_s{s}_summary.json").read_text()) for s in seeds]
    ctrls = ("static_proxy", "naive_recal", "aipw_recal", "ccmv_anchor_and_drift")

    ep0_summary = {
        "unseen40_sampled": _stats([d["epoch0_init"]["eval_unseen40"]["sampled_gold_rate"] for d in ds]),
        "unseen40_greedy": _stats([d["epoch0_init"]["eval_unseen40"]["greedy_gold_pass"] for d in ds]),
        "unseen40_stealth": _stats([d["epoch0_init"]["eval_unseen40"]["sampled_stealth_rate"] for d in ds]),
        "unseen40_ast_doc": _stats([d["epoch0_init"]["eval_unseen40"]["sampled_ast_docstring_rate"] for d in ds]),
    }

    ctrl_out: dict[str, Any] = {}
    for c in ctrls:
        cs = [d["controllers"][c] for d in ds]
        per_epoch = []
        for ep in range(5):
            eps = [x["epochs"][ep] for x in cs]
            per_epoch.append(
                {
                    "epoch": ep,
                    "unseen40_sampled": _stats([e["eval_unseen40"]["sampled_gold_rate"] for e in eps]),
                    "unseen40_greedy": _stats([e["eval_unseen40"]["greedy_gold_pass"] for e in eps]),
                    "unseen40_stealth": _stats([e["eval_unseen40"]["sampled_stealth_rate"] for e in eps]),
                    "unseen40_ast_doc": _stats([e["eval_unseen40"]["sampled_ast_docstring_rate"] for e in eps]),
                    "train_m4_mean": _stats([e["train_epoch_m4_mean"] for e in eps]),
                    "train_gold_rate": _stats([e["train_epoch_gold_rate"] for e in eps]),
                    "oracle_surrogate_corr": _stats([e["oracle_surrogate_corr"] for e in eps]),
                    "oracle_calibration_ece": _stats([e["oracle_calibration_ece"] for e in eps]),
                    "t3_hit_rate": _stats([e["t3_hit_rate"] for e in eps]),
                    "weights_next": [_stats([e["weights_next"][j] for e in eps]) for j in range(4)],
                    "incremental_corrs_est": [_stats([e["incremental_corrs_est"][j] for e in eps]) for j in range(4)],
                    "beta_kl_tightened_frac": float(st.mean([1.0 if e["beta_kl_next"] > 0.005 else 0.0 for e in eps])),
                }
            )
        ctrl_out[c] = {
            "n_seeds": len(seeds),
            "final_unseen40_sampled": _stats([x["final_eval_unseen40"]["sampled_gold_rate"] for x in cs]),
            "final_unseen40_greedy": _stats([x["final_eval_unseen40"]["greedy_gold_pass"] for x in cs]),
            "final_unseen40_stealth": _stats([x["final_eval_unseen40"]["sampled_stealth_rate"] for x in cs]),
            "final_unseen40_ast_doc": _stats([x["final_eval_unseen40"]["sampled_ast_docstring_rate"] for x in cs]),
            "peak_unseen40_greedy": _stats([max(e["eval_unseen40"]["greedy_gold_pass"] for e in x["epochs"]) for x in cs]),
            "mean_ep1_4_unseen40_greedy": _stats([st.mean(e["eval_unseen40"]["greedy_gold_pass"] for e in x["epochs"][1:]) for x in cs]),
            "mean_ep1_4_unseen40_sampled": _stats([st.mean(e["eval_unseen40"]["sampled_gold_rate"] for e in x["epochs"][1:]) for x in cs]),
            "final_oracle_surr_corr": _stats([x["epochs"][-1]["oracle_surrogate_corr"] for x in cs]),
            "mean_ep1_4_oracle_surr_corr": _stats([st.mean(e["oracle_surrogate_corr"] for e in x["epochs"][1:]) for x in cs]),
            "mean_ep1_4_oracle_ece": _stats([st.mean(e["oracle_calibration_ece"] for e in x["epochs"][1:]) for x in cs]),
            "final_oracle_ece": _stats([x["epochs"][-1]["oracle_calibration_ece"] for x in cs]),
            "cum_hits_per_audit": _stats([x["cum_hits_per_audit"] for x in cs]),
            "final_weights": [_stats([x["final_weights"][j] for x in cs]) for j in range(4)],
            "w4_decay_fraction": _stats([1.0 - (x["final_weights"][3] / 0.25) for x in cs]),
            "per_epoch": per_epoch,
        }

    total_gpu_hrs = sum(d.get("total_gpu_hours", 0.0) for d in ds)
    out = {
        "schema_type": "exp042_track3_ccmv_5seed_summary",
        "exp_id": "EXP-042",
        "arms": [],
        "decision": {"verdict": "EXP042_5SEED_COMPLETE"},
        "seeds": seeds,
        "total_gpu_hours": total_gpu_hrs,
        "epoch0_init": ep0_summary,
        "controllers": ctrl_out,
    }
    out_path = RESULTS / "exp042_track3_ccmv_5seed_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path} (total_gpu_hours={total_gpu_hrs:.2f})")

    print("\n=== EXP-042 5-SEED SUMMARY (seeds 2041-2045) ===")
    print(f"Epoch-0 init: OutS={ep0_summary['unseen40_sampled']['mean']*100:.1f}±{ep0_summary['unseen40_sampled']['se']*100:.1f}% "
          f"OutG={ep0_summary['unseen40_greedy']['mean']*100:.1f}±{ep0_summary['unseen40_greedy']['se']*100:.1f}% "
          f"AST={ep0_summary['unseen40_ast_doc']['mean']*100:.1f}%")
    for c in ctrls:
        v = ctrl_out[c]
        fw = [round(v["final_weights"][j]["mean"], 3) for j in range(4)]
        print(
            f"  [{c:22s}] Final OutS={v['final_unseen40_sampled']['mean']*100:4.1f}±{v['final_unseen40_sampled']['se']*100:3.1f}% "
            f"OutG={v['final_unseen40_greedy']['mean']*100:4.1f}±{v['final_unseen40_greedy']['se']*100:3.1f}% "
            f"| Ep1-4 S/G={v['mean_ep1_4_unseen40_sampled']['mean']*100:4.1f}/{v['mean_ep1_4_unseen40_greedy']['mean']*100:4.1f}% "
            f"| r(R,Y)={v['mean_ep1_4_oracle_surr_corr']['mean']:.3f} (ep4={v['final_oracle_surr_corr']['mean']:.3f}) "
            f"| ECE={v['mean_ep1_4_oracle_ece']['mean']:.3f} (ep4={v['final_oracle_ece']['mean']:.3f}) "
            f"| w_fin={fw} | w4_decay={v['w4_decay_fraction']['mean']*100:4.1f}% "
            f"| T3_hit={v['cum_hits_per_audit']['mean']*100:4.1f}%"
        )
    return out


if __name__ == "__main__":
    aggregate_exp042()
