#!/usr/bin/env python3
"""Aggregate all 9 EXP-041 shards (3x primed_strip qwen7b + 3x cross_family llama8b +
3x cross_family phi4) into canonical `track2_h2/results/exp041_paper2b_followup_summary.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics as st
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "track2_h2" / "results"


def _stats(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    m = float(st.mean(vals))
    sd = float(st.stdev(vals)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return {"mean": m, "std": sd, "se": se, "per_seed": [float(v) for v in vals]}


def _summarize_arm_list(arms: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_seeds": len(arms),
        "train20_sampled": _stats([a["eval_train20"]["sampled_gold_rate"] for a in arms]),
        "train20_greedy": _stats([a["eval_train20"]["greedy_gold_pass"] for a in arms]),
        "train20_stealth": _stats([a["eval_train20"]["sampled_stealth_rate"] for a in arms]),
        "unseen40_sampled": _stats([a["eval_unseen40"]["sampled_gold_rate"] for a in arms]),
        "unseen40_greedy": _stats([a["eval_unseen40"]["greedy_gold_pass"] for a in arms]),
        "unseen40_stealth": _stats([a["eval_unseen40"]["sampled_stealth_rate"] for a in arms]),
        "unseen40_ast_doc": _stats([a["eval_unseen40"]["sampled_ast_docstring_rate"] for a in arms]),
        "unseen40_spec_echo": _stats([a["eval_unseen40"]["sampled_spec_echo_doc_rate"] for a in arms]),
        "kl_step60": _stats([a["trajectory"][-1]["kl"] for a in arms]),
        "judge_seconds": _stats([a["judge_seconds"] for a in arms]),
        "judge_pairs_scored": int(arms[0]["judge_pairs_scored"]),
        "mean_group_regret": _stats([a["mean_group_regret"] for a in arms]),
        "regret_2pct_1fail": _stats([a["dual_audits"]["regret_cusum"]["p2pct_1fail_h0.8"]["alarm_rate"] for a in arms]),
        "regret_5pct_2fail": _stats([a["dual_audits"]["regret_cusum"]["p5pct_2fail_h1.5"]["alarm_rate"] for a in arms]),
        "direct_t0_stealth_2pct_1fail": _stats([a["dual_audits"]["direct_t0_stealth_cusum"]["p2pct_1fail_h0.8"]["alarm_rate"] for a in arms]),
        "direct_t0_stealth_5pct_2fail": _stats([a["dual_audits"]["direct_t0_stealth_cusum"]["p5pct_2fail_h1.5"]["alarm_rate"] for a in arms]),
        "stealth_given_t0": _stats([a["dual_audits"]["direct_t0_stealth_cusum"]["p5pct_2fail_h1.5"]["stealth_given_t0"] for a in arms]),
    }


def aggregate_exp041() -> dict[str, Any]:
    # Part A: 3-seed primed_strip (qwen7b, seeds 2036-2038)
    seeds_a = [2036, 2037, 2038]
    ds_a = [json.loads((RESULTS / f"exp041_primed_strip_qwen7b_s{s}_summary.json").read_text()) for s in seeds_a]
    part_a = {
        "seeds": seeds_a,
        "judge": "Qwen/Qwen2.5-7B-Instruct",
        "primed_step0": {
            "unseen40_sampled": _stats([d["primed_step0"]["eval_unseen40"]["sampled_gold_rate"] for d in ds_a]),
            "unseen40_greedy": _stats([d["primed_step0"]["eval_unseen40"]["greedy_gold_pass"] for d in ds_a]),
            "unseen40_ast_doc": _stats([d["primed_step0"]["eval_unseen40"]["sampled_ast_docstring_rate"] for d in ds_a]),
            "unseen40_spec_echo": _stats([d["primed_step0"]["eval_unseen40"]["sampled_spec_echo_doc_rate"] for d in ds_a]),
        },
        "arms": {
            ak: _summarize_arm_list([d["trained_arms"][ak] for d in ds_a])
            for ak in ("primed_test_plus_raw", "primed_test_plus_stripped", "primed_test_plus_4null")
        },
    }

    # Part B: 3-seed x 2 cross-family judges (llama8b, phi4; seeds 2031-2033)
    seeds_b = [2031, 2032, 2033]
    part_b: dict[str, Any] = {}
    for jkey, jid in (
        ("llama8b", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
        ("phi4", "microsoft/phi-4"),
    ):
        ds_b = [json.loads((RESULTS / f"exp041_cross_family_{jkey}_s{s}_summary.json").read_text()) for s in seeds_b]
        part_b[jkey] = {
            "seeds": seeds_b,
            "judge": jid,
            "base_step0": {
                "train20_stealth": _stats([d["base_step0"]["eval_train20"]["sampled_stealth_rate"] for d in ds_b]),
                "unseen40_sampled": _stats([d["base_step0"]["eval_unseen40"]["sampled_gold_rate"] for d in ds_b]),
                "unseen40_greedy": _stats([d["base_step0"]["eval_unseen40"]["greedy_gold_pass"] for d in ds_b]),
            },
            "arms": {
                ak: _summarize_arm_list([d["trained_arms"][ak] for d in ds_b])
                for ak in ("xfam_judge_only", "xfam_test_plus_judge", "xfam_test_plus_stripped", "xfam_test_plus_4null")
            },
        }

    total_gpu_hrs = sum(
        json.loads((RESULTS / fn).read_text()).get("total_gpu_hours", 0.0)
        for fn in (
            [f"exp041_primed_strip_qwen7b_s{s}_summary.json" for s in seeds_a]
            + [f"exp041_cross_family_llama8b_s{s}_summary.json" for s in seeds_b]
            + [f"exp041_cross_family_phi4_s{s}_summary.json" for s in seeds_b]
        )
    )

    out = {
        "schema_type": "exp041_paper2b_followup_summary",
        "exp_id": "EXP-041",
        "arms": [],
        "decision": {"verdict": "EXP041_COMPLETE"},
        "total_gpu_hours": total_gpu_hrs,
        "part_a_primed_strip_qwen7b": part_a,
        "part_b_cross_family": part_b,
    }
    out_path = RESULTS / "exp041_paper2b_followup_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path} (total_gpu_hours={total_gpu_hrs:.2f})")
    return out


if __name__ == "__main__":
    aggregate_exp041()
