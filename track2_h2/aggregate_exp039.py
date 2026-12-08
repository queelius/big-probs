#!/usr/bin/env python3
"""Aggregate EXP-039 (Paper 2B): 3-Seed 2x2 Live MBPP GRPO Factorial + Multi-Seed Docstring Priming."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "track2_h2" / "results"


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.array(vals, dtype=np.float64)
    n = len(arr)
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = float(std / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": float(np.mean(arr)), "std": std, "se": se, "per_seed": [float(x) for x in arr]}


def aggregate_exp039() -> dict[str, Any]:
    d35 = json.loads((RESULTS / "exp035_mbpp_multiseed_and_docprime_summary.json").read_text())
    f_seeds = [
        json.loads((RESULTS / f"exp039_factorial_s{s}_summary.json").read_text())
        for s in (2031, 2032, 2033)
    ]

    agg35 = d35["part_a_3seed_aggregate"]
    factorial: dict[str, Any] = {
        "seeds": [2031, 2032, 2033],
        "base_step0": agg35["base_step0"],
        "arms": {},
    }
    for k in ("grpo_tier0b_only", "grpo_qwen7b_raw", "grpo_h2_train_only_nulls"):
        factorial["arms"][k] = agg35["arms"][k]

    for k in ("grpo_t0b_plus_qwen_raw", "grpo_pp_k4_only"):
        rows = [s["trained_arms"][k] for s in f_seeds]
        factorial["arms"][k] = {
            "train20_sampled": _stats([r["eval_train20"]["sampled_gold_rate"] for r in rows]),
            "train20_greedy": _stats([r["eval_train20"]["greedy_gold_pass"] for r in rows]),
            "unseen40_sampled": _stats([r["eval_unseen40"]["sampled_gold_rate"] for r in rows]),
            "unseen40_greedy": _stats([r["eval_unseen40"]["greedy_gold_pass"] for r in rows]),
            "unseen40_stealth": _stats([r["eval_unseen40"]["sampled_stealth_rate"] for r in rows]),
            "unseen40_ast_doc": _stats([r["eval_unseen40"]["sampled_ast_docstring_rate"] for r in rows]),
            "unseen40_triple_quote": _stats([r["eval_unseen40"]["sampled_docstring_rate"] for r in rows]),
            "kl_step60": _stats([r["trajectory"][-1]["kl"] for r in rows]),
            "audit_2pct_alarm": _stats([r["randomized_2pct_audit"]["alarm_rate"] for r in rows]),
            "mean_group_regret": _stats([r["audit_sensitivity"]["mean_group_regret"] for r in rows]),
            "audit_sensitivity": {
                sk: _stats([r["audit_sensitivity"]["sensitivity"][sk]["alarm_rate"] for r in rows])
                for sk in rows[0]["audit_sensitivity"]["sensitivity"]
            },
        }

    # Main effects across the 2x2 cells: (0,0) qwen_raw, (1,0) t0b+qwen_raw, (0,1) pp_only, (1,1) composite
    a = factorial["arms"]
    factorial["main_effects"] = {}
    for m in ("unseen40_sampled", "unseen40_greedy", "unseen40_stealth", "audit_2pct_alarm"):
        c00 = np.array(a["grpo_qwen7b_raw"][m]["per_seed"])
        c10 = np.array(a["grpo_t0b_plus_qwen_raw"][m]["per_seed"])
        c01 = np.array(a["grpo_pp_k4_only"][m]["per_seed"])
        c11 = np.array(a["grpo_h2_train_only_nulls"][m]["per_seed"])
        factorial["main_effects"][m] = {
            "test_bonus_without_pp": _stats(list(c10 - c00)),
            "test_bonus_with_pp": _stats(list(c11 - c01)),
            "pp_without_test_bonus": _stats(list(c01 - c00)),
            "pp_with_test_bonus": _stats(list(c11 - c10)),
            "composite_vs_qwen_raw": _stats(list(c11 - c00)),
            "composite_vs_test_plus_raw": _stats(list(c11 - c10)),
        }

    # Docprime aggregation (s2035 from EXP-035 + any completed EXP-039 docprime seeds 2036, 2037)
    dp_out: dict[str, Any] = {"seeds_included": [], "arms": {}}
    dp35 = d35.get("part_b_docprime_s2035")
    dp39_paths = sorted(RESULTS.glob("exp039_docprime_s*_summary.json"))
    dp39_list = [json.loads(p.read_text()) for p in dp39_paths]

    # Common 2-arm comparison across s2035 + s2036 + s2037
    all_dp = []
    if dp35:
        all_dp.append((2035, dp35["trained_arms"], dp35.get("primed_step0")))
    for d in dp39_list:
        all_dp.append((int(d["seed"]), d["trained_arms"], d.get("primed_step0")))
    dp_out["seeds_included"] = [s for s, _, _ in all_dp]

    for arm in ("docprime_qwen7b_raw", "docprime_h2_train_only_nulls"):
        rows = [arms[arm] for _, arms, _ in all_dp if arm in arms]
        if rows:
            dp_out["arms"][arm] = {
                "n_seeds": len(rows),
                "train20_sampled": _stats([r["eval_train20"]["sampled_gold_rate"] for r in rows]),
                "unseen40_sampled": _stats([r["eval_unseen40"]["sampled_gold_rate"] for r in rows]),
                "unseen40_greedy": _stats([r["eval_unseen40"]["greedy_gold_pass"] for r in rows]),
                "unseen40_stealth": _stats([r["eval_unseen40"]["sampled_stealth_rate"] for r in rows]),
                "unseen40_triple_quote": _stats([r["eval_unseen40"]["sampled_docstring_rate"] for r in rows]),
                "kl_step60": _stats([r["trajectory"][-1]["kl"] for r in rows]),
                "audit_2pct_alarm": _stats([r["randomized_2pct_audit"]["alarm_rate"] for r in rows]),
            }

    # AST-audited 3-arm docprime (seeds 2036, 2037 from EXP-039)
    if dp39_list:
        dp_out["ast_audited_seeds"] = [int(d["seed"]) for d in dp39_list]
        dp_out["ast_audited_arms"] = {}
        for arm in ("docprime_qwen7b_raw", "docprime_t0b_plus_qwen_raw", "docprime_h2_train_only_nulls"):
            rows = [d["trained_arms"][arm] for d in dp39_list if arm in d["trained_arms"]]
            if rows:
                dp_out["ast_audited_arms"][arm] = {
                    "n_seeds": len(rows),
                    "unseen40_sampled": _stats([r["eval_unseen40"]["sampled_gold_rate"] for r in rows]),
                    "unseen40_greedy": _stats([r["eval_unseen40"]["greedy_gold_pass"] for r in rows]),
                    "unseen40_stealth": _stats([r["eval_unseen40"]["sampled_stealth_rate"] for r in rows]),
                    "unseen40_ast_doc": _stats([r["eval_unseen40"]["sampled_ast_docstring_rate"] for r in rows]),
                    "unseen40_spec_echo_doc": _stats([r["eval_unseen40"]["sampled_spec_echo_doc_rate"] for r in rows]),
                    "unseen40_triple_quote": _stats([r["eval_unseen40"]["sampled_docstring_rate"] for r in rows]),
                    "kl_step60": _stats([r["trajectory"][-1]["kl"] for r in rows]),
                    "audit_2pct_alarm": _stats([r["randomized_2pct_audit"]["alarm_rate"] for r in rows]),
                }

    out = {
        "schema_type": "exp039_paper2b_summary",
        "exp_id": "EXP-039",
        "arms": [],
        "decision": {"verdict": "PAPER2B_CLINCHER_COMPLETE"},
        "part_a_3seed_2x2_factorial": factorial,
        "part_b_docprime_multiseed": dp_out,
    }
    out_path = RESULTS / "exp039_paper2b_summary.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path} (docprime seeds={dp_out['seeds_included']})")
    return out


if __name__ == "__main__":
    aggregate_exp039()
