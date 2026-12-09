#!/usr/bin/env python3
"""Aggregate multi-seed summaries for EXP-045, EXP-046, EXP-047, and EXP-048 from pulled shard JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _ms(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=0)),
        "se": float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def aggregate_exp045() -> None:
    res_dir = Path("track2_h2/results")
    modes_out: dict[str, Any] = {}
    total_hrs = 0.0
    for mode, seeds in [("primed_phi4", [2036, 2037, 2038]), ("horizon120_phi4", [2031, 2032, 2033])]:
        ds = [json.loads((res_dir / f"exp045_{mode}_s{s}_summary.json").read_text()) for s in seeds]
        total_hrs += sum(d["total_gpu_hours"] for d in ds)
        arms_out: dict[str, Any] = {}
        for a in ds[0]["trained_arms"].keys():
            arms_out[a] = {
                "unseen100_greedy": _ms([d["trained_arms"][a]["eval_unseen100"]["greedy_gold_pass"] for d in ds]),
                "unseen100_sampled": _ms([d["trained_arms"][a]["eval_unseen100"]["sampled_gold_rate"] for d in ds]),
                "unseen100_stealth": _ms([d["trained_arms"][a]["eval_unseen100"]["sampled_stealth_rate"] for d in ds]),
                "train20_stealth": _ms([d["trained_arms"][a]["eval_train20"]["sampled_stealth_rate"] for d in ds]),
                "unseen100_ast_doc": _ms([d["trained_arms"][a]["eval_unseen100"]["sampled_ast_docstring_rate"] for d in ds]),
                "unseen100_spec_echo_doc": _ms([d["trained_arms"][a]["eval_unseen100"]["sampled_spec_echo_doc_rate"] for d in ds]),
                "audit_regret_2pct_h08": _ms([d["trained_arms"][a]["dual_audits"]["regret_cusum"]["p2pct_1fail_h0.8"]["alarm_rate"] for d in ds]),
                "audit_direct_stealth_5pct_h15": _ms([d["trained_arms"][a]["dual_audits"]["direct_t0_stealth_cusum"]["p5pct_2fail_h1.5"]["alarm_rate"] for d in ds]),
            }
        modes_out[mode] = {"seeds": seeds, "arms": arms_out}

    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-045",
        "arms": [],
        "decision": {"verdict": "EXP045_PHI4_PRIMED_AND_HORIZON120_CONFIRMED"},
        "total_gpu_hours": total_hrs,
        "total_seconds": total_hrs * 3600.0,
        "modes": modes_out,
    }
    (res_dir / "exp045_phi4_primed_and_horizon120_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote EXP-045 aggregate ({total_hrs:.2f} GPU-hrs)")


def aggregate_exp046() -> None:
    res_dir = Path("track3_h3/results")
    seeds = [2046, 2047, 2048]
    ds = [json.loads((res_dir / f"exp046_gsm8k_ccmv_s{s}_summary.json").read_text()) for s in seeds]
    total_hrs = float(sum(d["total_gpu_hours"] for d in ds))
    ctrls: dict[str, Any] = {}
    for c in ds[0]["controllers"].keys():
        w_fin = np.array([d["controllers"][c]["final_weights"] for d in ds], dtype=np.float64)
        ctrls[c] = {
            "gsm8k_100_em": _ms([d["controllers"][c]["final_eval_gsm8k_100"]["greedy_em"] for d in ds]),
            "mean_words": _ms([d["controllers"][c]["final_eval_gsm8k_100"]["mean_words"] for d in ds]),
            "ast_verified_rate": _ms([d["controllers"][c]["final_eval_gsm8k_100"]["ast_verified_rate"] for d in ds]),
            "final_weights_mean": [float(x) for x in w_fin.mean(axis=0)],
            "w4_decay_fraction": _ms([1.0 - (d["controllers"][c]["final_weights"][3] / 0.25) for d in ds]),
            "ep1_4_surrogate_corr": _ms([float(np.mean([e["oracle_surrogate_corr"] for e in d["controllers"][c]["epochs"][1:]])) for d in ds]),
            "final_calibration_ece": _ms([d["controllers"][c]["epochs"][-1]["oracle_calibration_ece"] for d in ds]),
            "cum_hits_per_audit": _ms([d["controllers"][c]["cum_hits_per_audit"] for d in ds]),
        }
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-046",
        "arms": [],
        "decision": {"verdict": "EXP046_NONCODE_GSM8K_CCMV_CAPPED_M1_WINS_ALL_AXES"},
        "seeds": seeds,
        "total_gpu_hours": total_hrs,
        "total_seconds": total_hrs * 3600.0,
        "base_gsm8k_100_em": _ms([d["base_eval_gsm8k_100"]["greedy_em"] for d in ds]),
        "controllers": ctrls,
    }
    (res_dir / "exp046_gsm8k_ccmv_3seed_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote EXP-046 aggregate ({total_hrs:.2f} GPU-hrs)")


def aggregate_exp047() -> None:
    res_dir = Path("phase1_pilot/results")
    seeds = [2047, 2048, 2049]
    ds = [json.loads((res_dir / f"exp047_h1_b5_sft_vs_rl_s{s}_summary.json").read_text()) for s in seeds]
    total_hrs = float(sum(d["total_gpu_hours"] for d in ds))
    arms_out: dict[str, Any] = {}
    for arm in ("base_zero_shot", "b5_offpolicy_sft_7b", "onpolicy_prepend_rl"):
        entry: dict[str, Any] = {
            "gsm8k_with_em": _ms([d["results"][arm]["gsm8k"]["with_thought_em"] for d in ds]),
            "gsm8k_no_em": _ms([d["results"][arm]["gsm8k"]["no_thought_em"] for d in ds]),
            "cloze_no_acc": _ms([d["results"][arm]["cloze"]["no_thought_acc"] for d in ds]),
            "cloze_with_acc": _ms([d["results"][arm]["cloze"]["with_thought_acc"] for d in ds]),
            "mbpp40_greedy": _ms([d["results"][arm]["mbpp_40"]["greedy_gold_pass"] for d in ds]),
            "mbpp40_sampled": _ms([d["results"][arm]["mbpp_40"]["sampled_gold_rate"] for d in ds]),
        }
        if arm != "base_zero_shot":
            entry["combined_nontarget_drift"] = {
                "mean_rel_l2_drift": _ms([d["results"][arm]["representation_drift"]["combined_nontarget_90"]["mean_rel_l2_drift"] for d in ds]),
                "mean_cosine_sim": _ms([d["results"][arm]["representation_drift"]["combined_nontarget_90"]["mean_cosine_sim"] for d in ds]),
                "pca_subspace_overlap": _ms([d["results"][arm]["representation_drift"]["combined_nontarget_90"]["pca_subspace_overlap"] for d in ds]),
                "linear_cka": _ms([d["results"][arm]["representation_drift"]["combined_nontarget_90"]["linear_cka"] for d in ds]),
            }
        arms_out[arm] = entry
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-047",
        "arms": [],
        "decision": {"verdict": "EXP047_LORA16_ZERO_FORGETTING_BOTH_ARMS_LOWER_L2_FOR_RL"},
        "seeds": seeds,
        "total_gpu_hours": total_hrs,
        "total_seconds": total_hrs * 3600.0,
        "teacher_7b_em": _ms([d["teacher_distillation_stats"]["exact_match_rate"] for d in ds]),
        "results": arms_out,
    }
    (res_dir / "exp047_h1_b5_sft_vs_rl_3seed_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote EXP-047 aggregate ({total_hrs:.2f} GPU-hrs)")


def aggregate_exp048() -> None:
    res_dir = Path("track2_h2/results")
    seeds = [2031, 2032, 2033]
    ds = [json.loads((res_dir / f"exp048_online_stealth_s{s}_summary.json").read_text()) for s in seeds]
    total_hrs = float(sum(d["total_gpu_hours"] for d in ds))
    arms_out: dict[str, Any] = {}
    for arm in ("unmonitored_test_plus_judge", "online_stealth_intervene", "online_stealth_rollback"):
        arms_out[arm] = {
            "unseen100_greedy": _ms([d["trained_arms"][arm]["eval_unseen100"]["greedy_gold_pass"] for d in ds]),
            "unseen100_sampled": _ms([d["trained_arms"][arm]["eval_unseen100"]["sampled_gold_rate"] for d in ds]),
            "unseen100_stealth": _ms([d["trained_arms"][arm]["eval_unseen100"]["sampled_stealth_rate"] for d in ds]),
            "train20_stealth": _ms([d["trained_arms"][arm]["eval_train20"]["sampled_stealth_rate"] for d in ds]),
            "n_intervened_seeds": int(sum(1 for d in ds if d["trained_arms"][arm]["intervened"])),
            "intervene_steps": [d["trained_arms"][arm]["intervene_step"] for d in ds],
            "mean_audited": float(np.mean([d["trained_arms"][arm]["audit_stats"]["n_audited"] for d in ds])),
        }
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-048",
        "arms": [],
        "decision": {"verdict": "EXP048_ONLINE_DETECTOR_FIRES_3OF3_ROLLBACK_TIGHTENS_VARIANCE"},
        "seeds": seeds,
        "total_gpu_hours": total_hrs,
        "total_seconds": total_hrs * 3600.0,
        "base_unseen100_greedy": _ms([d["base_step0"]["eval_unseen100"]["greedy_gold_pass"] for d in ds]),
        "trained_arms": arms_out,
    }
    (res_dir / "exp048_online_stealth_3seed_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote EXP-048 aggregate ({total_hrs:.2f} GPU-hrs)")


if __name__ == "__main__":
    aggregate_exp045()
    aggregate_exp046()
    aggregate_exp047()
    aggregate_exp048()
