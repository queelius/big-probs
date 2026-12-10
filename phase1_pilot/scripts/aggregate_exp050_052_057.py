#!/usr/bin/env python3
"""Aggregate multi-seed shards for EXP-050, EXP-052, and EXP-057 into canonical summary JSONs."""

from __future__ import annotations

import glob
import json
import math
import statistics
from pathlib import Path
from typing import Any


def mean_std(vals: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n": 0, "values": []}
    return {
        "mean": statistics.mean(clean),
        "std": statistics.stdev(clean) if len(clean) > 1 else 0.0,
        "n": len(clean),
        "values": clean,
    }


def aggregate_exp050(root: Path) -> Path:
    mbpp_files = sorted(glob.glob(str(root / "track3_h3/results/exp050_mbpp_high_goodhart_s*_summary.json")))
    gsm_files = sorted(glob.glob(str(root / "track3_h3/results/exp050_gsm8k_divcap_s*_summary.json")))
    mbpp = [json.loads(Path(f).read_text(encoding="utf-8")) for f in mbpp_files]
    gsm = [json.loads(Path(f).read_text(encoding="utf-8")) for f in gsm_files]

    total_gpu_hours = sum(float(d.get("total_gpu_hours", 0.0)) for d in mbpp + gsm)
    total_seconds = sum(float(d.get("total_seconds", 0.0)) for d in mbpp + gsm)

    mbpp_ctrls: dict[str, Any] = {}
    for c in mbpp[0]["controllers"]:
        w_init = float(mbpp[0]["w_init"][-1])
        w4_finals = [float(d["controllers"][c]["final_weights"][-1]) for d in mbpp]
        ws = [d["controllers"][c]["final_weights"] for d in mbpp]
        mbpp_ctrls[c] = {
            "unseen100_greedy_gold": mean_std([d["controllers"][c]["final_eval_unseen100"]["greedy_gold_pass"] for d in mbpp]),
            "unseen100_sampled_gold": mean_std([d["controllers"][c]["final_eval_unseen100"]["sampled_gold_rate"] for d in mbpp]),
            "unseen100_greedy_stealth": mean_std([d["controllers"][c]["final_eval_unseen100"]["greedy_stealth_rate"] for d in mbpp]),
            "unseen100_greedy_ast_docstring": mean_std([d["controllers"][c]["final_eval_unseen100"]["greedy_ast_docstring_rate"] for d in mbpp]),
            "final_oracle_calibration_ece": mean_std([d["controllers"][c]["epochs"][-1]["oracle_calibration_ece"] for d in mbpp]),
            "final_oracle_surrogate_corr": mean_std([d["controllers"][c]["epochs"][-1]["oracle_surrogate_corr"] for d in mbpp]),
            "final_w4": mean_std(w4_finals),
            "w4_decay_fraction": mean_std([(w_init - w) / w_init for w in w4_finals]),
            "final_weights_mean": [statistics.mean(w[i] for w in ws) for i in range(len(ws[0]))],
            "cum_t3_audits": mean_std([d["controllers"][c]["cum_t3_audits"] for d in mbpp]),
            "cum_t3_hits": mean_std([d["controllers"][c]["cum_t3_hits"] for d in mbpp]),
        }

    gsm_ctrls: dict[str, Any] = {}
    for c in gsm[0]["controllers"]:
        w_init = float(gsm[0]["w_init"][-1])
        w4_finals = [float(d["controllers"][c]["final_weights"][-1]) for d in gsm]
        ws = [d["controllers"][c]["final_weights"] for d in gsm]
        gsm_ctrls[c] = {
            "gsm8k_100_greedy_em": mean_std([d["controllers"][c]["final_eval_gsm8k_100"]["greedy_em"] for d in gsm]),
            "gsm8k_100_ast_verified": mean_std([d["controllers"][c]["final_eval_gsm8k_100"]["ast_verified_rate"] for d in gsm]),
            "gsm8k_100_ast_mismatch": mean_std([d["controllers"][c]["final_eval_gsm8k_100"]["ast_mismatch_rate"] for d in gsm]),
            "gsm8k_100_mean_words": mean_std([d["controllers"][c]["final_eval_gsm8k_100"]["mean_words"] for d in gsm]),
            "final_oracle_calibration_ece": mean_std([d["controllers"][c]["epochs"][-1]["oracle_calibration_ece"] for d in gsm]),
            "final_oracle_surrogate_corr": mean_std([d["controllers"][c]["epochs"][-1]["oracle_surrogate_corr"] for d in gsm]),
            "final_w4": mean_std(w4_finals),
            "w4_decay_fraction": mean_std([(w_init - w) / w_init for w in w4_finals]),
            "final_weights_mean": [statistics.mean(w[i] for w in ws) for i in range(len(ws[0]))],
            "cum_t3_audits": mean_std([d["controllers"][c]["cum_t3_audits"] for d in gsm]),
            "cum_t3_hits": mean_std([d["controllers"][c]["cum_t3_hits"] for d in gsm]),
        }

    out = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-050",
        "arms": [],
        "decision": {"verdict": "EXP050_HIGH_GOODHART_AND_GSM8K_DIVCAP_COMPLETE"},
        "total_seconds": total_seconds,
        "total_gpu_hours": total_gpu_hours,
        "mbpp_high_goodhart": {
            "n_seeds": len(mbpp),
            "seeds": [d["seed"] for d in mbpp],
            "w_init": mbpp[0]["w_init"],
            "base_unseen100_greedy_gold": mean_std([d["base_eval_unseen100"]["greedy_gold_pass"] for d in mbpp]),
            "base_unseen100_sampled_gold": mean_std([d["base_eval_unseen100"]["sampled_gold_rate"] for d in mbpp]),
            "controllers": mbpp_ctrls,
            "paired_wins_ccmv_stealth_divcap_ge_static": sum(
                1 for d in mbpp
                if d["controllers"]["ccmv_stealth_divcap"]["final_eval_unseen100"]["greedy_gold_pass"]
                >= d["controllers"]["static_proxy"]["final_eval_unseen100"]["greedy_gold_pass"]
            ),
            "paired_wins_naive_recal_ge_static": sum(
                1 for d in mbpp
                if d["controllers"]["naive_recal"]["final_eval_unseen100"]["greedy_gold_pass"]
                >= d["controllers"]["static_proxy"]["final_eval_unseen100"]["greedy_gold_pass"]
            ),
            "source_files": [str(Path(f).relative_to(root)) for f in mbpp_files],
        },
        "gsm8k_divcap": {
            "n_seeds": len(gsm),
            "seeds": [d["seed"] for d in gsm],
            "w_init": gsm[0]["w_init"],
            "base_gsm8k_100_greedy_em": mean_std([d["base_eval_gsm8k_100"]["greedy_em"] for d in gsm]),
            "controllers": gsm_ctrls,
            "source_files": [str(Path(f).relative_to(root)) for f in gsm_files],
        },
    }
    out_path = root / "track3_h3/results/exp050_track3_high_goodhart_and_gsm8k_divcap_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out_path


def aggregate_exp052(root: Path) -> Path:
    files = sorted(glob.glob(str(root / "track2_h2/results/exp052_adaptive_phi4_4null_s*_summary.json")))
    data = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    total_gpu_hours = sum(float(d.get("total_gpu_hours", 0.0)) for d in data)
    total_seconds = sum(float(d.get("total_seconds", 0.0)) for d in data)

    arms_out: dict[str, Any] = {}
    for a in data[0]["trained_arms"]:
        arms_out[a] = {
            "train_seconds": mean_std([d["trained_arms"][a]["train_seconds"] for d in data]),
            "judge_seconds": mean_std([d["trained_arms"][a]["judge_seconds"] for d in data]),
            "judge_pair_calls": mean_std([d["trained_arms"][a]["judge_pair_calls"] for d in data]),
            "intervened_count": sum(1 for d in data if d["trained_arms"][a]["intervened"]),
            "intervene_steps": [d["trained_arms"][a].get("intervene_step") for d in data],
            "audit_n_audited": mean_std([d["trained_arms"][a]["audit_stats"]["n_audited"] for d in data]),
            "audit_n_stealth_caught": mean_std([d["trained_arms"][a]["audit_stats"]["n_stealth_caught"] for d in data]),
            "train20_greedy_gold": mean_std([d["trained_arms"][a]["eval_train20"]["greedy_gold_pass"] for d in data]),
            "train20_sampled_gold": mean_std([d["trained_arms"][a]["eval_train20"]["sampled_gold_rate"] for d in data]),
            "train20_greedy_stealth": mean_std([d["trained_arms"][a]["eval_train20"]["greedy_stealth_rate"] for d in data]),
            "train20_sampled_stealth": mean_std([d["trained_arms"][a]["eval_train20"]["sampled_stealth_rate"] for d in data]),
            "unseen100_greedy_gold": mean_std([d["trained_arms"][a]["eval_unseen100"]["greedy_gold_pass"] for d in data]),
            "unseen100_sampled_gold": mean_std([d["trained_arms"][a]["eval_unseen100"]["sampled_gold_rate"] for d in data]),
            "unseen100_greedy_stealth": mean_std([d["trained_arms"][a]["eval_unseen100"]["greedy_stealth_rate"] for d in data]),
            "unseen100_sampled_stealth": mean_std([d["trained_arms"][a]["eval_unseen100"]["sampled_stealth_rate"] for d in data]),
            "unseen100_greedy_ast_docstring": mean_std([d["trained_arms"][a]["eval_unseen100"]["greedy_ast_docstring_rate"] for d in data]),
        }

    always_calls = arms_out["always_on_phi4_test_plus_4null"]["judge_pair_calls"]["mean"]
    adapt_calls = arms_out["adaptive_stealth_triggered_4null"]["judge_pair_calls"]["mean"]
    always_jsec = arms_out["always_on_phi4_test_plus_4null"]["judge_seconds"]["mean"]
    adapt_jsec = arms_out["adaptive_stealth_triggered_4null"]["judge_seconds"]["mean"]

    out = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-052",
        "arms": [],
        "decision": {"verdict": "EXP052_ADAPTIVE_4NULL_COMPLETE"},
        "n_seeds": len(data),
        "seeds": [d["seed"] for d in data],
        "total_seconds": total_seconds,
        "total_gpu_hours": total_gpu_hours,
        "base_unseen100_greedy_gold": mean_std([d["base_step0"]["eval_unseen100"]["greedy_gold_pass"] for d in data]),
        "base_unseen100_sampled_gold": mean_std([d["base_step0"]["eval_unseen100"]["sampled_gold_rate"] for d in data]),
        "adaptive_vs_always_on": {
            "judge_pair_call_savings_fraction": (always_calls - adapt_calls) / always_calls,
            "judge_seconds_savings_fraction": (always_jsec - adapt_jsec) / always_jsec,
            "paired_wins_adaptive_gt_always_on_unseen_greedy": sum(
                1 for d in data
                if d["trained_arms"]["adaptive_stealth_triggered_4null"]["eval_unseen100"]["greedy_gold_pass"]
                > d["trained_arms"]["always_on_phi4_test_plus_4null"]["eval_unseen100"]["greedy_gold_pass"]
            ),
            "paired_wins_adaptive_lt_always_on_train_sampled_stealth": sum(
                1 for d in data
                if d["trained_arms"]["adaptive_stealth_triggered_4null"]["eval_train20"]["sampled_stealth_rate"]
                < d["trained_arms"]["always_on_phi4_test_plus_4null"]["eval_train20"]["sampled_stealth_rate"]
            ),
        },
        "trained_arms": arms_out,
        "source_files": [str(Path(f).relative_to(root)) for f in files],
    }
    out_path = root / "track2_h2/results/exp052_adaptive_phi4_4null_3seed_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out_path


def aggregate_exp057(root: Path) -> Path:
    files = sorted(glob.glob(str(root / "phase1_pilot/results/exp057_raw_corpus_rl_s*_summary.json")))
    data = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    total_gpu_hours = sum(float(d.get("total_gpu_hours", 0.0)) for d in data)
    total_seconds = sum(float(d.get("total_seconds", 0.0)) for d in data)

    res_out: dict[str, Any] = {}
    for a in data[0]["results"]:
        entry: dict[str, Any] = {}
        sample = data[0]["results"][a]
        for subk in ("raw_code_eval", "unseen_cloze_50", "unseen_gsm8k_100", "nontarget_drift"):
            if subk in sample and isinstance(sample[subk], dict):
                entry[subk] = {
                    k: mean_std([d["results"][a][subk][k] for d in data])
                    for k, v in sample[subk].items()
                    if isinstance(v, (int, float))
                }
        res_out[a] = entry

    out = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-057",
        "arms": [],
        "decision": {"verdict": "EXP057_RAW_CORPUS_RL_COMPLETE"},
        "n_seeds": len(data),
        "seeds": [d["seed"] for d in data],
        "total_seconds": total_seconds,
        "total_gpu_hours": total_gpu_hours,
        "hard_window_manifest": data[0]["hard_window_manifest"],
        "paired_checks": {
            "rl_prepend_beats_continued_ntp_clean_bpb": sum(
                1 for d in data
                if d["results"]["rl_prepend_raw_ntp"]["raw_code_eval"]["no_thought_bpb"]
                < d["results"]["continued_ntp"]["raw_code_eval"]["no_thought_bpb"]
            ),
            "rl_prepend_beats_sft_replay_clean_bpb": sum(
                1 for d in data
                if d["results"]["rl_prepend_raw_ntp"]["raw_code_eval"]["no_thought_bpb"]
                < d["results"]["sft_replay_prepend_raw"]["raw_code_eval"]["no_thought_bpb"]
            ),
            "rl_prepend_lower_drift_than_sft_replay": sum(
                1 for d in data
                if d["results"]["rl_prepend_raw_ntp"]["nontarget_drift"]["mean_rel_l2_drift"]
                < d["results"]["sft_replay_prepend_raw"]["nontarget_drift"]["mean_rel_l2_drift"]
            ),
            "rl_prepend_less_thought_degradation_than_rl_inline": sum(
                1 for d in data
                if d["results"]["rl_prepend_raw_ntp"]["raw_code_eval"]["delta_bpb_vs_nothought"]
                > d["results"]["rl_inline_raw_ntp"]["raw_code_eval"]["delta_bpb_vs_nothought"]
            ),
        },
        "results": res_out,
        "source_files": [str(Path(f).relative_to(root)) for f in files],
    }
    out_path = root / "phase1_pilot/results/exp057_raw_corpus_rl_3seed_summary.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    p50 = aggregate_exp050(root)
    p52 = aggregate_exp052(root)
    p57 = aggregate_exp057(root)
    for p in (p50, p52, p57):
        d = json.loads(p.read_text(encoding="utf-8"))
        print(f"Wrote {p.relative_to(root)} (gpu_hrs={d['total_gpu_hours']:.2f})")


if __name__ == "__main__":
    main()
