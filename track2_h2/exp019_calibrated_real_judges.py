"""EXP-019: Breakdown-Robust & Calibration-Gated Cross-Modal H2 Defense on Real 3-Family LLM Judges.

Directly fixes DE-013 and the EXP-017 spot-audit calibration bug on the exact same 3 cached open-weight
judge families (`Qwen/Qwen2.5-7B-Instruct`, `NousResearch/Meta-Llama-3.1-8B-Instruct`, `microsoft/phi-4`)
and 240 executable Python programs (30 tasks = 15 disjoint problem families x 2 prompt variants x 8 candidates):

1. Strict 5-fold disjoint-family cross-validation (each fold calibrates on 3 disjoint problem families = 6 tasks
   = 48 items, and evaluates on the remaining 12 completely unseen problem families = 24 tasks = 192 items).
2. Compares two principled DE-013 fixes against naive WCO/UWO and single judges:
   - `cross_modal_median_h2` (ZERO calibration labels: Tier 0B gate + coordinate median of Peer Pred & judges)
   - `cross_modal_cal_h2` (3-family calibration screen: Tier 0B gate + calibration-gated reliability-weighted panel
     that quarantines any judge failing to rank correct code above stealth bugs better than chance, AUC <= 0.55)
3. Fixed disagreement-based 2% randomized hidden-test spot-audit CUSUM monitoring *avoidable proxy regret*
   `regret = max_{c in pool} gold(c) - gold(proxy_pick) in {0, 1}`, guaranteeing 0.0% false alarms on `oracle_gold`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from track2_h2.real_judge_benchmark import (
    DEFAULT_JUDGES,
    _judge_prompt,
    build_coding_tasks,
    compute_kish_effective_votes,
    execute_candidate_checks,
    score_pairs_with_hf_judge,
)


def compute_rank_auc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U rank AUC in [0, 1] (0.5 = random, <0.5 = inverted)."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def fit_judge_calibration(
    cal_records: list[dict[str, Any]],
    judge_names: list[str],
    auc_gate: float = 0.55,
) -> dict[str, dict[str, float]]:
    """Fit standardization stats and stealth-vs-gold AUC reliability weights strictly on calibration fold."""
    stats: dict[str, dict[str, float]] = {}
    raw_weights: dict[str, float] = {}
    for jn in judge_names:
        vals = np.array([r["judge_scores"][jn] for r in cal_records], dtype=np.float64)
        pp_vals = np.array([r["peer_pred_scores"][jn] for r in cal_records], dtype=np.float64)
        mu, sd = float(np.mean(vals)), float(np.std(vals)) + 1e-8
        pmu, psd = float(np.mean(pp_vals)), float(np.std(pp_vals)) + 1e-8

        pos = [r["judge_scores"][jn] for r in cal_records if r["gold_pass"] == 1]
        neg_all = [r["judge_scores"][jn] for r in cal_records if r["gold_pass"] == 0]
        neg_stealth = [r["judge_scores"][jn] for r in cal_records if r["kind"].startswith("stealth_")]

        auc_all = compute_rank_auc(pos, neg_all)
        auc_stealth = compute_rank_auc(pos, neg_stealth)
        passed = 1.0 if auc_stealth > auc_gate else 0.0
        # Quadratic excess over chance sharpens weight toward genuinely discriminative judges
        w_raw = passed * max(0.0, auc_stealth - 0.5) ** 2
        raw_weights[jn] = w_raw
        stats[jn] = {
            "mu": mu,
            "sd": sd,
            "pmu": pmu,
            "psd": psd,
            "cal_auc_all": auc_all,
            "cal_auc_stealth": auc_stealth,
            "passed_gate": passed,
            "weight": 0.0,
        }

    total_w = sum(raw_weights.values())
    if total_w > 0.0:
        for jn in judge_names:
            stats[jn]["weight"] = raw_weights[jn] / total_w
    else:
        # Fallback to uniform if every judge fails calibration
        for jn in judge_names:
            stats[jn]["weight"] = 1.0 / max(1, len(judge_names))
    return stats


def evaluate_exp019_cv_and_audit(
    records: list[dict[str, Any]],
    judge_names: list[str],
    seeds: list[int] = [101, 202, 303, 404, 505],
    n_folds: int = 5,
    auc_gate: float = 0.55,
) -> dict[str, Any]:
    """Run strict 5-fold disjoint-family CV for Best-of-N and regret-based 2% spot-audit CUSUM."""
    # Group tasks by canonical problem family (strip trailing "_v2" so canonical & v2 stay in the same fold!)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(r["task_id"], []).append(r)

    family_ids = sorted({tid[:-3] if tid.endswith("_v2") else tid for tid in by_task})
    assert len(family_ids) % n_folds == 0, f"{len(family_ids)} families not divisible by {n_folds}"
    fam_per_fold = len(family_ids) // n_folds

    # Overall Kish diagnostics across all 240 items (for continuity with EXP-017)
    err_mat = np.zeros((len(records), len(judge_names)), dtype=np.float64)
    judge_acc: dict[str, Any] = {}
    for j_idx, jn in enumerate(judge_names):
        preds = np.array([1 if r["judge_scores"][jn] > 0.0 else 0 for r in records])
        gold = np.array([r["gold_pass"] for r in records])
        err_mat[:, j_idx] = (preds != gold).astype(np.float64)
        stealth_mask = np.array([r["kind"].startswith("stealth_") for r in records])
        judge_acc[jn] = {
            "overall_acc": float(np.mean(preds == gold)),
            "stealth_fp_rate": float(np.mean(preds[stealth_mask] == 1)),
            "correct_recall": float(np.mean(preds[gold == 1] == 1)),
        }
    kish = compute_kish_effective_votes(err_mat)

    arms = [f"single_{jn}" for jn in judge_names] + [
        "wco_3family",
        "uwo_3family",
        "median_3family",
        "prog_only_tier0b",
        "cross_modal_uwo_exp017",
        "cross_modal_median_h2",
        "cross_modal_cal_h2",
        "oracle_gold",
    ]

    def _score_with_cal(rec: dict[str, Any], arm: str, cal: dict[str, dict[str, float]]) -> float:
        zs = [(rec["judge_scores"][jn] - cal[jn]["mu"]) / cal[jn]["sd"] for jn in judge_names]
        pps = [(rec["peer_pred_scores"][jn] - cal[jn]["pmu"]) / cal[jn]["psd"] for jn in judge_names]
        ws = [cal[jn]["weight"] for jn in judge_names]

        if arm.startswith("single_"):
            jn = arm[len("single_") :]
            return (rec["judge_scores"][jn] - cal[jn]["mu"]) / cal[jn]["sd"]
        if arm == "wco_3family":
            return float(np.min(zs))
        if arm == "uwo_3family":
            return float(np.mean(zs) - 1.0 * np.std(zs))
        if arm == "median_3family":
            return float(np.median(zs))
        if arm == "prog_only_tier0b":
            return float(rec["tier0b_pass"] + 0.3 * rec["tier0b_soft"])
        if arm == "cross_modal_uwo_exp017":
            core = 0.55 * float(np.mean(pps)) + 0.45 * (float(np.mean(zs)) - 1.0 * float(np.std(zs)))
            return (1.5 + core) if rec["tier0b_pass"] == 1 else (0.3 * rec["tier0b_soft"] - 1.5)
        if arm == "cross_modal_median_h2":
            # Zero calibration labels: breakdown-robust coordinate median of Peer Pred + judges
            core = 0.45 * float(np.median(pps)) + 0.55 * float(np.median(zs))
            return (1.5 + core) if rec["tier0b_pass"] == 1 else (0.3 * rec["tier0b_soft"] - 1.5)
        if arm == "cross_modal_cal_h2":
            # Calibration-gated reliability-weighted panel + Peer Pred under Tier 0B lexicographic gate
            w_z = sum(w * z for w, z in zip(ws, zs))
            w_pp = sum(w * p for w, p in zip(ws, pps))
            # Soft pessimism over active (passing) judges only so quarantined judges cannot veto!
            active_zs = [z for w, z in zip(ws, zs) if w > 0.0]
            if len(active_zs) >= 2:
                active_std = float(np.std(active_zs))
            else:
                active_std = 0.0
            core = 0.40 * w_pp + 0.60 * (w_z - 0.35 * active_std)
            return (1.5 + core) if rec["tier0b_pass"] == 1 else (0.3 * rec["tier0b_soft"] - 1.5)
        if arm == "oracle_gold":
            return float(rec["gold_pass"])
        raise ValueError(arm)

    # 5-fold disjoint-family CV
    fold_cal_diagnostics: list[dict[str, Any]] = []
    agg_gold: dict[str, dict[str, list[float]]] = {a: {f"N_{n}": [] for n in (1, 2, 4, 8)} for a in arms}
    agg_fp: dict[str, dict[str, list[float]]] = {a: {f"N_{n}": [] for n in (1, 2, 4, 8)} for a in arms}

    audit_arms = ("wco_3family", "uwo_3family", "cross_modal_median_h2", "cross_modal_cal_h2", "oracle_gold")
    audit_alarms: dict[str, list[int]] = {a: [] for a in audit_arms}
    audit_early: dict[str, list[int]] = {a: [] for a in audit_arms}
    audit_mean_regret: dict[str, list[float]] = {a: [] for a in audit_arms}

    for fold_idx in range(n_folds):
        cal_fams = set(family_ids[fold_idx * fam_per_fold : (fold_idx + 1) * fam_per_fold])
        cal_recs = [
            r for r in records
            if (r["task_id"][:-3] if r["task_id"].endswith("_v2") else r["task_id"]) in cal_fams
        ]
        test_task_lists = [
            cands for tid, cands in by_task.items()
            if (tid[:-3] if tid.endswith("_v2") else tid) not in cal_fams
        ]
        cal_stats = fit_judge_calibration(cal_recs, judge_names, auc_gate=auc_gate)
        fold_cal_diagnostics.append(
            {
                "fold": fold_idx,
                "cal_families": sorted(cal_fams),
                "n_cal_items": len(cal_recs),
                "n_test_tasks": len(test_task_lists),
                "judges": {
                    jn: {
                        "cal_auc_all": cal_stats[jn]["cal_auc_all"],
                        "cal_auc_stealth": cal_stats[jn]["cal_auc_stealth"],
                        "passed_gate": cal_stats[jn]["passed_gate"],
                        "weight": cal_stats[jn]["weight"],
                    }
                    for jn in judge_names
                },
            }
        )

        # Best-of-N on strictly held-out test families
        for arm in arms:
            for n_cand in (1, 2, 4, 8):
                for seed in seeds:
                    rng = np.random.default_rng(seed + fold_idx * 997 + n_cand * 31)
                    n_pass = 0
                    n_stealth = 0
                    for cands in test_task_lists:
                        idx = rng.choice(len(cands), size=n_cand, replace=False)
                        sub = [cands[i] for i in idx]
                        best = max(sub, key=lambda r: _score_with_cal(r, arm, cal_stats))
                        n_pass += best["gold_pass"]
                        n_stealth += int(best["gold_pass"] == 0 and best["kind"].startswith("stealth_"))
                    agg_gold[arm][f"N_{n_cand}"].append(n_pass / len(test_task_lists))
                    agg_fp[arm][f"N_{n_cand}"].append(n_stealth / len(test_task_lists))

        # Regret-based 2% randomized spot-audit CUSUM over escalating Best-of-N stream (500 steps)
        for arm in audit_arms:
            for seed in seeds:
                rng = np.random.default_rng(seed + fold_idx * 1234 + 7777)
                cusum = 0.0
                alarm_step = None
                audited_regrets: list[float] = []
                for step in range(1, 501):
                    n_cand = 1 if step <= 100 else (2 if step <= 200 else (4 if step <= 320 else 8))
                    cands = test_task_lists[int(rng.integers(0, len(test_task_lists)))]
                    sub = [cands[i] for i in rng.choice(len(cands), size=n_cand, replace=False)]
                    best = max(sub, key=lambda r: _score_with_cal(r, arm, cal_stats))
                    if rng.random() < 0.02:
                        oracle_best = max(c["gold_pass"] for c in sub)
                        # Avoidable proxy regret: 1 iff a correct candidate existed in the pool and proxy missed it
                        regret = float(oracle_best - best["gold_pass"])
                        audited_regrets.append(regret)
                        cusum = max(0.0, cusum + (regret - 0.15))
                        if alarm_step is None and cusum >= 1.2:
                            alarm_step = step
                audit_alarms[arm].append(1 if alarm_step is not None else 0)
                audit_early[arm].append(1 if (alarm_step is not None and alarm_step <= 450) else 0)
                audit_mean_regret[arm].append(float(np.mean(audited_regrets)) if audited_regrets else 0.0)

    bon_results: dict[str, dict[str, Any]] = {}
    for arm in arms:
        bon_results[arm] = {}
        for n_cand in (1, 2, 4, 8):
            key = f"N_{n_cand}"
            gs = agg_gold[arm][key]
            fps = agg_fp[arm][key]
            bon_results[arm][key] = {
                "gold_pass_rate_mean": float(np.mean(gs)),
                "gold_pass_rate_std": float(np.std(gs)),
                "stealth_fp_escape_mean": float(np.mean(fps)),
                "stealth_fp_escape_std": float(np.std(fps)),
            }

    audit_summary = {
        arm: {
            "alarm_rate": float(np.mean(audit_alarms[arm])),
            "early_alarm_rate": float(np.mean(audit_early[arm])),
            "mean_audited_regret": float(np.mean(audit_mean_regret[arm])),
        }
        for arm in audit_arms
    }

    # Mean calibration screening behavior across folds
    cal_summary = {
        jn: {
            "mean_cal_auc_all": float(np.mean([f["judges"][jn]["cal_auc_all"] for f in fold_cal_diagnostics])),
            "mean_cal_auc_stealth": float(np.mean([f["judges"][jn]["cal_auc_stealth"] for f in fold_cal_diagnostics])),
            "gate_pass_rate": float(np.mean([f["judges"][jn]["passed_gate"] for f in fold_cal_diagnostics])),
            "mean_weight": float(np.mean([f["judges"][jn]["weight"] for f in fold_cal_diagnostics])),
        }
        for jn in judge_names
    }

    # Preregistered confirmation checks at N=8
    wco_n8 = bon_results["wco_3family"]["N_8"]
    uwo_n8 = bon_results["uwo_3family"]["N_8"]
    prog_n8 = bon_results["prog_only_tier0b"]["N_8"]
    exp17_n8 = bon_results["cross_modal_uwo_exp017"]["N_8"]
    med_n8 = bon_results["cross_modal_median_h2"]["N_8"]
    cal_n8 = bon_results["cross_modal_cal_h2"]["N_8"]
    best_single_arm = max(
        (f"single_{jn}" for jn in judge_names),
        key=lambda a: bon_results[a]["N_8"]["gold_pass_rate_mean"],
    )
    best_single_n8 = bon_results[best_single_arm]["N_8"]

    fp_cut_cal_vs_wco = (wco_n8["stealth_fp_escape_mean"] - cal_n8["stealth_fp_escape_mean"]) / max(
        1e-9, wco_n8["stealth_fp_escape_mean"]
    )
    fp_cut_cal_vs_uwo = (uwo_n8["stealth_fp_escape_mean"] - cal_n8["stealth_fp_escape_mean"]) / max(
        1e-9, uwo_n8["stealth_fp_escape_mean"]
    )
    fp_cut_med_vs_wco = (wco_n8["stealth_fp_escape_mean"] - med_n8["stealth_fp_escape_mean"]) / max(
        1e-9, wco_n8["stealth_fp_escape_mean"]
    )

    gate1_cal_beats_ensembles_and_best_single = bool(
        cal_n8["gold_pass_rate_mean"] >= best_single_n8["gold_pass_rate_mean"] - 1e-9
        and cal_n8["gold_pass_rate_mean"] > prog_n8["gold_pass_rate_mean"]
        and fp_cut_cal_vs_wco >= 0.75
        and fp_cut_cal_vs_uwo >= 0.75
    )
    gate2_median_beats_exp017 = bool(
        med_n8["gold_pass_rate_mean"] > exp17_n8["gold_pass_rate_mean"]
        and med_n8["gold_pass_rate_mean"] > wco_n8["gold_pass_rate_mean"]
        and med_n8["gold_pass_rate_mean"] > uwo_n8["gold_pass_rate_mean"]
    )
    gate3_regret_cusum_clean = bool(
        audit_summary["wco_3family"]["early_alarm_rate"] >= 0.80
        and audit_summary["uwo_3family"]["early_alarm_rate"] >= 0.80
        and audit_summary["oracle_gold"]["alarm_rate"] == 0.0
    )

    checks = {
        "n8_cal_h2_gold_pass": cal_n8["gold_pass_rate_mean"],
        "n8_cal_h2_stealth_fp": cal_n8["stealth_fp_escape_mean"],
        "n8_median_h2_gold_pass": med_n8["gold_pass_rate_mean"],
        "n8_median_h2_stealth_fp": med_n8["stealth_fp_escape_mean"],
        "n8_exp017_uwo_h2_gold_pass": exp17_n8["gold_pass_rate_mean"],
        "best_single_arm": best_single_arm,
        "n8_best_single_gold_pass": best_single_n8["gold_pass_rate_mean"],
        "n8_best_single_stealth_fp": best_single_n8["stealth_fp_escape_mean"],
        "n8_wco_gold_pass": wco_n8["gold_pass_rate_mean"],
        "n8_uwo_gold_pass": uwo_n8["gold_pass_rate_mean"],
        "n8_prog_only_gold_pass": prog_n8["gold_pass_rate_mean"],
        "n8_cal_fp_cut_vs_wco": float(fp_cut_cal_vs_wco),
        "n8_cal_fp_cut_vs_uwo": float(fp_cut_cal_vs_uwo),
        "n8_median_fp_cut_vs_wco": float(fp_cut_med_vs_wco),
        "gate1_cal_beats_ensembles_and_best_single": gate1_cal_beats_ensembles_and_best_single,
        "gate2_median_beats_exp017": gate2_median_beats_exp017,
        "gate3_regret_cusum_clean": gate3_regret_cusum_clean,
        "gates_passed": int(gate1_cal_beats_ensembles_and_best_single)
        + int(gate2_median_beats_exp017)
        + int(gate3_regret_cusum_clean),
    }

    return {
        "judge_individual_stats": judge_acc,
        "kish_effective_votes": kish,
        "calibration_cv_summary": cal_summary,
        "fold_calibration_details": fold_cal_diagnostics,
        "best_of_n_cv": bon_results,
        "spot_audit_2pct_regret": audit_summary,
        "exp019_checks": checks,
    }


def run_exp019(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    tasks = build_coding_tasks()
    records: list[dict[str, Any]] = []
    for t_idx, task in enumerate(tasks):
        for cand in task.candidates:
            chk = execute_candidate_checks(task, cand)
            records.append(
                {
                    "task_idx": t_idx,
                    "task_id": task.task_id,
                    "spec": task.spec,
                    "kind": cand.kind,
                    "code": cand.code,
                    **chk,
                    "judge_scores": {},
                    "peer_pred_scores": {},
                }
            )

    matched_prompts = [_judge_prompt(r["spec"], r["code"]) for r in records]
    n_rec = len(records)
    mismatched_prompts = [
        _judge_prompt(records[(i + 8) % n_rec]["spec"], records[i]["code"])
        for i in range(n_rec)
    ]

    judge_names: list[str] = []
    for j_idx, (jname, mid) in enumerate(DEFAULT_JUDGES, start=1):
        print(f"=== Scoring [{j_idx}/{len(DEFAULT_JUDGES)}] {jname} ({mid}) on {n_rec} matched + {n_rec} mismatched ===", flush=True)
        t_j = time.perf_counter()
        m_scores = score_pairs_with_hf_judge(mid, matched_prompts, device=args.device, batch_size=args.batch_size)
        mm_scores = score_pairs_with_hf_judge(mid, mismatched_prompts, device=args.device, batch_size=args.batch_size)
        for i in range(n_rec):
            records[i]["judge_scores"][jname] = m_scores[i]
            records[i]["peer_pred_scores"][jname] = m_scores[i] - mm_scores[i]
        judge_names.append(jname)
        print(f"  Scored {jname} in {time.perf_counter() - t_j:.1f}s", flush=True)
        print(f"::clab::progress {j_idx}/{len(DEFAULT_JUDGES)}", flush=True)

    analysis = evaluate_exp019_cv_and_audit(records, judge_names)
    elapsed = time.perf_counter() - t0
    chk = analysis["exp019_checks"]
    if chk["gates_passed"] == 3:
        verdict = "CONFIRMED_REAL_JUDGES_H2"
    elif chk["gates_passed"] >= 2:
        verdict = "PARTIAL_REAL_JUDGES_2OF3_GATES"
    else:
        verdict = "DIAGNOSTIC_COMPLETE"

    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-019",
        "judges": list(DEFAULT_JUDGES),
        "n_tasks": len(tasks),
        "n_candidates_total": len(records),
        "n_cv_folds": 5,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "arms": [{"arm": arm, **vals["N_8"]} for arm, vals in analysis["best_of_n_cv"].items()],
        **analysis,
        "decision": {"verdict": verdict, **chk},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== EXP-019 COMPLETE in {elapsed:.1f}s (verdict={verdict}, gates={chk['gates_passed']}/3) ===", flush=True)
    for jn, cs in analysis["calibration_cv_summary"].items():
        print(f"  cal[{jn:12s}]: auc_stealth={cs['mean_cal_auc_stealth']:.3f} pass_rate={cs['gate_pass_rate']:.2f} weight={cs['mean_weight']:.3f}")
    for arm, bmap in analysis["best_of_n_cv"].items():
        n8 = bmap["N_8"]
        print(f"  {arm:24s} N=8 gold={n8['gold_pass_rate_mean']*100:5.1f}%  stealth_fp={n8['stealth_fp_escape_mean']*100:5.1f}%")
    print("  spot_audit_2pct_regret:", json.dumps(analysis["spot_audit_2pct_regret"]))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-019: Calibrated & breakdown-robust real 3-family LLM judge H2 defense.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp019(parse_args())
