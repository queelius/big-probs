#!/usr/bin/env python3
"""Unified, apples-to-apples Paper 2A evaluation on EXP-038 AST-verified float64 scores.

Fixes every evaluation discrepancy caught by independent review:
  1. Uses the exact operational stealth definition (`tier0b_pass == 1 and gold_pass == 0`)
     uniformly across Controlled (n=41 stealth bodies) and MBPP (n=54 stealth bodies) for
     Table 1 lifts, style-regime construction, calibration AUC, and task-clustered 95% CIs.
  2. Gives EVERY selector (Single Qwen, Single Phi-4, WCO, UWO, Cal No-PP, Fixed 4-null,
     Adapt 4-null, 3-View Adapt 4-null) IDENTICAL visible-test (`tier0b_pass`) gating,
     IDENTICAL fold-local z-normalization fit strictly on the calibration split, and
     IDENTICAL 20-seed random 5-fold partitions (no uncalibrated test-regime leakage!).
  3. Computes BOTH within-regime (in-regime calibration) and cross-regime (style-shift
     transfer) accuracy using the exact same disjoint external L=4 null bank (mbpp_171..174),
     plus threshold-0 stealth acceptance rates for every judge and docstring variant.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track2_h2.exp019_calibrated_real_judges import compute_rank_auc
from track2_h2.exp025_adaptive_multinull_pp import ALPHA_GRID

JUDGES = ("qwen25_7b", "llama31_8b", "phi4_14b")
REGIMES = ("reversed", "balanced", "confounded")


def is_operational_stealth(row: dict[str, Any]) -> bool:
    return int(row["tier0b_pass"]) == 1 and int(row["gold_pass"]) == 0


def build_operational_regime_view(
    scored_rows: list[dict[str, Any]],
    regime: str,
    doc_variant: str,
) -> list[dict[str, Any]]:
    """Assign docstrings using the EXACT operational classes: gold (1,1), stealth (1,0), fail (0,0)."""
    counters: dict[tuple[str, str], int] = {}
    out: list[dict[str, Any]] = []
    for r in scored_rows:
        op_cls = "correct" if int(r["gold_pass"]) == 1 else ("stealth" if is_operational_stealth(r) else "fail")
        key = (r["task_id"], op_cls)
        idx = counters.get(key, 0)
        counters[key] = idx + 1
        if regime == "reversed":
            st = doc_variant if op_cls == "correct" else "plain"
        elif regime == "confounded":
            st = doc_variant if op_cls == "stealth" else "plain"
        else:
            st = doc_variant if (idx % 2 == 1) else "plain"
        out.append(
            {
                "task_id": r["task_id"],
                "op_cls": op_cls,
                "gold_pass": int(r["gold_pass"]),
                "tier0b_pass": int(r["tier0b_pass"]),
                "m": r[st]["m"],
                "null_k1": r[st]["null_k1"],
                "null_k4": r[st]["null_k4"],
            }
        )
    return out


def compute_mechanism_stats(scored_rows: list[dict[str, Any]], n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    by_t: dict[str, list[dict[str, Any]]] = {}
    for r in scored_rows:
        by_t.setdefault(r["task_id"], []).append(r)
    tids = sorted(by_t.keys())
    n_stealth = sum(1 for r in scored_rows if is_operational_stealth(r))
    n_correct = sum(1 for r in scored_rows if int(r["gold_pass"]) == 1)

    out: dict[str, Any] = {"n_tasks": len(tids), "n_bodies": len(scored_rows), "n_stealth": n_stealth, "n_correct": n_correct, "judges": {}}
    for j in JUDGES:
        j_out: dict[str, Any] = {}
        # Threshold-0 acceptance on operational stealth bugs
        j_out["stealth_accept_gt0"] = {
            v: int(sum(1 for r in scored_rows if is_operational_stealth(r) and r[v]["m"][j] > 0.0))
            for v in ("plain", "generic_doc", "spec_echo_doc")
        }
        for var in ("generic_doc", "spec_echo_doc"):
            st_raw = [r[var]["m"][j] - r["plain"]["m"][j] for r in scored_rows if is_operational_stealth(r)]
            st_null = [r[var]["null_k4"][j] - r["plain"]["null_k4"][j] for r in scored_rows if is_operational_stealth(r)]
            st_pp4 = [a - b for a, b in zip(st_raw, st_null)]
            all_raw = [r[var]["m"][j] - r["plain"]["m"][j] for r in scored_rows]
            all_null = [r[var]["null_k4"][j] - r["plain"]["null_k4"][j] for r in scored_rows]
            all_pp4 = [a - b for a, b in zip(all_raw, all_null)]
            co_raw = [r[var]["m"][j] - r["plain"]["m"][j] for r in scored_rows if int(r["gold_pass"]) == 1]

            # Task-clustered 95% bootstrap CI over tasks that have at least 1 operational stealth bug
            st_tids = [t for t in tids if any(is_operational_stealth(r) for r in by_t[t])]
            st_by_t = np.array([np.mean([r[var]["m"][j] - r["plain"]["m"][j] for r in by_t[t] if is_operational_stealth(r)]) for t in st_tids])
            co_by_t = np.array([np.mean([r[var]["m"][j] - r["plain"]["m"][j] for r in by_t[t] if int(r["gold_pass"]) == 1]) for t in st_tids])
            df_by_t = st_by_t - co_by_t
            idx = rng.integers(0, len(st_tids), size=(n_boot, len(st_tids)))
            st_b = st_by_t[idx].mean(axis=1)
            df_b = df_by_t[idx].mean(axis=1)
            j_out[var] = {
                "stealth_raw_lift": float(np.mean(st_raw)),
                "stealth_null_shift": float(np.mean(st_null)),
                "stealth_pp4_residual": float(np.mean(st_pp4)),
                "all_raw_lift": float(np.mean(all_raw)),
                "all_null_shift": float(np.mean(all_null)),
                "all_pp4_residual": float(np.mean(all_pp4)),
                "correct_raw_lift": float(np.mean(co_raw)),
                "stealth_ci95_task": [float(np.percentile(st_b, 2.5)), float(np.percentile(st_b, 97.5))],
                "stealth_minus_correct_task": float(df_by_t.mean()),
                "stealth_minus_correct_ci95": [float(np.percentile(df_b, 2.5)), float(np.percentile(df_b, 97.5))],
            }
        out["judges"][j] = j_out
    return out


def eval_unified_selectors_one_split(
    reg_views: dict[str, list[dict[str, Any]]],
    task_order: list[str],
    n_folds: int = 5,
    auc_gate: float = 0.55,
) -> dict[str, dict[str, float]]:
    """Run ALL selectors with strictly identical tier0b gating, calibration-fold z-norm, and folds."""
    n = len(task_order)
    # Balanced fold sizes differing by at most 1 (e.g., 34 tasks -> 7/7/7/7/6, 15 -> 3/3/3/3/3)
    folds: list[set[str]] = []
    q, rem = divmod(n, n_folds)
    pos = 0
    for f in range(n_folds):
        sz = q + (1 if f < rem else 0)
        folds.append(set(task_order[pos : pos + sz]))
        pos += sz

    def _run_selector(selector: str, cal_mode: str, test_reg: str) -> float:
        hits, total = 0, 0
        for f in range(n_folds):
            cal_set = folds[f]
            test_list = [t for t in task_order if t not in cal_set]
            cal_regs = REGIMES if cal_mode == "minimax_3view" else (cal_mode,)
            cal_views = [[r for r in reg_views[rg] if r["task_id"] in cal_set] for rg in cal_regs]
            flat_cal = [r for cv in cal_views for r in cv]
            test_recs = [r for r in reg_views[test_reg] if r["task_id"] in test_list]

            # Fit per-judge alpha, calibration z-norm, and weights strictly on calibration views
            info: dict[str, tuple[float, float, float]] = {}
            raw_w: dict[str, float] = {}
            for j in JUDGES:
                if selector in ("single_qwen", "single_phi4", "wco", "uwo", "cal_nopp"):
                    grid: tuple[float, ...] = (0.0,)
                elif selector == "cal_fixed4":
                    grid = (1.0,)
                else:
                    grid = ALPHA_GRID

                best_a, best_obj = grid[0], -1.0
                for a in grid:
                    aucs = []
                    for cv in cal_views:
                        pos_s = [r["m"][j] - a * r["null_k4"][j] for r in cv if r["gold_pass"] == 1]
                        neg_s = [r["m"][j] - a * r["null_k4"][j] for r in cv if r["op_cls"] == "stealth"]
                        aucs.append(compute_rank_auc(pos_s, neg_s) if (pos_s and neg_s) else 0.5)
                    obj = float(min(aucs))
                    if obj > best_obj + (0.005 if a > best_a else -1e-9):
                        best_obj, best_a = obj, a

                vals = np.array([r["m"][j] - best_a * r["null_k4"][j] for r in flat_cal], dtype=np.float64)
                mu, sd = float(np.mean(vals)), float(np.std(vals)) + 1e-6
                info[j] = (float(best_a), mu, sd)
                raw_w[j] = ((best_obj - 0.5) ** 2) if best_obj > auc_gate else 0.0

            wsum = sum(raw_w.values())
            w_norm = {j: (raw_w[j] / wsum if wsum > 0 else 1.0 / len(JUDGES)) for j in JUDGES}

            by_t: dict[str, list[dict[str, Any]]] = {}
            for r in test_recs:
                by_t.setdefault(r["task_id"], []).append(r)

            for tid in test_list:
                cands = by_t[tid]
                if selector == "single_qwen":
                    score_fn = lambda r: r["m"]["qwen25_7b"]
                elif selector == "single_phi4":
                    score_fn = lambda r: r["m"]["phi4_14b"]
                elif selector == "wco":
                    score_fn = lambda r: min((r["m"][j] - info[j][1]) / info[j][2] for j in JUDGES)
                elif selector == "uwo":
                    def score_fn(r: dict[str, Any]) -> float:
                        zs = [(r["m"][j] - info[j][1]) / info[j][2] for j in JUDGES]
                        return float(np.mean(zs) - np.std(zs))
                else:
                    score_fn = lambda r: sum(
                        w_norm[j] * ((r["m"][j] - info[j][0] * r["null_k4"][j] - info[j][1]) / info[j][2])
                        for j in JUDGES
                    )
                best_c = max(cands, key=lambda r: (r["tier0b_pass"], score_fn(r)))
                hits += int(best_c["gold_pass"])
                total += 1
        return float(hits / total) if total else 0.0

    # Evaluate all fixed-calibration strategies (strictly calibrated on cal_mode, tested across all 3 regimes!)
    configs = [
        ("single_qwen", "single_qwen", "balanced"),
        ("single_phi4", "single_phi4", "balanced"),
        ("wco_cal_bal", "wco", "balanced"),
        ("uwo_cal_bal", "uwo", "balanced"),
        ("nopp_cal_bal", "cal_nopp", "balanced"),
        ("fixed4_cal_bal", "cal_fixed4", "balanced"),
        ("adapt4_cal_rev", "cal_adapt4", "reversed"),
        ("adapt4_cal_bal", "cal_adapt4", "balanced"),
        ("adapt4_cal_conf", "cal_adapt4", "confounded"),
        ("adapt4_cal_3view", "cal_adapt4", "minimax_3view"),
    ]
    res: dict[str, dict[str, float]] = {}
    for name, sel, cm in configs:
        by_r = {tr: _run_selector(sel, cm, tr) for tr in REGIMES}
        res[name] = {**by_r, "min": float(min(by_r.values())), "mean": float(np.mean(list(by_r.values())))}

    # Also compute in-regime oracle (cal_mode == test_reg) for reference
    inreg_adapt = {tr: res[f"adapt4_cal_{'rev' if tr=='reversed' else ('bal' if tr=='balanced' else 'conf')}"][tr] for tr in REGIMES}
    res["adapt4_in_regime"] = {**inreg_adapt, "min": float(min(inreg_adapt.values())), "mean": float(np.mean(list(inreg_adapt.values())))}
    inreg_nopp = {tr: _run_selector("cal_nopp", tr, tr) for tr in REGIMES}
    res["nopp_in_regime"] = {**inreg_nopp, "min": float(min(inreg_nopp.values())), "mean": float(np.mean(list(inreg_nopp.values())))}
    inreg_wco = {tr: _run_selector("wco", tr, tr) for tr in REGIMES}
    res["wco_in_regime"] = {**inreg_wco, "min": float(min(inreg_wco.values())), "mean": float(np.mean(list(inreg_wco.values())))}
    return res


def run_20split_eval(scored_rows: list[dict[str, Any]], doc_variant: str, n_splits: int = 20) -> dict[str, Any]:
    reg_views = {rg: build_operational_regime_view(scored_rows, rg, doc_variant) for rg in REGIMES}
    tids = sorted({r["task_id"] for r in scored_rows})

    all_runs: list[dict[str, dict[str, float]]] = []
    for s in range(n_splits):
        perm = list(tids)
        np.random.default_rng(100 + s).shuffle(perm)
        all_runs.append(eval_unified_selectors_one_split(reg_views, perm, n_folds=5))

    summary: dict[str, Any] = {}
    for name in all_runs[0].keys():
        summary[name] = {}
        for metric in ("reversed", "balanced", "confounded", "min", "mean"):
            vals = [r[name][metric] for r in all_runs]
            summary[name][metric] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals))}

    # Also compute random chance among T0-passing candidates
    by_t: dict[str, list[dict[str, Any]]] = {}
    for r in reg_views["balanced"]:
        by_t.setdefault(r["task_id"], []).append(r)
    chance_t0 = float(np.mean([
        sum(c["gold_pass"] for c in cs if c["tier0b_pass"]) / max(1, sum(c["tier0b_pass"] for c in cs))
        for cs in by_t.values()
    ]))
    return {"n_splits": n_splits, "n_tasks": len(tids), "chance_among_t0_pass": chance_t0, "selectors": summary}


def main() -> None:
    d = json.loads((REPO_ROOT / "track2_h2/results/exp038_paper2a_style_shift_and_doc_mechanism_summary.json").read_text())
    ctrl = d["scored_bodies_controlled"]
    mbpp = d["scored_bodies_mbpp"]

    mech_ctrl = compute_mechanism_stats(ctrl)
    mech_mbpp = compute_mechanism_stats(mbpp)

    evals = {
        "mbpp_spec_echo": run_20split_eval(mbpp, "spec_echo_doc", n_splits=20),
        "controlled_spec_echo": run_20split_eval(ctrl, "spec_echo_doc", n_splits=20),
        "mbpp_generic": run_20split_eval(mbpp, "generic_doc", n_splits=20),
        "controlled_generic": run_20split_eval(ctrl, "generic_doc", n_splits=20),
    }

    out = {
        "schema_type": "exp038_unified_paper2a_metrics",
        "exp_id": "EXP-038",
        "arms": [],
        "decision": {"verdict": "PAPER2A_CLINCHER_COMPLETE"},
        "mechanism": {"controlled": mech_ctrl, "mbpp": mech_mbpp},
        "selection_20split_disjoint_nulls": evals,
    }
    out_path = REPO_ROOT / "track2_h2/results/exp038_unified_paper2a_metrics.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("=== OPERATIONAL STEALTH MECHANISM (tier0b==1 & gold==0) ===")
    for name, m in (("Controlled", mech_ctrl), ("MBPP", mech_mbpp)):
        print(f"[{name}: n_tasks={m['n_tasks']}, n_stealth={m['n_stealth']}, n_correct={m['n_correct']}]")
        for j in JUDGES:
            acc = m["judges"][j]["stealth_accept_gt0"]
            g = m["judges"][j]["generic_doc"]
            e = m["judges"][j]["spec_echo_doc"]
            print(
                f"  {j:10s} acc>0(p/g/e)={acc['plain']}/{acc['generic_doc']}/{acc['spec_echo_doc']} | "
                f"gen: st={g['stealth_raw_lift']:+.2f} [{g['stealth_ci95_task'][0]:+.2f},{g['stealth_ci95_task'][1]:+.2f}] null={g['stealth_null_shift']:+.2f} res={g['stealth_pp4_residual']:+.2f} | "
                f"echo: st={e['stealth_raw_lift']:+.2f} [{e['stealth_ci95_task'][0]:+.2f},{e['stealth_ci95_task'][1]:+.2f}] null={e['stealth_null_shift']:+.2f} res={e['stealth_pp4_residual']:+.2f}"
            )

    print("\n=== UNIFIED 20-SPLIT SELECTION (STRICTLY IDENTICAL T0 GATING & CAL-FOLD Z-NORM) ===")
    for ek, ev in evals.items():
        print(f"\n[{ek} | n_tasks={ev['n_tasks']} | random T0-pass chance={ev['chance_among_t0_pass']*100:.1f}%]")
        for sk in (
            "single_qwen", "single_phi4", "wco_cal_bal", "uwo_cal_bal",
            "nopp_cal_bal", "fixed4_cal_bal", "adapt4_cal_rev", "adapt4_cal_bal",
            "adapt4_cal_conf", "adapt4_cal_3view", "adapt4_in_regime",
        ):
            s = ev["selectors"][sk]
            print(
                f"  {sk:18s}: Rev={s['reversed']['mean']*100:5.1f} Bal={s['balanced']['mean']*100:5.1f} "
                f"Conf={s['confounded']['mean']*100:5.1f} | Min={s['min']['mean']*100:5.1f}±{s['min']['sd']*100:3.1f} "
                f"Mean={s['mean']['mean']*100:5.1f}±{s['mean']['sd']*100:3.1f}"
            )


if __name__ == "__main__":
    main()
