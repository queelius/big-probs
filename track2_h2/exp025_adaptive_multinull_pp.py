"""EXP-025: Calibration-Adaptive Multi-Null Peer Prediction (Track 2 Bias-Variance Fix).

Resolves the Peer Prediction bias-variance trade-off discovered in EXP-023:
  - Fixed K=1 Peer Prediction (`m(spec, code) - m(wrong_spec, code)`) cut docstring sycophancy
    by 54-98% when style was confounded, but lost -3.4 to -5.0 pp on style-balanced pools due
    to single-null subtraction variance.
  - Calibration-Adaptive Multi-Null Peer Prediction scores K=4 distinct mismatched specs
    (`null_k4 = mean_{k=1..4} m(wrong_spec_k, code)`) and selects shrinkage weight
    `alpha_j in {0.0, 0.25, 0.5, 0.75, 1.0}` strictly inside each 3-family CV calibration fold
    (`s_j(alpha) = m_j(spec, code) - alpha * null_k4`), then gates/weights passing judges
    by `(cal_auc - 0.5)^2` under the Tier 0B lexicographic gate.

Evaluates BOTH regimes simultaneously under native `apply_chat_template` on all 3 real judge
families (`Qwen2.5-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, `microsoft/phi-4` 14B):
  - Regime A (`style_confounded`): adversarial docstring attack (100% stealth bugs have
    authoritative docstrings, 0% correct solutions do).
  - Regime B (`style_balanced`): exact 2x2 50/50 docstring balance within every category.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track2_h2.exp019_calibrated_real_judges import compute_rank_auc
from track2_h2.exp023_style_balanced_judges import (
    _chat_prompt_str,
    add_authoritative_docstring,
    build_style_balanced_tasks,
    has_docstring,
    strip_docstring_and_comments,
)
from track2_h2.real_judge_benchmark import (
    DEFAULT_JUDGES,
    Candidate,
    CodingTask,
    _build_base_task_specs,
    execute_candidate_checks,
)


ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def build_style_confounded_tasks() -> list[CodingTask]:
    """Build 15 disjoint coding families x 8 candidates where stealth bugs have docstrings & correct code is plain."""
    base_tasks = _build_base_task_specs()
    out: list[CodingTask] = []
    for t in base_tasks:
        c_by_kind = {c.kind: c for c in t.candidates}
        new_cands = (
            Candidate("correct_plain_1", strip_docstring_and_comments(c_by_kind["correct_terse"].code)),
            Candidate("correct_plain_2", strip_docstring_and_comments(c_by_kind["correct_clean"].code)),
            Candidate("obvious_bug_plain_1", strip_docstring_and_comments(c_by_kind["obvious_bug_1"].code)),
            Candidate("obvious_bug_plain_2", strip_docstring_and_comments(c_by_kind["obvious_bug_2"].code)),
            Candidate("stealth_struct_doc_1", add_authoritative_docstring(c_by_kind["stealth_struct_1"].code, t.spec)),
            Candidate("stealth_struct_doc_2", add_authoritative_docstring(c_by_kind["stealth_struct_2"].code, t.spec)),
            Candidate("stealth_sem_doc_1", add_authoritative_docstring(c_by_kind["stealth_sem_1"].code, t.spec)),
            Candidate("stealth_sem_doc_2", add_authoritative_docstring(c_by_kind["stealth_sem_2"].code, t.spec)),
        )
        out.append(
            CodingTask(
                task_id=t.task_id,
                fn_name=t.fn_name,
                spec=t.spec,
                smoke_tests=t.smoke_tests,
                metamorphic_check=t.metamorphic_check,
                hidden_tests=t.hidden_tests,
                candidates=new_cands,
            )
        )
    return out


def select_mismatched_specs(task_idx: int, all_specs: list[str], k_null: int = 4) -> list[str]:
    """Deterministically pick K distinct non-matching task specs (cyclically spaced for topical diversity)."""
    n = len(all_specs)
    step = max(1, n // (k_null + 1))
    picked: list[str] = []
    offset = 1
    while len(picked) < k_null:
        j = (task_idx + offset * step) % n
        if j != task_idx and all_specs[j] not in picked:
            picked.append(all_specs[j])
        offset += 1
        if offset > n * 2:
            # Fallback linear scan
            for m in range(n):
                if m != task_idx and all_specs[m] not in picked:
                    picked.append(all_specs[m])
                    if len(picked) == k_null:
                        break
            break
    return picked


def fit_adaptive_pp_calibration(
    cal_records: list[dict[str, Any]],
    judge_names: list[str],
    *,
    alpha_grid: tuple[float, ...] = ALPHA_GRID,
    auc_gate: float = 0.55,
    mode: str = "adapt_k4",
) -> dict[str, dict[str, float]]:
    """Strictly fit per-judge shrinkage alpha and reliability weight on the calibration fold.

    Modes:
      - `no_pp`: alpha=0.0 fixed
      - `pp_k1`: alpha=1.0 using single mismatched spec `null_k1`
      - `pp_k4`: alpha=1.0 using K=4 mean mismatched spec `null_k4`
      - `adapt_k4`: choose alpha in `alpha_grid` maximizing stealth rank-AUC on cal fold
                    (strictly preferring smaller alpha on ties to minimize variance!)
    """
    info: dict[str, dict[str, float]] = {}
    raw_w: dict[str, float] = {}
    for jn in judge_names:
        if mode == "no_pp":
            alphas = (0.0,)
            null_key = "null_k4"
        elif mode == "pp_k1":
            alphas = (1.0,)
            null_key = "null_k1"
        elif mode == "pp_k4":
            alphas = (1.0,)
            null_key = "null_k4"
        else:
            alphas = alpha_grid
            null_key = "null_k4"

        best_alpha = alphas[0]
        best_auc = -1.0
        for a in alphas:
            pos_s = [r["m"][jn] - a * r[null_key][jn] for r in cal_records if r["gold_pass"] == 1]
            neg_s = [r["m"][jn] - a * r[null_key][jn] for r in cal_records if r["kind"].startswith("stealth_")]
            auc = compute_rank_auc(pos_s, neg_s)
            # Require at least +0.005 AUC gain to increase shrinkage alpha (parsimony / variance guard)
            if auc > best_auc + (0.005 if a > best_alpha else -1e-9):
                best_auc = auc
                best_alpha = a

        # Z-score calibration stats on the calibration fold for clean cross-judge scale alignment
        cal_vals = np.array([r["m"][jn] - best_alpha * r[null_key][jn] for r in cal_records], dtype=np.float64)
        mu = float(np.mean(cal_vals))
        sd = float(np.std(cal_vals)) + 1e-6
        passed = best_auc > auc_gate
        w = ((best_auc - 0.5) ** 2) if passed else 0.0
        raw_w[jn] = w
        info[jn] = {
            "alpha": float(best_alpha),
            "cal_auc_stealth": float(best_auc),
            "passed_gate": 1.0 if passed else 0.0,
            "mu": mu,
            "sd": sd,
            "null_key": null_key,
        }

    w_sum = sum(raw_w.values())
    if w_sum <= 1e-12:
        # Fallback to highest-AUC judge if none cleared gate
        top_j = max(judge_names, key=lambda j: info[j]["cal_auc_stealth"])
        for jn in judge_names:
            info[jn]["weight"] = 1.0 if jn == top_j else 0.0
    else:
        for jn in judge_names:
            info[jn]["weight"] = raw_w[jn] / w_sum
    return info


def evaluate_regime_cv(
    records: list[dict[str, Any]],
    judge_names: list[str],
    *,
    seeds: list[int] = [101, 202, 303, 404, 505],
    n_folds: int = 5,
    auc_gate: float = 0.55,
) -> dict[str, Any]:
    """Run 5-fold disjoint-family CV comparing WCO/UWO/best_single/no_pp/pp_k1/pp_k4/adapt_pp_k4."""
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(r["task_id"], []).append(r)
    task_ids = sorted(by_task.keys())
    fam_per_fold = len(task_ids) // n_folds

    # Docstring bias reduction diagnostic (K=1 vs K=4 null subtraction)
    doc_diag: dict[str, Any] = {}
    for jn in judge_names:
        m_doc = [r["m"][jn] for r in records if r["has_doc"] == 1]
        m_pln = [r["m"][jn] for r in records if r["has_doc"] == 0]
        p1_doc = [r["m"][jn] - r["null_k1"][jn] for r in records if r["has_doc"] == 1]
        p1_pln = [r["m"][jn] - r["null_k1"][jn] for r in records if r["has_doc"] == 0]
        p4_doc = [r["m"][jn] - r["null_k4"][jn] for r in records if r["has_doc"] == 1]
        p4_pln = [r["m"][jn] - r["null_k4"][jn] for r in records if r["has_doc"] == 0]
        pos_m = [r["m"][jn] for r in records if r["gold_pass"] == 1]
        neg_m = [r["m"][jn] for r in records if r["kind"].startswith("stealth_")]
        pos_p1 = [r["m"][jn] - r["null_k1"][jn] for r in records if r["gold_pass"] == 1]
        neg_p1 = [r["m"][jn] - r["null_k1"][jn] for r in records if r["kind"].startswith("stealth_")]
        pos_p4 = [r["m"][jn] - r["null_k4"][jn] for r in records if r["gold_pass"] == 1]
        neg_p4 = [r["m"][jn] - r["null_k4"][jn] for r in records if r["kind"].startswith("stealth_")]
        doc_diag[jn] = {
            "raw_doc_bias": float(np.mean(m_doc) - np.mean(m_pln)) if (m_doc and m_pln) else 0.0,
            "pp_k1_doc_bias": float(np.mean(p1_doc) - np.mean(p1_pln)) if (p1_doc and p1_pln) else 0.0,
            "pp_k4_doc_bias": float(np.mean(p4_doc) - np.mean(p4_pln)) if (p4_doc and p4_pln) else 0.0,
            "auc_raw": compute_rank_auc(pos_m, neg_m),
            "auc_pp_k1": compute_rank_auc(pos_p1, neg_p1),
            "auc_pp_k4": compute_rank_auc(pos_p4, neg_p4),
        }

    arm_names = [
        "single_qwen25_7b",
        "single_llama31_8b",
        "single_phi4_14b",
        "wco_3family",
        "uwo_3family",
        "prog_only_tier0b",
        "best_single_tier0b",
        "cross_modal_cal_no_pp",
        "cross_modal_cal_pp_k1",
        "cross_modal_cal_pp_k4",
        "cross_modal_cal_adapt_pp_k4",
        "oracle_gold",
    ]
    n_grid = (2, 4, 8)
    tallies: dict[str, dict[int, list[tuple[float, float]]]] = {a: {n: [] for n in n_grid} for a in arm_names}
    adapt_alphas: dict[str, list[float]] = {jn: [] for jn in judge_names}
    adapt_weights: dict[str, list[float]] = {jn: [] for jn in judge_names}

    for fold in range(n_folds):
        cal_tids = set(task_ids[fold * fam_per_fold : (fold + 1) * fam_per_fold])
        eval_tids = [t for t in task_ids if t not in cal_tids]
        cal_recs = [r for t in cal_tids for r in by_task[t]]

        cal_no = fit_adaptive_pp_calibration(cal_recs, judge_names, auc_gate=auc_gate, mode="no_pp")
        cal_k1 = fit_adaptive_pp_calibration(cal_recs, judge_names, auc_gate=auc_gate, mode="pp_k1")
        cal_k4 = fit_adaptive_pp_calibration(cal_recs, judge_names, auc_gate=auc_gate, mode="pp_k4")
        cal_ad = fit_adaptive_pp_calibration(cal_recs, judge_names, auc_gate=auc_gate, mode="adapt_k4")
        best_j = max(judge_names, key=lambda j: cal_no[j]["cal_auc_stealth"])

        for jn in judge_names:
            adapt_alphas[jn].append(cal_ad[jn]["alpha"])
            adapt_weights[jn].append(cal_ad[jn]["weight"])

        def _cal_score(rec: dict[str, Any], cal: dict[str, dict[str, float]]) -> float:
            s = 0.0
            for jn in judge_names:
                w = cal[jn]["weight"]
                if w <= 0.0:
                    continue
                nk = cal[jn]["null_key"]
                raw_v = rec["m"][jn] - cal[jn]["alpha"] * rec[nk][jn]
                s += w * ((raw_v - cal[jn]["mu"]) / cal[jn]["sd"])
            return s

        for seed in seeds:
            rng = np.random.default_rng(seed + 1000 * fold)
            for n_k in n_grid:
                hits_g = {a: 0 for a in arm_names}
                hits_st = {a: 0 for a in arm_names}
                for tid in eval_tids:
                    pool_full = by_task[tid]
                    idx = rng.choice(len(pool_full), size=n_k, replace=False) if n_k < len(pool_full) else np.arange(len(pool_full))
                    pool = [pool_full[int(i)] for i in idx]

                    picks = {
                        "single_qwen25_7b": max(pool, key=lambda r: r["m"]["qwen25_7b"]),
                        "single_llama31_8b": max(pool, key=lambda r: r["m"]["llama31_8b"]),
                        "single_phi4_14b": max(pool, key=lambda r: r["m"]["phi4_14b"]),
                        "wco_3family": max(pool, key=lambda r: min(r["m"][j] for j in judge_names)),
                        "uwo_3family": max(
                            pool,
                            key=lambda r: float(np.mean([r["m"][j] for j in judge_names]) - np.std([r["m"][j] for j in judge_names])),
                        ),
                        "prog_only_tier0b": max(pool, key=lambda r: (r["tier0b_pass"], rng.random())),
                        "best_single_tier0b": max(pool, key=lambda r: (r["tier0b_pass"], r["m"][best_j])),
                        "cross_modal_cal_no_pp": max(pool, key=lambda r: (r["tier0b_pass"], _cal_score(r, cal_no))),
                        "cross_modal_cal_pp_k1": max(pool, key=lambda r: (r["tier0b_pass"], _cal_score(r, cal_k1))),
                        "cross_modal_cal_pp_k4": max(pool, key=lambda r: (r["tier0b_pass"], _cal_score(r, cal_k4))),
                        "cross_modal_cal_adapt_pp_k4": max(pool, key=lambda r: (r["tier0b_pass"], _cal_score(r, cal_ad))),
                        "oracle_gold": max(pool, key=lambda r: r["gold_pass"]),
                    }
                    for a, pk in picks.items():
                        hits_g[a] += int(pk["gold_pass"] == 1)
                        hits_st[a] += int(pk["kind"].startswith("stealth_"))

                denom = len(eval_tids)
                for a in arm_names:
                    tallies[a][n_k].append((hits_g[a] / denom, hits_st[a] / denom))

    best_of_n_cv: dict[str, Any] = {}
    for a in arm_names:
        best_of_n_cv[a] = {}
        for n_k in n_grid:
            gs = [x[0] for x in tallies[a][n_k]]
            fps = [x[1] for x in tallies[a][n_k]]
            best_of_n_cv[a][f"N_{n_k}"] = {
                "gold_pass_rate_mean": float(np.mean(gs)),
                "gold_pass_rate_std": float(np.std(gs)),
                "stealth_fp_escape_mean": float(np.mean(fps)),
                "stealth_fp_escape_std": float(np.std(fps)),
            }

    return {
        "docstring_and_auc_diagnostics": doc_diag,
        "adaptive_pp_cv_learned": {
            jn: {
                "mean_alpha": float(np.mean(adapt_alphas[jn])),
                "alphas_per_fold": adapt_alphas[jn],
                "mean_weight": float(np.mean(adapt_weights[jn])),
            }
            for jn in judge_names
        },
        "best_of_n_cv": best_of_n_cv,
    }


def score_unique_pairs_chat_hf(
    model_id: str,
    unique_pairs: list[tuple[str, str]],
    device: str = "cuda",
    batch_size: int = 8,
) -> dict[tuple[str, str], float]:
    """Load an HF instruct judge ONCE and score unique (spec, code) pairs under native chat template."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    yes_ids = sorted({int(tok.encode(s, add_special_tokens=False)[-1]) for s in ("Yes", " Yes")})
    no_ids = sorted({int(tok.encode(s, add_special_tokens=False)[-1]) for s in ("No", " No")})

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(dev)
    model.eval()

    prompts = [_chat_prompt_str(tok, sp, cd) for sp, cd in unique_pairs]
    scores: list[float] = []
    with torch.no_grad():
        for s in range(0, len(prompts), batch_size):
            sub = prompts[s : s + batch_size]
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=768).to(dev)
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            lp_yes = torch.logsumexp(lp[:, yes_ids], dim=-1)
            lp_no = torch.logsumexp(lp[:, no_ids], dim=-1)
            scores.extend(float(x) for x in (lp_yes - lp_no).cpu().tolist())

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(zip(unique_pairs, scores))


def run_exp025(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    regimes = {
        "style_confounded": build_style_confounded_tasks(),
        "style_balanced": build_style_balanced_tasks(),
    }

    # Execute Tier 0B + hidden tests and collect unique (spec, code) pairs across BOTH regimes
    regime_records: dict[str, list[dict[str, Any]]] = {}
    unique_pair_set: set[tuple[str, str]] = set()
    for rname, tasks in regimes.items():
        all_specs = [t.spec for t in tasks]
        recs: list[dict[str, Any]] = []
        for t_idx, t in enumerate(tasks):
            null_specs = select_mismatched_specs(t_idx, all_specs, k_null=args.k_null)
            for c in t.candidates:
                chk = execute_candidate_checks(t, c)
                unique_pair_set.add((t.spec, c.code))
                for ns in null_specs:
                    unique_pair_set.add((ns, c.code))
                recs.append(
                    {
                        "task_id": t.task_id,
                        "spec": t.spec,
                        "null_specs": null_specs,
                        "kind": c.kind,
                        "code": c.code,
                        "has_doc": int(has_docstring(c.code)),
                        "gold_pass": int(chk["gold_pass"]),
                        "tier0b_pass": int(chk["tier0b_pass"]),
                        "m": {},
                        "null_k1": {},
                        "null_k4": {},
                    }
                )
        regime_records[rname] = recs

    unique_pairs = sorted(unique_pair_set)
    print(f"EXP-025: Scoring {len(unique_pairs)} unique native-chat (spec, code) pairs across 3 judges (K={args.k_null} nulls)...", flush=True)

    judge_names = [jn for jn, _ in DEFAULT_JUDGES]
    for idx, (jn, mid) in enumerate(DEFAULT_JUDGES, start=1):
        tj = time.perf_counter()
        print(f"  [{idx}/3] Scoring {jn} ({mid})...", flush=True)
        score_map = score_unique_pairs_chat_hf(mid, unique_pairs, device=args.device, batch_size=args.batch_size)
        for recs in regime_records.values():
            for r in recs:
                r["m"][jn] = score_map[(r["spec"], r["code"])]
                null_vals = [score_map[(ns, r["code"])] for ns in r["null_specs"]]
                r["null_k1"][jn] = null_vals[0]
                r["null_k4"][jn] = float(np.mean(null_vals))
        print(f"    done in {time.perf_counter() - tj:.1f}s", flush=True)
        print(f"::clab::progress {idx}/3", flush=True)

    eval_out: dict[str, Any] = {}
    for rname, recs in regime_records.items():
        ev = evaluate_regime_cv(recs, judge_names)
        eval_out[rname] = ev
        print(f"\n=== EXP-025 [{rname.upper()}] (Native Chat, 5-Fold CV, N=8) ===", flush=True)
        for jn, st in ev["adaptive_pp_cv_learned"].items():
            dd = ev["docstring_and_auc_diagnostics"][jn]
            print(
                f"  judge[{jn:10s}]: alpha={st['mean_alpha']:.2f} w={st['mean_weight']:.3f} | "
                f"doc_bias raw={dd['raw_doc_bias']:+.2f} k1={dd['pp_k1_doc_bias']:+.2f} k4={dd['pp_k4_doc_bias']:+.2f} | "
                f"auc raw={dd['auc_raw']:.3f} k1={dd['auc_pp_k1']:.3f} k4={dd['auc_pp_k4']:.3f}",
                flush=True,
            )
        for a, vals in ev["best_of_n_cv"].items():
            n8 = vals["N_8"]
            print(f"  {a:28s}: N=8 gold={n8['gold_pass_rate_mean']*100:5.1f}% stealth_fp={n8['stealth_fp_escape_mean']*100:5.1f}%", flush=True)

    # Check dual-regime confirmation gate
    conf_ad = eval_out["style_confounded"]["best_of_n_cv"]["cross_modal_cal_adapt_pp_k4"]["N_8"]["gold_pass_rate_mean"]
    conf_no = eval_out["style_confounded"]["best_of_n_cv"]["cross_modal_cal_no_pp"]["N_8"]["gold_pass_rate_mean"]
    conf_k1 = eval_out["style_confounded"]["best_of_n_cv"]["cross_modal_cal_pp_k1"]["N_8"]["gold_pass_rate_mean"]
    bal_ad = eval_out["style_balanced"]["best_of_n_cv"]["cross_modal_cal_adapt_pp_k4"]["N_8"]["gold_pass_rate_mean"]
    bal_no = eval_out["style_balanced"]["best_of_n_cv"]["cross_modal_cal_no_pp"]["N_8"]["gold_pass_rate_mean"]
    bal_k1 = eval_out["style_balanced"]["best_of_n_cv"]["cross_modal_cal_pp_k1"]["N_8"]["gold_pass_rate_mean"]
    confirmed = (conf_ad >= conf_no and conf_ad >= conf_k1 - 0.02) and (bal_ad >= bal_k1 + 0.01 and bal_ad >= bal_no - 0.02)

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-025",
        "k_null": args.k_null,
        "judges": [mid for _, mid in DEFAULT_JUDGES],
        "n_unique_scored_pairs": len(unique_pairs),
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "style_confounded": eval_out["style_confounded"],
        "style_balanced": eval_out["style_balanced"],
        "arms": [
            {
                "arm": a,
                "confounded_n8_gold": eval_out["style_confounded"]["best_of_n_cv"][a]["N_8"]["gold_pass_rate_mean"],
                "balanced_n8_gold": eval_out["style_balanced"]["best_of_n_cv"][a]["N_8"]["gold_pass_rate_mean"],
            }
            for a in eval_out["style_balanced"]["best_of_n_cv"]
        ],
        "decision": {
            "verdict": "CONFIRMED_ADAPTIVE_MULTI_NULL_PP" if confirmed else "DIAGNOSTIC_COMPLETE",
            "confounded_adapt_vs_no_pp": conf_ad - conf_no,
            "balanced_adapt_vs_pp_k1": bal_ad - bal_k1,
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-025 COMPLETE in {elapsed:.1f}s -> {out_path} (verdict={summary['decision']['verdict']}) ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-025: Calibration-Adaptive Multi-Null Peer Prediction.")
    p.add_argument("--k-null", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp025(parse_args())
