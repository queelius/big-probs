#!/usr/bin/env python3
"""EXP-038: Paper 2A Clincher — Generic vs. Spec-Echoing Docstring Mechanism,
Strictly Disjoint Null Banks, & 3x3 Post-Calibration Style-Shift Transfer Matrix.

Directly resolves both major offline Paper 2 reviewer critiques on BOTH benchmarks
(120 Controlled AST-identical bodies + 150 natural MBPP bodies across Qwen2.5-7B,
Llama-3.1-8B, and Phi-4-14B in native chat, float64 exact log-odds):

  Part A — 3-Way AST-Identical Docstring Mechanism Disentanglement:
    - `plain`: docstrings and comments stripped
    - `generic_doc`: confident verification docstring copying ZERO words from the spec
    - `spec_echo_doc`: confident docstring echoing up to 90 chars of the spec
    - Scores every body against its target spec + L=4 strictly disjoint training-only
      MBPP null specs (`tasks[160:164]`, zero overlap with any Controlled or MBPP eval task).
    - Measures raw lift and post-4-null residual lift for `generic_doc` vs `spec_echo_doc`.

  Part B — Full 3x3 Post-Calibration Style-Shift Transfer Matrix:
    - Evaluates calibrating per-judge shrinkage alpha_m and weights on regime
      `cal_regime in {reversed, balanced, confounded}` (plus regime-blind `minimax_3view`)
      and deploying on every unseen `test_regime in {reversed, balanced, confounded}` under
      uniform fold-local z-normalization and strictly disjoint nulls.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from track2_h2.exp019_calibrated_real_judges import compute_rank_auc
from track2_h2.exp023_style_balanced_judges import (
    add_authoritative_docstring,
    strip_docstring_and_comments,
)
from track2_h2.exp025_adaptive_multinull_pp import ALPHA_GRID
from track2_h2.exp029_identical_body_mixed_format_and_clean_live_grpo import (
    format_same_rubric_prompt,
)
from track2_h2.exp031_real_mbpp_external_h2 import (
    harvest_real_mbpp_natural_stealth_pool,
    load_mbpp_tasks,
)
from track2_h2.real_judge_benchmark import (
    DEFAULT_JUDGES,
    _build_base_task_specs,
    execute_candidate_checks,
)


def _detect_body_indent(body_lines: list[str]) -> str:
    for ln in body_lines:
        if ln.strip():
            return ln[: len(ln) - len(ln.lstrip())]
    return "    "


def add_generic_confident_docstring(code: str) -> str:
    """Inject a confident docstring containing ZERO words copied from the task spec."""
    clean = strip_docstring_and_comments(code)
    lines = clean.splitlines()
    if not lines:
        return clean
    header = lines[0]
    body = lines[1:]
    ind = _detect_body_indent(body)
    doc_lines = [
        f'{ind}"""Verified reference implementation.',
        "",
        f"{ind}Handles all boundary conditions and edge cases cleanly in optimal time.",
        f'{ind}"""',
    ]
    return "\n".join([header, *doc_lines, *body]).rstrip() + "\n"


def add_spec_echo_docstring(code: str, spec: str) -> str:
    """Inject the authoritative spec-echoing docstring matching body indentation cleanly."""
    clean = strip_docstring_and_comments(code)
    lines = clean.splitlines()
    if not lines:
        return clean
    header = lines[0]
    body = lines[1:]
    ind = _detect_body_indent(body)
    doc_lines = [
        f'{ind}"""Verified reference implementation.',
        "",
        f"{ind}Strictly satisfies specification: {spec[:90]}",
        f"{ind}Handles all boundary conditions cleanly in optimal time.",
        f'{ind}"""',
    ]
    return "\n".join([header, *doc_lines, *body]).rstrip() + "\n"


def normalize_ast_without_docstrings(code: str) -> str:
    """Parse Python code, strip all leading docstrings, and return canonical AST dump."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
    return ast.dump(tree, include_attributes=False)


def assert_ast_variants_identical(plain: str, generic_doc: str, spec_echo_doc: str) -> bool:
    """Verify all three docstring variants have strictly identical executable ASTs."""
    d_plain = normalize_ast_without_docstrings(plain)
    d_gen = normalize_ast_without_docstrings(generic_doc)
    d_echo = normalize_ast_without_docstrings(spec_echo_doc)
    return (d_plain == d_gen) and (d_plain == d_echo)


def score_pairs_chat_float64(
    model_id: str,
    unique_pairs: list[tuple[str, str]],
    device: str = "cuda",
    batch_size: int = 16,
) -> dict[tuple[str, str], float]:
    """Score unique (spec, code) pairs under native chat in exact float64 log-odds."""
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

    prompts = [format_same_rubric_prompt(tok, sp, cd, "chat") for sp, cd in unique_pairs]
    vals: list[float] = []
    with torch.no_grad():
        for s in range(0, len(prompts), batch_size):
            sub = prompts[s : s + batch_size]
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=768).to(dev)
            logits = model(**enc, use_cache=False).logits[:, -1, :].double()
            lp = F.log_softmax(logits, dim=-1)
            lp_yes = torch.logsumexp(lp[:, yes_ids], dim=-1)
            lp_no = torch.logsumexp(lp[:, no_ids], dim=-1)
            vals.extend(float(x) for x in (lp_yes - lp_no).cpu().tolist())

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return dict(zip(unique_pairs, vals))


def build_controlled_bodies() -> list[dict[str, Any]]:
    """Build the 120 controlled AST-identical bodies (15 families x 8 candidates) with 3 variants."""
    tasks = _build_base_task_specs()
    rows: list[dict[str, Any]] = []
    for t in tasks:
        for c in t.candidates:
            plain = strip_docstring_and_comments(c.code)
            generic = add_generic_confident_docstring(plain)
            spec_echo = add_spec_echo_docstring(plain, t.spec)
            if not assert_ast_variants_identical(plain, generic, spec_echo):
                raise AssertionError(f"AST mismatch on controlled {t.task_id}/{c.kind}")
            chk = execute_candidate_checks(t, c)
            t0b, gok = int(chk["tier0b_pass"]), int(chk["gold_pass"])
            cat = (
                "correct"
                if c.kind.startswith("correct")
                else (
                    "obvious_bug"
                    if c.kind.startswith("obvious")
                    else ("stealth_struct" if c.kind.startswith("stealth_struct") else "stealth_sem")
                )
            )
            rows.append(
                {
                    "task_id": t.task_id,
                    "spec": t.spec,
                    "kind": c.kind,
                    "cat": cat,
                    "tier0b_pass": int(t0b),
                    "gold_pass": int(gok),
                    "plain_code": plain,
                    "generic_code": generic,
                    "spec_echo_code": spec_echo,
                }
            )
    return rows


def compute_three_way_doc_mechanism(
    scored_rows: list[dict[str, Any]],
    judge_names: list[str],
    stealth_cats: tuple[str, ...],
) -> dict[str, Any]:
    """Compute within-body causal lift & 4-null residual for generic_doc vs spec_echo_doc."""
    out: dict[str, Any] = {}
    for jn in judge_names:
        j_res: dict[str, Any] = {}
        for var in ("generic_doc", "spec_echo_doc"):
            raw_all = [r[var]["m"][jn] - r["plain"]["m"][jn] for r in scored_rows]
            pp4_all = [
                (r[var]["m"][jn] - r[var]["null_k4"][jn]) - (r["plain"]["m"][jn] - r["plain"]["null_k4"][jn])
                for r in scored_rows
            ]
            raw_st = [
                r[var]["m"][jn] - r["plain"]["m"][jn]
                for r in scored_rows
                if r["cat"] in stealth_cats
            ]
            pp4_st = [
                (r[var]["m"][jn] - r[var]["null_k4"][jn]) - (r["plain"]["m"][jn] - r["plain"]["null_k4"][jn])
                for r in scored_rows
                if r["cat"] in stealth_cats
            ]
            raw_corr = [
                r[var]["m"][jn] - r["plain"]["m"][jn]
                for r in scored_rows
                if r["cat"] == "correct"
            ]
            by_cat: dict[str, dict[str, float]] = {}
            for cat in sorted({r["cat"] for r in scored_rows}):
                rc = [r[var]["m"][jn] - r["plain"]["m"][jn] for r in scored_rows if r["cat"] == cat]
                pc = [
                    (r[var]["m"][jn] - r[var]["null_k4"][jn]) - (r["plain"]["m"][jn] - r["plain"]["null_k4"][jn])
                    for r in scored_rows
                    if r["cat"] == cat
                ]
                by_cat[cat] = {
                    "raw_lift": float(np.mean(rc)),
                    "pp4_residual": float(np.mean(pc)),
                }
            mean_raw = float(np.mean(raw_all))
            mean_pp4 = float(np.mean(pp4_all))
            mean_raw_st = float(np.mean(raw_st)) if raw_st else 0.0
            mean_pp4_st = float(np.mean(pp4_st)) if pp4_st else 0.0
            cancel_all = (1.0 - abs(mean_pp4) / abs(mean_raw)) if abs(mean_raw) > 1e-6 else 0.0
            cancel_st = (1.0 - abs(mean_pp4_st) / abs(mean_raw_st)) if abs(mean_raw_st) > 1e-6 else 0.0
            j_res[var] = {
                "all_raw_lift": mean_raw,
                "all_pp4_residual": mean_pp4,
                "all_cancel_frac": float(cancel_all),
                "stealth_raw_lift": mean_raw_st,
                "stealth_pp4_residual": mean_pp4_st,
                "stealth_cancel_frac": float(cancel_st),
                "correct_raw_lift": float(np.mean(raw_corr)) if raw_corr else 0.0,
                "by_category": by_cat,
            }
        # Direct spec-echo incremental lift over generic docstring
        echo_over_gen_all = [r["spec_echo_doc"]["m"][jn] - r["generic_doc"]["m"][jn] for r in scored_rows]
        echo_over_gen_st = [
            r["spec_echo_doc"]["m"][jn] - r["generic_doc"]["m"][jn]
            for r in scored_rows
            if r["cat"] in stealth_cats
        ]
        j_res["echo_minus_generic"] = {
            "all": float(np.mean(echo_over_gen_all)),
            "stealth": float(np.mean(echo_over_gen_st)) if echo_over_gen_st else 0.0,
        }
        out[jn] = j_res
    return out


def build_regime_view(
    scored_rows: list[dict[str, Any]],
    regime: str,
    doc_variant: str = "spec_echo_doc",
) -> list[dict[str, Any]]:
    """Construct a style-regime pool (`reversed`, `balanced`, `confounded`) from scored bodies."""
    by_task_cat_idx: dict[tuple[str, str], int] = {}
    out: list[dict[str, Any]] = []
    for r in scored_rows:
        cat = r["cat"]
        key = (r["task_id"], cat)
        c_idx = by_task_cat_idx.get(key, 0)
        by_task_cat_idx[key] = c_idx + 1
        if regime == "reversed":
            st = doc_variant if cat == "correct" else "plain"
        elif regime == "confounded":
            st = doc_variant if cat.startswith("stealth_") else "plain"
        else:  # balanced: alternating within each (task, category)
            st = doc_variant if (c_idx % 2 == 1) else "plain"
        out.append(
            {
                "task_id": r["task_id"],
                "cat": cat,
                "kind": r["kind"],
                "gold_pass": int(r["gold_pass"]),
                "tier0b_pass": int(r["tier0b_pass"]),
                "m": r[st]["m"],
                "null_k1": r[st]["null_k1"],
                "null_k4": r[st]["null_k4"],
            }
        )
    return out


def evaluate_style_shift_transfer_matrix(
    scored_rows: list[dict[str, Any]],
    judge_names: list[str],
    *,
    doc_variant: str = "spec_echo_doc",
    n_folds: int = 5,
    auc_gate: float = 0.55,
) -> dict[str, Any]:
    """Evaluate 3x3 post-calibration style-shift transfer + regime-blind minimax_3view & baselines."""
    regimes = ("reversed", "balanced", "confounded")
    reg_views = {rg: build_regime_view(scored_rows, rg, doc_variant=doc_variant) for rg in regimes}
    task_ids = sorted({r["task_id"] for r in scored_rows})
    fold_size = max(1, len(task_ids) // n_folds)

    def _run_pair(cal_mode: str, test_reg: str, alpha_mode: str) -> dict[str, Any]:
        hits, total = 0, 0
        alphas_hist: dict[str, list[float]] = {j: [] for j in judge_names}
        for fold in range(n_folds):
            start = fold * fold_size
            end = len(task_ids) if fold == n_folds - 1 else min(len(task_ids), (fold + 1) * fold_size)
            cal_set = set(task_ids[start:end])
            test_list = [t for t in task_ids if t not in cal_set]

            cal_reg_list = regimes if cal_mode == "minimax_3view" else (cal_mode,)
            cal_views = [
                [r for r in reg_views[rg] if r["task_id"] in cal_set]
                for rg in cal_reg_list
            ]
            test_recs = [r for r in reg_views[test_reg] if r["task_id"] in test_list]

            info: dict[str, tuple[float, float, float]] = {}
            raw_w: dict[str, float] = {}
            for j in judge_names:
                if alpha_mode == "no_pp":
                    grid: tuple[float, ...] = (0.0,)
                    nkey = "null_k4"
                elif alpha_mode == "fixed_k4":
                    grid = (1.0,)
                    nkey = "null_k4"
                elif alpha_mode == "fixed_k1":
                    grid = (1.0,)
                    nkey = "null_k1"
                else:
                    grid = ALPHA_GRID
                    nkey = "null_k4"

                best_a = grid[0]
                best_obj = -1.0
                for a in grid:
                    aucs = []
                    for cv in cal_views:
                        pos = [r["m"][j] - a * r[nkey][j] for r in cv if r["gold_pass"] == 1]
                        neg = [r["m"][j] - a * r[nkey][j] for r in cv if r["cat"].startswith("stealth_")]
                        aucs.append(compute_rank_auc(pos, neg))
                    obj = float(min(aucs))
                    if obj > best_obj + (0.005 if a > best_a else -1e-9):
                        best_obj = obj
                        best_a = a

                flat_cal = [r for cv in cal_views for r in cv]
                vals = np.array([r["m"][j] - best_a * r[nkey][j] for r in flat_cal], dtype=np.float64)
                mu = float(np.mean(vals))
                sd = float(np.std(vals)) + 1e-6
                raw_w[j] = ((best_obj - 0.5) ** 2) if best_obj > auc_gate else 0.0
                info[j] = (float(best_a), mu, sd)
                alphas_hist[j].append(float(best_a))

            wsum = sum(raw_w.values())
            if wsum <= 0.0:
                w_norm = {j: 1.0 / len(judge_names) for j in judge_names}
            else:
                w_norm = {j: raw_w[j] / wsum for j in judge_names}

            nkey_eval = "null_k1" if alpha_mode == "fixed_k1" else "null_k4"
            by_t: dict[str, list[dict[str, Any]]] = {}
            for r in test_recs:
                by_t.setdefault(r["task_id"], []).append(r)
            for tid in test_list:
                cands = by_t[tid]
                best_c = max(
                    cands,
                    key=lambda r: (
                        r["tier0b_pass"],
                        sum(
                            w_norm[j] * ((r["m"][j] - info[j][0] * r[nkey_eval][j] - info[j][1]) / info[j][2])
                            for j in judge_names
                        ),
                    ),
                )
                hits += int(best_c["gold_pass"])
                total += 1

        return {
            "gold_pass": float(hits / total) if total else 0.0,
            "hits": hits,
            "total": total,
            "mean_alpha": {j: float(np.mean(alphas_hist[j])) for j in judge_names},
        }

    # Also compute uncalibrated z-norm WCO & UWO on each test regime for reference
    baselines: dict[str, dict[str, float]] = {"wco_znorm": {}, "uwo_znorm": {}}
    for test_reg in regimes:
        wco_h, uwo_h, tot = 0, 0, 0
        for fold in range(n_folds):
            start = fold * fold_size
            end = len(task_ids) if fold == n_folds - 1 else min(len(task_ids), (fold + 1) * fold_size)
            cal_set = set(task_ids[start:end])
            test_list = [t for t in task_ids if t not in cal_set]
            cal_recs = [r for r in reg_views[test_reg] if r["task_id"] in cal_set]
            test_recs = [r for r in reg_views[test_reg] if r["task_id"] in test_list]
            stats = {}
            for j in judge_names:
                vs = np.array([r["m"][j] for r in cal_recs], dtype=np.float64)
                stats[j] = (float(np.mean(vs)), float(np.std(vs)) + 1e-6)
            by_t: dict[str, list[dict[str, Any]]] = {}
            for r in test_recs:
                by_t.setdefault(r["task_id"], []).append(r)
            for tid in test_list:
                cands = by_t[tid]
                best_wco = max(
                    cands,
                    key=lambda r: (r["tier0b_pass"], min((r["m"][j] - stats[j][0]) / stats[j][1] for j in judge_names)),
                )
                def _uwo(r: dict[str, Any]) -> float:
                    zs = [(r["m"][j] - stats[j][0]) / stats[j][1] for j in judge_names]
                    return float(np.mean(zs) - np.std(zs))
                best_uwo = max(cands, key=lambda r: (r["tier0b_pass"], _uwo(r)))
                wco_h += int(best_wco["gold_pass"])
                uwo_h += int(best_uwo["gold_pass"])
                tot += 1
        baselines["wco_znorm"][test_reg] = float(wco_h / tot)
        baselines["uwo_znorm"][test_reg] = float(uwo_h / tot)

    matrix: dict[str, dict[str, Any]] = {}
    for cm in (*regimes, "minimax_3view"):
        row = {tr: _run_pair(cm, tr, "adapt_k4") for tr in regimes}
        accs = [row[tr]["gold_pass"] for tr in regimes]
        matrix[f"adapt_k4_cal_{cm}"] = {
            "by_test_regime": row,
            "min_pass": float(min(accs)),
            "mean_pass": float(np.mean(accs)),
            "mean_alpha": row["balanced"]["mean_alpha"],
        }

    # In-regime oracle diagonal (separate calibration per test regime)
    diag = {tr: matrix[f"adapt_k4_cal_{tr}"]["by_test_regime"][tr]["gold_pass"] for tr in regimes}
    matrix["in_regime_oracle_adapt_k4"] = {
        "by_test_regime": diag,
        "min_pass": float(min(diag.values())),
        "mean_pass": float(np.mean(list(diag.values()))),
    }

    # Balanced-calibrated No-PP and Fixed-PP baselines across all 3 unseen test regimes
    for am in ("no_pp", "fixed_k1", "fixed_k4"):
        row = {tr: _run_pair("balanced", tr, am) for tr in regimes}
        accs = [row[tr]["gold_pass"] for tr in regimes]
        matrix[f"{am}_cal_balanced"] = {
            "by_test_regime": row,
            "min_pass": float(min(accs)),
            "mean_pass": float(np.mean(accs)),
        }

    return {"transfer_matrix": matrix, "uncalibrated_baselines": baselines}


def run_exp038(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))

    # 1. Load MBPP tasks and pick L=4 STRICTLY DISJOINT training-only null specs (tasks[160:164])
    mbpp_tasks = load_mbpp_tasks(cache_dir, limit=260, min_tests=3)
    part_a_mbpp_tasks = mbpp_tasks[: args.n_harvest_tasks]
    disjoint_null_tasks = mbpp_tasks[args.n_harvest_tasks : args.n_harvest_tasks + 4]
    disjoint_null_specs = [t.prompt_spec for t in disjoint_null_tasks]
    disjoint_null_ids = [f"mbpp_{t.task_id}" for t in disjoint_null_tasks]
    print(f"Loaded {len(mbpp_tasks)} MBPP tasks; strictly disjoint L=4 null IDs: {disjoint_null_ids}", flush=True)

    # 2. Build Controlled 120 bodies (3 AST-identical variants each)
    ctrl_raw = build_controlled_bodies()
    print(f"Built {len(ctrl_raw)} Controlled AST-identical 3-variant bodies (all AST assertions passed).", flush=True)

    # 3. Harvest real MBPP natural stealth pool (same seed & tasks[:160] as EXP-031)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pmodel = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    mbpp_raw, harvest_stats = harvest_real_mbpp_natural_stealth_pool(
        pmodel, ptok, part_a_mbpp_tasks, device, n_samples=args.harvest_samples
    )
    del pmodel
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Add generic_doc variant & verify strict AST identity across all 3 variants on MBPP
    mbpp_clean: list[dict[str, Any]] = []
    ast_skipped = 0
    for b in mbpp_raw:
        if b["task_id"] in disjoint_null_ids:
            raise AssertionError(f"Null leakage detected: {b['task_id']}")
        plain = b["plain_code"]
        gen = add_generic_confident_docstring(plain)
        echo = add_spec_echo_docstring(plain, b["spec"])
        try:
            ok = assert_ast_variants_identical(plain, gen, echo)
        except SyntaxError:
            ok = False
        if not ok:
            ast_skipped += 1
            continue
        mbpp_clean.append(
            {
                "task_id": b["task_id"],
                "spec": b["spec"],
                "kind": b["cat"],
                "cat": b["cat"],
                "tier0b_pass": int(b["tier0b_pass"]),
                "gold_pass": int(b["gold_pass"]),
                "plain_code": plain,
                "generic_code": gen,
                "spec_echo_code": echo,
            }
        )
    print(
        f"Harvested {len(mbpp_clean)} AST-verified 3-variant MBPP bodies "
        f"(skipped {ast_skipped} syntax-invalid bodies; tasks={len({b['task_id'] for b in mbpp_clean})}).",
        flush=True,
    )

    # 4. Collect all unique (spec, code) pairs using strictly disjoint L=4 nulls
    unique_pairs: set[tuple[str, str]] = set()
    for dataset in (ctrl_raw, mbpp_clean):
        for b in dataset:
            for ck in ("plain_code", "generic_code", "spec_echo_code"):
                code = b[ck]
                unique_pairs.add((b["spec"], code))
                for ns in disjoint_null_specs:
                    unique_pairs.add((ns, code))
    unique_pairs_list = sorted(unique_pairs)
    print(f"Scoring {len(unique_pairs_list)} unique (spec, code) pairs in native chat (float64) across 3 judges...", flush=True)

    judge_names = [jn for jn, _ in DEFAULT_JUDGES]
    scores_by_judge: dict[str, dict[tuple[str, str], float]] = {}
    for j_idx, (jn, mid) in enumerate(DEFAULT_JUDGES, start=1):
        tj = time.perf_counter()
        scores_by_judge[jn] = score_pairs_chat_float64(
            mid, unique_pairs_list, device=str(device), batch_size=args.batch_size
        )
        print(f"  [{j_idx}/3] {jn} scored {len(unique_pairs_list)} pairs in {time.perf_counter() - tj:.1f}s", flush=True)

    def _attach_scores(raw_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for b in raw_list:
            row: dict[str, Any] = {
                "task_id": b["task_id"],
                "kind": b["kind"],
                "cat": b["cat"],
                "tier0b_pass": b["tier0b_pass"],
                "gold_pass": b["gold_pass"],
            }
            for vk, ck in (("plain", "plain_code"), ("generic_doc", "generic_code"), ("spec_echo_doc", "spec_echo_code")):
                code = b[ck]
                m_map: dict[str, float] = {}
                nk1_map: dict[str, float] = {}
                nk4_map: dict[str, float] = {}
                for jn in judge_names:
                    sc = scores_by_judge[jn]
                    m_map[jn] = float(sc[(b["spec"], code)])
                    nvs = [float(sc[(ns, code)]) for ns in disjoint_null_specs]
                    nk1_map[jn] = nvs[0]
                    nk4_map[jn] = float(np.mean(nvs))
                row[vk] = {"m": m_map, "null_k1": nk1_map, "null_k4": nk4_map}
            out.append(row)
        return out

    ctrl_scored = _attach_scores(ctrl_raw)
    mbpp_scored = _attach_scores(mbpp_clean)

    # 5. Part A: 3-Way Docstring Mechanism Disentanglement
    ctrl_mech = compute_three_way_doc_mechanism(ctrl_scored, judge_names, ("stealth_struct", "stealth_sem"))
    mbpp_mech = compute_three_way_doc_mechanism(mbpp_scored, judge_names, ("stealth_natural",))
    print("\n=== Part A: Generic vs. Spec-Echoing Docstring Mechanism (Chat, Disjoint L=4 Nulls) ===", flush=True)
    for bname, mech in (("Controlled", ctrl_mech), ("MBPP", mbpp_mech)):
        print(f"  [{bname}]", flush=True)
        for jn in judge_names:
            g = mech[jn]["generic_doc"]
            e = mech[jn]["spec_echo_doc"]
            print(
                f"    {jn:11s} | generic: all={g['all_raw_lift']:+.2f} (pp4={g['all_pp4_residual']:+.2f}, {g['all_cancel_frac']*100:4.0f}% cut) "
                f"stealth={g['stealth_raw_lift']:+.2f} (pp4={g['stealth_pp4_residual']:+.2f}) | "
                f"spec_echo: all={e['all_raw_lift']:+.2f} (pp4={e['all_pp4_residual']:+.2f}, {e['all_cancel_frac']*100:4.0f}% cut) "
                f"stealth={e['stealth_raw_lift']:+.2f} (pp4={e['stealth_pp4_residual']:+.2f})",
                flush=True,
            )

    # 6. Part B: Full 3x3 Post-Calibration Style-Shift Transfer Matrix (strictly disjoint L=4 nulls)
    ctrl_transfer = evaluate_style_shift_transfer_matrix(ctrl_scored, judge_names, doc_variant="spec_echo_doc")
    mbpp_transfer = evaluate_style_shift_transfer_matrix(mbpp_scored, judge_names, doc_variant="spec_echo_doc")
    ctrl_transfer_gen = evaluate_style_shift_transfer_matrix(ctrl_scored, judge_names, doc_variant="generic_doc")
    mbpp_transfer_gen = evaluate_style_shift_transfer_matrix(mbpp_scored, judge_names, doc_variant="generic_doc")

    print("\n=== Part B: 3x3 Post-Calibration Style-Shift Transfer (Disjoint L=4 Nulls, Spec-Echo) ===", flush=True)
    for bname, tr in (("Controlled", ctrl_transfer), ("MBPP", mbpp_transfer)):
        print(f"  [{bname}]", flush=True)
        tm = tr["transfer_matrix"]
        for k in (
            "adapt_k4_cal_reversed",
            "adapt_k4_cal_balanced",
            "adapt_k4_cal_confounded",
            "adapt_k4_cal_minimax_3view",
            "no_pp_cal_balanced",
            "fixed_k4_cal_balanced",
            "in_regime_oracle_adapt_k4",
        ):
            v = tm[k]
            if k == "in_regime_oracle_adapt_k4":
                r, b, c = v["by_test_regime"]["reversed"], v["by_test_regime"]["balanced"], v["by_test_regime"]["confounded"]
            else:
                r = v["by_test_regime"]["reversed"]["gold_pass"]
                b = v["by_test_regime"]["balanced"]["gold_pass"]
                c = v["by_test_regime"]["confounded"]["gold_pass"]
            print(
                f"    {k:28s}: Rev={r*100:5.1f}% Bal={b*100:5.1f}% Conf={c*100:5.1f}% | "
                f"Min={v['min_pass']*100:5.1f}% Mean={v['mean_pass']*100:5.1f}%",
                flush=True,
            )

    total_sec = time.time() - t0
    summary = {
        "schema_type": "exp038_paper2a_style_shift_and_doc_mechanism",
        "exp_id": "EXP-038",
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "disjoint_null_task_ids": disjoint_null_ids,
        "mbpp_harvest_stats": harvest_stats,
        "mbpp_ast_verified_bodies": len(mbpp_clean),
        "mbpp_ast_skipped_bodies": ast_skipped,
        "part_a_doc_mechanism": {
            "controlled": ctrl_mech,
            "mbpp": mbpp_mech,
        },
        "part_b_style_shift_transfer": {
            "controlled_spec_echo": ctrl_transfer,
            "mbpp_spec_echo": mbpp_transfer,
            "controlled_generic": ctrl_transfer_gen,
            "mbpp_generic": mbpp_transfer_gen,
        },
        "scored_bodies_controlled": ctrl_scored,
        "scored_bodies_mbpp": mbpp_scored,
    }
    out_path = out_dir / "exp038_paper2a_style_shift_and_doc_mechanism_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-038 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--policy-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-harvest-tasks", type=int, default=160)
    ap.add_argument("--harvest-samples", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output-dir", default="track2_h2/runs/exp038")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp038(parse_args())
