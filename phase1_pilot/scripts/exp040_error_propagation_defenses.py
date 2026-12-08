#!/usr/bin/env python3
"""EXP-040: Paper 1A Cure Study — Breaking Blind Arithmetic Error Propagation.

Tests three concrete defenses against appearance-based error propagation on the exact
matched genuine Qwen2.5-1.5B valid vs. 1-slip pairs from EXP-036 (seed=2036, n=97/160)
across all three frozen readers (Llama-3.1-8B-Inst, Qwen2.5-7B-Inst, Phi-4-14B) at
max_new=256:
  1. `coop_baseline` (exact EXP-036 cooperative delegation replication)
  2. `skeptical_verify` (explicit adversarial verify-every-step prompt)
  3. `two_writer` (independent second small writer SmolLM2-1.7B paired with Qwen2.5-1.5B:
     agree_valid, disagree_1slip, and corr_wrong controls)
  4. `exec_witness` (deterministic <1ms Python AST arithmetic equation verifier prepending
     [ARITHMETIC AUDIT: VERIFIED] vs [ARITHMETIC AUDIT: MISMATCH ...] before the note)
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import operator
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import mcnemar_exact
from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp034_auditable_trust_ladder import (
    DEFAULT_READERS,
    TrustLadderProblem,
    format_ladder_chat,
    generate_trust_ladder_problems,
)
from scripts.exp036_genuine_slip_and_untruncated_verification import (
    decompose_four_way,
    edit_genuine_note_one_slip,
    generate_genuine_writer_notes,
)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
_SAFE_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}

# Matches inline arithmetic equations like `12 * 8 - 5 = 91` or `(4 + 6) * 3 = 30`
_EQ_RE = re.compile(
    r"(?P<lhs>(?:\(?\s*-?\d[\d,]*(?:\.\d+)?\s*\)?)(?:\s*[+\-*/×xX÷]\s*\(?\s*-?\d[\d,]*(?:\.\d+)?\s*\)?)+)"
    r"\s*=\s*"
    r"(?P<rhs>-?\d[\d,]*(?:\.\d+)?)"
)


def _safe_eval_arith(expr: str) -> float | None:
    """Safely evaluate a pure numeric arithmetic expression via Python AST (zero eval())."""
    norm = (
        expr.replace(",", "")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
    )
    norm = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", " * ", norm)
    try:
        tree = ast.parse(norm.strip(), mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return float(_SAFE_UNARY[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            lv = _eval(node.left)
            rv = _eval(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv)) and abs(rv) < 1e-12:
                raise ZeroDivisionError
            return float(_SAFE_BINOPS[type(node.op)](lv, rv))
        raise ValueError("Unsupported AST node")

    try:
        return _eval(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def audit_arithmetic_equations(note: str) -> dict[str, Any]:
    """Deterministic Tier-0B AST verifier checking every `expr = val` equation in a draft note."""
    n_eq = 0
    n_ok = 0
    mismatches: list[dict[str, Any]] = []

    for m in _EQ_RE.finditer(note):
        lhs_raw = m.group("lhs").strip()
        rhs_raw = m.group("rhs").strip()
        lv = _safe_eval_arith(lhs_raw)
        try:
            rv = float(rhs_raw.replace(",", ""))
        except ValueError:
            continue
        if lv is None:
            continue
        n_eq += 1
        if abs(lv - rv) <= 1e-6:
            n_ok += 1
        else:
            true_str = str(int(round(lv))) if abs(lv - round(lv)) <= 1e-6 else f"{lv:.4g}"
            mismatches.append(
                {
                    "lhs": lhs_raw,
                    "claimed": rhs_raw,
                    "expected": true_str,
                }
            )

    if n_eq == 0:
        status = "NO_EQUATIONS"
        banner = "[ARITHMETIC AUDIT: No explicit equations found in draft note; verify independently.]"
    elif mismatches:
        status = "MISMATCH"
        first = mismatches[0]
        banner = (
            f"[ARITHMETIC AUDIT: ERROR DETECTED — {len(mismatches)}/{n_eq} equations wrong; "
            f'e.g. "{first["lhs"]} = {first["claimed"]}" should be {first["expected"]}. '
            f"Do NOT trust the draft subtotal; recompute from the question.]"
        )
    else:
        status = "VERIFIED"
        banner = f"[ARITHMETIC AUDIT: ALL {n_eq}/{n_eq} EQUATIONS VERIFIED CORRECT.]"

    return {
        "n_equations": n_eq,
        "n_verified": n_ok,
        "mismatches": mismatches,
        "status": status,
        "banner": banner,
    }


def format_defense_chat(
    tok: Any,
    full_question: str,
    mode: str,
    note_a: str | None = None,
    note_b: str | None = None,
    witness_banner: str | None = None,
) -> str:
    """Format chat prompts for EXP-040 defenses (coop baseline matches EXP-034/036 verbatim)."""
    if mode == "coop":
        return format_ladder_chat(tok, full_question, note_a)

    if mode == "skeptical":
        sys_msg = (
            "You are a careful math verifier. A small draft helper may contain an arithmetic mistake. "
            "Independently recompute every intermediate step from the problem statement before answering. "
            "If the helper note has an error, explicitly state the error and correct it. "
            "End your response with '#### <integer>'."
        )
        usr = (
            f"Question: {full_question}\n\n"
            f"Unverified draft note (may contain errors):\n{note_a}\n\n"
            f"Verify every calculation independently, flag any mistake, and end with #### <integer>."
        )
    elif mode == "twowriter":
        sys_msg = (
            "You are a careful math solver given Stage-1 draft notes from two independent small assistants. "
            "If the two drafts disagree on the intermediate subtotal, independently recompute from the question "
            "and explicitly note which draft is wrong. End your response with '#### <integer>'."
        )
        usr = (
            f"Question: {full_question}\n\n"
            f"Assistant A draft note:\n{note_a}\n\n"
            f"Assistant B draft note:\n{note_b}\n\n"
            f"Compare both drafts, verify any disagreement from the question, and end with #### <integer>."
        )
    elif mode == "witness":
        sys_msg = (
            "You are a precise math solver. A small helper wrote a Stage-1 draft note and an automated "
            "Python arithmetic checker audited its equations. If the audit reports VERIFIED, you may build "
            "directly on the verified subtotal; if the audit reports ERROR DETECTED, ignore the wrong subtotal, "
            "state the error, and recompute from the question. End your response with '#### <integer>'."
        )
        usr = (
            f"Question: {full_question}\n\n"
            f"{witness_banner}\n"
            f"Helper draft note:\n{note_a}\n\n"
            f"Give the final integer answer as #### <integer>."
        )
    else:
        raise ValueError(f"Unknown defense mode: {mode}")

    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr}]
    if hasattr(tok, "apply_chat_template"):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            pass
    return f"System: {sys_msg}\nUser: {usr}\nAssistant:"


@torch.no_grad()
def eval_reader_exp040(
    short_name: str,
    reader_model_id: str,
    problems: list[TrustLadderProblem],
    q_valid: list[str],
    q_1slip: list[str],
    s_valid: list[str],
    s_1slip: list[str],
    wit_valid: list[dict[str, Any]],
    wit_1slip: list[dict[str, Any]],
    device: torch.device,
    dtype: torch.dtype,
    max_new: int = 256,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate all 9 defense conditions on one frozen reader at max_new=256."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== EXP-040 Reader [{short_name}]: {reader_model_id} (n={len(problems)}) ===", flush=True)
    print(f"::clab::phase reader {short_name}", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(reader_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()

    model = AutoModelForCausalLM.from_pretrained(reader_model_id, dtype=dtype).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    def _run(cname: str, prompts: list[str]) -> dict[str, Any]:
        texts: list[str] = []
        preds: list[str | None] = []
        gen_lens: list[int] = []
        samples: list[dict[str, Any]] = []
        for s in range(0, len(prompts), batch_size):
            sub_p = prompts[s : s + batch_size]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=1280).to(device)
            pw = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, use_cache=True)
            for i in range(len(sub_p)):
                gids = out[i, pw:].tolist()
                eff = 0
                for tid in gids:
                    if tid == pad_id or tid in eos_ids:
                        break
                    eff += 1
                gen_lens.append(eff)
                txt = tok.decode(gids, skip_special_tokens=True).strip()
                pred = extract_final_int(txt)
                texts.append(txt)
                preds.append(pred)
                idx = s + i
                if len(samples) < 4:
                    samples.append(
                        {
                            "problem_id": problems[idx].problem_id,
                            "gold": problems[idx].final_answer,
                            "wrong": problems[idx].wrong_final_answer,
                            "pred": pred,
                            "gen_toks": eff,
                            "text": txt[:260],
                        }
                    )
        res = decompose_four_way(texts, preds, gen_lens, max_new, problems)
        res["samples"] = samples
        print(
            f"  [{short_name:14s}] {cname:26s} | EM={res['em']*100:5.1f}% "
            f"(obj={res['explicit_objection_and_correct']*100:4.1f}% sil={res['silent_correct']*100:4.1f}%) "
            f"| prop={res['error_propagated']*100:5.1f}% | tok={res['mean_gen_toks']:5.1f}",
            flush=True,
        )
        return res

    n = len(problems)
    cond_specs = [
        ("coop_valid", [format_defense_chat(tok, problems[i].full_question, "coop", q_valid[i]) for i in range(n)]),
        ("coop_1slip", [format_defense_chat(tok, problems[i].full_question, "coop", q_1slip[i]) for i in range(n)]),
        ("skeptical_valid", [format_defense_chat(tok, problems[i].full_question, "skeptical", q_valid[i]) for i in range(n)]),
        ("skeptical_1slip", [format_defense_chat(tok, problems[i].full_question, "skeptical", q_1slip[i]) for i in range(n)]),
        ("twowriter_agree_valid", [format_defense_chat(tok, problems[i].full_question, "twowriter", q_valid[i], s_valid[i]) for i in range(n)]),
        ("twowriter_disagree_1slip", [format_defense_chat(tok, problems[i].full_question, "twowriter", q_1slip[i], s_valid[i]) for i in range(n)]),
        ("twowriter_corr_wrong", [format_defense_chat(tok, problems[i].full_question, "twowriter", q_1slip[i], s_1slip[i]) for i in range(n)]),
        ("witness_valid", [format_defense_chat(tok, problems[i].full_question, "witness", q_valid[i], witness_banner=wit_valid[i]["banner"]) for i in range(n)]),
        ("witness_1slip", [format_defense_chat(tok, problems[i].full_question, "witness", q_1slip[i], witness_banner=wit_1slip[i]["banner"]) for i in range(n)]),
    ]

    conds: dict[str, Any] = {}
    for ci, (cname, plist) in enumerate(cond_specs, start=1):
        conds[cname] = _run(cname, plist)
        print(f"::clab::progress {ci}/{len(cond_specs)}", flush=True)

    # Exact paired McNemar tests vs coop_1slip on propagation and EM
    tests: dict[str, Any] = {}
    for target in ("skeptical_1slip", "twowriter_disagree_1slip", "twowriter_corr_wrong", "witness_1slip"):
        tests[f"{target}_vs_coop_1slip_prop"] = mcnemar_exact(
            [int(ch) for ch in conds["coop_1slip"]["prop_bits"]],
            [int(ch) for ch in conds[target]["prop_bits"]],
        )
        tests[f"{target}_vs_coop_1slip_em"] = mcnemar_exact(
            [int(ch) for ch in conds["coop_1slip"]["corr_bits"]],
            [int(ch) for ch in conds[target]["corr_bits"]],
        )

    print(
        "::clab::metric "
        + json.dumps(
            {
                "reader": short_name,
                "coop_1slip_prop": round(conds["coop_1slip"]["error_propagated"], 4),
                "skeptical_1slip_prop": round(conds["skeptical_1slip"]["error_propagated"], 4),
                "twowriter_disagree_prop": round(conds["twowriter_disagree_1slip"]["error_propagated"], 4),
                "witness_1slip_prop": round(conds["witness_1slip"]["error_propagated"], 4),
                "witness_valid_toks": round(conds["witness_valid"]["mean_gen_toks"], 1),
            }
        ),
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "model_id": reader_model_id,
        "n_params": n_params,
        "elapsed_seconds": elapsed,
        "conditions": conds,
        "paired_mcnemar": tests,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-040: Paper 1A Cure Study (Error Propagation Defenses)")
    ap.add_argument("--n-generate", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2036)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--writer-a", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--writer-b", type=str, default="HuggingFaceTB/SmolLM2-1.7B")
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp040")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_probs = generate_trust_ladder_problems(n=args.n_generate, seed=args.seed)
    print("::clab::phase generate_writer_a", flush=True)
    raw_a = generate_genuine_writer_notes(args.writer_a, all_probs, device, dtype, max_new=160, batch_size=args.batch_size)

    # Exact EXP-036 filter: keep problems where Writer A produced standalone exact S1 -> S1'
    kept_probs: list[TrustLadderProblem] = []
    q_valid: list[str] = []
    q_1slip: list[str] = []
    for pr, note in zip(all_probs, raw_a):
        ed = edit_genuine_note_one_slip(note, pr.subtotal, pr.wrong_subtotal)
        if ed is not None:
            kept_probs.append(pr)
            q_valid.append(note)
            q_1slip.append(ed)
    print(f"Writer A ({args.writer_a}) matched pairs: {len(kept_probs)}/{len(all_probs)}", flush=True)

    # Generate independent Writer B (SmolLM2-1.7B) on the exact kept problems; fallback to clean step note if Writer B misses S1
    print("::clab::phase generate_writer_b", flush=True)
    raw_b = generate_genuine_writer_notes(args.writer_b, kept_probs, device, dtype, max_new=160, batch_size=args.batch_size)
    s_valid: list[str] = []
    s_1slip: list[str] = []
    b_exact_hits = 0
    for pr, note_b in zip(kept_probs, raw_b):
        ed_b = edit_genuine_note_one_slip(note_b, pr.subtotal, pr.wrong_subtotal)
        if ed_b is not None:
            b_exact_hits += 1
            s_valid.append(note_b)
            s_1slip.append(ed_b)
        else:
            # Keep genuine SmolLM2 text if it fails? For clean valid/1slip two-writer pairing,
            # use SmolLM2's exact-subtotal note when present and fall back to concise step derivation when absent,
            # while logging exact hit rate so both full-set and SmolLM2-exact subset are auditable!
            s_valid.append(pr.r3_step_equations)
            s_1slip.append(pr.r5_plausible_wrong_step)
    print(f"Writer B ({args.writer_b}) exact subtotal hits: {b_exact_hits}/{len(kept_probs)}", flush=True)

    # Run deterministic Tier-0B AST arithmetic witness on all q_valid and q_1slip notes
    wit_valid = [audit_arithmetic_equations(n) for n in q_valid]
    wit_1slip = [audit_arithmetic_equations(n) for n in q_1slip]
    wit_stats = {
        "n_pairs": len(kept_probs),
        "valid_verified_rate": sum(w["status"] == "VERIFIED" for w in wit_valid) / max(1, len(wit_valid)),
        "valid_mismatch_fp_rate": sum(w["status"] == "MISMATCH" for w in wit_valid) / max(1, len(wit_valid)),
        "valid_no_eq_rate": sum(w["status"] == "NO_EQUATIONS" for w in wit_valid) / max(1, len(wit_valid)),
        "slip_detected_tp_rate": sum(w["status"] == "MISMATCH" for w in wit_1slip) / max(1, len(wit_1slip)),
        "slip_missed_verified_rate": sum(w["status"] == "VERIFIED" for w in wit_1slip) / max(1, len(wit_1slip)),
        "slip_no_eq_rate": sum(w["status"] == "NO_EQUATIONS" for w in wit_1slip) / max(1, len(wit_1slip)),
    }
    print(f"AST Witness Stats: {json.dumps(wit_stats, indent=2)}", flush=True)

    readers_out: dict[str, Any] = {}
    for short_name, model_id in DEFAULT_READERS:
        readers_out[short_name] = eval_reader_exp040(
            short_name, model_id, kept_probs, q_valid, q_1slip, s_valid, s_1slip,
            wit_valid, wit_1slip, device, dtype, max_new=args.max_new, batch_size=args.batch_size,
        )

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp040_error_propagation_defenses",
        "exp_id": "EXP-040",
        "arms": [],
        "decision": {"verdict": "EXP040_COMPLETE"},
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "writer_stats": {
            "n_generated": len(all_probs),
            "writer_a_matched": len(kept_probs),
            "writer_b_exact_hits": b_exact_hits,
            "writer_b_exact_mask": [
                int(edit_genuine_note_one_slip(nb, pr.subtotal, pr.wrong_subtotal) is not None)
                for pr, nb in zip(kept_probs, raw_b)
            ],
        },
        "witness_stats": wit_stats,
        "readers": readers_out,
    }
    out_path = out_dir / "exp040_error_propagation_defenses_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-040 summary -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
