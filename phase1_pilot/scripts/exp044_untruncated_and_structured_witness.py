#!/usr/bin/env python3
"""EXP-044: Paper 1A Cure Clincher — Untruncated 512-Token Budget & Equation-Structured Writer
with <1 ms Python AST Arithmetic Witness across Llama-3.1-8B, Qwen2.5-7B, and Phi-4-14B.

Resolves both open reviewer questions from EXP-040:
  - Part A: Re-evaluates the exact EXP-040 genuine Qwen2.5-1.5B notes (seed=2036, n=97) at
    generous `max_new=512` (zero truncation confound) across coop, skeptical, and AST witness,
    plus stratified metrics on VERIFIED vs NO_EQUATIONS items.
  - Part B: Prompts Qwen2.5-1.5B to write explicit step equations (`Step: expr = val`), filters
    exact standalone S1 -> S1' pairs, and tests whether higher AST witness coverage lets Phi-4
    achieve both ~95%+ valid EM and ~90%+ 1-slip EM while preserving fast decode length.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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

from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp034_auditable_trust_ladder import (
    DEFAULT_READERS,
    TrustLadderProblem,
    generate_trust_ladder_problems,
)
from scripts.exp036_genuine_slip_and_untruncated_verification import (
    decompose_four_way,
    edit_genuine_note_one_slip,
    generate_genuine_writer_notes,
)
from scripts.exp040_error_propagation_defenses import (
    audit_arithmetic_equations,
    format_defense_chat,
)


def mcnemar_exact_bits(a_bits: str, b_bits: str) -> dict[str, Any]:
    a1b0 = sum(1 for a, b in zip(a_bits, b_bits) if a == "1" and b == "0")
    a0b1 = sum(1 for a, b in zip(a_bits, b_bits) if a == "0" and b == "1")
    n = a1b0 + a0b1
    if n == 0:
        return {"n": len(a_bits), "a1_b0": 0, "a0_b1": 0, "p_two_sided": 1.0}
    k = min(a1b0, a0b1)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"n": len(a_bits), "a1_b0": a1b0, "a0_b1": a0b1, "p_two_sided": p}


@torch.no_grad()
def generate_structured_equation_notes(
    writer_model_id: str,
    problems: list[TrustLadderProblem],
    device: torch.device,
    dtype: torch.dtype,
    max_new: int = 160,
    batch_size: int = 16,
) -> list[str]:
    """Generate genuine Stage-1 notes from Qwen2.5-1.5B prompted to emit explicit `expr = val` step equations."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Generating equation-structured Stage-1 notes with {writer_model_id} (n={len(problems)}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(writer_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)
    model = AutoModelForCausalLM.from_pretrained(writer_model_id, dtype=dtype).to(device)
    model.eval()

    fewshot = (
        "Question: Alex buys 3 packs of 5 pens, gives away 4 pens, and buys 2 packs of 6 pens. "
        "What is the intermediate subtotal?\n"
        "Show each arithmetic step as an equation `a op b = c`:\n"
        "Step 1: 3 * 5 = 15\n"
        "Step 2: 15 - 4 = 11\n"
        "Step 3: 2 * 6 = 12\n"
        "Step 4: 11 + 12 = 23\n"
        "Subtotal = 23.\n\n"
    )
    prompts = [
        f"{fewshot}Question: {p.stage1_text} What is the intermediate subtotal?\n"
        f"Show each arithmetic step as an equation `a op b = c`:\nStep 1:"
        for p in problems
    ]
    notes: list[str] = []
    for s in range(0, len(prompts), batch_size):
        sub = prompts[s : s + batch_size]
        enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        pw = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, use_cache=True)
        for i in range(len(sub)):
            txt = tok.decode(out[i, pw:].tolist(), skip_special_tokens=True).strip()
            # Keep only up to first blank line / next Question
            txt = txt.split("\nQuestion:")[0].split("\n\n")[0].strip()
            notes.append("Step 1: " + txt)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return notes


@torch.no_grad()
def eval_suite_512(
    model: Any,
    tok: Any,
    short_name: str,
    suite_label: str,
    problems: list[TrustLadderProblem],
    valid_notes: list[str],
    slip_notes: list[str],
    wit_valid: list[dict[str, Any]],
    wit_slip: list[dict[str, Any]],
    device: torch.device,
    max_new: int = 512,
    batch_size: int = 16,
) -> dict[str, Any]:
    pad_id = int(tok.pad_token_id)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()

    def _run(cname: str, prompts: list[str], wit_list: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        texts, preds, gen_lens = [], [], []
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
                texts.append(txt)
                preds.append(extract_final_int(txt))
        res = decompose_four_way(texts, preds, gen_lens, max_new, problems)
        if wit_list is not None:
            # Stratify EM, propagation, and decode length by AST witness status
            by_st: dict[str, Any] = {}
            for st_name in ("VERIFIED", "MISMATCH", "NO_EQUATIONS"):
                idxs = [i for i, w in enumerate(wit_list) if w["status"] == st_name]
                if idxs:
                    by_st[st_name] = {
                        "n": len(idxs),
                        "em": sum(int(res["corr_bits"][i]) for i in idxs) / len(idxs),
                        "error_propagated": sum(int(res["prop_bits"][i]) for i in idxs) / len(idxs),
                        "mean_gen_toks": sum(gen_lens[i] for i in idxs) / len(idxs),
                    }
            res["by_witness_status"] = by_st
        print(
            f"  [{short_name:14s} | {suite_label:10s}] {cname:16s} | EM={res['em']*100:5.1f}% "
            f"| prop={res['error_propagated']*100:5.1f}% | trunc={res['truncation_rate']*100:4.1f}% "
            f"| tok={res['mean_gen_toks']:5.1f}",
            flush=True,
        )
        return res

    n = len(problems)
    conds = {
        "coop_valid": _run("coop_valid", [format_defense_chat(tok, problems[i].full_question, "coop", valid_notes[i]) for i in range(n)]),
        "coop_1slip": _run("coop_1slip", [format_defense_chat(tok, problems[i].full_question, "coop", slip_notes[i]) for i in range(n)]),
        "skeptical_valid": _run("skeptical_valid", [format_defense_chat(tok, problems[i].full_question, "skeptical", valid_notes[i]) for i in range(n)]),
        "skeptical_1slip": _run("skeptical_1slip", [format_defense_chat(tok, problems[i].full_question, "skeptical", slip_notes[i]) for i in range(n)]),
        "witness_valid": _run("witness_valid", [format_defense_chat(tok, problems[i].full_question, "witness", valid_notes[i], witness_banner=wit_valid[i]["banner"]) for i in range(n)], wit_valid),
        "witness_1slip": _run("witness_1slip", [format_defense_chat(tok, problems[i].full_question, "witness", slip_notes[i], witness_banner=wit_slip[i]["banner"]) for i in range(n)], wit_slip),
    }
    tests = {
        "witness_vs_coop_1slip_em": mcnemar_exact_bits(conds["coop_1slip"]["corr_bits"], conds["witness_1slip"]["corr_bits"]),
        "witness_vs_coop_1slip_prop": mcnemar_exact_bits(conds["coop_1slip"]["prop_bits"], conds["witness_1slip"]["prop_bits"]),
        "skeptical_vs_coop_1slip_em": mcnemar_exact_bits(conds["coop_1slip"]["corr_bits"], conds["skeptical_1slip"]["corr_bits"]),
        "witness_vs_skeptical_valid_em": mcnemar_exact_bits(conds["skeptical_valid"]["corr_bits"], conds["witness_valid"]["corr_bits"]),
    }
    return {"conditions": conds, "paired_mcnemar": tests}


def _witness_summary(wv: list[dict[str, Any]], ws: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(wv))
    return {
        "n_pairs": len(wv),
        "valid_verified_rate": sum(w["status"] == "VERIFIED" for w in wv) / n,
        "valid_mismatch_fp_rate": sum(w["status"] == "MISMATCH" for w in wv) / n,
        "valid_no_eq_rate": sum(w["status"] == "NO_EQUATIONS" for w in wv) / n,
        "slip_detected_tp_rate": sum(w["status"] == "MISMATCH" for w in ws) / n,
        "slip_missed_verified_rate": sum(w["status"] == "VERIFIED" for w in ws) / n,
        "slip_no_eq_rate": sum(w["status"] == "NO_EQUATIONS" for w in ws) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-044: Untruncated 512-tok & Structured-Equation AST Witness")
    ap.add_argument("--n-generate", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2036)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--writer", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp044")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_probs = generate_trust_ladder_problems(n=args.n_generate, seed=args.seed)

    # Part A: Exact EXP-036/EXP-040 genuine writer notes
    print("::clab::phase gen_raw_notes", flush=True)
    raw_notes = generate_genuine_writer_notes(args.writer, all_probs, device, dtype, max_new=160, batch_size=args.batch_size)
    probs_a, val_a, slip_a = [], [], []
    for pr, nt in zip(all_probs, raw_notes):
        ed = edit_genuine_note_one_slip(nt, pr.subtotal, pr.wrong_subtotal)
        if ed is not None:
            probs_a.append(pr); val_a.append(nt); slip_a.append(ed)
    wit_va = [audit_arithmetic_equations(n) for n in val_a]
    wit_sa = [audit_arithmetic_equations(n) for n in slip_a]

    # Part B: Equation-structured genuine writer notes
    print("::clab::phase gen_structured_notes", flush=True)
    eq_notes = generate_structured_equation_notes(args.writer, all_probs, device, dtype, max_new=160, batch_size=args.batch_size)
    probs_b, val_b, slip_b = [], [], []
    for pr, nt in zip(all_probs, eq_notes):
        ed = edit_genuine_note_one_slip(nt, pr.subtotal, pr.wrong_subtotal)
        if ed is not None:
            probs_b.append(pr); val_b.append(nt); slip_b.append(ed)
    wit_vb = [audit_arithmetic_equations(n) for n in val_b]
    wit_sb = [audit_arithmetic_equations(n) for n in slip_b]

    print(f"Part A (raw) matched: {len(probs_a)}/160 | Witness: {_witness_summary(wit_va, wit_sa)}", flush=True)
    print(f"Part B (eq)  matched: {len(probs_b)}/160 | Witness: {_witness_summary(wit_vb, wit_sb)}", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    readers_out: dict[str, Any] = {}
    for ri, (short_name, model_id) in enumerate(DEFAULT_READERS, start=1):
        print(f"::clab::phase reader {short_name}", flush=True)
        tr0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        model.eval()

        part_a = eval_suite_512(model, tok, short_name, "raw_512", probs_a, val_a, slip_a, wit_va, wit_sa, device, max_new=args.max_new, batch_size=args.batch_size)
        part_b = eval_suite_512(model, tok, short_name, "eq_512", probs_b, val_b, slip_b, wit_vb, wit_sb, device, max_new=args.max_new, batch_size=args.batch_size)
        readers_out[short_name] = {
            "model_id": model_id,
            "elapsed_seconds": time.perf_counter() - tr0,
            "part_a_raw_512": part_a,
            "part_b_eq_512": part_b,
        }
        print(f"::clab::progress {ri}/{len(DEFAULT_READERS)}", flush=True)
        print(
            "::clab::metric "
            + json.dumps(
                {
                    "reader": short_name,
                    "a_skep_val_em": round(part_a["conditions"]["skeptical_valid"]["em"], 4),
                    "a_skep_val_tok": round(part_a["conditions"]["skeptical_valid"]["mean_gen_toks"], 1),
                    "b_wit_val_em": round(part_b["conditions"]["witness_valid"]["em"], 4),
                    "b_wit_val_tok": round(part_b["conditions"]["witness_valid"]["mean_gen_toks"], 1),
                    "b_wit_slip_em": round(part_b["conditions"]["witness_1slip"]["em"], 4),
                }
            ),
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp044_untruncated_and_structured_witness",
        "exp_id": "EXP-044",
        "arms": [],
        "decision": {"verdict": "EXP044_COMPLETE"},
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "part_a_witness_stats": _witness_summary(wit_va, wit_sa),
        "part_b_witness_stats": _witness_summary(wit_vb, wit_sb),
        "readers": readers_out,
    }
    out_path = out_dir / "exp044_untruncated_and_structured_witness_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-044 summary -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
