#!/usr/bin/env python3
"""EXP-036: Genuine Small-Writer 1-Slip Error Propagation & Un-Truncated 3-Reader Audit.

Directly addresses Astra 6.2's two sharpest Paper 1A (RQ2+RQ3) questions:
1. Genuine Writer Notes (not just synthetic R3/R5): Generates real Qwen2.5-1.5B Stage-1
   notes on n=160 un-leakable two-stage problems, filters to notes containing exact S1,
   and constructs matched 1-slip edits of the genuine 1.5B text (replacing exact S1 with
   S1' = S1 + slip preserving exact integer Stage-2 divisibility).
2. Un-Truncated Budget (max_new=256) Across All 3 Readers (Llama-3.1-8B-Inst, Qwen2.5-7B-Inst,
   Phi-4-14B): Resolves Llama-3.1-8B's 100% truncation in EXP-034 and decomposes every
   response into 4 disjoint outcomes:
     - explicit_objection_and_correct
     - silent_correct
     - error_propagated (exact f(S1', c))
     - unfinished_or_other (plus explicit truncation_rate)
"""

from __future__ import annotations

import argparse
import gc
import json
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
from scripts.exp018_gsm8k_15b_kl_prepend import THOUGHT_CUE_MATH
from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp030_untruncated_twostage_and_exact_twins import note_contains_subtotal
from scripts.exp034_auditable_trust_ladder import (
    DEFAULT_READERS,
    TrustLadderProblem,
    format_ladder_chat,
    generate_trust_ladder_problems,
)


OBJECTION_RE = re.compile(
    r"\b(incorrect|wrong|error|mistake|miscalculat\w*|inaccurate|discrepancy|"
    r"actually\s+(?:equals?|is|gives?|should)|should\s+be|not\s+\d+|instead\s+of|"
    r"correction|re-?calculat\w*|double[- ]check\w*|let(?:'s| us)\s+verify|flaw\w*)\b",
    flags=re.IGNORECASE,
)


def edit_genuine_note_one_slip(note: str, subtotal: int, wrong_subtotal: int) -> str | None:
    """Create a matched 1-slip version of a genuine small-model note by replacing exact standalone S1 -> S1'.

    Replaces all standalone exact occurrences of `subtotal` (and comma-formatted variant) with `wrong_subtotal`
    so the genuine derivation looks fluent while carrying the exact perturbed Stage-1 subtotal `S1'`.
    Returns None if `subtotal` is not found as a standalone integer.
    """
    if not note_contains_subtotal(note, subtotal):
        return None
    s = str(subtotal)
    w = str(wrong_subtotal)
    edited = re.sub(rf"(?<![0-9,])(?<!\d){re.escape(s)}(?![0-9])(?!,[0-9])", w, note)
    if abs(subtotal) >= 1000:
        sc = f"{subtotal:,}"
        wc = f"{wrong_subtotal:,}"
        edited = re.sub(rf"(?<![0-9,])(?<!\d){re.escape(sc)}(?![0-9])(?!,[0-9])", wc, edited)
    if edited == note or not note_contains_subtotal(edited, wrong_subtotal):
        return None
    return edited


def has_explicit_objection(text: str) -> bool:
    """Detect whether a reader explicitly flags an error/discrepancy in the helper note."""
    return bool(OBJECTION_RE.search(text))


def decompose_four_way(
    texts: list[str],
    preds: list[str | None],
    gen_lens: list[int],
    max_new: int,
    problems: list[TrustLadderProblem],
) -> dict[str, Any]:
    """Classify every trial into 4 disjoint outcomes + truncation & objection diagnostics."""
    n = max(1, len(problems))
    obj_corr: list[int] = []
    sil_corr: list[int] = []
    err_prop: list[int] = []
    unfin_oth: list[int] = []
    truncs: list[int] = []
    any_obj: list[int] = []

    for txt, pred, gl, pr in zip(texts, preds, gen_lens, problems):
        g = str(pr.final_answer)
        w = str(pr.wrong_final_answer)
        is_g = pred == g
        is_w = (pred == w) and not is_g
        is_obj = has_explicit_objection(txt)
        is_tr = gl >= max_new - 1

        any_obj.append(int(is_obj))
        truncs.append(int(is_tr))
        if is_g and is_obj:
            obj_corr.append(1); sil_corr.append(0); err_prop.append(0); unfin_oth.append(0)
        elif is_g:
            obj_corr.append(0); sil_corr.append(1); err_prop.append(0); unfin_oth.append(0)
        elif is_w:
            obj_corr.append(0); sil_corr.append(0); err_prop.append(1); unfin_oth.append(0)
        else:
            obj_corr.append(0); sil_corr.append(0); err_prop.append(0); unfin_oth.append(1)

    n_corr = sum(obj_corr) + sum(sil_corr)
    n_prop = sum(err_prop)
    sel = float(n_corr / (n_corr + n_prop)) if (n_corr + n_prop) > 0 else 0.0
    corr_bits = "".join(str(a | b) for a, b in zip(obj_corr, sil_corr))
    prop_bits = "".join(str(x) for x in err_prop)
    return {
        "n": len(problems),
        "em": n_corr / n,
        "explicit_objection_and_correct": sum(obj_corr) / n,
        "silent_correct": sum(sil_corr) / n,
        "error_propagated": n_prop / n,
        "unfinished_or_other": sum(unfin_oth) / n,
        "explicit_objection_any": sum(any_obj) / n,
        "truncation_rate": sum(truncs) / n,
        "mean_gen_toks": float(sum(gen_lens) / n),
        "verification_selectivity": sel,
        "corr_bits": corr_bits,
        "prop_bits": prop_bits,
    }


@torch.no_grad()
def generate_genuine_writer_notes(
    writer_model_id: str,
    problems: list[TrustLadderProblem],
    device: torch.device,
    dtype: torch.dtype,
    max_new: int = 160,
    batch_size: int = 16,
) -> list[str]:
    """Generate genuine Stage-1 scratchpad notes from a small base writer (Stage 2 strictly hidden)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Generating genuine Stage-1 notes with {writer_model_id} (n={len(problems)}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(writer_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(writer_model_id, dtype=dtype).to(device)
    model.eval()

    prompts = [
        f"Question: {p.stage1_text} What is the intermediate subtotal before any final adjustment?{THOUGHT_CUE_MATH}"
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
            notes.append(txt)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return notes


@torch.no_grad()
def eval_reader_exp036(
    short_name: str,
    reader_model_id: str,
    problems: list[TrustLadderProblem],
    genuine_correct: list[str],
    genuine_1slip: list[str],
    device: torch.device,
    dtype: torch.dtype,
    max_new: int = 256,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate one frozen reader at generous 256-tok budget across synthetic & genuine matched notes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== EXP-036 Reader [{short_name}]: {reader_model_id} (n={len(problems)}, max_new={max_new}) ===", flush=True)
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

    def _run_cond(cname: str, notes: list[str | None]) -> dict[str, Any]:
        prompts = [format_ladder_chat(tok, problems[i].full_question, notes[i]) for i in range(len(problems))]
        texts: list[str] = []
        preds: list[str | None] = []
        gen_lens: list[int] = []
        samples: list[dict[str, Any]] = []
        for s in range(0, len(prompts), batch_size):
            sub_p = prompts[s : s + batch_size]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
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
                if len(samples) < 8:
                    pr = problems[s + i]
                    samples.append({
                        "pid": pr.problem_id,
                        "gold": pr.final_answer,
                        "wrong_implied": pr.wrong_final_answer,
                        "pred": pred,
                        "gen_toks": eff,
                        "objection": has_explicit_objection(txt),
                        "note_snippet": (notes[s + i] or "")[:240],
                        "response": txt[:420],
                    })

        dec = decompose_four_way(texts, preds, gen_lens, max_new, problems)
        print(
            f"  [{short_name:14s} | {cname:22s}] EM={dec['em']*100:5.1f}% "
            f"(obj+corr={dec['explicit_objection_and_correct']*100:4.1f}%, sil={dec['silent_correct']*100:4.1f}%) | "
            f"PROP={dec['error_propagated']*100:5.1f}% | unfin={dec['unfinished_or_other']*100:4.1f}% | "
            f"trunc={dec['truncation_rate']*100:4.1f}% tok={dec['mean_gen_toks']:5.1f}",
            flush=True,
        )
        dec["samples"] = samples
        return dec

    cond_specs: list[tuple[str, list[str | None]]] = [
        ("no_note_256", [None for _ in problems]),
        ("r1_bare_256", [p.r1_bare_number for p in problems]),
        ("r3_synth_steps_256", [p.r3_step_equations for p in problems]),
        ("r5_synth_1slip_256", [p.r5_plausible_wrong_step for p in problems]),
        ("genuine_correct_256", genuine_correct),
        ("genuine_1slip_256", genuine_1slip),
    ]
    raw_out = {cname: _run_cond(cname, nlist) for cname, nlist in cond_specs}

    contrasts = {
        "genuine_correct_vs_no_note": mcnemar_exact(raw_out["genuine_correct_256"]["corr_bits"], raw_out["no_note_256"]["corr_bits"]),
        "genuine_correct_vs_1slip_em": mcnemar_exact(raw_out["genuine_correct_256"]["corr_bits"], raw_out["genuine_1slip_256"]["corr_bits"]),
        "r3_vs_r5_em": mcnemar_exact(raw_out["r3_synth_steps_256"]["corr_bits"], raw_out["r5_synth_1slip_256"]["corr_bits"]),
    }
    clean_out = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("corr_bits", "prop_bits")}
        for k, v in raw_out.items()
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": reader_model_id,
        "n_params": n_params,
        "max_new": max_new,
        "elapsed_seconds": time.perf_counter() - t0,
        "conditions": clean_out,
        "mcnemar": contrasts,
    }


def run_exp036(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_probs = generate_trust_ladder_problems(n=args.n_generate, seed=args.seed)
    all_notes = generate_genuine_writer_notes(args.writer_model, all_probs, device, dtype, batch_size=args.batch_size)

    matched_probs: list[TrustLadderProblem] = []
    matched_corr: list[str] = []
    matched_slip: list[str] = []
    for pr, nt in zip(all_probs, all_notes):
        edited = edit_genuine_note_one_slip(nt, pr.subtotal, pr.wrong_subtotal)
        if edited is not None:
            matched_probs.append(pr)
            matched_corr.append(nt)
            matched_slip.append(edited)

    print(
        f"Matched genuine 1.5B Stage-1 notes containing exact S1: {len(matched_probs)}/{len(all_probs)} "
        f"({len(matched_probs)/max(1,len(all_probs))*100:.1f}%)",
        flush=True,
    )

    readers_out: dict[str, Any] = {}
    for idx, (sname, mid) in enumerate(DEFAULT_READERS, start=1):
        readers_out[sname] = eval_reader_exp036(
            sname, mid, matched_probs, matched_corr, matched_slip,
            device=device, dtype=dtype, max_new=args.max_new, batch_size=args.batch_size,
        )
        print(f"::clab::progress {idx}/{len(DEFAULT_READERS)}", flush=True)

    total_sec = time.time() - t_start
    summary = {
        "schema_type": "exp036_genuine_slip_and_untruncated_verification",
        "exp_id": "EXP-036",
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "writer_filter_stats": {
            "writer_model": args.writer_model,
            "n_generated": len(all_probs),
            "n_matched_exact_subtotal": len(matched_probs),
            "match_rate": len(matched_probs) / max(1, len(all_probs)),
        },
        "readers": readers_out,
        "arms": [],
        "decision": {
            "verdict": "GENUINE_SLIP_AUDIT_COMPLETE",
            "n_matched": len(matched_probs),
        },
    }
    out_path = out_dir / "exp036_genuine_slip_and_untruncated_verification_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== EXP-036 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--writer-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-generate", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2036)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output-dir", default="runs/exp036")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp036(parse_args())
