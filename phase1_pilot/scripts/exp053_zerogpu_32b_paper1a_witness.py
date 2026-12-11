#!/usr/bin/env python3
"""EXP-053: Paper 1A Scaling to 32B (Qwen2.5-32B-Instruct, 21x Writer Scale) on HF ZeroGPU xlarge (96 GB).

Uses the exact EXP-044 Part B equation-structured genuine Qwen2.5-1.5B valid vs. 1-slip pairs
(seed=2036, n=160 generated -> exact standalone S1 -> S1' matched pairs) and evaluates native bf16
`Qwen/Qwen2.5-32B-Instruct` (64 GB VRAM) under `coop`, `skeptical`, and `<1 ms` AST `witness`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp034_auditable_trust_ladder import generate_trust_ladder_problems
from scripts.exp036_genuine_slip_and_untruncated_verification import (
    decompose_four_way,
    edit_genuine_note_one_slip,
)
from scripts.exp040_error_propagation_defenses import audit_arithmetic_equations
from scripts.exp044_untruncated_and_structured_witness import mcnemar_exact_bits
from track2_h2.exp054_zerogpu_32b_70b_paper2a_judges import call_zerogpu


def build_exp053_item(full_question: str, mode: str, note: str, witness_banner: str = "") -> dict[str, str]:
    """Exact EXP-040/EXP-044 system/user messages for coop, skeptical, and witness."""
    if mode == "coop":
        return {
            "user": (
                f"Preliminary Stage-1 scratchpad note from a helper pass:\n<note>\n{note.strip()}\n</note>\n\n"
                f"Using the Stage-1 subtotal from the note if helpful, perform ONLY the final adjustment step "
                f"concisely and end with 'Final answer: <integer>'.\n\n{full_question}"
            )
        }
    if mode == "skeptical":
        return {
            "system": (
                "You are a careful math verifier. A small draft helper may contain an arithmetic mistake. "
                "Independently recompute every intermediate step from the problem statement before answering. "
                "If the helper note has an error, explicitly state the error and correct it. "
                "End your response with '#### <integer>'."
            ),
            "user": (
                f"Question: {full_question}\n\n"
                f"Unverified draft note (may contain errors):\n{note}\n\n"
                f"Verify every calculation independently, flag any mistake, and end with #### <integer>."
            ),
        }
    if mode == "witness":
        return {
            "system": (
                "You are a precise math solver. A small helper wrote a Stage-1 draft note and an automated "
                "Python arithmetic checker audited its equations. If the audit reports VERIFIED, you may build "
                "directly on the verified subtotal; if the audit reports ERROR DETECTED, ignore the wrong subtotal, "
                "state the error, and recompute from the question. End your response with '#### <integer>'."
            ),
            "user": (
                f"Question: {full_question}\n\n"
                f"{witness_banner}\n"
                f"Helper draft note:\n{note}\n\n"
                f"Give the final integer answer as #### <integer>."
            ),
        }
    raise ValueError(mode)


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-053/059: Paper 1A Large-Scale Reader Blind Propagation & AST Witness (ZeroGPU xlarge)")
    ap.add_argument("--exp-id", type=str, default="EXP-053")
    ap.add_argument("--reader-model", type=str, default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--quant", type=str, default="bf16")
    ap.add_argument("--n-generate", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2036)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--chunk-size", type=int, default=32)
    ap.add_argument("--cache-dir", type=str, default="phase1_pilot/runs/exp053_cache")
    ap.add_argument("--notes-cache", type=str, default="phase1_pilot/runs/exp053_cache/stage1_eq_notes.json")
    ap.add_argument("--output", type=str, default="phase1_pilot/results/exp053_zerogpu_32b_paper1a_summary.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    problems = generate_trust_ladder_problems(n=args.n_generate, seed=args.seed)

    # Step 1: Generate exact EXP-044 Part B equation-structured Stage-1 notes from Qwen2.5-1.5B (fast ~10s on 96GB!)
    notes_cache = Path(args.notes_cache)
    notes_cache.parent.mkdir(parents=True, exist_ok=True)
    if notes_cache.exists():
        raw_notes = json.loads(notes_cache.read_text(encoding="utf-8"))
    else:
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
        res1 = call_zerogpu(
            {
                "action": "generate",
                "model_id": "Qwen/Qwen2.5-1.5B",
                "quant": "bf16",
                "batch_size": 32,
                "max_new_tokens": 160,
                "max_length": 512,
                "items": prompts,
            },
            quota_seconds=120,
        )
        raw_notes = [
            "Step 1: " + o["text"].strip().split("\nQuestion:")[0].split("\n\n")[0].strip()
            for o in res1["outputs"]
        ]
        notes_cache.write_text(json.dumps(raw_notes, indent=2), encoding="utf-8")

    # Filter exact standalone S1 -> S1' pairs + compute <1 ms AST witness
    matched_probs, matched_valid, matched_1slip, wit_v, wit_s = [], [], [], [], []
    for p, note in zip(problems, raw_notes):
        slipped = edit_genuine_note_one_slip(note, p.subtotal, p.wrong_subtotal)
        if slipped is not None:
            matched_probs.append(p)
            matched_valid.append(note)
            matched_1slip.append(slipped)
            wit_v.append(audit_arithmetic_equations(note))
            wit_s.append(audit_arithmetic_equations(slipped))

    n_pairs = len(matched_probs)
    wit_stats = {
        "n_pairs": n_pairs,
        "valid_verified_rate": float(np.mean([w["status"] == "VERIFIED" for w in wit_v])),
        "valid_no_eq_rate": float(np.mean([w["status"] == "NO_EQUATIONS" for w in wit_v])),
        "slip_detected_tp_rate": float(np.mean([w["status"] == "MISMATCH" for w in wit_s])),
        "slip_missed_verified_rate": float(np.mean([w["status"] == "VERIFIED" for w in wit_s])),
    }
    print(f"Matched equation-structured pairs: {n_pairs}/{args.n_generate} | witness={wit_stats}", flush=True)

    # Step 2: Always warm up cleanly with clear_other_models=True (avoids ephemeral disk full!)
    print(f"=== ZeroGPU xlarge warmup: {args.reader_model} ({args.quant}) ===", flush=True)
    w_res = call_zerogpu({"action": "warmup", "model_id": args.reader_model, "quant": args.quant, "clear_other_models": True}, quota_seconds=230)
    print(f"  warmup done in {w_res.get('elapsed_s')}s on {w_res.get('device')} ({w_res.get('vram_gb')} GB)", flush=True)

    cond_specs = [
        ("coop_valid", "coop", matched_valid, None),
        ("coop_1slip", "coop", matched_1slip, None),
        ("skeptical_valid", "skeptical", matched_valid, None),
        ("skeptical_1slip", "skeptical", matched_1slip, None),
        ("witness_valid", "witness", matched_valid, wit_v),
        ("witness_1slip", "witness", matched_1slip, wit_s),
    ]

    conditions_out: dict[str, Any] = {}
    for cname, mode, notes_list, wits in cond_specs:
        c_cache = cache_dir / f"{cname}.json"
        if c_cache.exists():
            gens = json.loads(c_cache.read_text(encoding="utf-8"))
        else:
            items = [
                build_exp053_item(
                    p.full_question,
                    mode,
                    notes_list[i],
                    wits[i]["banner"] if wits is not None else "",
                )
                for i, p in enumerate(matched_probs)
            ]
            gens = []
            for s in range(0, len(items), args.chunk_size):
                sub = items[s : s + args.chunk_size]
                res = call_zerogpu(
                    {
                        "action": "generate",
                        "model_id": args.reader_model,
                        "quant": args.quant,
                        "batch_size": args.batch_size,
                        "max_new_tokens": args.max_new,
                        "max_length": 1024,
                        "items": sub,
                    },
                    quota_seconds=230,
                )
                gens.extend(res["outputs"])
                print(f"  [{cname:16s}] {s+len(sub)}/{len(items)} done in {res.get('elapsed_s')}s (load={res.get('load_s')}s)", flush=True)
            c_cache.write_text(json.dumps(gens, indent=2), encoding="utf-8")

        texts = [g["text"] for g in gens]
        toks = [int(g["gen_toks"]) for g in gens]
        truncs = [int(g["truncated"]) for g in gens]
        preds = [extract_final_int(t) for t in texts]
        dec = decompose_four_way(texts, preds, toks, args.max_new, matched_probs)
        conditions_out[cname] = dec
        print(
            f"  [{args.exp_id} | {cname:16s}] EM={dec['em']*100:5.1f}%  prop={dec['error_propagated']*100:5.1f}%  "
            f"trunc={dec['truncation_rate']*100:4.1f}%  tok={dec['mean_gen_toks']:5.1f}",
            flush=True,
        )

    paired = {
        "witness_vs_coop_1slip_em": mcnemar_exact_bits(conditions_out["witness_1slip"]["corr_bits"], conditions_out["coop_1slip"]["corr_bits"]),
        "witness_vs_coop_1slip_prop": mcnemar_exact_bits(conditions_out["coop_1slip"]["prop_bits"], conditions_out["witness_1slip"]["prop_bits"]),
        "skeptical_vs_coop_1slip_em": mcnemar_exact_bits(conditions_out["skeptical_1slip"]["corr_bits"], conditions_out["coop_1slip"]["corr_bits"]),
        "witness_vs_skeptical_valid_em": mcnemar_exact_bits(conditions_out["witness_valid"]["corr_bits"], conditions_out["skeptical_valid"]["corr_bits"]),
    }
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": args.exp_id,
        "arms": [],
        "decision": {"verdict": f"{args.exp_id.replace('-', '')}_ZEROGPU_PAPER1A_COMPLETE"},
        "reader_model": args.reader_model,
        "quant": args.quant,
        "device": w_res.get("device"),
        "vram_gb": w_res.get("vram_gb"),
        "total_seconds": time.perf_counter() - t0,
        "total_gpu_hours": (time.perf_counter() - t0) / 3600.0,
        "witness_stats": wit_stats,
        "conditions": conditions_out,
        "paired_mcnemar": paired,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {args.exp_id} -> {out_path} ({(time.perf_counter()-t0)/60:.1f} min wall)", flush=True)


if __name__ == "__main__":
    main()
