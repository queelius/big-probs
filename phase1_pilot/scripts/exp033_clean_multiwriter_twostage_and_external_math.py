#!/usr/bin/env python3
"""EXP-033: Un-Truncated Multi-Writer (Qwen2.5-1.5B + SmolLM2-1.7B) x 3 Frozen Readers
on Un-Leakable Two-Stage + External SVAMP & MATH-500 (Zero Prompt-Length Asymmetry).

Fixes the `note_reader_max_new=32` prose-truncation artifact diagnosed in EXP-032 by evaluating TWO
strictly matched, zero-truncation reader regimes on every benchmark:
  1. **Direct-Extraction Regime (`max_new=16`, identical instruction):**
     `direct16` (no note, "Reply ONLY with: Final answer: <integer>") vs
     `with_note_direct16` (note + "Using the note, reply ONLY with: Final answer: <integer>") —
     exact 1:1 token-budget & format symmetry!
  2. **Un-Truncated Reasoning Regime (`max_new=96` vs equal-FLOPs self-CoT):**
     `with_note_96` (`max_new=96`) vs `no_note_96` (`max_new=96`) vs `eq_flops_self_cot`
     (`max_new = 96 + round(160 * N_writer / N_reader)`).

Covers BOTH distinct small writer families (`Qwen/Qwen2.5-1.5B` AND `HuggingFaceTB/SmolLM2-1.7B`,
each under `zs_untrained`, markup-stripped `sft_clean_cot`, and unsupervised `rl_prepend_log`)
across THREE benchmarks:
  - Un-Leakable Two-Stage Arithmetic (`n=120`, Stage 2 withheld from writer -> zero answer leakage!)
  - External `ChilleD/SVAMP` (`n=120`)
  - External `HuggingFaceH4/MATH-500` integer subset (`n=100`)
fed to THREE frozen native-chat big readers (`Llama-3.1-8B-Inst`, `Qwen2.5-7B-Inst`, `Phi-4-14B`).
"""

from __future__ import annotations

import argparse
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

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import mcnemar_exact
from scripts.exp020_h1_transfer_and_pareto import load_gsm8k_with_rationales
from scripts.exp022_placement_boundary_and_fair_b5 import mask_final_answer_in_thought
from scripts.exp028_unleakable_twostage_and_singlepass_router import (
    TwoStageProblem,
    extract_final_int,
    generate_two_stage_problems,
)
from scripts.exp030_untruncated_twostage_and_exact_twins import note_contains_subtotal
from scripts.exp032_multiwriter_external_math import (
    MathItem,
    load_math500_int_items,
    load_svamp_items,
    train_and_freeze_writer_family,
)


def format_symmetric_reader_prompt(tok: Any, question: str, note: str | None, mode: str) -> str:
    """Strictly symmetric prompt templates eliminating EXP-032's prose-truncation asymmetry."""
    if mode == "direct16":
        user = (
            f"Give ONLY the final integer answer in the exact format 'Final answer: <integer>' "
            f"with no explanation.\n\n{question}"
        )
    elif mode == "with_note_direct16":
        user = (
            f"Preliminary scratchpad note:\n<note>\n{(note or '').strip()}\n</note>\n\n"
            f"Using the note above, give ONLY the final integer answer in the exact format "
            f"'Final answer: <integer>' with NO explanation.\n\n{question}"
        )
    elif mode == "no_note_cot":
        user = (
            f"Solve the problem below concisely in 2-3 short lines, then end with "
            f"'Final answer: <integer>'.\n\n{question}"
        )
    elif mode == "with_note_stage2":
        user = (
            f"Preliminary Stage-1 scratchpad note from a helper pass:\n<note>\n{(note or '').strip()}\n</note>\n\n"
            f"Using the Stage-1 subtotal from the note if helpful, perform ONLY the final adjustment step "
            f"concisely and end with 'Final answer: <integer>'.\n\n{question}"
        )
    else:  # with_note_cot
        user = (
            f"Preliminary scratchpad note from a helper pass:\n<note>\n{(note or '').strip()}\n</note>\n\n"
            f"Verify or finish from the note in 1-2 short lines and end with 'Final answer: <integer>'.\n\n{question}"
        )
    msgs = [{"role": "user", "content": user}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return user + "\nFinal answer:"


@torch.no_grad()
def eval_reader_symmetric(
    r_short: str,
    r_mid: str,
    twostage_probs: list[TwoStageProblem],
    ext_benchmarks: dict[str, list[MathItem]],
    all_writer_notes: dict[str, dict[str, list[str]]],
    writer_params_by_family: dict[str, int],
    writer_max_toks: int,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate one frozen big reader with symmetric direct16 AND un-truncated 96-tok reasoning regimes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n================ FROZEN BIG READER [{r_short}]: {r_mid} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(r_mid)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(r_mid, dtype=dtype).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    max_w_params = max(writer_params_by_family.values())
    w_equiv = max(16, int(round(writer_max_toks * (max_w_params / float(n_params)))))

    def _run(prompts: list[str], golds: list[str], max_new: int) -> tuple[list[int], list[str]]:
        hits: list[int] = []
        samples: list[str] = []
        for s in range(0, len(prompts), batch_size):
            sub_p = prompts[s : s + batch_size]
            sub_g = golds[s : s + batch_size]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            pw = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, use_cache=True)
            for i, g in enumerate(sub_g):
                txt = tok.decode(out[i, pw:].tolist(), skip_special_tokens=True).strip()
                pred = extract_final_int(txt)
                hits.append(int(pred == g))
                if len(samples) < 3:
                    samples.append(f"gold={g} pred={pred} | {txt[:180]}")
        return hits, samples

    results: dict[str, Any] = {}

    # ---- 1) Un-Leakable Two-Stage (Stage 2 withheld from writer -> zero leakage!) ----
    ts_golds = [str(p.final_answer) for p in twostage_probs]
    h_ts_d16, _ = _run([format_symmetric_reader_prompt(tok, p.full_question, None, "direct16") for p in twostage_probs], ts_golds, 16)
    p_ts_cot = [format_symmetric_reader_prompt(tok, p.full_question, None, "no_note_cot") for p in twostage_probs]
    h_ts_64, _ = _run(p_ts_cot, ts_golds, 64)
    h_ts_eq, _ = _run(p_ts_cot, ts_golds, 64 + w_equiv)
    s_ts_64 = "".join(str(x) for x in h_ts_64)
    s_ts_eq = "".join(str(x) for x in h_ts_eq)
    print(
        f"  [{r_short:14s} | twostage   ] direct16={sum(h_ts_d16)/len(h_ts_d16)*100:5.1f}% | "
        f"no_note64={sum(h_ts_64)/len(h_ts_64)*100:5.1f}% | eq_flops({64+w_equiv}t)={sum(h_ts_eq)/len(h_ts_eq)*100:5.1f}%",
        flush=True,
    )
    ts_writers: dict[str, Any] = {}
    ts_hits: dict[str, str] = {}
    for wkey, bdict in all_writer_notes.items():
        notes = bdict["twostage"]
        h_val, smp_v = _run(
            [format_symmetric_reader_prompt(tok, twostage_probs[i].full_question, notes[i], "with_note_stage2") for i in range(len(twostage_probs))],
            ts_golds,
            64,
        )
        # Wrong subtotal control (same template, different subtotal)
        wrong_notes = []
        for i, pr in enumerate(twostage_probs):
            j = (i + 4) % len(twostage_probs)
            while twostage_probs[j].subtotal == pr.subtotal:
                j = (j + 1) % len(twostage_probs)
            wrong_notes.append(notes[j])
        h_wrg, _ = _run(
            [format_symmetric_reader_prompt(tok, twostage_probs[i].full_question, wrong_notes[i], "with_note_stage2") for i in range(len(twostage_probs))],
            ts_golds,
            64,
        )
        sv, sw = "".join(str(x) for x in h_val), "".join(str(x) for x in h_wrg)
        ts_hits[wkey] = sv
        ts_writers[wkey] = {
            "valid_em": sum(h_val) / len(h_val),
            "wrong_em": sum(h_wrg) / len(h_wrg),
            "causal_lift_pp": (sum(h_val) - sum(h_wrg)) * 100.0 / len(h_val),
            "mcnemar_valid_vs_wrong": mcnemar_exact(sv, sw),
            "mcnemar_valid_vs_no_note64": mcnemar_exact(sv, s_ts_64),
            "mcnemar_valid_vs_eq_flops": mcnemar_exact(sv, s_ts_eq),
            "samples": smp_v,
        }
        print(
            f"    {wkey:28s}: valid={ts_writers[wkey]['valid_em']*100:5.1f}% wrong={ts_writers[wkey]['wrong_em']*100:4.1f}% "
            f"(causal={ts_writers[wkey]['causal_lift_pp']:+5.1f}pp, p={ts_writers[wkey]['mcnemar_valid_vs_wrong']['p_raw']:.2e}, "
            f"vs_eq={ts_writers[wkey]['mcnemar_valid_vs_eq_flops']['diff_pp']:+5.1f}pp)",
            flush=True,
        )
    results["twostage"] = {
        "n_items": len(twostage_probs),
        "direct16_em": sum(h_ts_d16) / len(h_ts_d16),
        "no_note64_em": sum(h_ts_64) / len(h_ts_64),
        "eq_flops_max_new": 64 + w_equiv,
        "eq_flops_em": sum(h_ts_eq) / len(h_ts_eq),
        "writers": ts_writers,
        "contrasts": {
            f"{fam}_rl_vs_zs": mcnemar_exact(ts_hits[f"{fam}__rl_prepend_log"], ts_hits[f"{fam}__zs_untrained"])
            for fam in ("qwen15b", "smollm17b")
        } | {
            f"{fam}_rl_vs_sft_clean": mcnemar_exact(ts_hits[f"{fam}__rl_prepend_log"], ts_hits[f"{fam}__sft_clean_cot"])
            for fam in ("qwen15b", "smollm17b")
        },
    }

    # ---- 2) External Benchmarks (SVAMP + MATH-500): BOTH symmetric direct16 AND un-truncated 96-tok! ----
    for bname, bitems in ext_benchmarks.items():
        golds = [it.gold_int for it in bitems]
        h_d16, smp_d16 = _run([format_symmetric_reader_prompt(tok, it.question, None, "direct16") for it in bitems], golds, 16)
        p_cot = [format_symmetric_reader_prompt(tok, it.question, None, "no_note_cot") for it in bitems]
        h_c96, _ = _run(p_cot, golds, 96)
        h_eq, _ = _run(p_cot, golds, 96 + w_equiv)
        s_d16 = "".join(str(x) for x in h_d16)
        s_c96 = "".join(str(x) for x in h_c96)
        s_eq = "".join(str(x) for x in h_eq)
        print(
            f"  [{r_short:14s} | {bname:11s}] direct16={sum(h_d16)/len(h_d16)*100:5.1f}% | "
            f"cot96={sum(h_c96)/len(h_c96)*100:5.1f}% | eq_flops({96+w_equiv}t)={sum(h_eq)/len(h_eq)*100:5.1f}%",
            flush=True,
        )
        w_out: dict[str, Any] = {}
        for wkey, bdict in all_writer_notes.items():
            notes = bdict[bname]
            masked = [mask_final_answer_in_thought(notes[i], bitems[i].gold_int) for i in range(len(bitems))]
            # Symmetric 16-tok extraction (unmasked & answer-masked)
            h_wd16, smp_wd = _run(
                [format_symmetric_reader_prompt(tok, bitems[i].question, notes[i], "with_note_direct16") for i in range(len(bitems))],
                golds,
                16,
            )
            h_md16, _ = _run(
                [format_symmetric_reader_prompt(tok, bitems[i].question, masked[i], "with_note_direct16") for i in range(len(bitems))],
                golds,
                16,
            )
            # Un-truncated 96-tok verify/finish (unmasked & answer-masked)
            h_w96, smp_w96 = _run(
                [format_symmetric_reader_prompt(tok, bitems[i].question, notes[i], "with_note_cot") for i in range(len(bitems))],
                golds,
                96,
            )
            h_m96, _ = _run(
                [format_symmetric_reader_prompt(tok, bitems[i].question, masked[i], "with_note_cot") for i in range(len(bitems))],
                golds,
                96,
            )
            swd, smd = "".join(str(x) for x in h_wd16), "".join(str(x) for x in h_md16)
            sw96, sm96 = "".join(str(x) for x in h_w96), "".join(str(x) for x in h_m96)
            w_out[wkey] = {
                "direct16_unmasked_em": sum(h_wd16) / len(h_wd16),
                "direct16_masked_em": sum(h_md16) / len(h_md16),
                "cot96_unmasked_em": sum(h_w96) / len(h_w96),
                "cot96_masked_em": sum(h_m96) / len(h_m96),
                "mcnemar_d16_unmasked_vs_direct16": mcnemar_exact(swd, s_d16),
                "mcnemar_d16_masked_vs_direct16": mcnemar_exact(smd, s_d16),
                "mcnemar_cot96_unmasked_vs_cot96": mcnemar_exact(sw96, s_c96),
                "mcnemar_cot96_unmasked_vs_eq_flops": mcnemar_exact(sw96, s_eq),
                "mcnemar_cot96_masked_vs_cot96": mcnemar_exact(sm96, s_c96),
                "samples_d16": smp_wd,
                "samples_96": smp_w96,
            }
            print(
                f"    {wkey:28s}: d16={w_out[wkey]['direct16_unmasked_em']*100:5.1f}% (msk={w_out[wkey]['direct16_masked_em']*100:5.1f}%) | "
                f"c96={w_out[wkey]['cot96_unmasked_em']*100:5.1f}% (msk={w_out[wkey]['cot96_masked_em']*100:5.1f}%, "
                f"vs_eq={w_out[wkey]['mcnemar_cot96_unmasked_vs_eq_flops']['diff_pp']:+5.1f}pp)",
                flush=True,
            )
        results[bname] = {
            "n_items": len(bitems),
            "direct16_em": sum(h_d16) / len(h_d16),
            "cot96_em": sum(h_c96) / len(h_c96),
            "eq_flops_max_new": 96 + w_equiv,
            "eq_flops_em": sum(h_eq) / len(h_eq),
            "samples_direct16": smp_d16,
            "writers": w_out,
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": r_mid, "n_params": n_params, "benchmarks": results}


def run_exp033(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("GSM_CACHE", "/tmp/ext_math_cache"))

    gsm_rl_pool = load_gsm8k_with_rationales("train", cache_dir, limit=4000)
    twostage_probs = generate_two_stage_problems(n=args.n_twostage, seed=args.seed + 7)
    svamp = load_svamp_items(cache_dir, limit=args.n_svamp)
    math500 = load_math500_int_items(cache_dir, limit=args.n_math500)

    # Writer sees ONLY Stage 1 on twostage!
    writer_benchmarks: dict[str, list[MathItem]] = {
        "twostage": [MathItem(f"ts_{p.problem_id}", "twostage", p.stage1_text, str(p.subtotal)) for p in twostage_probs],
        "svamp": svamp,
        "math500_int": math500,
    }
    ext_benchmarks = {"svamp": svamp, "math500_int": math500}
    print(f"EXP-033 Data: TwoStage={len(twostage_probs)} | SVAMP={len(svamp)} | MATH500_int={len(math500)}", flush=True)

    all_notes: dict[str, dict[str, list[str]]] = {}
    writer_params: dict[str, int] = {}
    writer_times: dict[str, float] = {}
    writer_sub_rates: dict[str, float] = {}

    for f_idx, (fkey, fmid) in enumerate([("qwen15b", "Qwen/Qwen2.5-1.5B"), ("smollm17b", "HuggingFaceTB/SmolLM2-1.7B")], start=1):
        notes_f, n_p, times_f = train_and_freeze_writer_family(fkey, fmid, gsm_rl_pool, writer_benchmarks, args, device, dtype)
        all_notes.update(notes_f)
        writer_params[fkey] = n_p
        writer_times.update(times_f)
        for wk, bd in notes_f.items():
            sub_hits = sum(note_contains_subtotal(bd["twostage"][i], twostage_probs[i].subtotal) for i in range(len(twostage_probs)))
            writer_sub_rates[wk] = sub_hits / len(twostage_probs)
            print(f"  [{wk}] twostage subtotal_in_note = {writer_sub_rates[wk]*100:5.1f}%", flush=True)
        print(f"::clab::progress {f_idx}/5", flush=True)

    readers_cfg = [
        ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct", 8),
        ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct", 8),
        ("phi4_14b", "microsoft/phi-4", 6),
    ]
    readers_out: dict[str, Any] = {}
    for r_idx, (r_short, r_mid, r_bs) in enumerate(readers_cfg, start=1):
        readers_out[r_short] = eval_reader_symmetric(
            r_short, r_mid, twostage_probs, ext_benchmarks, all_notes, writer_params, args.writer_max_toks, device, dtype, batch_size=r_bs
        )
        print(f"::clab::progress {2 + r_idx}/5", flush=True)

    total_sec = time.time() - t_start
    summary = {
        "schema_type": "exp033_clean_multiwriter_twostage_and_external_math",
        "exp_id": "EXP-033",
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "writer_params": writer_params,
        "writer_times": writer_times,
        "writer_twostage_subtotal_rates": writer_sub_rates,
        "readers": readers_out,
        "arms": [],
        "decision": {
            "verdict": "CLEAN_MULTIWRITER_EXTERNAL_COMPLETE",
            "qwen15b_rl_sub_rate": writer_sub_rates["qwen15b__rl_prepend_log"],
            "smollm17b_rl_sub_rate": writer_sub_rates["smollm17b__rl_prepend_log"],
            "phi4_smollm_rl_twostage_causal_pp": readers_out["phi4_14b"]["benchmarks"]["twostage"]["writers"]["smollm17b__rl_prepend_log"]["causal_lift_pp"],
        },
    }
    out_path = out_dir / "exp033_clean_multiwriter_twostage_and_external_math_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-033 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    print("::clab::output phase1_pilot/runs/exp033", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-twostage", type=int, default=120)
    ap.add_argument("--n-svamp", type=int, default=120)
    ap.add_argument("--n-math500", type=int, default=100)
    ap.add_argument("--writer-steps", type=int, default=120)
    ap.add_argument("--writer-max-toks", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--output-dir", default="phase1_pilot/runs/exp033")
    ap.add_argument("--seed", type=int, default=2033)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp033(parse_args())
