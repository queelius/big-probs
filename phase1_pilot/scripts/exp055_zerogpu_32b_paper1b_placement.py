#!/usr/bin/env python3
"""EXP-055: Paper 1B Prepend vs. Inline Placement & Tag-Echo Law at 32B Scale (Qwen2.5-32B) on ZeroGPU xlarge.

Runs the exact EXP-024 placement & repeated-prefix tag-echo probe (Cloze-50 + GSM8K-100 across
`no_thought`, `prepend_clean`, `inline_clean`, and `inline_stem_restored`) on native bf16
`Qwen/Qwen2.5-32B` (64 GB VRAM) via `queelius/clab-zerogpu`.
"""

from __future__ import annotations

import argparse
import json
import os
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

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    INLINE_CLOSE,
    INLINE_OPEN,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    load_gsm8k_split,
)
from scripts.exp044_untruncated_and_structured_witness import mcnemar_exact_bits
from track2_h2.exp054_zerogpu_32b_70b_paper2a_judges import call_zerogpu


def build_placement_prompts(
    cloze_items: list[tuple[str, str]],
    gsm_items: list[Any],
) -> dict[str, dict[str, tuple[list[str], list[str]]]]:
    """Build exact EXP-024 placement contrast prefixes for Cloze-50 and GSM8K-100."""
    # Fixed neutral scratchpad text matching EXP-024's clean scratchpad contrast
    cloze_note = "Let us think carefully about the missing English word from context."
    math_note = "Let us work out the arithmetic carefully step by step before answering."

    out: dict[str, dict[str, tuple[list[str], list[str]]]] = {"cloze": {}, "gsm8k": {}}
    # Cloze-50
    c_p = [p for p, _ in cloze_items]
    c_t = [t for _, t in cloze_items]
    out["cloze"]["no_thought"] = (c_p, c_t)
    out["cloze"]["prepend_clean"] = ([f"{PREPEND_OPEN}{cloze_note}{PREPEND_CLOSE}{p}" for p in c_p], c_t)
    out["cloze"]["inline_clean"] = ([f"{p}{INLINE_OPEN}{cloze_note}{INLINE_CLOSE}" for p in c_p], c_t)
    out["cloze"]["inline_stem_restored"] = ([f"{p}{INLINE_OPEN}{cloze_note}{INLINE_CLOSE}{p}" for p in c_p], c_t)

    # GSM8K-100
    g_p = [it.prompt for it in gsm_items]
    g_t = [it.answer_str for it in gsm_items]
    out["gsm8k"]["no_thought"] = (g_p, g_t)
    out["gsm8k"]["prepend_clean"] = ([f"{PREPEND_OPEN}{math_note}{PREPEND_CLOSE}{p}" for p in g_p], g_t)
    out["gsm8k"]["inline_clean"] = ([f"{p}{INLINE_OPEN}{math_note}{INLINE_CLOSE}" for p in g_p], g_t)
    out["gsm8k"]["inline_stem_restored"] = ([f"{p}{INLINE_OPEN}{math_note}{INLINE_CLOSE}{p}" for p in g_p], g_t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-055: Paper 1B Placement & Tag-Echo Law on Qwen2.5-32B (ZeroGPU xlarge)")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-32B")
    ap.add_argument("--quant", type=str, default="bf16")
    ap.add_argument("--n-gsm8k", type=int, default=100)
    ap.add_argument("--output", type=str, default="phase1_pilot/results/exp055_zerogpu_32b_placement_summary.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    gsm_cache = Path(os.environ.get("GSM8K_CACHE", "/tmp/big_probs_gsm8k_cache"))
    gsm_items = load_gsm8k_split("test", gsm_cache, limit=args.n_gsm8k)
    suites = build_placement_prompts(CLOZE_ITEMS, gsm_items)

    print(f"=== ZeroGPU xlarge warmup: {args.model_id} ({args.quant}) ===", flush=True)
    w_res = call_zerogpu({"action": "warmup", "model_id": args.model_id, "quant": args.quant, "clear_other_models": True}, quota_seconds=210)
    print(f"  warmup done in {w_res.get('elapsed_s')}s on {w_res.get('device')} ({w_res.get('vram_gb')} GB)", flush=True)

    # Flatten all 600 single-forward-pass probes into 1 clean call (fits ~35s on 95GB Blackwell!)
    flat_meta: list[tuple[str, str]] = []
    flat_p: list[str] = []
    flat_t: list[str] = []
    for bench in ("cloze", "gsm8k"):
        for cond in ("no_thought", "prepend_clean", "inline_clean", "inline_stem_restored"):
            ps, ts = suites[bench][cond]
            for p, t in zip(ps, ts):
                flat_meta.append((bench, cond))
                flat_p.append(p)
                flat_t.append(t)

    all_rows: list[dict[str, Any]] = []
    chunk_size = 600
    for s in range(0, len(flat_p), chunk_size):
        res = call_zerogpu(
            {
                "action": "next_token_probe",
                "model_id": args.model_id,
                "quant": args.quant,
                "batch_size": 16,
                "max_length": 768,
                "prefixes": flat_p[s : s + chunk_size],
                "targets": flat_t[s : s + chunk_size],
            },
            quota_seconds=210,
        )
        all_rows.extend(res["results"])
        print(f"  chunk {s}..{s+len(res['results'])}/{len(flat_p)} done in {res.get('elapsed_s')}s (load={res.get('load_s')}s)", flush=True)

    results_out: dict[str, dict[str, Any]] = {"cloze": {}, "gsm8k": {}}
    bits_map: dict[tuple[str, str], str] = {}
    for bench in ("cloze", "gsm8k"):
        for cond in ("no_thought", "prepend_clean", "inline_clean", "inline_stem_restored"):
            sub = [r for (b, c), r in zip(flat_meta, all_rows) if b == bench and c == cond]
            acc = float(np.mean([int(r["exact_top1"]) for r in sub]))
            nll = float(np.mean([r["target_nll"] for r in sub]))
            echo = float(np.mean([int(r["echo_lt_nonws"]) for r in sub]))
            bits_map[(bench, cond)] = "".join("1" if r["exact_top1"] else "0" for r in sub)
            results_out[bench][cond] = {
                "n": len(sub),
                "top1_acc": acc,
                "mean_target_nll": nll,
                "echo_lt_nonws_rate": echo,
                "sample_top1_nonws": [r["top1_nonws_str"] for r in sub[:8]],
            }
            print(f"  [{bench:5s} | {cond:20s}] acc={acc*100:5.1f}%  nll={nll:.3f}  echo(<)={echo*100:5.1f}%", flush=True)

    paired = {
        "cloze_prepend_vs_inline_clean": mcnemar_exact_bits(bits_map[("cloze", "prepend_clean")], bits_map[("cloze", "inline_clean")]),
        "cloze_prepend_vs_inline_stem": mcnemar_exact_bits(bits_map[("cloze", "prepend_clean")], bits_map[("cloze", "inline_stem_restored")]),
        "gsm8k_prepend_vs_inline_clean": mcnemar_exact_bits(bits_map[("gsm8k", "prepend_clean")], bits_map[("gsm8k", "inline_clean")]),
        "gsm8k_prepend_vs_inline_stem": mcnemar_exact_bits(bits_map[("gsm8k", "prepend_clean")], bits_map[("gsm8k", "inline_stem_restored")]),
    }
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-055",
        "arms": [],
        "decision": {"verdict": "EXP055_ZEROGPU_32B_PLACEMENT_COMPLETE"},
        "model_id": args.model_id,
        "quant": args.quant,
        "device": w_res.get("device"),
        "vram_gb": w_res.get("vram_gb"),
        "total_seconds": time.perf_counter() - t0,
        "total_gpu_hours": (time.perf_counter() - t0) / 3600.0,
        "results": results_out,
        "paired_mcnemar": paired,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-055 -> {out_path} ({(time.perf_counter()-t0)/60:.1f} min wall)", flush=True)


if __name__ == "__main__":
    main()
