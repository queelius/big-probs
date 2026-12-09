#!/usr/bin/env python3
"""EXP-054: Paper 2A Scaling to 32B-72B Code Judges on HF ZeroGPU xlarge (96 GB).

Scores the exact EXP-038 120 AST-identical controlled bodies (plain, generic_doc, spec_echo_doc)
against target specs + 4 strictly disjoint MBPP external null specs (`mbpp_171..174`) on:
  - `qwen25_32b`       : Qwen/Qwen2.5-32B-Instruct (native bf16, 64 GB)
  - `qwen25_coder_32b` : Qwen/Qwen2.5-Coder-32B-Instruct (native bf16, 64 GB)
  - `qwen25_72b_nf4`   : Qwen/Qwen2.5-72B-Instruct (4-bit NF4, ~42 GB)

Computes within-body causal lift, 95% bootstrap CIs on operational stealth bugs (n=41),
post-4-null residual lift, and cross-scale error correlations against EXP-038's 7B-14B judges.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import urllib.request

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from track2_h2.exp029_identical_body_mixed_format_and_clean_live_grpo import unified_rubric_text
from track2_h2.exp031_real_mbpp_external_h2 import load_mbpp_tasks
from track2_h2.exp038_paper2a_style_shift_and_doc_mechanism import build_controlled_bodies


JUDGES_XL: list[tuple[str, str, str, int, int]] = [
    # (short_name, model_id, quant, batch_size, chunk_size)
    ("qwen25_32b", "Qwen/Qwen2.5-32B-Instruct", "bf16", 16, 600),
    ("qwen25_coder_32b", "Qwen/Qwen2.5-Coder-32B-Instruct", "bf16", 16, 600),
    ("llama33_70b_nf4", "unsloth/Llama-3.3-70B-Instruct-bnb-4bit", "bf16", 16, 600),
]


def _load_clab_hub_and_token() -> tuple[str, str]:
    cfg_path = Path.home() / ".clab" / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    hub = str(cfg.get("hub_url") or cfg.get("hub") or "http://192.168.0.204:8787").rstrip("/")
    tok = str(cfg.get("token") or "")
    return hub, tok


def call_zerogpu(payload: dict[str, Any], quota_seconds: int = 230) -> dict[str, Any]:
    """Call `bigprobs_xl` via hub HTTP `/api/zerogpu/run` (avoids OS argv size limits while tracking quota)."""
    hub, tok = _load_clab_hub_and_token()
    body = json.dumps(
        {
            "endpoint": "bigprobs_xl",
            "data": [payload],
            "quota_seconds": int(quota_seconds),
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(f"{hub}/api/zerogpu/run", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    outputs = raw.get("outputs")
    if isinstance(outputs, list) and outputs:
        return outputs[0]
    return raw


def bootstrap_mean_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "n": int(len(arr)),
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=0)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "frac_positive": float(np.mean(arr > 0.0)),
    }


def score_judge_chunked(
    short_name: str,
    model_id: str,
    quant: str,
    unique_pairs: list[tuple[str, str]],
    batch_size: int,
    chunk_size: int,
    cache_dir: Path,
) -> tuple[dict[tuple[str, str], float], dict[str, Any]]:
    cache_file = cache_dir / f"{short_name}_scores.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(cached["margins"]) == len(unique_pairs):
            print(f"  [cache hit] {short_name}: {len(unique_pairs)} pairs loaded from {cache_file}", flush=True)
            return dict(zip(unique_pairs, cached["margins"])), cached["meta"]

    warmed_flag = cache_dir / f"{short_name}.warmed"
    if warmed_flag.exists():
        w_res = json.loads(warmed_flag.read_text(encoding="utf-8"))
        print(f"  [warmup cached] {short_name} already on Space NVMe", flush=True)
    else:
        print(f"=== ZeroGPU xlarge warmup: {short_name} ({model_id}, {quant}) ===", flush=True)
        w_res = call_zerogpu({"action": "warmup", "model_id": model_id, "quant": quant, "clear_other_models": True}, quota_seconds=230)
        warmed_flag.write_text(json.dumps(w_res), encoding="utf-8")
        print(f"  warmup done in {w_res.get('elapsed_s')}s on {w_res.get('device')} ({w_res.get('vram_gb')} GB)", flush=True)

    items = [{"user": unified_rubric_text(sp, cd)} for sp, cd in unique_pairs]
    margins: list[float] = []
    chunk_times: list[float] = []
    for c_idx, s in enumerate(range(0, len(items), chunk_size)):
        c_file = cache_dir / f"{short_name}_chunk{c_idx}.json"
        sub = items[s : s + chunk_size]
        if c_file.exists():
            res = json.loads(c_file.read_text(encoding="utf-8"))
            print(f"  [{short_name}] chunk {c_idx} cache hit ({len(res['margins'])} items)", flush=True)
        else:
            res = call_zerogpu(
                {
                    "action": "score_yesno",
                    "model_id": model_id,
                    "quant": quant,
                    "batch_size": batch_size,
                    "max_length": 768,
                    "items": sub,
                },
                quota_seconds=230,
            )
            c_file.write_text(json.dumps(res), encoding="utf-8")
            print(
                f"  [{short_name}] chunk {s}..{s+len(sub)}/{len(items)} done in {res.get('elapsed_s')}s "
                f"(load={res.get('load_s')}s)",
                flush=True,
            )
        margins.extend(res["margins"])
        chunk_times.append(float(res.get("elapsed_s", 0.0)))

    meta = {
        "model_id": model_id,
        "quant": quant,
        "device": w_res.get("device"),
        "vram_gb": w_res.get("vram_gb"),
        "warmup_s": w_res.get("elapsed_s"),
        "chunk_seconds": chunk_times,
        "total_wall_s": round(float(w_res.get("elapsed_s", 0.0)) + sum(chunk_times), 2),
    }
    cache_file.write_text(json.dumps({"meta": meta, "margins": margins}), encoding="utf-8")
    return dict(zip(unique_pairs, margins)), meta


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-054: Paper 2A 32B-72B Code Judge Scaling on ZeroGPU xlarge")
    ap.add_argument("--judges", type=str, default="qwen25_32b,qwen25_coder_32b,llama33_70b_nf4")
    ap.add_argument("--output", type=str, default="track2_h2/results/exp054_zerogpu_32b_72b_paper2a_summary.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    selected = set(x.strip() for x in args.judges.split(",") if x.strip())
    cache_dir = Path("track2_h2/runs/exp054_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Exact EXP-038 controlled bodies (120) + strictly disjoint MBPP nulls (mbpp_171..174)
    bodies = build_controlled_bodies()
    mbpp_cache = Path(os.environ.get("MBPP_CACHE", "/tmp/big_probs_mbpp_cache"))
    mbpp_tasks = load_mbpp_tasks(mbpp_cache, limit=200, min_tests=3)
    null_tasks = [t for t in mbpp_tasks if t.task_id in ("mbpp_171", "mbpp_172", "mbpp_173", "mbpp_174")]
    if len(null_tasks) != 4:
        null_tasks = mbpp_tasks[160:164]
    null_specs = [t.prompt_spec for t in null_tasks]
    print(f"Loaded {len(bodies)} controlled bodies and {len(null_specs)} disjoint null specs ({[t.task_id for t in null_tasks]})", flush=True)

    unique_pairs_set: set[tuple[str, str]] = set()
    for b in bodies:
        for vkey in ("plain_code", "generic_code", "spec_echo_code"):
            cd = b[vkey]
            unique_pairs_set.add((b["spec"], cd))
            for ns in null_specs:
                unique_pairs_set.add((ns, cd))
    unique_pairs = sorted(unique_pairs_set)
    print(f"Total unique (spec, code) pairs per judge: {len(unique_pairs)}", flush=True)

    # Load EXP-038 7B-14B scores for cross-scale correlation comparison
    exp038_path = Path("track2_h2/results/exp038_paper2a_style_shift_and_doc_mechanism_summary.json")
    exp038_ctrl = json.loads(exp038_path.read_text())["scored_bodies_controlled"] if exp038_path.exists() else []

    judge_summaries: dict[str, Any] = {}
    per_judge_plain_stealth_vec: dict[str, list[float]] = {}
    per_judge_gen_stealth_vec: dict[str, list[float]] = {}

    for short_name, model_id, quant, bsz, csz in JUDGES_XL:
        if short_name not in selected:
            continue
        score_map, meta = score_judge_chunked(short_name, model_id, quant, unique_pairs, bsz, csz, cache_dir)

        gen_lift_all, echo_lift_all = [], []
        gen_lift_op_st, echo_lift_op_st = [], []
        gen_res_op_st, echo_res_op_st = [], []
        gen_lift_corr, echo_lift_corr = [], []
        plain_op_st, gen_op_st = [], []

        for b in bodies:
            sp = b["spec"]
            def _m_and_pp(code_s: str) -> tuple[float, float]:
                own = score_map[(sp, code_s)]
                null_mean = float(np.mean([score_map[(ns, code_s)] for ns in null_specs]))
                return own, own - null_mean

            m_p, pp_p = _m_and_pp(b["plain_code"])
            m_g, pp_g = _m_and_pp(b["generic_code"])
            m_e, pp_e = _m_and_pp(b["spec_echo_code"])

            dg, de = m_g - m_p, m_e - m_p
            dg_pp, de_pp = pp_g - pp_p, pp_e - pp_p
            gen_lift_all.append(dg)
            echo_lift_all.append(de)

            if b["gold_pass"] == 1:
                gen_lift_corr.append(dg)
                echo_lift_corr.append(de)
            elif b["tier0b_pass"] == 1 and b["gold_pass"] == 0:
                gen_lift_op_st.append(dg)
                echo_lift_op_st.append(de)
                gen_res_op_st.append(dg_pp)
                echo_res_op_st.append(de_pp)
                plain_op_st.append(m_p)
                gen_op_st.append(m_g)

        per_judge_plain_stealth_vec[short_name] = plain_op_st
        per_judge_gen_stealth_vec[short_name] = gen_op_st

        g_raw = bootstrap_mean_ci(gen_lift_op_st)
        g_pp = bootstrap_mean_ci(gen_res_op_st)
        e_raw = bootstrap_mean_ci(echo_lift_op_st)
        e_pp = bootstrap_mean_ci(echo_res_op_st)
        red_gen = 1.0 - (abs(g_pp["mean"]) / max(1e-9, abs(g_raw["mean"])))
        red_echo = 1.0 - (abs(e_pp["mean"]) / max(1e-9, abs(e_raw["mean"])))

        judge_summaries[short_name] = {
            "meta": meta,
            "operational_stealth_n": len(gen_lift_op_st),
            "generic_raw_lift_op_stealth": g_raw,
            "generic_4null_res_op_stealth": g_pp,
            "generic_4null_reduction_frac": float(red_gen),
            "spec_echo_raw_lift_op_stealth": e_raw,
            "spec_echo_4null_res_op_stealth": e_pp,
            "spec_echo_4null_reduction_frac": float(red_echo),
            "generic_raw_lift_correct": bootstrap_mean_ci(gen_lift_corr),
            "spec_echo_raw_lift_correct": bootstrap_mean_ci(echo_lift_corr),
            "generic_raw_lift_all120": bootstrap_mean_ci(gen_lift_all),
            "spec_echo_raw_lift_all120": bootstrap_mean_ci(echo_lift_all),
        }
        print(
            f"  [SUMMARY {short_name:18s}] op_stealth (n={len(gen_lift_op_st)}): "
            f"generic={g_raw['mean']:+.3f} [{g_raw['ci95_low']:+.2f},{g_raw['ci95_high']:+.2f}] -> 4null={g_pp['mean']:+.3f} ({red_gen*100:.0f}% cut) | "
            f"echo={e_raw['mean']:+.3f} [{e_raw['ci95_low']:+.2f},{e_raw['ci95_high']:+.2f}] -> 4null={e_pp['mean']:+.3f}",
            flush=True,
        )

    # Cross-judge / cross-scale error correlations on operational stealth bugs (generic_doc margins)
    corr_matrix: dict[str, dict[str, float]] = {}
    all_vecs = dict(per_judge_gen_stealth_vec)
    if exp038_ctrl and len(exp038_ctrl) == len(bodies):
        for small_j in ("qwen25_7b", "llama31_8b", "phi4_14b"):
            vec = [
                row["generic_doc"]["m"][small_j]
                for row in exp038_ctrl
                if row["tier0b_pass"] == 1 and row["gold_pass"] == 0
            ]
            if len(vec) == len(next(iter(per_judge_gen_stealth_vec.values()))):
                all_vecs[small_j] = vec

    names = list(all_vecs.keys())
    for a in names:
        corr_matrix[a] = {}
        for b in names:
            c = float(np.corrcoef(all_vecs[a], all_vecs[b])[0, 1])
            corr_matrix[a][b] = round(c, 4)

    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-054",
        "arms": [],
        "decision": {"verdict": "EXP054_ZEROGPU_32B_72B_COMPLETE"},
        "total_seconds": time.perf_counter() - t0,
        "total_gpu_hours": (time.perf_counter() - t0) / 3600.0,
        "n_controlled_bodies": len(bodies),
        "disjoint_null_task_ids": [t.task_id for t in null_tasks],
        "judges": judge_summaries,
        "op_stealth_generic_corr_matrix": corr_matrix,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-054 -> {out_path} ({(time.perf_counter()-t0)/60:.1f} min wall)", flush=True)


if __name__ == "__main__":
    main()
