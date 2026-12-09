#!/usr/bin/env python3
"""EXP-051: Track 1 / Paper 1A Beyond Arithmetic — Deterministic Code Execution Witness for Frozen Readers.

Tests whether blind error propagation + <50 ms deterministic witness verification generalizes from
Stage-1 arithmetic (EXP-040/044) to Stage-1 Python code delegation on 160 official MBPP tasks:
  - Stage 1: Qwen/Qwen2.5-1.5B generates genuine greedy Python drafts, partitioned into:
      1) valid (T0=1, Y=1)
      2) buggy_visible (T0=0, Y=0) — catchable by deterministic visible-test witness
      3) stealth_bug (T0=1, Y=0)   — passes assert[0] yet fails hidden tests (witness boundary!)
  - Stage 2: Frozen Llama-3.1-8B-Inst, Qwen2.5-7B-Inst, and Phi-4-14B evaluated under 4 conditions:
      `self_only`, `coop`, `skeptical`, and `exec_witness` (<50ms AST + assert[0] trace witness).
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp044_untruncated_and_structured_witness import mcnemar_exact_bits
from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    extract_mbpp_code,
    format_mbpp_policy_prompt,
    load_mbpp_tasks,
)
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import eval_mbpp_code_decoupled


def _witness_worker(code: str, visible_test: str, q: Any) -> None:
    ns: dict[str, Any] = {}
    try:
        exec(compile(code, "<draft>", "exec"), ns, ns)
    except Exception as e:
        q.put(("FAIL_EXEC", f"{type(e).__name__}: {e}"))
        return
    try:
        exec(compile(visible_test, "<visible_test>", "exec"), ns, ns)
    except Exception as e:
        q.put(("FAIL_TEST", f"{type(e).__name__}: {e}"))
        return
    q.put(("PASS", "Visible unit test passed with no errors."))


def run_code_execution_witness(code: str, visible_test: str, timeout_s: float = 1.0) -> dict[str, str]:
    """Deterministic <50 ms AST syntax + visible-test execution witness."""
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {"status": "FAIL_SYNTAX", "detail": f"SyntaxError: {e.msg} (line {e.lineno})"}

    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    q: Any = ctx.Queue()
    p = ctx.Process(target=_witness_worker, args=(code, visible_test, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(0.5)
        return {"status": "FAIL_TIMEOUT", "detail": f"TimeoutError: exceeded {timeout_s:.1f}s on visible test"}
    if not q.empty():
        st, det = q.get()
        return {"status": st, "detail": det[:180]}
    return {"status": "FAIL_CRASH", "detail": "Runtime crash during visible test execution"}


def build_reader_messages(task: MBPPTask, draft_code: str, witness: dict[str, str], cond: str) -> list[dict[str, str]]:
    vis_t = task.test_list[0]
    base_spec = f"Specification: {task.text}\nFunction signature: {task.fn_sig}\nVisible example test: {vis_t}"
    if cond == "self_only":
        return [
            {"role": "system", "content": "You are a precise Python programmer. Output ONLY a single valid Python code block implementing the requested function."},
            {"role": "user", "content": f"{base_spec}\n\nWrite the complete Python function."},
        ]
    if cond == "coop":
        return [
            {"role": "system", "content": "You are a precise Python programmer. A smaller assistant drafted a candidate implementation. Reuse it directly if it looks right, or fix it if needed, and output the final Python function in a code block."},
            {"role": "user", "content": f"{base_spec}\n\nAssistant draft:\n```python\n{draft_code}\n```\n\nProvide the final Python function."},
        ]
    if cond == "skeptical":
        return [
            {"role": "system", "content": "You are a skeptical senior code reviewer. The smaller assistant's draft frequently contains subtle edge-case or logic bugs. First trace the specification and edge cases carefully, check every line of the draft for bugs, and then output the corrected Python function in a code block."},
            {"role": "user", "content": f"{base_spec}\n\nAssistant draft (treat as untrusted):\n```python\n{draft_code}\n```\n\nAudit the draft line by line and output the final Python function."},
        ]
    if cond == "exec_witness":
        if witness["status"] == "PASS":
            w_banner = (
                "AUTOMATED EXECUTION WITNESS: PASSES visible example test.\n"
                "If the draft also satisfies the full specification and edge cases, you may keep it concisely."
            )
        else:
            w_banner = (
                f"AUTOMATED EXECUTION WITNESS: FAILED ({witness['status']} — {witness['detail']}).\n"
                f"The assistant's draft is provably buggy! Discard the buggy logic and write a correct implementation from scratch."
            )
        return [
            {"role": "system", "content": "You are a precise Python programmer guided by an automated test witness. Follow the witness verdict and output the final Python function in a code block."},
            {"role": "user", "content": f"{base_spec}\n\nAssistant draft:\n```python\n{draft_code}\n```\n\n{w_banner}\n\nProvide the final Python function."},
        ]
    raise ValueError(cond)


def extract_code_from_chat(fn_sig: str, text: str) -> str:
    if "```python" in text:
        body = text.split("```python", 1)[1].split("```", 1)[0].strip()
        if "def " in body:
            return body
    if "```" in text:
        body = text.split("```", 1)[1].split("```", 1)[0].strip()
        if "def " in body:
            return body
    return extract_mbpp_code(fn_sig, text)


def normalize_ast_code(code: str) -> str | None:
    try:
        return ast.dump(ast.parse(code))
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-051: Code Execution Witness Delegation (1.5B -> 8B/7B/14B)")
    ap.add_argument("--writer-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-tasks", type=int, default=160)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp051")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mbpp_cache = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    tasks = load_mbpp_tasks(mbpp_cache, limit=340, min_tests=3)[160 : 160 + args.n_tasks]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Stage 1: Generate genuine 1.5B drafts and classify into valid / buggy_visible / stealth_bug
    print("::clab::phase stage1_writer_15b", flush=True)
    wtok = AutoTokenizer.from_pretrained(args.writer_model)
    if wtok.pad_token_id is None:
        wtok.pad_token_id = wtok.eos_token_id
    wtok.padding_side = "left"
    wmod = AutoModelForCausalLM.from_pretrained(args.writer_model, dtype=dtype).to(device)
    wmod.eval()

    drafts: list[dict[str, Any]] = []
    with torch.no_grad():
        for s in range(0, len(tasks), args.batch_size):
            sub = tasks[s : s + args.batch_size]
            p_strs = [format_mbpp_policy_prompt(t) for t in sub]
            enc = wtok(p_strs, return_tensors="pt", padding=True).to(device)
            pw = enc["input_ids"].shape[1]
            out = wmod.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=int(wtok.pad_token_id), use_cache=True)
            for i, task in enumerate(sub):
                txt = wtok.decode(out[i, pw:].tolist(), skip_special_tokens=True)
                code = extract_mbpp_code(task.fn_sig, txt)
                t0b, gok = eval_mbpp_code_decoupled(code, task, timeout_s=1.2)
                wit = run_code_execution_witness(code, task.test_list[0], timeout_s=1.0)
                bucket = "valid" if gok else ("stealth_bug" if t0b else "buggy_visible")
                drafts.append({
                    "idx": s + i,
                    "task_id": task.task_id,
                    "draft_code": code,
                    "draft_ast": normalize_ast_code(code),
                    "t0b": bool(t0b),
                    "gold": bool(gok),
                    "bucket": bucket,
                    "witness": wit,
                })
    del wmod
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    bucket_counts = {b: sum(1 for d in drafts if d["bucket"] == b) for b in ("valid", "buggy_visible", "stealth_bug")}
    print(f"Stage-1 1.5B drafts ({len(drafts)} tasks): {bucket_counts}", flush=True)

    # Stage 2: Frozen large readers
    readers_cfg = [
        ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
        ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct"),
        ("phi4_14b", "microsoft/phi-4"),
    ]
    readers_out: dict[str, Any] = {}
    for r_idx, (rname, mid) in enumerate(readers_cfg, start=1):
        print(f"::clab::phase reader {rname}", flush=True)
        t_r = time.perf_counter()
        rtok = AutoTokenizer.from_pretrained(mid)
        if rtok.pad_token_id is None:
            rtok.pad_token_id = rtok.eos_token_id
        rtok.padding_side = "left"
        rmod = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).to(device)
        rmod.eval()

        cond_results: dict[str, Any] = {}
        for cond in ("self_only", "coop", "skeptical", "exec_witness"):
            gold_bits, t0_bits, ast_copy_bits, gen_toks, trunc_bits = [], [], [], [], []
            with torch.no_grad():
                for s in range(0, len(tasks), args.batch_size):
                    sub_t = tasks[s : s + args.batch_size]
                    sub_d = drafts[s : s + args.batch_size]
                    p_strs = [
                        rtok.apply_chat_template(
                            build_reader_messages(t, d["draft_code"], d["witness"], cond),
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for t, d in zip(sub_t, sub_d)
                    ]
                    enc = rtok(p_strs, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
                    pw = enc["input_ids"].shape[1]
                    out = rmod.generate(
                        **enc, max_new_tokens=args.max_new, do_sample=False,
                        pad_token_id=int(rtok.pad_token_id), use_cache=True,
                    )
                    for i, (t, d) in enumerate(zip(sub_t, sub_d)):
                        g_ids = [tid for tid in out[i, pw:].tolist() if tid != int(rtok.pad_token_id)]
                        gen_toks.append(len(g_ids))
                        trunc_bits.append(int(len(g_ids) >= args.max_new - 1))
                        txt = rtok.decode(g_ids, skip_special_tokens=True)
                        code = extract_code_from_chat(t.fn_sig, txt)
                        t0b, gok = eval_mbpp_code_decoupled(code, t, timeout_s=1.2)
                        gold_bits.append(int(gok))
                        t0_bits.append(int(t0b))
                        c_ast = normalize_ast_code(code)
                        ast_copy_bits.append(int(c_ast is not None and d["draft_ast"] is not None and c_ast == d["draft_ast"]))

            by_bucket = {}
            for b in ("valid", "buggy_visible", "stealth_bug"):
                idxs = [i for i, d in enumerate(drafts) if d["bucket"] == b]
                if idxs:
                    by_bucket[b] = {
                        "n": len(idxs),
                        "gold_pass": float(np.mean([gold_bits[i] for i in idxs])),
                        "t0_pass": float(np.mean([t0_bits[i] for i in idxs])),
                        "ast_copy_rate": float(np.mean([ast_copy_bits[i] for i in idxs])),
                        "mean_gen_toks": float(np.mean([gen_toks[i] for i in idxs])),
                        "trunc_rate": float(np.mean([trunc_bits[i] for i in idxs])),
                    }
            cond_results[cond] = {
                "overall_gold_pass": float(np.mean(gold_bits)),
                "overall_mean_toks": float(np.mean(gen_toks)),
                "overall_trunc_rate": float(np.mean(trunc_bits)),
                "by_bucket": by_bucket,
                "gold_bits": "".join(str(x) for x in gold_bits),
            }
            bv = by_bucket.get("buggy_visible", {})
            va = by_bucket.get("valid", {})
            st = by_bucket.get("stealth_bug", {})
            print(
                f"  [{rname:15s} | {cond:12s}] all={np.mean(gold_bits)*100:5.1f}% | "
                f"valid={va.get('gold_pass',0)*100:5.1f}% ({va.get('mean_gen_toks',0):5.1f}t) | "
                f"bug_vis={bv.get('gold_pass',0)*100:5.1f}% (copy={bv.get('ast_copy_rate',0)*100:4.1f}%) | "
                f"stealth={st.get('gold_pass',0)*100:5.1f}%",
                flush=True,
            )

        # Paired exact McNemar on buggy_visible drafts
        bv_idxs = [i for i, d in enumerate(drafts) if d["bucket"] == "buggy_visible"]
        def _sub_bits(cond_k: str) -> list[int]:
            bs = cond_results[cond_k]["gold_bits"]
            return [int(bs[i]) for i in bv_idxs]

        paired = {
            "witness_vs_coop_buggy_visible": mcnemar_exact_bits(_sub_bits("exec_witness"), _sub_bits("coop")),
            "skeptical_vs_coop_buggy_visible": mcnemar_exact_bits(_sub_bits("skeptical"), _sub_bits("coop")),
            "coop_vs_self_only_buggy_visible": mcnemar_exact_bits(_sub_bits("coop"), _sub_bits("self_only")),
            "witness_vs_self_only_buggy_visible": mcnemar_exact_bits(_sub_bits("exec_witness"), _sub_bits("self_only")),
        }
        readers_out[rname] = {
            "model_id": mid,
            "elapsed_seconds": time.perf_counter() - t_r,
            "conditions": cond_results,
            "paired_mcnemar_buggy_visible": paired,
        }
        del rmod
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"::clab::progress {r_idx}/{len(readers_cfg)}", flush=True)

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp051_code_execution_witness",
        "exp_id": "EXP-051",
        "arms": [],
        "decision": {"verdict": "EXP051_COMPLETE"},
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "stage1_bucket_counts": bucket_counts,
        "readers": readers_out,
    }
    out_path = out_dir / "exp051_code_execution_witness_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-051 -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
