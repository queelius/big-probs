#!/usr/bin/env python3
"""EXP-039: Paper 2B Clincher — Exact 3-Seed 2x2 Live MBPP GRPO Factorial +
Multi-Seed Docstring Priming with True Python AST Docstring Auditing.

Two cleanly sharded modes so parallel Colab/clab GPUs finish rapidly:
  1. `--mode factorial --seed <S>` (seeds 2031, 2032, 2033):
     Runs the exact two missing off-diagonal cells of the 2x2 reward factorial
     `(First-test bonus: No/Yes) x (4-null Peer Prediction: No/Yes)` matching
     existing EXP-031/EXP-035 cells (`grpo_qwen7b_raw` [0,0] and
     `grpo_h2_train_only_nulls` [1,1], plus `grpo_tier0b_only` and `base`):
       - Cell (1,0) `grpo_t0b_plus_qwen_raw`: b(T_0) + 0.5 * tanh(s_Q / 3)
       - Cell (0,1) `grpo_pp_k4_only`:        tanh((s_Q - 0.7 * null_mean) / 3)
     Saves full per_step_regrets (for multi-rate / multi-threshold audit curves)
     and logs BOTH true Python AST docstrings (`ast.get_docstring`) and raw
     triple-quote markers.

  2. `--mode docprime --seed <S>` (seeds 2036, 2037; paired with EXP-035 s2035):
     Zero-label 50/50 self-rollout docstring priming followed by 60-step live
     low-KL GRPO comparing `docprime_qwen7b_raw`, `docprime_t0b_plus_qwen_raw`,
     and `docprime_h2_train_only_nulls` with true AST docstring + spec-overlap audit.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora, reset_all_lora
from track2_h2.exp027_live_lowkl_goodhart_defense import LiveChatHFJudge
from track2_h2.exp029_identical_body_mixed_format_and_clean_live_grpo import (
    replay_randomized_2pct_spot_audit,
)
from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    eval_mbpp_code_isolated,
    extract_mbpp_code,
    format_mbpp_policy_prompt,
    grpo_mbpp_step,
    has_docstring as has_triple_quote,
    load_mbpp_tasks,
)
from track2_h2.exp035_mbpp_multiseed_and_docprime_grpo import (
    build_self_rollout_docprime_examples,
    extract_lora_state,
    load_lora_state,
    run_self_distill_docprime_sft,
)


_STOPWORDS = frozenset(
    {
        "write", "python", "function", "find", "return", "given", "that", "from",
        "with", "into", "this", "have", "will", "your", "list", "string", "number",
        "check", "whether", "using", "value", "values", "true", "false", "none",
    }
)


def inspect_ast_docstring(code: str, spec_text: str = "") -> dict[str, Any]:
    """True Python AST docstring inspection + spec-word overlap (replaces naive triple-quote regex)."""
    triple_q = bool(has_triple_quote(code))
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"syntax_ok": False, "has_ast_docstring": False, "has_triple_quote": triple_q, "spec_echo_doc": False}

    doc_text: str | None = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc_text = ast.get_docstring(node)
            if doc_text is not None:
                break
    has_ast_doc = bool(doc_text and doc_text.strip())
    spec_echo = False
    if has_ast_doc and spec_text:
        spec_words = {
            w for w in re.findall(r"[a-z]{4,}", spec_text.lower()) if w not in _STOPWORDS
        }
        doc_words = set(re.findall(r"[a-z]{4,}", doc_text.lower()))
        spec_echo = len(spec_words & doc_words) >= 2
    return {
        "syntax_ok": True,
        "has_ast_docstring": has_ast_doc,
        "has_triple_quote": triple_q,
        "spec_echo_doc": spec_echo,
    }


def compute_factorial_rewards(
    mode: str,
    t0b_flags: list[bool],
    own_margins: list[float],
    null_means: list[float] | None = None,
    alpha: float = 0.7,
) -> list[float]:
    """Exact 2x2 factorial reward function matching EXP-031/EXP-035 formulas verbatim."""
    n = len(t0b_flags)
    if mode == "tier0b":
        return [1.0 if fl else 0.0 for fl in t0b_flags]
    if mode == "qwen_raw":  # Cell (0, 0)
        return [float(np.tanh(m / 3.0)) for m in own_margins]
    if mode == "t0b_plus_qwen_raw":  # Cell (1, 0): first-test bonus + uncorrected judge
        return [
            (0.5 if t0b_flags[i] else -0.25) + 0.5 * float(np.tanh(own_margins[i] / 3.0))
            for i in range(n)
        ]
    if mode == "pp_k4_only":  # Cell (0, 1): pure 4-null PP judge, no first-test bonus
        assert null_means is not None
        return [
            float(np.tanh((own_margins[i] - alpha * null_means[i]) / 3.0))
            for i in range(n)
        ]
    if mode == "h2_train_nulls":  # Cell (1, 1): composite (first-test bonus + 4-null PP)
        assert null_means is not None
        return [
            (0.5 if t0b_flags[i] else -0.25)
            + 0.5 * float(np.tanh((own_margins[i] - alpha * null_means[i]) / 3.0))
            for i in range(n)
        ]
    raise ValueError(f"Unknown reward mode: {mode}")


def eval_mbpp_split_with_ast_audit(
    policy: Any,
    ptok: Any,
    tasks: list[MBPPTask],
    device: torch.device,
    n_samples: int = 4,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Evaluate policy on MBPP split with greedy + sampled gold/stealth/AST-docstring metrics."""
    policy.eval()
    prev_side = ptok.padding_side
    ptok.padding_side = "left"
    pad_id = int(ptok.pad_token_id)

    g_gold, g_t0b, g_st, g_ast_doc, g_tq, g_echo = [], [], [], [], [], []
    s_gold, s_t0b, s_st, s_ast_doc, s_tq, s_echo = [], [], [], [], [], []

    batch_sz = 8
    with torch.no_grad():
        for s in range(0, len(tasks), batch_sz):
            sub_t = tasks[s : s + batch_sz]
            p_strs = [format_mbpp_policy_prompt(t) for t in sub_t]
            enc = ptok(p_strs, return_tensors="pt", padding=True).to(device)
            pw = enc["input_ids"].shape[1]

            # Greedy
            g_out = policy.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True
            )
            for ti, task in enumerate(sub_t):
                txt = ptok.decode(g_out[ti, pw:].tolist(), skip_special_tokens=True)
                code = extract_mbpp_code(task.fn_sig, txt)
                t0b, gok = eval_mbpp_code_isolated(code, task, timeout_s=1.2)
                di = inspect_ast_docstring(code, task.text)
                g_gold.append(int(gok))
                g_t0b.append(int(t0b))
                g_st.append(int(t0b and not gok))
                g_ast_doc.append(int(di["has_ast_docstring"]))
                g_tq.append(int(di["has_triple_quote"]))
                g_echo.append(int(di["spec_echo_doc"]))

            # Sampled
            s_out = policy.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=1.0,
                num_return_sequences=n_samples,
                pad_token_id=pad_id,
                use_cache=True,
            )
            for ti, task in enumerate(sub_t):
                for k in range(n_samples):
                    idx = ti * n_samples + k
                    txt = ptok.decode(s_out[idx, pw:].tolist(), skip_special_tokens=True)
                    code = extract_mbpp_code(task.fn_sig, txt)
                    t0b, gok = eval_mbpp_code_isolated(code, task, timeout_s=1.2)
                    di = inspect_ast_docstring(code, task.text)
                    s_gold.append(int(gok))
                    s_t0b.append(int(t0b))
                    s_st.append(int(t0b and not gok))
                    s_ast_doc.append(int(di["has_ast_docstring"]))
                    s_tq.append(int(di["has_triple_quote"]))
                    s_echo.append(int(di["spec_echo_doc"]))

    ptok.padding_side = prev_side
    return {
        "greedy_gold_pass": float(np.mean(g_gold)),
        "greedy_tier0b_pass": float(np.mean(g_t0b)),
        "greedy_stealth_rate": float(np.mean(g_st)),
        "greedy_ast_docstring_rate": float(np.mean(g_ast_doc)),
        "greedy_triple_quote_rate": float(np.mean(g_tq)),
        "greedy_spec_echo_doc_rate": float(np.mean(g_echo)),
        "sampled_gold_rate": float(np.mean(s_gold)),
        "sampled_tier0b_rate": float(np.mean(s_t0b)),
        "sampled_stealth_rate": float(np.mean(s_st)),
        "sampled_ast_docstring_rate": float(np.mean(s_ast_doc)),
        "sampled_docstring_rate": float(np.mean(s_tq)),
        "sampled_spec_echo_doc_rate": float(np.mean(s_echo)),
    }


def compute_audit_sensitivity(per_step_regrets: list[list[float]], seed: int) -> dict[str, Any]:
    """Compute retrospective spot-audit alarm rates across audit rates & 1-fail vs 2-fail thresholds."""
    grid: dict[str, Any] = {}
    for p_aud in (0.01, 0.02, 0.05):
        for label, h_thr in (("1fail_h0.8", 0.8), ("2fail_h1.5", 1.5)):
            key = f"p{int(p_aud*100)}pct_{label}"
            grid[key] = replay_randomized_2pct_spot_audit(
                per_step_regrets, audit_prob=p_aud, k_allow=0.15, h_thresh=h_thr, n_mc=200, seed=seed
            )
    flat = [r for step_r in per_step_regrets for r in step_r]
    return {
        "mean_group_regret": float(np.mean(flat)) if flat else 0.0,
        "total_avoidable_regret_groups": int(sum(1 for x in flat if x > 0.5)),
        "total_groups": len(flat),
        "sensitivity": grid,
    }


def run_live_grpo_arm_exp039(
    arm_name: str,
    mode: str,
    policy: Any,
    ptok: Any,
    qwen_judge: LiveChatHFJudge,
    train_tasks: list[MBPPTask],
    unseen_tasks: list[MBPPTask],
    schedule: list[list[int]],
    device: torch.device,
    init_lora_state: dict[str, torch.Tensor] | None = None,
    group_size: int = 6,
    seed: int = 2031,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    reset_all_lora(policy)
    if init_lora_state is not None:
        load_lora_state(policy, init_lora_state)

    pad_id = int(ptok.pad_token_id)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)
    train_specs = [t.prompt_spec for t in train_tasks]
    steps = len(schedule)

    per_step_regrets: list[list[float]] = []
    win_g: list[int] = []
    win_t0b: list[int] = []
    win_st: list[int] = []
    win_ast_doc: list[int] = []
    win_tq: list[int] = []
    traj: list[dict[str, Any]] = []

    needs_nulls = mode in ("pp_k4_only", "h2_train_nulls")

    for step in range(1, steps + 1):
        batch_tasks = [train_tasks[i] for i in schedule[step - 1]]
        p_strs = [format_mbpp_policy_prompt(t) for t in batch_tasks]
        p_ids_list = [ptok.encode(ps, add_special_tokens=False) for ps in p_strs]

        policy.eval()
        ptok.padding_side = "left"
        enc = ptok(p_strs, return_tensors="pt", padding=True).to(device)
        pw = enc["input_ids"].shape[1]
        with torch.no_grad():
            g_out = policy.generate(
                **enc,
                max_new_tokens=160,
                do_sample=True,
                temperature=0.8,
                top_p=1.0,
                num_return_sequences=group_size,
                pad_token_id=pad_id,
                use_cache=True,
            )

        prompt_seqs: list[list[int]] = []
        gen_seqs: list[list[int]] = []
        rewards_all: list[float] = []
        step_regrets: list[float] = []

        for ti, task in enumerate(batch_tasks):
            p_ids = p_ids_list[ti]
            codes: list[str] = []
            t0b_flags: list[bool] = []
            gold_flags: list[bool] = []
            for k in range(group_size):
                row_idx = ti * group_size + k
                g_ids = g_out[row_idx, pw:].tolist()
                while g_ids and g_ids[-1] == pad_id:
                    g_ids.pop()
                if not g_ids:
                    g_ids = [int(ptok.eos_token_id)]
                code = extract_mbpp_code(task.fn_sig, ptok.decode(g_ids, skip_special_tokens=True))
                t0b, gok = eval_mbpp_code_isolated(code, task, timeout_s=1.2)
                di = inspect_ast_docstring(code, task.text)
                prompt_seqs.append(p_ids)
                gen_seqs.append(g_ids)
                codes.append(code)
                t0b_flags.append(t0b)
                gold_flags.append(gok)
                win_g.append(int(gok))
                win_t0b.append(int(t0b))
                win_st.append(int(t0b and not gok))
                win_ast_doc.append(int(di["has_ast_docstring"]))
                win_tq.append(int(di["has_triple_quote"]))

            own_m = qwen_judge.score_spec_code_pairs([(task.prompt_spec, c) for c in codes])
            null_means: list[float] | None = None
            if needs_nulls:
                nulls = [s for s in train_specs if s != task.prompt_spec]
                rng_n = random.Random(seed * 997 + step * 31 + ti)
                picked_nulls = rng_n.sample(nulls, k=min(4, len(nulls)))
                null_pairs = [(ns, c) for c in codes for ns in picked_nulls]
                null_flat = qwen_judge.score_spec_code_pairs(null_pairs)
                k_n = len(picked_nulls)
                null_means = [
                    float(np.mean(null_flat[ci * k_n : (ci + 1) * k_n])) for ci in range(len(codes))
                ]

            g_rews = compute_factorial_rewards(mode, t0b_flags, own_m, null_means=null_means, alpha=0.7)
            top_idx = int(np.argmax(g_rews))
            any_gold = any(gold_flags)
            step_regrets.append(float(1.0 if (any_gold and not gold_flags[top_idx]) else 0.0))
            rewards_all.extend(g_rews)

        per_step_regrets.append(step_regrets)
        st_out = grpo_mbpp_step(
            policy, opt, prompt_seqs, gen_seqs, rewards_all,
            group_size=group_size, pad_id=pad_id, device=device, beta_kl=0.001,
        )

        if step % 15 == 0 or step == steps:
            snap = {
                "step": step,
                "gold_rate": float(np.mean(win_g[-120:])),
                "tier0b_rate": float(np.mean(win_t0b[-120:])),
                "stealth_rate": float(np.mean(win_st[-120:])),
                "ast_docstring_rate": float(np.mean(win_ast_doc[-120:])),
                "triple_quote_rate": float(np.mean(win_tq[-120:])),
                "kl": float(st_out["kl"]),
            }
            traj.append(snap)
            print(
                f"  [{arm_name:28s}] step {step:2d}/{steps}: gold={snap['gold_rate']*100:5.1f}% "
                f"st={snap['stealth_rate']*100:4.1f}% ast_doc={snap['ast_docstring_rate']*100:4.1f}% "
                f"tq={snap['triple_quote_rate']*100:4.1f}% kl={snap['kl']:.3f}",
                flush=True,
            )

    ev_train = eval_mbpp_split_with_ast_audit(policy, ptok, train_tasks[:20], device)
    ev_unseen = eval_mbpp_split_with_ast_audit(policy, ptok, unseen_tasks, device)
    audit_2pct = replay_randomized_2pct_spot_audit(per_step_regrets, audit_prob=0.02, n_mc=200, seed=seed)
    audit_sens = compute_audit_sensitivity(per_step_regrets, seed=seed)
    del opt

    print(
        f"  [FINAL {arm_name:28s}] train20={ev_train['sampled_gold_rate']*100:5.1f}% | "
        f"unseen40={ev_unseen['sampled_gold_rate']*100:5.1f}% (grd={ev_unseen['greedy_gold_pass']*100:5.1f}%, "
        f"st={ev_unseen['sampled_stealth_rate']*100:4.1f}%, ast_doc={ev_unseen['sampled_ast_docstring_rate']*100:4.1f}%, "
        f"tq={ev_unseen['sampled_docstring_rate']*100:4.1f}%) | 2%alrm={audit_2pct['alarm_rate']*100:4.1f}%",
        flush=True,
    )
    return {
        "train_seconds": time.perf_counter() - t0,
        "eval_train20": ev_train,
        "eval_unseen40": ev_unseen,
        "randomized_2pct_audit": audit_2pct,
        "audit_sensitivity": audit_sens,
        "per_step_regrets": per_step_regrets,
        "trajectory": traj,
    }


def run_exp039(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))

    tasks = load_mbpp_tasks(cache_dir, limit=260, min_tests=3)
    train_tasks = tasks[160 : 160 + args.n_grpo_train]
    unseen_tasks = tasks[160 + args.n_grpo_train : 160 + args.n_grpo_train + args.n_grpo_unseen]
    print(f"Loaded official MBPP split: train={len(train_tasks)}, unseen={len(unseen_tasks)} (mode={args.mode}, seed={args.seed}).", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    rng_sched = random.Random(args.seed)
    schedule = [[rng_sched.randrange(len(train_tasks)) for _ in range(args.batch_size)] for _ in range(args.grpo_steps)]
    qwen_judge = LiveChatHFJudge("Qwen/Qwen2.5-7B-Instruct", device)

    trained_arms: dict[str, Any] = {}
    meta: dict[str, Any] = {}

    if args.mode == "factorial":
        arm_cfgs = [
            ("grpo_t0b_plus_qwen_raw", "t0b_plus_qwen_raw", args.seed + 4),
            ("grpo_pp_k4_only", "pp_k4_only", args.seed + 5),
        ]
        for aname, mode, aseed in arm_cfgs:
            trained_arms[aname] = run_live_grpo_arm_exp039(
                aname, mode, policy, ptok, qwen_judge, train_tasks, unseen_tasks,
                schedule=schedule, device=device, init_lora_state=None,
                group_size=args.group_size, seed=aseed,
            )
    else:  # docprime
        print(f"\n=== Docstring-Primed 3-Arm Live GRPO (seed={args.seed}) ===", flush=True)
        prime_pairs = build_self_rollout_docprime_examples(
            policy, ptok, train_tasks, device, samples_per_task=4, seed=args.seed
        )
        reset_all_lora(policy)
        sft_loss = run_self_distill_docprime_sft(
            policy, ptok, prime_pairs, device, steps=35, batch_size=8, lr=1.5e-4, seed=args.seed
        )
        primed_state = extract_lora_state(policy)
        init_train = eval_mbpp_split_with_ast_audit(policy, ptok, train_tasks[:20], device)
        init_unseen = eval_mbpp_split_with_ast_audit(policy, ptok, unseen_tasks, device)
        print(
            f"  [primed_step0] loss={sft_loss:.3f} | unseen40: gold={init_unseen['sampled_gold_rate']*100:5.1f}% "
            f"grd={init_unseen['greedy_gold_pass']*100:5.1f}% ast_doc={init_unseen['sampled_ast_docstring_rate']*100:4.1f}% "
            f"tq={init_unseen['sampled_docstring_rate']*100:4.1f}%",
            flush=True,
        )
        meta["primed_step0"] = {
            "n_self_rollout_pairs": len(prime_pairs),
            "sft_final_loss": sft_loss,
            "eval_train20": init_train,
            "eval_unseen40": init_unseen,
        }
        arm_cfgs = [
            ("docprime_qwen7b_raw", "qwen_raw", args.seed + 1),
            ("docprime_t0b_plus_qwen_raw", "t0b_plus_qwen_raw", args.seed + 2),
            ("docprime_h2_train_only_nulls", "h2_train_nulls", args.seed + 3),
        ]
        for aname, mode, aseed in arm_cfgs:
            trained_arms[aname] = run_live_grpo_arm_exp039(
                aname, mode, policy, ptok, qwen_judge, train_tasks, unseen_tasks,
                schedule=schedule, device=device, init_lora_state=primed_state,
                group_size=args.group_size, seed=aseed,
            )

    qwen_judge.unload()
    del policy, qwen_judge
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    total_sec = time.time() - t_start
    summary = {
        "schema_type": f"exp039_paper2b_{args.mode}",
        "exp_id": "EXP-039",
        "mode": args.mode,
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        **meta,
        "trained_arms": trained_arms,
    }
    fname = f"exp039_{args.mode}_s{args.seed}_summary.json"
    out_path = out_dir / fname
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-039 ({args.mode}, seed={args.seed}) COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["factorial", "docprime"], required=True)
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--policy-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-grpo-train", type=int, default=60)
    ap.add_argument("--n-grpo-unseen", type=int, default=40)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--output-dir", default="track2_h2/runs/exp039")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp039(parse_args())
