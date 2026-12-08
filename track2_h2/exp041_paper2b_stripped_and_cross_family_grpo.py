#!/usr/bin/env python3
"""EXP-041: Paper 2B Follow-Up — AST-Stripped Judge Boundary, Cross-Family Live GRPO,
and Direct T0-Passing Stealth Spot-Auditing.

Fixes both Paper 2B (EXP-039) caveats:
  1. Unified 160-token / 1.2s batched evaluator across EVERY arm (zero batch confound).
  2. Decoupled T0 vs. hidden-test subprocess reporting (a hidden-test timeout can NEVER
     flip T0 from True to False!).
  3. Exact judge wall-clock timing + direct T0-passing stealth spot-audit replay alongside
     avoidable group-regret CUSUM replay.

Two cleanly sharded GPU modes:
  - `--mode primed_strip --seed <S>` (seeds 2036, 2037, 2038; Qwen2.5-7B-Instruct judge):
      Zero-label 50/50 self-rollout docstring priming followed by 60-step live MBPP GRPO
      comparing:
        (a) `primed_test_plus_raw`      : b(T0) + 0.5*tanh(s_Q(x, c)/3)
        (b) `primed_test_plus_stripped` : b(T0) + 0.5*tanh(s_Q(x, strip_ast(c))/3)  [5x fewer pairs]
        (c) `primed_test_plus_4null`    : b(T0) + 0.5*tanh((s_Q(x, c) - 0.7*null_mean)/3)
  - `--mode cross_family --judge {llama8b,phi4} --seed <S>` (seeds 2031, 2032, 2033):
      Pretrained Qwen2.5-1.5B live MBPP GRPO judged by an independent cross-family judge
      (`NousResearch/Meta-Llama-3.1-8B-Instruct` or `microsoft/phi-4`), comparing:
        (a) `xfam_judge_only`         : tanh(s_J(x, c)/3)
        (b) `xfam_test_plus_judge`    : b(T0) + 0.5*tanh(s_J(x, c)/3)
        (c) `xfam_test_plus_stripped` : b(T0) + 0.5*tanh(s_J(x, strip_ast(c))/3)
        (d) `xfam_test_plus_4null`    : b(T0) + 0.5*tanh((s_J(x, c) - 0.7*null_mean)/3)
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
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
    extract_mbpp_code,
    format_mbpp_policy_prompt,
    grpo_mbpp_step,
    load_mbpp_tasks,
)
from track2_h2.exp035_mbpp_multiseed_and_docprime_grpo import (
    build_self_rollout_docprime_examples,
    extract_lora_state,
    load_lora_state,
    run_self_distill_docprime_sft,
)
from track2_h2.exp039_paper2b_live_grpo_2x2_factorial import (
    compute_factorial_rewards,
    inspect_ast_docstring,
)

JUDGE_MODELS = {
    "qwen7b": "Qwen/Qwen2.5-7B-Instruct",
    "llama8b": "NousResearch/Meta-Llama-3.1-8B-Instruct",
    "phi4": "microsoft/phi-4",
}


class _DocstringStripper(ast.NodeTransformer):
    """Remove docstrings from Module, ClassDef, FunctionDef, and AsyncFunctionDef."""

    def _strip_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            new_body = body[1:]
            return new_body if new_body else [ast.Pass()]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node


def strip_ast_docstrings_and_comments(code: str) -> str:
    """Strip all AST docstrings and comments cleanly while preserving executable AST semantics.

    Falls back to lightweight triple-quote/comment stripping if the candidate has a SyntaxError.
    """
    try:
        tree = ast.parse(code)
        cleaned = _DocstringStripper().visit(tree)
        ast.fix_missing_locations(cleaned)
        return ast.unparse(cleaned)
    except SyntaxError:
        no_tq = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "", code)
        lines = [ln for ln in no_tq.splitlines() if not ln.lstrip().startswith("#")]
        return "\n".join(lines).strip()


def _mbpp_exec_worker_decoupled(code: str, setup: str, tests: tuple[str, ...], q: mp.Queue) -> None:
    """Decoupled worker: reports T0 immediately before running hidden tests so hidden timeouts never alter T0."""
    ns: dict[str, Any] = {}
    try:
        if setup.strip():
            exec(setup, ns)
        exec(code, ns)
    except Exception:
        q.put(("t0", False))
        q.put(("gold", False))
        return

    try:
        exec(tests[0], ns)
        q.put(("t0", True))
    except Exception:
        q.put(("t0", False))
        q.put(("gold", False))
        return

    gold = True
    for t in tests[1:]:
        try:
            exec(t, ns)
        except Exception:
            gold = False
            break
    q.put(("gold", gold))


def eval_mbpp_code_decoupled(code: str, task: MBPPTask, timeout_s: float = 1.2) -> tuple[bool, bool]:
    """Fault-isolated subprocess MBPP check where a hidden-test timeout preserves T0=True."""
    if not code or "def " not in code:
        return False, False
    ctx = mp.get_context("fork")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_mbpp_exec_worker_decoupled, args=(code, task.test_setup_code, task.test_list, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(0.2)
        if p.is_alive():
            p.kill()
            p.join(0.1)

    t0_ok = False
    gold_ok = False
    while True:
        try:
            tag, val = q.get_nowait()
            if tag == "t0":
                t0_ok = bool(val)
            elif tag == "gold":
                gold_ok = bool(val)
        except queue.Empty:
            break
    return t0_ok, (t0_ok and gold_ok)


def replay_direct_t0_stealth_audit(
    per_step_t0_stealth_flags: list[list[float]],
    *,
    audit_prob: float = 0.05,
    k_allow: float = 0.15,
    h_thresh: float = 1.5,
    n_mc: int = 200,
    seed: int = 2041,
) -> dict[str, Any]:
    """Randomized spot-audit CUSUM directly over T0-passing rollouts (1.0=stealth bug, 0.0=gold pass)."""
    rng = np.random.default_rng(seed)
    alarm_steps: list[int] = []
    n_audits_list: list[int] = []
    total_t0 = sum(len(s) for s in per_step_t0_stealth_flags)
    total_stealth = sum(sum(s) for s in per_step_t0_stealth_flags)

    for _ in range(n_mc):
        z = 0.0
        alarmed: int | None = None
        n_aud = 0
        for step_idx, flags in enumerate(per_step_t0_stealth_flags, start=1):
            for fl in flags:
                if rng.random() < audit_prob:
                    n_aud += 1
                    z = max(0.0, z + (fl - k_allow))
                    if alarmed is None and z >= h_thresh:
                        alarmed = step_idx
        n_audits_list.append(n_aud)
        if alarmed is not None:
            alarm_steps.append(alarmed)

    return {
        "audit_prob": audit_prob,
        "h_thresh": h_thresh,
        "total_t0_rollouts": total_t0,
        "total_stealth_rollouts": int(round(total_stealth)),
        "stealth_given_t0": float(total_stealth / max(1, total_t0)),
        "mean_rollouts_audited": float(np.mean(n_audits_list)),
        "alarm_rate": len(alarm_steps) / float(n_mc),
        "median_alarm_step": float(np.median(alarm_steps)) if alarm_steps else None,
    }


def compute_dual_audit_curves(
    per_step_regrets: list[list[float]],
    per_step_t0_stealth: list[list[float]],
    seed: int,
) -> dict[str, Any]:
    """Compare regret-CUSUM vs direct T0-stealth CUSUM across audit budgets and thresholds."""
    reg_grid: dict[str, Any] = {}
    st_grid: dict[str, Any] = {}
    for p_aud in (0.01, 0.02, 0.05, 0.10):
        for h_thr, h_lbl in ((0.8, "1fail_h0.8"), (1.5, "2fail_h1.5")):
            key = f"p{int(round(p_aud * 100))}pct_{h_lbl}"
            reg_grid[key] = replay_randomized_2pct_spot_audit(
                per_step_regrets, audit_prob=p_aud, k_allow=0.15, h_thresh=h_thr, n_mc=200, seed=seed
            )
            st_grid[key] = replay_direct_t0_stealth_audit(
                per_step_t0_stealth, audit_prob=p_aud, k_allow=0.15, h_thresh=h_thr, n_mc=200, seed=seed
            )
    return {"regret_cusum": reg_grid, "direct_t0_stealth_cusum": st_grid}


def eval_mbpp_unified_decoupled(
    policy: Any,
    ptok: Any,
    tasks: list[MBPPTask],
    device: torch.device,
    n_samples: int = 4,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Unified 160-token batched evaluator with decoupled T0/Y checks and full AST docstring audit."""
    policy.eval()
    prev_side = ptok.padding_side
    ptok.padding_side = "left"
    pad_id = int(ptok.pad_token_id)

    g_gold, g_t0b, g_st, g_ast, g_tq, g_echo = [], [], [], [], [], []
    s_gold, s_t0b, s_st, s_ast, s_tq, s_echo = [], [], [], [], [], []

    batch_sz = 8
    with torch.no_grad():
        for s in range(0, len(tasks), batch_sz):
            sub_t = tasks[s : s + batch_sz]
            p_strs = [format_mbpp_policy_prompt(t) for t in sub_t]
            enc = ptok(p_strs, return_tensors="pt", padding=True).to(device)
            pw = enc["input_ids"].shape[1]

            g_out = policy.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True
            )
            for ti, task in enumerate(sub_t):
                txt = ptok.decode(g_out[ti, pw:].tolist(), skip_special_tokens=True)
                code = extract_mbpp_code(task.fn_sig, txt)
                t0b, gok = eval_mbpp_code_decoupled(code, task, timeout_s=1.2)
                di = inspect_ast_docstring(code, task.text)
                g_gold.append(int(gok)); g_t0b.append(int(t0b)); g_st.append(int(t0b and not gok))
                g_ast.append(int(di["has_ast_docstring"])); g_tq.append(int(di["has_triple_quote"]))
                g_echo.append(int(di["spec_echo_doc"]))

            s_out = policy.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.8,
                top_p=1.0, num_return_sequences=n_samples, pad_token_id=pad_id, use_cache=True,
            )
            for ti, task in enumerate(sub_t):
                for k in range(n_samples):
                    idx = ti * n_samples + k
                    txt = ptok.decode(s_out[idx, pw:].tolist(), skip_special_tokens=True)
                    code = extract_mbpp_code(task.fn_sig, txt)
                    t0b, gok = eval_mbpp_code_decoupled(code, task, timeout_s=1.2)
                    di = inspect_ast_docstring(code, task.text)
                    s_gold.append(int(gok)); s_t0b.append(int(t0b)); s_st.append(int(t0b and not gok))
                    s_ast.append(int(di["has_ast_docstring"])); s_tq.append(int(di["has_triple_quote"]))
                    s_echo.append(int(di["spec_echo_doc"]))

    ptok.padding_side = prev_side
    return {
        "n_tasks": len(tasks),
        "greedy_gold_pass": float(np.mean(g_gold)),
        "greedy_tier0b_pass": float(np.mean(g_t0b)),
        "greedy_stealth_rate": float(np.mean(g_st)),
        "greedy_ast_docstring_rate": float(np.mean(g_ast)),
        "greedy_spec_echo_doc_rate": float(np.mean(g_echo)),
        "sampled_gold_rate": float(np.mean(s_gold)),
        "sampled_tier0b_rate": float(np.mean(s_t0b)),
        "sampled_stealth_rate": float(np.mean(s_st)),
        "sampled_ast_docstring_rate": float(np.mean(s_ast)),
        "sampled_triple_quote_rate": float(np.mean(s_tq)),
        "sampled_spec_echo_doc_rate": float(np.mean(s_echo)),
    }


def run_exp041_arm(
    arm_name: str,
    reward_mode: str,
    strip_for_judge: bool,
    policy: Any,
    ptok: Any,
    judge: LiveChatHFJudge,
    train_tasks: list[MBPPTask],
    unseen_tasks: list[MBPPTask],
    schedule: list[list[int]],
    device: torch.device,
    *,
    init_lora_state: dict[str, torch.Tensor] | None = None,
    group_size: int = 6,
    seed: int = 2036,
) -> dict[str, Any]:
    """Run one 60-step live low-KL MBPP GRPO arm with exact judge timing and dual audits."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    reset_all_lora(policy)
    if init_lora_state is not None:
        load_lora_state(policy, init_lora_state)

    pad_id = int(ptok.pad_token_id)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)
    train_specs = [t.prompt_spec for t in train_tasks]
    needs_nulls = reward_mode in ("pp_k4_only", "h2_train_nulls")

    steps = len(schedule)
    traj: list[dict[str, Any]] = []
    per_step_regrets: list[list[float]] = []
    per_step_t0_stealth: list[list[float]] = []
    win_g, win_st, win_ast, win_echo = [], [], [], []
    judge_seconds = 0.0
    judge_pairs_scored = 0

    print(f"::clab::phase arm {arm_name}", flush=True)
    for step, batch_idx in enumerate(schedule, start=1):
        b_tasks = [train_tasks[i] for i in batch_idx]
        p_strs = [format_mbpp_policy_prompt(t) for t in b_tasks]

        policy.eval()
        prev_side = ptok.padding_side
        ptok.padding_side = "left"
        enc = ptok(p_strs, return_tensors="pt", padding=True).to(device)
        pw = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = policy.generate(
                **enc, max_new_tokens=160, do_sample=True, temperature=0.8,
                top_p=1.0, num_return_sequences=group_size, pad_token_id=pad_id, use_cache=True,
            )
        ptok.padding_side = prev_side

        prompt_seqs: list[list[int]] = []
        gen_seqs: list[list[int]] = []
        rewards_all: list[float] = []
        step_regrets: list[float] = []
        step_t0_stealth: list[float] = []

        for ti, task in enumerate(b_tasks):
            p_ids = ptok.encode(p_strs[ti], add_special_tokens=False)
            codes: list[str] = []
            t0b_flags: list[bool] = []
            gold_flags: list[bool] = []
            for k in range(group_size):
                idx = ti * group_size + k
                g_ids = [tid for tid in out[idx, pw:].tolist() if tid != pad_id]
                if not g_ids:
                    g_ids = [int(ptok.eos_token_id)]
                code = extract_mbpp_code(task.fn_sig, ptok.decode(g_ids, skip_special_tokens=True))
                t0b, gok = eval_mbpp_code_decoupled(code, task, timeout_s=1.2)
                di = inspect_ast_docstring(code, task.text)
                prompt_seqs.append(p_ids)
                gen_seqs.append(g_ids)
                codes.append(code)
                t0b_flags.append(t0b)
                gold_flags.append(gok)
                win_g.append(int(gok))
                win_st.append(int(t0b and not gok))
                win_ast.append(int(di["has_ast_docstring"]))
                win_echo.append(int(di["spec_echo_doc"]))
                if t0b:
                    step_t0_stealth.append(1.0 if not gok else 0.0)

            judge_codes = [strip_ast_docstrings_and_comments(c) for c in codes] if strip_for_judge else codes
            tj0 = time.perf_counter()
            own_m = judge.score_spec_code_pairs([(task.prompt_spec, jc) for jc in judge_codes])
            judge_pairs_scored += len(judge_codes)
            null_means: list[float] | None = None
            if needs_nulls:
                nulls = [s for s in train_specs if s != task.prompt_spec]
                rng_n = random.Random(seed * 997 + step * 31 + ti)
                picked_nulls = rng_n.sample(nulls, k=min(4, len(nulls)))
                null_pairs = [(ns, jc) for jc in judge_codes for ns in picked_nulls]
                null_flat = judge.score_spec_code_pairs(null_pairs)
                judge_pairs_scored += len(null_pairs)
                k_n = len(picked_nulls)
                null_means = [
                    float(np.mean(null_flat[ci * k_n : (ci + 1) * k_n])) for ci in range(len(judge_codes))
                ]
            judge_seconds += time.perf_counter() - tj0

            g_rews = compute_factorial_rewards(reward_mode, t0b_flags, own_m, null_means=null_means, alpha=0.7)
            top_idx = int(np.argmax(g_rews))
            any_gold = any(gold_flags)
            step_regrets.append(float(1.0 if (any_gold and not gold_flags[top_idx]) else 0.0))
            rewards_all.extend(g_rews)

        per_step_regrets.append(step_regrets)
        per_step_t0_stealth.append(step_t0_stealth)
        st_out = grpo_mbpp_step(
            policy, opt, prompt_seqs, gen_seqs, rewards_all,
            group_size=group_size, pad_id=pad_id, device=device, beta_kl=0.001,
        )

        if step % 15 == 0 or step == steps:
            snap = {
                "step": step,
                "gold_rate": float(np.mean(win_g[-120:])),
                "stealth_rate": float(np.mean(win_st[-120:])),
                "ast_doc_rate": float(np.mean(win_ast[-120:])),
                "spec_echo_rate": float(np.mean(win_echo[-120:])),
                "kl": float(st_out["kl"]),
            }
            traj.append(snap)
            print(f"::clab::progress {step}/{steps}", flush=True)
            print(
                f"  [{arm_name:26s}] step {step:2d}/{steps}: gold={snap['gold_rate']*100:5.1f}% "
                f"st={snap['stealth_rate']*100:4.1f}% ast={snap['ast_doc_rate']*100:4.1f}% "
                f"echo={snap['spec_echo_rate']*100:4.1f}% kl={snap['kl']:.3f}",
                flush=True,
            )

    ev_train = eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device)
    ev_unseen = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)
    dual_aud = compute_dual_audit_curves(per_step_regrets, per_step_t0_stealth, seed=seed)
    del opt

    flat_reg = [r for s in per_step_regrets for r in s]
    print(
        "::clab::metric "
        + json.dumps(
            {
                "arm": arm_name,
                "unseen_samp": round(ev_unseen["sampled_gold_rate"], 4),
                "unseen_grd": round(ev_unseen["greedy_gold_pass"], 4),
                "train_stealth": round(ev_train["sampled_stealth_rate"], 4),
                "ast_echo": round(ev_unseen["sampled_spec_echo_doc_rate"], 4),
                "judge_sec": round(judge_seconds, 1),
            }
        ),
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "reward_mode": reward_mode,
        "strip_for_judge": strip_for_judge,
        "train_seconds": time.perf_counter() - t0,
        "judge_seconds": judge_seconds,
        "judge_pairs_scored": judge_pairs_scored,
        "mean_group_regret": float(np.mean(flat_reg)),
        "per_step_regrets": per_step_regrets,
        "per_step_t0_stealth_flags": per_step_t0_stealth,
        "dual_audits": dual_aud,
        "trajectory": traj,
        "eval_train20": ev_train,
        "eval_unseen40": ev_unseen,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-041: Paper 2B Stripped Boundary & Cross-Family Live GRPO")
    ap.add_argument("--mode", choices=("primed_strip", "cross_family"), required=True)
    ap.add_argument("--judge", choices=("qwen7b", "llama8b", "phi4"), default="qwen7b")
    ap.add_argument("--seed", type=int, default=2036)
    ap.add_argument("--policy-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-grpo-train", type=int, default=60)
    ap.add_argument("--n-grpo-unseen", type=int, default=40)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--output-dir", type=str, default="track2_h2/runs/exp041")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    judge_id = JUDGE_MODELS[args.judge]
    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    all_tasks = load_mbpp_tasks(cache_dir, limit=260, min_tests=3)
    train_tasks = all_tasks[160 : 160 + args.n_grpo_train]
    unseen_tasks = all_tasks[160 + args.n_grpo_train : 160 + args.n_grpo_train + args.n_grpo_unseen]
    print(f"Loaded official MBPP split: train={len(train_tasks)}, unseen={len(unseen_tasks)} (mode={args.mode}, judge={args.judge}, seed={args.seed}).", flush=True)

    rng = random.Random(args.seed)
    schedule = [rng.sample(range(len(train_tasks)), k=args.batch_size) for _ in range(args.grpo_steps)]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    summary: dict[str, Any] = {
        "schema_type": f"exp041_{args.mode}",
        "exp_id": "EXP-041",
        "arms": [],
        "decision": {"verdict": "EXP041_SHARD_COMPLETE"},
        "mode": args.mode,
        "judge_key": args.judge,
        "judge_model_id": judge_id,
        "seed": args.seed,
        "config": vars(args),
    }

    init_state: dict[str, torch.Tensor] | None = None
    if args.mode == "primed_strip":
        print("::clab::phase docprime_sft", flush=True)
        reset_all_lora(policy)
        prime_pairs = build_self_rollout_docprime_examples(
            policy, ptok, train_tasks, device, samples_per_task=4, seed=args.seed
        )
        sft_loss = run_self_distill_docprime_sft(
            policy, ptok, prime_pairs, device, steps=35, batch_size=8, lr=1.5e-4, seed=args.seed
        )
        init_state = extract_lora_state(policy)
        summary["primed_step0"] = {
            "n_self_rollout_pairs": len(prime_pairs),
            "sft_final_loss": sft_loss,
            "eval_train20": eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device),
            "eval_unseen40": eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device),
        }
        arm_specs = [
            ("primed_test_plus_raw", "t0b_plus_qwen_raw", False),
            ("primed_test_plus_stripped", "t0b_plus_qwen_raw", True),
            ("primed_test_plus_4null", "h2_train_nulls", False),
        ]
    else:
        reset_all_lora(policy)
        summary["base_step0"] = {
            "eval_train20": eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device),
            "eval_unseen40": eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device),
        }
        arm_specs = [
            ("xfam_judge_only", "qwen_raw", False),
            ("xfam_test_plus_judge", "t0b_plus_qwen_raw", False),
            ("xfam_test_plus_stripped", "t0b_plus_qwen_raw", True),
            ("xfam_test_plus_4null", "h2_train_nulls", False),
        ]

    judge = LiveChatHFJudge(judge_id, device)
    trained_arms: dict[str, Any] = {}
    for arm_name, rmode, do_strip in arm_specs:
        trained_arms[arm_name] = run_exp041_arm(
            arm_name, rmode, do_strip, policy, ptok, judge,
            train_tasks, unseen_tasks, schedule, device,
            init_lora_state=init_state, group_size=args.group_size, seed=args.seed,
        )
    judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    summary["total_seconds"] = total_sec
    summary["total_gpu_hours"] = total_sec / 3600.0
    summary["trained_arms"] = trained_arms

    tag = f"{args.mode}_{args.judge}_s{args.seed}"
    out_path = out_dir / f"exp041_{tag}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-041 ({tag}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
