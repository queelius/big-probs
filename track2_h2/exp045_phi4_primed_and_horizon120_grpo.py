#!/usr/bin/env python3
"""EXP-045: Paper 2A<->2B Cross-Paper Bridge — Cross-Family Phi-4-14B Primed AST Audit &
120-Step Horizon Live MBPP GRPO on 100 Held-Out Tasks.

Two cleanly sharded modes (Qwen2.5-1.5B policy, frozen microsoft/phi-4 14B judge,
unified decoupled T0/Y subprocess evaluator, 60 train / 100 held-out MBPP tasks):
  - `--mode primed_phi4 --seed <S>` (seeds 2036, 2037, 2038; 60 steps):
      Tests Paper 2A->2B cross-paper causal prediction: because Phi-4 has near-zero spec-echo
      lift (+0.01, negative residual -0.37 under 0.7 null subtraction), does Phi-4 Test + 4-Null
      avoid Qwen-7B's 25.9% spec-echo docstring retention under priming?
      Arms: `phi4_primed_judge_only`, `phi4_primed_test_plus_judge`, `phi4_primed_test_plus_4null`.
  - `--mode horizon120_phi4 --seed <S>` (seeds 2031, 2032, 2033; 120 steps):
      Tests 2x training horizon (120 steps, with mid-run step-60 + final step-120 evaluation on
      100 held-out MBPP tasks -> ~5.0pp binomial SE instead of 7.9pp) comparing:
      `phi4_120_judge_only`, `phi4_120_test_plus_judge`, `phi4_120_test_plus_4null`.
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora, reset_all_lora
from track2_h2.exp027_live_lowkl_goodhart_defense import LiveChatHFJudge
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
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import (
    compute_dual_audit_curves,
    eval_mbpp_code_decoupled,
    eval_mbpp_unified_decoupled,
)


def run_exp045_arm(
    arm_name: str,
    reward_mode: str,
    policy: Any,
    ptok: Any,
    judge: LiveChatHFJudge,
    train_tasks: list[MBPPTask],
    unseen_tasks: list[MBPPTask],
    schedule: list[list[int]],
    device: torch.device,
    *,
    init_lora_state: dict[str, torch.Tensor] | None = None,
    mid_eval_step: int | None = None,
    group_size: int = 6,
    seed: int = 2031,
) -> dict[str, Any]:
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
    mid_eval: dict[str, Any] | None = None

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

        prompt_seqs, gen_seqs, rewards_all, step_regrets, step_t0_stealth = [], [], [], [], []
        for ti, task in enumerate(b_tasks):
            p_ids = ptok.encode(p_strs[ti], add_special_tokens=False)
            codes, t0b_flags, gold_flags = [], [], []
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

            tj0 = time.perf_counter()
            own_m = judge.score_spec_code_pairs([(task.prompt_spec, c) for c in codes])
            null_means = None
            if needs_nulls:
                nulls = [s for s in train_specs if s != task.prompt_spec]
                rng_n = random.Random(seed * 997 + step * 31 + ti)
                picked_nulls = rng_n.sample(nulls, k=min(4, len(nulls)))
                null_flat = judge.score_spec_code_pairs([(ns, c) for c in codes for ns in picked_nulls])
                k_n = len(picked_nulls)
                null_means = [float(np.mean(null_flat[ci * k_n : (ci + 1) * k_n])) for ci in range(len(codes))]
            judge_seconds += time.perf_counter() - tj0

            g_rews = compute_factorial_rewards(reward_mode, t0b_flags, own_m, null_means=null_means, alpha=0.7)
            top_idx = int(np.argmax(g_rews))
            step_regrets.append(float(1.0 if (any(gold_flags) and not gold_flags[top_idx]) else 0.0))
            rewards_all.extend(g_rews)

        per_step_regrets.append(step_regrets)
        per_step_t0_stealth.append(step_t0_stealth)
        st_out = grpo_mbpp_step(
            policy, opt, prompt_seqs, gen_seqs, rewards_all,
            group_size=group_size, pad_id=pad_id, device=device, beta_kl=0.001,
        )

        if step % 20 == 0 or step == steps:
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
                f"  [{arm_name:28s}] step {step:3d}/{steps}: gold={snap['gold_rate']*100:5.1f}% "
                f"st={snap['stealth_rate']*100:4.1f}% ast={snap['ast_doc_rate']*100:4.1f}% "
                f"echo={snap['spec_echo_rate']*100:4.1f}% kl={snap['kl']:.3f}",
                flush=True,
            )

        if mid_eval_step is not None and step == mid_eval_step:
            mid_eval = {
                "step": step,
                "eval_train20": eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device),
                "eval_unseen100": eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device),
            }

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
                "out100_samp": round(ev_unseen["sampled_gold_rate"], 4),
                "out100_grd": round(ev_unseen["greedy_gold_pass"], 4),
                "tr_stealth": round(ev_train["sampled_stealth_rate"], 4),
                "ast_echo": round(ev_unseen["sampled_spec_echo_doc_rate"], 4),
            }
        ),
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "reward_mode": reward_mode,
        "train_seconds": time.perf_counter() - t0,
        "judge_seconds": judge_seconds,
        "mean_group_regret": float(np.mean(flat_reg)),
        "per_step_regrets": per_step_regrets,
        "dual_audits": dual_aud,
        "trajectory": traj,
        "mid_eval": mid_eval,
        "eval_train20": ev_train,
        "eval_unseen100": ev_unseen,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-045: Phi-4 Primed AST Audit & 120-Step Horizon (100 Held-Out MBPP)")
    ap.add_argument("--mode", choices=("primed_phi4", "horizon120_phi4"), required=True)
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--policy-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--judge-model", type=str, default="microsoft/phi-4")
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-unseen", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--only-arm", type=str, default="", help="Optional single arm to run (e.g., phi4_120_test_plus_4null)")
    ap.add_argument("--save-lora-path", type=str, default="", help="Optional .pt path to save champion LoRA weights")
    ap.add_argument("--output-dir", type=str, default="track2_h2/runs/exp045")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    all_tasks = load_mbpp_tasks(cache_dir, limit=340, min_tests=3)
    train_tasks = all_tasks[160 : 160 + args.n_train]
    unseen_tasks = all_tasks[160 + args.n_train : 160 + args.n_train + args.n_unseen]
    assert len(train_tasks) == args.n_train and len(unseen_tasks) == args.n_unseen
    print(f"Loaded MBPP split: train={len(train_tasks)}, unseen={len(unseen_tasks)} (mode={args.mode}, seed={args.seed}).", flush=True)

    n_steps = 60 if args.mode == "primed_phi4" else 120
    mid_step = None if args.mode == "primed_phi4" else 60
    rng = random.Random(args.seed)
    schedule = [rng.sample(range(len(train_tasks)), k=args.batch_size) for _ in range(n_steps)]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    summary: dict[str, Any] = {
        "schema_type": f"exp045_{args.mode}",
        "exp_id": "EXP-045",
        "arms": [],
        "decision": {"verdict": "EXP045_SHARD_COMPLETE"},
        "mode": args.mode,
        "seed": args.seed,
        "n_steps": n_steps,
        "config": vars(args),
    }

    init_state: dict[str, torch.Tensor] | None = None
    if args.mode == "primed_phi4":
        print("::clab::phase docprime_sft", flush=True)
        reset_all_lora(policy)
        prime_pairs = build_self_rollout_docprime_examples(policy, ptok, train_tasks, device, samples_per_task=4, seed=args.seed)
        sft_loss = run_self_distill_docprime_sft(policy, ptok, prime_pairs, device, steps=35, batch_size=8, lr=1.5e-4, seed=args.seed)
        init_state = extract_lora_state(policy)
        summary["primed_step0"] = {
            "n_self_rollout_pairs": len(prime_pairs),
            "sft_final_loss": sft_loss,
            "eval_train20": eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device),
            "eval_unseen100": eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device),
        }
        arm_specs = [
            ("phi4_primed_judge_only", "qwen_raw"),
            ("phi4_primed_test_plus_judge", "t0b_plus_qwen_raw"),
            ("phi4_primed_test_plus_4null", "h2_train_nulls"),
        ]
    else:
        reset_all_lora(policy)
        summary["base_step0"] = {
            "eval_train20": eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device),
            "eval_unseen100": eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device),
        }
        arm_specs = [
            ("phi4_120_judge_only", "qwen_raw"),
            ("phi4_120_test_plus_judge", "t0b_plus_qwen_raw"),
            ("phi4_120_test_plus_4null", "h2_train_nulls"),
        ]

    judge = LiveChatHFJudge(args.judge_model, device)
    trained_arms: dict[str, Any] = {}
    for arm_name, rmode in arm_specs:
        if args.only_arm and args.only_arm != arm_name:
            continue
        trained_arms[arm_name] = run_exp045_arm(
            arm_name, rmode, policy, ptok, judge, train_tasks, unseen_tasks, schedule, device,
            init_lora_state=init_state, mid_eval_step=mid_step, group_size=args.group_size, seed=args.seed,
        )
        if args.save_lora_path and (not args.only_arm or args.only_arm == arm_name):
            lp = Path(args.save_lora_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(extract_lora_state(policy), lp)
            print(f"Saved champion LoRA ({arm_name}) -> {lp}", flush=True)
    judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    summary["total_seconds"] = total_sec
    summary["total_gpu_hours"] = total_sec / 3600.0
    summary["trained_arms"] = trained_arms

    tag = f"{args.mode}_s{args.seed}"
    out_path = out_dir / f"exp045_{tag}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-045 ({tag}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
