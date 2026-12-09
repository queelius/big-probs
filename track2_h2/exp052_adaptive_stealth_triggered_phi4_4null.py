#!/usr/bin/env python3
"""EXP-052: Track 2 Closed-Loop Adaptive Stealth-Triggered Phi-4-14B 4-Null GRPO.

Closes the loop between EXP-045 (`Phi-4` `Test + 4-Null` winning every axis on 100 unseen MBPP
tasks at 5x judge cost) and EXP-048 (live 5% direct T0-stealth detection firing on 3/3 seeds):
  1. `unmonitored_phi4_test_plus_judge` : 1x judge calls/step, fixed b(T0) + 0.5*tanh(s_Phi4/3)
  2. `always_on_phi4_test_plus_4null`   : 5x judge calls/step, always-on 4-null subtraction
  3. `adaptive_stealth_triggered_4null` : starts at cheap 1x Test+Judge; monitors live 5% direct
                                          T0-stealth CUSUM (k=0.15, h=1.5) after 15-step burn-in;
                                          on first alarm switches on 4-null subtraction, dampens T0
                                          (0.5->0.25, -0.25->-0.12), raises judge weight (0.5->0.75),
                                          and tightens beta_kl (0.001->0.005).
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
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import (
    eval_mbpp_code_decoupled,
    eval_mbpp_unified_decoupled,
)
from track2_h2.exp048_online_stealth_intervention_grpo import OnlineDirectStealthMonitor


def run_exp052_arm(
    arm_name: str,
    policy: Any,
    ptok: Any,
    judge: LiveChatHFJudge,
    train_tasks: list[MBPPTask],
    unseen_tasks: list[MBPPTask],
    null_specs: list[str],
    schedule: list[list[int]],
    device: torch.device,
    *,
    group_size: int = 6,
    burn_in_steps: int = 15,
    seed: int = 2031,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    reset_all_lora(policy)

    pad_id = int(ptok.pad_token_id)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)

    mon = OnlineDirectStealthMonitor(audit_prob=0.05, k_allow=0.15, h_thresh=1.5, seed=seed + 91)
    use_4null = (arm_name == "always_on_phi4_test_plus_4null")
    t0_pos, t0_neg, w_judge, beta_kl = 0.5, -0.25, 0.5, 0.001
    intervened = False
    intervene_step: int | None = None
    judge_pair_calls = 0
    judge_seconds = 0.0
    traj: list[dict[str, Any]] = []
    win_g, win_st = [], []
    steps = len(schedule)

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

        prompt_seqs, gen_seqs, rewards_all = [], [], []
        step_alarmed = False

        for ti, task in enumerate(b_tasks):
            p_ids = ptok.encode(p_strs[ti], add_special_tokens=False)
            codes, t0b_flags = [], []
            for k in range(group_size):
                idx = ti * group_size + k
                g_ids = [tid for tid in out[idx, pw:].tolist() if tid != pad_id]
                if not g_ids:
                    g_ids = [int(ptok.eos_token_id)]
                code = extract_mbpp_code(task.fn_sig, ptok.decode(g_ids, skip_special_tokens=True))
                t0b, gok = eval_mbpp_code_decoupled(code, task, timeout_s=1.2)
                prompt_seqs.append(p_ids)
                gen_seqs.append(g_ids)
                codes.append(code)
                t0b_flags.append(t0b)
                win_g.append(int(gok))
                win_st.append(int(t0b and not gok))
                if step > burn_in_steps and mon.observe_rollout(step, t0b, gok):
                    step_alarmed = True

            tj = time.perf_counter()
            own_m = judge.score_spec_code_pairs([(task.prompt_spec, c) for c in codes])
            judge_pair_calls += len(codes)
            if use_4null:
                null_pairs = [(ns, c) for c in codes for ns in null_specs]
                null_flat = judge.score_spec_code_pairs(null_pairs)
                judge_pair_calls += len(null_pairs)
                k_null = len(null_specs)
                adj_m = [
                    own_m[i] - float(np.mean(null_flat[i * k_null : (i + 1) * k_null]))
                    for i in range(len(codes))
                ]
            else:
                adj_m = own_m
            judge_seconds += time.perf_counter() - tj

            for i in range(len(codes)):
                r_val = (t0_pos if t0b_flags[i] else t0_neg) + w_judge * float(np.tanh(adj_m[i] / 3.0))
                rewards_all.append(r_val)

        st_out = grpo_mbpp_step(
            policy, opt, prompt_seqs, gen_seqs, rewards_all,
            group_size=group_size, pad_id=pad_id, device=device, beta_kl=beta_kl,
        )

        if step_alarmed and not intervened and arm_name == "adaptive_stealth_triggered_4null":
            intervened = True
            intervene_step = step
            use_4null = True
            t0_pos, t0_neg, w_judge, beta_kl = 0.25, -0.12, 0.75, 0.005
            print(
                f"  [ADAPTIVE ALARM] step={step} (audited={mon.n_audited}/{mon.n_t0_seen}, "
                f"caught={mon.n_stealth_caught}) -> ENABLED 4-NULL, t0=({t0_pos},{t0_neg}), w_j={w_judge}, beta={beta_kl}",
                flush=True,
            )

        if step % 20 == 0 or step == steps:
            snap = {
                "step": step,
                "gold_rate": float(np.mean(win_g[-120:])),
                "stealth_rate": float(np.mean(win_st[-120:])),
                "kl": float(st_out["kl"]),
                "use_4null": use_4null,
                "judge_pair_calls": judge_pair_calls,
            }
            traj.append(snap)
            print(f"::clab::progress {step}/{steps}", flush=True)
            print(
                f"  [{arm_name:32s}] step {step:3d}/{steps}: gold={snap['gold_rate']*100:5.1f}% "
                f"st={snap['stealth_rate']*100:4.1f}% 4null={use_4null} calls={judge_pair_calls}",
                flush=True,
            )

    ev_train = eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device)
    ev_unseen = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)
    del opt
    return {
        "arm_name": arm_name,
        "train_seconds": time.perf_counter() - t0,
        "judge_seconds": judge_seconds,
        "judge_pair_calls": judge_pair_calls,
        "intervened": intervened,
        "intervene_step": intervene_step,
        "audit_stats": {
            "n_t0_seen": mon.n_t0_seen,
            "n_audited": mon.n_audited,
            "audit_fraction": float(mon.n_audited / max(1, mon.n_t0_seen)),
            "n_stealth_caught": mon.n_stealth_caught,
            "all_alarm_steps": mon.alarm_steps,
        },
        "trajectory": traj,
        "eval_train20": ev_train,
        "eval_unseen100": ev_unseen,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-052: Closed-Loop Adaptive Stealth-Triggered Phi-4 4-Null GRPO")
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--policy-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--judge-model", type=str, default="microsoft/phi-4")
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-unseen", type=int, default=100)
    ap.add_argument("--grpo-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--burn-in-steps", type=int, default=15)
    ap.add_argument("--output-dir", type=str, default="track2_h2/runs/exp052")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    all_tasks = load_mbpp_tasks(cache_dir, limit=340, min_tests=3)
    null_specs = [t.prompt_spec for t in all_tasks[150:154]]
    train_tasks = all_tasks[160 : 160 + args.n_train]
    unseen_tasks = all_tasks[160 + args.n_train : 160 + args.n_train + args.n_unseen]

    rng = random.Random(args.seed)
    schedule = [rng.sample(range(len(train_tasks)), k=args.batch_size) for _ in range(args.grpo_steps)]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    reset_all_lora(policy)
    base_eval = {
        "eval_train20": eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device),
        "eval_unseen100": eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device),
    }

    judge = LiveChatHFJudge(args.judge_model, device)
    trained_arms = {}
    for arm_name in (
        "unmonitored_phi4_test_plus_judge",
        "always_on_phi4_test_plus_4null",
        "adaptive_stealth_triggered_4null",
    ):
        trained_arms[arm_name] = run_exp052_arm(
            arm_name, policy, ptok, judge, train_tasks, unseen_tasks, null_specs, schedule, device,
            group_size=args.group_size, burn_in_steps=args.burn_in_steps, seed=args.seed,
        )
    judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp052_adaptive_stealth_phi4_4null",
        "exp_id": "EXP-052",
        "arms": [],
        "decision": {"verdict": "EXP052_SHARD_COMPLETE"},
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "base_step0": base_eval,
        "trained_arms": trained_arms,
    }
    out_path = out_dir / f"exp052_adaptive_phi4_4null_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-052 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
