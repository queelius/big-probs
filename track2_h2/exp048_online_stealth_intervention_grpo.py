#!/usr/bin/env python3
"""EXP-048: Track 2 Closed-Loop Online Direct T0-Stealth Intervention in Live MBPP GRPO.

Closes the loop on EXP-041's 88%-99% direct T0-stealth detector during 80-step live MBPP GRPO
(Qwen2.5-1.5B policy + Qwen2.5-7B-Instruct judge, 60 train / 100 held-out MBPP tasks):
  1. `unmonitored_test_plus_judge` : fixed b(T0) + 0.5*tanh(s_Q/3), beta_kl=0.001
  2. `online_stealth_intervene`    : live 5% direct T0-stealth CUSUM (k=0.15, h=1.5); on first
                                     alarm, dampens T0 bonus (0.5->0.15, -0.25->-0.10), boosts
                                     judge weight (0.5->0.85), and tightens beta_kl (0.001->0.01)
  3. `online_stealth_rollback`     : same live trigger + rolls back LoRA to last pre-alarm 10-step
                                     snapshot before continuing with tightened judge-heavy reward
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
from track2_h2.exp035_mbpp_multiseed_and_docprime_grpo import extract_lora_state, load_lora_state
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import (
    eval_mbpp_code_decoupled,
    eval_mbpp_unified_decoupled,
)


class OnlineDirectStealthMonitor:
    """Live 5% Bernoulli direct T0-passing stealth CUSUM detector (k=0.15, h=1.5)."""

    def __init__(self, audit_prob: float = 0.05, k_allow: float = 0.15, h_thresh: float = 1.5, seed: int = 2031) -> None:
        self.audit_prob = audit_prob
        self.k_allow = k_allow
        self.h_thresh = h_thresh
        self.rng = np.random.default_rng(seed)
        self.z = 0.0
        self.n_t0_seen = 0
        self.n_audited = 0
        self.n_stealth_caught = 0
        self.alarm_steps: list[int] = []

    def observe_rollout(self, step: int, t0_pass: bool, gold_pass: bool) -> bool:
        """Audit a T0-passing rollout with probability audit_prob; return True on alarm."""
        if not t0_pass:
            return False
        self.n_t0_seen += 1
        if self.rng.random() >= self.audit_prob:
            return False
        self.n_audited += 1
        is_stealth = 1.0 if not gold_pass else 0.0
        if is_stealth > 0.5:
            self.n_stealth_caught += 1
        self.z = max(0.0, self.z + (is_stealth - self.k_allow))
        if self.z >= self.h_thresh:
            self.alarm_steps.append(step)
            self.z = 0.0
            return True
        return False


def run_exp048_arm(
    arm_name: str,
    policy: Any,
    ptok: Any,
    judge: LiveChatHFJudge,
    train_tasks: list[MBPPTask],
    unseen_tasks: list[MBPPTask],
    schedule: list[list[int]],
    device: torch.device,
    *,
    group_size: int = 6,
    seed: int = 2031,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    reset_all_lora(policy)

    pad_id = int(ptok.pad_token_id)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)

    mon = OnlineDirectStealthMonitor(audit_prob=0.05, k_allow=0.15, h_thresh=1.5, seed=seed + 77)
    intervened = False
    intervene_step: int | None = None
    rollback_from_step: int | None = None
    t0_pos, t0_neg, w_judge, beta_kl = 0.5, -0.25, 0.5, 0.001

    last_snap_step = 0
    last_snap_state = extract_lora_state(policy)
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
                if mon.observe_rollout(step, t0b, gok):
                    step_alarmed = True

            own_m = judge.score_spec_code_pairs([(task.prompt_spec, c) for c in codes])
            for i in range(len(codes)):
                r_val = (t0_pos if t0b_flags[i] else t0_neg) + w_judge * float(np.tanh(own_m[i] / 3.0))
                rewards_all.append(r_val)

        st_out = grpo_mbpp_step(
            policy, opt, prompt_seqs, gen_seqs, rewards_all,
            group_size=group_size, pad_id=pad_id, device=device, beta_kl=beta_kl,
        )

        # Online closed-loop intervention upon live 5% direct T0-stealth alarm
        if step_alarmed and not intervened and arm_name != "unmonitored_test_plus_judge":
            intervened = True
            intervene_step = step
            t0_pos, t0_neg, w_judge, beta_kl = 0.15, -0.10, 0.85, 0.01
            if arm_name == "online_stealth_rollback":
                rollback_from_step = last_snap_step
                load_lora_state(policy, last_snap_state)
                opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)
            print(
                f"  [ALARM->{arm_name}] step={step} (audited={mon.n_audited}/{mon.n_t0_seen}, "
                f"caught={mon.n_stealth_caught}) -> t0=({t0_pos},{t0_neg}), w_j={w_judge}, beta={beta_kl}, rb={rollback_from_step}",
                flush=True,
            )

        if step % 10 == 0 and not intervened:
            last_snap_step = step
            last_snap_state = extract_lora_state(policy)

        if step % 20 == 0 or step == steps:
            snap = {
                "step": step,
                "gold_rate": float(np.mean(win_g[-120:])),
                "stealth_rate": float(np.mean(win_st[-120:])),
                "kl": float(st_out["kl"]),
                "intervened": intervened,
            }
            traj.append(snap)
            print(f"::clab::progress {step}/{steps}", flush=True)
            print(
                f"  [{arm_name:28s}] step {step:2d}/{steps}: gold={snap['gold_rate']*100:5.1f}% "
                f"st={snap['stealth_rate']*100:4.1f}% kl={snap['kl']:.3f} intv={intervened}",
                flush=True,
            )

    ev_train = eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device)
    ev_unseen = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)
    del opt
    print(
        "::clab::metric "
        + json.dumps(
            {
                "arm": arm_name,
                "out100_grd": round(ev_unseen["greedy_gold_pass"], 4),
                "out100_samp": round(ev_unseen["sampled_gold_rate"], 4),
                "tr_stealth": round(ev_train["sampled_stealth_rate"], 4),
                "intv_step": intervene_step or -1,
            }
        ),
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "train_seconds": time.perf_counter() - t0,
        "intervened": intervened,
        "intervene_step": intervene_step,
        "rollback_from_step": rollback_from_step,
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
    ap = argparse.ArgumentParser(description="EXP-048: Online Closed-Loop Direct T0-Stealth Intervention")
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--policy-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--judge-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-unseen", type=int, default=100)
    ap.add_argument("--grpo-steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--output-dir", type=str, default="track2_h2/runs/exp048")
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
    for arm_name in ("unmonitored_test_plus_judge", "online_stealth_intervene", "online_stealth_rollback"):
        trained_arms[arm_name] = run_exp048_arm(
            arm_name, policy, ptok, judge, train_tasks, unseen_tasks, schedule, device,
            group_size=args.group_size, seed=args.seed,
        )
    judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp048_online_stealth_intervention",
        "exp_id": "EXP-048",
        "arms": [],
        "decision": {"verdict": "EXP048_SHARD_COMPLETE"},
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "base_step0": base_eval,
        "trained_arms": trained_arms,
    }
    out_path = out_dir / f"exp048_online_stealth_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-048 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
