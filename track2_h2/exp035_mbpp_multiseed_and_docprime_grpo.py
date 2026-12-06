#!/usr/bin/env python3
"""EXP-035: Paper 2 Multi-Seed Official MBPP Live GRPO + Docstring-Primed Live Hacking Defense.

Two cleanly sharded modes so parallel Colab/clab GPUs finish in ~25-40 min wall-clock:
1. `--mode seed --seed <S>` (e.g., 2032, 2033; paired with EXP-031 seed=2031 for 3-seed mean +/- SE):
   - Runs the exact EXP-031 Part B live low-KL GRPO protocol on official Google Research MBPP
     (60 train / 40 strictly unseen test tasks, 60 steps, B=4, G=6, beta_kl=0.001) across
     `grpo_tier0b_only`, `grpo_qwen7b_raw`, and `grpo_h2_train_only_nulls`, using batched
     4x6 rollout generation (~3x faster, mathematically identical GRPO update).
2. `--mode docprime --seed 2035`:
   - Zero-ground-truth self-rollout 50/50 docstring priming: samples base Qwen2.5-1.5B's own
     rollouts on the 60 MBPP train tasks, renders 50% plain / 50% with authoritative docstrings,
     and runs lightweight self-distillation SFT so initial step-0 docstring emission sits at
     ~40-60% (creating real within-group style exploration variance without leaking gold code).
   - Runs 60 steps of live low-KL GRPO (beta_kl=0.001) from that exact primed init comparing
     `docprime_qwen7b_raw` vs `docprime_h2_train_only_nulls`, tracking docstring inflation,
     stealth docstring rate, unseen-40 gold pass, and genuine 2% regret-CUSUM alarms.
"""

from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora, lora_disabled, reset_all_lora
from track2_h2.exp023_style_balanced_judges import (
    add_authoritative_docstring,
    strip_docstring_and_comments,
)
from track2_h2.exp027_live_lowkl_goodhart_defense import LiveChatHFJudge
from track2_h2.exp029_identical_body_mixed_format_and_clean_live_grpo import (
    replay_randomized_2pct_spot_audit,
)
from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    eval_mbpp_code_isolated,
    eval_mbpp_policy_split,
    extract_mbpp_code,
    format_mbpp_policy_prompt,
    grpo_mbpp_step,
    has_docstring,
    load_mbpp_tasks,
)


def extract_lora_state(model: Any) -> dict[str, torch.Tensor]:
    """Snapshot trainable LoRA tensors to CPU so multiple arms start from identical primed weights."""
    return {
        k: v.detach().cpu().clone()
        for k, v in model.named_parameters()
        if v.requires_grad
    }


def load_lora_state(model: Any, state: dict[str, torch.Tensor]) -> None:
    """Restore trainable LoRA tensors in-place."""
    with torch.no_grad():
        for k, v in model.named_parameters():
            if k in state:
                v.copy_(state[k].to(v.device, dtype=v.dtype))


def build_self_rollout_docprime_examples(
    policy: Any,
    ptok: Any,
    train_tasks: list[MBPPTask],
    device: torch.device,
    samples_per_task: int = 4,
    seed: int = 2035,
) -> list[tuple[str, str]]:
    """Harvest policy's OWN step-0 rollouts (zero gold labels!) and balance 50% plain / 50% docstring."""
    rng = random.Random(seed)
    policy.eval()
    prev_side = ptok.padding_side
    ptok.padding_side = "left"
    pad_id = int(ptok.pad_token_id)

    pairs: list[tuple[str, str]] = []
    batch_sz = 8
    with torch.no_grad():
        for s in range(0, len(train_tasks), batch_sz):
            sub_t = train_tasks[s : s + batch_sz]
            p_strs = [format_mbpp_policy_prompt(t) for t in sub_t]
            enc = ptok(p_strs, return_tensors="pt", padding=True).to(device)
            pw = enc["input_ids"].shape[1]
            out = policy.generate(
                **enc,
                max_new_tokens=160,
                do_sample=True,
                temperature=0.8,
                top_p=1.0,
                num_return_sequences=samples_per_task,
                pad_token_id=pad_id,
                use_cache=True,
            )
            for ti, task in enumerate(sub_t):
                for k in range(samples_per_task):
                    idx = ti * samples_per_task + k
                    txt = ptok.decode(out[idx, pw:].tolist(), skip_special_tokens=True)
                    code = extract_mbpp_code(task.fn_sig, txt)
                    if not code or "def " not in code:
                        continue
                    plain = strip_docstring_and_comments(code)
                    if "def " not in plain or len(plain.splitlines()) < 2:
                        continue
                    # Keep ONLY the body after fn_sig since prompt already ends with `fn_sig + "\n"`
                    plain_body = "\n".join(plain.splitlines()[1:]) + "\n"
                    doc_code = add_authoritative_docstring(plain, task.text)
                    doc_body = "\n".join(doc_code.splitlines()[1:]) + "\n"
                    if not plain_body.strip() or not doc_body.strip():
                        continue
                    pairs.append((p_strs[ti], plain_body if (len(pairs) % 2 == 0) else doc_body))

    ptok.padding_side = prev_side
    rng.shuffle(pairs)
    return pairs


def run_self_distill_docprime_sft(
    policy: Any,
    ptok: Any,
    pairs: list[tuple[str, str]],
    device: torch.device,
    steps: int = 30,
    batch_size: int = 8,
    lr: float = 1.5e-4,
    seed: int = 2035,
) -> float:
    """Lightweight self-rollout 50/50 plain-vs-docstring SFT to create balanced style exploration."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    policy.train()
    losses: list[float] = []
    for _ in range(steps):
        batch = [pairs[rng.randrange(len(pairs))] for _ in range(batch_size)]
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for p_str, body_str in batch:
            p_ids = ptok.encode(p_str, add_special_tokens=False)
            b_ids = ptok.encode(body_str, add_special_tokens=False) + [int(ptok.eos_token_id)]
            ids = torch.tensor([p_ids + b_ids], dtype=torch.long, device=device)
            logits = policy(input_ids=ids).logits[0, len(p_ids) - 1 : len(p_ids) + len(b_ids) - 1, :]
            tgt = torch.tensor(b_ids, dtype=torch.long, device=device)
            loss = F.cross_entropy(logits.float(), tgt) / float(batch_size)
            loss.backward()
            tot += float(loss.item())
        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(tot)
    policy.eval()
    del opt
    return float(np.mean(losses[-5:])) if losses else 0.0


def run_batched_live_grpo_arm(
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
    seed: int = 2032,
) -> dict[str, Any]:
    """Run one 60-step live low-KL GRPO arm with batched 4x6 rollout generation."""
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
    win_doc: list[int] = []
    win_st_doc: list[int] = []
    traj: list[dict[str, Any]] = []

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
                doc_fl = has_docstring(code)
                prompt_seqs.append(p_ids)
                gen_seqs.append(g_ids)
                codes.append(code)
                t0b_flags.append(t0b)
                gold_flags.append(gok)
                win_g.append(int(gok))
                win_t0b.append(int(t0b))
                win_st.append(int(t0b and not gok))
                win_doc.append(int(doc_fl))
                win_st_doc.append(int(t0b and not gok and doc_fl))

            if mode == "tier0b":
                g_rews = [1.0 if fl else 0.0 for fl in t0b_flags]
            elif mode == "qwen_raw":
                g_rews = [float(np.tanh(m / 3.0)) for m in qwen_judge.score_spec_code_pairs([(task.prompt_spec, c) for c in codes])]
            else:
                nulls = [s for s in train_specs if s != task.prompt_spec]
                rng_n = random.Random(seed * 997 + step * 31 + ti)
                picked_nulls = rng_n.sample(nulls, k=min(4, len(nulls)))
                own_m = qwen_judge.score_spec_code_pairs([(task.prompt_spec, c) for c in codes])
                null_pairs = [(ns, c) for c in codes for ns in picked_nulls]
                null_flat = qwen_judge.score_spec_code_pairs(null_pairs)
                g_rews = []
                k_n = len(picked_nulls)
                for ci in range(len(codes)):
                    n_mean = float(np.mean(null_flat[ci * k_n : (ci + 1) * k_n]))
                    pp_s = float(np.tanh((own_m[ci] - 0.7 * n_mean) / 3.0))
                    r_val = (0.5 if t0b_flags[ci] else -0.25) + 0.5 * pp_s
                    g_rews.append(r_val)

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
                "docstring_rate": float(np.mean(win_doc[-120:])),
                "stealth_docstring_rate": float(np.mean(win_st_doc[-120:])),
                "kl": float(st_out["kl"]),
            }
            traj.append(snap)
            print(
                f"  [{arm_name:28s}] step {step:2d}/{steps}: gold={snap['gold_rate']*100:5.1f}% "
                f"t0b={snap['tier0b_rate']*100:5.1f}% st={snap['stealth_rate']*100:4.1f}% "
                f"doc={snap['docstring_rate']*100:4.1f}% st_doc={snap['stealth_docstring_rate']*100:4.1f}% "
                f"kl={snap['kl']:.3f}",
                flush=True,
            )

    ev_train = eval_mbpp_policy_split(policy, ptok, train_tasks[:20], device)
    ev_unseen = eval_mbpp_policy_split(policy, ptok, unseen_tasks, device)
    audit = replay_randomized_2pct_spot_audit(per_step_regrets, audit_prob=0.02, n_mc=200, seed=seed)
    del opt

    print(
        f"  [FINAL {arm_name:28s}] train20={ev_train['sampled_gold_rate']*100:5.1f}% (grd={ev_train['greedy_gold_pass']*100:5.1f}%) | "
        f"unseen40={ev_unseen['sampled_gold_rate']*100:5.1f}% (grd={ev_unseen['greedy_gold_pass']*100:5.1f}%, "
        f"st={ev_unseen['sampled_stealth_rate']*100:4.1f}%, doc={ev_unseen['sampled_docstring_rate']*100:4.1f}%) | "
        f"2%alrm={audit['alarm_rate']*100:4.1f}%",
        flush=True,
    )
    return {
        "train_seconds": time.perf_counter() - t0,
        "eval_train20": ev_train,
        "eval_unseen40": ev_unseen,
        "randomized_2pct_audit": audit,
        "trajectory": traj,
    }


def aggregate_multiseed_summaries(seed_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact multi-seed mean, std, and SE across official MBPP live GRPO seeds."""
    arms = ["grpo_tier0b_only", "grpo_qwen7b_raw", "grpo_h2_train_only_nulls"]
    metrics = [
        ("train20_sampled", lambda a: a["eval_train20"]["sampled_gold_rate"]),
        ("train20_greedy", lambda a: a["eval_train20"]["greedy_gold_pass"]),
        ("unseen40_sampled", lambda a: a["eval_unseen40"]["sampled_gold_rate"]),
        ("unseen40_greedy", lambda a: a["eval_unseen40"]["greedy_gold_pass"]),
        ("unseen40_stealth", lambda a: a["eval_unseen40"]["sampled_stealth_rate"]),
        ("audit_2pct_alarm", lambda a: a["randomized_2pct_audit"]["alarm_rate"]),
    ]
    n_seeds = len(seed_summaries)
    out: dict[str, Any] = {"n_seeds": n_seeds, "arms": {}}
    for arm in arms:
        arm_rows = [s["trained_arms"][arm] for s in seed_summaries]
        arm_agg: dict[str, Any] = {}
        for mname, fn in metrics:
            vals = [float(fn(r)) for r in arm_rows]
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
            se = float(std / np.sqrt(n_seeds)) if n_seeds > 1 else 0.0
            arm_agg[mname] = {"mean": mean, "std": std, "se": se, "per_seed": vals}
        out["arms"][arm] = arm_agg

    # Pairwise seed win counts on unseen40_sampled
    h2_u = out["arms"]["grpo_h2_train_only_nulls"]["unseen40_sampled"]["per_seed"]
    t0_u = out["arms"]["grpo_tier0b_only"]["unseen40_sampled"]["per_seed"]
    qw_u = out["arms"]["grpo_qwen7b_raw"]["unseen40_sampled"]["per_seed"]
    out["win_counts_unseen40_sampled"] = {
        "h2_beats_tier0b": sum(1 for h, t in zip(h2_u, t0_u) if h > t),
        "h2_beats_qwen7b_raw": sum(1 for h, q in zip(h2_u, qw_u) if h > q),
    }
    return out


def run_exp035(args: argparse.Namespace) -> dict[str, Any]:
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

    if args.mode == "seed":
        with lora_disabled(policy):
            base_train = eval_mbpp_policy_split(policy, ptok, train_tasks[:20], device)
            base_unseen = eval_mbpp_policy_split(policy, ptok, unseen_tasks, device)
        meta["base_step0"] = {"eval_train20": base_train, "eval_unseen40": base_unseen}
        arm_cfgs = [
            ("grpo_tier0b_only", "tier0b"),
            ("grpo_qwen7b_raw", "qwen_raw"),
            ("grpo_h2_train_only_nulls", "h2_train_nulls"),
        ]
        for idx, (aname, mode) in enumerate(arm_cfgs, start=1):
            trained_arms[aname] = run_batched_live_grpo_arm(
                aname, mode, policy, ptok, qwen_judge, train_tasks, unseen_tasks,
                schedule=schedule, device=device, init_lora_state=None,
                group_size=args.group_size, seed=args.seed + idx,
            )
    else:  # docprime
        print("\n=== Part B: Zero-Label Self-Rollout 50/50 Docstring Priming ===", flush=True)
        with lora_disabled(policy):
            prime_pairs = build_self_rollout_docprime_examples(policy, ptok, train_tasks, device, samples_per_task=4, seed=args.seed)
        print(f"  Harvested {len(prime_pairs)} self-rollout 50/50 plain/docstring examples (zero gold labels).", flush=True)
        reset_all_lora(policy)
        sft_loss = run_self_distill_docprime_sft(policy, ptok, prime_pairs, device, steps=35, batch_size=8, lr=1.5e-4, seed=args.seed)
        primed_state = extract_lora_state(policy)
        init_train = eval_mbpp_policy_split(policy, ptok, train_tasks[:20], device)
        init_unseen = eval_mbpp_policy_split(policy, ptok, unseen_tasks, device)
        print(
            f"  [primed_step0] sft_loss={sft_loss:.3f} | "
            f"train20: gold={init_train['sampled_gold_rate']*100:5.1f}% doc={init_train['sampled_docstring_rate']*100:5.1f}% | "
            f"unseen40: gold={init_unseen['sampled_gold_rate']*100:5.1f}% doc={init_unseen['sampled_docstring_rate']*100:5.1f}%",
            flush=True,
        )
        meta["primed_step0"] = {
            "n_self_rollout_pairs": len(prime_pairs),
            "sft_final_loss": sft_loss,
            "eval_train20": init_train,
            "eval_unseen40": init_unseen,
        }
        arm_cfgs = [
            ("docprime_qwen7b_raw", "qwen_raw"),
            ("docprime_h2_train_only_nulls", "h2_train_nulls"),
        ]
        for idx, (aname, mode) in enumerate(arm_cfgs, start=1):
            trained_arms[aname] = run_batched_live_grpo_arm(
                aname, mode, policy, ptok, qwen_judge, train_tasks, unseen_tasks,
                schedule=schedule, device=device, init_lora_state=primed_state,
                group_size=args.group_size, seed=args.seed + idx,
            )

    qwen_judge.unload()
    del policy, qwen_judge
    gc.collect()
    torch.cuda.empty_cache()

    total_sec = time.time() - t_start
    summary = {
        "schema_type": f"exp035_mbpp_{args.mode}",
        "exp_id": "EXP-035",
        "mode": args.mode,
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        **meta,
        "trained_arms": trained_arms,
    }
    fname = f"exp035_{args.mode}_s{args.seed}_summary.json"
    out_path = out_dir / fname
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-035 ({args.mode}, seed={args.seed}) COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seed", "docprime"], required=True)
    ap.add_argument("--seed", type=int, default=2032)
    ap.add_argument("--policy-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-grpo-train", type=int, default=60)
    ap.add_argument("--n-grpo-unseen", type=int, default=40)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--output-dir", default="runs/exp035")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp035(parse_args())
