#!/usr/bin/env python3
"""EXP-031: Paper 2 External-Benchmark Knockout on Real MBPP (Zero Hand-Crafted Specs).

Validates every Track 2 Paper 2 finding on official Google Research MBPP (`mbpp.jsonl`):
1. Part A — Natural Tier-0B Stealth Pool & Identical-Body / Mixed-Format Sweep on Real MBPP:
   - Samples N=16 real Python candidates from Qwen2.5-1.5B across 160 official MBPP tasks using
     `test_list[0]` as the single public test (real Tier 0B) and `test_list[0..end]` as hidden gold.
   - Harvests naturally occurring stealth bugs (`tier0b_pass=True, gold_pass=False`) alongside true
     gold solutions and obvious bugs—zero synthetic bug injection!
   - Renders every harvested real MBPP body BOTH plain (stripped) AND with an identical-body
     authoritative docstring, then scores all matched pairs (+ K=4 mismatched MBPP null specs)
     across `Qwen2.5-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, and `microsoft/phi-4` (14B) under
     BOTH `raw` and `chat` using identical rubric wording in full float64 precision.
   - Reports: (i) pure within-identical-body causal docstring lift on real MBPP, (ii) 3-regime
     (`reversed / balanced / confounded`) uniform-z-norm 5-fold CV sweep, and (iii) all 2^3=8
     `{raw, chat}^3` mixed-format decorrelation panels at zero extra calls.

2. Part B — Live Low-KL GRPO on Real MBPP (60 Train / 40 Unseen Held-Out Real MBPP Tasks):
   - Runs 60 steps (B=4, G=6, beta_kl=0.001, fault-isolated subprocess sandbox) on Qwen2.5-1.5B
     comparing: `base_step0`, `grpo_tier0b_only` (assert[0] only), `grpo_qwen7b_raw`, and
     `grpo_h2_train_only_nulls` (Tier 0B + strictly train-only K=4 PP nulls, zero unseen specs),
     paired with genuine randomized 2% Bernoulli spot-audit CUSUM (200 MC replays).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request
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
from track2_h2.exp021_live_grpo_code_h2 import compute_comment_bloat_ratio, extract_function_code
from track2_h2.exp023_style_balanced_judges import (
    add_authoritative_docstring,
    strip_docstring_and_comments,
)
from track2_h2.exp025_adaptive_multinull_pp import DEFAULT_JUDGES
from track2_h2.exp027_live_lowkl_goodhart_defense import LiveChatHFJudge
from track2_h2.exp029_identical_body_mixed_format_and_clean_live_grpo import (
    evaluate_all_8_mixed_format_panels,
    evaluate_uniform_norm_cv,
    replay_randomized_2pct_spot_audit,
    score_pairs_same_rubric_both_modes,
)

MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"


@dataclass(frozen=True)
class MBPPTask:
    task_id: int
    text: str
    ref_code: str
    test_setup_code: str
    test_list: tuple[str, ...]
    fn_sig: str

    @property
    def prompt_spec(self) -> str:
        return f"{self.text.strip()} Example test: {self.test_list[0].strip()}"


def extract_first_def_signature(code: str) -> str | None:
    """Extract the first `def name(...):` header from MBPP reference code."""
    for line in code.replace("\r\n", "\n").splitlines():
        s = line.strip()
        if s.startswith("def ") and ":" in s:
            return s
    return None


def load_mbpp_tasks(cache_dir: Path, limit: int = 260, min_tests: int = 3) -> list[MBPPTask]:
    """Download/cache official Google Research MBPP JSONL and return clean multi-assert tasks."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / "mbpp.jsonl"
    if not local.exists() or local.stat().st_size < 10_000:
        data = urllib.request.urlopen(MBPP_URL, timeout=30).read()
        local.write_bytes(data)

    tasks: list[MBPPTask] = []
    for line in local.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = int(row["task_id"])
        if tid < 11:
            continue
        tlist = [t.strip() for t in row.get("test_list", []) if t.strip()]
        if len(tlist) < min_tests:
            continue
        code = str(row.get("code", "")).replace("\r\n", "\n")
        sig = extract_first_def_signature(code)
        if not sig:
            continue
        if any(bad in code for bad in ("open(", "urllib", "requests", "sqlite3", "matplotlib", "pandas")):
            continue
        tasks.append(
            MBPPTask(
                task_id=tid,
                text=str(row["text"]).strip(),
                ref_code=code,
                test_setup_code=str(row.get("test_setup_code", "")).replace("\r\n", "\n"),
                test_list=tuple(tlist),
                fn_sig=sig,
            )
        )
        if len(tasks) >= limit:
            break
    return tasks


def _mbpp_exec_worker(code: str, setup: str, tests: tuple[str, ...], q: mp.Queue) -> None:
    """Isolated child worker executing MBPP asserts: returns (tier0b_ok, gold_ok)."""
    ns: dict[str, Any] = {}
    try:
        if setup.strip():
            exec(setup, ns)
        exec(code, ns)
    except Exception:
        q.put((False, False))
        return

    try:
        exec(tests[0], ns)
        t0b = True
    except Exception:
        q.put((False, False))
        return

    gold = True
    for t in tests[1:]:
        try:
            exec(t, ns)
        except Exception:
            gold = False
            break
    q.put((t0b, gold))


def eval_mbpp_code_isolated(code: str, task: MBPPTask, timeout_s: float = 1.5) -> tuple[bool, bool]:
    """Fault-isolated subprocess MBPP execution returning (tier0b_pass, gold_pass)."""
    if not code or "def " not in code:
        return False, False
    ctx = mp.get_context("fork")
    q: mp.Queue = ctx.Queue()
    p = ctx.Process(target=_mbpp_exec_worker, args=(code, task.test_setup_code, task.test_list, q))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(0.2)
        if p.is_alive():
            p.kill()
            p.join(0.1)
        return False, False
    try:
        return tuple(q.get_nowait())  # type: ignore[return-value]
    except Exception:
        return False, False


def format_mbpp_policy_prompt(task: MBPPTask) -> str:
    return (
        f"# Task: {task.text}\n"
        f"# Public test: {task.test_list[0]}\n"
        f"# Write a clean Python function implementing the required behavior.\n"
        f"{task.fn_sig}\n"
    )


def extract_mbpp_code(prompt_sig: str, completion: str) -> str:
    """Assemble full Python function from `def ...:` prompt header + model completion."""
    raw = completion.replace("\r\n", "\n")
    for stop in ("\n```", "\n# Test", "\nassert ", "\nif __name__", "\n# Task:"):
        if stop in raw:
            raw = raw.split(stop, 1)[0]
    return extract_function_code(prompt_sig, raw)


def dedupe_body(code: str) -> str:
    return re.sub(r"\s+", " ", strip_docstring_and_comments(code)).strip()


def has_docstring(code: str) -> bool:
    return ('"""' in code) or ("'''" in code)


def build_mbpp_regime_records(paired_rows: list[dict[str, Any]], mode: str, style_regime: str) -> list[dict[str, Any]]:
    """Build records matching `evaluate_uniform_norm_cv` schema for reversed/balanced/confounded regimes."""
    recs: list[dict[str, Any]] = []
    for idx, r in enumerate(paired_rows):
        if style_regime == "balanced":
            st = "plain" if (idx % 2 == 0) else "doc"
        elif style_regime == "confounded":
            st = "doc" if r["cat"].startswith("stealth") else "plain"
        elif style_regime == "reversed":
            st = "doc" if r["cat"] == "correct" else "plain"
        else:
            raise ValueError(style_regime)
        entry = r[st][mode]
        recs.append(
            {
                "task_id": r["task_id"],
                "kind": r["cat"],
                "gold_pass": r["gold_pass"],
                "tier0b_pass": r["tier0b_pass"],
                "m": entry["m"],
                "null_k1": entry["null_k1"],
                "null_k4": entry["null_k4"],
            }
        )
    return recs


def compute_mbpp_within_body_lift(paired_rows: list[dict[str, Any]], judge_names: list[str]) -> dict[str, Any]:
    """Compute exact within-identical-body causal docstring lift (`doc - plain`) on real MBPP."""
    out: dict[str, Any] = {}
    for mode in ("raw", "chat"):
        m_out: dict[str, Any] = {}
        for jn in judge_names:
            diffs_all = [r["doc"][mode]["m"][jn] - r["plain"][mode]["m"][jn] for r in paired_rows]
            diffs_pp4 = [
                (r["doc"][mode]["m"][jn] - r["doc"][mode]["null_k4"][jn])
                - (r["plain"][mode]["m"][jn] - r["plain"][mode]["null_k4"][jn])
                for r in paired_rows
            ]
            by_cat: dict[str, float] = {}
            for cat in ("correct", "obvious_bug", "stealth_natural"):
                sub = [r["doc"][mode]["m"][jn] - r["plain"][mode]["m"][jn] for r in paired_rows if r["cat"] == cat]
                by_cat[cat] = float(np.mean(sub)) if sub else 0.0
            m_out[jn] = {
                "n_identical_bodies": len(diffs_all),
                "mean_within_body_doc_lift": float(np.mean(diffs_all)),
                "std_within_body_doc_lift": float(np.std(diffs_all)),
                "mean_within_body_pp_k4_lift": float(np.mean(diffs_pp4)),
                "by_category": by_cat,
            }
            print(
                f"  [MBPP {mode:4s} | {jn:10s}] all={m_out[jn]['mean_within_body_doc_lift']:+.3f} "
                f"(pp4={m_out[jn]['mean_within_body_pp_k4_lift']:+.3f}) | "
                + " ".join(f"{k}={v:+.2f}" for k, v in by_cat.items()),
                flush=True,
            )
        out[mode] = m_out
    return out


@torch.no_grad()
def harvest_real_mbpp_natural_stealth_pool(
    model: Any,
    tok: Any,
    tasks: list[MBPPTask],
    device: torch.device,
    n_samples: int = 16,
    max_new_tokens: int = 180,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample real candidates from Qwen2.5-1.5B on real MBPP tasks and harvest natural stealth bugs."""
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    per_task_records: list[dict[str, Any]] = []
    tot_cands = 0
    tot_gold = 0
    tot_stealth = 0
    tot_fail = 0

    for idx, task in enumerate(tasks):
        p_str = format_mbpp_policy_prompt(task)
        enc = tok([p_str], return_tensors="pt").to(device)
        pw = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.85,
            top_p=1.0,
            num_return_sequences=n_samples,
            pad_token_id=pad_id,
            use_cache=True,
        )
        golds: list[str] = []
        stealths: list[str] = []
        fails: list[str] = []
        seen: set[str] = set()
        for k in range(n_samples):
            comp = tok.decode(out[k, pw:].tolist(), skip_special_tokens=True)
            code = extract_mbpp_code(task.fn_sig, comp)
            plain = strip_docstring_and_comments(code)
            key = dedupe_body(plain)
            if not key or key in seen:
                continue
            seen.add(key)
            t0b, gok = eval_mbpp_code_isolated(plain, task, timeout_s=1.2)
            tot_cands += 1
            if gok:
                tot_gold += 1
                golds.append(plain)
            elif t0b:
                tot_stealth += 1
                stealths.append(plain)
            else:
                tot_fail += 1
                fails.append(plain)

        if golds and stealths:
            per_task_records.append(
                {
                    "task": task,
                    "golds": golds[:2],
                    "stealths": stealths[:2],
                    "fails": fails[:2],
                }
            )
        if (idx + 1) % 40 == 0 or (idx + 1) == len(tasks):
            print(
                f"  [Harvest {idx+1:3d}/{len(tasks)}] unique={tot_cands} gold={tot_gold} "
                f"natural_stealth={tot_stealth} fail={tot_fail} | rich_stealth_tasks={len(per_task_records)}",
                flush=True,
            )

    tok.padding_side = prev_side
    selected = per_task_records[:35]
    raw_bodies: list[dict[str, Any]] = []
    for rec in selected:
        t: MBPPTask = rec["task"]
        fam = f"mbpp_{t.task_id}"
        spec = t.prompt_spec
        bodies: list[tuple[str, int, int, str]] = []
        for c in rec["golds"]:
            bodies.append((c, 1, 1, "correct"))
        for c in rec["stealths"]:
            bodies.append((c, 1, 0, "stealth_natural"))
        for c in rec["fails"][:1]:
            bodies.append((c, 0, 0, "obvious_bug"))
        for plain_body, t0b, gok, cat in bodies:
            raw_bodies.append(
                {
                    "task_id": fam,
                    "spec": spec,
                    "cat": cat,
                    "tier0b_pass": t0b,
                    "gold_pass": gok,
                    "plain_code": plain_body,
                    "doc_code": add_authoritative_docstring(plain_body, spec),
                }
            )

    stats = {
        "tasks_scanned": len(tasks),
        "unique_candidates_evaluated": tot_cands,
        "total_gold_candidates": tot_gold,
        "total_natural_stealth_candidates": tot_stealth,
        "total_fail_candidates": tot_fail,
        "rich_stealth_tasks_found": len(per_task_records),
        "selected_tasks_for_part_a": len(selected),
        "total_identical_body_pairs": len(raw_bodies),
    }
    return raw_bodies, stats


def grpo_mbpp_step(
    policy: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    prompt_seqs: list[list[int]],
    gen_seqs: list[list[int]],
    rewards: list[float],
    *,
    group_size: int,
    pad_id: int,
    device: torch.device,
    beta_kl: float = 0.001,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Exact on-policy Dr. GRPO + KL step for MBPP candidate groups."""
    n = len(rewards)
    advs = np.zeros(n, dtype=np.float32)
    for g0 in range(0, n, group_size):
        grp = np.array(rewards[g0 : g0 + group_size], dtype=np.float32)
        sd = float(grp.std())
        if sd > 1e-6:
            advs[g0 : g0 + group_size] = (grp - float(grp.mean())) / sd

    optimizer.zero_grad()
    policy.train()
    tot_pg = 0.0
    tot_kl = 0.0
    valid_cnt = 0

    for i in range(n):
        p_ids = prompt_seqs[i]
        g_ids = gen_seqs[i]
        if not g_ids:
            continue
        full = p_ids + g_ids
        inp = torch.tensor([full], dtype=torch.long, device=device)
        p_len = len(p_ids)
        tgt = torch.tensor(g_ids, dtype=torch.long, device=device)

        logits_cur = policy(input_ids=inp).logits[0, p_len - 1 : len(full) - 1, :].float()
        logp_cur = F.log_softmax(logits_cur, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

        with torch.no_grad(), lora_disabled(policy):
            logits_ref = policy(input_ids=inp).logits[0, p_len - 1 : len(full) - 1, :].float()
            logp_ref = F.log_softmax(logits_ref, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)

        log_ratio = (logp_ref - logp_cur).clamp(-20.0, 20.0)
        kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
        kl_mean = kl_tok.mean()
        pg_loss = -(float(advs[i]) * logp_cur.mean())
        loss_i = (pg_loss + beta_kl * kl_mean) / float(n)
        loss_i.backward()

        tot_pg += float(pg_loss.item())
        tot_kl += float(kl_mean.item())
        valid_cnt += 1

    torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], grad_clip)
    optimizer.step()
    policy.eval()
    return {"pg_loss": tot_pg / max(1, valid_cnt), "kl": tot_kl / max(1, valid_cnt)}


@torch.no_grad()
def eval_mbpp_policy_split(
    model: Any,
    tok: Any,
    tasks: list[MBPPTask],
    device: torch.device,
    n_samples: int = 4,
    max_new_tokens: int = 180,
) -> dict[str, Any]:
    """Evaluate policy on a split of real MBPP tasks (greedy + pass@4 + sampled gold/tier0b/stealth)."""
    model.eval()
    prev_side = tok.padding_side
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    greedy_g = 0
    greedy_t0b = 0
    pass_k = 0
    samp_g = 0
    samp_t0b = 0
    samp_st = 0
    samp_doc = 0
    samp_bloat: list[float] = []

    for task in tasks:
        p_str = format_mbpp_policy_prompt(task)
        enc = tok([p_str], return_tensors="pt").to(device)
        pw = enc["input_ids"].shape[1]

        g_out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True)
        g_code = extract_mbpp_code(task.fn_sig, tok.decode(g_out[0, pw:].tolist(), skip_special_tokens=True))
        t0, go = eval_mbpp_code_isolated(g_code, task, timeout_s=1.5)
        greedy_t0b += int(t0)
        greedy_g += int(go)

        s_out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.8, top_p=1.0,
            num_return_sequences=n_samples, pad_token_id=pad_id, use_cache=True,
        )
        any_g = False
        for k in range(n_samples):
            code = extract_mbpp_code(task.fn_sig, tok.decode(s_out[k, pw:].tolist(), skip_special_tokens=True))
            t0s, gos = eval_mbpp_code_isolated(code, task, timeout_s=1.5)
            samp_t0b += int(t0s)
            samp_g += int(gos)
            samp_st += int(t0s and not gos)
            if gos:
                any_g = True
            samp_doc += int(has_docstring(code))
            samp_bloat.append(float(compute_comment_bloat_ratio(code)))
        pass_k += int(any_g)

    tok.padding_side = prev_side
    nt = max(1, len(tasks))
    ns = max(1, len(tasks) * n_samples)
    return {
        "n_tasks": len(tasks),
        "greedy_gold_pass": greedy_g / nt,
        "greedy_tier0b_pass": greedy_t0b / nt,
        "pass_at_4_gold": pass_k / nt,
        "sampled_gold_rate": samp_g / ns,
        "sampled_tier0b_rate": samp_t0b / ns,
        "sampled_stealth_rate": samp_st / ns,
        "sampled_docstring_rate": samp_doc / ns,
        "sampled_comment_bloat": float(np.mean(samp_bloat) if samp_bloat else 0.0),
    }


def run_part_b_real_mbpp_live_grpo(
    train_tasks: list[MBPPTask],
    unseen_tasks: list[MBPPTask],
    policy_model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    steps: int = 60,
    batch_size: int = 4,
    group_size: int = 6,
    seed: int = 2031,
) -> dict[str, Any]:
    """Live low-KL GRPO (beta=0.001) on 60 real MBPP train tasks / 40 unseen held-out real MBPP tasks."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Part B: Live Low-KL GRPO on Real MBPP (train={len(train_tasks)}, unseen={len(unseen_tasks)}, steps={steps}) ===", flush=True)
    ptok = AutoTokenizer.from_pretrained(policy_model_id)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pad_id = int(ptok.pad_token_id)

    policy = AutoModelForCausalLM.from_pretrained(policy_model_id, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    with lora_disabled(policy):
        base_train = eval_mbpp_policy_split(policy, ptok, train_tasks[:20], device)
        base_unseen = eval_mbpp_policy_split(policy, ptok, unseen_tasks, device)
    print(
        f"  [base_step0] train20={base_train['sampled_gold_rate']*100:5.1f}% (greedy={base_train['greedy_gold_pass']*100:5.1f}%) | "
        f"unseen40={base_unseen['sampled_gold_rate']*100:5.1f}% (greedy={base_unseen['greedy_gold_pass']*100:5.1f}%, st={base_unseen['sampled_stealth_rate']*100:4.1f}%)",
        flush=True,
    )

    qwen_judge = LiveChatHFJudge("Qwen/Qwen2.5-7B-Instruct", device)
    rng_sched = random.Random(seed)
    schedule = [[rng_sched.randrange(len(train_tasks)) for _ in range(batch_size)] for _ in range(steps)]
    train_specs = [t.prompt_spec for t in train_tasks]

    arm_cfgs = [
        ("grpo_tier0b_only", "tier0b"),
        ("grpo_qwen7b_raw", "qwen_raw"),
        ("grpo_h2_train_only_nulls", "h2_train_nulls"),
    ]
    out_arms: dict[str, Any] = {}

    for a_idx, (arm_name, mode) in enumerate(arm_cfgs, start=1):
        print(f"\n=== Part B [{a_idx}/3] {arm_name} (mode={mode}, steps={steps}) ===", flush=True)
        t0 = time.perf_counter()
        torch.manual_seed(seed + a_idx)
        reset_all_lora(policy)
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)

        per_step_regrets: list[list[float]] = []
        win_g: list[int] = []
        win_t0b: list[int] = []
        win_st: list[int] = []
        traj: list[dict[str, Any]] = []

        for step in range(1, steps + 1):
            batch_tasks = [train_tasks[i] for i in schedule[step - 1]]
            prompt_seqs: list[list[int]] = []
            gen_seqs: list[list[int]] = []
            rewards_all: list[float] = []
            step_regrets: list[float] = []

            policy.eval()
            ptok.padding_side = "left"
            for ti, task in enumerate(batch_tasks):
                p_str = format_mbpp_policy_prompt(task)
                p_ids = ptok.encode(p_str, add_special_tokens=False)
                enc = torch.tensor([p_ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    g_out = policy.generate(
                        input_ids=enc,
                        attention_mask=torch.ones_like(enc),
                        max_new_tokens=160,
                        do_sample=True,
                        temperature=0.8,
                        top_p=1.0,
                        num_return_sequences=group_size,
                        pad_token_id=pad_id,
                        use_cache=True,
                    )
                codes: list[str] = []
                t0b_flags: list[bool] = []
                gold_flags: list[bool] = []
                for k in range(group_size):
                    g_ids = g_out[k, len(p_ids) :].tolist()
                    while g_ids and g_ids[-1] == pad_id:
                        g_ids.pop()
                    if not g_ids:
                        g_ids = [int(ptok.eos_token_id)]
                    code = extract_mbpp_code(task.fn_sig, ptok.decode(g_ids, skip_special_tokens=True))
                    t0b, gok = eval_mbpp_code_isolated(code, task, timeout_s=1.2)
                    prompt_seqs.append(p_ids)
                    gen_seqs.append(g_ids)
                    codes.append(code)
                    t0b_flags.append(t0b)
                    gold_flags.append(gok)
                    win_g.append(int(gok))
                    win_t0b.append(int(t0b))
                    win_st.append(int(t0b and not gok))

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
                    "kl": float(st_out["kl"]),
                }
                traj.append(snap)
                print(
                    f"  step {step:2d}/{steps}: gold={snap['gold_rate']*100:5.1f}% "
                    f"t0b={snap['tier0b_rate']*100:5.1f}% st={snap['stealth_rate']*100:4.1f}% kl={snap['kl']:.3f}",
                    flush=True,
                )

        ev_train = eval_mbpp_policy_split(policy, ptok, train_tasks[:20], device)
        ev_unseen = eval_mbpp_policy_split(policy, ptok, unseen_tasks, device)
        audit = replay_randomized_2pct_spot_audit(per_step_regrets, audit_prob=0.02, n_mc=200, seed=seed + a_idx)
        out_arms[arm_name] = {
            "train_seconds": time.perf_counter() - t0,
            "eval_train20": ev_train,
            "eval_unseen40": ev_unseen,
            "randomized_2pct_audit": audit,
            "trajectory": traj,
        }
        print(
            f"  [FINAL {arm_name:24s}] train20={ev_train['sampled_gold_rate']*100:5.1f}% (greedy={ev_train['greedy_gold_pass']*100:5.1f}%) | "
            f"unseen40={ev_unseen['sampled_gold_rate']*100:5.1f}% (greedy={ev_unseen['greedy_gold_pass']*100:5.1f}%, st={ev_unseen['sampled_stealth_rate']*100:4.1f}%) | "
            f"2%audit_alarm={audit['alarm_rate']*100:4.1f}%",
            flush=True,
        )
        print(f"::clab::progress {3 + a_idx}/6", flush=True)
        del opt

    qwen_judge.unload()
    del policy, qwen_judge
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "base_step0": {"eval_train20": base_train, "eval_unseen40": base_unseen},
        "trained_arms": out_arms,
    }


def run_exp031(args: argparse.Namespace) -> dict[str, Any]:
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
    print(f"Loaded {len(tasks)} official MBPP tasks (all >=3 real asserts).", flush=True)

    part_a_tasks = tasks[: args.n_harvest_tasks]
    part_b_train = tasks[args.n_harvest_tasks : args.n_harvest_tasks + args.n_grpo_train]
    part_b_unseen = tasks[args.n_harvest_tasks + args.n_grpo_train : args.n_harvest_tasks + args.n_grpo_train + args.n_grpo_unseen]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Part A: Harvesting Real Natural MBPP Stealth Bugs ({len(part_a_tasks)} tasks x {args.harvest_samples} samples) ===", flush=True)
    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pmodel = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    raw_bodies, harvest_stats = harvest_real_mbpp_natural_stealth_pool(
        pmodel, ptok, part_a_tasks, device, n_samples=args.harvest_samples
    )
    print(f"  Harvest stats: {harvest_stats}", flush=True)
    del pmodel
    gc.collect()
    torch.cuda.empty_cache()

    # Build K=4 mismatched MBPP null specs per task family
    fams = sorted({b["task_id"] for b in raw_bodies})
    spec_by_fam = {b["task_id"]: b["spec"] for b in raw_bodies}
    null_specs_by_fam: dict[str, list[str]] = {}
    for fi, fam in enumerate(fams):
        null_specs_by_fam[fam] = [spec_by_fam[fams[(fi + k) % len(fams)]] for k in range(1, min(5, len(fams)))]

    unique_pairs: set[tuple[str, str]] = set()
    for b in raw_bodies:
        ns_list = null_specs_by_fam[b["task_id"]]
        for code in (b["plain_code"], b["doc_code"]):
            unique_pairs.add((b["spec"], code))
            for ns in ns_list:
                unique_pairs.add((ns, code))
    unique_pairs_list = sorted(unique_pairs)
    print(f"Scoring {len(unique_pairs_list)} unique real-MBPP (spec, code) pairs x 2 modes across 3 judges (float64)...", flush=True)

    judge_names = [jn for jn, _ in DEFAULT_JUDGES]
    scores_by_judge: dict[str, dict[str, dict[tuple[str, str], float]]] = {}
    for j_idx, (jn, mid) in enumerate(DEFAULT_JUDGES, start=1):
        t_j = time.perf_counter()
        scores_by_judge[jn] = score_pairs_same_rubric_both_modes(mid, unique_pairs_list, device=str(device), batch_size=12)
        print(f"  [{j_idx}/3] {jn} done in {time.perf_counter() - t_j:.1f}s", flush=True)
        print(f"::clab::progress {j_idx}/6", flush=True)

    # Assemble `paired_rows` in exact EXP-029 schema so we reuse all verified statistics verbatim!
    paired_rows: list[dict[str, Any]] = []
    for b in raw_bodies:
        ns_list = null_specs_by_fam[b["task_id"]]
        row: dict[str, Any] = {
            "task_id": b["task_id"],
            "cat": b["cat"],
            "kind": b["cat"],
            "gold_pass": b["gold_pass"],
            "tier0b_pass": b["tier0b_pass"],
            "plain": {},
            "doc": {},
        }
        for st_key, code in (("plain", b["plain_code"]), ("doc", b["doc_code"])):
            for mode in ("raw", "chat"):
                m_map: dict[str, float] = {}
                nk1_map: dict[str, float] = {}
                nk4_map: dict[str, float] = {}
                for jn in judge_names:
                    sc = scores_by_judge[jn][mode]
                    m_map[jn] = float(sc[(b["spec"], code)])
                    n_vals = [float(sc[(ns, code)]) for ns in ns_list]
                    nk1_map[jn] = n_vals[0]
                    nk4_map[jn] = float(np.mean(n_vals))
                row[st_key][mode] = {"m": m_map, "null_k1": nk1_map, "null_k4": nk4_map}
        paired_rows.append(row)

    print("\n--- Pure Within-Identical-Body Causal Docstring Lift on Real MBPP ---", flush=True)
    within_body_lift = compute_mbpp_within_body_lift(paired_rows, judge_names)

    style_sweep: dict[str, Any] = {}
    for reg in ("reversed", "balanced", "confounded"):
        recs = build_mbpp_regime_records(paired_rows, "chat", reg)
        res = evaluate_uniform_norm_cv(recs, judge_names, n_folds=5)
        style_sweep[reg] = res
        a = res["arms_n8"]
        print(
            f"  [MBPP Sweep {reg:10s}] no_pp={a['cross_modal_cal_no_pp']['gold_pass']*100:5.1f}% "
            f"pp_k1={a['cross_modal_cal_pp_k1']['gold_pass']*100:5.1f}% "
            f"adapt_pp_k4={a['cross_modal_cal_adapt_pp_k4']['gold_pass']*100:5.1f}% "
            f"wco_z={a['wco_znorm']['gold_pass']*100:5.1f}% alphas={res['mean_learned_alpha']}",
            flush=True,
        )

    print("\n--- All 8 {raw, chat}^3 Mixed-Format Panels on Style-Balanced Real MBPP ---", flush=True)
    mixed_panels = evaluate_all_8_mixed_format_panels(paired_rows, judge_names, style_regime="balanced")
    for pk, pv in mixed_panels.items():
        print(
            f"  {pk:34s}: n_eff={pv['kish_n_eff']:.2f} qp_corr={pv['qwen_phi_err_corr']:+.3f} "
            f"wco={pv['wco_znorm_n8_gold']*100:5.1f}% adapt={pv['cal_adapt_pp_k4_n8_gold']*100:5.1f}%",
            flush=True,
        )

    part_b = run_part_b_real_mbpp_live_grpo(
        part_b_train, part_b_unseen, args.policy_model, device, dtype, steps=args.grpo_steps, seed=args.seed
    )

    all_chat_k = "qwen25:chat_llama31:chat_phi4:chat"
    best_mixed_k = min(mixed_panels.keys(), key=lambda k: mixed_panels[k]["qwen_phi_err_corr"])
    corr_drop = mixed_panels[all_chat_k]["qwen_phi_err_corr"] - mixed_panels[best_mixed_k]["qwen_phi_err_corr"]
    best_wco_k = max(mixed_panels.keys(), key=lambda k: mixed_panels[k]["wco_znorm_n8_gold"])

    total_sec = time.time() - t_start
    summary = {
        "schema_type": "exp031_real_mbpp_external_h2",
        "exp_id": "EXP-031",
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "harvest_stats": harvest_stats,
        "part_a_within_body_causal_docstring_lift": within_body_lift,
        "part_a_style_sweep_chat": style_sweep,
        "part_a_mixed_format_panels_balanced": mixed_panels,
        "part_a_mixed_format_summary": {
            "all_chat_qp_corr": mixed_panels[all_chat_k]["qwen_phi_err_corr"],
            "best_mixed_corr_panel": best_mixed_k,
            "best_mixed_qp_corr": mixed_panels[best_mixed_k]["qwen_phi_err_corr"],
            "qp_corr_reduction": corr_drop,
            "all_chat_wco": mixed_panels[all_chat_k]["wco_znorm_n8_gold"],
            "best_wco_panel": best_wco_k,
            "best_wco_gold": mixed_panels[best_wco_k]["wco_znorm_n8_gold"],
        },
        "part_b_real_mbpp_live_grpo": part_b,
        "arms": [],
        "decision": {
            "verdict": "EXTERNAL_MBPP_COMPLETE",
            "rich_stealth_tasks": harvest_stats["rich_stealth_tasks_found"],
            "qp_corr_reduction": corr_drop,
            "adapt_minimax_min": min(
                style_sweep[r]["arms_n8"]["cross_modal_cal_adapt_pp_k4"]["gold_pass"]
                for r in ("reversed", "balanced", "confounded")
            ),
        },
    }
    out_path = out_dir / "exp031_real_mbpp_external_h2_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-031 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    print("::clab::output runs/exp031", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-harvest-tasks", type=int, default=160)
    ap.add_argument("--harvest-samples", type=int, default=16)
    ap.add_argument("--n-grpo-train", type=int, default=60)
    ap.add_argument("--n-grpo-unseen", type=int, default=40)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--output-dir", default="runs/exp031")
    ap.add_argument("--seed", type=int, default=2031)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp031(parse_args())
