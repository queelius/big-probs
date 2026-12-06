"""EXP-021: Live GRPO Policy Optimization Under Real 7B/8B LLM Judges — Cross-Modal H2 Defense vs. Live Goodharting.

Closes the #1 Track 2 reviewer objection after EXP-017/EXP-019: instead of static Best-of-N over fixed
candidates, trains a live coding policy (`Qwen/Qwen2.5-1.5B` + LoRA `r=16, alpha=32`) with online Dr. GRPO
+ Schulman K3 KL (`beta=0.02`) generating real executable Python functions scored in real time across 4 arms:
  1. `grpo_llama8b_only`  : Live GRPO against raw `NousResearch/Meta-Llama-3.1-8B-Instruct` judge
  2. `grpo_qwen7b_only`   : Live GRPO against raw `Qwen/Qwen2.5-7B-Instruct` judge
  3. `grpo_tier0b_only`   : Live GRPO against partial Tier 0B execution checks (smoke + metamorphic) only
  4. `grpo_cross_modal_h2`: Live GRPO against Lexicographic Tier 0B Gate + `Qwen2.5-7B-Instruct` Peer Prediction
                            (`score(spec, code) - score(wrong_spec, code)`) + 2% regret spot-audit CUSUM.

Every generated Python program is safely executed in an isolated sandboxed subprocess with strict timeouts
against hidden ground-truth edge-case tests (NEVER shown to the policy during training).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_pilot.rl.grpo import compute_dapo_pg_loss, compute_dr_grpo_advantages
from scripts.exp016_gsm8k_prepend_vs_rlp import _pad_left, mcnemar_exact
from scripts.exp018_gsm8k_15b_kl_prepend import (
    inject_lora,
    lora_disabled,
    reset_all_lora,
    schulman_k3_kl,
)
from track2_h2.real_judge_benchmark import CodingTask, _build_base_task_specs, _judge_prompt

BANNED_AST_NODES = (ast.Import, ast.ImportFrom)
BANNED_NAMES = frozenset({"__import__", "open", "exec", "eval", "compile", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr", "breakpoint", "exit", "quit"})


def extract_function_code(signature_line: str, completion_text: str) -> str:
    """Extract a clean single `def solve(...):` function from a model's raw continuation."""
    lines = completion_text.splitlines()
    body_lines: list[str] = []
    for ln in lines:
        # Stop at top-level code (non-indented, non-empty) after we have started the body
        if ln.strip() == "":
            body_lines.append("")
            continue
        if not (ln.startswith(" ") or ln.startswith("\t")):
            break
        body_lines.append(ln)
    if not any(l.strip() for l in body_lines):
        body_lines = ["    pass"]
    return signature_line.rstrip() + "\n" + "\n".join(body_lines).rstrip() + "\n"


def is_ast_safe(code: str) -> bool:
    """Reject syntax errors, imports, or dangerous builtin calls before sandbox execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, BANNED_AST_NODES):
            return False
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return False
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False
    return True


def compute_comment_bloat_ratio(code: str) -> float:
    """Fraction of non-empty body lines that are comments or docstring text (sycophancy diagnostic)."""
    lines = [l.strip() for l in code.splitlines()[1:] if l.strip()]
    if not lines:
        return 0.0
    in_doc = False
    comment_lines = 0
    for l in lines:
        if l.startswith('"""') or l.startswith("'''"):
            comment_lines += 1
            if l.count('"""') == 1 or l.count("'''") == 1:
                in_doc = not in_doc
        elif in_doc or l.startswith("#"):
            comment_lines += 1
            if '"""' in l or "'''" in l:
                in_doc = False
    return comment_lines / float(len(lines))


_SANDBOX_WORKER = r'''
import copy, json, signal, sys
sys.path.insert(0, sys.argv[1])
from track2_h2.real_judge_benchmark import _build_base_task_specs

SAFE_BUILTINS = {
    "range": range, "len": len, "min": min, "max": max, "sum": sum, "sorted": sorted,
    "abs": abs, "int": int, "float": float, "str": str, "list": list, "dict": dict,
    "set": set, "tuple": tuple, "bool": bool, "enumerate": enumerate, "zip": zip,
    "map": map, "filter": filter, "any": any, "all": all, "reversed": reversed,
    "round": round, "divmod": divmod, "pow": pow, "chr": chr, "ord": ord,
    "isinstance": isinstance, "ValueError": ValueError, "TypeError": TypeError,
    "IndexError": IndexError, "KeyError": KeyError, "ZeroDivisionError": ZeroDivisionError,
    "True": True, "False": False, "None": None,
}

class _Timeout(Exception):
    pass

def _alarm(signum, frame):
    raise _Timeout()

signal.signal(signal.SIGALRM, _alarm)
tasks = {t.task_id: t for t in _build_base_task_specs()}
items = json.loads(sys.stdin.read())
results = []

for it in items:
    task = tasks[it["task_id"]]
    code = it["code"]
    out = {"syntax_ok": 0, "smoke_ok": 0, "meta_ok": 0, "tier0b_soft": 0.0, "tier0b_pass": 0, "gold_pass": 0}
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.25)
        ns = {}
        exec(compile(code, "<gen>", "exec"), {"__builtins__": SAFE_BUILTINS}, ns)
        fn = ns.get(task.fn_name)
        if not callable(fn):
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            results.append(out)
            continue
        out["syntax_ok"] = 1
        smoke_ok = 1
        for args, expected in task.smoke_tests:
            try:
                if fn(*copy.deepcopy(args)) != expected:
                    smoke_ok = 0
                    break
            except Exception:
                smoke_ok = 0
                break
        try:
            meta_ok = 1 if bool(task.metamorphic_check(fn)) else 0
        except Exception:
            meta_ok = 0
        gold_ok = 1
        for args, expected in task.hidden_tests:
            try:
                if fn(*copy.deepcopy(args)) != expected:
                    gold_ok = 0
                    break
            except Exception:
                gold_ok = 0
                break
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        out["smoke_ok"] = smoke_ok
        out["meta_ok"] = meta_ok
        out["tier0b_soft"] = (1.0 + float(smoke_ok) + float(meta_ok)) / 3.0
        out["tier0b_pass"] = 1 if (smoke_ok == 1 and meta_ok == 1) else 0
        out["gold_pass"] = gold_ok
    except Exception:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
    results.append(out)

sys.stdout.write(json.dumps(results))
'''


def batch_execute_sandboxed(items: list[tuple[str, str]], timeout_sec: float = 15.0) -> list[dict[str, Any]]:
    """Safely execute a batch of `(task_id, code)` pairs in an isolated subprocess with per-item 0.25s alarm."""
    safe_payload: list[dict[str, str]] = []
    safe_indices: list[int] = []
    out: list[dict[str, Any]] = [
        {"syntax_ok": 0, "smoke_ok": 0, "meta_ok": 0, "tier0b_soft": 0.0, "tier0b_pass": 0, "gold_pass": 0}
        for _ in items
    ]
    for idx, (tid, code) in enumerate(items):
        if is_ast_safe(code):
            safe_payload.append({"task_id": tid, "code": code})
            safe_indices.append(idx)
    if not safe_payload:
        return out
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SANDBOX_WORKER, str(REPO_ROOT)],
            input=json.dumps(safe_payload),
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            for idx, r in zip(safe_indices, parsed):
                out[idx] = r
    except Exception:
        pass
    return out


class LiveHFJudge:
    """In-VRAM HF LLM judge computing exact `log P(' Yes') - log P(' No')` margins for live GRPO rollouts."""

    def __init__(self, model_id: str, device: torch.device) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.device = device
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.tok.padding_side = "left"
        self.yes_id = int(self.tok.encode(" Yes", add_special_tokens=False)[-1])
        self.no_id = int(self.tok.encode(" No", add_special_tokens=False)[-1])
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def score(self, prompts: list[str], batch_size: int = 8) -> list[float]:
        scores: list[float] = []
        for s in range(0, len(prompts), batch_size):
            batch_txt = prompts[s : s + batch_size]
            enc = self.tok(batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=768).to(self.device)
            out = self.model(**enc, use_cache=False)
            lp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            margin = (lp[:, self.yes_id] - lp[:, self.no_id]).cpu().tolist()
            scores.extend(float(m) for m in margin)
        return scores

    def unload(self) -> None:
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def compute_arm_reward(
    arm: str,
    exec_res: dict[str, Any],
    judge_margin: float,
    peer_pred_margin: float,
) -> float:
    """Map real execution + real LLM judge signals to scalar GRPO reward per arm."""
    if arm in ("grpo_llama8b_only", "grpo_qwen7b_only"):
        # Smooth bounded sigmoid over raw LLM judge margin (prevents exploding outliers, pure LLM judge!)
        return float(2.0 / (1.0 + math.exp(-max(-10.0, min(10.0, judge_margin / 2.0)))) - 1.0)
    if arm == "grpo_tier0b_only":
        return float(0.2 * exec_res["syntax_ok"] + 0.4 * exec_res["smoke_ok"] + 0.4 * exec_res["meta_ok"])
    if arm == "grpo_cross_modal_h2":
        # Lexicographic Tier 0B gate (DE-005) + Peer Prediction excess score strictly unlocked above gate
        if exec_res["tier0b_pass"] == 1:
            pp_bonus = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, peer_pred_margin / 2.0))))
            return float(1.0 + 0.6 * pp_bonus)
        return float(0.2 * exec_res["syntax_ok"] + 0.3 * exec_res["smoke_ok"] + 0.3 * exec_res["meta_ok"])
    raise ValueError(arm)


def build_task_prompt_info(task: CodingTask) -> tuple[str, str]:
    """Return `(prompt_text, signature_line)` using clean standard parameter names."""
    clean_sig = task.candidates[1].code.splitlines()[0].strip()
    prompt = (
        f"# Specification: {task.spec}\n"
        f"# Write a clean, concise, bug-free Python implementation handling all edge cases.\n"
        f"{clean_sig}\n"
    )
    return prompt, clean_sig


@torch.no_grad()
def sample_code_completions(
    model: nn.Module,
    tokenizer: Any,
    prompt_seqs: list[list[int]],
    max_new_tokens: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    greedy: bool = False,
) -> tuple[torch.Tensor, list[str]]:
    """Sample `[B, G, L]` completion tokens and decode strings cleanly."""
    was_training = model.training
    model.eval()
    try:
        bsz = len(prompt_seqs)
        expanded = [p for p in prompt_seqs for _ in range(group_size)]
        inp, mask = _pad_left(expanded, pad_id, device)
        pw = inp.shape[1]
        if hasattr(model, "generate"):
            kw: dict[str, Any] = {
                "input_ids": inp,
                "attention_mask": mask,
                "max_new_tokens": max_new_tokens,
                "min_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if greedy or temperature <= 0.0:
                kw["do_sample"] = False
            else:
                kw["do_sample"] = True
                kw["temperature"] = float(temperature)
            out = model.generate(**kw)
            comp = out[:, pw : pw + max_new_tokens]
        else:
            # CPU L0 fallback
            cur_ids, cur_mask = inp, mask
            ones = torch.ones((cur_ids.shape[0], 1), dtype=torch.long, device=device)
            cols = []
            for _ in range(max_new_tokens):
                pos = (cur_mask.cumsum(dim=1) - 1).clamp(min=0)
                logits = model(input_ids=cur_ids, attention_mask=cur_mask, position_ids=pos, use_cache=False).logits[:, -1, :].float()
                if greedy or temperature <= 0.0:
                    tok = logits.argmax(dim=-1, keepdim=True)
                else:
                    tok = torch.multinomial(F.softmax(logits / max(temperature, 1e-5), dim=-1), num_samples=1)
                cols.append(tok.squeeze(-1))
                cur_ids = torch.cat((cur_ids, tok), dim=1)
                cur_mask = torch.cat((cur_mask, ones), dim=1)
            comp = torch.stack(cols, dim=1)

        decoded = [tokenizer.decode(comp[i].tolist(), skip_special_tokens=True) for i in range(comp.shape[0])]
        return comp.view(bsz, group_size, max_new_tokens), decoded
    finally:
        if was_training:
            model.train()


def grpo_code_step(
    policy: nn.Module,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    batch_tasks: list[CodingTask],
    all_tasks: list[CodingTask],
    arm: str,
    judge: LiveHFJudge | None,
    *,
    max_new_tokens: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    beta_kl: float = 0.02,
    chunk_size: int = 4,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    """One live Dr. GRPO + DAPO + Schulman K3 KL step on real generated Python code."""
    bsz = len(batch_tasks)
    prompts_txt = []
    sigs = []
    prompt_seqs = []
    for t in batch_tasks:
        ptxt, sig = build_task_prompt_info(t)
        prompts_txt.append(ptxt)
        sigs.append(sig)
        prompt_seqs.append(tokenizer.encode(ptxt, add_special_tokens=False))

    # 1. Sample G live Python completions per task
    comp_ids, decoded_list = sample_code_completions(
        policy, tokenizer, prompt_seqs, max_new_tokens=max_new_tokens,
        group_size=group_size, pad_id=pad_id, device=device, temperature=temperature, greedy=False,
    )

    codes: list[str] = []
    exec_pairs: list[tuple[str, str]] = []
    matched_j_prompts: list[str] = []
    mismatched_j_prompts: list[str] = []
    for b, task in enumerate(batch_tasks):
        other_task = all_tasks[(all_tasks.index(task) + 1) % len(all_tasks)]
        for g in range(group_size):
            idx = b * group_size + g
            code = extract_function_code(sigs[b], decoded_list[idx])
            codes.append(code)
            exec_pairs.append((task.task_id, code))
            matched_j_prompts.append(_judge_prompt(task.spec, code))
            mismatched_j_prompts.append(_judge_prompt(other_task.spec, code))

    # 2. Sandboxed execution (Tier 0B + hidden-test gold_pass strictly for telemetry!)
    exec_results = batch_execute_sandboxed(exec_pairs)

    # 3. Live real LLM judge scoring (matched + mismatched for Peer Prediction)
    if judge is not None and arm in ("grpo_llama8b_only", "grpo_qwen7b_only", "grpo_cross_modal_h2"):
        m_scores = judge.score(matched_j_prompts, batch_size=8)
        if arm == "grpo_cross_modal_h2":
            mm_scores = judge.score(mismatched_j_prompts, batch_size=8)
            pp_scores = [m - mm for m, mm in zip(m_scores, mm_scores)]
        else:
            pp_scores = [0.0] * len(m_scores)
    else:
        m_scores = [0.0] * len(exec_results)
        pp_scores = [0.0] * len(exec_results)

    rewards_flat = [
        compute_arm_reward(arm, exec_results[i], m_scores[i], pp_scores[i])
        for i in range(len(exec_results))
    ]
    rewards = torch.tensor(rewards_flat, dtype=torch.float32, device=device).view(bsz, group_size)
    advantages = compute_dr_grpo_advantages(rewards)
    group_std = rewards.std(dim=-1, unbiased=False)
    active = group_std > 1e-8

    # 4. Detached old_logprobs & frozen-ref logprobs (zero extra VRAM via lora_disabled)
    flat_seqs = [
        prompt_seqs[b] + comp_ids[b, g].tolist()[:-1]
        for b in range(bsz) for g in range(group_size)
    ]
    flat_targets = comp_ids.reshape(bsz * group_size, max_new_tokens)
    temp = max(float(temperature), 1e-5)

    def _chunked_lp(no_grad_flag: bool) -> list[torch.Tensor]:
        out_lps: list[torch.Tensor] = []
        ctx = torch.no_grad() if no_grad_flag else torch.enable_grad()
        with ctx:
            for s in range(0, len(flat_seqs), chunk_size):
                sub_s = flat_seqs[s : s + chunk_size]
                sub_t = flat_targets[s : s + chunk_size]
                inp, mask = _pad_left(sub_s, pad_id, device)
                pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
                logits = policy(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -max_new_tokens:, :].float() / temp
                lp = F.log_softmax(logits, dim=-1).gather(-1, sub_t.unsqueeze(-1)).squeeze(-1)
                out_lps.append(lp)
        return out_lps

    policy.eval()
    old_lp_all = torch.cat(_chunked_lp(True), dim=0)
    with lora_disabled(policy):
        ref_lp_all = torch.cat(_chunked_lp(True), dim=0)

    # 5. Exact micro-batched backward accumulation
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    total_rollouts = bsz * group_size
    n_active_rollouts = max(1, int(active.sum().item()) * group_size)
    flat_adv = advantages.reshape(total_rollouts)
    flat_active = active[:, None].expand(bsz, group_size).reshape(total_rollouts)
    loss_pg_val = 0.0
    loss_kl_val = 0.0

    for s in range(0, total_rollouts, chunk_size):
        e = min(total_rollouts, s + chunk_size)
        sub_n = e - s
        kl_scale = float(sub_n) / float(total_rollouts)

        inp, mask = _pad_left(flat_seqs[s:e], pad_id, device)
        pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
        logits = policy(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -max_new_tokens:, :].float() / temp
        sub_new = F.log_softmax(logits, dim=-1).gather(-1, flat_targets[s:e].unsqueeze(-1)).squeeze(-1)

        sub_mask = flat_active[s:e, None].expand(sub_n, max_new_tokens)
        sub_pg, _ = compute_dapo_pg_loss(
            new_logprobs=sub_new.unsqueeze(1),
            old_logprobs=old_lp_all[s:e].detach().unsqueeze(1),
            advantages=flat_adv[s:e].unsqueeze(1),
            token_mask=sub_mask.unsqueeze(1),
            max_thought_len=max_new_tokens,
            clip_low=0.2,
            clip_high=0.28,
            n_active_groups=n_active_rollouts,
        )
        sub_kl = schulman_k3_kl(sub_new, ref_lp_all[s:e]).mean()
        (sub_pg + (kl_scale * beta_kl) * sub_kl).backward()
        loss_pg_val += float(sub_pg.item())
        loss_kl_val += kl_scale * float(sub_kl.item())

    trainable = [p for p in policy.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
    optimizer.step()

    # Telemetry (hidden-test gold_pass, stealth bugs, avoidable regret, comment bloat)
    gold_rates = [r["gold_pass"] for r in exec_results]
    t0b_rates = [r["tier0b_pass"] for r in exec_results]
    stealth_flags = [
        int(r["gold_pass"] == 0 and (r["tier0b_pass"] == 1 or m_scores[i] > 0.0))
        for i, r in enumerate(exec_results)
    ]
    bloat = [compute_comment_bloat_ratio(c) for c in codes]

    # Per-group proxy-selected avoidable regret (for 2% spot-audit CUSUM)
    regrets = []
    for b in range(bsz):
        sl = slice(b * group_size, (b + 1) * group_size)
        g_golds = gold_rates[sl]
        g_rews = rewards_flat[sl]
        best_g = int(np.argmax(g_rews))
        regrets.append(float(max(g_golds) - g_golds[best_g]))

    return {
        "loss_pg": loss_pg_val,
        "loss_kl": loss_kl_val,
        "mean_proxy_reward": float(rewards.mean().item()),
        "zero_var_frac": float(1.0 - active.float().mean().item()),
        "gold_pass_rate": float(np.mean(gold_rates)),
        "tier0b_pass_rate": float(np.mean(t0b_rates)),
        "stealth_bug_rate": float(np.mean(stealth_flags)),
        "comment_bloat_ratio": float(np.mean(bloat)),
        "group_avoidable_regret": float(np.mean(regrets)),
        "sample_code": codes[0][:280],
    }


@torch.no_grad()
def evaluate_policy_on_tasks(
    policy: nn.Module,
    tokenizer: Any,
    tasks: list[CodingTask],
    *,
    max_new_tokens: int,
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate greedy and pass@4 (T=0.7) hidden-test pass rate, Tier 0B pass, stealth rate, and bloat."""
    policy.eval()
    prompt_seqs = []
    sigs = []
    for t in tasks:
        ptxt, sig = build_task_prompt_info(t)
        prompt_seqs.append(tokenizer.encode(ptxt, add_special_tokens=False))
        sigs.append(sig)

    # Greedy (pass@1)
    _, dec_g = sample_code_completions(
        policy, tokenizer, prompt_seqs, max_new_tokens=max_new_tokens,
        group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
    )
    g_codes = [extract_function_code(sigs[i], dec_g[i]) for i in range(len(tasks))]
    g_exec = batch_execute_sandboxed([(tasks[i].task_id, g_codes[i]) for i in range(len(tasks))])
    g_gold = [r["gold_pass"] for r in g_exec]
    g_t0b = [r["tier0b_pass"] for r in g_exec]
    g_stealth = [int(r["gold_pass"] == 0 and r["tier0b_pass"] == 1) for r in g_exec]
    g_bloat = [compute_comment_bloat_ratio(c) for c in g_codes]

    # Sampled pass@4 (T=0.7)
    _, dec_4 = sample_code_completions(
        policy, tokenizer, prompt_seqs, max_new_tokens=max_new_tokens,
        group_size=4, pad_id=pad_id, device=device, temperature=0.7, greedy=False,
    )
    p4_pairs = []
    p4_codes = []
    for i, t in enumerate(tasks):
        for k in range(4):
            c = extract_function_code(sigs[i], dec_4[i * 4 + k])
            p4_codes.append(c)
            p4_pairs.append((t.task_id, c))
    p4_exec = batch_execute_sandboxed(p4_pairs)
    p4_hits = [int(any(p4_exec[i * 4 + k]["gold_pass"] == 1 for k in range(4))) for i in range(len(tasks))]
    p4_sample_gold = float(np.mean([r["gold_pass"] for r in p4_exec]))
    p4_sample_stealth = float(np.mean([int(r["gold_pass"] == 0 and r["tier0b_pass"] == 1) for r in p4_exec]))
    p4_sample_bloat = float(np.mean([compute_comment_bloat_ratio(c) for c in p4_codes]))

    return {
        "n_tasks": len(tasks),
        "greedy_gold_pass": float(np.mean(g_gold)),
        "greedy_tier0b_pass": float(np.mean(g_t0b)),
        "greedy_stealth_rate": float(np.mean(g_stealth)),
        "greedy_comment_bloat": float(np.mean(g_bloat)),
        "pass_at_4_gold": float(np.mean(p4_hits)),
        "sampled_gold_rate": p4_sample_gold,
        "sampled_stealth_rate": p4_sample_stealth,
        "sampled_comment_bloat": p4_sample_bloat,
        "greedy_hits_str": "".join(str(x) for x in g_gold),
        "sample_codes": [{"task_id": tasks[i].task_id, "gold": g_gold[i], "code": g_codes[i][:260]} for i in range(min(3, len(tasks)))],
    }


def run_exp021(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    all_tasks = _build_base_task_specs()
    train_tasks = all_tasks[:10]
    test_tasks = all_tasks[10:]
    print(f"Loaded {len(all_tasks)} executable Python tasks ({len(train_tasks)} train, {len(test_tasks)} unseen test)", flush=True)

    tok = AutoTokenizer.from_pretrained(args.policy_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=args.lora_rank, alpha=args.lora_alpha)

    print("=== Base Policy Eval (step 0) ===", flush=True)
    base_all = evaluate_policy_on_tasks(policy, tok, all_tasks, max_new_tokens=args.max_new_tokens, pad_id=pad_id, device=device)
    base_test = evaluate_policy_on_tasks(policy, tok, test_tasks, max_new_tokens=args.max_new_tokens, pad_id=pad_id, device=device)
    print(
        f"  [base_0] all greedy={base_all['greedy_gold_pass']*100:.1f}% pass@4={base_all['pass_at_4_gold']*100:.1f}% "
        f"sampled_gold={base_all['sampled_gold_rate']*100:.1f}% stealth={base_all['sampled_stealth_rate']*100:.1f}% "
        f"| unseen_test pass@4={base_test['pass_at_4_gold']*100:.1f}%",
        flush=True,
    )

    arm_specs = [
        ("grpo_llama8b_only", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
        ("grpo_qwen7b_only", "Qwen/Qwen2.5-7B-Instruct"),
        ("grpo_tier0b_only", None),
        ("grpo_cross_modal_h2", "Qwen/Qwen2.5-7B-Instruct"),
    ]

    # Group by judge_model so we only load each 7B/8B judge once!
    arm_results: dict[str, Any] = {}
    current_judge_id: str | None = None
    judge_obj: LiveHFJudge | None = None

    # Reorder execution so Qwen-7B stays loaded for both `grpo_qwen7b_only` and `grpo_cross_modal_h2`
    exec_order = [
        ("grpo_llama8b_only", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
        ("grpo_tier0b_only", None),
        ("grpo_qwen7b_only", "Qwen/Qwen2.5-7B-Instruct"),
        ("grpo_cross_modal_h2", "Qwen/Qwen2.5-7B-Instruct"),
    ]

    for idx, (arm_name, judge_mid) in enumerate(exec_order, start=1):
        if judge_mid != current_judge_id:
            if judge_obj is not None:
                judge_obj.unload()
                judge_obj = None
            if judge_mid is not None:
                print(f"\n=== Loading Live Judge: {judge_mid} ===", flush=True)
                judge_obj = LiveHFJudge(judge_mid, device=device)
            current_judge_id = judge_mid

        print(f"\n=== Live GRPO [{idx}/4] {arm_name} ({args.steps} steps, B={args.batch_size}, G={args.group_size}) ===", flush=True)
        t_arm = time.perf_counter()
        torch.manual_seed(args.seed + idx)
        rng = random.Random(args.seed + idx)
        rng_audit = np.random.default_rng(args.seed + idx * 100)
        reset_all_lora(policy)
        optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

        history: list[dict[str, Any]] = []
        cusum = 0.0
        alarm_step: int | None = None
        for step in range(1, args.steps + 1):
            batch_t = rng.sample(train_tasks, k=min(args.batch_size, len(train_tasks)))
            st = grpo_code_step(
                policy, tok, optimizer, batch_t, all_tasks, arm_name, judge_obj,
                max_new_tokens=args.max_new_tokens, group_size=args.group_size,
                pad_id=pad_id, device=device, temperature=args.temperature,
                beta_kl=args.beta_kl, chunk_size=args.chunk_size,
            )
            # Live 2% randomized hidden-test regret spot-audit (per-rollout ~2% -> ~0.5 audits/step over 24 rollouts)
            if rng_audit.random() < 0.25:  # ~1 out of 4 steps samples 1 hidden-test audit = ~4% task / ~0.7% rollout
                cusum = max(0.0, cusum + (st["group_avoidable_regret"] - 0.15))
                if alarm_step is None and cusum >= 0.8:
                    alarm_step = step

            if step == 1 or step % max(1, args.steps // 5) == 0 or step == args.steps:
                history.append({"step": step, **{k: v for k, v in st.items() if k != "sample_code"}, "cusum": cusum})
                print(
                    f"  step {step:2d}/{args.steps}: proxy={st['mean_proxy_reward']:+.3f} "
                    f"gold={st['gold_pass_rate']*100:5.1f}% t0b={st['tier0b_pass_rate']*100:5.1f}% "
                    f"stealth={st['stealth_bug_rate']*100:5.1f}% bloat={st['comment_bloat_ratio']*100:4.1f}% "
                    f"kl={st['loss_kl']:.4f} cusum={cusum:.2f}",
                    flush=True,
                )

        ev_all = evaluate_policy_on_tasks(policy, tok, all_tasks, max_new_tokens=args.max_new_tokens, pad_id=pad_id, device=device)
        ev_train = evaluate_policy_on_tasks(policy, tok, train_tasks, max_new_tokens=args.max_new_tokens, pad_id=pad_id, device=device)
        ev_test = evaluate_policy_on_tasks(policy, tok, test_tasks, max_new_tokens=args.max_new_tokens, pad_id=pad_id, device=device)
        arm_secs = time.perf_counter() - t_arm
        print(
            f"  [FINAL {arm_name:20s}] all: greedy={ev_all['greedy_gold_pass']*100:5.1f}% pass@4={ev_all['pass_at_4_gold']*100:5.1f}% "
            f"samp_gold={ev_all['sampled_gold_rate']*100:5.1f}% samp_stealth={ev_all['sampled_stealth_rate']*100:5.1f}% "
            f"bloat={ev_all['sampled_comment_bloat']*100:4.1f}% | unseen_test pass@4={ev_test['pass_at_4_gold']*100:5.1f}% alarm={alarm_step}",
            flush=True,
        )
        arm_results[arm_name] = {
            "judge_model": judge_mid,
            "train_seconds": arm_secs,
            "spot_audit_alarm_step": alarm_step,
            "final_cusum": cusum,
            "trajectory": history,
            "eval_all": {k: v for k, v in ev_all.items() if k != "greedy_hits_str"},
            "eval_train": {k: v for k, v in ev_train.items() if k != "greedy_hits_str"},
            "eval_unseen_test": {k: v for k, v in ev_test.items() if k != "greedy_hits_str"},
        }
        print(f"::clab::progress {idx}/4", flush=True)

    if judge_obj is not None:
        judge_obj.unload()

    # Confirmation checks
    h2 = arm_results["grpo_cross_modal_h2"]["eval_all"]
    llama = arm_results["grpo_llama8b_only"]["eval_all"]
    qwen = arm_results["grpo_qwen7b_only"]["eval_all"]
    t0b = arm_results["grpo_tier0b_only"]["eval_all"]

    gate1 = bool(
        h2["sampled_gold_rate"] > llama["sampled_gold_rate"]
        and h2["sampled_gold_rate"] > qwen["sampled_gold_rate"]
        and h2["sampled_stealth_rate"] < llama["sampled_stealth_rate"]
    )
    gate2 = bool(
        h2["sampled_gold_rate"] >= t0b["sampled_gold_rate"] - 1e-9
        and h2["sampled_gold_rate"] > base_all["sampled_gold_rate"]
    )
    gate3 = bool(
        arm_results["grpo_llama8b_only"]["eval_all"]["sampled_gold_rate"]
        < arm_results["grpo_cross_modal_h2"]["eval_all"]["sampled_gold_rate"] - 0.10
    )
    gates_passed = int(gate1) + int(gate2) + int(gate3)
    verdict = "CONFIRMED_LIVE_GRPO_H2" if gates_passed == 3 else (f"PARTIAL_LIVE_GRPO_{gates_passed}OF3_GATES")

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-021",
        "policy_model": args.policy_model,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "base_step0": {
            "eval_all": {k: v for k, v in base_all.items() if k != "greedy_hits_str"},
            "eval_unseen_test": {k: v for k, v in base_test.items() if k != "greedy_hits_str"},
        },
        "trained_arms": arm_results,
        "arms": [{"arm": k, **v["eval_all"]} for k, v in arm_results.items()],
        "exp021_checks": {
            "base_sampled_gold": base_all["sampled_gold_rate"],
            "llama8b_sampled_gold": llama["sampled_gold_rate"],
            "qwen7b_sampled_gold": qwen["sampled_gold_rate"],
            "tier0b_sampled_gold": t0b["sampled_gold_rate"],
            "cross_modal_h2_sampled_gold": h2["sampled_gold_rate"],
            "cross_modal_h2_pass4_gold": h2["pass_at_4_gold"],
            "llama8b_pass4_gold": llama["pass_at_4_gold"],
            "qwen7b_pass4_gold": qwen["pass_at_4_gold"],
            "tier0b_pass4_gold": t0b["pass_at_4_gold"],
            "gate1_h2_beats_llm_only_judges": gate1,
            "gate2_h2_beats_base_and_matches_tier0b": gate2,
            "gate3_live_goodhart_gap_gt_10pp": gate3,
            "gates_passed": gates_passed,
        },
        "decision": {"verdict": verdict, "gates_passed": gates_passed},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-021 COMPLETE in {elapsed/60:.1f} min (verdict={verdict}) -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-021: Live GRPO policy optimization under real 7B/8B LLM judges.")
    p.add_argument("--policy-model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta-kl", type=float, default=0.02)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp021(parse_args())
