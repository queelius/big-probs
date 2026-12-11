#!/usr/bin/env python3
"""EXP-049: Track 1 Core H1 Tension 1 Stress Test — Full-Weight Multi-Epoch SFT vs. Full-Weight On-Policy Prepend RL.

Directly follows EXP-047 (where 120 steps of r=16 LoRA kept CKA>=0.9988 for both SFT and RL) by pushing
into full-parameter fine-tuning on Qwen/Qwen2.5-1.5B (400 GSM8K train, exact-match Qwen2.5-7B-Instruct
teacher rationales) across 4 arms:
  1. `base_zero_shot`           : untrained reference (defines reference hidden-state geometry)
  2. `b5_fullft_inline_sft_7b`  : full-parameter 3-epoch SFT on 7B rationales in standard inline format
  3. `b5_fullft_prepend_sft_7b` : full-parameter 3-epoch SFT on 7B rationales in matched prepend format
  4. `onpolicy_fullft_prepend_rl`: full-parameter strictly on-policy unsupervised rl_prepend_log (zero teacher rationales)

Evaluated on 5 axes: GSM8K-100, OOD SVAMP-60, Cloze-50, MBPP-40, and final-layer L2/Cosine/PCA-16/Linear-CKA drift.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase1_pilot.rl.grpo import compute_dapo_pg_loss, compute_dr_grpo_advantages
from phase1_pilot.rl.rewards import compute_reward
from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    GSM8KItem,
    INLINE_CLOSE,
    INLINE_OPEN,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    _pad_left,
    assemble_sequence,
    compute_ntp_loss_multitoken,
    evaluate_multitoken_continuation_logits,
    load_gsm8k_split,
    recompute_thought_logprobs_chunked,
    sample_thoughts_cached,
    sequence_nll_from_logits,
)
from scripts.exp018_gsm8k_15b_kl_prepend import (
    THOUGHT_CUE_CLOZE,
    THOUGHT_CUE_MATH,
    evaluate_exp018_gsm8k_and_cloze,
    schulman_k3_kl,
)
from scripts.exp032_multiwriter_external_math import load_svamp_items
from scripts.exp044_untruncated_and_structured_witness import mcnemar_exact_bits
from scripts.exp047_h1_b5_sft_vs_onpolicy_rl_transfer import (
    compute_representation_drift,
    extract_last_token_hidden_states,
    generate_teacher_7b_rationales,
)
from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    format_mbpp_policy_prompt,
    load_mbpp_tasks,
)
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import eval_mbpp_unified_decoupled


def sft_fullft_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    thought_prompt_seqs: list[list[int]],
    teacher_thought_seqs: list[list[int]],
    eval_prefix_seqs: list[list[int]],
    target_seqs: list[list[int]],
    *,
    thought_position: str,
    open_ids: list[int],
    close_ids: list[int],
    pad_id: int,
    device: torch.device,
    continuation_sft_weight: float = 0.2,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """One full-parameter B5 SFT step in either inline or prepend format."""
    model.train()
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)

    full_seqs = [tp + tt for tp, tt in zip(thought_prompt_seqs, teacher_thought_seqs)]
    t_lens = [len(tt) for tt in teacher_thought_seqs]
    inp, attn = _pad_left(full_seqs, pad_id, device)
    pos_ids = (attn.cumsum(dim=1) - 1).clamp(min=0)
    out = model(input_ids=inp, attention_mask=attn, position_ids=pos_ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    labels = inp[:, 1:].clone()
    seq_m1 = labels.shape[1]
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for b, tl in enumerate(t_lens):
        if tl > 0:
            mask[b, seq_m1 - tl :] = True
    labels = labels.masked_fill(~mask, -100)
    loss_thought = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)

    cont_seqs = [
        assemble_sequence(ep, tt, open_ids, close_ids, thought_position)
        for ep, tt in zip(eval_prefix_seqs, teacher_thought_seqs)
    ]
    c_logits, c_tgts, c_mask = evaluate_multitoken_continuation_logits(
        model, cont_seqs, target_seqs, pad_id, device, chunk_size=len(cont_seqs)
    )
    loss_cont = sequence_nll_from_logits(c_logits, c_tgts, c_mask).mean()

    loss_total = loss_thought + continuation_sft_weight * loss_cont
    loss_total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {
        "loss_total": float(loss_total.item()),
        "loss_thought_sft": float(loss_thought.item()),
        "loss_cont_sft": float(loss_cont.item()),
    }


def rl_fullft_step_with_ref_model(
    model: nn.Module,
    ref_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    thought_prompt_seqs: list[list[int]],
    eval_prefix_seqs: list[list[int]],
    target_seqs: list[list[int]],
    *,
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    beta_kl_thought: float = 0.04,
    lambda_ntp: float = 0.2,
    continuation_sft_weight: float = 0.2,
    chunk_size: int = 4,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """One full-parameter Dr. GRPO + DAPO + Schulman K3 thought-KL step against explicit frozen ref_model."""
    bsz = len(eval_prefix_seqs)
    model.eval()
    model.config.use_cache = True
    thought_ids = sample_thoughts_cached(
        model, thought_prompt_seqs, gen_suffix_ids=[], thought_len=thought_len,
        group_size=group_size, pad_id=pad_id, device=device,
        temperature=temperature, greedy=False,
    )
    cont_seqs, cont_targets = [], []
    for b in range(bsz):
        for g in range(group_size):
            cont_seqs.append(
                assemble_sequence(eval_prefix_seqs[b], thought_ids[b, g].tolist(), open_ids, close_ids, "prepend")
            )
            cont_targets.append(target_seqs[b])

    with torch.no_grad():
        old_logprobs = recompute_thought_logprobs_chunked(
            model, thought_prompt_seqs, gen_suffix_ids=[], thought_ids=thought_ids,
            pad_id=pad_id, device=device, temperature=temperature, chunk_size=chunk_size,
        )
        ref_thought_logprobs = recompute_thought_logprobs_chunked(
            ref_model, thought_prompt_seqs, gen_suffix_ids=[], thought_ids=thought_ids,
            pad_id=pad_id, device=device, temperature=temperature, chunk_size=chunk_size,
        )
        ref_no_logits, targets_t, target_mask = evaluate_multitoken_continuation_logits(
            ref_model, eval_prefix_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
        )
        live_no_logits, _, _ = evaluate_multitoken_continuation_logits(
            model, eval_prefix_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
        )
        with_logits_flat, _, _ = evaluate_multitoken_continuation_logits(
            model, cont_seqs, cont_targets, pad_id, device, chunk_size=chunk_size
        )
        with_logits = with_logits_flat.view(bsz, group_size, targets_t.shape[1], -1)
        rewards = compute_reward(
            logits_thought=with_logits,
            logits_ref_nothought=ref_no_logits,
            targets=targets_t,
            reward_type="R2_log",
            tau=5.0,
            mask=target_mask,
        )
        advantages = compute_dr_grpo_advantages(rewards)
        group_std = rewards.std(dim=-1, unbiased=False)
        active = group_std > 1e-8
        zero_var_frac = float(1.0 - active.float().mean().item())
        ref_seq_nll = float(sequence_nll_from_logits(ref_no_logits, targets_t, target_mask).mean().item())
        live_seq_nll = float(sequence_nll_from_logits(live_no_logits, targets_t, target_mask).mean().item())

    model.train()
    model.config.use_cache = False
    optimizer.zero_grad(set_to_none=True)

    flat_seqs = [
        thought_prompt_seqs[b] + thought_ids[b, g].tolist()[:-1]
        for b in range(bsz)
        for g in range(group_size)
    ]
    flat_targets = thought_ids.reshape(bsz * group_size, thought_len)
    flat_old_lp = old_logprobs.detach().reshape(bsz * group_size, thought_len)
    flat_ref_lp = ref_thought_logprobs.detach().reshape(bsz * group_size, thought_len)
    flat_adv = advantages.reshape(bsz * group_size)
    flat_active = active[:, None].expand(bsz, group_size).reshape(bsz * group_size)

    total_rollouts = bsz * group_size
    n_active_rollouts = max(1, int(active.sum().item()) * group_size)
    temp = max(float(temperature), 1e-5)
    loss_pg_val = 0.0
    loss_kl_val = 0.0

    for s in range(0, total_rollouts, chunk_size):
        e = min(total_rollouts, s + chunk_size)
        sub_n = e - s
        kl_scale = float(sub_n) / float(total_rollouts)
        inp, mask = _pad_left(flat_seqs[s:e], pad_id, device)
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
        out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
        logits = out.logits[:, -thought_len:, :].float() / temp
        sub_new = F.log_softmax(logits, dim=-1).gather(-1, flat_targets[s:e].unsqueeze(-1)).squeeze(-1)
        sub_mask = flat_active[s:e, None].expand(sub_n, thought_len)

        sub_pg, _ = compute_dapo_pg_loss(
            new_logprobs=sub_new.unsqueeze(1),
            old_logprobs=flat_old_lp[s:e].unsqueeze(1),
            advantages=flat_adv[s:e].unsqueeze(1),
            token_mask=sub_mask.unsqueeze(1),
            max_thought_len=thought_len,
            clip_low=0.2,
            clip_high=0.28,
            n_active_groups=n_active_rollouts,
        )
        sub_kl = schulman_k3_kl(sub_new, flat_ref_lp[s:e]).mean()
        (sub_pg + (kl_scale * beta_kl_thought) * sub_kl).backward()
        loss_pg_val += float(sub_pg.item())
        loss_kl_val += kl_scale * float(sub_kl.item())

    loss_ntp = compute_ntp_loss_multitoken(model, eval_prefix_seqs, target_seqs, pad_id, device)
    (lambda_ntp * loss_ntp).backward()
    loss_ntp_val = float(loss_ntp.item())

    loss_cont_val = 0.0
    if continuation_sft_weight > 0.0:
        best_g = rewards.argmax(dim=-1).tolist()
        best_seqs = [cont_seqs[b * group_size + best_g[b]] for b in range(bsz)]
        best_logits, best_tgts, best_mask = evaluate_multitoken_continuation_logits(
            model, best_seqs, target_seqs, pad_id, device, chunk_size=min(chunk_size, bsz)
        )
        loss_cont = sequence_nll_from_logits(best_logits, best_tgts, best_mask).mean()
        (continuation_sft_weight * loss_cont).backward()
        loss_cont_val = float(loss_cont.item())

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {
        "loss_total": loss_pg_val + beta_kl_thought * loss_kl_val + lambda_ntp * loss_ntp_val + continuation_sft_weight * loss_cont_val,
        "loss_kl": loss_kl_val,
        "mean_reward": float(rewards.mean().item()),
        "zero_var_frac": zero_var_frac,
        "nothought_seq_nll_drift": live_seq_nll - ref_seq_nll,
    }


def evaluate_5_axes(
    model: nn.Module,
    tokenizer: Any,
    gsm_test: list[GSM8KItem],
    svamp_test: list[GSM8KItem],
    cloze_tok: list[tuple[list[int], list[int], int]],
    mbpp_tasks: list[MBPPTask],
    cloze_prompts: list[str],
    mbpp_prompts: list[str],
    *,
    thought_position: str,
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    h_ref_cloze: np.ndarray | None = None,
    h_ref_mbpp: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate all 5 preregistered axes: GSM8K-100, OOD SVAMP-60, Cloze-50, MBPP-40, and Drift."""
    model.eval()
    model.config.use_cache = True
    ev_gc = evaluate_exp018_gsm8k_and_cloze(
        model, tokenizer, gsm_test, cloze_tok,
        thought_position=thought_position, open_ids=open_ids, close_ids=close_ids,
        thought_len=thought_len, pad_id=pad_id, device=device, batch_size=16,
    )
    ev_sv = evaluate_exp018_gsm8k_and_cloze(
        model, tokenizer, svamp_test, cloze_tok[:2],
        thought_position=thought_position, open_ids=open_ids, close_ids=close_ids,
        thought_len=thought_len, pad_id=pad_id, device=device, batch_size=16,
    )
    ev_mbpp = eval_mbpp_unified_decoupled(model, tokenizer, mbpp_tasks, device, n_samples=4, max_new_tokens=160)
    h_cloze = extract_last_token_hidden_states(model, tokenizer, cloze_prompts, device, batch_size=16)
    h_mbpp = extract_last_token_hidden_states(model, tokenizer, mbpp_prompts, device, batch_size=16)

    drift: dict[str, Any] = {}
    if h_ref_cloze is not None and h_ref_mbpp is not None:
        drift["cloze_50"] = compute_representation_drift(h_ref_cloze, h_cloze, top_k=16)
        drift["mbpp_40"] = compute_representation_drift(h_ref_mbpp, h_mbpp, top_k=16)
        drift["combined_nontarget_90"] = compute_representation_drift(
            np.concatenate([h_ref_cloze, h_ref_mbpp], axis=0),
            np.concatenate([h_cloze, h_mbpp], axis=0),
            top_k=16,
        )
    return {
        "gsm8k": ev_gc["gsm8k"],
        "svamp_60": ev_sv["gsm8k"],
        "cloze": ev_gc["cloze"],
        "mbpp_40": ev_mbpp,
        "representation_drift": drift,
        "hits": {**ev_gc["hits"], "svamp_with": ev_sv["hits"]["gsm8k_with"]},
    }, h_cloze, h_mbpp


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-049: Full-Weight B5 SFT (Inline vs Prepend) vs Full-Weight RL")
    ap.add_argument("--seed", type=int, default=2047)
    ap.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--n-svamp", type=int, default=60)
    ap.add_argument("--n-mbpp", type=int, default=40)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--rl-steps", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--thought-len", type=int, default=96)
    ap.add_argument("--sft-lr", type=float, default=2e-5)
    ap.add_argument("--rl-lr", type=float, default=1e-5)
    ap.add_argument("--only-arm", type=str, default="", help="Optional single arm to run (e.g., onpolicy_fullft_prepend_rl)")
    ap.add_argument("--save-checkpoint-dir", type=str, default="", help="Optional dir to save trained champion weights + tokenizer")
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp049")
    args = ap.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gsm_cache = Path(os.environ.get("GSM8K_CACHE", "/tmp/gsm8k_cache"))
    mbpp_cache = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))

    gsm_train = load_gsm8k_split("train", gsm_cache, limit=args.n_train)
    gsm_test = load_gsm8k_split("test", gsm_cache, limit=args.n_eval)
    svamp_raw = load_svamp_items(gsm_cache, limit=args.n_svamp)
    svamp_test = [
        GSM8KItem(
            question=it.question,
            prompt=f"Question: {it.question}\nThe final numeric answer is ",
            answer_str=it.gold_int,
        )
        for it in svamp_raw
    ]
    mbpp_eval = load_mbpp_tasks(mbpp_cache, limit=260, min_tests=3)[220 : 220 + args.n_mbpp]
    print(f"Data: GSM({len(gsm_train)}/{len(gsm_test)}), SVAMP({len(svamp_test)}), Cloze({len(CLOZE_ITEMS)}), MBPP({len(mbpp_eval)})", flush=True)

    # Phase 0: Real 7B teacher distillation rationales (skip if running only on-policy RL champion)
    need_teacher = args.only_arm in ("", "b5_fullft_inline_sft_7b", "b5_fullft_prepend_sft_7b")
    if need_teacher:
        teacher_recs = generate_teacher_7b_rationales(
            args.teacher_model, gsm_train, device, dtype, max_new_tokens=128, batch_size=16
        )
        verified = [r for r in teacher_recs if r["exact_match"]]
        if len(verified) < 50:
            raise RuntimeError(f"Insufficient teacher rationales: {len(verified)}/{len(teacher_recs)}")
    else:
        teacher_recs, verified = [], []

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.base_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pad_id = int(ptok.pad_token_id)
    inline_open_ids = ptok.encode(INLINE_OPEN, add_special_tokens=False)
    inline_close_ids = ptok.encode(INLINE_CLOSE, add_special_tokens=False)
    prepend_open_ids = ptok.encode(PREPEND_OPEN, add_special_tokens=False)
    prepend_close_ids = ptok.encode(PREPEND_CLOSE, add_special_tokens=False)

    cloze_tok = [
        (
            ptok.encode(p, add_special_tokens=False),
            ptok.encode(f"{p}{THOUGHT_CUE_CLOZE}", add_special_tokens=False),
            int(ptok.encode(t, add_special_tokens=False)[0]),
        )
        for p, t in CLOZE_ITEMS
    ]
    cloze_prompts = [p for p, _ in CLOZE_ITEMS]
    mbpp_prompts = [format_mbpp_policy_prompt(t) for t in mbpp_eval]

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _reset_full() -> None:
        model.load_state_dict(base_state_cpu, strict=True)

    # Arm 1: base_zero_shot
    print("::clab::phase arm base_zero_shot", flush=True)
    base_res, h_ref_cloze, h_ref_mbpp = evaluate_5_axes(
        model, ptok, gsm_test, svamp_test, cloze_tok, mbpp_eval, cloze_prompts, mbpp_prompts,
        thought_position="prepend", open_ids=prepend_open_ids, close_ids=prepend_close_ids,
        thought_len=args.thought_len, pad_id=pad_id, device=device,
    )

    sft_pool = []
    for r in verified:
        tp = ptok.encode(f"Question: {r['question']}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        tt = ptok.encode(r["teacher_text"], add_special_tokens=False)[: args.thought_len]
        if tt:
            sft_pool.append((tp, tt, ptok.encode(r["prompt"], add_special_tokens=False), ptok.encode(r["answer_str"], add_special_tokens=False)))

    sft_steps = max(1, (len(sft_pool) * args.sft_epochs) // args.batch_size)
    results_out: dict[str, Any] = {"base_zero_shot": base_res}

    # Arms 2 & 3: Full-parameter B5 SFT (inline vs prepend)
    for arm_name, pos, o_ids, c_ids, offset in (
        ("b5_fullft_inline_sft_7b", "inline", inline_open_ids, inline_close_ids, 1),
        ("b5_fullft_prepend_sft_7b", "prepend", prepend_open_ids, prepend_close_ids, 2),
    ):
        if args.only_arm and args.only_arm != arm_name:
            continue
        print(f"::clab::phase arm {arm_name} ({sft_steps} steps)", flush=True)
        t_a = time.perf_counter()
        _reset_full()
        model.gradient_checkpointing_enable()
        torch.manual_seed(args.seed + offset)
        rng_a = random.Random(args.seed + offset)
        opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, weight_decay=0.01)
        hist = []
        for step in range(1, sft_steps + 1):
            batch = [rng_a.choice(sft_pool) for _ in range(args.batch_size)]
            st = sft_fullft_step(
                model, opt, [x[0] for x in batch], [x[1] for x in batch],
                [x[2] for x in batch], [x[3] for x in batch],
                thought_position=pos, open_ids=o_ids, close_ids=c_ids,
                pad_id=pad_id, device=device,
            )
            if not math.isfinite(st["loss_total"]):
                raise FloatingPointError(f"Non-finite loss in {arm_name} step {step}")
            if step == 1 or step % 40 == 0 or step == sft_steps:
                hist.append({"step": step, **st})
        model.gradient_checkpointing_disable()
        del opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        res_a, _, _ = evaluate_5_axes(
            model, ptok, gsm_test, svamp_test, cloze_tok, mbpp_eval, cloze_prompts, mbpp_prompts,
            thought_position=pos, open_ids=o_ids, close_ids=c_ids,
            thought_len=args.thought_len, pad_id=pad_id, device=device,
            h_ref_cloze=h_ref_cloze, h_ref_mbpp=h_ref_mbpp,
        )
        res_a["train_seconds"] = time.perf_counter() - t_a
        res_a["telemetry_history"] = hist
        results_out[arm_name] = res_a
        d = res_a["representation_drift"]["combined_nontarget_90"]
        print(
            f"  [{arm_name:26s}] gsm={res_a['gsm8k']['with_thought_em']*100:5.1f}% svamp={res_a['svamp_60']['with_thought_em']*100:5.1f}% "
            f"clz={res_a['cloze']['no_thought_acc']*100:4.1f}%/{res_a['cloze']['with_thought_acc']*100:4.1f}% "
            f"mbpp={res_a['mbpp_40']['greedy_gold_pass']*100:4.1f}% | relL2={d['mean_rel_l2_drift']:.4f} cka={d['linear_cka']:.4f} pca={d['pca_subspace_overlap']:.4f}",
            flush=True,
        )
        if args.save_checkpoint_dir and args.only_arm == arm_name:
            cdir = Path(args.save_checkpoint_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(cdir, safe_serialization=True)
            ptok.save_pretrained(cdir)
            print(f"Saved champion checkpoint ({arm_name}) -> {cdir}", flush=True)
        print(f"::clab::progress {offset}/3", flush=True)

    # Arm 4: Full-parameter strictly on-policy unsupervised rl_prepend_log
    if not args.only_arm or args.only_arm == "onpolicy_fullft_prepend_rl":
        print(f"::clab::phase arm onpolicy_fullft_prepend_rl ({args.rl_steps} steps)", flush=True)
        t_rl = time.perf_counter()
        _reset_full()
        ref_model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

        model.gradient_checkpointing_enable()
        torch.manual_seed(args.seed + 3)
        rng_rl = random.Random(args.seed + 3)
        opt_rl = torch.optim.AdamW(model.parameters(), lr=args.rl_lr, weight_decay=0.01)
        rl_pool = [
            (
                ptok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
                ptok.encode(it.prompt, add_special_tokens=False),
                ptok.encode(it.answer_str, add_special_tokens=False),
            )
            for it in gsm_train
        ]
        rl_hist = []
        for step in range(1, args.rl_steps + 1):
            batch = [rng_rl.choice(rl_pool) for _ in range(args.batch_size)]
            st = rl_fullft_step_with_ref_model(
                model, ref_model, opt_rl,
                [x[0] for x in batch], [x[1] for x in batch], [x[2] for x in batch],
                open_ids=prepend_open_ids, close_ids=prepend_close_ids,
                thought_len=args.thought_len, group_size=args.group_size,
                pad_id=pad_id, device=device, chunk_size=4,
            )
            if not math.isfinite(st["loss_total"]):
                raise FloatingPointError(f"Non-finite RL loss at step {step}")
            if step == 1 or step % 20 == 0 or step == args.rl_steps:
                rl_hist.append({"step": step, **st})
                print(f"  [fullft_rl] step {step:3d}/{args.rl_steps}: rew={st['mean_reward']:+.3f} kl={st['loss_kl']:.4f} drift={st['nothought_seq_nll_drift']:+.3f}", flush=True)

        model.gradient_checkpointing_disable()
        del opt_rl, ref_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        rl_res, _, _ = evaluate_5_axes(
            model, ptok, gsm_test, svamp_test, cloze_tok, mbpp_eval, cloze_prompts, mbpp_prompts,
            thought_position="prepend", open_ids=prepend_open_ids, close_ids=prepend_close_ids,
            thought_len=args.thought_len, pad_id=pad_id, device=device,
            h_ref_cloze=h_ref_cloze, h_ref_mbpp=h_ref_mbpp,
        )
        rl_res["train_seconds"] = time.perf_counter() - t_rl
        rl_res["telemetry_history"] = rl_hist
        results_out["onpolicy_fullft_prepend_rl"] = rl_res
        d_rl = rl_res["representation_drift"]["combined_nontarget_90"]
        print(
            f"  [onpolicy_fullft_prepend_rl] gsm={rl_res['gsm8k']['with_thought_em']*100:5.1f}% svamp={rl_res['svamp_60']['with_thought_em']*100:5.1f}% "
            f"clz={rl_res['cloze']['no_thought_acc']*100:4.1f}%/{rl_res['cloze']['with_thought_acc']*100:4.1f}% "
            f"mbpp={rl_res['mbpp_40']['greedy_gold_pass']*100:4.1f}% | relL2={d_rl['mean_rel_l2_drift']:.4f} cka={d_rl['linear_cka']:.4f} pca={d_rl['pca_subspace_overlap']:.4f}",
            flush=True,
        )
        if args.save_checkpoint_dir:
            cdir = Path(args.save_checkpoint_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(cdir, safe_serialization=True)
            ptok.save_pretrained(cdir)
            print(f"Saved champion checkpoint (onpolicy_fullft_prepend_rl) -> {cdir}", flush=True)
        print("::clab::progress 3/3", flush=True)

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp049_h1_fullft_sft_vs_rl",
        "exp_id": "EXP-049",
        "arms": [],
        "decision": {"verdict": "EXP049_SHARD_COMPLETE"},
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "teacher_stats": {
            "n_attempted": len(teacher_recs),
            "n_exact_match": len(verified),
            "exact_match_rate": float(len(verified) / max(1, len(teacher_recs))),
            "sft_steps": sft_steps,
        },
        "results": results_out,
    }
    out_path = out_dir / f"exp049_h1_fullft_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-049 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
