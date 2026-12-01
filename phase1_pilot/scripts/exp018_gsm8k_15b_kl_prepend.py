"""EXP-018: Crossing the DE-012 GSM8K Exploration Floor on Qwen2.5-1.5B (G=8, L=96, Thought-KL + LoRA).

Directly tests the two fixes derived from EXP-016 (DE-012):
  1. Above-floor pretrained backbone: `Qwen/Qwen2.5-1.5B` (vs. `2.0x` `Qwen/Qwen2.5-3B` dense ceiling)
     with `G=8` rollouts/problem, `thought_len=96`, and a clean step-by-step thought prompt
     (decoupled from the trailing "The final numeric answer is " cue).
  2. Explicit Schulman K3 KL-to-reference regularizer (`beta_kl_thought=0.04`) on generated thought
     tokens, powered by zero-extra-VRAM pure-PyTorch LoRA (`r=16, alpha=32`) whose disabled adapter
     provides the exact bit-identical frozen reference anchor `p_{theta_ref}` (DE-002 + DE-012).

Compares 3 live unsupervised SSL-as-RL arms (ZERO gold GSM8K rationales shown during training):
  - `rl_inline_log`    : RLP baseline (`inline` + clipped `R2_log`, KL-regularized)
  - `rl_prepend_log`   : Ephemeral prepend (`prepend` + clipped `R2_log`, KL-regularized)
  - `rl_prepend_brier` : Ephemeral prepend (`prepend` + `R3_brier`, KL-regularized)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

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
    greedy_decode_numeric_hits,
    load_gsm8k_split,
    mcnemar_exact,
    recompute_thought_logprobs_chunked,
    sample_thoughts_cached,
    sequence_nll_from_logits,
)

LORA_TARGET_SUFFIXES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

THOUGHT_CUE_MATH = "\nLet's work through the math step by step:\n"
THOUGHT_CUE_CLOZE = "\nBackground note:"


class LoRALinear(nn.Module):
    """Pure-PyTorch LoRA wrapper over a frozen `nn.Linear` with toggleable exact-zero reference mode."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        self.enabled = True

        in_f = base.in_features
        out_f = base.out_features
        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def reset_lora(self) -> None:
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b)
        return out + self.scaling * delta


def inject_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    target_suffixes: tuple[str, ...] = LORA_TARGET_SUFFIXES,
) -> int:
    """Freeze all base parameters and wrap matching `nn.Linear` modules with `LoRALinear`."""
    for p in model.parameters():
        p.requires_grad_(False)
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and any(child_name == sfx for sfx in target_suffixes):
                setattr(module, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced += 1
    return replaced


def reset_all_lora(model: nn.Module) -> None:
    """Reset every `LoRALinear` adapter back to exact step-0 identity (`B=0`)."""
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.reset_lora()


@contextlib.contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """Temporarily disable all LoRA adapters so `model` evaluates exact frozen `p_{theta_ref}`."""
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in mods]
    try:
        for m in mods:
            m.enabled = False
        yield
    finally:
        for m, st in zip(mods, prev):
            m.enabled = st


def schulman_k3_kl(new_logprobs: torch.Tensor, ref_logprobs: torch.Tensor, clamp_max: float = 10.0) -> torch.Tensor:
    """Unbiased non-negative Schulman K3 per-token KL estimator: `exp(r) - r - 1` where `r = ref - new`."""
    log_ratio = (ref_logprobs.detach() - new_logprobs).clamp(min=-clamp_max, max=clamp_max)
    kl = torch.exp(log_ratio) - log_ratio - 1.0
    return kl.clamp(min=0.0, max=clamp_max)


def rl_step_with_thought_kl(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    thought_prompt_seqs: list[list[int]],
    eval_prefix_seqs: list[list[int]],
    target_seqs: list[list[int]],
    *,
    thought_position: str,
    reward_type: str,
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
    chunk_size: int = 8,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """One Dr. GRPO + DAPO + thought-KL step using `lora_disabled(model)` as exact frozen reference."""
    bsz = len(eval_prefix_seqs)

    # 1. Sample `G` thoughts per problem from clean step-by-step cue
    thought_ids = sample_thoughts_cached(
        model, thought_prompt_seqs, gen_suffix_ids=[], thought_len=thought_len,
        group_size=group_size, pad_id=pad_id, device=device,
        temperature=temperature, greedy=False,
    )

    cont_seqs: list[list[int]] = []
    cont_targets: list[list[int]] = []
    for b in range(bsz):
        for g in range(group_size):
            cont_seqs.append(
                assemble_sequence(eval_prefix_seqs[b], thought_ids[b, g].tolist(), open_ids, close_ids, thought_position)
            )
            cont_targets.append(target_seqs[b])

    # 2. Compute detached old_logprobs, exact frozen-ref thought_logprobs, and frozen-anchor rewards
    model.eval()
    with torch.no_grad():
        old_logprobs = recompute_thought_logprobs_chunked(
            model, thought_prompt_seqs, gen_suffix_ids=[], thought_ids=thought_ids,
            pad_id=pad_id, device=device, temperature=temperature, chunk_size=chunk_size,
        )
        with lora_disabled(model):
            ref_thought_logprobs = recompute_thought_logprobs_chunked(
                model, thought_prompt_seqs, gen_suffix_ids=[], thought_ids=thought_ids,
                pad_id=pad_id, device=device, temperature=temperature, chunk_size=chunk_size,
            )
            ref_no_logits, targets_t, target_mask = evaluate_multitoken_continuation_logits(
                model, eval_prefix_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
            )
        live_no_logits, _, _ = evaluate_multitoken_continuation_logits(
            model, eval_prefix_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
        )
        with_logits_flat, _, _ = evaluate_multitoken_continuation_logits(
            model, cont_seqs, cont_targets, pad_id, device, chunk_size=chunk_size
        )
        max_m = targets_t.shape[1]
        with_logits = with_logits_flat.view(bsz, group_size, max_m, -1)

        rewards = compute_reward(
            logits_thought=with_logits,
            logits_ref_nothought=ref_no_logits,
            targets=targets_t,
            reward_type=reward_type,
            tau=5.0,
            mask=target_mask,
        )
        advantages = compute_dr_grpo_advantages(rewards)
        group_std = rewards.std(dim=-1, unbiased=False)
        active = group_std > 1e-8
        zero_var_frac = float(1.0 - active.float().mean().item())

        ref_seq_nll = float(sequence_nll_from_logits(ref_no_logits, targets_t, target_mask).mean().item())
        live_seq_nll = float(sequence_nll_from_logits(live_no_logits, targets_t, target_mask).mean().item())

    # 3. Differentiable Dr. GRPO + DAPO PG + Schulman K3 thought KL (exact micro-batched accumulation!)
    # Accumulating `.backward()` over rollout chunks of `chunk_size` yields mathematically identical
    # gradients to full-batch backward while cutting activation VRAM by `~(B*G)/chunk_size` (~8x).
    model.train()
    optimizer.zero_grad(set_to_none=True)

    flat_seqs: list[list[int]] = []
    for b in range(bsz):
        base = thought_prompt_seqs[b]
        for g in range(group_size):
            flat_seqs.append(base + thought_ids[b, g].tolist()[:-1])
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
    clip_num = 0.0
    clip_den = 0.0

    for s in range(0, total_rollouts, chunk_size):
        e = min(total_rollouts, s + chunk_size)
        sub_n = e - s
        kl_scale = float(sub_n) / float(total_rollouts)

        sub_seqs = flat_seqs[s:e]
        sub_tgts = flat_targets[s:e]
        sub_old = flat_old_lp[s:e]
        sub_ref = flat_ref_lp[s:e]
        sub_adv = flat_adv[s:e]
        sub_mask = flat_active[s:e, None].expand(sub_n, thought_len)

        inp, mask = _pad_left(sub_seqs, pad_id, device)
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
        out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
        logits = out.logits[:, -thought_len:, :].float() / temp
        log_probs = F.log_softmax(logits, dim=-1)
        sub_new = log_probs.gather(-1, sub_tgts.unsqueeze(-1)).squeeze(-1)  # [sub_n, L]

        # Exact Dr. GRPO + DAPO per-chunk PG loss: passing global `n_active_groups=n_active_rollouts`
        # with G_sub=1 divides every chunk by the exact global denominator `n_active * G * L_max`.
        sub_pg, sub_clip = compute_dapo_pg_loss(
            new_logprobs=sub_new.unsqueeze(1),
            old_logprobs=sub_old.unsqueeze(1),
            advantages=sub_adv.unsqueeze(1),
            token_mask=sub_mask.unsqueeze(1),
            max_thought_len=thought_len,
            clip_low=0.2,
            clip_high=0.28,
            n_active_groups=n_active_rollouts,
        )
        sub_kl = schulman_k3_kl(sub_new, sub_ref).mean()
        chunk_loss = sub_pg + (kl_scale * beta_kl_thought) * sub_kl
        chunk_loss.backward()

        loss_pg_val += float(sub_pg.item())
        loss_kl_val += kl_scale * float(sub_kl.item())
        active_cnt = float(sub_mask.float().sum().item())
        clip_num += float(sub_clip) * active_cnt
        clip_den += active_cnt

    # Auxiliary no-thought NTP loss + best-thought continuation CE (backwarded separately to stay low-VRAM)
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

    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
    optimizer.step()

    loss_total_val = (
        loss_pg_val
        + beta_kl_thought * loss_kl_val
        + lambda_ntp * loss_ntp_val
        + continuation_sft_weight * loss_cont_val
    )
    clip_frac = clip_num / clip_den if clip_den > 0.0 else 0.0

    return {
        "loss_total": loss_total_val,
        "loss_pg": loss_pg_val,
        "loss_kl": loss_kl_val,
        "loss_ntp": loss_ntp_val,
        "loss_cont": loss_cont_val,
        "mean_reward": float(rewards.mean().item()),
        "reward_std": float(group_std.mean().item()),
        "zero_var_frac": zero_var_frac,
        "nothought_seq_nll_drift": live_seq_nll - ref_seq_nll,
        "clip_frac": float(clip_frac),
    }


@torch.no_grad()
def evaluate_exp018_gsm8k_and_cloze(
    model: nn.Module,
    tokenizer: Any,
    gsm_items: list[GSM8KItem],
    cloze_items_tok: list[tuple[list[int], list[int], int]],
    *,
    thought_position: str | None,
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate GSM8K (using decoupled math thought cue) and Cloze (using background note cue)."""
    model.eval()
    eval_prefixes = [tokenizer.encode(it.prompt, add_special_tokens=False) for it in gsm_items]
    thought_prompts = [
        tokenizer.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        for it in gsm_items
    ]
    target_seqs = [tokenizer.encode(it.answer_str, add_special_tokens=False) for it in gsm_items]
    gold_strs = [it.answer_str for it in gsm_items]

    # 1. No-thought GSM8K
    no_logits, tgts, tmask = evaluate_multitoken_continuation_logits(
        model, eval_prefixes, target_seqs, pad_id, device, chunk_size=batch_size
    )
    no_seq_nll = float(sequence_nll_from_logits(no_logits, tgts, tmask).mean().item())
    no_hits = greedy_decode_numeric_hits(model, tokenizer, eval_prefixes, gold_strs, pad_id, device, batch_size=batch_size)

    # 2. No-thought Cloze
    c_eval_prefixes = [ep for ep, _, _ in cloze_items_tok]
    c_thought_prompts = [tp for _, tp, _ in cloze_items_tok]
    c_targets = [[t] for _, _, t in cloze_items_tok]
    c_no_logits, c_tgts, c_mask = evaluate_multitoken_continuation_logits(
        model, c_eval_prefixes, c_targets, pad_id, device, chunk_size=batch_size
    )
    c_no_nll = float(sequence_nll_from_logits(c_no_logits, c_tgts, c_mask).mean().item())
    c_no_hits = (c_no_logits[:, 0, :].argmax(dim=-1) == c_tgts[:, 0]).long().cpu().tolist()

    out: dict[str, Any] = {
        "gsm8k": {
            "n": len(gsm_items),
            "no_thought_em": sum(no_hits) / len(no_hits),
            "no_thought_seq_nll": no_seq_nll,
        },
        "cloze": {
            "n": len(cloze_items_tok),
            "no_thought_acc": sum(c_no_hits) / len(c_no_hits),
            "no_thought_nll": c_no_nll,
        },
        "hits": {
            "gsm8k_no": "".join(str(h) for h in no_hits),
            "cloze_no": "".join(str(h) for h in c_no_hits),
        },
        "sample_thoughts": [],
    }
    if thought_position is None:
        return out

    # 3. With-thought, swapped-thought, and half-truncated-thought on GSM8K
    thought_lists: list[list[int]] = []
    for s in range(0, len(thought_prompts), batch_size):
        t_ids = sample_thoughts_cached(
            model, thought_prompts[s : s + batch_size], gen_suffix_ids=[], thought_len=thought_len,
            group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
        )
        for i in range(t_ids.shape[0]):
            thought_lists.append(t_ids[i, 0].tolist())

    out["sample_thoughts"] = [
        {
            "question": gsm_items[i].question[:140],
            "gold": gsm_items[i].answer_str,
            "thought": tokenizer.decode(thought_lists[i], skip_special_tokens=False),
        }
        for i in range(min(5, len(gsm_items)))
    ]

    with_seqs = [
        assemble_sequence(p, tl, open_ids, close_ids, thought_position)
        for p, tl in zip(eval_prefixes, thought_lists)
    ]
    swapped_t = [thought_lists[(i + 1) % len(thought_lists)] for i in range(len(thought_lists))]
    swap_seqs = [
        assemble_sequence(p, tl, open_ids, close_ids, thought_position)
        for p, tl in zip(eval_prefixes, swapped_t)
    ]
    half_len = max(1, thought_len // 2)
    trunc_seqs = [
        assemble_sequence(p, tl[:half_len], open_ids, close_ids, thought_position)
        for p, tl in zip(eval_prefixes, thought_lists)
    ]

    w_logits, _, _ = evaluate_multitoken_continuation_logits(model, with_seqs, target_seqs, pad_id, device, chunk_size=batch_size)
    sw_logits, _, _ = evaluate_multitoken_continuation_logits(model, swap_seqs, target_seqs, pad_id, device, chunk_size=batch_size)
    tr_logits, _, _ = evaluate_multitoken_continuation_logits(model, trunc_seqs, target_seqs, pad_id, device, chunk_size=batch_size)

    w_seq_nll = float(sequence_nll_from_logits(w_logits, tgts, tmask).mean().item())
    sw_seq_nll = float(sequence_nll_from_logits(sw_logits, tgts, tmask).mean().item())
    tr_seq_nll = float(sequence_nll_from_logits(tr_logits, tgts, tmask).mean().item())

    w_hits = greedy_decode_numeric_hits(model, tokenizer, with_seqs, gold_strs, pad_id, device, batch_size=batch_size)
    sw_hits = greedy_decode_numeric_hits(model, tokenizer, swap_seqs, gold_strs, pad_id, device, batch_size=batch_size)

    out["gsm8k"].update({
        "with_thought_em": sum(w_hits) / len(w_hits),
        "with_thought_seq_nll": w_seq_nll,
        "swap_thought_em": sum(sw_hits) / len(sw_hits),
        "swap_thought_seq_nll": sw_seq_nll,
        "trunc_thought_seq_nll": tr_seq_nll,
        "delta_em_vs_nothought": (sum(w_hits) - sum(no_hits)) / len(w_hits),
        "delta_nll_vs_nothought": no_seq_nll - w_seq_nll,
        "delta_nll_swap": sw_seq_nll - w_seq_nll,
        "delta_nll_trunc": tr_seq_nll - w_seq_nll,
    })
    out["hits"]["gsm8k_with"] = "".join(str(h) for h in w_hits)
    out["hits"]["gsm8k_swap"] = "".join(str(h) for h in sw_hits)

    # 4. With-thought Cloze preservation
    c_thoughts: list[list[int]] = []
    for s in range(0, len(c_thought_prompts), batch_size):
        t_ids = sample_thoughts_cached(
            model, c_thought_prompts[s : s + batch_size], gen_suffix_ids=[], thought_len=16,
            group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
        )
        for i in range(t_ids.shape[0]):
            c_thoughts.append(t_ids[i, 0].tolist())
    c_with_seqs = [
        assemble_sequence(p, tl, open_ids, close_ids, thought_position)
        for p, tl in zip(c_eval_prefixes, c_thoughts)
    ]
    c_w_logits, _, _ = evaluate_multitoken_continuation_logits(model, c_with_seqs, c_targets, pad_id, device, chunk_size=batch_size)
    c_w_nll = float(sequence_nll_from_logits(c_w_logits, c_tgts, c_mask).mean().item())
    c_w_hits = (c_w_logits[:, 0, :].argmax(dim=-1) == c_tgts[:, 0]).long().cpu().tolist()
    out["cloze"].update({
        "with_thought_acc": sum(c_w_hits) / len(c_w_hits),
        "with_thought_nll": c_w_nll,
    })
    out["hits"]["cloze_with"] = "".join(str(h) for h in c_w_hits)
    return out


def run_exp018(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cache_dir = Path(args.cache_dir)
    gsm_train = load_gsm8k_split("train", cache_dir, limit=args.n_train)
    gsm_test = load_gsm8k_split("test", cache_dir, limit=args.n_eval)
    print(f"Loaded GSM8K: {len(gsm_train)} train, {len(gsm_test)} test items", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    inline_open_ids = tokenizer.encode(INLINE_OPEN, add_special_tokens=False)
    inline_close_ids = tokenizer.encode(INLINE_CLOSE, add_special_tokens=False)
    prepend_open_ids = tokenizer.encode(PREPEND_OPEN, add_special_tokens=False)
    prepend_close_ids = tokenizer.encode(PREPEND_CLOSE, add_special_tokens=False)

    def _encode_cloze(tok: Any) -> list[tuple[list[int], list[int], int]]:
        return [
            (
                tok.encode(p, add_special_tokens=False),
                tok.encode(f"{p}{THOUGHT_CUE_CLOZE}", add_special_tokens=False),
                int(tok.encode(t, add_special_tokens=False)[0]),
            )
            for p, t in CLOZE_ITEMS
        ]

    cloze_tok = _encode_cloze(tokenizer)

    # Phase 0: Dense 3B ceiling (`2.0x` params, dot-free key `B2_3B`)
    dense_baselines: dict[str, Any] = {}
    if args.ceiling_3b:
        print(f"=== Dense Ceiling Eval: B2_3B ({args.ceiling_3b}) ===", flush=True)
        c_tok = AutoTokenizer.from_pretrained(args.ceiling_3b)
        if c_tok.pad_token_id is None:
            c_tok.pad_token_id = c_tok.eos_token_id
        c_model = AutoModelForCausalLM.from_pretrained(args.ceiling_3b, dtype=dtype).to(device)
        c_params = sum(p.numel() for p in c_model.parameters())
        ev = evaluate_exp018_gsm8k_and_cloze(
            c_model, c_tok, gsm_test, _encode_cloze(c_tok),
            thought_position=None, open_ids=[], close_ids=[],
            thought_len=0, pad_id=int(c_tok.pad_token_id), device=device, batch_size=args.eval_batch_size,
        )
        dense_baselines["B2_3B"] = {
            "model_id": args.ceiling_3b,
            "n_params": c_params,
            "gsm8k": ev["gsm8k"],
            "cloze": ev["cloze"],
            "hits": ev["hits"],
        }
        print(
            f"  [B2_3B] params={c_params/1e9:.2f}B gsm8k_em={ev['gsm8k']['no_thought_em']*100:.1f}% "
            f"seq_nll={ev['gsm8k']['no_thought_seq_nll']:.3f} cloze={ev['cloze']['no_thought_acc']*100:.1f}%",
            flush=True,
        )
        del c_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Load `Qwen/Qwen2.5-1.5B` and inject LoRA (`r=16, alpha=32`)
    print(f"\n=== Loading Base Model + LoRA: {args.base_model} ===", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    base_params = sum(p.numel() for p in base_model.parameters())
    n_lora_mods = inject_lora(base_model, rank=args.lora_rank, alpha=args.lora_alpha)
    trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    print(
        f"  base_params={base_params/1e9:.2f}B, lora_modules={n_lora_mods}, "
        f"trainable_lora_params={trainable_params/1e6:.2f}M ({100*trainable_params/base_params:.2f}%)",
        flush=True,
    )

    # Phase 1: Zero-shot inline vs prepend on base 1.5B (LoRA at exact zero)
    zeroshot: dict[str, Any] = {}
    for cname, pos, o_ids, c_ids in (
        ("zs_inline_think", "inline", inline_open_ids, inline_close_ids),
        ("zs_prepend_think", "prepend", prepend_open_ids, prepend_close_ids),
    ):
        print(f"=== Zero-shot: {cname} ===", flush=True)
        ev = evaluate_exp018_gsm8k_and_cloze(
            base_model, tokenizer, gsm_test, cloze_tok,
            thought_position=pos, open_ids=o_ids, close_ids=c_ids, thought_len=args.thought_len,
            pad_id=pad_id, device=device, batch_size=args.eval_batch_size,
        )
        zeroshot[cname] = ev
        g = ev["gsm8k"]
        print(
            f"  [{cname}] gsm8k no={g['no_thought_em']*100:.1f}% with={g['with_thought_em']*100:.1f}% "
            f"swap={g['swap_thought_em']*100:.1f}% dNLL_sw={g['delta_nll_swap']:+.3f} "
            f"dNLL_tr={g['delta_nll_trunc']:+.3f} cloze={ev['cloze']['with_thought_acc']*100:.1f}%",
            flush=True,
        )

    # Pre-tokenize GSM8K train pool (question prompt + clean math thought prompt + numeric answer ONLY!)
    train_tok = [
        (
            tokenizer.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
            tokenizer.encode(it.prompt, add_special_tokens=False),
            tokenizer.encode(it.answer_str, add_special_tokens=False),
        )
        for it in gsm_train
    ]

    # Phase 2: 3 Live Unsupervised SSL-as-RL Arms (`G=8`, `L=96`, `beta_kl_thought=0.04`)
    rl_configs = [
        ("rl_inline_log", "inline", "R2_log", inline_open_ids, inline_close_ids),
        ("rl_prepend_log", "prepend", "R2_log", prepend_open_ids, prepend_close_ids),
        ("rl_prepend_brier", "prepend", "R3_brier", prepend_open_ids, prepend_close_ids),
    ]
    post_rl: dict[str, Any] = {}
    for idx, (arm_name, pos, rew_type, o_ids, c_ids) in enumerate(rl_configs, start=1):
        print(
            f"\n=== Live SSL-as-RL [{idx}/3] {arm_name} ({pos}, {rew_type}, {args.rl_steps} steps, G={args.group_size}, L={args.thought_len}, beta_kl={args.beta_kl_thought}) ===",
            flush=True,
        )
        t_arm = time.perf_counter()
        torch.manual_seed(args.seed + idx)
        rng_tr = random.Random(args.seed + idx)
        reset_all_lora(base_model)
        trainable = [p for p in base_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

        history: list[dict[str, Any]] = []
        log_every = max(1, args.rl_steps // 10)
        for step in range(1, args.rl_steps + 1):
            batch = [rng_tr.choice(train_tok) for _ in range(args.batch_size)]
            tp_b = [tp for tp, _, _ in batch]
            ep_b = [ep for _, ep, _ in batch]
            t_b = [t for _, _, t in batch]
            stats = rl_step_with_thought_kl(
                base_model, optimizer, tp_b, ep_b, t_b,
                thought_position=pos, reward_type=rew_type,
                open_ids=o_ids, close_ids=c_ids,
                thought_len=args.thought_len, group_size=args.group_size,
                pad_id=pad_id, device=device, temperature=args.temperature,
                beta_kl_thought=args.beta_kl_thought,
                lambda_ntp=args.lambda_ntp, continuation_sft_weight=args.continuation_sft_weight,
                chunk_size=args.chunk_size,
            )
            if not math.isfinite(stats["loss_total"]):
                raise FloatingPointError(f"Non-finite loss in {arm_name} at step {step}: {stats}")
            if step == 1 or step % log_every == 0 or step == args.rl_steps:
                history.append({"step": step, **stats})
                print(
                    f"  step {step:3d}/{args.rl_steps}: loss={stats['loss_total']:.3f} "
                    f"rew={stats['mean_reward']:+.3f} std={stats['reward_std']:.3f} "
                    f"kl={stats['loss_kl']:.4f} zvar={stats['zero_var_frac']:.2f} "
                    f"drift={stats['nothought_seq_nll_drift']:+.3f}",
                    flush=True,
                )

        ev = evaluate_exp018_gsm8k_and_cloze(
            base_model, tokenizer, gsm_test, cloze_tok,
            thought_position=pos, open_ids=o_ids, close_ids=c_ids, thought_len=args.thought_len,
            pad_id=pad_id, device=device, batch_size=args.eval_batch_size,
        )
        arm_secs = time.perf_counter() - t_arm
        g = ev["gsm8k"]
        print(
            f"  [rl:{arm_name:16s}] gsm8k no={g['no_thought_em']*100:.1f}% with={g['with_thought_em']*100:.1f}% "
            f"swap={g['swap_thought_em']*100:.1f}% dNLL_sw={g['delta_nll_swap']:+.3f} "
            f"dNLL_tr={g['delta_nll_trunc']:+.3f} seq_nll={g['with_thought_seq_nll']:.3f} "
            f"cloze={ev['cloze']['with_thought_acc']*100:.1f}% (no={ev['cloze']['no_thought_acc']*100:.1f}%)",
            flush=True,
        )
        post_rl[arm_name] = {
            "thought_position": pos,
            "reward_type": rew_type,
            "train_seconds": arm_secs,
            "final_telemetry": history[-1] if history else {},
            "telemetry_history": history,
            "gsm8k": ev["gsm8k"],
            "cloze": ev["cloze"],
            "hits": ev["hits"],
            "sample_thoughts": ev["sample_thoughts"],
        }
        print(f"::clab::progress {idx}/3", flush=True)

    # 10 pre-specified paired McNemar tests (Bonferroni-10)
    b2_3b_hits = (
        dense_baselines["B2_3B"]["hits"]["gsm8k_no"]
        if "B2_3B" in dense_baselines
        else zeroshot["zs_prepend_think"]["hits"]["gsm8k_no"]
    )
    pairs = {
        "zs_prepend_vs_inline_gsm8k": (
            zeroshot["zs_prepend_think"]["hits"]["gsm8k_with"],
            zeroshot["zs_inline_think"]["hits"]["gsm8k_with"],
        ),
        "zs_prepend_vs_inline_cloze": (
            zeroshot["zs_prepend_think"]["hits"]["cloze_with"],
            zeroshot["zs_inline_think"]["hits"]["cloze_with"],
        ),
        "rl_prepend_log_vs_rlp_inline_log_gsm8k": (
            post_rl["rl_prepend_log"]["hits"]["gsm8k_with"],
            post_rl["rl_inline_log"]["hits"]["gsm8k_with"],
        ),
        "rl_prepend_log_vs_rlp_inline_log_cloze": (
            post_rl["rl_prepend_log"]["hits"]["cloze_with"],
            post_rl["rl_inline_log"]["hits"]["cloze_with"],
        ),
        "rl_prepend_brier_vs_rlp_inline_log_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            post_rl["rl_inline_log"]["hits"]["gsm8k_with"],
        ),
        "rl_prepend_brier_vs_rlp_inline_log_cloze": (
            post_rl["rl_prepend_brier"]["hits"]["cloze_with"],
            post_rl["rl_inline_log"]["hits"]["cloze_with"],
        ),
        "rl_prepend_log_vs_base_15b_gsm8k": (
            post_rl["rl_prepend_log"]["hits"]["gsm8k_with"],
            zeroshot["zs_prepend_think"]["hits"]["gsm8k_no"],
        ),
        "rl_prepend_brier_vs_base_15b_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            zeroshot["zs_prepend_think"]["hits"]["gsm8k_no"],
        ),
        "rl_prepend_log_with_vs_swap_gsm8k": (
            post_rl["rl_prepend_log"]["hits"]["gsm8k_with"],
            post_rl["rl_prepend_log"]["hits"]["gsm8k_swap"],
        ),
        "rl_prepend_log_vs_b2_3b_gsm8k": (
            post_rl["rl_prepend_log"]["hits"]["gsm8k_with"],
            b2_3b_hits,
        ),
    }
    mcnemar_out: dict[str, Any] = {}
    for k, (ha, hb) in pairs.items():
        r = mcnemar_exact(ha, hb)
        r["p_bonf10"] = min(1.0, r["p_raw"] * 10.0)
        mcnemar_out[k] = r

    flops_accounting = {
        "base_15b_params": base_params,
        "trainable_lora_params": trainable_params,
        "b2_3b_param_ratio": (
            dense_baselines["B2_3B"]["n_params"] / base_params if "B2_3B" in dense_baselines else None
        ),
        "thought_len_per_hard_answer": args.thought_len,
    }

    elapsed = time.perf_counter() - t0
    dense_clean = {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in dense_baselines.items()}
    zs_clean = {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in zeroshot.items()}
    rl_clean = {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in post_rl.items()}

    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-018",
        "base_model": args.base_model,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "flops_accounting": flops_accounting,
        "dense_baselines": dense_clean,
        "zeroshot": zs_clean,
        "arms": [{"arm": k, **v} for k, v in rl_clean.items()],
        "post_rl": rl_clean,
        "mcnemar_bonf10": mcnemar_out,
        "decision": {
            "verdict": "DIAGNOSTIC_COMPLETE",
            "base_model": args.base_model,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-018 COMPLETE in {elapsed/60:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-018: Qwen2.5-1.5B GSM8K Prepend vs RLP with G=8, L=96, Thought-KL + LoRA.")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--ceiling-3b", default="Qwen/Qwen2.5-3B")
    p.add_argument("--thought-len", type=int, default=96)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--rl-steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta-kl-thought", type=float, default=0.04)
    p.add_argument("--lambda-ntp", type=float, default=0.2)
    p.add_argument("--continuation-sft-weight", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default="/tmp/big_probs_gsm8k_cache")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp018(parse_args())
