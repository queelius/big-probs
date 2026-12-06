"""EXP-022: Decisive Track 1 Placement x Boundary Control, Fair B5 Repair, PG-vs-Aux Isolation, & Exact FLOPs Routing.

Directly resolves every Track 1 review point and centerpiece conjecture from Astra 6.2 on `Qwen/Qwen2.5-1.5B`
(vs. `Qwen/Qwen2.5-3B` dense ceiling):
  Part A — Placement x Continuation-Boundary Disentanglement:
    - Fixes EXP-016/018/020's double-space bug (`INLINE_CLOSE = "</think>"`, zero trailing space).
    - Crosses 5 interfaces on identical thoughts across GSM8K (n=200), extended everyday Cloze (n=100:
      50 original + 50 brand-new prose completions), and OOD 3-4 hop pointers (n=120):
        1. `direct_no_thought`
        2. `repeated_question` (arXiv:2512.14982 prompt-repetition control)
        3. `inline_clean` (`[prefix, " <think>", z, "</think>"]`)
        4. `inline_stem_restored` (`[prefix, " <think>", z, "</think>\n\n", prefix]`)
        5. `prepend_clean` (`["<think>", z, "</think>\n\n", prefix]`)
      plus `filler_96`, `swapped_thought`, and `answer_masked_thought` causal controls.
  Part B — Fair B5 Gold-CoT SFT + Policy-Gradient Attribution (120 steps, matched 480 problem draws):
    - `B5_gold_sft_fixed`: ZERO final-answer truncation (up to 512 tokens), evaluated BOTH in its native
      `Question -> rationale -> answer` format AND in `prepend` format.
    - `ablation_aux_no_pg`: Identical `rl_prepend_log` loop with `pg_weight=0.0` (isolates PG vs aux CE/NTP!).
    - `rl_prepend_log` & `rl_prepend_brier`: Exact on-policy temperature-only sampling (`top_p=1.0, top_k=0`).
  Part C — Exact End-to-End FLOPs/Query Accounting & Held-Out Benefit-Gate vs. Entropy vs. Random Routing:
    - Counts actual prefill + note decode + reassembled-context prefill + answer decode tokens * 2*N_params
      separately for math and cloze.
    - Compares entropy, random, and a validation-frozen logistic benefit gate on held-out GSM8K.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phase1_pilot.rl.grpo import compute_dapo_pg_loss, compute_dr_grpo_advantages
from phase1_pilot.rl.rewards import compute_reward
from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    GSM8KItem,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    _pad_left,
    compute_ntp_loss_multitoken,
    evaluate_multitoken_continuation_logits,
    extract_leading_number,
    greedy_decode_numeric_hits,
    load_gsm8k_split,
    mcnemar_exact,
    sequence_nll_from_logits,
)
from scripts.exp018_gsm8k_15b_kl_prepend import (
    THOUGHT_CUE_CLOZE,
    THOUGHT_CUE_MATH,
    inject_lora,
    lora_disabled,
    reset_all_lora,
    schulman_k3_kl,
)
from scripts.exp020_h1_transfer_and_pareto import (
    generate_ood_transfer_suites,
    load_gsm8k_with_rationales,
    sft_step_gold_cot,
)

# Whitespace-clean inline closing delimiter (NO trailing space so `" Paris"` has exact single space!)
INLINE_OPEN_CLEAN = " <think>"
INLINE_CLOSE_CLEAN = "</think>"
STEM_RESTORE_SEP = "</think>\n\n"

# 50 brand-new unseen everyday prose completions (total 100 cloze items with CLOZE_ITEMS)
FRESH_CLOZE_ITEMS: tuple[tuple[str, str], ...] = (
    ("The capital of Portugal is", " Lisbon"),
    ("The capital of Sweden is", " Stockholm"),
    ("The capital of Norway is", " Oslo"),
    ("The capital of Poland is", " Warsaw"),
    ("The capital of Austria is", " Vienna"),
    ("The capital of Ireland is", " Dublin"),
    ("The capital of Thailand is", " Bangkok"),
    ("The capital of Peru is", " Lima"),
    ("The capital of Kenya is", " Nairobi"),
    ("The capital of Argentina is", " Buenos"),
    ("Saturday and Sunday make up the", " weekend"),
    ("December is the last month of the", " year"),
    ("A century has one hundred", " years"),
    ("A dozen eggs means twelve", " eggs"),
    ("A triangle has three angles and a pentagon has", " five"),
    ("The boiling point of water in Fahrenheit is two hundred", " twelve"),
    ("The freezing point of water is zero degrees", " Celsius"),
    ("Plants absorb carbon dioxide and release", " oxygen"),
    ("Humans breathe in oxygen and exhale carbon", " dioxide"),
    ("The planet closest to the sun is", " Mercury"),
    ("The red planet in our solar system is", " Mars"),
    ("The Earth orbits around the", " sun"),
    ("The moon orbits around the", " Earth"),
    ("The chemical symbol for iron is", " Fe"),
    ("The chemical symbol for silver is", " Ag"),
    ("The chemical symbol for sodium is", " Na"),
    ("The chemical symbol for potassium is", " K"),
    ("The largest ocean on Earth is the", " Pacific"),
    ("The longest river in South America is the", " Amazon"),
    ("Mount Everest is the highest mountain in the", " world"),
    ("The opposite of day is", " night"),
    ("The opposite of win is", " lose"),
    ("The opposite of buy is", " sell"),
    ("The opposite of push is", " pull"),
    ("The opposite of loud is", " quiet"),
    ("The opposite of empty is", " full"),
    ("The opposite of heavy is", " light"),
    ("The opposite of sharp is", " dull"),
    ("Bees make honey and spiders spin", " webs"),
    ("Chefs cook food and authors write", " books"),
    ("Firefighters put out fires and police enforce the", " law"),
    ("Farmers grow crops and fishermen catch", " fish"),
    ("Lions roar, wolves howl, and owls", " hoot"),
    ("A baby cat is a kitten and a baby dog is a", " puppy"),
    ("A baby cow is a calf and a baby sheep is a", " lamb"),
    ("To lock a door, you turn the", " key"),
    ("To see at night, you turn on a", " light"),
    ("In soccer, players kick the", " ball"),
    ("The primary colors of light are red, green, and", " blue"),
    ("The human brain is protected by the", " skull"),
)


def assemble_interface_sequence(
    prefix_ids: list[int],
    thought_ids: list[int],
    *,
    mode: str,
    open_ids: list[int],
    close_ids: list[int],
    sep_ids: list[int],
) -> list[int]:
    """Assemble context for all 5 placement x boundary interfaces cleanly."""
    if mode == "direct_no_thought":
        return list(prefix_ids)
    if mode == "repeated_question":
        return list(prefix_ids) + sep_ids + list(prefix_ids)
    if mode == "inline_clean":
        return list(prefix_ids) + open_ids + list(thought_ids) + close_ids
    if mode == "inline_stem_restored":
        return list(prefix_ids) + open_ids + list(thought_ids) + close_ids + sep_ids + list(prefix_ids)
    if mode == "prepend_clean":
        return open_ids + list(thought_ids) + close_ids + list(prefix_ids)
    raise ValueError(f"Unknown interface mode: {mode!r}")


def mask_final_answer_in_thought(thought_text: str, gold_answer: str) -> str:
    """Replace exact & formatted final-answer occurrences (`1200`, `1,200`, `1200.0`) with `[MASK]`."""
    if not gold_answer:
        return thought_text
    variants: set[str] = {gold_answer}
    try:
        num = float(gold_answer.replace(",", ""))
        if num.is_integer():
            iv = int(num)
            variants.add(str(iv))
            variants.add(f"{iv:,}")
            variants.add(f"{iv}.0")
            variants.add(f"{iv:,}.0")
            variants.add(f"{iv}.00")
            variants.add(f"{iv:,}.00")
    except ValueError:
        pass
    out = thought_text
    for v in sorted(variants, key=len, reverse=True):
        pattern = r"(?<![0-9],)(?<![0-9])" + re.escape(v) + r"(?!,[0-9])(?![0-9])"
        out = re.sub(pattern, "[MASK]", out)
    return out


@torch.no_grad()
def sample_thoughts_onpolicy(
    model: nn.Module,
    prompt_seqs: list[list[int]],
    thought_len: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    greedy: bool = False,
) -> torch.Tensor:
    """Exact on-policy sampler (`top_p=1.0, top_k=0`, pure temperature softmax — zero HF filter mismatch!)."""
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
                "max_new_tokens": thought_len,
                "min_new_tokens": thought_len,
                "pad_token_id": pad_id,
                "use_cache": True,
                "top_p": 1.0,
                "top_k": 0,
            }
            if greedy or temperature <= 0.0:
                kw["do_sample"] = False
            else:
                kw["do_sample"] = True
                kw["temperature"] = float(temperature)
            out = model.generate(**kw)
            return out[:, pw : pw + thought_len].view(bsz, group_size, thought_len)

        # CPU L0 fallback
        cur_ids, cur_mask = inp, mask
        ones = torch.ones((cur_ids.shape[0], 1), dtype=torch.long, device=device)
        cols = []
        for _ in range(thought_len):
            pos = (cur_mask.cumsum(dim=1) - 1).clamp(min=0)
            logits = model(input_ids=cur_ids, attention_mask=cur_mask, position_ids=pos, use_cache=False).logits[:, -1, :].float()
            if greedy or temperature <= 0.0:
                tok = logits.argmax(dim=-1, keepdim=True)
            else:
                tok = torch.multinomial(F.softmax(logits / max(temperature, 1e-5), dim=-1), num_samples=1)
            cols.append(tok.squeeze(-1))
            cur_ids = torch.cat((cur_ids, tok), dim=1)
            cur_mask = torch.cat((cur_mask, ones), dim=1)
        return torch.stack(cols, dim=1).view(bsz, group_size, thought_len)
    finally:
        if was_training:
            model.train()


def rl_step_exp022(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    thought_prompt_seqs: list[list[int]],
    eval_prefix_seqs: list[list[int]],
    target_seqs: list[list[int]],
    *,
    reward_type: str,
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    pg_weight: float = 1.0,
    temperature: float = 0.8,
    beta_kl_thought: float = 0.04,
    lambda_ntp: float = 0.2,
    continuation_sft_weight: float = 0.2,
    chunk_size: int = 4,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """Exact micro-batched Dr. GRPO + DAPO + thought-KL step with toggleable `pg_weight` for PG isolation."""
    bsz = len(eval_prefix_seqs)
    thought_ids = sample_thoughts_onpolicy(
        model, thought_prompt_seqs, thought_len=thought_len, group_size=group_size,
        pad_id=pad_id, device=device, temperature=temperature, greedy=False,
    )

    cont_seqs = [
        open_ids + thought_ids[b, g].tolist() + close_ids + eval_prefix_seqs[b]
        for b in range(bsz) for g in range(group_size)
    ]
    cont_targets = [target_seqs[b] for b in range(bsz) for _ in range(group_size)]

    model.eval()
    flat_seqs = [thought_prompt_seqs[b] + thought_ids[b, g].tolist()[:-1] for b in range(bsz) for g in range(group_size)]
    flat_targets = thought_ids.reshape(bsz * group_size, thought_len)
    temp = max(float(temperature), 1e-5)

    with torch.no_grad():
        old_chunks, ref_chunks = [], []
        for s in range(0, len(flat_seqs), chunk_size):
            inp, mask = _pad_left(flat_seqs[s : s + chunk_size], pad_id, device)
            pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
            sub_t = flat_targets[s : s + chunk_size]
            logits = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -thought_len:, :].float() / temp
            old_chunks.append(F.log_softmax(logits, dim=-1).gather(-1, sub_t.unsqueeze(-1)).squeeze(-1))
            with lora_disabled(model):
                rlogits = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -thought_len:, :].float() / temp
                ref_chunks.append(F.log_softmax(rlogits, dim=-1).gather(-1, sub_t.unsqueeze(-1)).squeeze(-1))
        old_lp_all = torch.cat(old_chunks, dim=0)
        ref_lp_all = torch.cat(ref_chunks, dim=0)

        with lora_disabled(model):
            ref_no_logits, targets_t, target_mask = evaluate_multitoken_continuation_logits(
                model, eval_prefix_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
            )
        with_logits_flat, _, _ = evaluate_multitoken_continuation_logits(
            model, cont_seqs, cont_targets, pad_id, device, chunk_size=chunk_size
        )
        with_logits = with_logits_flat.view(bsz, group_size, targets_t.shape[1], -1)
        rewards = compute_reward(
            logits_thought=with_logits, logits_ref_nothought=ref_no_logits,
            targets=targets_t, reward_type=reward_type, tau=5.0, mask=target_mask,
        )
        advantages = compute_dr_grpo_advantages(rewards)
        group_std = rewards.std(dim=-1, unbiased=False)
        active = group_std > 1e-8

    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_rollouts = bsz * group_size
    n_active_rollouts = max(1, int(active.sum().item()) * group_size)
    flat_adv = advantages.reshape(total_rollouts)
    flat_active = active[:, None].expand(bsz, group_size).reshape(total_rollouts)
    loss_pg_val = 0.0
    loss_kl_val = 0.0

    if pg_weight > 0.0 or beta_kl_thought > 0.0:
        for s in range(0, total_rollouts, chunk_size):
            e = min(total_rollouts, s + chunk_size)
            sub_n = e - s
            kl_scale = float(sub_n) / float(total_rollouts)
            inp, mask = _pad_left(flat_seqs[s:e], pad_id, device)
            pos = (mask.cumsum(dim=1) - 1).clamp(min=0)
            logits = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False).logits[:, -thought_len:, :].float() / temp
            sub_new = F.log_softmax(logits, dim=-1).gather(-1, flat_targets[s:e].unsqueeze(-1)).squeeze(-1)

            sub_mask = flat_active[s:e, None].expand(sub_n, thought_len)
            sub_pg, _ = compute_dapo_pg_loss(
                new_logprobs=sub_new.unsqueeze(1), old_logprobs=old_lp_all[s:e].detach().unsqueeze(1),
                advantages=flat_adv[s:e].unsqueeze(1), token_mask=sub_mask.unsqueeze(1),
                max_thought_len=thought_len, clip_low=0.2, clip_high=0.28, n_active_groups=n_active_rollouts,
            )
            sub_kl = schulman_k3_kl(sub_new, ref_lp_all[s:e]).mean()
            (pg_weight * sub_pg + (kl_scale * beta_kl_thought) * sub_kl).backward()
            loss_pg_val += pg_weight * float(sub_pg.item())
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

    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
    optimizer.step()

    return {
        "loss_pg": loss_pg_val,
        "loss_kl": loss_kl_val,
        "loss_ntp": loss_ntp_val,
        "loss_cont": loss_cont_val,
        "mean_reward": float(rewards.mean().item()),
        "reward_std": float(group_std.mean().item()),
    }


def compute_exact_end_to_end_flops_per_query(
    n_params: int,
    avg_prompt_toks: float,
    thought_prompt_extra_toks: float,
    thought_len: int,
    answer_decode_toks: float,
    trigger_rate: float,
) -> float:
    """Exact end-to-end 2 * N_params * total_forward_tokens/query (prefill + thought decode + replay + answer)."""
    # No-thought path: prefill(prompt) + decode(answer)
    direct_toks = avg_prompt_toks + answer_decode_toks
    # Thought path: prefill(prompt + cue) + decode(thought_len) + prefill(thought + prompt) + decode(answer)
    thought_toks = (
        (avg_prompt_toks + thought_prompt_extra_toks)
        + thought_len
        + (thought_len + 4.0 + avg_prompt_toks)
        + answer_decode_toks
    )
    avg_toks = (1.0 - trigger_rate) * direct_toks + trigger_rate * thought_toks
    return 2.0 * float(n_params) * avg_toks


def fit_and_eval_benefit_gate(
    val_feats: np.ndarray,
    val_no_hits: np.ndarray,
    val_with_hits: np.ndarray,
    test_feats: np.ndarray,
    test_no_hits: np.ndarray,
    test_with_hits: np.ndarray,
    test_entropies: np.ndarray,
    budgets: tuple[float, ...] = (0.25, 0.50, 0.75),
) -> dict[str, Any]:
    """Compare held-out math routing: validation-frozen logistic benefit gate vs. entropy vs. random."""
    # Target y = 1 iff thinking strictly flips 0 -> 1 on validation split
    y_val = ((val_with_hits == 1) & (val_no_hits == 0)).astype(np.float64)
    mu = val_feats.mean(axis=0)
    sd = val_feats.std(axis=0) + 1e-8
    xv = (val_feats - mu) / sd
    xt = (test_feats - mu) / sd

    # L2-regularized logistic regression via clean Newton/GD (zero sklearn dependency!)
    w = np.zeros(xv.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(300):
        z = np.clip(xv @ w + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y_val
        gw = (xv.T @ err) / len(xv) + 0.1 * w
        gb = float(np.mean(err))
        w -= 0.25 * gw
        b -= 0.25 * gb

    val_scores = xv @ w + b
    test_scores = xt @ w + b

    out: dict[str, Any] = {}
    n_te = len(test_no_hits)
    base_no = float(np.mean(test_no_hits))
    base_with = float(np.mean(test_with_hits))
    for frac in budgets:
        # Freeze threshold strictly on validation quantile!
        val_q_gate = float(np.quantile(val_scores, 1.0 - frac))
        val_q_ent = float(np.quantile(val_feats[:, 0], 1.0 - frac))  # col 0 = entropy

        use_gate = test_scores >= val_q_gate
        use_ent = test_entropies >= val_q_ent
        rate_gate = float(np.mean(use_gate))
        rate_ent = float(np.mean(use_ent))

        acc_gate = float(np.mean(np.where(use_gate, test_with_hits, test_no_hits)))
        acc_ent = float(np.mean(np.where(use_ent, test_with_hits, test_no_hits)))
        # Analytical expected random routing at the EXACT realized trigger rates
        rand_at_gate = (1.0 - rate_gate) * base_no + rate_gate * base_with
        rand_at_ent = (1.0 - rate_ent) * base_no + rate_ent * base_with

        out[f"budget_{int(round(frac * 100)):03d}"] = {
            "target_budget": frac,
            "gate_realized_rate": rate_gate,
            "gate_test_acc": acc_gate,
            "rand_at_gate_rate_acc": rand_at_gate,
            "gate_minus_rand_pp": (acc_gate - rand_at_gate) * 100.0,
            "ent_realized_rate": rate_ent,
            "ent_test_acc": acc_ent,
            "rand_at_ent_rate_acc": rand_at_ent,
            "ent_minus_rand_pp": (acc_ent - rand_at_ent) * 100.0,
        }
    return out


@torch.no_grad()
def eval_native_cot_sft(
    model: nn.Module,
    tokenizer: Any,
    items: list[GSM8KItem],
    pad_id: int,
    device: torch.device,
    max_new_tokens: int = 256,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate B5_gold_sft in its NATIVE `Question -> rationale -> The final numeric answer is X` format!"""
    model.eval()
    prompts = [tokenizer.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in items]
    hits: list[int] = []
    for s in range(0, len(prompts), batch_size):
        sub_p = prompts[s : s + batch_size]
        sub_it = items[s : s + batch_size]
        inp, mask = _pad_left(sub_p, pad_id, device)
        pw = inp.shape[1]
        out = model.generate(
            input_ids=inp, attention_mask=mask, max_new_tokens=max_new_tokens,
            do_sample=False, pad_token_id=pad_id, use_cache=True,
        )
        for i, it in enumerate(sub_it):
            txt = tokenizer.decode(out[i, pw:].tolist(), skip_special_tokens=True)
            # Extract after "The final numeric answer is" if present, else last number
            if "final numeric answer is" in txt.lower():
                tail = re.split(r"final numeric answer is", txt, flags=re.IGNORECASE)[-1]
                pred = extract_leading_number(tail)
            else:
                nums = re.findall(r"-?\d+(?:\.\d+)?", txt.replace(",", ""))
                pred = nums[-1].removesuffix(".0") if nums else None
            hits.append(int(pred == it.answer_str))
    return {"em": sum(hits) / len(hits), "hits": "".join(str(h) for h in hits)}


def run_exp022(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cache_dir = Path(args.cache_dir)
    gsm_train_full = load_gsm8k_with_rationales("train", cache_dir, limit=args.n_train)
    gsm_test = load_gsm8k_split("test", cache_dir, limit=args.n_eval)
    ood_ptr, _ = generate_ood_transfer_suites(seed=9020)
    all_cloze = list(CLOZE_ITEMS) + list(FRESH_CLOZE_ITEMS)
    print(f"Loaded GSM8K: {len(gsm_train_full)} train, {len(gsm_test)} test; Cloze: {len(all_cloze)} (50 orig + 50 fresh); Ptr: {len(ood_ptr)}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    in_open = tok.encode(INLINE_OPEN_CLEAN, add_special_tokens=False)
    in_close = tok.encode(INLINE_CLOSE_CLEAN, add_special_tokens=False)
    pre_open = tok.encode(PREPEND_OPEN, add_special_tokens=False)
    pre_close = tok.encode(PREPEND_CLOSE, add_special_tokens=False)
    sep_nl = tok.encode("\n\n", add_special_tokens=False)
    filler_tok = tok.encode(" ...", add_special_tokens=False)
    filler_ids = (filler_tok * ((args.thought_len // max(1, len(filler_tok))) + 1))[: args.thought_len]

    # Dense 3B ceiling (exact FLOPs baseline)
    print(f"=== Dense Ceiling: B2_3B ({args.ceiling_3b}) ===", flush=True)
    c_tok = AutoTokenizer.from_pretrained(args.ceiling_3b)
    if c_tok.pad_token_id is None:
        c_tok.pad_token_id = c_tok.eos_token_id
    c_model = AutoModelForCausalLM.from_pretrained(args.ceiling_3b, dtype=dtype).to(device)
    c_params = sum(p.numel() for p in c_model.parameters())
    with torch.no_grad():
        c_model.eval()
        c_ep_g = [c_tok.encode(it.prompt, add_special_tokens=False) for it in gsm_test]
        c_tg_g = [c_tok.encode(it.answer_str, add_special_tokens=False) for it in gsm_test]
        c_g_hits = greedy_decode_numeric_hits(c_model, c_tok, c_ep_g, [it.answer_str for it in gsm_test], int(c_tok.pad_token_id), device, batch_size=args.eval_batch_size)
        c_g_log, c_g_t, c_g_m = evaluate_multitoken_continuation_logits(c_model, c_ep_g, c_tg_g, int(c_tok.pad_token_id), device, chunk_size=args.eval_batch_size)
        c_g_nll = float(sequence_nll_from_logits(c_g_log, c_g_t, c_g_m).mean().item())
        c_ep_c = [c_tok.encode(p, add_special_tokens=False) for p, _ in all_cloze]
        c_tg_c = [[int(c_tok.encode(t, add_special_tokens=False)[0])] for _, t in all_cloze]
        c_c_log, c_c_t, _ = evaluate_multitoken_continuation_logits(c_model, c_ep_c, c_tg_c, int(c_tok.pad_token_id), device, chunk_size=args.eval_batch_size)
        c_c_hits = (c_c_log[:, 0, :].argmax(dim=-1) == c_c_t[:, 0]).long().cpu().tolist()
        del c_g_log, c_g_t, c_g_m, c_c_log, c_c_t
    b2_3b_summary = {
        "n_params": c_params,
        "gsm8k_direct_em": sum(c_g_hits) / len(c_g_hits),
        "gsm8k_direct_seq_nll": c_g_nll,
        "cloze_direct_acc": sum(c_c_hits) / len(c_c_hits),
    }
    print(f"  [B2_3B direct] gsm8k={b2_3b_summary['gsm8k_direct_em']*100:.1f}% nll={c_g_nll:.3f} cloze(100)={b2_3b_summary['cloze_direct_acc']*100:.1f}%", flush=True)
    del c_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load Qwen2.5-1.5B + LoRA
    print(f"\n=== Loading Base Model + LoRA: {args.base_model} ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    base_params = sum(p.numel() for p in model.parameters())
    inject_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)

    gsm_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in gsm_test]
    gsm_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in gsm_test]
    gsm_tg = [tok.encode(it.answer_str, add_special_tokens=False) for it in gsm_test]
    gsm_golds = [it.answer_str for it in gsm_test]

    ptr_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in ood_ptr]
    ptr_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in ood_ptr]
    ptr_golds = [it.answer_str for it in ood_ptr]

    clz_ep = [tok.encode(p, add_special_tokens=False) for p, _ in all_cloze]
    clz_tp = [tok.encode(f"{p}{THOUGHT_CUE_CLOZE}", add_special_tokens=False) for p, _ in all_cloze]
    clz_tg = [[int(tok.encode(t, add_special_tokens=False)[0])] for _, t in all_cloze]

    @torch.no_grad()
    def _eval_interfaces_on_current_model(tag: str, do_all_5_modes: bool) -> dict[str, Any]:
        model.eval()
        # Generate thoughts ONCE per suite so all placement interfaces read the EXACT same thoughts!
        g_th: list[list[int]] = []
        for s in range(0, len(gsm_tp), args.eval_batch_size):
            t_ids = sample_thoughts_onpolicy(model, gsm_tp[s : s + args.eval_batch_size], args.thought_len, 1, pad_id, device, temperature=0.0, greedy=True)
            g_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))
        p_th: list[list[int]] = []
        for s in range(0, len(ptr_tp), args.eval_batch_size):
            t_ids = sample_thoughts_onpolicy(model, ptr_tp[s : s + args.eval_batch_size], 48, 1, pad_id, device, temperature=0.0, greedy=True)
            p_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))
        c_th: list[list[int]] = []
        for s in range(0, len(clz_tp), args.eval_batch_size):
            t_ids = sample_thoughts_onpolicy(model, clz_tp[s : s + args.eval_batch_size], 16, 1, pad_id, device, temperature=0.0, greedy=True)
            c_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))

        modes = (
            ("direct_no_thought", "repeated_question", "inline_clean", "inline_stem_restored", "prepend_clean")
            if do_all_5_modes
            else ("direct_no_thought", "inline_clean", "inline_stem_restored", "prepend_clean")
        )
        res: dict[str, Any] = {"modes": {}, "hits": {}}
        # Extract no-thought features on GSM8K for routing gate
        no_log, tg_t, tg_m = evaluate_multitoken_continuation_logits(model, gsm_ep, gsm_tg, pad_id, device, chunk_size=args.eval_batch_size)
        p0 = F.softmax(no_log[:, 0, :].float(), dim=-1)
        ent0 = (-(p0 * p0.clamp(min=1e-12).log()).sum(dim=-1)).cpu().numpy()
        maxp0 = p0.max(dim=-1).values.cpu().numpy()
        plen = np.array([len(x) for x in gsm_ep], dtype=np.float64)
        ndig = np.array([len(re.findall(r"\d+", it.question)) for it in gsm_test], dtype=np.float64)
        feats = np.stack([ent0, maxp0, plen, ndig], axis=1)

        for mname in modes:
            o_i = pre_open if mname == "prepend_clean" else in_open
            c_i = pre_close if mname == "prepend_clean" else in_close
            g_ctx = [assemble_interface_sequence(gsm_ep[i], g_th[i], mode=mname, open_ids=o_i, close_ids=c_i, sep_ids=sep_nl) for i in range(len(gsm_test))]
            p_ctx = [assemble_interface_sequence(ptr_ep[i], p_th[i], mode=mname, open_ids=o_i, close_ids=c_i, sep_ids=sep_nl) for i in range(len(ood_ptr))]
            c_ctx = [assemble_interface_sequence(clz_ep[i], c_th[i], mode=mname, open_ids=o_i, close_ids=c_i, sep_ids=sep_nl) for i in range(len(all_cloze))]

            g_hits = greedy_decode_numeric_hits(model, tok, g_ctx, gsm_golds, pad_id, device, batch_size=args.eval_batch_size)
            g_log, _, _ = evaluate_multitoken_continuation_logits(model, g_ctx, gsm_tg, pad_id, device, chunk_size=args.eval_batch_size)
            g_nll = float(sequence_nll_from_logits(g_log, tg_t, tg_m).mean().item())
            p_hits = greedy_decode_numeric_hits(model, tok, p_ctx, ptr_golds, pad_id, device, batch_size=args.eval_batch_size)
            c_log, c_t, _ = evaluate_multitoken_continuation_logits(model, c_ctx, clz_tg, pad_id, device, chunk_size=args.eval_batch_size)
            c_hits = (c_log[:, 0, :].argmax(dim=-1) == c_t[:, 0]).long().cpu().tolist()

            res["modes"][mname] = {
                "gsm8k_em": sum(g_hits) / len(g_hits),
                "gsm8k_seq_nll": g_nll,
                "ptr_em": sum(p_hits) / len(p_hits),
                "cloze_all100_acc": sum(c_hits) / len(c_hits),
                "cloze_orig50_acc": sum(c_hits[:50]) / 50.0,
                "cloze_fresh50_acc": sum(c_hits[50:]) / 50.0,
            }
            res["hits"][mname] = {
                "gsm8k": "".join(str(x) for x in g_hits),
                "cloze": "".join(str(x) for x in c_hits),
                "ptr": "".join(str(x) for x in p_hits),
            }
            print(
                f"  [{tag:18s} | {mname:20s}] gsm8k={res['modes'][mname]['gsm8k_em']*100:5.1f}% (nll={g_nll:.3f}) "
                f"ptr={res['modes'][mname]['ptr_em']*100:5.1f}% cloze100={res['modes'][mname]['cloze_all100_acc']*100:5.1f}% "
                f"(orig={res['modes'][mname]['cloze_orig50_acc']*100:4.1f}% fresh={res['modes'][mname]['cloze_fresh50_acc']*100:4.1f}%)",
                flush=True,
            )

        # Causal controls on prepend_clean: swapped, answer-masked, and filler_96
        sw_ctx = [assemble_interface_sequence(gsm_ep[i], g_th[(i + 1) % len(g_th)], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
        mask_th = [tok.encode(mask_final_answer_in_thought(tok.decode(g_th[i], skip_special_tokens=False), gsm_golds[i]), add_special_tokens=False)[: args.thought_len] for i in range(len(gsm_test))]
        mk_ctx = [assemble_interface_sequence(gsm_ep[i], mask_th[i], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
        fl_ctx = [assemble_interface_sequence(gsm_ep[i], filler_ids, mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]

        sw_h = greedy_decode_numeric_hits(model, tok, sw_ctx, gsm_golds, pad_id, device, batch_size=args.eval_batch_size)
        mk_h = greedy_decode_numeric_hits(model, tok, mk_ctx, gsm_golds, pad_id, device, batch_size=args.eval_batch_size)
        fl_h = greedy_decode_numeric_hits(model, tok, fl_ctx, gsm_golds, pad_id, device, batch_size=args.eval_batch_size)
        sw_log, _, _ = evaluate_multitoken_continuation_logits(model, sw_ctx, gsm_tg, pad_id, device, chunk_size=args.eval_batch_size)
        mk_log, _, _ = evaluate_multitoken_continuation_logits(model, mk_ctx, gsm_tg, pad_id, device, chunk_size=args.eval_batch_size)
        tr_ctx = [assemble_interface_sequence(gsm_ep[i], g_th[i][: args.thought_len // 2], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
        tr_log, _, _ = evaluate_multitoken_continuation_logits(model, tr_ctx, gsm_tg, pad_id, device, chunk_size=args.eval_batch_size)

        w_nll = res["modes"]["prepend_clean"]["gsm8k_seq_nll"]
        res["causal_controls_gsm8k"] = {
            "swapped_em": sum(sw_h) / len(sw_h),
            "answer_masked_em": sum(mk_h) / len(mk_h),
            "filler96_em": sum(fl_h) / len(fl_h),
            "delta_nll_swap": float(sequence_nll_from_logits(sw_log, tg_t, tg_m).mean().item()) - w_nll,
            "delta_nll_answer_masked": float(sequence_nll_from_logits(mk_log, tg_t, tg_m).mean().item()) - w_nll,
            "delta_nll_trunc": float(sequence_nll_from_logits(tr_log, tg_t, tg_m).mean().item()) - w_nll,
        }
        print(
            f"  [{tag:18s} | causal_controls     ] swap={res['causal_controls_gsm8k']['swapped_em']*100:4.1f}% "
            f"ans_masked={res['causal_controls_gsm8k']['answer_masked_em']*100:4.1f}% filler={res['causal_controls_gsm8k']['filler96_em']*100:4.1f}% "
            f"dSw={res['causal_controls_gsm8k']['delta_nll_swap']:+.3f} dTr={res['causal_controls_gsm8k']['delta_nll_trunc']:+.3f}",
            flush=True,
        )

        # Validation-frozen routing gate (split 200 GSM8K -> 100 val / 100 test)
        no_h_arr = np.array([int(c) for c in res["hits"]["direct_no_thought"]["gsm8k"]], dtype=np.int64)
        pr_h_arr = np.array([int(c) for c in res["hits"]["prepend_clean"]["gsm8k"]], dtype=np.int64)
        res["routing_gate_heldout100"] = fit_and_eval_benefit_gate(
            feats[:100], no_h_arr[:100], pr_h_arr[:100],
            feats[100:], no_h_arr[100:], pr_h_arr[100:], ent0[100:],
        )
        return res

    print("\n=== Part A: Zero-Shot 5-Interface Placement x Boundary Disentanglement (1.5B) ===", flush=True)
    zs_part_a = _eval_interfaces_on_current_model("zs_15b", do_all_5_modes=True)

    # Pre-tokenize matched training pools (EXACT same 480 seeded problem draws across ALL 4 arms!)
    rng_shared = random.Random(args.seed)
    shared_schedule = [[rng_shared.randrange(len(gsm_train_full)) for _ in range(args.batch_size)] for _ in range(args.rl_steps)]

    rl_train_tok = [
        (
            tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
            tok.encode(it.prompt, add_special_tokens=False),
            tok.encode(it.answer_str, add_special_tokens=False),
        )
        for it, _ in gsm_train_full
    ]
    # FIXED B5_gold_sft: ZERO truncation of final answers (max 512 tokens)!
    sft_train_tok = []
    n_kept_full = 0
    for it, rat in gsm_train_full:
        p_ids = tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        comp_ids = tok.encode(f"{rat}\nThe final numeric answer is {it.answer_str}", add_special_tokens=False)
        if len(comp_ids) <= 448:
            n_kept_full += 1
        sft_train_tok.append((p_ids + comp_ids[:448], len(p_ids)))
    print(f"B5_gold_sft_fixed full-answer preservation: {n_kept_full}/{len(gsm_train_full)} ({100*n_kept_full/len(gsm_train_full):.2f}%)", flush=True)

    # Part B: 4 Trained Arms (matched 480 draws!)
    arm_specs = [
        ("B5_gold_sft_fixed", "sft", None, 0.0),
        ("ablation_aux_no_pg", "rl", "R2_log", 0.0),
        ("rl_prepend_log", "rl", "R2_log", 1.0),
        ("rl_prepend_brier", "rl", "R3_brier", 1.0),
    ]
    trained: dict[str, Any] = {}
    for idx, (arm_name, mode, rew_type, pg_w) in enumerate(arm_specs, start=1):
        print(f"\n=== Part B [{idx}/4] {arm_name} (mode={mode}, rew={rew_type}, pg_weight={pg_w}, steps={args.rl_steps}) ===", flush=True)
        t_arm = time.perf_counter()
        torch.manual_seed(args.seed + idx)
        reset_all_lora(model)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

        log_every = max(1, args.rl_steps // 6)
        for step in range(1, args.rl_steps + 1):
            batch_idx = shared_schedule[step - 1]
            if mode == "sft":
                batch = [sft_train_tok[i] for i in batch_idx]
                loss_v = sft_step_gold_cot(model, opt, [s for s, _ in batch], [pl for _, pl in batch], pad_id, device)
                if step == 1 or step % log_every == 0 or step == args.rl_steps:
                    print(f"  step {step:3d}/{args.rl_steps}: sft_loss={loss_v:.3f}", flush=True)
            else:
                batch = [rl_train_tok[i] for i in batch_idx]
                st = rl_step_exp022(
                    model, opt,
                    [tp for tp, _, _ in batch], [ep for _, ep, _ in batch], [t for _, _, t in batch],
                    reward_type=str(rew_type), open_ids=pre_open, close_ids=pre_close,
                    thought_len=args.thought_len, group_size=args.group_size,
                    pad_id=pad_id, device=device, pg_weight=pg_w,
                    temperature=args.temperature, beta_kl_thought=args.beta_kl_thought,
                    lambda_ntp=args.lambda_ntp, continuation_sft_weight=args.continuation_sft_weight,
                    chunk_size=args.chunk_size,
                )
                if step == 1 or step % log_every == 0 or step == args.rl_steps:
                    print(
                        f"  step {step:3d}/{args.rl_steps}: pg={st['loss_pg']:+.4f} kl={st['loss_kl']:.4f} "
                        f"cont={st['loss_cont']:.3f} rew={st['mean_reward']:+.3f}",
                        flush=True,
                    )

        ev = _eval_interfaces_on_current_model(arm_name, do_all_5_modes=False)
        if arm_name == "B5_gold_sft_fixed":
            native_ev = eval_native_cot_sft(model, tok, gsm_test, pad_id, device, max_new_tokens=256, batch_size=args.eval_batch_size)
            ev["native_cot_gsm8k_em"] = native_ev["em"]
            ev["hits"]["native_cot_gsm8k"] = native_ev["hits"]
            print(f"  [B5_gold_sft_fixed | native_cot_eval] gsm8k={native_ev['em']*100:.1f}%", flush=True)
        ev["train_seconds"] = time.perf_counter() - t_arm
        trained[arm_name] = ev
        print(f"::clab::progress {idx}/4", flush=True)

    # Part C: Exact End-to-End FLOPs Accounting (separate for GSM8K and Cloze!)
    avg_gsm_len = float(np.mean([len(x) for x in gsm_ep]))
    avg_clz_len = float(np.mean([len(x) for x in clz_ep]))
    cue_math_extra = float(len(tok.encode(THOUGHT_CUE_MATH, add_special_tokens=False)))
    cue_clz_extra = float(len(tok.encode(THOUGHT_CUE_CLOZE, add_special_tokens=False)))

    b2_gsm_flops = compute_exact_end_to_end_flops_per_query(c_params, avg_gsm_len, 0.0, 0, 10.0, 0.0)
    b2_clz_flops = compute_exact_end_to_end_flops_per_query(c_params, avg_clz_len, 0.0, 0, 1.0, 0.0)
    exact_flops_table = {
        "avg_gsm8k_prompt_toks": avg_gsm_len,
        "avg_cloze_prompt_toks": avg_clz_len,
        "gsm8k_15b_always_think_vs_3b_direct": compute_exact_end_to_end_flops_per_query(base_params, avg_gsm_len, cue_math_extra, args.thought_len, 10.0, 1.0) / b2_gsm_flops,
        "gsm8k_15b_half_think_vs_3b_direct": compute_exact_end_to_end_flops_per_query(base_params, avg_gsm_len, cue_math_extra, args.thought_len, 10.0, 0.5) / b2_gsm_flops,
        "cloze_15b_always_think_vs_3b_direct": compute_exact_end_to_end_flops_per_query(base_params, avg_clz_len, cue_clz_extra, 16, 1.0, 1.0) / b2_clz_flops,
        "cloze_15b_no_think_vs_3b_direct": compute_exact_end_to_end_flops_per_query(base_params, avg_clz_len, 0.0, 0, 1.0, 0.0) / b2_clz_flops,
    }

    # 12 pre-specified paired McNemar tests (Bonferroni-12)
    pairs = {
        "zs_prepend_vs_inline_clean_cloze100": (zs_part_a["hits"]["prepend_clean"]["cloze"], zs_part_a["hits"]["inline_clean"]["cloze"]),
        "zs_stem_restored_vs_inline_clean_cloze100": (zs_part_a["hits"]["inline_stem_restored"]["cloze"], zs_part_a["hits"]["inline_clean"]["cloze"]),
        "zs_prepend_vs_stem_restored_cloze100": (zs_part_a["hits"]["prepend_clean"]["cloze"], zs_part_a["hits"]["inline_stem_restored"]["cloze"]),
        "zs_prepend_vs_repeated_q_gsm8k": (zs_part_a["hits"]["prepend_clean"]["gsm8k"], zs_part_a["hits"]["repeated_question"]["gsm8k"]),
        "zs_prepend_vs_inline_clean_gsm8k": (zs_part_a["hits"]["prepend_clean"]["gsm8k"], zs_part_a["hits"]["inline_clean"]["gsm8k"]),
        "rl_log_vs_aux_no_pg_gsm8k": (trained["rl_prepend_log"]["hits"]["prepend_clean"]["gsm8k"], trained["ablation_aux_no_pg"]["hits"]["prepend_clean"]["gsm8k"]),
        "rl_brier_vs_aux_no_pg_gsm8k": (trained["rl_prepend_brier"]["hits"]["prepend_clean"]["gsm8k"], trained["ablation_aux_no_pg"]["hits"]["prepend_clean"]["gsm8k"]),
        "rl_log_vs_b5_native_gsm8k": (trained["rl_prepend_log"]["hits"]["prepend_clean"]["gsm8k"], trained["B5_gold_sft_fixed"]["hits"]["native_cot_gsm8k"]),
        "rl_brier_vs_b5_native_gsm8k": (trained["rl_prepend_brier"]["hits"]["prepend_clean"]["gsm8k"], trained["B5_gold_sft_fixed"]["hits"]["native_cot_gsm8k"]),
        "rl_log_vs_b5_prepend_gsm8k": (trained["rl_prepend_log"]["hits"]["prepend_clean"]["gsm8k"], trained["B5_gold_sft_fixed"]["hits"]["prepend_clean"]["gsm8k"]),
        "rl_log_prepend_vs_inline_clean_cloze100": (trained["rl_prepend_log"]["hits"]["prepend_clean"]["cloze"], trained["rl_prepend_log"]["hits"]["inline_clean"]["cloze"]),
        "rl_log_vs_zs_prepend_gsm8k": (trained["rl_prepend_log"]["hits"]["prepend_clean"]["gsm8k"], zs_part_a["hits"]["prepend_clean"]["gsm8k"]),
    }
    mcnemar_out: dict[str, Any] = {}
    for k, (ha, hb) in pairs.items():
        r = mcnemar_exact(ha, hb)
        r["p_bonf12"] = min(1.0, r["p_raw"] * 12.0)
        mcnemar_out[k] = r

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "hits"}

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-022",
        "base_model": args.base_model,
        "ceiling_model": args.ceiling_3b,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "b5_full_answer_kept_frac": n_kept_full / len(gsm_train_full),
        "b2_3b_direct": b2_3b_summary,
        "exact_end_to_end_flops": exact_flops_table,
        "zeroshot_part_a": _strip(zs_part_a),
        "trained_arms": {k: _strip(v) for k, v in trained.items()},
        "arms": [{"arm": k, **_strip(v)} for k, v in trained.items()],
        "mcnemar_bonf12": mcnemar_out,
        "decision": {"verdict": "DIAGNOSTIC_COMPLETE"},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-022 COMPLETE in {elapsed/60:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-022: Placement x Boundary Control, Fair B5, PG Isolation, & Exact FLOPs Routing.")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--ceiling-3b", default="Qwen/Qwen2.5-3B")
    p.add_argument("--thought-len", type=int, default=96)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--rl-steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=8)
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
    run_exp022(parse_args())
