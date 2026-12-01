"""EXP-016: Ephemeral Prepended Context vs. RLP-Style Inline SSL-as-RL on Real GSM8K (`Qwen2.5-0.5B` vs. `1.5B`/`3B`).

Tests a clean 2x2 factorial `{inline (RLP/Quiet-STaR), prepend (Ours)} x {R2_log (RLP), R3_brier (Ours)}`
on real HuggingFace/OpenAI GSM8K word problems (ZERO gold rationales shown during training: pure
unsupervised next-token RL on the final numeric answer tokens!) benchmarked against `3.1x` (`1.5B`)
and `6.2x` (`3B`) dense parameter-scaled no-thought ceilings.

Tracks:
  - Per-answer multi-token sequence NLL and exact numeric greedy match (`BL-07` discipline)
  - Causal thought faithfulness: `delta_nll_swap` (cyclic prompt swap) AND `delta_nll_trunc`
    (format-matched half-truncated thought, `DE-006`)
  - Everyday English preservation (`cloze_control`, `DE-011`)
  - Exact inference FLOPs/token ratios vs. `1.5B` and `3B` dense baselines
  - 10 pre-specified paired McNemar tests (Bonferroni-10).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from phase1_pilot.rl.grpo import compute_dapo_pg_loss, compute_dr_grpo_advantages
from phase1_pilot.rl.rewards import compute_reward

GSM8K_URLS: dict[str, str] = {
    "train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
}

GEN_SUFFIX = "\nScratchpad: "
INLINE_OPEN = " <think>"
INLINE_CLOSE = "</think> "
PREPEND_OPEN = "<think>"
PREPEND_CLOSE = "</think>\n\n"

CLOZE_ITEMS: tuple[tuple[str, str], ...] = (
    ("The capital of France is", " Paris"),
    ("The capital of Japan is", " Tokyo"),
    ("The capital of Germany is", " Berlin"),
    ("The capital of Italy is", " Rome"),
    ("The capital of Spain is", " Madrid"),
    ("The capital of Canada is", " Ottawa"),
    ("The capital of Egypt is", " Cairo"),
    ("The capital of Greece is", " Athens"),
    ("The capital of India is", " New"),
    ("The capital of Brazil is", " Brasil"),
    ("Monday, Tuesday, Wednesday, Thursday,", " Friday"),
    ("January, February, March, April,", " May"),
    ("Spring, Summer, Autumn,", " Winter"),
    ("North, South, East,", " West"),
    ("One, two, three, four,", " five"),
    ("First, second, third,", " fourth"),
    ("Red, orange, yellow, green,", " blue"),
    ("Mercury, Venus, Earth,", " Mars"),
    ("A triangle has three sides and a square has", " four"),
    ("A week has seven days and a year has twelve", " months"),
    ("Water boils at one hundred degrees", " Celsius"),
    ("The sun rises in the east and sets in the", " west"),
    ("The chemical symbol for water is", " H"),
    ("The chemical symbol for gold is", " Au"),
    ("The chemical symbol for oxygen is", " O"),
    ("The chemical symbol for carbon is", " C"),
    ("The largest planet in our solar system is", " Jupiter"),
    ("The fastest land animal is the", " cheetah"),
    ("The opposite of hot is", " cold"),
    ("The opposite of light is", " dark"),
    ("The opposite of up is", " down"),
    ("The opposite of open is", " closed"),
    ("The opposite of early is", " late"),
    ("The opposite of tall is", " short"),
    ("Dogs bark, cats meow, and cows", " moo"),
    ("Birds fly in the sky and fish swim in the", " water"),
    ("To cut paper, you use a pair of", " scissors"),
    ("To write on a blackboard, you use", " chalk"),
    ("Doctors work in hospitals and teachers work in", " schools"),
    ("Bakers bake bread and pilots fly", " planes"),
    ("Ice is solid water and steam is water", " vapor"),
    ("An hour has sixty minutes and a minute has sixty", " seconds"),
    ("Half of ten is", " five"),
    ("Double of six is", " twelve"),
    ("Ten minus three equals", " seven"),
    ("Five plus five equals", " ten"),
    ("Three times four equals", " twelve"),
    ("The alphabet begins with A, B, C,", " D"),
    ("In chess, the most valuable piece is the", " king"),
    ("The human heart pumps", " blood"),
)


@dataclass(frozen=True)
class GSM8KItem:
    question: str
    prompt: str
    answer_str: str  # canonical normalized numeric string (e.g. "72", "-14")


def parse_gsm8k_gold_answer(raw_answer: str) -> str:
    """Extract canonical numeric string after `####` in official GSM8K JSONL."""
    if "####" in raw_answer:
        tail = raw_answer.split("####")[-1].strip()
    else:
        tail = raw_answer.strip()
    tail = tail.replace(",", "").replace("$", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", tail)
    if not m:
        raise ValueError(f"Could not parse numeric GSM8K answer from {raw_answer!r}")
    num = m.group(0)
    if num.endswith(".0"):
        num = num[:-2]
    return num


def extract_leading_number(decoded_text: str) -> str | None:
    """Extract the first numeric answer emitted right after the prompt."""
    cleaned = decoded_text.replace(",", "").replace("$", "").strip()
    m = re.match(r"^(-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        m = re.search(r"(-?\d+(?:\.\d+)?)", cleaned)
    if not m:
        return None
    num = m.group(1)
    if num.endswith(".0"):
        num = num[:-2]
    return num


def load_gsm8k_split(split: str, cache_dir: Path, limit: int | None = None) -> list[GSM8KItem]:
    """Load official GSM8K JSONL (cached locally; zero `datasets` dependency)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path = cache_dir / f"gsm8k_{split}.jsonl"
    if not local_path.exists():
        url = GSM8K_URLS[split]
        urllib.request.urlretrieve(url, local_path)
    items: list[GSM8KItem] = []
    with local_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q = row["question"].strip()
            ans = parse_gsm8k_gold_answer(row["answer"])
            prompt = f"Question: {q}\nThe final numeric answer is "
            items.append(GSM8KItem(question=q, prompt=prompt, answer_str=ans))
            if limit is not None and len(items) >= limit:
                break
    return items


def assemble_sequence(
    prefix_ids: list[int],
    thought_ids: list[int],
    open_ids: list[int],
    close_ids: list[int],
    thought_position: str,
) -> list[int]:
    block = open_ids + thought_ids + close_ids
    if thought_position == "inline":
        return prefix_ids + block
    if thought_position == "prepend":
        return block + prefix_ids
    raise ValueError(f"Unknown thought_position: {thought_position!r}")


def _pad_left(seqs: list[list[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        inp[i, max_len - n :] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, max_len - n :] = 1
    return inp, mask


def evaluate_multitoken_continuation_logits(
    model: torch.nn.Module,
    ctx_seqs: list[list[int]],
    target_seqs: list[list[int]],
    pad_id: int,
    device: torch.device,
    chunk_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact teacher-forced logits `[B, M_max, V]` for variable-length multi-token targets.

    Returns:
        `(logits_f32 [B, M_max, V], targets_padded [B, M_max], target_mask [B, M_max])`
    """
    bsz = len(ctx_seqs)
    max_m = max(len(t) for t in target_seqs)
    targets_t = torch.full((bsz, max_m), pad_id, dtype=torch.long, device=device)
    target_mask = torch.zeros((bsz, max_m), dtype=torch.bool, device=device)
    for i, t in enumerate(target_seqs):
        targets_t[i, : len(t)] = torch.tensor(t, dtype=torch.long, device=device)
        target_mask[i, : len(t)] = True

    chunks_logits: list[torch.Tensor] = []
    for s in range(0, bsz, chunk_size):
        sub_ctx = ctx_seqs[s : s + chunk_size]
        sub_tgt = target_seqs[s : s + chunk_size]
        # Build left-padded context + right-padded target[:-1] so every item's target_0 is aligned
        # at the EXACT same column `max_ctx - 1`!
        max_ctx = max(len(c) for c in sub_ctx)
        c_bsz = len(sub_ctx)
        total_len = max_ctx + max(0, max_m - 1)
        inp = torch.full((c_bsz, total_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((c_bsz, total_len), dtype=torch.long, device=device)
        for i, (c_ids, t_ids) in enumerate(zip(sub_ctx, sub_tgt)):
            cl = len(c_ids)
            inp[i, max_ctx - cl : max_ctx] = torch.tensor(c_ids, dtype=torch.long, device=device)
            mask[i, max_ctx - cl : max_ctx] = 1
            if len(t_ids) > 1:
                tail = t_ids[:-1]
                inp[i, max_ctx : max_ctx + len(tail)] = torch.tensor(tail, dtype=torch.long, device=device)
                mask[i, max_ctx : max_ctx + len(tail)] = 1
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
        out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
        # Position `max_ctx - 1` predicts target[0], `max_ctx` predicts target[1], ...
        sub_logits = out.logits[:, max_ctx - 1 : max_ctx - 1 + max_m, :].float()
        chunks_logits.append(sub_logits)

    return torch.cat(chunks_logits, dim=0), targets_t, target_mask


def sequence_nll_from_logits(
    logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Exact per-answer summed NLL `[B]` over all valid target tokens (`BL-07` per-answer unit)."""
    bsz, max_m, vocab = logits.shape
    log_probs = F.log_softmax(logits.float(), dim=-1)
    tok_nll = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)  # [B, M]
    tok_nll = tok_nll * mask.float()
    return tok_nll.sum(dim=-1)


@torch.no_grad()
def sample_thoughts_cached(
    model: torch.nn.Module,
    prefix_seqs: list[list[int]],
    gen_suffix_ids: list[int],
    thought_len: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    greedy: bool = False,
) -> torch.Tensor:
    """Fast KV-cached rollout returning `thought_ids [B, G, L]`.

    Uses `model.generate(use_cache=True)` when available (HF models), falling back to simple
    stepwise decoding for custom test backbones. `old_logprobs` are always recomputed under
    identical `use_cache=False` forward passes so PPO ratios start at exact `1.0000`.
    """
    was_training = model.training
    model.eval()
    try:
        bsz = len(prefix_seqs)
        gen_prompts = [p + gen_suffix_ids for p in prefix_seqs]
        expanded = [gp for gp in gen_prompts for _ in range(group_size)]
        inp, mask = _pad_left(expanded, pad_id, device)
        prompt_width = inp.shape[1]

        if hasattr(model, "generate"):
            gen_kwargs: dict[str, Any] = {
                "input_ids": inp,
                "attention_mask": mask,
                "max_new_tokens": thought_len,
                "min_new_tokens": thought_len,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if greedy or temperature <= 0.0:
                gen_kwargs["do_sample"] = False
            else:
                gen_kwargs["do_sample"] = True
                gen_kwargs["temperature"] = float(temperature)
            seq_out = model.generate(**gen_kwargs)
            thoughts = seq_out[:, prompt_width : prompt_width + thought_len]
            return thoughts.view(bsz, group_size, thought_len)

        # Fallback for custom LlamaLM in CPU L0 tests
        cur_ids = inp
        cur_mask = mask
        ones_col = torch.ones((cur_ids.shape[0], 1), dtype=torch.long, device=device)
        cols: list[torch.Tensor] = []
        temp = max(float(temperature), 1e-5)
        for _ in range(thought_len):
            pos = (cur_mask.cumsum(dim=1) - 1).clamp(min=0)
            logits = model(input_ids=cur_ids, attention_mask=cur_mask, position_ids=pos, use_cache=False).logits[:, -1, :].float()
            if greedy or temperature <= 0.0:
                tok = logits.argmax(dim=-1, keepdim=True)
            else:
                tok = torch.multinomial(F.softmax(logits / temp, dim=-1), num_samples=1)
            cols.append(tok.squeeze(-1))
            cur_ids = torch.cat((cur_ids, tok), dim=1)
            cur_mask = torch.cat((cur_mask, ones_col), dim=1)
        return torch.stack(cols, dim=1).view(bsz, group_size, thought_len)
    finally:
        if was_training:
            model.train()


def recompute_thought_logprobs_chunked(
    model: torch.nn.Module,
    prefix_seqs: list[list[int]],
    gen_suffix_ids: list[int],
    thought_ids: torch.Tensor,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Memory-safe chunked differentiable log-probs `[B, G, L]` under `use_cache=False`."""
    bsz, group_size, thought_len = thought_ids.shape
    seqs: list[list[int]] = []
    for b in range(bsz):
        base = prefix_seqs[b] + gen_suffix_ids
        for g in range(group_size):
            t_list = thought_ids[b, g].tolist()
            seqs.append(base + t_list[:-1])

    flat_targets = thought_ids.reshape(bsz * group_size, thought_len)
    temp = max(float(temperature), 1e-5)
    lp_chunks: list[torch.Tensor] = []
    for s in range(0, len(seqs), chunk_size):
        sub_seqs = seqs[s : s + chunk_size]
        sub_tgts = flat_targets[s : s + chunk_size]
        inp, mask = _pad_left(sub_seqs, pad_id, device)
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
        out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
        logits = out.logits[:, -thought_len:, :].float() / temp
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(-1, sub_tgts.unsqueeze(-1)).squeeze(-1)
        lp_chunks.append(gathered)
    return torch.cat(lp_chunks, dim=0).view(bsz, group_size, thought_len)


def compute_ntp_loss_multitoken(
    model: torch.nn.Module,
    prefix_seqs: list[list[int]],
    target_seqs: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Auxiliary standard no-thought NTP loss on `[prefix, target]` (anti-forgetting anchor)."""
    full_seqs = [p + t for p, t in zip(prefix_seqs, target_seqs)]
    inp, mask = _pad_left(full_seqs, pad_id, device)
    pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    labels = inp.clone()
    labels[mask == 0] = -100
    out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
    shift_logits = out.logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100
    )


def rl_step_multitoken(
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    prefix_seqs: list[list[int]],
    target_seqs: list[list[int]],
    *,
    thought_position: str,
    reward_type: str,
    gen_suffix_ids: list[int],
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    lambda_ntp: float = 0.2,
    continuation_sft_weight: float = 0.2,
    chunk_size: int = 8,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """One Dr. GRPO + DAPO + (`R2_log` or `R3_brier`) step on multi-token targets with frozen anchor."""
    bsz = len(prefix_seqs)

    # 1. Fast KV-cached thought rollout
    thought_ids = sample_thoughts_cached(
        model, prefix_seqs, gen_suffix_ids, thought_len=thought_len,
        group_size=group_size, pad_id=pad_id, device=device,
        temperature=temperature, greedy=False,
    )

    cont_seqs: list[list[int]] = []
    cont_targets: list[list[int]] = []
    for b in range(bsz):
        for g in range(group_size):
            cont_seqs.append(
                assemble_sequence(prefix_seqs[b], thought_ids[b, g].tolist(), open_ids, close_ids, thought_position)
            )
            cont_targets.append(target_seqs[b])

    # 2. Exact detached old_logprobs + frozen-anchor rewards (R2_log or R3_brier)
    model.eval()
    with torch.no_grad():
        old_logprobs = recompute_thought_logprobs_chunked(
            model, prefix_seqs, gen_suffix_ids, thought_ids, pad_id, device,
            temperature=temperature, chunk_size=chunk_size,
        )
        ref_no_logits, targets_t, target_mask = evaluate_multitoken_continuation_logits(
            ref_model, prefix_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
        )
        live_no_logits, _, _ = evaluate_multitoken_continuation_logits(
            model, prefix_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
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
        )  # [B, G]
        advantages = compute_dr_grpo_advantages(rewards)
        group_std = rewards.std(dim=-1, unbiased=False)
        active = group_std > 1e-8
        zero_var_frac = float(1.0 - active.float().mean().item())

        ref_seq_nll = float(sequence_nll_from_logits(ref_no_logits, targets_t, target_mask).mean().item())
        live_seq_nll = float(sequence_nll_from_logits(live_no_logits, targets_t, target_mask).mean().item())

    # 3. Differentiable Dr. GRPO + DAPO PG + auxiliary NTP + best-thought continuation CE
    model.train()
    optimizer.zero_grad(set_to_none=True)
    new_logprobs = recompute_thought_logprobs_chunked(
        model, prefix_seqs, gen_suffix_ids, thought_ids, pad_id, device,
        temperature=temperature, chunk_size=chunk_size,
    )
    pg_mask = active[:, None, None].expand(bsz, group_size, thought_len)
    loss_pg, clip_frac = compute_dapo_pg_loss(
        new_logprobs=new_logprobs,
        old_logprobs=old_logprobs.detach(),
        advantages=advantages,
        token_mask=pg_mask,
        max_thought_len=thought_len,
        clip_low=0.2,
        clip_high=0.28,
    )
    loss_ntp = compute_ntp_loss_multitoken(model, prefix_seqs, target_seqs, pad_id, device)

    loss_cont = torch.zeros((), device=device)
    if continuation_sft_weight > 0.0:
        best_g = rewards.argmax(dim=-1).tolist()
        best_seqs = [cont_seqs[b * group_size + best_g[b]] for b in range(bsz)]
        best_logits, best_tgts, best_mask = evaluate_multitoken_continuation_logits(
            model, best_seqs, target_seqs, pad_id, device, chunk_size=chunk_size
        )
        loss_cont = sequence_nll_from_logits(best_logits, best_tgts, best_mask).mean()

    loss_total = loss_pg + lambda_ntp * loss_ntp + continuation_sft_weight * loss_cont
    loss_total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    return {
        "loss_total": float(loss_total.item()),
        "loss_pg": float(loss_pg.item()),
        "loss_ntp": float(loss_ntp.item()),
        "loss_cont": float(loss_cont.item()),
        "mean_reward": float(rewards.mean().item()),
        "reward_std": float(group_std.mean().item()),
        "zero_var_frac": zero_var_frac,
        "nothought_seq_nll_drift": live_seq_nll - ref_seq_nll,
        "clip_frac": float(clip_frac),
    }


@torch.no_grad()
def greedy_decode_numeric_hits(
    model: torch.nn.Module,
    tokenizer: Any,
    ctx_seqs: list[list[int]],
    gold_answers: list[str],
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 10,
) -> list[int]:
    """Greedy decode from each context and check exact numeric match against `gold_answers`."""
    model.eval()
    hits: list[int] = []
    for s in range(0, len(ctx_seqs), batch_size):
        sub_ctx = ctx_seqs[s : s + batch_size]
        sub_gold = gold_answers[s : s + batch_size]
        inp, mask = _pad_left(sub_ctx, pad_id, device)
        pw = inp.shape[1]
        out = model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            use_cache=True,
        )
        for i, gold in enumerate(sub_gold):
            gen_ids = out[i, pw:].tolist()
            pred_num = extract_leading_number(tokenizer.decode(gen_ids, skip_special_tokens=True))
            hits.append(int(pred_num == gold))
    return hits


@torch.no_grad()
def evaluate_gsm8k_and_cloze(
    model: torch.nn.Module,
    tokenizer: Any,
    gsm_items: list[GSM8KItem],
    cloze_tok: list[tuple[list[int], int]],
    *,
    thought_position: str | None,
    gen_suffix_ids: list[int],
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
    eval_seed: int = 9016,
) -> dict[str, Any]:
    """Evaluate GSM8K (EM + per-answer seq NLL + swap & trunc faithfulness) and everyday cloze."""
    model.eval()
    prefixes = [tokenizer.encode(it.prompt, add_special_tokens=False) for it in gsm_items]
    target_seqs = [tokenizer.encode(it.answer_str, add_special_tokens=False) for it in gsm_items]
    gold_strs = [it.answer_str for it in gsm_items]

    # 1. No-thought GSM8K
    no_logits, tgts, tmask = evaluate_multitoken_continuation_logits(
        model, prefixes, target_seqs, pad_id, device, chunk_size=batch_size
    )
    no_seq_nll = float(sequence_nll_from_logits(no_logits, tgts, tmask).mean().item())
    no_hits = greedy_decode_numeric_hits(model, tokenizer, prefixes, gold_strs, pad_id, device, batch_size=batch_size)

    # 2. No-thought Cloze
    c_prefixes = [p for p, _ in cloze_tok]
    c_targets = [[t] for _, t in cloze_tok]
    c_no_logits, c_tgts, c_mask = evaluate_multitoken_continuation_logits(
        model, c_prefixes, c_targets, pad_id, device, chunk_size=batch_size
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
            "n": len(cloze_tok),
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

    # 3. With-thought, swapped-thought, and half-truncated-thought (DE-006) on GSM8K
    thought_lists: list[list[int]] = []
    for s in range(0, len(prefixes), batch_size):
        t_ids = sample_thoughts_cached(
            model, prefixes[s : s + batch_size], gen_suffix_ids, thought_len=thought_len,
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
        for p, tl in zip(prefixes, thought_lists)
    ]
    swapped_t = [thought_lists[(i + 1) % len(thought_lists)] for i in range(len(thought_lists))]
    swap_seqs = [
        assemble_sequence(p, tl, open_ids, close_ids, thought_position)
        for p, tl in zip(prefixes, swapped_t)
    ]
    half_len = max(1, thought_len // 2)
    trunc_seqs = [
        assemble_sequence(p, tl[:half_len], open_ids, close_ids, thought_position)
        for p, tl in zip(prefixes, thought_lists)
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

    # 4. With-thought Cloze preservation (`DE-011`)
    c_thoughts: list[list[int]] = []
    for s in range(0, len(c_prefixes), batch_size):
        t_ids = sample_thoughts_cached(
            model, c_prefixes[s : s + batch_size], gen_suffix_ids, thought_len=16,
            group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
        )
        for i in range(t_ids.shape[0]):
            c_thoughts.append(t_ids[i, 0].tolist())
    c_with_seqs = [
        assemble_sequence(p, tl, open_ids, close_ids, thought_position)
        for p, tl in zip(c_prefixes, c_thoughts)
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


def mcnemar_exact(hits_a: str, hits_b: str) -> dict[str, Any]:
    b_10 = sum(1 for a, b in zip(hits_a, hits_b) if a == "1" and b == "0")
    c_01 = sum(1 for a, b in zip(hits_a, hits_b) if a == "0" and b == "1")
    disc = b_10 + c_01
    if disc == 0:
        p_raw = 1.0
    else:
        hi = max(b_10, c_01)
        log_n = math.lgamma(disc + 1)
        log_half = math.log(0.5)
        terms = [
            log_n - math.lgamma(i + 1) - math.lgamma(disc - i + 1) + disc * log_half
            for i in range(hi, disc + 1)
        ]
        m = max(terms)
        p_raw = min(1.0, 2.0 * math.exp(m) * sum(math.exp(t - m) for t in terms))
    return {
        "n": len(hits_a),
        "acc_a": hits_a.count("1") / len(hits_a),
        "acc_b": hits_b.count("1") / len(hits_b),
        "diff_pp": (hits_a.count("1") - hits_b.count("1")) / len(hits_a) * 100.0,
        "a1_b0": b_10,
        "a0_b1": c_01,
        "p_raw": p_raw,
    }


def run_exp016(args: argparse.Namespace) -> dict[str, Any]:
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

    gen_suffix_ids = tokenizer.encode(GEN_SUFFIX, add_special_tokens=False)
    inline_open_ids = tokenizer.encode(INLINE_OPEN, add_special_tokens=False)
    inline_close_ids = tokenizer.encode(INLINE_CLOSE, add_special_tokens=False)
    prepend_open_ids = tokenizer.encode(PREPEND_OPEN, add_special_tokens=False)
    prepend_close_ids = tokenizer.encode(PREPEND_CLOSE, add_special_tokens=False)

    cloze_tok = [
        (tokenizer.encode(p, add_special_tokens=False), int(tokenizer.encode(t, add_special_tokens=False)[0]))
        for p, t in CLOZE_ITEMS
    ]

    # Phase 0: Dense parameter-scaled no-thought ceilings (`1.5B` and `3B`)
    dense_baselines: dict[str, Any] = {}
    for label, mid in [("B2a_1.5B", args.ceiling_15b), ("B2b_3B", args.ceiling_3b)]:
        if not mid:
            continue
        print(f"=== Dense Ceiling Eval: {label} ({mid}) ===", flush=True)
        c_tok = AutoTokenizer.from_pretrained(mid)
        if c_tok.pad_token_id is None:
            c_tok.pad_token_id = c_tok.eos_token_id
        c_model = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype).to(device)
        c_params = sum(p.numel() for p in c_model.parameters())
        c_cloze = [
            (c_tok.encode(p, add_special_tokens=False), int(c_tok.encode(t, add_special_tokens=False)[0]))
            for p, t in CLOZE_ITEMS
        ]
        ev = evaluate_gsm8k_and_cloze(
            c_model, c_tok, gsm_test, c_cloze,
            thought_position=None, gen_suffix_ids=[], open_ids=[], close_ids=[],
            thought_len=0, pad_id=int(c_tok.pad_token_id), device=device, batch_size=args.eval_batch_size,
        )
        dense_baselines[label] = {
            "model_id": mid,
            "n_params": c_params,
            "gsm8k": ev["gsm8k"],
            "cloze": ev["cloze"],
            "hits": ev["hits"],
        }
        print(
            f"  [{label}] params={c_params/1e9:.2f}B gsm8k_em={ev['gsm8k']['no_thought_em']*100:.1f}% "
            f"seq_nll={ev['gsm8k']['no_thought_seq_nll']:.3f} cloze={ev['cloze']['no_thought_acc']*100:.1f}%",
            flush=True,
        )
        del c_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Load primary small base model (`Qwen/Qwen2.5-0.5B`)
    print(f"\n=== Loading Base Model: {args.base_model} ===", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    base_params = sum(p.numel() for p in base_model.parameters())
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # Phase 1: Zero-shot inline vs prepend on base 0.5B
    zeroshot: dict[str, Any] = {}
    for cname, pos, o_ids, c_ids in (
        ("zs_inline_think", "inline", inline_open_ids, inline_close_ids),
        ("zs_prepend_think", "prepend", prepend_open_ids, prepend_close_ids),
    ):
        print(f"=== Zero-shot: {cname} ===", flush=True)
        ev = evaluate_gsm8k_and_cloze(
            base_model, tokenizer, gsm_test, cloze_tok,
            thought_position=pos, gen_suffix_ids=gen_suffix_ids,
            open_ids=o_ids, close_ids=c_ids, thought_len=args.thought_len,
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

    # Pre-tokenize GSM8K train pool (ONLY question prompt + numeric answer tokens — ZERO gold CoT!)
    train_tok = [
        (
            tokenizer.encode(it.prompt, add_special_tokens=False),
            tokenizer.encode(it.answer_str, add_special_tokens=False),
        )
        for it in gsm_train
    ]

    # Phase 2: 2x2 Factorial Live Unsupervised SSL-as-RL (`{inline, prepend} x {R2_log, R3_brier}`)
    ref_model = copy.deepcopy(base_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rl_configs = [
        ("rl_inline_log", "inline", "R2_log", inline_open_ids, inline_close_ids),
        ("rl_inline_brier", "inline", "R3_brier", inline_open_ids, inline_close_ids),
        ("rl_prepend_log", "prepend", "R2_log", prepend_open_ids, prepend_close_ids),
        ("rl_prepend_brier", "prepend", "R3_brier", prepend_open_ids, prepend_close_ids),
    ]
    post_rl: dict[str, Any] = {}
    for idx, (arm_name, pos, rew_type, o_ids, c_ids) in enumerate(rl_configs, start=1):
        print(f"\n=== Live SSL-as-RL [{idx}/4] {arm_name} ({pos}, {rew_type}, {args.rl_steps} steps) ===", flush=True)
        t_arm = time.perf_counter()
        torch.manual_seed(args.seed + idx)
        rng_tr = random.Random(args.seed + idx)
        base_model.load_state_dict({k: v.to(device) for k, v in base_state.items()}, strict=True)
        optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr, weight_decay=0.01)

        history: list[dict[str, Any]] = []
        log_every = max(1, args.rl_steps // 10)
        for step in range(1, args.rl_steps + 1):
            batch = [rng_tr.choice(train_tok) for _ in range(args.batch_size)]
            p_b = [p for p, _ in batch]
            t_b = [t for _, t in batch]
            stats = rl_step_multitoken(
                base_model, ref_model, optimizer, p_b, t_b,
                thought_position=pos, reward_type=rew_type,
                gen_suffix_ids=gen_suffix_ids, open_ids=o_ids, close_ids=c_ids,
                thought_len=args.thought_len, group_size=args.group_size,
                pad_id=pad_id, device=device, temperature=args.temperature,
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
                    f"zvar={stats['zero_var_frac']:.2f} drift={stats['nothought_seq_nll_drift']:+.3f}",
                    flush=True,
                )

        ev = evaluate_gsm8k_and_cloze(
            base_model, tokenizer, gsm_test, cloze_tok,
            thought_position=pos, gen_suffix_ids=gen_suffix_ids,
            open_ids=o_ids, close_ids=c_ids, thought_len=args.thought_len,
            pad_id=pad_id, device=device, batch_size=args.eval_batch_size,
        )
        arm_secs = time.perf_counter() - t_arm
        g = ev["gsm8k"]
        print(
            f"  [rl:{arm_name:16s}] gsm8k no={g['no_thought_em']*100:.1f}% with={g['with_thought_em']*100:.1f}% "
            f"swap={g['swap_thought_em']*100:.1f}% dNLL_sw={g['delta_nll_swap']:+.3f} "
            f"dNLL_tr={g['delta_nll_trunc']:+.3f} cloze={ev['cloze']['with_thought_acc']*100:.1f}% "
            f"(no={ev['cloze']['no_thought_acc']*100:.1f}%)",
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
        print(f"::clab::progress {idx}/4", flush=True)

    # 10 pre-specified paired McNemar tests (Bonferroni-10)
    pairs = {
        "zs_prepend_vs_inline_gsm8k": (
            zeroshot["zs_prepend_think"]["hits"]["gsm8k_with"],
            zeroshot["zs_inline_think"]["hits"]["gsm8k_with"],
        ),
        "zs_prepend_vs_inline_cloze": (
            zeroshot["zs_prepend_think"]["hits"]["cloze_with"],
            zeroshot["zs_inline_think"]["hits"]["cloze_with"],
        ),
        "rl_prepend_brier_vs_rlp_inline_log_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            post_rl["rl_inline_log"]["hits"]["gsm8k_with"],
        ),
        "rl_prepend_brier_vs_rlp_inline_log_cloze": (
            post_rl["rl_prepend_brier"]["hits"]["cloze_with"],
            post_rl["rl_inline_log"]["hits"]["cloze_with"],
        ),
        "rl_prepend_log_vs_inline_log_gsm8k": (
            post_rl["rl_prepend_log"]["hits"]["gsm8k_with"],
            post_rl["rl_inline_log"]["hits"]["gsm8k_with"],
        ),
        "rl_prepend_brier_vs_inline_brier_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            post_rl["rl_inline_brier"]["hits"]["gsm8k_with"],
        ),
        "rl_prepend_brier_vs_base_05b_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            zeroshot["zs_prepend_think"]["hits"]["gsm8k_no"],
        ),
        "rl_prepend_brier_with_vs_nothought_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_no"],
        ),
        "rl_prepend_brier_with_vs_swap_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_swap"],
        ),
        "rl_prepend_brier_vs_b2a_15b_gsm8k": (
            post_rl["rl_prepend_brier"]["hits"]["gsm8k_with"],
            dense_baselines["B2a_1.5B"]["hits"]["gsm8k_no"]
            if "B2a_1.5B" in dense_baselines
            else zeroshot["zs_prepend_think"]["hits"]["gsm8k_no"],
        ),
    }
    mcnemar_out: dict[str, Any] = {}
    for k, (ha, hb) in pairs.items():
        r = mcnemar_exact(ha, hb)
        r["p_bonf10"] = min(1.0, r["p_raw"] * 10.0)
        mcnemar_out[k] = r

    # Approximate inference FLOPs/token ratios (linear in params * (1 + amortized_extra_steps))
    flops_accounting = {
        "base_0.5B_params": base_params,
        "b2a_1.5B_param_ratio": (
            dense_baselines["B2a_1.5B"]["n_params"] / base_params if "B2a_1.5B" in dense_baselines else None
        ),
        "b2b_3B_param_ratio": (
            dense_baselines["B2b_3B"]["n_params"] / base_params if "B2b_3B" in dense_baselines else None
        ),
        "thought_len_per_hard_answer": args.thought_len,
        "amortized_flops_vs_1.5B_if_1_thought_per_50_toks": (
            (1.0 + args.thought_len / 50.0) / (dense_baselines["B2a_1.5B"]["n_params"] / base_params)
            if "B2a_1.5B" in dense_baselines
            else None
        ),
    }

    elapsed = time.perf_counter() - t0

    # Strip raw bitstrings from committed summary
    dense_clean = {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in dense_baselines.items()}
    zs_clean = {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in zeroshot.items()}
    rl_clean = {k: {kk: vv for kk, vv in v.items() if kk != "hits"} for k, v in post_rl.items()}
    arms_list = [{"arm": k, **v} for k, v in rl_clean.items()]

    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-016",
        "base_model": args.base_model,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "flops_accounting": flops_accounting,
        "dense_baselines": dense_clean,
        "zeroshot": zs_clean,
        "arms": arms_list,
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
    print(f"\n=== EXP-016 COMPLETE in {elapsed/60:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-016: GSM8K Ephemeral Prepend vs RLP Inline on Qwen2.5.")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--ceiling-15b", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--ceiling-3b", default="Qwen/Qwen2.5-3B")
    p.add_argument("--thought-len", type=int, default=64)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--rl-steps", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lambda-ntp", type=float, default=0.2)
    p.add_argument("--continuation-sft-weight", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default="/tmp/big_probs_gsm8k_cache")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp016(parse_args())
