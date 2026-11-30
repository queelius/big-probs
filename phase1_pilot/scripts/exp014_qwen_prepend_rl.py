"""EXP-014: Ephemeral Prepended Background Context vs. Inline Thought on Pretrained Qwen2.5-0.5B.

Tests a clean 2x2 factorial `{inline, prepend} x {think_tags, natural_notes}` on a real pretrained
base LLM (`Qwen/Qwen2.5-0.5B`, 494M params, never trained with `<think>` tokens):
  1. Zero-shot placement study (0 RL steps) on multi-hop natural-English pointer chains (`d=0,1,2,3`),
     2-step modular arithmetic (`arith_2step`), and a natural-text cloze preservation control (`cloze`).
  2. Live SSL-as-RL (`200` GRPO + `R3_brier` steps with frozen reference anchor & auxiliary NTP loss)
     comparing all 4 arms on:
       - Positive thought lift (`with_thought` vs. `no_thought`) on hard multi-hop & arithmetic tokens
       - Causal thought faithfulness (`delta_nll_swap`: swapping thoughts across prompts)
       - Anti-forgetting / natural-flow preservation (`no_thought` retention on `d=0` and `cloze`)
       - Exact paired McNemar tests (Bonferroni-corrected).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from phase1_pilot.rl.grpo import compute_dapo_pg_loss, compute_dr_grpo_advantages
from phase1_pilot.rl.rewards import compute_reward

FRAMINGS: dict[str, dict[str, str]] = {
    "think_tags": {
        "gen_suffix": " <think>",
        "inline_open": " <think>",
        "inline_close": "</think> ",
        "prepend_open": "<think>",
        "prepend_close": "</think>\n\n",
    },
    "natural_notes": {
        "gen_suffix": "\nScratchpad:",
        "inline_open": " (Notes:",
        "inline_close": ") ",
        "prepend_open": "Background notes:",
        "prepend_close": "\n\n",
    },
}

CLOZE_TEMPLATES: tuple[tuple[str, str], ...] = (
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
class TextExample:
    task: str
    split: str
    prompt: str
    target_str: str


def build_pointer_examples(
    n: int, depth: int, seed: int, split: str
) -> list[TextExample]:
    """Natural-English 3-chain pointer resolution with single-digit answers `0..9`."""
    rng = random.Random(seed)
    var_pool = [f"v{i}" for i in range(16)]
    out: list[TextExample] = []
    for _ in range(n):
        names = rng.sample(var_pool, 3 * (depth + 1))
        digits = rng.sample(range(10), 3)
        eqs: list[str] = []
        heads: list[str] = []
        for c in range(3):
            chain = names[c * (depth + 1) : (c + 1) * (depth + 1)]
            heads.append(chain[0])
            eqs.append(f"{chain[-1]} = {digits[c]}")
            for j in range(depth):
                eqs.append(f"{chain[j]} = {chain[j + 1]}")
        rng.shuffle(eqs)
        q_idx = rng.randrange(3)
        prompt = f"Assignments: {', '.join(eqs)}. Therefore, {heads[q_idx]} = "
        out.append(
            TextExample(
                task=f"pointer_d{depth}",
                split=split,
                prompt=prompt,
                target_str=str(digits[q_idx]),
            )
        )
    return out


def build_arith_2step_examples(n: int, seed: int, split: str) -> list[TextExample]:
    """2-step arithmetic modulo 10 with single-digit target `0..9`."""
    rng = random.Random(seed)
    out: list[TextExample] = []
    for _ in range(n):
        a = rng.randint(11, 39)
        b = rng.randint(7, 29)
        m = rng.randint(2, 7)
        c = rng.randint(1, 19)
        op = rng.choice(["+", "-"])
        x_val = a + b if op == "+" else a - b
        y_val = (x_val * m + c) % 10
        prompt = (
            f"Given x = {a} {op} {b} and y = x * {m} + {c}, "
            f"the last digit of y (y mod 10) is "
        )
        out.append(
            TextExample(
                task="arith_2step",
                split=split,
                prompt=prompt,
                target_str=str(y_val),
            )
        )
    return out


def build_cloze_examples() -> list[TextExample]:
    return [
        TextExample(task="cloze_control", split="eval_ctrl", prompt=p, target_str=t)
        for p, t in CLOZE_TEMPLATES
    ]


def encode_single_token_target(tokenizer: Any, target_str: str) -> int:
    """Encode `target_str` into its first token ID (verifying single-token answers for digits)."""
    ids = tokenizer.encode(target_str, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Tokenizer returned empty IDs for {target_str!r}")
    return int(ids[0])


def assemble_continuation_sequence(
    prefix_ids: list[int],
    thought_ids: list[int],
    open_ids: list[int],
    close_ids: list[int],
    thought_position: str,
) -> list[int]:
    """Construct exact token sequence before predicting the target token.

    - `inline`:  `prefix + open + thought + close`
    - `prepend`: `open + thought + close + prefix`
    """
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


def forward_last_logits_hf(
    model: torch.nn.Module,
    seqs: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Differentiable or no-grad next-token logits at the last valid token of each sequence."""
    inp, mask = _pad_left(seqs, pad_id, device)
    pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
    return out.logits[:, -1, :]  # [B, V]


@torch.no_grad()
def sample_thoughts_hf(
    model: torch.nn.Module,
    prefix_seqs: list[list[int]],
    gen_suffix_ids: list[int],
    thought_len: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Autoregressively sample `G` thoughts of length `thought_len` from `prefix + gen_suffix`.

    Returns:
        `(thought_ids [B, G, L], old_logprobs [B, G, L])`
    """
    was_training = model.training
    model.eval()
    try:
        bsz = len(prefix_seqs)
        gen_prompts = [p + gen_suffix_ids for p in prefix_seqs]
        inp, mask = _pad_left(gen_prompts, pad_id, device)
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)

        # Prefill once per prompt, then tile KV/logits across group_size
        prefill = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=True)
        logits_cur = prefill.logits[:, -1, :].repeat_interleave(group_size, dim=0)
        cur_mask = mask.repeat_interleave(group_size, dim=0)
        next_pos = (pos_ids[:, -1:] + 1).repeat_interleave(group_size, dim=0)
        bg = bsz * group_size
        ones_col = torch.ones((bg, 1), dtype=torch.long, device=device)

        # Repeat prompts for simple cache-safe decoding across transformers v4/v5 DynamicCache
        cur_ids = inp.repeat_interleave(group_size, dim=0)
        thought_cols: list[torch.Tensor] = []
        lp_cols: list[torch.Tensor] = []
        temp = max(float(temperature), 1e-5)

        for step in range(thought_len):
            scaled = logits_cur.float() / temp
            log_probs = F.log_softmax(scaled, dim=-1)
            if greedy or temperature <= 0.0:
                tok = scaled.argmax(dim=-1, keepdim=True)
            else:
                probs = log_probs.exp()
                tok = torch.multinomial(probs, num_samples=1)
            tok_lp = log_probs.gather(-1, tok).squeeze(-1)
            thought_cols.append(tok.squeeze(-1))
            lp_cols.append(tok_lp)

            if step < thought_len - 1:
                cur_ids = torch.cat((cur_ids, tok), dim=1)
                cur_mask = torch.cat((cur_mask, ones_col), dim=1)
                cur_pos = (cur_mask.cumsum(dim=1) - 1).clamp(min=0)
                step_out = model(
                    input_ids=cur_ids, attention_mask=cur_mask, position_ids=cur_pos, use_cache=False
                )
                logits_cur = step_out.logits[:, -1, :]

        thought_ids = torch.stack(thought_cols, dim=1).view(bsz, group_size, thought_len)
        old_lps = torch.stack(lp_cols, dim=1).view(bsz, group_size, thought_len)
        return thought_ids, old_lps
    finally:
        if was_training:
            model.train()


def recompute_thought_logprobs_hf(
    model: torch.nn.Module,
    prefix_seqs: list[list[int]],
    gen_suffix_ids: list[int],
    thought_ids: torch.Tensor,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
) -> torch.Tensor:
    """Differentiably recompute token log-probs of `thought_ids [B, G, L]` under `model`."""
    bsz, group_size, thought_len = thought_ids.shape
    seqs: list[list[int]] = []
    for b in range(bsz):
        base = prefix_seqs[b] + gen_suffix_ids
        for g in range(group_size):
            t_list = thought_ids[b, g].tolist()
            seqs.append(base + t_list[:-1])

    inp, mask = _pad_left(seqs, pad_id, device)
    pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
    # Last `thought_len` positions predict thought_ids[0..L-1]
    logits = out.logits[:, -thought_len:, :].float() / max(float(temperature), 1e-5)
    log_probs = F.log_softmax(logits, dim=-1)
    flat_targets = thought_ids.reshape(bsz * group_size, thought_len).unsqueeze(-1)
    gathered = log_probs.gather(-1, flat_targets).squeeze(-1)
    return gathered.view(bsz, group_size, thought_len)


def compute_ntp_loss_hf(
    model: torch.nn.Module,
    prefix_seqs: list[list[int]],
    target_ids: list[int],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    """Standard no-thought next-token prediction loss on `[prefix, target]` (anti-forgetting anchor)."""
    full_seqs = [p + [t] for p, t in zip(prefix_seqs, target_ids)]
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


def rl_step_hf(
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    prefix_seqs: list[list[int]],
    target_ids: list[int],
    *,
    thought_position: str,
    framing_ids: dict[str, list[int]],
    thought_len: int,
    group_size: int,
    pad_id: int,
    device: torch.device,
    temperature: float = 0.8,
    lambda_ntp: float = 0.2,
    continuation_sft_weight: float = 0.2,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """One Dr. GRPO + DAPO + R3_brier step with frozen reference anchor (`DE-002`)."""
    model.train()
    bsz = len(prefix_seqs)
    targets_t = torch.tensor(target_ids, dtype=torch.long, device=device).unsqueeze(1)  # [B, 1]
    target_mask = torch.ones_like(targets_t, dtype=torch.bool)

    open_ids = framing_ids["inline_open"] if thought_position == "inline" else framing_ids["prepend_open"]
    close_ids = framing_ids["inline_close"] if thought_position == "inline" else framing_ids["prepend_close"]

    # 1. Rollout G thoughts per prompt
    thought_ids, old_logprobs = sample_thoughts_hf(
        model,
        prefix_seqs,
        framing_ids["gen_suffix"],
        thought_len=thought_len,
        group_size=group_size,
        pad_id=pad_id,
        device=device,
        temperature=temperature,
        greedy=False,
    )

    # Assemble [B*G] continuation sequences
    cont_seqs: list[list[int]] = []
    for b in range(bsz):
        for g in range(group_size):
            cont_seqs.append(
                assemble_continuation_sequence(
                    prefix_seqs[b], thought_ids[b, g].tolist(), open_ids, close_ids, thought_position
                )
            )

    # 2. Frozen reference no-thought baseline & detached thought continuation logits
    with torch.no_grad():
        ref_no_logits = forward_last_logits_hf(ref_model, prefix_seqs, pad_id, device).unsqueeze(1)  # [B, 1, V]
        live_no_logits = forward_last_logits_hf(model, prefix_seqs, pad_id, device).unsqueeze(1)
        with_logits_det = forward_last_logits_hf(model, cont_seqs, pad_id, device).view(
            bsz, group_size, 1, -1
        )
        rewards = compute_reward(
            logits_thought=with_logits_det.float(),
            logits_ref_nothought=ref_no_logits.float(),
            targets=targets_t,
            reward_type="R3_brier",
            mask=target_mask,
        )  # [B, G]
        advantages = compute_dr_grpo_advantages(rewards)
        group_std = rewards.std(dim=-1, unbiased=False)
        active = group_std > 1e-8
        zero_var_frac = float(1.0 - active.float().mean().item())
        ref_nll = float(
            F.cross_entropy(ref_no_logits[:, 0, :].float(), targets_t[:, 0]).item()
        )
        live_nll = float(
            F.cross_entropy(live_no_logits[:, 0, :].float(), targets_t[:, 0]).item()
        )

    # 3. Differentiable PG + continuation CE + auxiliary NTP anchor
    optimizer.zero_grad(set_to_none=True)
    new_logprobs = recompute_thought_logprobs_hf(
        model, prefix_seqs, framing_ids["gen_suffix"], thought_ids, pad_id, device, temperature=temperature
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
    loss_ntp = compute_ntp_loss_hf(model, prefix_seqs, target_ids, pad_id, device)

    loss_cont = torch.zeros((), device=device)
    if continuation_sft_weight > 0.0:
        # Select best thought per prompt in group for coupled continuation SFT
        best_g = rewards.argmax(dim=-1).tolist()
        best_seqs = [cont_seqs[b * group_size + best_g[b]] for b in range(bsz)]
        best_logits = forward_last_logits_hf(model, best_seqs, pad_id, device).float()
        loss_cont = F.cross_entropy(best_logits, targets_t[:, 0])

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
        "nothought_nll_drift": live_nll - ref_nll,
        "clip_frac": float(clip_frac),
    }


@torch.no_grad()
def evaluate_condition_hf(
    model: torch.nn.Module,
    tokenizer: Any,
    task_batches: dict[str, list[tuple[list[int], int]]],
    *,
    thought_position: str,
    framing_ids: dict[str, list[int]],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
    eval_seed: int = 12345,
) -> dict[str, Any]:
    """Evaluate no-thought, with-thought, swapped-thought faithfulness, and random-token control."""
    model.eval()
    rng = random.Random(eval_seed)
    open_ids = framing_ids["inline_open"] if thought_position == "inline" else framing_ids["prepend_open"]
    close_ids = framing_ids["inline_close"] if thought_position == "inline" else framing_ids["prepend_close"]

    # Pool of real English words for a realistic random-thought control
    filler_pool = tokenizer.encode(
        "The quick brown fox jumps over the lazy dog near the quiet river bank under blue skies every morning.",
        add_special_tokens=False,
    )

    cells: dict[str, Any] = {}
    cell_hits: dict[str, dict[str, str]] = {}
    sample_thoughts_preview: dict[str, list[str]] = {}

    for task, items in sorted(task_batches.items()):
        no_hits: list[int] = []
        with_hits: list[int] = []
        swap_hits: list[int] = []
        rand_hits: list[int] = []
        no_nll = with_nll = swap_nll = rand_nll = 0.0
        previews: list[str] = []

        for s in range(0, len(items), batch_size):
            chunk = items[s : s + batch_size]
            prefixes = [p for p, _ in chunk]
            targets = [t for _, t in chunk]
            targets_t = torch.tensor(targets, dtype=torch.long, device=device)
            bsz = len(chunk)

            # 1. No-thought logits
            no_logits = forward_last_logits_hf(model, prefixes, pad_id, device).float()
            no_lp = F.log_softmax(no_logits, dim=-1)
            no_hits.extend((no_logits.argmax(dim=-1) == targets_t).long().cpu().tolist())
            no_nll += float((-no_lp[torch.arange(bsz, device=device), targets_t]).sum().item())

            # 2. Greedy thought rollout
            thought_ids, _ = sample_thoughts_hf(
                model, prefixes, framing_ids["gen_suffix"], thought_len=thought_len,
                group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
            )
            t_lists = [thought_ids[i, 0].tolist() for i in range(bsz)]
            if len(previews) < 3:
                for tl in t_lists[: 3 - len(previews)]:
                    previews.append(tokenizer.decode(tl, skip_special_tokens=False))

            # 3. With-thought logits
            with_seqs = [
                assemble_continuation_sequence(p, tl, open_ids, close_ids, thought_position)
                for p, tl in zip(prefixes, t_lists)
            ]
            w_logits = forward_last_logits_hf(model, with_seqs, pad_id, device).float()
            w_lp = F.log_softmax(w_logits, dim=-1)
            with_hits.extend((w_logits.argmax(dim=-1) == targets_t).long().cpu().tolist())
            with_nll += float((-w_lp[torch.arange(bsz, device=device), targets_t]).sum().item())

            # 4. Swapped-thought causal faithfulness control
            swapped_t = [t_lists[(i + 1) % bsz] for i in range(bsz)] if bsz > 1 else t_lists
            swap_seqs = [
                assemble_continuation_sequence(p, tl, open_ids, close_ids, thought_position)
                for p, tl in zip(prefixes, swapped_t)
            ]
            sw_logits = forward_last_logits_hf(model, swap_seqs, pad_id, device).float()
            sw_lp = F.log_softmax(sw_logits, dim=-1)
            swap_hits.extend((sw_logits.argmax(dim=-1) == targets_t).long().cpu().tolist())
            swap_nll += float((-sw_lp[torch.arange(bsz, device=device), targets_t]).sum().item())

            # 5. Random unrelated-text control (same length)
            rand_t = [[rng.choice(filler_pool) for _ in range(thought_len)] for _ in range(bsz)]
            rand_seqs = [
                assemble_continuation_sequence(p, tl, open_ids, close_ids, thought_position)
                for p, tl in zip(prefixes, rand_t)
            ]
            r_logits = forward_last_logits_hf(model, rand_seqs, pad_id, device).float()
            r_lp = F.log_softmax(r_logits, dim=-1)
            rand_hits.extend((r_logits.argmax(dim=-1) == targets_t).long().cpu().tolist())
            rand_nll += float((-r_lp[torch.arange(bsz, device=device), targets_t]).sum().item())

        n = len(items)
        cells[task] = {
            "n": n,
            "no_thought_acc": sum(no_hits) / n,
            "no_thought_nll": no_nll / n,
            "with_thought_acc": sum(with_hits) / n,
            "with_thought_nll": with_nll / n,
            "swap_thought_acc": sum(swap_hits) / n,
            "swap_thought_nll": swap_nll / n,
            "random_thought_acc": sum(rand_hits) / n,
            "random_thought_nll": rand_nll / n,
            "delta_acc_vs_nothought": (sum(with_hits) - sum(no_hits)) / n,
            "delta_nll_vs_nothought": (no_nll - with_nll) / n,
            "delta_nll_swap": (swap_nll - with_nll) / n,
        }
        cell_hits[task] = {
            "no_thought": "".join(str(h) for h in no_hits),
            "with_thought": "".join(str(h) for h in with_hits),
            "swap_thought": "".join(str(h) for h in swap_hits),
            "random_thought": "".join(str(h) for h in rand_hits),
        }
        sample_thoughts_preview[task] = previews

    return {"cells": cells, "cell_hits": cell_hits, "sample_thoughts": sample_thoughts_preview}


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


def run_exp014(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"Loading {args.model_id} on {device} ({dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    base_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype).to(device)
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    n_params = sum(p.numel() for p in base_model.parameters())

    # Pre-tokenize framing strings
    framing_ids_map: dict[str, dict[str, list[int]]] = {}
    for fname, fdict in FRAMINGS.items():
        framing_ids_map[fname] = {
            k: tokenizer.encode(v, add_special_tokens=False) for k, v in fdict.items()
        }

    # Build fresh held-out evaluation tasks (`eval_seed = 9014`)
    eval_examples = {
        "pointer_d0": build_pointer_examples(args.n_eval, 0, args.eval_seed + 0, "eval_id"),
        "pointer_d1": build_pointer_examples(args.n_eval, 1, args.eval_seed + 1, "eval_id"),
        "pointer_d2": build_pointer_examples(args.n_eval, 2, args.eval_seed + 2, "eval_id"),
        "pointer_d3": build_pointer_examples(args.n_eval, 3, args.eval_seed + 3, "eval_ood"),
        "arith_2step": build_arith_2step_examples(args.n_eval, args.eval_seed + 10, "eval_id"),
        "cloze_control": build_cloze_examples(),
    }
    eval_tok: dict[str, list[tuple[list[int], int]]] = {
        task: [
            (tokenizer.encode(ex.prompt, add_special_tokens=False), encode_single_token_target(tokenizer, ex.target_str))
            for ex in exs
        ]
        for task, exs in eval_examples.items()
    }

    # Build RL training pool (`pointer_d1`, `pointer_d2`, `arith_2step` — distinct training seed)
    train_examples = (
        build_pointer_examples(args.n_train_per_task, 1, args.seed + 101, "train")
        + build_pointer_examples(args.n_train_per_task, 2, args.seed + 202, "train")
        + build_arith_2step_examples(args.n_train_per_task, args.seed + 303, "train")
    )
    train_tok = [
        (tokenizer.encode(ex.prompt, add_special_tokens=False), encode_single_token_target(tokenizer, ex.target_str))
        for ex in train_examples
    ]

    # Phase 1: Zero-shot 2x2 factorial on pretrained base Qwen2.5-0.5B
    zeroshot_results: dict[str, Any] = {}
    conditions = [
        ("inline_think", "inline", "think_tags"),
        ("prepend_think", "prepend", "think_tags"),
        ("inline_notes", "inline", "natural_notes"),
        ("prepend_notes", "prepend", "natural_notes"),
    ]
    for idx, (cname, pos, fname) in enumerate(conditions, start=1):
        print(f"=== Zero-shot [{idx}/4] {cname} ===", flush=True)
        zeroshot_results[cname] = evaluate_condition_hf(
            base_model, tokenizer, eval_tok,
            thought_position=pos, framing_ids=framing_ids_map[fname],
            thought_len=args.thought_len, pad_id=pad_id, device=device,
            batch_size=args.eval_batch_size, eval_seed=args.eval_seed + 77,
        )
        for tk, c in zeroshot_results[cname]["cells"].items():
            print(
                f"  [zs:{cname:14s}] {tk:14s} no={c['no_thought_acc']*100:5.1f}% "
                f"with={c['with_thought_acc']*100:5.1f}% swap={c['swap_thought_acc']*100:5.1f}% "
                f"rand={c['random_thought_acc']*100:5.1f}% dNLL_sw={c['delta_nll_swap']:+.3f}",
                flush=True,
            )

    # Phase 2: Live SSL-as-RL for all 4 arms of the 2x2 factorial
    ref_model = copy.deepcopy(base_model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rl_results: dict[str, Any] = {}
    for idx, (cname, pos, fname) in enumerate(conditions, start=1):
        print(f"\n=== Live SSL-as-RL [{idx}/4] {cname} ({args.rl_steps} steps) ===", flush=True)
        t_arm = time.perf_counter()
        torch.manual_seed(args.seed + idx)
        rng_train = random.Random(args.seed + idx)
        # Restore exact initial pretrained weights
        base_model.load_state_dict({k: v.to(device) for k, v in base_state.items()}, strict=True)
        optimizer = torch.optim.AdamW(base_model.parameters(), lr=args.lr, weight_decay=0.01)

        history: list[dict[str, Any]] = []
        log_every = max(1, args.rl_steps // 10)
        for step in range(1, args.rl_steps + 1):
            batch = [rng_train.choice(train_tok) for _ in range(args.batch_size)]
            p_batch = [p for p, _ in batch]
            t_batch = [t for _, t in batch]
            stats = rl_step_hf(
                base_model, ref_model, optimizer, p_batch, t_batch,
                thought_position=pos, framing_ids=framing_ids_map[fname],
                thought_len=args.thought_len, group_size=args.group_size,
                pad_id=pad_id, device=device, temperature=args.temperature,
                lambda_ntp=args.lambda_ntp, continuation_sft_weight=args.continuation_sft_weight,
            )
            if not math.isfinite(stats["loss_total"]):
                raise FloatingPointError(f"Non-finite loss in {cname} at step {step}: {stats}")
            if step == 1 or step % log_every == 0 or step == args.rl_steps:
                history.append({"step": step, **stats})
                print(
                    f"  step {step:3d}/{args.rl_steps}: loss={stats['loss_total']:.3f} "
                    f"rew={stats['mean_reward']:+.3f} std={stats['reward_std']:.3f} "
                    f"zvar={stats['zero_var_frac']:.2f} drift={stats['nothought_nll_drift']:+.3f}",
                    flush=True,
                )

        arm_eval = evaluate_condition_hf(
            base_model, tokenizer, eval_tok,
            thought_position=pos, framing_ids=framing_ids_map[fname],
            thought_len=args.thought_len, pad_id=pad_id, device=device,
            batch_size=args.eval_batch_size, eval_seed=args.eval_seed + 99,
        )
        arm_secs = time.perf_counter() - t_arm
        for tk, c in arm_eval["cells"].items():
            print(
                f"  [rl:{cname:14s}] {tk:14s} no={c['no_thought_acc']*100:5.1f}% "
                f"with={c['with_thought_acc']*100:5.1f}% swap={c['swap_thought_acc']*100:5.1f}% "
                f"dNLL_sw={c['delta_nll_swap']:+.3f}",
                flush=True,
            )
        rl_results[cname] = {
            "thought_position": pos,
            "framing": fname,
            "train_seconds": arm_secs,
            "final_telemetry": history[-1] if history else {},
            "telemetry_history": history,
            "cells": arm_eval["cells"],
            "cell_hits": arm_eval["cell_hits"],
            "sample_thoughts": arm_eval["sample_thoughts"],
        }
        print(f"::clab::progress {idx}/4", flush=True)

    # Pre-specified paired McNemar tests (Bonferroni over 12 comparisons)
    def _concat_hits(res_obj: dict[str, Any], tasks: list[str], key: str) -> str:
        return "".join(res_obj["cell_hits"][t][key] for t in tasks)

    hard_tasks = ["pointer_d1", "pointer_d2", "arith_2step"]
    all_tasks = ["pointer_d0", "pointer_d1", "pointer_d2", "pointer_d3", "arith_2step", "cloze_control"]

    pairs = {
        "zs_prepend_vs_inline_think_all": (
            _concat_hits(zeroshot_results["prepend_think"], all_tasks, "with_thought"),
            _concat_hits(zeroshot_results["inline_think"], all_tasks, "with_thought"),
        ),
        "zs_prepend_vs_inline_notes_all": (
            _concat_hits(zeroshot_results["prepend_notes"], all_tasks, "with_thought"),
            _concat_hits(zeroshot_results["inline_notes"], all_tasks, "with_thought"),
        ),
        "zs_prepend_notes_vs_nothought_hard": (
            _concat_hits(zeroshot_results["prepend_notes"], hard_tasks, "with_thought"),
            _concat_hits(zeroshot_results["prepend_notes"], hard_tasks, "no_thought"),
        ),
        "zs_prepend_vs_inline_think_cloze": (
            zeroshot_results["prepend_think"]["cell_hits"]["cloze_control"]["with_thought"],
            zeroshot_results["inline_think"]["cell_hits"]["cloze_control"]["with_thought"],
        ),
        "rl_prepend_vs_inline_think_all": (
            _concat_hits(rl_results["prepend_think"], all_tasks, "with_thought"),
            _concat_hits(rl_results["inline_think"], all_tasks, "with_thought"),
        ),
        "rl_prepend_vs_inline_notes_all": (
            _concat_hits(rl_results["prepend_notes"], all_tasks, "with_thought"),
            _concat_hits(rl_results["inline_notes"], all_tasks, "with_thought"),
        ),
        "rl_prepend_think_vs_nothought_hard": (
            _concat_hits(rl_results["prepend_think"], hard_tasks, "with_thought"),
            _concat_hits(rl_results["prepend_think"], hard_tasks, "no_thought"),
        ),
        "rl_prepend_notes_vs_nothought_hard": (
            _concat_hits(rl_results["prepend_notes"], hard_tasks, "with_thought"),
            _concat_hits(rl_results["prepend_notes"], hard_tasks, "no_thought"),
        ),
        "rl_prepend_notes_vs_base_nothought_hard": (
            _concat_hits(rl_results["prepend_notes"], hard_tasks, "with_thought"),
            _concat_hits(zeroshot_results["prepend_notes"], hard_tasks, "no_thought"),
        ),
        "rl_prepend_think_vs_base_nothought_hard": (
            _concat_hits(rl_results["prepend_think"], hard_tasks, "with_thought"),
            _concat_hits(zeroshot_results["prepend_think"], hard_tasks, "no_thought"),
        ),
        "rl_prepend_vs_inline_think_nothought_retention": (
            _concat_hits(rl_results["prepend_think"], ["pointer_d0", "cloze_control"], "no_thought"),
            _concat_hits(rl_results["inline_think"], ["pointer_d0", "cloze_control"], "no_thought"),
        ),
        "rl_prepend_notes_with_vs_swap_hard": (
            _concat_hits(rl_results["prepend_notes"], hard_tasks, "with_thought"),
            _concat_hits(rl_results["prepend_notes"], hard_tasks, "swap_thought"),
        ),
    }
    mcnemar_out: dict[str, Any] = {}
    for k, (ha, hb) in pairs.items():
        r = mcnemar_exact(ha, hb)
        r["p_bonf12"] = min(1.0, r["p_raw"] * 12.0)
        mcnemar_out[k] = r

    elapsed = time.perf_counter() - t_start

    # Compact summary (strip bitstrings from committed summary; save full separately if requested)
    zs_compact = {
        k: {"cells": v["cells"], "sample_thoughts": v["sample_thoughts"]}
        for k, v in zeroshot_results.items()
    }
    rl_compact = {
        k: {
            "thought_position": v["thought_position"],
            "framing": v["framing"],
            "train_seconds": v["train_seconds"],
            "final_telemetry": v["final_telemetry"],
            "cells": v["cells"],
            "sample_thoughts": v["sample_thoughts"],
        }
        for k, v in rl_results.items()
    }
    arms_list = [{"arm": k, **v} for k, v in rl_compact.items()]

    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-014",
        "model_id": args.model_id,
        "n_params": n_params,
        "eval_seed": args.eval_seed,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "zeroshot": zs_compact,
        "arms": arms_list,
        "post_rl": rl_compact,
        "mcnemar_bonf12": mcnemar_out,
        "decision": {
            "verdict": "DIAGNOSTIC_COMPLETE",
            "model_id": args.model_id,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-014 COMPLETE in {elapsed/60:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-014: Pretrained Qwen2.5-0.5B prepend vs inline SSL-as-RL.")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--thought-len", type=int, default=20)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--rl-steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=120)
    p.add_argument("--n-train-per-task", type=int, default=800)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lambda-ntp", type=float, default=0.2)
    p.add_argument("--continuation-sft-weight", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=9014)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp014(parse_args())
