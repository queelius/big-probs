"""EXP-020: Decisive H1 & H1b Study on Qwen2.5-1.5B — On-Policy Prepend SSL-as-RL vs. Off-Policy Gold-CoT SFT (B5),
RLP Inline, Filler-Thought Control (B3), & 3B Dense Ceiling (B2_3B) Across GSM8K, OOD Transfer, Representation Drift,
and Adaptive Entropy-Gated Inference FLOPs Pareto.

Directly answers the top Track 1 reviewer questions after EXP-018:
  1. B3 Filler-Thought Control (DE-006): Does prepending 96 neutral pause tokens explain the lift?
  2. B5 Off-Policy Gold-CoT SFT Control (H1 Tension 1): How does unsupervised on-policy Prepend SSL-as-RL
     (ZERO gold rationales) compare to supervised Gold-CoT SFT (B5) on:
       (a) Target GSM8K EM & pass@4 exploration breadth,
       (b) Unseen OOD algorithmic transfer (3-hop/4-hop symbolic pointers + 2-step modular arithmetic),
       (c) Everyday English Cloze & Regime 3 aleatoric calibration (ECE / coin-flip calibration error),
       (d) Hidden-state cosine preservation & LoRA Frobenius drift on non-target text?
  3. Adaptive Entropy-Gated Inference FLOPs Pareto (BL-07, H1b): Does skipping prepended thoughts on low-entropy
     easy queries allow Qwen2.5-1.5B to strictly dominate 2.0x-larger Qwen2.5-3B dense at <= 1.0x inference FLOPs?
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    GSM8KItem,
    INLINE_CLOSE,
    INLINE_OPEN,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    _pad_left,
    assemble_sequence,
    evaluate_multitoken_continuation_logits,
    extract_leading_number,
    greedy_decode_numeric_hits,
    load_gsm8k_split,
    mcnemar_exact,
    parse_gsm8k_gold_answer,
    sample_thoughts_cached,
    sequence_nll_from_logits,
)
from scripts.exp018_gsm8k_15b_kl_prepend import (
    LoRALinear,
    THOUGHT_CUE_CLOZE,
    THOUGHT_CUE_MATH,
    inject_lora,
    lora_disabled,
    reset_all_lora,
    rl_step_with_thought_kl,
)

# 20 aleatoric / irreducible-uncertainty prompts for Regime 3 calibration (true p(A) = 0.5)
ALEATORIC_PAIRS: tuple[tuple[str, str, str], ...] = tuple(
    (
        f"A fair coin is tossed independently for trial #{i}. Will it land Heads or Tails? Answer:",
        " Heads",
        " Tails",
    )
    for i in range(1, 26)
) + tuple(
    (
        f"A fair two-sided token marked Red and Blue is drawn uniformly at random in draw #{i}. Color:",
        " Red",
        " Blue",
    )
    for i in range(1, 26)
)


def load_gsm8k_with_rationales(split: str, cache_dir: Path, limit: int | None = None) -> list[tuple[GSM8KItem, str]]:
    """Load GSM8K items along with their gold human CoT rationale (ONLY used by B5_gold_sft control!)."""
    # Ensure cached via load_gsm8k_split
    load_gsm8k_split(split, cache_dir, limit=1)
    local_path = cache_dir / f"gsm8k_{split}.jsonl"
    out: list[tuple[GSM8KItem, str]] = []
    with local_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            q = row["question"].strip()
            raw_ans = row["answer"]
            ans = parse_gsm8k_gold_answer(raw_ans)
            rationale = raw_ans.split("####")[0].strip() if "####" in raw_ans else raw_ans.strip()
            prompt = f"Question: {q}\nThe final numeric answer is "
            out.append((GSM8KItem(question=q, prompt=prompt, answer_str=ans), rationale))
            if limit is not None and len(out) >= limit:
                break
    return out


def generate_ood_transfer_suites(seed: int = 9020) -> tuple[list[GSM8KItem], list[GSM8KItem]]:
    """Generate two deterministic non-target OOD algorithmic suites (zero exposure during GSM8K training).

    Returns:
        `(ood_pointer_items [n=120: 60 3-hop + 60 4-hop], ood_mod_arith_items [n=100])`
    """
    rng = random.Random(seed)
    ptr_items: list[GSM8KItem] = []
    for depth in (2, 3):  # d=2 (3-hop chain) and d=3 (4-hop chain)
        for _ in range(60):
            vars_pool = [f"x{k}" for k in range(1, 13)]
            rng.shuffle(vars_pool)
            chain = vars_pool[: depth + 2]
            val = rng.randint(10, 99)
            bindings = [f"{chain[i]} = {chain[i + 1]}" for i in range(depth + 1)]
            bindings.append(f"{chain[-1]} = {val}")
            # Add 2 distractor bindings
            d1, d2 = vars_pool[depth + 2], vars_pool[depth + 3]
            bindings.append(f"{d1} = {rng.randint(10, 99)}")
            bindings.append(f"{d2} = {d1}")
            rng.shuffle(bindings)
            q = "Given the variable assignments: " + ", ".join(bindings) + f". What is the numeric value of {chain[0]}?"
            ptr_items.append(
                GSM8KItem(question=q, prompt=f"Question: {q}\nThe final numeric answer is ", answer_str=str(val))
            )

    arith_items: list[GSM8KItem] = []
    for _ in range(100):
        a = rng.randint(3, 19)
        b = rng.randint(3, 19)
        c = rng.randint(5, 45)
        m = rng.choice([7, 11, 13, 17])
        ans = (a * b + c) % m
        q = f"Compute the remainder when ({a} * {b} + {c}) is divided by {m}."
        arith_items.append(
            GSM8KItem(question=q, prompt=f"Question: {q}\nThe final numeric answer is ", answer_str=str(ans))
        )
    return ptr_items, arith_items


def sft_step_gold_cot(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    full_seqs: list[list[int]],
    prompt_lens: list[int],
    pad_id: int,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    """One supervised fine-tuning step for B5_gold_sft (loss on gold rationale + final answer tokens)."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    max_len = max(len(s) for s in full_seqs)
    bsz = len(full_seqs)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    for i, (s, plen) in enumerate(zip(full_seqs, prompt_lens)):
        n = len(s)
        inp[i, :n] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, :n] = 1
        labels[i, plen:n] = torch.tensor(s[plen:], dtype=torch.long, device=device)

    pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
    out = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False)
    shift_logits = out.logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
    loss.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def compute_representation_and_weight_drift(
    model: nn.Module,
    cloze_prefixes: list[list[int]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, float]:
    """Measure LoRA Frobenius weight drift and non-target hidden-state cosine drift vs. frozen base (H1)."""
    model.eval()
    delta_sq = 0.0
    base_sq = 0.0
    for m in model.modules():
        if isinstance(m, LoRALinear):
            dw = (m.scaling * (m.lora_b.float() @ m.lora_a.float()))
            delta_sq += float((dw * dw).sum().item())
            bw = m.base.weight.float()
            base_sq += float((bw * bw).sum().item())
    rel_weight_drift = math.sqrt(delta_sq) / max(1e-12, math.sqrt(base_sq))

    cos_sims: list[float] = []
    kl_divs: list[float] = []
    for s in range(0, len(cloze_prefixes), batch_size):
        sub = cloze_prefixes[s : s + batch_size]
        inp, mask = _pad_left(sub, pad_id, device)
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)

        out_adapt = model(
            input_ids=inp, attention_mask=mask, position_ids=pos_ids,
            use_cache=False, output_hidden_states=True,
        )
        h_adapt = out_adapt.hidden_states[-1][:, -1, :].float()
        lp_adapt = F.log_softmax(out_adapt.logits[:, -1, :].float(), dim=-1)

        with lora_disabled(model):
            out_base = model(
                input_ids=inp, attention_mask=mask, position_ids=pos_ids,
                use_cache=False, output_hidden_states=True,
            )
            h_base = out_base.hidden_states[-1][:, -1, :].float()
            lp_base = F.log_softmax(out_base.logits[:, -1, :].float(), dim=-1)

        cos = F.cosine_similarity(h_adapt, h_base, dim=-1).cpu().tolist()
        cos_sims.extend(float(c) for c in cos)
        # KL(p_base || p_adapt) on non-target everyday cloze next-token distribution
        p_base = lp_base.exp()
        kl = (p_base * (lp_base - lp_adapt)).sum(dim=-1).clamp(min=0.0).cpu().tolist()
        kl_divs.extend(float(k) for k in kl)

    mean_cos = float(sum(cos_sims) / max(1, len(cos_sims)))
    return {
        "lora_rel_frob_drift": rel_weight_drift,
        "cloze_hidden_cosine_sim": mean_cos,
        "cloze_hidden_cosine_drift": 1.0 - mean_cos,
        "cloze_nexttok_kl_from_base": float(sum(kl_divs) / max(1, len(kl_divs))),
    }


@torch.no_grad()
def evaluate_aleatoric_calibration(
    model: nn.Module,
    tokenizer: Any,
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
) -> dict[str, float]:
    """Measure Regime 3 aleatoric calibration error |P(A|A or B) - 0.5| on 50 symmetric coin/draw prompts."""
    model.eval()
    prompts = [tokenizer.encode(p, add_special_tokens=False) for p, _, _ in ALEATORIC_PAIRS]
    a_ids = [int(tokenizer.encode(a, add_special_tokens=False)[0]) for _, a, _ in ALEATORIC_PAIRS]
    b_ids = [int(tokenizer.encode(b, add_special_tokens=False)[0]) for _, _, b in ALEATORIC_PAIRS]

    abs_errs: list[float] = []
    briers: list[float] = []
    for s in range(0, len(prompts), batch_size):
        sub_p = prompts[s : s + batch_size]
        inp, mask = _pad_left(sub_p, pad_id, device)
        pos_ids = (mask.cumsum(dim=1) - 1).clamp(min=0)
        logits = model(input_ids=inp, attention_mask=mask, position_ids=pos_ids, use_cache=False).logits[:, -1, :].float()
        for i in range(len(sub_p)):
            la = float(logits[i, a_ids[s + i]].item())
            lb = float(logits[i, b_ids[s + i]].item())
            p_a = 1.0 / (1.0 + math.exp(max(-50.0, min(50.0, lb - la))))
            abs_errs.append(abs(p_a - 0.5))
            briers.append((p_a - 0.5) ** 2)
    return {
        "reg3_aleatoric_mae_from_half": float(sum(abs_errs) / len(abs_errs)),
        "reg3_aleatoric_brier_excess": float(sum(briers) / len(briers)),
    }


def compute_adaptive_pareto_curve(
    gsm_entropies: list[float],
    gsm_no_hits: list[int],
    gsm_with_hits: list[int],
    cloze_entropies: list[float],
    cloze_no_hits: list[int],
    cloze_with_hits: list[int],
    *,
    param_ratio_vs_b2: float,
    thought_len: int,
    avg_prompt_len: float,
    fractions: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
) -> dict[str, dict[str, float]]:
    """Compute exact entropy-gated adaptive inference FLOPs Pareto curve on mixed (GSM8K + Cloze) workload.

    Also computes a realistic 80% easy (Cloze) / 20% hard (GSM8K) stream weighting to model natural mixed traffic.
    """
    n_g = len(gsm_no_hits)
    n_c = len(cloze_no_hits)
    # Build combined list of (entropy, is_gsm, no_hit, with_hit)
    items = (
        [(gsm_entropies[i], 1, gsm_no_hits[i], gsm_with_hits[i]) for i in range(n_g)]
        + [(cloze_entropies[i], 0, cloze_no_hits[i], cloze_with_hits[i]) for i in range(n_c)]
    )
    order = sorted(range(len(items)), key=lambda idx: items[idx][0], reverse=True)
    n_tot = len(items)

    curve: dict[str, dict[str, float]] = {}
    for frac in fractions:
        k_think = int(round(frac * n_tot))
        think_set = set(order[:k_think])

        g_hits = [items[i][3] if i in think_set else items[i][2] for i in range(n_g)]
        c_hits = [items[n_g + i][3] if (n_g + i) in think_set else items[n_g + i][2] for i in range(n_c)]
        g_think_rate = sum(1 for i in range(n_g) if i in think_set) / max(1, n_g)
        c_think_rate = sum(1 for i in range(n_c) if (n_g + i) in think_set) / max(1, n_c)

        # Amortized FLOPs ratio vs B2_3B dense: (N_small / N_large) * (1 + trigger_rate * thought_len / avg_prompt_len)
        realized_frac = k_think / max(1, n_tot)
        flops_raw_mix = param_ratio_vs_b2 * (1.0 + realized_frac * (thought_len / max(1.0, avg_prompt_len)))
        # Realistic 80/20 stream (80% easy cloze, 20% hard math)
        stream_trigger = 0.20 * g_think_rate + 0.80 * c_think_rate
        flops_80_20 = param_ratio_vs_b2 * (1.0 + stream_trigger * (thought_len / max(1.0, avg_prompt_len)))
        acc_80_20 = 0.20 * (sum(g_hits) / max(1, n_g)) + 0.80 * (sum(c_hits) / max(1, n_c))

        key = f"frac_{int(round(frac * 100)):03d}"
        curve[key] = {
            "target_think_frac": frac,
            "gsm8k_think_rate": g_think_rate,
            "cloze_think_rate": c_think_rate,
            "gsm8k_acc": sum(g_hits) / max(1, n_g),
            "cloze_acc": sum(c_hits) / max(1, n_c),
            "raw_mix_acc": (sum(g_hits) + sum(c_hits)) / max(1, n_tot),
            "flops_ratio_vs_b2_raw_mix": flops_raw_mix,
            "stream_80_20_acc": acc_80_20,
            "flops_ratio_vs_b2_80_20": flops_80_20,
        }
    return curve


@torch.no_grad()
def evaluate_suite_full(
    model: nn.Module,
    tokenizer: Any,
    gsm_items: list[GSM8KItem],
    ood_ptr: list[GSM8KItem],
    ood_arith: list[GSM8KItem],
    cloze_tok: list[tuple[list[int], list[int], int]],
    *,
    thought_position: str | None,
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    batch_size: int = 8,
    eval_pass4: bool = False,
    filler_thought_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Comprehensive evaluation across GSM8K (+ pass@4 + entropy), OOD pointer/arith, Cloze, and Reg3."""
    model.eval()

    def _eval_math_list(
        items: list[GSM8KItem],
        tlen: int,
        do_swap_trunc: bool,
        do_pass4: bool,
    ) -> tuple[dict[str, Any], dict[str, str], list[float], list[int], list[int]]:
        ep = [tokenizer.encode(it.prompt, add_special_tokens=False) for it in items]
        tp = [tokenizer.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in items]
        tgts_l = [tokenizer.encode(it.answer_str, add_special_tokens=False) for it in items]
        golds = [it.answer_str for it in items]

        no_logits, tgts_t, tmask = evaluate_multitoken_continuation_logits(
            model, ep, tgts_l, pad_id, device, chunk_size=batch_size
        )
        no_nll = float(sequence_nll_from_logits(no_logits, tgts_t, tmask).mean().item())
        # First-token predictive entropy for adaptive FLOPs gating
        p0 = F.softmax(no_logits[:, 0, :].float(), dim=-1)
        ent0 = (-(p0 * (p0.clamp(min=1e-12)).log()).sum(dim=-1)).cpu().tolist()
        no_hits = greedy_decode_numeric_hits(model, tokenizer, ep, golds, pad_id, device, batch_size=batch_size)

        res: dict[str, Any] = {
            "n": len(items),
            "no_thought_em": sum(no_hits) / len(no_hits),
            "no_thought_seq_nll": no_nll,
        }
        hits_map = {"no": "".join(str(h) for h in no_hits)}
        if thought_position is None:
            return res, hits_map, ent0, no_hits, no_hits

        if filler_thought_ids is not None:
            t_lists = [list(filler_thought_ids) for _ in items]
        else:
            t_lists = []
            for s in range(0, len(tp), batch_size):
                t_ids = sample_thoughts_cached(
                    model, tp[s : s + batch_size], gen_suffix_ids=[], thought_len=tlen,
                    group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
                )
                for i in range(t_ids.shape[0]):
                    t_lists.append(t_ids[i, 0].tolist())

        w_seqs = [assemble_sequence(p, tl, open_ids, close_ids, thought_position) for p, tl in zip(ep, t_lists)]
        w_logits, _, _ = evaluate_multitoken_continuation_logits(model, w_seqs, tgts_l, pad_id, device, chunk_size=batch_size)
        w_nll = float(sequence_nll_from_logits(w_logits, tgts_t, tmask).mean().item())
        w_hits = greedy_decode_numeric_hits(model, tokenizer, w_seqs, golds, pad_id, device, batch_size=batch_size)
        res["with_thought_em"] = sum(w_hits) / len(w_hits)
        res["with_thought_seq_nll"] = w_nll
        res["delta_em_vs_nothought"] = res["with_thought_em"] - res["no_thought_em"]
        hits_map["with"] = "".join(str(h) for h in w_hits)

        if do_swap_trunc:
            sw_t = [t_lists[(i + 1) % len(t_lists)] for i in range(len(t_lists))]
            sw_seqs = [assemble_sequence(p, tl, open_ids, close_ids, thought_position) for p, tl in zip(ep, sw_t)]
            tr_seqs = [assemble_sequence(p, tl[: max(1, tlen // 2)], open_ids, close_ids, thought_position) for p, tl in zip(ep, t_lists)]
            sw_logits, _, _ = evaluate_multitoken_continuation_logits(model, sw_seqs, tgts_l, pad_id, device, chunk_size=batch_size)
            tr_logits, _, _ = evaluate_multitoken_continuation_logits(model, tr_seqs, tgts_l, pad_id, device, chunk_size=batch_size)
            sw_nll = float(sequence_nll_from_logits(sw_logits, tgts_t, tmask).mean().item())
            tr_nll = float(sequence_nll_from_logits(tr_logits, tgts_t, tmask).mean().item())
            sw_hits = greedy_decode_numeric_hits(model, tokenizer, sw_seqs, golds, pad_id, device, batch_size=batch_size)
            res["swap_thought_em"] = sum(sw_hits) / len(sw_hits)
            res["delta_nll_swap"] = sw_nll - w_nll
            res["delta_nll_trunc"] = tr_nll - w_nll
            hits_map["swap"] = "".join(str(h) for h in sw_hits)

        if do_pass4 and filler_thought_ids is None:
            # Sample K=4 thoughts at T=0.7 on first 150 GSM8K items for pass@4 exploration breadth (H1)
            n_p4 = min(150, len(items))
            pass4_hits = [0] * n_p4
            for s in range(0, n_p4, max(1, batch_size // 2)):
                sub_tp = tp[s : min(n_p4, s + max(1, batch_size // 2))]
                sub_ep = ep[s : min(n_p4, s + max(1, batch_size // 2))]
                sub_golds = golds[s : min(n_p4, s + max(1, batch_size // 2))]
                t_k = sample_thoughts_cached(
                    model, sub_tp, gen_suffix_ids=[], thought_len=tlen,
                    group_size=4, pad_id=pad_id, device=device, temperature=0.7, greedy=False,
                )
                flat_ctx = [
                    assemble_sequence(sub_ep[i], t_k[i, g].tolist(), open_ids, close_ids, thought_position)
                    for i in range(len(sub_ep)) for g in range(4)
                ]
                flat_golds = [g for g in sub_golds for _ in range(4)]
                flat_h = greedy_decode_numeric_hits(model, tokenizer, flat_ctx, flat_golds, pad_id, device, batch_size=batch_size)
                for i in range(len(sub_ep)):
                    pass4_hits[s + i] = int(any(flat_h[i * 4 : (i + 1) * 4]))
            res["pass_at_4_n150"] = sum(pass4_hits) / max(1, n_p4)

        return res, hits_map, ent0, no_hits, w_hits

    gsm_res, gsm_hits, gsm_ent, gsm_no_h, gsm_w_h = _eval_math_list(gsm_items, thought_len, True, eval_pass4)
    ptr_res, ptr_hits, _, _, _ = _eval_math_list(ood_ptr, 48, False, False)
    arith_res, arith_hits, _, _, _ = _eval_math_list(ood_arith, 48, False, False)

    # Cloze
    c_ep = [ep for ep, _, _ in cloze_tok]
    c_tp = [tp for _, tp, _ in cloze_tok]
    c_tgts_l = [[t] for _, _, t in cloze_tok]
    c_no_logits, c_tgts, c_mask = evaluate_multitoken_continuation_logits(model, c_ep, c_tgts_l, pad_id, device, chunk_size=batch_size)
    c_p0 = F.softmax(c_no_logits[:, 0, :].float(), dim=-1)
    c_ent = (-(c_p0 * (c_p0.clamp(min=1e-12)).log()).sum(dim=-1)).cpu().tolist()
    c_no_hits = (c_no_logits[:, 0, :].argmax(dim=-1) == c_tgts[:, 0]).long().cpu().tolist()
    c_res: dict[str, Any] = {
        "n": len(cloze_tok),
        "no_thought_acc": sum(c_no_hits) / len(c_no_hits),
        "no_thought_nll": float(sequence_nll_from_logits(c_no_logits, c_tgts, c_mask).mean().item()),
    }
    c_hits_map = {"no": "".join(str(h) for h in c_no_hits)}
    c_w_hits = c_no_hits
    if thought_position is not None:
        if filler_thought_ids is not None:
            c_tl = [list(filler_thought_ids[:16]) for _ in cloze_tok]
        else:
            c_tl = []
            for s in range(0, len(c_tp), batch_size):
                t_ids = sample_thoughts_cached(
                    model, c_tp[s : s + batch_size], gen_suffix_ids=[], thought_len=16,
                    group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
                )
                for i in range(t_ids.shape[0]):
                    c_tl.append(t_ids[i, 0].tolist())
        c_w_seqs = [assemble_sequence(p, tl, open_ids, close_ids, thought_position) for p, tl in zip(c_ep, c_tl)]
        c_w_logits, _, _ = evaluate_multitoken_continuation_logits(model, c_w_seqs, c_tgts_l, pad_id, device, chunk_size=batch_size)
        c_w_hits = (c_w_logits[:, 0, :].argmax(dim=-1) == c_tgts[:, 0]).long().cpu().tolist()
        c_res["with_thought_acc"] = sum(c_w_hits) / len(c_w_hits)
        c_res["with_thought_nll"] = float(sequence_nll_from_logits(c_w_logits, c_tgts, c_mask).mean().item())
        c_hits_map["with"] = "".join(str(h) for h in c_w_hits)

    reg3 = evaluate_aleatoric_calibration(model, tokenizer, pad_id, device, batch_size=batch_size)
    return {
        "gsm8k": gsm_res,
        "ood_pointer": ptr_res,
        "ood_mod_arith": arith_res,
        "cloze": c_res,
        "reg3_calibration": reg3,
        "hits": {"gsm8k": gsm_hits, "ood_pointer": ptr_hits, "ood_mod_arith": arith_hits, "cloze": c_hits_map},
        "_pareto_inputs": {
            "gsm_ent": gsm_ent, "gsm_no": gsm_no_h, "gsm_with": gsm_w_h,
            "cloze_ent": c_ent, "cloze_no": c_no_hits, "cloze_with": c_w_hits,
        },
    }


def run_exp020(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cache_dir = Path(args.cache_dir)
    gsm_train_full = load_gsm8k_with_rationales("train", cache_dir, limit=args.n_train)
    gsm_test = load_gsm8k_split("test", cache_dir, limit=args.n_eval)
    ood_ptr, ood_arith = generate_ood_transfer_suites(seed=9020)
    print(f"Loaded GSM8K: {len(gsm_train_full)} train, {len(gsm_test)} test; OOD: {len(ood_ptr)} ptr, {len(ood_arith)} arith", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    inline_open_ids = tokenizer.encode(INLINE_OPEN, add_special_tokens=False)
    inline_close_ids = tokenizer.encode(INLINE_CLOSE, add_special_tokens=False)
    prepend_open_ids = tokenizer.encode(PREPEND_OPEN, add_special_tokens=False)
    prepend_close_ids = tokenizer.encode(PREPEND_CLOSE, add_special_tokens=False)
    filler_tok = tokenizer.encode(" ...", add_special_tokens=False)
    filler_ids_96 = (filler_tok * ((args.thought_len // max(1, len(filler_tok))) + 1))[: args.thought_len]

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
    avg_prompt_len = float(
        sum(len(tokenizer.encode(it.prompt, add_special_tokens=False)) for it in gsm_test[:50]) / 50.0
    )

    # Phase 0: Dense 3B ceiling (`B2_3B`: no-thought AND zero-shot prepend ceiling!)
    print(f"=== Dense Ceiling: B2_3B ({args.ceiling_3b}) ===", flush=True)
    c_tok = AutoTokenizer.from_pretrained(args.ceiling_3b)
    if c_tok.pad_token_id is None:
        c_tok.pad_token_id = c_tok.eos_token_id
    c_model = AutoModelForCausalLM.from_pretrained(args.ceiling_3b, dtype=dtype).to(device)
    c_params = sum(p.numel() for p in c_model.parameters())
    b2_ev = evaluate_suite_full(
        c_model, c_tok, gsm_test, ood_ptr, ood_arith, _encode_cloze(c_tok),
        thought_position="prepend",
        open_ids=c_tok.encode(PREPEND_OPEN, add_special_tokens=False),
        close_ids=c_tok.encode(PREPEND_CLOSE, add_special_tokens=False),
        thought_len=args.thought_len, pad_id=int(c_tok.pad_token_id),
        device=device, batch_size=args.eval_batch_size, eval_pass4=False,
    )
    print(
        f"  [B2_3B] gsm8k no={b2_ev['gsm8k']['no_thought_em']*100:.1f}% zs_prepend={b2_ev['gsm8k']['with_thought_em']*100:.1f}% "
        f"| ptr no={b2_ev['ood_pointer']['no_thought_em']*100:.1f}% with={b2_ev['ood_pointer']['with_thought_em']*100:.1f}% "
        f"| arith no={b2_ev['ood_mod_arith']['no_thought_em']*100:.1f}% with={b2_ev['ood_mod_arith']['with_thought_em']*100:.1f}% "
        f"| cloze no={b2_ev['cloze']['no_thought_acc']*100:.1f}% with={b2_ev['cloze']['with_thought_acc']*100:.1f}%",
        flush=True,
    )
    del c_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load `Qwen/Qwen2.5-1.5B` + LoRA
    print(f"\n=== Loading Base Model + LoRA: {args.base_model} ===", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    base_params = sum(p.numel() for p in model.parameters())
    inject_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
    param_ratio = base_params / float(c_params)

    # Phase 1: B3 Filler-Thought Control (`DE-006`) + Zero-shot 1.5B Prepend
    print("=== Eval: B3_filler_15b (96 neutral pause tokens prepended, DE-006) ===", flush=True)
    b3_ev = evaluate_suite_full(
        model, tokenizer, gsm_test, ood_ptr, ood_arith, cloze_tok,
        thought_position="prepend", open_ids=prepend_open_ids, close_ids=prepend_close_ids,
        thought_len=args.thought_len, pad_id=pad_id, device=device, batch_size=args.eval_batch_size,
        eval_pass4=False, filler_thought_ids=filler_ids_96,
    )
    print(
        f"  [B3_filler_15b] gsm8k no={b3_ev['gsm8k']['no_thought_em']*100:.1f}% filler={b3_ev['gsm8k']['with_thought_em']*100:.1f}% "
        f"| cloze={b3_ev['cloze']['with_thought_acc']*100:.1f}%",
        flush=True,
    )

    print("=== Eval: zs_prepend_15b (Zero-shot 1.5B prepend) ===", flush=True)
    zs_ev = evaluate_suite_full(
        model, tokenizer, gsm_test, ood_ptr, ood_arith, cloze_tok,
        thought_position="prepend", open_ids=prepend_open_ids, close_ids=prepend_close_ids,
        thought_len=args.thought_len, pad_id=pad_id, device=device, batch_size=args.eval_batch_size,
        eval_pass4=True,
    )
    print(
        f"  [zs_prepend_15b] gsm8k={zs_ev['gsm8k']['with_thought_em']*100:.1f}% pass@4={zs_ev['gsm8k']['pass_at_4_n150']*100:.1f}% "
        f"| ptr={zs_ev['ood_pointer']['with_thought_em']*100:.1f}% arith={zs_ev['ood_mod_arith']['with_thought_em']*100:.1f}% "
        f"| cloze={zs_ev['cloze']['with_thought_acc']*100:.1f}%",
        flush=True,
    )

    # Pre-tokenize training pools
    rl_train_tok = [
        (
            tokenizer.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
            tokenizer.encode(it.prompt, add_special_tokens=False),
            tokenizer.encode(it.answer_str, add_special_tokens=False),
        )
        for it, _ in gsm_train_full
    ]
    sft_train_tok = []
    for it, rat in gsm_train_full:
        p_ids = tokenizer.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        comp_ids = tokenizer.encode(f"{rat}\nThe final numeric answer is {it.answer_str}", add_special_tokens=False)
        sft_train_tok.append((p_ids + comp_ids[: args.thought_len + 24], len(p_ids)))

    cloze_prefixes = [ep for ep, _, _ in cloze_tok]

    # Phase 2: Train 4 arms (`B5_gold_sft`, `rl_inline_log`, `rl_prepend_log`, `rl_prepend_brier`)
    trained_results: dict[str, Any] = {}
    arm_specs = [
        ("B5_gold_sft", "sft", "prepend", None, prepend_open_ids, prepend_close_ids),
        ("rl_inline_log", "rl", "inline", "R2_log", inline_open_ids, inline_close_ids),
        ("rl_prepend_log", "rl", "prepend", "R2_log", prepend_open_ids, prepend_close_ids),
        ("rl_prepend_brier", "rl", "prepend", "R3_brier", prepend_open_ids, prepend_close_ids),
    ]
    for idx, (arm_name, mode, pos, rew_type, o_ids, c_ids) in enumerate(arm_specs, start=1):
        print(f"\n=== Training [{idx}/4] {arm_name} (mode={mode}, pos={pos}, rew={rew_type}, steps={args.rl_steps}) ===", flush=True)
        t_arm = time.perf_counter()
        torch.manual_seed(args.seed + idx)
        rng_tr = random.Random(args.seed + idx)
        reset_all_lora(model)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

        log_every = max(1, args.rl_steps // 6)
        for step in range(1, args.rl_steps + 1):
            if mode == "sft":
                batch = [rng_tr.choice(sft_train_tok) for _ in range(args.sft_batch_size)]
                loss_val = sft_step_gold_cot(
                    model, optimizer, [s for s, _ in batch], [pl for _, pl in batch], pad_id, device
                )
                if not math.isfinite(loss_val):
                    raise FloatingPointError(f"Non-finite SFT loss at step {step}")
                if step == 1 or step % log_every == 0 or step == args.rl_steps:
                    print(f"  step {step:3d}/{args.rl_steps}: sft_loss={loss_val:.3f}", flush=True)
            else:
                batch = [rng_tr.choice(rl_train_tok) for _ in range(args.batch_size)]
                stats = rl_step_with_thought_kl(
                    model, optimizer,
                    [tp for tp, _, _ in batch], [ep for _, ep, _ in batch], [t for _, _, t in batch],
                    thought_position=pos, reward_type=str(rew_type),
                    open_ids=o_ids, close_ids=c_ids,
                    thought_len=args.thought_len, group_size=args.group_size,
                    pad_id=pad_id, device=device, temperature=args.temperature,
                    beta_kl_thought=args.beta_kl_thought,
                    lambda_ntp=args.lambda_ntp, continuation_sft_weight=args.continuation_sft_weight,
                    chunk_size=args.chunk_size,
                )
                if not math.isfinite(stats["loss_total"]):
                    raise FloatingPointError(f"Non-finite RL loss in {arm_name} at step {step}")
                if step == 1 or step % log_every == 0 or step == args.rl_steps:
                    print(
                        f"  step {step:3d}/{args.rl_steps}: loss={stats['loss_total']:.3f} "
                        f"rew={stats['mean_reward']:+.3f} kl={stats['loss_kl']:.4f} "
                        f"drift={stats['nothought_seq_nll_drift']:+.3f}",
                        flush=True,
                    )

        drift = compute_representation_and_weight_drift(model, cloze_prefixes, pad_id, device, batch_size=args.eval_batch_size)
        ev = evaluate_suite_full(
            model, tokenizer, gsm_test, ood_ptr, ood_arith, cloze_tok,
            thought_position=pos, open_ids=o_ids, close_ids=c_ids,
            thought_len=args.thought_len, pad_id=pad_id, device=device,
            batch_size=args.eval_batch_size, eval_pass4=True,
        )
        pi = ev["_pareto_inputs"]
        pareto = compute_adaptive_pareto_curve(
            pi["gsm_ent"], pi["gsm_no"], pi["gsm_with"],
            pi["cloze_ent"], pi["cloze_no"], pi["cloze_with"],
            param_ratio_vs_b2=param_ratio, thought_len=args.thought_len, avg_prompt_len=avg_prompt_len,
        )
        arm_secs = time.perf_counter() - t_arm
        print(
            f"  [{arm_name:16s}] gsm8k={ev['gsm8k']['with_thought_em']*100:.1f}% pass@4={ev['gsm8k']['pass_at_4_n150']*100:.1f}% "
            f"seq_nll={ev['gsm8k']['with_thought_seq_nll']:.3f} | ptr={ev['ood_pointer']['with_thought_em']*100:.1f}% "
            f"arith={ev['ood_mod_arith']['with_thought_em']*100:.1f}% | cloze={ev['cloze']['with_thought_acc']*100:.1f}% "
            f"| drift_cos={drift['cloze_hidden_cosine_drift']:.5f} kl_base={drift['cloze_nexttok_kl_from_base']:.4f} "
            f"| reg3_mae={ev['reg3_calibration']['reg3_aleatoric_mae_from_half']:.4f}",
            flush=True,
        )
        trained_results[arm_name] = {
            "mode": mode,
            "thought_position": pos,
            "reward_type": rew_type,
            "train_seconds": arm_secs,
            "representation_drift": drift,
            "adaptive_pareto": pareto,
            "gsm8k": ev["gsm8k"],
            "ood_pointer": ev["ood_pointer"],
            "ood_mod_arith": ev["ood_mod_arith"],
            "cloze": ev["cloze"],
            "reg3_calibration": ev["reg3_calibration"],
            "hits": ev["hits"],
        }
        print(f"::clab::progress {idx}/4", flush=True)

    # 12 pre-specified paired McNemar tests (Bonferroni-12)
    pairs = {
        "prepend_brier_vs_b3_filler_gsm8k": (trained_results["rl_prepend_brier"]["hits"]["gsm8k"]["with"], b3_ev["hits"]["gsm8k"]["with"]),
        "prepend_log_vs_b3_filler_gsm8k": (trained_results["rl_prepend_log"]["hits"]["gsm8k"]["with"], b3_ev["hits"]["gsm8k"]["with"]),
        "prepend_brier_vs_b2_3b_nothought_gsm8k": (trained_results["rl_prepend_brier"]["hits"]["gsm8k"]["with"], b2_ev["hits"]["gsm8k"]["no"]),
        "prepend_log_vs_b2_3b_nothought_gsm8k": (trained_results["rl_prepend_log"]["hits"]["gsm8k"]["with"], b2_ev["hits"]["gsm8k"]["no"]),
        "prepend_brier_vs_b5_sft_gsm8k": (trained_results["rl_prepend_brier"]["hits"]["gsm8k"]["with"], trained_results["B5_gold_sft"]["hits"]["gsm8k"]["with"]),
        "prepend_brier_vs_b5_sft_ood_ptr": (trained_results["rl_prepend_brier"]["hits"]["ood_pointer"]["with"], trained_results["B5_gold_sft"]["hits"]["ood_pointer"]["with"]),
        "prepend_brier_vs_b5_sft_ood_arith": (trained_results["rl_prepend_brier"]["hits"]["ood_mod_arith"]["with"], trained_results["B5_gold_sft"]["hits"]["ood_mod_arith"]["with"]),
        "prepend_brier_vs_b5_sft_cloze": (trained_results["rl_prepend_brier"]["hits"]["cloze"]["with"], trained_results["B5_gold_sft"]["hits"]["cloze"]["with"]),
        "prepend_brier_vs_rlp_inline_cloze": (trained_results["rl_prepend_brier"]["hits"]["cloze"]["with"], trained_results["rl_inline_log"]["hits"]["cloze"]["with"]),
        "prepend_log_vs_rlp_inline_cloze": (trained_results["rl_prepend_log"]["hits"]["cloze"]["with"], trained_results["rl_inline_log"]["hits"]["cloze"]["with"]),
        "prepend_brier_vs_zs_15b_gsm8k": (trained_results["rl_prepend_brier"]["hits"]["gsm8k"]["with"], zs_ev["hits"]["gsm8k"]["with"]),
        "prepend_log_vs_zs_15b_gsm8k": (trained_results["rl_prepend_log"]["hits"]["gsm8k"]["with"], zs_ev["hits"]["gsm8k"]["with"]),
    }
    mcnemar_out: dict[str, Any] = {}
    for k, (ha, hb) in pairs.items():
        r = mcnemar_exact(ha, hb)
        r["p_bonf12"] = min(1.0, r["p_raw"] * 12.0)
        mcnemar_out[k] = r

    # Strip raw bitstrings and private pareto arrays
    def _clean(ev_d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ev_d.items() if k not in ("hits", "_pareto_inputs")}

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-020",
        "base_model": args.base_model,
        "ceiling_model": args.ceiling_3b,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "flops_accounting": {
            "base_15b_params": base_params,
            "ceiling_3b_params": c_params,
            "param_ratio_vs_b2": param_ratio,
            "thought_len": args.thought_len,
            "avg_gsm8k_prompt_len": avg_prompt_len,
        },
        "baselines": {
            "B2_3B": _clean(b2_ev),
            "B3_filler_15b": _clean(b3_ev),
            "zs_prepend_15b": _clean(zs_ev),
        },
        "trained_arms": {k: _clean(v) for k, v in trained_results.items()},
        "arms": [{"arm": k, **_clean(v)} for k, v in trained_results.items()],
        "mcnemar_bonf12": mcnemar_out,
        "decision": {"verdict": "DIAGNOSTIC_COMPLETE"},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-020 COMPLETE in {elapsed/60:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-020: H1 Transfer (vs B5 SFT), B3 Filler Control, & Adaptive FLOPs Pareto.")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--ceiling-3b", default="Qwen/Qwen2.5-3B")
    p.add_argument("--thought-len", type=int, default=96)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--rl-steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--sft-batch-size", type=int, default=8)
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-eval", type=int, default=300)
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
    run_exp020(parse_args())
