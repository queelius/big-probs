#!/usr/bin/env python3
"""EXP-057: Raw-Corpus Ephemeral Prepended RL-on-NTP vs. Inline RL vs. Fixed-Replay SFT vs. Continued NTP.

Codex #2 experiment testing whether Track 1's placement law (EXP-024/055) and full-weight transfer
advantage (EXP-049) survive OUTSIDE math QA continuations — on raw, unlabeled, source-disjoint Python
code windows evaluated in exact Bits-Per-Byte (BPB) with format-matched thought swaps and cross-domain
no-thought retention (Cloze-50 + GSM8K-100) + final-layer representation drift.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    INLINE_CLOSE,
    INLINE_OPEN,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    assemble_sequence,
    compute_ntp_loss_multitoken,
    evaluate_multitoken_continuation_logits,
    load_gsm8k_split,
    sample_thoughts_cached,
    sequence_nll_from_logits,
)
from scripts.exp018_gsm8k_15b_kl_prepend import (
    THOUGHT_CUE_CLOZE,
    evaluate_exp018_gsm8k_and_cloze,
)
from scripts.exp047_h1_b5_sft_vs_onpolicy_rl_transfer import (
    compute_representation_drift,
    extract_last_token_hidden_states,
)
from scripts.exp049_h1_fullft_sft_vs_rl_transfer import (
    rl_fullft_step_with_ref_model,
    sft_fullft_step,
)
from track2_h2.exp031_real_mbpp_external_h2 import load_mbpp_tasks

RAW_CODE_THOUGHT_CUE = "\n# Brief plan for the next Python lines:\n# "


def build_raw_code_windows(
    tasks: list[Any],
    tokenizer: Any,
    *,
    target_tokens: int = 16,
    min_total_tokens: int = 28,
) -> list[dict[str, Any]]:
    """Build source-deduplicated raw Python continuation windows with exact UTF-8 byte counts."""
    seen_hashes: set[str] = set()
    windows: list[dict[str, Any]] = []
    for t in tasks:
        src = (t.ref_code or "").strip()
        if not src:
            continue
        h = hashlib.sha256(src.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ids = tokenizer.encode(src, add_special_tokens=False)
        if len(ids) < min_total_tokens:
            continue
        cut = max(12, min(len(ids) - target_tokens, int(0.55 * len(ids))))
        prefix_ids = ids[:cut]
        target_ids = ids[cut : cut + target_tokens]
        if len(target_ids) < 4:
            continue
        prefix_str = tokenizer.decode(prefix_ids, skip_special_tokens=False)
        target_str = tokenizer.decode(target_ids, skip_special_tokens=False)
        n_bytes = max(1, len(target_str.encode("utf-8")))
        thought_prompt_ids = tokenizer.encode(prefix_str + RAW_CODE_THOUGHT_CUE, add_special_tokens=False)
        windows.append({
            "task_id": int(t.task_id),
            "prefix_ids": prefix_ids,
            "target_ids": target_ids,
            "thought_prompt_ids": thought_prompt_ids,
            "prefix_str": prefix_str,
            "target_bytes": n_bytes,
        })
    return windows


def seq_nlls_to_bpb(seq_nlls: list[float], target_bytes: list[int]) -> float:
    """Exact corpus Bits-Per-Byte: total_nats / (ln(2) * total_bytes)."""
    tot_nats = float(sum(seq_nlls))
    tot_bytes = max(1, int(sum(target_bytes)))
    return float(tot_nats / (math.log(2.0) * tot_bytes))


@torch.no_grad()
def score_windows_nothought_nlls(
    model: nn.Module,
    windows: list[dict[str, Any]],
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> list[float]:
    model.eval()
    model.config.use_cache = True
    prefixes = [w["prefix_ids"] for w in windows]
    targets = [w["target_ids"] for w in windows]
    logits, tgts, tmask = evaluate_multitoken_continuation_logits(
        model, prefixes, targets, pad_id, device, chunk_size=batch_size
    )
    return [float(x) for x in sequence_nll_from_logits(logits, tgts, tmask).cpu().tolist()]


@torch.no_grad()
def evaluate_raw_code_and_transfer(
    model: nn.Module,
    tokenizer: Any,
    eval_windows: list[dict[str, Any]],
    gsm_test: list[Any],
    cloze_tok: list[tuple[list[int], list[int], int]],
    drift_prompts: list[str],
    *,
    thought_position: str | None,
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    h_ref: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate raw code BPB (no/with/swap/trunc), unseen Cloze-50 + GSM8K-100 no-thought, and hidden-state drift."""
    model.eval()
    model.config.use_cache = True
    t_bytes = [w["target_bytes"] for w in eval_windows]
    no_nlls = score_windows_nothought_nlls(model, eval_windows, pad_id, device, batch_size=16)
    no_bpb = seq_nlls_to_bpb(no_nlls, t_bytes)

    code_metrics: dict[str, Any] = {
        "n_windows": len(eval_windows),
        "total_target_bytes": int(sum(t_bytes)),
        "no_thought_bpb": no_bpb,
        "no_thought_mean_nll": float(np.mean(no_nlls)),
    }

    if thought_position is not None:
        t_prompts = [w["thought_prompt_ids"] for w in eval_windows]
        prefixes = [w["prefix_ids"] for w in eval_windows]
        targets = [w["target_ids"] for w in eval_windows]
        thoughts: list[list[int]] = []
        for s in range(0, len(t_prompts), 16):
            t_ids = sample_thoughts_cached(
                model, t_prompts[s : s + 16], gen_suffix_ids=[], thought_len=thought_len,
                group_size=1, pad_id=pad_id, device=device, temperature=0.0, greedy=True,
            )
            for i in range(t_ids.shape[0]):
                thoughts.append(t_ids[i, 0].tolist())

        with_seqs = [assemble_sequence(p, tl, open_ids, close_ids, thought_position) for p, tl in zip(prefixes, thoughts)]
        swapped = [thoughts[(i + 1) % len(thoughts)] for i in range(len(thoughts))]
        swap_seqs = [assemble_sequence(p, tl, open_ids, close_ids, thought_position) for p, tl in zip(prefixes, swapped)]
        half = max(1, thought_len // 2)
        trunc_seqs = [assemble_sequence(p, tl[:half], open_ids, close_ids, thought_position) for p, tl in zip(prefixes, thoughts)]

        def _bpb(seqs: list[list[int]]) -> float:
            lg, tg, tm = evaluate_multitoken_continuation_logits(model, seqs, targets, pad_id, device, chunk_size=16)
            return seq_nlls_to_bpb([float(x) for x in sequence_nll_from_logits(lg, tg, tm).cpu().tolist()], t_bytes)

        w_bpb = _bpb(with_seqs)
        sw_bpb = _bpb(swap_seqs)
        tr_bpb = _bpb(trunc_seqs)
        code_metrics.update({
            "with_thought_bpb": w_bpb,
            "swap_thought_bpb": sw_bpb,
            "trunc_thought_bpb": tr_bpb,
            "delta_bpb_vs_nothought": no_bpb - w_bpb,
            "delta_bpb_swap": sw_bpb - w_bpb,
            "delta_bpb_trunc": tr_bpb - w_bpb,
        })

    # Unseen cross-domain no-thought preservation (Cloze-50 + GSM8K-100)
    ev_gc = evaluate_exp018_gsm8k_and_cloze(
        model, tokenizer, gsm_test, cloze_tok,
        thought_position=None, open_ids=[], close_ids=[], thought_len=0,
        pad_id=pad_id, device=device, batch_size=16,
    )
    h_cur = extract_last_token_hidden_states(model, tokenizer, drift_prompts, device, batch_size=16)
    drift = compute_representation_drift(h_ref, h_cur, top_k=16) if h_ref is not None else {}

    return {
        "raw_code_eval": code_metrics,
        "unseen_cloze_50": ev_gc["cloze"],
        "unseen_gsm8k_100": ev_gc["gsm8k"],
        "nontarget_drift": drift,
    }, h_cur


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-057: Raw-Corpus Prepended RL-on-NTP vs Inline RL vs Replay SFT vs NTP")
    ap.add_argument("--seed", type=int, default=2057)
    ap.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--thought-len", type=int, default=64)
    ap.add_argument("--lr-rl", type=float, default=1e-5)
    ap.add_argument("--lr-sft", type=float, default=2e-5)
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp057")
    args = ap.parse_args()

    t_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mbpp_cache = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    gsm_cache = Path(os.environ.get("GSM8K_CACHE", "/tmp/gsm8k_cache"))
    all_tasks = load_mbpp_tasks(mbpp_cache, limit=600, min_tests=3)
    gsm_test = load_gsm8k_split("test", gsm_cache, limit=100)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.base_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pad_id = int(ptok.pad_token_id)
    inline_open_ids = ptok.encode(INLINE_OPEN, add_special_tokens=False)
    inline_close_ids = ptok.encode(INLINE_CLOSE, add_special_tokens=False)
    prepend_open_ids = ptok.encode(PREPEND_OPEN, add_special_tokens=False)
    prepend_close_ids = ptok.encode(PREPEND_CLOSE, add_special_tokens=False)

    # Strictly source-disjoint splits (dev selector [0:100], train [100:400], unseen code eval [400:550])
    dev_wins = build_raw_code_windows(all_tasks[0:100], ptok)
    train_all = build_raw_code_windows(all_tasks[100:400], ptok)
    eval_all = build_raw_code_windows(all_tasks[400:550], ptok)

    cloze_tok = [
        (ptok.encode(p, add_special_tokens=False), ptok.encode(f"{p}{THOUGHT_CUE_CLOZE}", add_special_tokens=False), int(ptok.encode(t, add_special_tokens=False)[0]))
        for p, t in CLOZE_ITEMS
    ]
    drift_prompts = [p for p, _ in CLOZE_ITEMS] + [it.prompt for it in gsm_test[:40]]

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def _reset_full() -> None:
        model.load_state_dict(base_state_cpu, strict=True)

    # Freeze hard-window BPB threshold strictly on dev split (40th percentile -> top 60% hardest windows)
    dev_nlls = score_windows_nothought_nlls(model, dev_wins, pad_id, device)
    dev_bpbs = [nll / (math.log(2.0) * w["target_bytes"]) for nll, w in zip(dev_nlls, dev_wins)]
    tau_bpb = float(np.percentile(dev_bpbs, 40.0))

    tr_nlls = score_windows_nothought_nlls(model, train_all, pad_id, device)
    ev_nlls = score_windows_nothought_nlls(model, eval_all, pad_id, device)
    train_hard = [w for w, nll in zip(train_all, tr_nlls) if (nll / (math.log(2.0) * w["target_bytes"])) >= tau_bpb]
    eval_hard = [w for w, nll in zip(eval_all, ev_nlls) if (nll / (math.log(2.0) * w["target_bytes"])) >= tau_bpb]
    print(f"Frozen dev tau_bpb={tau_bpb:.3f} | train_hard={len(train_hard)}/{len(train_all)} | eval_hard={len(eval_hard)}/{len(eval_all)}", flush=True)

    # Build fixed-replay SFT pool from frozen base best-of-G winning thoughts (off-policy replay control!)
    print("::clab::phase build_fixed_replay_pool", flush=True)
    replay_pool: list[tuple[list[int], list[int], list[int], list[int]]] = []
    with torch.no_grad():
        for s in range(0, len(train_hard), 8):
            sub = train_hard[s : s + 8]
            t_ids = sample_thoughts_cached(
                model, [w["thought_prompt_ids"] for w in sub], gen_suffix_ids=[],
                thought_len=args.thought_len, group_size=args.group_size,
                pad_id=pad_id, device=device, temperature=0.8, greedy=False,
            )
            c_seqs, c_tgts = [], []
            for b, w in enumerate(sub):
                for g in range(args.group_size):
                    c_seqs.append(assemble_sequence(w["prefix_ids"], t_ids[b, g].tolist(), prepend_open_ids, prepend_close_ids, "prepend"))
                    c_tgts.append(w["target_ids"])
            lg, tg, tm = evaluate_multitoken_continuation_logits(model, c_seqs, c_tgts, pad_id, device, chunk_size=8)
            nlls = sequence_nll_from_logits(lg, tg, tm).view(len(sub), args.group_size)
            best_g = nlls.argmin(dim=-1).tolist()
            for b, w in enumerate(sub):
                replay_pool.append((w["thought_prompt_ids"], t_ids[b, best_g[b]].tolist(), w["prefix_ids"], w["target_ids"]))

    # Arm 1: base_zero_shot
    print("::clab::phase arm base_zero_shot", flush=True)
    base_res, h_ref = evaluate_raw_code_and_transfer(
        model, ptok, eval_hard, gsm_test, cloze_tok, drift_prompts,
        thought_position="prepend", open_ids=prepend_open_ids, close_ids=prepend_close_ids,
        thought_len=args.thought_len, pad_id=pad_id, device=device,
    )
    results_out: dict[str, Any] = {"base_zero_shot": base_res}

    # Arm 2: continued_ntp (matched step count, zero thought tokens)
    print("::clab::phase arm continued_ntp", flush=True)
    _reset_full()
    model.gradient_checkpointing_enable()
    torch.manual_seed(args.seed + 1)
    rng_ntp = random.Random(args.seed + 1)
    opt_ntp = torch.optim.AdamW(model.parameters(), lr=args.lr_rl, weight_decay=0.01)
    for _ in range(args.steps):
        batch = [rng_ntp.choice(train_hard) for _ in range(args.batch_size)]
        model.train()
        model.config.use_cache = False
        opt_ntp.zero_grad(set_to_none=True)
        loss = compute_ntp_loss_multitoken(model, [w["prefix_ids"] for w in batch], [w["target_ids"] for w in batch], pad_id, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ntp.step()
    model.gradient_checkpointing_disable()
    del opt_ntp
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results_out["continued_ntp"], _ = evaluate_raw_code_and_transfer(
        model, ptok, eval_hard, gsm_test, cloze_tok, drift_prompts,
        thought_position=None, open_ids=[], close_ids=[], thought_len=0,
        pad_id=pad_id, device=device, h_ref=h_ref,
    )
    print("::clab::progress 1/4", flush=True)

    # Arm 3: sft_replay_prepend_raw (fixed-replay off-policy SFT in matched prepend format)
    print("::clab::phase arm sft_replay_prepend_raw", flush=True)
    _reset_full()
    model.gradient_checkpointing_enable()
    torch.manual_seed(args.seed + 2)
    rng_sft = random.Random(args.seed + 2)
    opt_sft = torch.optim.AdamW(model.parameters(), lr=args.lr_sft, weight_decay=0.01)
    for _ in range(args.steps):
        batch = [rng_sft.choice(replay_pool) for _ in range(args.batch_size)]
        sft_fullft_step(
            model, opt_sft, [x[0] for x in batch], [x[1] for x in batch],
            [x[2] for x in batch], [x[3] for x in batch],
            thought_position="prepend", open_ids=prepend_open_ids, close_ids=prepend_close_ids,
            pad_id=pad_id, device=device,
        )
    model.gradient_checkpointing_disable()
    del opt_sft
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results_out["sft_replay_prepend_raw"], _ = evaluate_raw_code_and_transfer(
        model, ptok, eval_hard, gsm_test, cloze_tok, drift_prompts,
        thought_position="prepend", open_ids=prepend_open_ids, close_ids=prepend_close_ids,
        thought_len=args.thought_len, pad_id=pad_id, device=device, h_ref=h_ref,
    )
    print("::clab::progress 2/4", flush=True)

    # Arms 4 & 5: Full-parameter on-policy RL-on-NTP (inline vs prepend)
    ref_model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    for arm_idx, (arm_name, pos, o_ids, c_ids) in enumerate([
        ("rl_inline_raw_ntp", "inline", inline_open_ids, inline_close_ids),
        ("rl_prepend_raw_ntp", "prepend", prepend_open_ids, prepend_close_ids),
    ], start=3):
        print(f"::clab::phase arm {arm_name}", flush=True)
        _reset_full()
        model.gradient_checkpointing_enable()
        torch.manual_seed(args.seed + arm_idx)
        rng_rl = random.Random(args.seed + arm_idx)
        opt_rl = torch.optim.AdamW(model.parameters(), lr=args.lr_rl, weight_decay=0.01)

        # Inline vs prepend RL using explicit thought_position parameter
        for step in range(1, args.steps + 1):
            batch = [rng_rl.choice(train_hard) for _ in range(args.batch_size)]
            if pos == "prepend":
                rl_fullft_step_with_ref_model(
                    model, ref_model, opt_rl,
                    [w["thought_prompt_ids"] for w in batch], [w["prefix_ids"] for w in batch], [w["target_ids"] for w in batch],
                    open_ids=o_ids, close_ids=c_ids, thought_len=args.thought_len, group_size=args.group_size,
                    pad_id=pad_id, device=device, chunk_size=4,
                )
            else:
                # Inline placement: pass inline_open/close via local assembly helper
                from phase1_pilot.rl.grpo import compute_dapo_pg_loss, compute_dr_grpo_advantages
                from phase1_pilot.rl.rewards import compute_reward
                from scripts.exp016_gsm8k_prepend_vs_rlp import _pad_left, recompute_thought_logprobs_chunked
                from scripts.exp018_gsm8k_15b_kl_prepend import schulman_k3_kl
                import torch.nn.functional as F

                tp_b = [w["thought_prompt_ids"] for w in batch]
                ep_b = [w["prefix_ids"] for w in batch]
                tg_b = [w["target_ids"] for w in batch]
                bsz = len(ep_b)
                model.eval(); model.config.use_cache = True
                t_ids = sample_thoughts_cached(model, tp_b, [], args.thought_len, args.group_size, pad_id, device, 0.8, False)
                c_seqs = [assemble_sequence(ep_b[b], t_ids[b, g].tolist(), o_ids, c_ids, "inline") for b in range(bsz) for g in range(args.group_size)]
                c_tgts = [tg_b[b] for b in range(bsz) for _ in range(args.group_size)]
                with torch.no_grad():
                    old_lp = recompute_thought_logprobs_chunked(model, tp_b, [], t_ids, pad_id, device, 0.8, 4)
                    ref_lp = recompute_thought_logprobs_chunked(ref_model, tp_b, [], t_ids, pad_id, device, 0.8, 4)
                    ref_no, t_t, t_m = evaluate_multitoken_continuation_logits(ref_model, ep_b, tg_b, pad_id, device, 4)
                    w_lg, _, _ = evaluate_multitoken_continuation_logits(model, c_seqs, c_tgts, pad_id, device, 4)
                    rews = compute_reward(w_lg.view(bsz, args.group_size, t_t.shape[1], -1), ref_no, t_t, "R2_log", 5.0, t_m)
                    advs = compute_dr_grpo_advantages(rews)
                    active = rews.std(dim=-1, unbiased=False) > 1e-8
                model.train(); model.config.use_cache = False; opt_rl.zero_grad(set_to_none=True)
                flat_s = [tp_b[b] + t_ids[b, g].tolist()[:-1] for b in range(bsz) for g in range(args.group_size)]
                flat_t = t_ids.reshape(bsz * args.group_size, args.thought_len)
                flat_o = old_lp.detach().reshape(bsz * args.group_size, args.thought_len)
                flat_r = ref_lp.detach().reshape(bsz * args.group_size, args.thought_len)
                flat_a = advs.reshape(bsz * args.group_size)
                flat_ac = active[:, None].expand(bsz, args.group_size).reshape(bsz * args.group_size)
                n_act = max(1, int(active.sum().item()) * args.group_size)
                tot_r = bsz * args.group_size
                for s in range(0, tot_r, 4):
                    e = min(tot_r, s + 4)
                    inp, msk = _pad_left(flat_s[s:e], pad_id, device)
                    pid = (msk.cumsum(dim=1) - 1).clamp(min=0)
                    lg = model(input_ids=inp, attention_mask=msk, position_ids=pid, use_cache=False).logits[:, -args.thought_len:, :].float() / 0.8
                    sn = F.log_softmax(lg, dim=-1).gather(-1, flat_t[s:e].unsqueeze(-1)).squeeze(-1)
                    sm = flat_ac[s:e, None].expand(e - s, args.thought_len)
                    spg, _ = compute_dapo_pg_loss(sn.unsqueeze(1), flat_o[s:e].unsqueeze(1), flat_a[s:e].unsqueeze(1), sm.unsqueeze(1), args.thought_len, 0.2, 0.28, n_act)
                    skl = schulman_k3_kl(sn, flat_r[s:e]).mean()
                    (spg + (float(e - s) / tot_r * 0.04) * skl).backward()
                (0.2 * compute_ntp_loss_multitoken(model, ep_b, tg_b, pad_id, device)).backward()
                bg = rews.argmax(dim=-1).tolist()
                b_lg, b_t, b_m = evaluate_multitoken_continuation_logits(model, [c_seqs[b * args.group_size + bg[b]] for b in range(bsz)], tg_b, pad_id, device, 4)
                (0.2 * sequence_nll_from_logits(b_lg, b_t, b_m).mean()).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_rl.step()

        model.gradient_checkpointing_disable()
        del opt_rl
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        results_out[arm_name], _ = evaluate_raw_code_and_transfer(
            model, ptok, eval_hard, gsm_test, cloze_tok, drift_prompts,
            thought_position=pos, open_ids=o_ids, close_ids=c_ids,
            thought_len=args.thought_len, pad_id=pad_id, device=device, h_ref=h_ref,
        )
        print(f"::clab::progress {arm_idx}/4", flush=True)

    del ref_model
    gc.collect()

    for aname, aval in results_out.items():
        rc = aval["raw_code_eval"]
        dr = aval.get("nontarget_drift") or {}
        print(
            f"  [{aname:24s}] code_noBPB={rc['no_thought_bpb']:.3f} withBPB={rc.get('with_thought_bpb', float('nan')):.3f} "
            f"Δswap={rc.get('delta_bpb_swap', 0.0):+.3f} | clz={aval['unseen_cloze_50']['no_thought_acc']*100:4.1f}% "
            f"gsm={aval['unseen_gsm8k_100']['no_thought_em']*100:4.1f}% | relL2={dr.get('mean_rel_l2_drift', 0.0):.4f}",
            flush=True,
        )

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp057_raw_corpus_prepend_rl_ntp",
        "exp_id": "EXP-057",
        "arms": [],
        "decision": {"verdict": "EXP057_SHARD_COMPLETE"},
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "hard_window_manifest": {
            "dev_tau_bpb": tau_bpb,
            "n_dev": len(dev_wins),
            "n_train_hard": len(train_hard),
            "n_eval_hard": len(eval_hard),
        },
        "results": results_out,
    }
    out_path = out_dir / f"exp057_raw_corpus_rl_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-057 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
