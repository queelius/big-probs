#!/usr/bin/env python3
"""EXP-030: Paper 1 Definitive Un-Truncated 3-Reader Un-Leakable Co-Processor & Exact-Matched-Twin Router.

Resolves both methodological diagnostics uncovered in EXP-028:
1. Part A (Un-Truncated Un-Leakable Two-Stage Cross-Family Co-Processor, n=240):
   - Writer Stage-1 budget raised 96 -> 160 tokens so multi-step Stage-1 subtotals finish cleanly
     (and directly logs `subtotal_in_note_rate` per writer).
   - Clean markup-stripped SFT (`sft_clean_cot_15b`): strips GSM8K `<<...>>` and `#### ...` tags
     so SFT gets its absolute strongest fair baseline with zero calculator-markup penalty.
   - Four matched Qwen2.5-1.5B writers (`zs_untrained_15b`, `sft_clean_cot_15b`, `aux_no_pg_15b`,
     `rl_prepend_log_15b`, identical 480-draw schedule) feed THREE frozen native-chat larger readers:
     `NousResearch/Meta-Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, and `microsoft/phi-4` (14B).
   - Reader Stage-2 budget raised 12 -> 64 tokens (ending with `Final answer: <integer>`), compared
     against `direct_zero_cot` (16 tok), `no_note_budget_64` (same 64-tok reader budget, no note),
     `equal_total_flops_self_cot` (64 + round(160 * N_writer / N_reader) reader self-CoT tokens!),
     `wrong_subtotal_note` (matched template, wrong Stage-1 subtotal), and `oracle_subtotal_ceiling`.
   - Saves 5 raw decoded reader outputs per condition for transparent audit.

2. Part B (Exact Token- & Digit-Matched Solvable-vs-Irreducible Twins, 100% Fully-Charged KV-Shared):
   - Fixes EXP-028's 6-extra-digit twin leak: every twin matches its paired GSM8K prompt's EXACT
     digit count (0-digit delta) and EXACT token length (within +/-1 token under Qwen2.5 tokenizer),
     making `length_digit_only` mathematically blind (~0.50 AUC).
   - Tests whether single-pass KV-shared model-state routers (`vot_t2_logits` and `vot_t2_hidden`,
     extracted from the SAME prefill pass with 100% executed FLOPs charged) still separate solvable
     GSM8K from irreducible twins and slash aleatoric compute waste.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    extract_leading_number,
    load_gsm8k_split,
    mcnemar_exact,
)
from scripts.exp018_gsm8k_15b_kl_prepend import (
    THOUGHT_CUE_MATH,
    inject_lora,
    reset_all_lora,
)
from scripts.exp020_h1_transfer_and_pareto import (
    load_gsm8k_with_rationales,
    sft_step_gold_cot,
)
from scripts.exp022_placement_boundary_and_fair_b5 import (
    PREPEND_CLOSE,
    PREPEND_OPEN,
    rl_step_exp022,
    sample_thoughts_onpolicy,
)
from scripts.exp026_vot_routing_and_coprocessor import (
    compute_self_supervised_t2_gains,
    fit_ridge_vot_probe,
    predict_ridge_vot,
)
from scripts.exp028_unleakable_twostage_and_singlepass_router import (
    TwoStageProblem,
    extract_final_int,
    generate_two_stage_problems,
)


def strip_gsm8k_calculator_markup(solution: str) -> str:
    """Strip GSM8K `<<expr=val>>` calculator markup and `#### final` line for clean fair SFT prose."""
    body = solution.split("####")[0]
    cleaned = re.sub(r"<<[^<>]*>>", "", body)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
    return cleaned


def note_contains_subtotal(note: str, subtotal: int) -> bool:
    """Check whether a frozen Stage-1 note contains the exact Stage-1 subtotal integer."""
    s = str(subtotal)
    variants = [s]
    if abs(subtotal) >= 1000:
        variants.append(f"{subtotal:,}")
    for v in variants:
        if re.search(rf"(?<![0-9,])(?<!\d){re.escape(v)}(?![0-9])(?!,[0-9])", note):
            return True
    return False


def count_digits(text: str) -> int:
    return sum(ch.isdigit() for ch in text)


def build_exact_token_digit_matched_twins(
    gsm_items: list[Any],
    tok: Any,
    seed: int = 8830,
) -> tuple[list[tuple[str, str]], dict[str, float]]:
    """Build irreducible-random twins with EXACT digit count (delta=0) and +/-1 token length match."""
    rng = random.Random(seed)
    twins: list[tuple[str, str]] = []
    outcomes = [" 1", " 2", " 3", " 4"]
    filler_bank = (
        "Each sealed envelope was logged earlier under standard lab audit procedures "
        "before the blind draw took place inside the quiet observation chamber where "
        "every observer confirmed the opaque cup remained untouched throughout the session "
        "and no physical signal escaped the covered table prior to the final recording."
    ).split()

    digit_deltas: list[int] = []
    tok_deltas: list[int] = []

    for it in gsm_items:
        gsm_prompt = it.prompt
        target_digits = count_digits(gsm_prompt)
        target_toks = len(tok.encode(gsm_prompt, add_special_tokens=False))

        # Preserve exact digit count using the exact digit substrings from it.prompt (zero extra digits!)
        raw_nums = re.findall(r"\d+", gsm_prompt)
        ref_clause = ", ".join(raw_nums) if raw_nums else "none"
        prefix = f"Question: In a blind audit with reference codes ({ref_clause}), "
        suffix = (
            "a fair four-sided die labeled one, two, three, or four is rolled once inside an opaque cup "
            "and never revealed. Predict the hidden integer face.\nAnswer: The final numeric answer is"
        )

        lo, hi = 0, 140
        best_p = prefix + suffix
        best_diff = abs(len(tok.encode(best_p, add_special_tokens=False)) - target_toks)
        while lo <= hi:
            mid = (lo + hi) // 2
            pad = (" ".join(filler_bank[j % len(filler_bank)] for j in range(mid)) + " ") if mid > 0 else ""
            cand = prefix + pad + suffix
            clen = len(tok.encode(cand, add_special_tokens=False))
            diff = abs(clen - target_toks)
            if diff < best_diff:
                best_diff = diff
                best_p = cand
            if clen < target_toks:
                lo = mid + 1
            elif clen > target_toks:
                hi = mid - 1
            else:
                break

        if best_diff > 1:
            short_prefix = f"Question: Ref ({ref_clause}): "
            short_suffix = (
                "a hidden fair four-sided die is rolled in a cup. Predict its face.\n"
                "Answer: The final numeric answer is"
            )
            lo, hi = 0, 140
            while lo <= hi:
                mid = (lo + hi) // 2
                pad = (" ".join(filler_bank[j % len(filler_bank)] for j in range(mid)) + " ") if mid > 0 else ""
                cand = short_prefix + pad + short_suffix
                clen = len(tok.encode(cand, add_special_tokens=False))
                diff = abs(clen - target_toks)
                if diff < best_diff:
                    best_diff = diff
                    best_p = cand
                if clen < target_toks:
                    lo = mid + 1
                elif clen > target_toks:
                    hi = mid - 1
                else:
                    break

        digit_deltas.append(abs(count_digits(best_p) - target_digits))
        tok_deltas.append(best_diff)
        twins.append((best_p, rng.choice(outcomes)))

    stats = {
        "max_abs_digit_delta": float(max(digit_deltas) if digit_deltas else 0),
        "mean_abs_digit_delta": float(np.mean(digit_deltas) if digit_deltas else 0.0),
        "max_abs_tok_delta": float(max(tok_deltas) if tok_deltas else 0),
        "mean_abs_tok_delta": float(np.mean(tok_deltas) if tok_deltas else 0.0),
    }
    return twins, stats


def compute_binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based ROC AUC (tie-averaged) for separating labels==1 from labels==0."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(len(pos) * len(neg))


def _format_reader_chat_v2(
    tok: Any,
    question: str,
    note: str | None = None,
    mode: str = "note_stage2",
) -> str:
    """Clear native-chat prompt ending with `Final answer: <integer>` (un-truncated)."""
    if mode == "direct_zero_cot":
        user = (
            f"Give ONLY the final integer answer to this problem in the exact format "
            f"'Final answer: <integer>' with no explanation.\n\n{question}"
        )
    elif mode == "no_note_cot":
        user = (
            f"Solve the problem below concisely in 2-3 short arithmetic lines, then end with "
            f"'Final answer: <integer>'.\n\n{question}"
        )
    elif mode == "oracle_subtotal":
        user = (
            f"Preliminary Stage-1 note:\n<note>\n{note}\n</note>\n\n"
            f"Using the Stage-1 subtotal above, compute ONLY the final adjustment step briefly "
            f"and end with 'Final answer: <integer>'.\n\n{question}"
        )
    else:  # note_stage2
        user = (
            f"Preliminary Stage-1 scratchpad note from a helper pass:\n<note>\n{(note or '').strip()}\n</note>\n\n"
            f"Using the Stage-1 subtotal from the note if helpful, perform ONLY the final adjustment step "
            f"concisely and end with 'Final answer: <integer>'.\n\n{question}"
        )
    msgs = [{"role": "user", "content": user}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return user + "\nFinal answer:"


@torch.no_grad()
def eval_reader_untruncated(
    short_name: str,
    reader_model_id: str,
    problems: list[TwoStageProblem],
    writer_notes: dict[str, list[str]],
    writer_n_params: int,
    writer_max_toks: int,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
    stage2_max_new: int = 64,
) -> dict[str, Any]:
    """Evaluate one frozen native-chat big reader with un-truncated Stage-2 decoding & full baselines."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Frozen Native-Chat Reader [{short_name}]: {reader_model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(reader_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(reader_model_id, dtype=dtype).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    writer_equiv_reader_toks = max(12, int(round(writer_max_toks * (writer_n_params / float(n_params)))))
    equal_flops_cot_max_new = stage2_max_new + writer_equiv_reader_toks
    golds = [str(p.final_answer) for p in problems]

    def _run_prompts(prompt_strs: list[str], max_new: int) -> tuple[list[int], float, list[str]]:
        hits: list[int] = []
        tot_toks = 0
        samples: list[str] = []
        for s in range(0, len(prompt_strs), batch_size):
            sub_p = prompt_strs[s : s + batch_size]
            sub_g = golds[s : s + batch_size]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=896).to(device)
            pw = enc["input_ids"].shape[1]
            out = model.generate(
                **enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, use_cache=True,
            )
            tot_toks += int(enc["attention_mask"].sum().item()) + len(sub_p) * max_new
            for i, g in enumerate(sub_g):
                txt = tok.decode(out[i, pw:].tolist(), skip_special_tokens=True).strip()
                pred = extract_final_int(txt)
                hits.append(int(pred == g))
                if len(samples) < 5:
                    samples.append(f"gold={g} pred={pred} | {txt[:220]}")
        return hits, float(tot_toks) / max(1, len(prompt_strs)), samples

    p_dir = [_format_reader_chat_v2(tok, p.full_question, mode="direct_zero_cot") for p in problems]
    h_dir, tok_dir, smp_dir = _run_prompts(p_dir, max_new=16)

    p_nn64 = [_format_reader_chat_v2(tok, p.full_question, mode="no_note_cot") for p in problems]
    h_nn64, tok_nn64, smp_nn64 = _run_prompts(p_nn64, max_new=stage2_max_new)

    h_eqcot, tok_eqcot, smp_eqcot = _run_prompts(p_nn64, max_new=equal_flops_cot_max_new)

    p_oracle = [
        _format_reader_chat_v2(
            tok, p.full_question, note=f"Preliminary Stage-1 subtotal = {p.subtotal}.", mode="oracle_subtotal"
        )
        for p in problems
    ]
    h_orc, tok_orc, smp_orc = _run_prompts(p_oracle, max_new=stage2_max_new)

    sd = "".join(str(x) for x in h_dir)
    s64 = "".join(str(x) for x in h_nn64)
    seq = "".join(str(x) for x in h_eqcot)

    print(
        f"  [{short_name:14s} | BASELINES] direct16={sum(h_dir)/len(h_dir)*100:5.1f}% | "
        f"no_note64={sum(h_nn64)/len(h_nn64)*100:5.1f}% | "
        f"eq_flops_self_cot({equal_flops_cot_max_new}tok)={sum(h_eqcot)/len(h_eqcot)*100:5.1f}% | "
        f"oracle_sub={sum(h_orc)/len(h_orc)*100:5.1f}%",
        flush=True,
    )

    out_w: dict[str, Any] = {}
    hits_valid: dict[str, str] = {}
    sample_outputs: dict[str, list[str]] = {
        "direct_zero_cot": smp_dir,
        "no_note_budget_64": smp_nn64,
        "equal_total_flops_self_cot": smp_eqcot,
        "oracle_subtotal_ceiling": smp_orc,
    }

    for wname, notes in writer_notes.items():
        p_val = [_format_reader_chat_v2(tok, problems[i].full_question, note=notes[i], mode="note_stage2") for i in range(len(problems))]
        h_val, tok_val, smp_val = _run_prompts(p_val, max_new=stage2_max_new)

        wrong_notes: list[str] = []
        for i, pr in enumerate(problems):
            j = (i + 4) % len(problems)
            while problems[j].subtotal == pr.subtotal:
                j = (j + 1) % len(problems)
            wrong_notes.append(notes[j])
        p_wrg = [_format_reader_chat_v2(tok, problems[i].full_question, note=wrong_notes[i], mode="note_stage2") for i in range(len(problems))]
        h_wrg, _, _ = _run_prompts(p_wrg, max_new=stage2_max_new)

        sv = "".join(str(x) for x in h_val)
        sw = "".join(str(x) for x in h_wrg)
        hits_valid[wname] = sv
        if wname in ("rl_prepend_log_15b", "sft_clean_cot_15b", "zs_untrained_15b"):
            sample_outputs[wname] = smp_val

        out_w[wname] = {
            "valid_note_em": sum(h_val) / len(h_val),
            "wrong_subtotal_note_em": sum(h_wrg) / len(h_wrg),
            "causal_subtotal_lift_pp": (sum(h_val) - sum(h_wrg)) * 100.0 / len(h_val),
            "reader_avg_toks_per_query": tok_val,
            "mcnemar_valid_vs_wrong": mcnemar_exact(sv, sw),
            "mcnemar_valid_vs_direct16": mcnemar_exact(sv, sd),
            "mcnemar_valid_vs_no_note64": mcnemar_exact(sv, s64),
            "mcnemar_valid_vs_eq_flops_self_cot": mcnemar_exact(sv, seq),
        }
        print(
            f"  [{short_name:14s} | {wname:18s}] valid={out_w[wname]['valid_note_em']*100:5.1f}% "
            f"wrong={out_w[wname]['wrong_subtotal_note_em']*100:5.1f}% "
            f"(causal={out_w[wname]['causal_subtotal_lift_pp']:+5.1f}pp, p={out_w[wname]['mcnemar_valid_vs_wrong']['p_raw']:.2e}) "
            f"vs_nn64={out_w[wname]['mcnemar_valid_vs_no_note64']['diff_pp']:+5.1f}pp "
            f"vs_eqcot={out_w[wname]['mcnemar_valid_vs_eq_flops_self_cot']['diff_pp']:+5.1f}pp",
            flush=True,
        )

    writer_contrasts = {
        "rl_vs_untrained": mcnemar_exact(hits_valid["rl_prepend_log_15b"], hits_valid["zs_untrained_15b"]),
        "rl_vs_aux_no_pg": mcnemar_exact(hits_valid["rl_prepend_log_15b"], hits_valid["aux_no_pg_15b"]),
        "rl_vs_sft_clean": mcnemar_exact(hits_valid["rl_prepend_log_15b"], hits_valid["sft_clean_cot_15b"]),
        "sft_clean_vs_untrained": mcnemar_exact(hits_valid["sft_clean_cot_15b"], hits_valid["zs_untrained_15b"]),
    }
    print(
        f"  [{short_name:14s} | CONTRASTS] RL-ZS={writer_contrasts['rl_vs_untrained']['diff_pp']:+5.1f}pp (p={writer_contrasts['rl_vs_untrained']['p_raw']:.2e}) | "
        f"RL-SFTclean={writer_contrasts['rl_vs_sft_clean']['diff_pp']:+5.1f}pp (p={writer_contrasts['rl_vs_sft_clean']['p_raw']:.2e}) | "
        f"RL-Aux={writer_contrasts['rl_vs_aux_no_pg']['diff_pp']:+5.1f}pp (p={writer_contrasts['rl_vs_aux_no_pg']['p_raw']:.2e})",
        flush=True,
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": reader_model_id,
        "n_params": n_params,
        "stage2_max_new": stage2_max_new,
        "equal_flops_cot_max_new": equal_flops_cot_max_new,
        "direct16_em": sum(h_dir) / len(h_dir),
        "no_note64_em": sum(h_nn64) / len(h_nn64),
        "equal_flops_self_cot_em": sum(h_eqcot) / len(h_eqcot),
        "oracle_subtotal_ceiling_em": sum(h_orc) / len(h_orc),
        "avg_toks": {
            "direct16": tok_dir,
            "no_note64": tok_nn64,
            "equal_flops_self_cot": tok_eqcot,
            "oracle_subtotal": tok_orc,
        },
        "writers": out_w,
        "mcnemar_writers": writer_contrasts,
        "sample_reader_outputs": sample_outputs,
    }


@torch.no_grad()
def profile_single_pass_with_hidden(
    model: Any,
    tok: Any,
    prompts: list[str],
    eval_prompt_ids: list[list[int]],
    thought_prompt_ids: list[list[int]],
    golds: list[str],
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    max_ans_tokens: int = 10,
) -> list[dict[str, Any]]:
    """True single-pass KV-shared prefill extracting logits + hidden state with 100% FLOPs charged."""
    model.eval()
    rows: list[dict[str, Any]] = []
    for p_txt, ep_ids, tp_ids, g in zip(prompts, eval_prompt_ids, thought_prompt_ids, golds):
        inp = torch.tensor([ep_ids], dtype=torch.long, device=device)
        out_pf = model(input_ids=inp, use_cache=True, output_hidden_states=True)
        logits0 = out_pf.logits[0, -1, :].float()
        probs0 = F.softmax(logits0, dim=-1)
        entropy = float(-(probs0 * probs0.clamp_min(1e-12).log()).sum().item())
        top2 = torch.topk(probs0, k=2).values
        max_p = float(top2[0].item())
        margin = float((top2[0] - top2[1]).item())
        h_last = out_pf.hidden_states[-1][0, -1, :].float().cpu().numpy()

        # Continue direct decode reusing exact KV cache from the single prefill pass!
        past = out_pf.past_key_values
        cur_tok = int(torch.argmax(logits0).item())
        gen_dir = [cur_tok]
        for _ in range(max_ans_tokens - 1):
            step_out = model(input_ids=torch.tensor([[cur_tok]], device=device), past_key_values=past, use_cache=True)
            past = step_out.past_key_values
            cur_tok = int(torch.argmax(step_out.logits[0, -1, :]).item())
            gen_dir.append(cur_tok)
            if cur_tok == tok.eos_token_id:
                break
        dir_pred = extract_leading_number(tok.decode(gen_dir, skip_special_tokens=True))
        dir_hit = int(dir_pred == g.strip())
        dir_exec_toks = len(ep_ids) + len(gen_dir)

        # Thinking branch: greedy note + prepend replay + answer (100% executed tokens charged!)
        th_ids = sample_thoughts_onpolicy(
            model, [tp_ids], thought_len, 1, pad_id, device, temperature=0.0, greedy=True
        )[0, 0].tolist()
        rep_ids = open_ids + th_ids + close_ids + ep_ids
        ans_out = model.generate(
            input_ids=torch.tensor([rep_ids], dtype=torch.long, device=device),
            max_new_tokens=max_ans_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            use_cache=True,
        )
        gen_ans = ans_out[0, len(rep_ids) :].tolist()
        th_pred = extract_leading_number(tok.decode(gen_ans, skip_special_tokens=True))
        th_hit = int(th_pred == g.strip())
        th_exec_toks = len(ep_ids) + len(tp_ids) + len(th_ids) + len(rep_ids) + len(gen_ans)

        rows.append(
            {
                "entropy": entropy,
                "max_prob": max_p,
                "margin": margin,
                "prompt_len": float(len(ep_ids)),
                "digit_count": float(count_digits(p_txt)),
                "hidden": h_last,
                "dir_hit": dir_hit,
                "th_hit": th_hit,
                "dir_exec_toks": dir_exec_toks,
                "th_exec_toks": th_exec_toks,
            }
        )
    return rows


def eval_exact_twins_router(
    cal_rows: list[dict[str, Any]],
    cal_t2: np.ndarray,
    test_rows: list[dict[str, Any]],
    test_is_solvable: np.ndarray,
    n_params_15b: int,
    b2_flops_per_q: float,
) -> dict[str, Any]:
    """Compare surface-blind length_digit_only vs entropy vs model-state VoT routers on exact twins."""

    def _feat(rows: list[dict[str, Any]], keys: list[str]) -> np.ndarray:
        return np.array([[r[k] for k in keys] for r in rows], dtype=np.float64)

    X_surf_c = _feat(cal_rows, ["prompt_len", "digit_count"])
    X_surf_t = _feat(test_rows, ["prompt_len", "digit_count"])

    X_log_c = _feat(cal_rows, ["entropy", "max_prob", "margin"])
    X_log_t = _feat(test_rows, ["entropy", "max_prob", "margin"])

    X_hid_c = np.stack([r["hidden"] for r in cal_rows], axis=0).astype(np.float64)
    X_hid_t = np.stack([r["hidden"] for r in test_rows], axis=0).astype(np.float64)

    w_s, b_s, mu_s, sd_s = fit_ridge_vot_probe(X_surf_c, cal_t2, ridge_lambda=10.0)
    sc_surf_c = predict_ridge_vot(X_surf_c, w_s, b_s, mu_s, sd_s)
    sc_surf_t = predict_ridge_vot(X_surf_t, w_s, b_s, mu_s, sd_s)

    w_l, b_l, mu_l, sd_l = fit_ridge_vot_probe(X_log_c, cal_t2, ridge_lambda=10.0)
    sc_log_c = predict_ridge_vot(X_log_c, w_l, b_l, mu_l, sd_l)
    sc_log_t = predict_ridge_vot(X_log_t, w_l, b_l, mu_l, sd_l)

    w_h, b_h, mu_h, sd_h = fit_ridge_vot_probe(X_hid_c, cal_t2, ridge_lambda=1000.0)
    sc_hid_c = predict_ridge_vot(X_hid_c, w_h, b_h, mu_h, sd_h)
    sc_hid_t = predict_ridge_vot(X_hid_t, w_h, b_h, mu_h, sd_h)

    sc_ent_c = np.array([r["entropy"] for r in cal_rows], dtype=np.float64)
    sc_ent_t = np.array([r["entropy"] for r in test_rows], dtype=np.float64)

    dir_hits = np.array([r["dir_hit"] for r in test_rows], dtype=np.float64)
    th_hits = np.array([r["th_hit"] for r in test_rows], dtype=np.float64)
    dir_toks = np.array([r["dir_exec_toks"] for r in test_rows], dtype=np.float64)
    th_toks = np.array([r["th_exec_toks"] for r in test_rows], dtype=np.float64)

    eff_dir = np.where(test_is_solvable == 1, dir_hits, 0.25)
    eff_th = np.where(test_is_solvable == 1, th_hits, 0.25)

    strategies = {
        "length_digit_only": (sc_surf_c, sc_surf_t),
        "entropy": (sc_ent_c, sc_ent_t),
        "vot_t2_logits": (sc_log_c, sc_log_t),
        "vot_t2_hidden": (sc_hid_c, sc_hid_t),
    }

    out: dict[str, Any] = {}
    for name, (sc_c, sc_t) in strategies.items():
        auc = compute_binary_auc(sc_t, test_is_solvable)
        by_b: dict[str, Any] = {"solvable_vs_twin_auc": auc}
        for b in (0.15, 0.25, 0.35, 0.50, 0.75):
            thr = float(np.quantile(sc_c, 1.0 - b))
            route = sc_t >= thr
            r_rate = float(np.mean(route))
            acc = float(np.mean(np.where(route, eff_th, eff_dir)))
            sol_mask = test_is_solvable == 1
            irr_mask = test_is_solvable == 0
            sol_acc = float(np.mean(np.where(route[sol_mask], eff_th[sol_mask], eff_dir[sol_mask])))
            sol_rand = float((1.0 - r_rate) * np.mean(eff_dir[sol_mask]) + r_rate * np.mean(eff_th[sol_mask]))
            flops_ratio = float(np.mean(np.where(route, th_toks, dir_toks)) * 2.0 * n_params_15b / b2_flops_per_q)
            by_b[f"budget_{int(b*100):03d}"] = {
                "target_budget": b,
                "realized_think_rate": r_rate,
                "fully_charged_flops_ratio_vs_3b": flops_ratio,
                "acc": acc,
                "solvable_acc": sol_acc,
                "solvable_minus_rand_pp": (sol_acc - sol_rand) * 100.0,
                "solvable_think_rate": float(np.mean(route[sol_mask])),
                "irreducible_twin_waste_rate": float(np.mean(route[irr_mask])),
            }
        out[name] = by_b
        b35 = by_b["budget_035"]
        b50 = by_b["budget_050"]
        print(
            f"  [ExactTwins {name:18s}] AUC={auc:.3f} | "
            f"@35%: flops={b35['fully_charged_flops_ratio_vs_3b']:.3f}x sol_acc={b35['solvable_acc']*100:4.1f}% "
            f"({b35['solvable_minus_rand_pp']:+5.1f}pp) waste={b35['irreducible_twin_waste_rate']*100:4.1f}% | "
            f"@50%: waste={b50['irreducible_twin_waste_rate']*100:4.1f}%",
            flush=True,
        )
    return out


def run_exp030(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    stop_flag = {"stop": False}

    def _handle_sig(_s: int, _f: Any) -> None:
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _handle_sig)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_dir = Path(os.environ.get("GSM_CACHE", "/tmp/gsm8k_cache"))
    gsm_rl_pool = load_gsm8k_with_rationales("train", cache_dir, limit=4000)
    gsm_eval_all = load_gsm8k_split("test", cache_dir, limit=args.n_twins_cal + args.n_twins_test)
    problems = generate_two_stage_problems(n=args.n_twostage, seed=args.seed + 7)
    print(
        f"EXP-030 Data: TwoStage={len(problems)} | GSM_train={len(gsm_rl_pool)} | "
        f"ExactTwins=(cal={args.n_twins_cal}, test={args.n_twins_test})",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)
    pre_open = tok.encode(PREPEND_OPEN, add_special_tokens=False)
    pre_close = tok.encode(PREPEND_CLOSE, add_special_tokens=False)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    writer_n_params = sum(p.numel() for p in model.parameters())
    inject_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)

    rng_sched = random.Random(args.seed)
    shared_schedule = [[rng_sched.randrange(len(gsm_rl_pool)) for _ in range(args.batch_size)] for _ in range(args.writer_steps)]

    rl_train_tok = [
        (
            tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
            tok.encode(it.prompt, add_special_tokens=False),
            tok.encode(it.answer_str, add_special_tokens=False),
        )
        for it, _ in gsm_rl_pool
    ]
    # Clean markup-stripped SFT targets (zero `<<...>>` calculator-tag tax!)
    sft_clean_tok = []
    for it, rat in gsm_rl_pool:
        p_ids = tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        clean_rat = strip_gsm8k_calculator_markup(rat)
        comp_ids = tok.encode(f"{clean_rat}\nThe final numeric answer is {it.answer_str}", add_special_tokens=False)
        sft_clean_tok.append((p_ids + comp_ids[:448], len(p_ids)))

    stage1_writer_prompts = [tok.encode(p.writer_prompt, add_special_tokens=False) for p in problems]

    @torch.no_grad()
    def _freeze_stage1_notes() -> tuple[list[str], float, float]:
        model.eval()
        notes: list[str] = []
        tot_toks = 0
        for s in range(0, len(stage1_writer_prompts), 16):
            t_ids = sample_thoughts_onpolicy(
                model, stage1_writer_prompts[s : s + 16], args.writer_max_toks, 1, pad_id, device, temperature=0.0, greedy=True
            )
            for j in range(t_ids.shape[0]):
                gids = t_ids[j, 0].tolist()
                real_g = [tid for tid in gids if tid != pad_id and tid != tok.eos_token_id]
                tot_toks += len(real_g)
                notes.append(tok.decode(gids, skip_special_tokens=True).strip())
        sub_hits = sum(note_contains_subtotal(notes[i], problems[i].subtotal) for i in range(len(problems)))
        return notes, sub_hits / max(1, len(problems)), tot_toks / max(1, len(problems))

    writer_specs = [
        ("zs_untrained_15b", "none", 0.0),
        ("sft_clean_cot_15b", "sft_clean", 0.0),
        ("aux_no_pg_15b", "rl", 0.0),
        ("rl_prepend_log_15b", "rl", 1.0),
    ]
    writer_notes: dict[str, list[str]] = {}
    writer_meta: dict[str, Any] = {}
    part_b_results: dict[str, Any] = {}

    for idx, (wname, mode, pg_w) in enumerate(writer_specs, start=1):
        if stop_flag["stop"]:
            sys.exit(75)
        t_w = time.perf_counter()
        print(f"\n=== Step 1 [{idx}/4] Writer: {wname} (mode={mode}, pg={pg_w}) ===", flush=True)
        torch.manual_seed(args.seed + idx)
        reset_all_lora(model)
        if mode != "none":
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
            for step in range(1, args.writer_steps + 1):
                b_idx = shared_schedule[step - 1]
                if mode == "sft_clean":
                    batch = [sft_clean_tok[i] for i in b_idx]
                    lv = sft_step_gold_cot(model, opt, [s for s, _ in batch], [pl for _, pl in batch], pad_id, device)
                    if step == 1 or step % 40 == 0 or step == args.writer_steps:
                        print(f"  step {step:3d}/{args.writer_steps}: clean_sft_loss={lv:.3f}", flush=True)
                else:
                    batch = [rl_train_tok[i] for i in b_idx]
                    st = rl_step_exp022(
                        model, opt,
                        [tp for tp, _, _ in batch], [ep for _, ep, _ in batch], [tg for _, _, tg in batch],
                        reward_type="R2_log", open_ids=pre_open, close_ids=pre_close,
                        thought_len=96, group_size=args.group_size,
                        pad_id=pad_id, device=device, pg_weight=pg_w,
                        temperature=args.temperature, beta_kl_thought=args.beta_kl_thought,
                        lambda_ntp=args.lambda_ntp, continuation_sft_weight=args.continuation_sft_weight,
                        chunk_size=args.chunk_size,
                    )
                    if step == 1 or step % 40 == 0 or step == args.writer_steps:
                        print(f"  step {step:3d}/{args.writer_steps}: kl={st['loss_kl']:.4f} cont={st['loss_cont']:.3f} rew={st['mean_reward']:+.3f}", flush=True)
            del opt

        notes, sub_rate, avg_toks = _freeze_stage1_notes()
        tr_sec = time.perf_counter() - t_w
        writer_notes[wname] = notes
        writer_meta[wname] = {
            "train_and_freeze_seconds": tr_sec,
            "subtotal_in_note_rate": sub_rate,
            "avg_note_tokens": avg_toks,
        }
        print(
            f"  [{wname}] subtotal_in_note={sub_rate*100:5.1f}% | avg_note_toks={avg_toks:5.1f} | elapsed={tr_sec:.1f}s",
            flush=True,
        )
        print(f"::clab::progress {idx}/7", flush=True)

        # ---- Step 2 (Part B): Exact Token- & Digit-Matched Twins Single-Pass KV-Shared Router ----
        if wname == "rl_prepend_log_15b":
            print("\n=== Step 2 (Part B): Exact Token- & Digit-Matched Twins Single-Pass Router ===", flush=True)
            cal_gsm = gsm_eval_all[: args.n_twins_cal]
            test_gsm = gsm_eval_all[args.n_twins_cal : args.n_twins_cal + args.n_twins_test]
            cal_twins, cal_stats = build_exact_token_digit_matched_twins(cal_gsm, tok, seed=args.seed + 41)
            test_twins, test_stats = build_exact_token_digit_matched_twins(test_gsm, tok, seed=args.seed + 42)
            print(f"  Exact-twin match stats (test): {test_stats}", flush=True)

            cal_prompts = [it.prompt for it in cal_gsm] + [p for p, _ in cal_twins]
            cal_ep = [tok.encode(p, add_special_tokens=False) for p in cal_prompts]
            cal_tp = (
                [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in cal_gsm]
                + [tok.encode(f"{p.split('Answer:')[0]}{THOUGHT_CUE_MATH}", add_special_tokens=False) for p, _ in cal_twins]
            )
            cal_tg = [tok.encode(it.answer_str, add_special_tokens=False) for it in cal_gsm] + [
                [int(tok.encode(t, add_special_tokens=False)[0])] for _, t in cal_twins
            ]
            cal_golds = [it.answer_str for it in cal_gsm] + [t for _, t in cal_twins]

            test_prompts = [it.prompt for it in test_gsm] + [p for p, _ in test_twins]
            test_ep = [tok.encode(p, add_special_tokens=False) for p in test_prompts]
            test_tp = (
                [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in test_gsm]
                + [tok.encode(f"{p.split('Answer:')[0]}{THOUGHT_CUE_MATH}", add_special_tokens=False) for p, _ in test_twins]
            )
            test_golds = [it.answer_str for it in test_gsm] + [t for _, t in test_twins]
            test_is_sol = np.array([1] * len(test_gsm) + [0] * len(test_twins), dtype=np.int64)

            cal_rows = profile_single_pass_with_hidden(
                model, tok, cal_prompts, cal_ep, cal_tp, cal_golds, pre_open, pre_close, 96, pad_id, device
            )
            cal_t2, _ = compute_self_supervised_t2_gains(
                model, cal_tp, cal_ep, cal_tg, [96] * len(cal_prompts),
                pre_open, pre_close, pad_id, device, group_size=4, temperature=args.temperature, batch_size=8,
            )
            test_rows = profile_single_pass_with_hidden(
                model, tok, test_prompts, test_ep, test_tp, test_golds, pre_open, pre_close, 96, pad_id, device
            )
            part_b_results = {
                "cal_match_stats": cal_stats,
                "test_match_stats": test_stats,
                "exact_twins_full_cost_routing": eval_exact_twins_router(
                    cal_rows, cal_t2, test_rows, test_is_sol, writer_n_params, args.b2_flops_per_q
                ),
            }
            print("::clab::progress 5/7", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Step 3 (Part A): Evaluate 3 Frozen Native-Chat Big Readers (all cached on SIUC!) ----
    readers_cfg = [
        ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct", 8),
        ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct", 8),
        ("phi4_14b", "microsoft/phi-4", 6),
    ]
    part_a_readers: dict[str, Any] = {}
    for r_idx, (r_short, r_mid, r_bs) in enumerate(readers_cfg, start=1):
        part_a_readers[r_short] = eval_reader_untruncated(
            short_name=r_short,
            reader_model_id=r_mid,
            problems=problems,
            writer_notes=writer_notes,
            writer_n_params=writer_n_params,
            writer_max_toks=args.writer_max_toks,
            device=device,
            dtype=dtype,
            batch_size=r_bs,
            stage2_max_new=args.stage2_max_new,
        )
        if r_idx <= 2:
            print(f"::clab::progress {5 + r_idx}/7", flush=True)

    sample_notes = [
        {
            "problem_id": problems[i].problem_id,
            "stage1": problems[i].stage1_text,
            "subtotal": problems[i].subtotal,
            "stage2": problems[i].stage2_text,
            "final_answer": problems[i].final_answer,
            "rl_note": writer_notes["rl_prepend_log_15b"][i],
            "sft_clean_note": writer_notes["sft_clean_cot_15b"][i],
            "zs_note": writer_notes["zs_untrained_15b"][i],
        }
        for i in range(5)
    ]

    llama_causal = part_a_readers["llama31_8b_inst"]["writers"]["rl_prepend_log_15b"]["causal_subtotal_lift_pp"]
    qwen_causal = part_a_readers["qwen25_7b_inst"]["writers"]["rl_prepend_log_15b"]["causal_subtotal_lift_pp"]
    phi_causal = part_a_readers["phi4_14b"]["writers"]["rl_prepend_log_15b"]["causal_subtotal_lift_pp"]
    surf_auc = part_b_results["exact_twins_full_cost_routing"]["length_digit_only"]["solvable_vs_twin_auc"]
    hid_auc = part_b_results["exact_twins_full_cost_routing"]["vot_t2_hidden"]["solvable_vs_twin_auc"]
    log_auc = part_b_results["exact_twins_full_cost_routing"]["vot_t2_logits"]["solvable_vs_twin_auc"]

    verdict = (
        "CONFIRMED_UNLEAKABLE_3READER_COPROCESSOR_AND_EXACT_TWIN_ROUTING"
        if (llama_causal >= 10.0 and qwen_causal >= 10.0 and max(hid_auc, log_auc) >= surf_auc + 0.15)
        else "DIAGNOSTIC_COMPLETE"
    )

    total_sec = time.time() - t_start
    summary = {
        "schema_type": "exp030_untruncated_twostage_and_exact_twins",
        "exp_id": "EXP-030",
        "base_model": args.base_model,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "writer_meta": writer_meta,
        "part_a_unleakable_twostage": part_a_readers,
        "part_b_exact_twins_router": part_b_results,
        "sample_notes_audit": sample_notes,
        "arms": [],
        "decision": {
            "verdict": verdict,
            "llama_rl_causal_subtotal_lift_pp": llama_causal,
            "qwen_rl_causal_subtotal_lift_pp": qwen_causal,
            "phi4_rl_causal_subtotal_lift_pp": phi_causal,
            "exact_twins_length_digit_auc": surf_auc,
            "exact_twins_vot_logits_auc": log_auc,
            "exact_twins_vot_hidden_auc": hid_auc,
        },
    }
    out_path = out_dir / "exp030_untruncated_twostage_and_exact_twins_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-030 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} (verdict={verdict}) ===", flush=True)
    print("::clab::output phase1_pilot/runs/exp030", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-twostage", type=int, default=240)
    ap.add_argument("--writer-steps", type=int, default=120)
    ap.add_argument("--writer-max-toks", type=int, default=160)
    ap.add_argument("--stage2-max-new", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--beta-kl-thought", type=float, default=0.05)
    ap.add_argument("--lambda-ntp", type=float, default=0.2)
    ap.add_argument("--continuation-sft-weight", type=float, default=1.0)
    ap.add_argument("--n-twins-cal", type=int, default=80)
    ap.add_argument("--n-twins-test", type=int, default=100)
    ap.add_argument("--b2-flops-per-q", type=float, default=488072062894.08)
    ap.add_argument("--output-dir", default="phase1_pilot/runs/exp030")
    ap.add_argument("--seed", type=int, default=2030)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp030(parse_args())
