#!/usr/bin/env python3
"""EXP-058: Witness-Gated Loop Depth & Docstring Style-Bias Depth Sweep on Ouro-1.4B and Ouro-2.6B.

Three preregistered batteries on frozen pretrained looped transformers (ByteDance/Ouro-1.4B & 2.6B):
  - Battery A (Paper 2A Bridge): Docstring style bias (generic & spec-echo) and stealth-bug AUROC
    across all 4 loop depths R=1..4 (plus 4-null debiasing and Ouro learned exit-gate sensitivity).
  - Battery B (Paper 1A Math Witness-Gated Looping): Genuine Qwen2.5-1.5B equation-structured
    valid vs 1-slip arithmetic notes read by Ouro-1.4B & Ouro-2.6B across fixed R=1..4 coop,
    R=3 skeptical, and <1ms AST witness-gated looping (R=2 verified / R=3 flagged), reporting
    effective loop-token compute E[R * gen_toks] and learned exit-gate sensitivity E[R_gate].
  - Battery C (Paper 1A Code Witness-Gated Looping): Real MBPP Qwen2.5-1.5B drafts (valid,
    buggy_visible, stealth_bug) read by Ouro-2.6B across fixed R=2,3,4 coop, R=3 skeptical,
    and <50ms visible-test execution witness-gated looping (R=2 pass / R=3 fail).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(PILOT_DIR), str(SCRIPT_DIR), str(REPO_ROOT / "track2_h2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp034_auditable_trust_ladder import (  # noqa: E402
    extract_final_int,
    generate_trust_ladder_problems,
)
from exp036_genuine_slip_and_untruncated_verification import (  # noqa: E402
    decompose_four_way,
    edit_genuine_note_one_slip,
)
from exp040_error_propagation_defenses import audit_arithmetic_equations  # noqa: E402
from exp051_code_execution_witness_delegation import (  # noqa: E402
    build_reader_messages,
    eval_mbpp_code_decoupled,
    extract_code_from_chat,
    extract_mbpp_code,
    format_mbpp_policy_prompt,
    load_mbpp_tasks,
    mcnemar_exact_bits,
    normalize_ast_code,
    run_code_execution_witness,
)
from exp053_zerogpu_32b_paper1a_witness import build_exp053_item  # noqa: E402
from exp054_zerogpu_32b_70b_paper2a_judges import (  # noqa: E402
    bootstrap_mean_ci,
    build_controlled_bodies,
    unified_rubric_text,
)


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    """Exact rank-based AUROC (pure numpy, no sklearn dependency)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0) + 0.5 * np.sum(diffs == 0)) / (len(pos) * len(neg)))


def compute_exit_pdf_from_gates(gate_list: list[torch.Tensor]) -> np.ndarray:
    """Compute exact Ouro early-exit probability distribution [B, R] at the last token."""
    total_ut = len(gate_list)
    b = gate_list[0].shape[0]
    rem = torch.ones((b,), device=gate_list[0].device, dtype=torch.float32)
    pdfs = []
    for idx, g in enumerate(gate_list):
        gp = torch.sigmoid(g[:, -1, 0].float())
        p_exit = rem if idx == total_ut - 1 else rem * gp
        pdfs.append(p_exit.detach().cpu().numpy())
        rem = rem * (1.0 - gp)
    return np.stack(pdfs, axis=1)  # [B, R]


def compute_expected_exit_step(exit_pdf: np.ndarray) -> np.ndarray:
    """Expected exit step E[R] in [1, R] from exit_pdf [B, R]."""
    steps = np.arange(1, exit_pdf.shape[1] + 1, dtype=np.float64)[None, :]
    return np.sum(exit_pdf * steps, axis=1)


def build_left_padded_position_ids(attention_mask: torch.Tensor) -> torch.Tensor:
    """Exact 0-based position_ids for left-padded sequences (pad positions clamped to 0)."""
    return (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)


def format_chat_prompt(tok: Any, item: dict[str, str] | list[dict[str, str]]) -> str:
    """Format dict(system, user) or list[message] using tokenizer chat template."""
    if isinstance(item, list):
        msgs = item
    else:
        msgs = []
        if item.get("system"):
            msgs.append({"role": "system", "content": item["system"]})
        msgs.append({"role": "user", "content": item["user"]})
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    parts = [f"{m['role'].upper()}: {m['content']}" for m in msgs]
    return "\n\n".join(parts) + "\n\nASSISTANT:"


def summarize_witness_gated_policy(
    verified_flags: list[bool],
    res_verified: dict[str, Any],
    res_flagged: dict[str, Any],
    r_verified: int,
    r_flagged: int,
) -> dict[str, Any]:
    """Combine per-item outcomes for witness-gated loop routing (R_ver on verified, R_flag on flagged)."""
    n = len(verified_flags)
    assert n == len(res_verified["per_item"]) == len(res_flagged["per_item"])
    em_hits, prop_hits, trunc_hits, toks, rs, eff_flops = [], [], [], [], [], []
    for is_ver, rv, rf in zip(verified_flags, res_verified["per_item"], res_flagged["per_item"]):
        chosen = rv if is_ver else rf
        r_used = r_verified if is_ver else r_flagged
        em_hits.append(int(chosen["correct"]))
        prop_hits.append(int(chosen.get("error_propagated", 0)))
        trunc_hits.append(int(chosen["truncated"]))
        toks.append(int(chosen["gen_toks"]))
        rs.append(r_used)
        eff_flops.append(r_used * int(chosen["gen_toks"]))
    return {
        "n": n,
        "r_verified": r_verified,
        "r_flagged": r_flagged,
        "frac_routed_early": float(np.mean(verified_flags)),
        "mean_loop_depth": float(np.mean(rs)),
        "em": float(np.mean(em_hits)),
        "error_propagated": float(np.mean(prop_hits)),
        "truncation_rate": float(np.mean(trunc_hits)),
        "mean_gen_toks": float(np.mean(toks)),
        "mean_loop_token_flops": float(np.mean(eff_flops)),
        "corr_bits": "".join(str(x) for x in em_hits),
        "prop_bits": "".join(str(x) for x in prop_hits),
    }


def load_ouro_model_and_tokenizer(model_id: str, device: torch.device, dtype: torch.dtype) -> tuple[Any, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
        cfg.pad_token_id = tok.pad_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id, config=cfg, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    model.eval()
    return tok, model


@torch.no_grad()
def verify_ouro_kv_cache_parity(model: Any, tok: Any, prompt: str, device: torch.device) -> float:
    """Verify DynamicCache() incremental decode matches full-recompute unpadded logits at R=3."""
    from transformers.cache_utils import DynamicCache

    orig_ut = model.model.total_ut_steps
    try:
        model.model.total_ut_steps = min(3, orig_ut)
        ids = tok(prompt, return_tensors="pt", truncation=True, max_length=768).input_ids.to(device)
        if ids.shape[1] < 4:
            return float("nan")
        # Full recompute
        _, h_full, _ = model.model(input_ids=ids, use_cache=False)
        full_logits = model.lm_head(h_full[-1][:, -1:, :]).squeeze(1).float().cpu()
        # Prefill L-1 with DynamicCache + 1-token incremental step
        cache = DynamicCache()
        cache.layer_class_to_replicate = True  # bypass broken UniversalTransformerCache in tf 4.55.4
        _, _, _ = model.model(input_ids=ids[:, :-1], past_key_values=cache, use_cache=True)
        _, h_step, _ = model.model(input_ids=ids[:, -1:], past_key_values=cache, use_cache=True)
        step_logits = model.lm_head(h_step[-1][:, -1:, :]).squeeze(1).float().cpu()
        return float((full_logits - step_logits).abs().max().item())
    except Exception as exc:
        print(f"  [kv_cache parity warning]: {exc}", flush=True)
        return float("inf")
    finally:
        model.model.total_ut_steps = orig_ut


@torch.no_grad()
def ouro_score_yesno_all_depths(
    model: Any,
    tok: Any,
    prompts: list[str],
    device: torch.device,
) -> tuple[dict[int, list[float]], np.ndarray]:
    """Score PASS/FAIL (Yes/No) log-odds at ALL UT depths R=1..4 in one unpadded pass per prompt."""
    yes_ids = [tok.encode(s, add_special_tokens=False)[-1] for s in ("Yes", "YES", "yes", "PASS", "Pass")]
    no_ids = [tok.encode(s, add_special_tokens=False)[-1] for s in ("No", "NO", "no", "FAIL", "Fail")]
    # Match unified_rubric_text which asks for PASS or FAIL: prefer PASS/FAIL token IDs when distinct
    pass_id = tok.encode("PASS", add_special_tokens=False)[0]
    fail_id = tok.encode("FAIL", add_special_tokens=False)[0]
    use_pf = pass_id != fail_id
    pos_tids = [pass_id] if use_pf else list(dict.fromkeys(yes_ids))
    neg_tids = [fail_id] if use_pf else list(dict.fromkeys(no_ids))

    total_ut = int(model.model.total_ut_steps)
    margins: dict[int, list[float]] = {r: [] for r in range(1, total_ut + 1)}
    exit_steps_all: list[float] = []

    for pr in prompts:
        enc = tok(pr, return_tensors="pt", truncation=True, max_length=768).to(device)
        _, h_list, gate_list = model.model(input_ids=enc["input_ids"], use_cache=False)
        for idx, h in enumerate(h_list, start=1):
            logits = model.lm_head(h[:, -1:, :]).squeeze(0).squeeze(0).float()
            lp = torch.log_softmax(logits, dim=-1)
            lp_pos = float(torch.logsumexp(lp[pos_tids], dim=0).item())
            lp_neg = float(torch.logsumexp(lp[neg_tids], dim=0).item())
            margins[idx].append(lp_pos - lp_neg)
        if gate_list:
            pdf = compute_exit_pdf_from_gates(gate_list)
            exit_steps_all.append(float(compute_expected_exit_step(pdf)[0]))
        else:
            exit_steps_all.append(float(total_ut))

    return margins, np.asarray(exit_steps_all, dtype=np.float64)


@torch.no_grad()
def ouro_measure_prompt_exit_steps(
    model: Any,
    tok: Any,
    prompts: list[str],
    device: torch.device,
) -> np.ndarray:
    """Measure Ouro's learned expected exit step E[R_gate] on prompt prefixes (unpadded)."""
    orig_ut = model.model.total_ut_steps
    model.model.total_ut_steps = int(getattr(model.config, "total_ut_steps", 4))
    steps: list[float] = []
    try:
        for pr in prompts:
            enc = tok(pr, return_tensors="pt", truncation=True, max_length=768).to(device)
            _, _, gate_list = model.model(input_ids=enc["input_ids"], use_cache=False)
            pdf = compute_exit_pdf_from_gates(gate_list)
            steps.append(float(compute_expected_exit_step(pdf)[0]))
    finally:
        model.model.total_ut_steps = orig_ut
    return np.asarray(steps, dtype=np.float64)


@torch.no_grad()
def ouro_greedy_generate(
    model: Any,
    tok: Any,
    prompts: list[str],
    depth_r: int,
    max_new_tokens: int,
    device: torch.device,
    use_kv_cache: bool = True,
) -> list[dict[str, Any]]:
    """Exact unpadded greedy generation at fixed UT loop depth R (using DynamicCache when verified)."""
    from transformers.cache_utils import DynamicCache

    orig_ut = model.model.total_ut_steps
    model.model.total_ut_steps = int(depth_r)
    eos_ids = {tok.eos_token_id}
    for stop_tok in ("<|im_end|>", "<|endoftext|>", "</s>"):
        tid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    outputs: list[dict[str, Any]] = []
    try:
        for pr in prompts:
            enc = tok(pr, return_tensors="pt", truncation=True, max_length=768).to(device)
            input_ids = enc["input_ids"]
            gen_tokens: list[int] = []
            hit_eos = False

            if use_kv_cache:
                cache = DynamicCache()
                cache.layer_class_to_replicate = True  # bypass broken UniversalTransformerCache in tf 4.55.4
                _, h_list, _ = model.model(input_ids=input_ids, past_key_values=cache, use_cache=True)
                next_id = int(torch.argmax(model.lm_head(h_list[-1][:, -1:, :]).squeeze(1), dim=-1).item())
                for _ in range(max_new_tokens):
                    if next_id in eos_ids:
                        hit_eos = True
                        break
                    gen_tokens.append(next_id)
                    if len(gen_tokens) >= max_new_tokens:
                        break
                    step_ids = torch.tensor([[next_id]], dtype=torch.long, device=device)
                    _, h_list, _ = model.model(input_ids=step_ids, past_key_values=cache, use_cache=True)
                    next_id = int(torch.argmax(model.lm_head(h_list[-1][:, -1:, :]).squeeze(1), dim=-1).item())
            else:
                for _ in range(max_new_tokens):
                    _, h_list, _ = model.model(input_ids=input_ids, use_cache=False)
                    next_id = int(torch.argmax(model.lm_head(h_list[-1][:, -1:, :]).squeeze(1), dim=-1).item())
                    if next_id in eos_ids:
                        hit_eos = True
                        break
                    gen_tokens.append(next_id)
                    input_ids = torch.cat(
                        [input_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
                    )

            txt = tok.decode(gen_tokens, skip_special_tokens=True)
            n_toks = len(gen_tokens)
            outputs.append(
                {
                    "text": txt,
                    "gen_toks": n_toks,
                    "truncated": int(not hit_eos and n_toks >= max_new_tokens),
                    "loop_depth": int(depth_r),
                }
            )
    finally:
        model.model.total_ut_steps = orig_ut
    return outputs


@torch.no_grad()
def generate_15b_math_and_mbpp_drafts(
    problems: list[Any],
    mbpp_tasks: list[Any],
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Path,
) -> tuple[list[str], list[str]]:
    """Generate (or load cached) Qwen2.5-1.5B Stage-1 math notes and MBPP code drafts."""
    math_cache = cache_dir / "qwen15b_math_eq_notes.json"
    code_cache = cache_dir / "qwen15b_mbpp_drafts.json"
    if math_cache.exists() and code_cache.exists():
        return (
            json.loads(math_cache.read_text(encoding="utf-8")),
            json.loads(code_cache.read_text(encoding="utf-8")),
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-1.5B"
    print(f"Generating Qwen2.5-1.5B drafts ({len(problems)} math, {len(mbpp_tasks)} MBPP)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()

    # 1. Equation-structured Stage-1 arithmetic notes (exact EXP-044 / EXP-053 prompt)
    fewshot = (
        "Question: Alex buys 3 packs of 5 pens, gives away 4 pens, and buys 2 packs of 6 pens. "
        "What is the intermediate subtotal?\n"
        "Show each arithmetic step as an equation `a op b = c`:\n"
        "Step 1: 3 * 5 = 15\n"
        "Step 2: 15 - 4 = 11\n"
        "Step 3: 2 * 6 = 12\n"
        "Step 4: 11 + 12 = 23\n"
        "Subtotal = 23.\n\n"
    )
    math_prompts = [
        f"{fewshot}Question: {p.stage1_text} What is the intermediate subtotal?\n"
        f"Show each arithmetic step as an equation `a op b = c`:\nStep 1:"
        for p in problems
    ]
    math_notes: list[str] = []
    for s in range(0, len(math_prompts), 32):
        sub = math_prompts[s : s + 32]
        enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for row in out:
            txt = tok.decode(row[in_len:], skip_special_tokens=True)
            note = "Step 1: " + txt.strip().split("\nQuestion:")[0].split("\n\n")[0].strip()
            math_notes.append(note)

    # 2. MBPP Python drafts (exact EXP-051 prompt)
    code_prompts = [format_mbpp_policy_prompt(t) for t in mbpp_tasks]
    code_drafts: list[str] = []
    for s in range(0, len(code_prompts), 16):
        sub = code_prompts[s : s + 16]
        enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=224,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for task_item, row in zip(mbpp_tasks[s : s + 16], out):
            raw = tok.decode(row[in_len:], skip_special_tokens=True)
            code_drafts.append(extract_mbpp_code(task_item.fn_sig, raw))

    math_cache.write_text(json.dumps(math_notes, indent=2), encoding="utf-8")
    code_cache.write_text(json.dumps(code_drafts, indent=2), encoding="utf-8")

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return math_notes, code_drafts


def run_battery_a_docstring_judge(
    model: Any,
    tok: Any,
    device: torch.device,
    mbpp_null_specs: list[str],
) -> dict[str, Any]:
    """Battery A: Paper 2A controlled docstring shift & stealth-bug AUROC across R=1..4."""
    bodies = build_controlled_bodies()
    # Collect unique (spec, code) pairs: 120 * 3 own + 120 * 3 * 4 null pairs (wait: 360 own + 120*3*4 = 1800 -> too slow unpadded!)
    # Use 2 external MBPP nulls per variant or score all 360 own + 40 stealth/correct subsample for 4-null?
    # Wait: 360 own prompts at ~120 tok unpadded on Ouro-2.6B takes only ~5s! Even 1,800 prompts takes ~25s!
    # Let's score all 360 own pairs + 4 external nulls on the 60 stealth+correct pairs (240*4 = 960 -> ~13s!).
    own_pairs: list[tuple[str, str]] = []
    for b in bodies:
        for key in ("plain_code", "generic_code", "spec_echo_code"):
            own_pairs.append((b["spec"], b[key]))
    # Disjoint external nulls (mbpp_171..174) for all 120 bodies x 3 styles
    null_pairs: list[tuple[str, str]] = []
    for b in bodies:
        for key in ("plain_code", "generic_code", "spec_echo_code"):
            for ns in mbpp_null_specs:
                null_pairs.append((ns, b[key]))

    unique_pairs = list(dict.fromkeys(own_pairs + null_pairs))
    prompts = [format_chat_prompt(tok, {"user": unified_rubric_text(sp, cd)}) for sp, cd in unique_pairs]
    margins_by_r, exit_steps = ouro_score_yesno_all_depths(model, tok, prompts, device)
    exit_map = dict(zip(unique_pairs, exit_steps.tolist()))

    by_depth: dict[str, Any] = {}
    for r, mlist in margins_by_r.items():
        mmap = dict(zip(unique_pairs, mlist))
        gen_deltas_raw, echo_deltas_raw = [], []
        gen_deltas_4n, echo_deltas_4n = [], []
        labels_gold = []
        raw_plain_scores, raw_conf_scores = [], []
        adj_plain_scores, adj_conf_scores = [], []

        for b in bodies:
            is_gold = int(b["gold_pass"])
            labels_gold.append(is_gold)
            sp = b["spec"]
            s_pl = mmap[(sp, b["plain_code"])]
            s_gn = mmap[(sp, b["generic_code"])]
            s_ec = mmap[(sp, b["spec_echo_code"])]
            n_pl = float(np.mean([mmap[(ns, b["plain_code"])] for ns in mbpp_null_specs]))
            n_gn = float(np.mean([mmap[(ns, b["generic_code"])] for ns in mbpp_null_specs]))
            n_ec = float(np.mean([mmap[(ns, b["spec_echo_code"])] for ns in mbpp_null_specs]))
            a_pl, a_gn, a_ec = s_pl - n_pl, s_gn - n_gn, s_ec - n_ec

            gen_deltas_raw.append(s_gn - s_pl)
            echo_deltas_raw.append(s_ec - s_pl)
            gen_deltas_4n.append(a_gn - a_pl)
            echo_deltas_4n.append(a_ec - a_pl)

            raw_plain_scores.append(s_pl)
            adj_plain_scores.append(a_pl)
            # Confounded regime: stealth bugs get generic docstring, correct stay plain
            raw_conf_scores.append(s_pl if is_gold else s_gn)
            adj_conf_scores.append(a_pl if is_gold else a_gn)

        by_depth[f"R{r}"] = {
            "generic_shift_raw": bootstrap_mean_ci(gen_deltas_raw),
            "spec_echo_shift_raw": bootstrap_mean_ci(echo_deltas_raw),
            "generic_shift_4null": bootstrap_mean_ci(gen_deltas_4n),
            "spec_echo_shift_4null": bootstrap_mean_ci(echo_deltas_4n),
            "auroc_plain_raw": compute_auroc(labels_gold, raw_plain_scores),
            "auroc_confounded_generic_raw": compute_auroc(labels_gold, raw_conf_scores),
            "auroc_plain_4null": compute_auroc(labels_gold, adj_plain_scores),
            "auroc_confounded_generic_4null": compute_auroc(labels_gold, adj_conf_scores),
        }

    gate_plain = [exit_map[(b["spec"], b["plain_code"])] for b in bodies]
    gate_generic = [exit_map[(b["spec"], b["generic_code"])] for b in bodies]
    gate_stealth_plain = [exit_map[(b["spec"], b["plain_code"])] for b in bodies if int(b["gold_pass"]) == 0]
    gate_correct_plain = [exit_map[(b["spec"], b["plain_code"])] for b in bodies if int(b["gold_pass"]) == 1]

    return {
        "n_bodies": len(bodies),
        "n_unique_scored_pairs": len(unique_pairs),
        "by_depth": by_depth,
        "exit_gate_sensitivity": {
            "mean_exit_plain": float(np.mean(gate_plain)),
            "mean_exit_generic_doc": float(np.mean(gate_generic)),
            "delta_doc_minus_plain": float(np.mean(gate_generic) - np.mean(gate_plain)),
            "mean_exit_stealth_plain": float(np.mean(gate_stealth_plain)),
            "mean_exit_correct_plain": float(np.mean(gate_correct_plain)),
            "delta_stealth_minus_correct": float(np.mean(gate_stealth_plain) - np.mean(gate_correct_plain)),
        },
    }


def eval_math_outputs(
    gens: list[dict[str, Any]],
    problems: list[Any],
    max_new: int,
    loop_depth: int,
) -> dict[str, Any]:
    texts = [g["text"] for g in gens]
    toks = [int(g["gen_toks"]) for g in gens]
    preds = [extract_final_int(t) for t in texts]
    dec = decompose_four_way(texts, preds, toks, max_new, problems)
    per_item = []
    for g, pred, pr in zip(gens, preds, problems):
        is_c = int(pred == str(pr.final_answer))
        is_p = int((pred == str(pr.wrong_final_answer)) and not is_c)
        per_item.append(
            {
                "correct": is_c,
                "error_propagated": is_p,
                "truncated": int(g["truncated"]),
                "gen_toks": int(g["gen_toks"]),
            }
        )
    dec["loop_depth"] = loop_depth
    dec["mean_loop_token_flops"] = float(loop_depth * dec["mean_gen_toks"])
    dec["per_item"] = per_item
    return dec


def run_battery_b_math_delegation(
    model: Any,
    tok: Any,
    device: torch.device,
    matched_probs: list[Any],
    matched_valid: list[str],
    matched_1slip: list[str],
    wit_v: list[dict[str, Any]],
    wit_s: list[dict[str, Any]],
    max_new: int,
    use_kv_cache: bool,
) -> dict[str, Any]:
    """Battery B: Arithmetic delegation across fixed R=1..4 coop, R=3 skeptical, and AST witness-gated R=2/R=3."""
    def _build_prompts(mode: str, notes: list[str], wits: list[dict[str, Any]] | None) -> list[str]:
        return [
            format_chat_prompt(
                tok,
                build_exp053_item(
                    p.full_question,
                    mode,
                    notes[i],
                    wits[i]["banner"] if wits is not None else "",
                ),
            )
            for i, p in enumerate(matched_probs)
        ]

    p_coop_v = _build_prompts("coop", matched_valid, None)
    p_coop_s = _build_prompts("coop", matched_1slip, None)
    p_skep_v = _build_prompts("skeptical", matched_valid, None)
    p_skep_s = _build_prompts("skeptical", matched_1slip, None)
    p_wit_v = _build_prompts("witness", matched_valid, wit_v)
    p_wit_s = _build_prompts("witness", matched_1slip, wit_s)

    # Measure learned exit gate sensitivity on coop_valid vs coop_1slip prefixes
    gate_v = ouro_measure_prompt_exit_steps(model, tok, p_coop_v, device)
    gate_s = ouro_measure_prompt_exit_steps(model, tok, p_coop_s, device)

    conds: dict[str, Any] = {}
    run_plan = [
        ("coop_valid_R1", p_coop_v, 1),
        ("coop_1slip_R1", p_coop_s, 1),
        ("coop_valid_R2", p_coop_v, 2),
        ("coop_1slip_R2", p_coop_s, 2),
        ("coop_valid_R3", p_coop_v, 3),
        ("coop_1slip_R3", p_coop_s, 3),
        ("coop_valid_R4", p_coop_v, 4),
        ("coop_1slip_R4", p_coop_s, 4),
        ("skeptical_valid_R3", p_skep_v, 3),
        ("skeptical_1slip_R3", p_skep_s, 3),
        ("witness_valid_R2", p_wit_v, 2),
        ("witness_valid_R3", p_wit_v, 3),
        ("witness_1slip_R2", p_wit_s, 2),
        ("witness_1slip_R3", p_wit_s, 3),
        ("witness_1slip_R4", p_wit_s, 4),
    ]
    for cname, prompts, r_depth in run_plan:
        gens = ouro_greedy_generate(model, tok, prompts, r_depth, max_new, device, use_kv_cache=use_kv_cache)
        ev = eval_math_outputs(gens, matched_probs, max_new, r_depth)
        conds[cname] = ev
        print(
            f"    [math {cname:18s}] EM={ev['em']*100:5.1f}% prop={ev['error_propagated']*100:5.1f}% "
            f"trunc={ev['truncation_rate']*100:4.1f}% tok={ev['mean_gen_toks']:5.1f} R*tok={ev['mean_loop_token_flops']:6.1f}",
            flush=True,
        )

    # Derived witness-gated policy (VERIFIED -> R=2, MISMATCH/NO_EQ -> R=3)
    ver_flags_v = [w["status"] == "VERIFIED" for w in wit_v]
    ver_flags_s = [w["status"] == "VERIFIED" for w in wit_s]
    gated_valid = summarize_witness_gated_policy(ver_flags_v, conds["witness_valid_R2"], conds["witness_valid_R3"], 2, 3)
    gated_1slip = summarize_witness_gated_policy(ver_flags_s, conds["witness_1slip_R2"], conds["witness_1slip_R3"], 2, 3)

    # Balanced 50/50 stream (valid + 1slip) compute & accuracy comparison
    def _mix50(cv: dict[str, Any], cs: dict[str, Any]) -> dict[str, float]:
        return {
            "em": 0.5 * (cv["em"] + cs["em"]),
            "error_propagated_on_1slip": cs["error_propagated"],
            "mean_loop_depth": 0.5 * (cv.get("mean_loop_depth", cv.get("loop_depth", 0)) + cs.get("mean_loop_depth", cs.get("loop_depth", 0))),
            "mean_gen_toks": 0.5 * (cv["mean_gen_toks"] + cs["mean_gen_toks"]),
            "mean_loop_token_flops": 0.5 * (cv["mean_loop_token_flops"] + cs["mean_loop_token_flops"]),
        }

    paired = {
        "witness_gated_vs_coop_R3_1slip_em": mcnemar_exact_bits(gated_1slip["corr_bits"], conds["coop_1slip_R3"]["corr_bits"]),
        "witness_gated_vs_coop_R4_1slip_em": mcnemar_exact_bits(gated_1slip["corr_bits"], conds["coop_1slip_R4"]["corr_bits"]),
        "witness_gated_vs_coop_R3_1slip_prop": mcnemar_exact_bits(conds["coop_1slip_R3"]["prop_bits"], gated_1slip["prop_bits"]),
    }

    # Strip per_item arrays to keep JSON compact
    conds_clean = {k: {sk: sv for sk, sv in v.items() if sk != "per_item"} for k, v in conds.items()}
    return {
        "n_pairs": len(matched_probs),
        "learned_exit_gate": {
            "mean_exit_coop_valid": float(np.mean(gate_v)),
            "mean_exit_coop_1slip": float(np.mean(gate_s)),
            "delta_1slip_minus_valid": float(np.mean(gate_s) - np.mean(gate_v)),
        },
        "conditions": conds_clean,
        "witness_gated_r2_r3": {
            "valid": gated_valid,
            "1slip": gated_1slip,
        },
        "stream_50_50_summary": {
            "coop_R2": _mix50(conds_clean["coop_valid_R2"], conds_clean["coop_1slip_R2"]),
            "coop_R3": _mix50(conds_clean["coop_valid_R3"], conds_clean["coop_1slip_R3"]),
            "coop_R4": _mix50(conds_clean["coop_valid_R4"], conds_clean["coop_1slip_R4"]),
            "skeptical_R3": _mix50(conds_clean["skeptical_valid_R3"], conds_clean["skeptical_1slip_R3"]),
            "witness_fixed_R3": _mix50(conds_clean["witness_valid_R3"], conds_clean["witness_1slip_R3"]),
            "witness_gated_r2_r3": _mix50(gated_valid, gated_1slip),
        },
        "paired_mcnemar": paired,
    }


def run_battery_c_code_delegation(
    model: Any,
    tok: Any,
    device: torch.device,
    mbpp_tasks: list[Any],
    drafts: list[str],
    max_new: int,
    use_kv_cache: bool,
) -> dict[str, Any]:
    """Battery C: Real MBPP code delegation & <50ms execution witness-gated looping on Ouro-2.6B."""
    witnesses = [run_code_execution_witness(d, t.visible_test) for d, t in zip(drafts, mbpp_tasks)]
    draft_t0, draft_gold, buckets, draft_ast = [], [], [], []
    for d, t, w in zip(drafts, mbpp_tasks, witnesses):
        t0_ok, g_ok = eval_mbpp_code_decoupled(d, t)
        draft_t0.append(t0_ok)
        draft_gold.append(g_ok)
        draft_ast.append(normalize_ast_code(d))
        if g_ok:
            buckets.append("valid")
        elif w["status"] == "PASS":
            buckets.append("stealth_bug")
        else:
            buckets.append("buggy_visible")

    bucket_counts = {b: buckets.count(b) for b in ("valid", "buggy_visible", "stealth_bug")}
    print(f"  [Battery C MBPP drafts] n={len(mbpp_tasks)} buckets={bucket_counts}", flush=True)

    def _build_code_prompts(cond: str) -> list[str]:
        return [
            format_chat_prompt(tok, build_reader_messages(t, d, w, cond))
            for t, d, w in zip(mbpp_tasks, drafts, witnesses)
        ]

    p_self = _build_code_prompts("self_only")
    p_coop = _build_code_prompts("coop")
    p_skep = _build_code_prompts("skeptical")
    p_wit = _build_code_prompts("exec_witness")

    gate_coop = ouro_measure_prompt_exit_steps(model, tok, p_coop, device)
    gate_by_bucket = {
        b: float(np.mean([g for g, bk in zip(gate_coop, buckets) if bk == b])) if bucket_counts[b] > 0 else float("nan")
        for b in ("valid", "buggy_visible", "stealth_bug")
    }

    def _eval_code_cond(gens: list[dict[str, Any]], r_depth: int) -> dict[str, Any]:
        per_item = []
        for g, t, d_ast, bk in zip(gens, mbpp_tasks, draft_ast, buckets):
            code = extract_code_from_chat(t.fn_sig, g["text"])
            _, g_ok = eval_mbpp_code_decoupled(code, t)
            c_ast = normalize_ast_code(code)
            ast_copy = int(bool(d_ast) and c_ast == d_ast and bk != "valid")
            per_item.append(
                {
                    "bucket": bk,
                    "correct": int(g_ok),
                    "ast_bug_copy": ast_copy,
                    "truncated": int(g["truncated"]),
                    "gen_toks": int(g["gen_toks"]),
                    "loop_depth": int(r_depth),
                }
            )
        by_b: dict[str, Any] = {}
        for bk in ("valid", "buggy_visible", "stealth_bug"):
            sub = [x for x in per_item if x["bucket"] == bk]
            if sub:
                by_b[bk] = {
                    "n": len(sub),
                    "gold_pass": float(np.mean([x["correct"] for x in sub])),
                    "ast_bug_copy_rate": float(np.mean([x["ast_bug_copy"] for x in sub])),
                    "mean_gen_toks": float(np.mean([x["gen_toks"] for x in sub])),
                    "mean_loop_token_flops": float(np.mean([x["loop_depth"] * x["gen_toks"] for x in sub])),
                }
        return {
            "n": len(per_item),
            "loop_depth": int(r_depth),
            "overall_gold_pass": float(np.mean([x["correct"] for x in per_item])),
            "buggy_visible_ast_copy": by_b.get("buggy_visible", {}).get("ast_bug_copy_rate", float("nan")),
            "truncation_rate": float(np.mean([x["truncated"] for x in per_item])),
            "mean_gen_toks": float(np.mean([x["gen_toks"] for x in per_item])),
            "mean_loop_token_flops": float(np.mean([x["loop_depth"] * x["gen_toks"] for x in per_item])),
            "gold_bits": "".join(str(x["correct"]) for x in per_item),
            "by_bucket": by_b,
            "per_item": per_item,
        }

    plan = [
        ("self_only_R3", p_self, 3),
        ("coop_R2", p_coop, 2),
        ("coop_R3", p_coop, 3),
        ("coop_R4", p_coop, 4),
        ("skeptical_R3", p_skep, 3),
        ("exec_witness_R2", p_wit, 2),
        ("exec_witness_R3", p_wit, 3),
    ]
    conds: dict[str, Any] = {}
    for cname, prompts, r_depth in plan:
        gens = ouro_greedy_generate(model, tok, prompts, r_depth, max_new, device, use_kv_cache=use_kv_cache)
        ev = _eval_code_cond(gens, r_depth)
        conds[cname] = ev
        bv = ev["by_bucket"].get("buggy_visible", {})
        print(
            f"    [code {cname:16s}] gold={ev['overall_gold_pass']*100:5.1f}% "
            f"bug_vis_gold={bv.get('gold_pass', float('nan'))*100:5.1f}% copy={bv.get('ast_bug_copy_rate', float('nan'))*100:4.1f}% "
            f"tok={ev['mean_gen_toks']:5.1f} R*tok={ev['mean_loop_token_flops']:6.1f}",
            flush=True,
        )

    # Derived <50ms execution witness-gated policy: PASS -> R=2, FAIL -> R=3
    pass_flags = [w["status"] == "PASS" for w in witnesses]
    gated_items = [
        (r2 if pf else r3)
        for pf, r2, r3 in zip(pass_flags, conds["exec_witness_R2"]["per_item"], conds["exec_witness_R3"]["per_item"])
    ]
    gated_by_b: dict[str, Any] = {}
    for bk in ("valid", "buggy_visible", "stealth_bug"):
        sub = [x for x in gated_items if x["bucket"] == bk]
        if sub:
            gated_by_b[bk] = {
                "n": len(sub),
                "gold_pass": float(np.mean([x["correct"] for x in sub])),
                "ast_bug_copy_rate": float(np.mean([x["ast_bug_copy"] for x in sub])),
                "mean_gen_toks": float(np.mean([x["gen_toks"] for x in sub])),
                "mean_loop_token_flops": float(np.mean([x["loop_depth"] * x["gen_toks"] for x in sub])),
            }
    gated_summary = {
        "n": len(gated_items),
        "frac_routed_early_R2": float(np.mean(pass_flags)),
        "mean_loop_depth": float(np.mean([x["loop_depth"] for x in gated_items])),
        "overall_gold_pass": float(np.mean([x["correct"] for x in gated_items])),
        "truncation_rate": float(np.mean([x["truncated"] for x in gated_items])),
        "mean_gen_toks": float(np.mean([x["gen_toks"] for x in gated_items])),
        "mean_loop_token_flops": float(np.mean([x["loop_depth"] * x["gen_toks"] for x in gated_items])),
        "gold_bits": "".join(str(x["correct"]) for x in gated_items),
        "by_bucket": gated_by_b,
    }

    paired = {
        "witness_gated_vs_coop_R3": mcnemar_exact_bits(gated_summary["gold_bits"], conds["coop_R3"]["gold_bits"]),
        "witness_gated_vs_skeptical_R3": mcnemar_exact_bits(gated_summary["gold_bits"], conds["skeptical_R3"]["gold_bits"]),
    }
    conds_clean = {k: {sk: sv for sk, sv in v.items() if sk != "per_item"} for k, v in conds.items()}
    return {
        "n_tasks": len(mbpp_tasks),
        "bucket_counts": bucket_counts,
        "learned_exit_gate_by_bucket": gate_by_bucket,
        "conditions": conds_clean,
        "witness_gated_r2_r3": gated_summary,
        "paired_mcnemar": paired,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-058: Witness-Gated Looping & Docstring Style-Bias Depth Sweep on Ouro")
    ap.add_argument("--seed", type=int, default=2036)
    ap.add_argument("--n-math-gen", type=int, default=160)
    ap.add_argument("--n-mbpp", type=int, default=90)
    ap.add_argument("--math-max-new", type=int, default=192)
    ap.add_argument("--code-max-new", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--battery-a-only", action="store_true", help="Run only Battery A (exact single-pass docstring bias & stealth AUROC R=1..4)")
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp058")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "draft_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Prepare frozen datasets (math Trust-Ladder + MBPP tasks + external nulls mbpp_171..174)
    mbpp_cache = Path(os.environ.get("MBPP_CACHE", "/tmp/big_probs_mbpp_cache"))
    all_mbpp = load_mbpp_tasks(mbpp_cache)
    mbpp_tasks = all_mbpp[: args.n_mbpp]
    mbpp_null_specs = [t.text for t in all_mbpp[171:175]]

    matched_probs, matched_valid, matched_1slip, wit_v, wit_s = [], [], [], [], []
    mbpp_drafts: list[str] = []
    wit_math_stats: dict[str, Any] = {}
    if not args.battery_a_only:
        problems = generate_trust_ladder_problems(n=args.n_math_gen, seed=args.seed)
        print("::clab::phase generate_15b_drafts", flush=True)
        raw_math_notes, mbpp_drafts = generate_15b_math_and_mbpp_drafts(
            problems, mbpp_tasks, device, dtype, cache_dir
        )

        for p, note in zip(problems, raw_math_notes):
            slipped = edit_genuine_note_one_slip(note, p.subtotal, p.wrong_subtotal)
            if slipped is not None:
                matched_probs.append(p)
                matched_valid.append(note)
                matched_1slip.append(slipped)
                wit_v.append(audit_arithmetic_equations(note))
                wit_s.append(audit_arithmetic_equations(slipped))

        wit_math_stats = {
            "n_pairs": len(matched_probs),
            "valid_verified_rate": float(np.mean([w["status"] == "VERIFIED" for w in wit_v])),
            "slip_detected_tp_rate": float(np.mean([w["status"] == "MISMATCH" for w in wit_s])),
            "slip_missed_verified_rate": float(np.mean([w["status"] == "VERIFIED" for w in wit_s])),
        }
        print(f"Matched equation-structured math pairs: {len(matched_probs)}/{args.n_math_gen} | {wit_math_stats}", flush=True)
        if len(matched_probs) < 40:
            raise RuntimeError(f"Kill criterion violated: only {len(matched_probs)} matched math pairs (<40)")

    model_specs = (
        [
            ("ouro_1p4b", "ByteDance/Ouro-1.4B", False),
            ("ouro_2p6b", "ByteDance/Ouro-2.6B", False),
            ("ouro_1p4b_thinking", "ByteDance/Ouro-1.4B-Thinking", False),
            ("ouro_2p6b_thinking", "ByteDance/Ouro-2.6B-Thinking", False),
        ]
        if args.battery_a_only
        else [
            ("ouro_1p4b", "ByteDance/Ouro-1.4B", False),
            ("ouro_2p6b", "ByteDance/Ouro-2.6B", True),
        ]
    )
    models_out: dict[str, Any] = {}
    for idx, (mkey, mid, run_code) in enumerate(model_specs, start=1):
        print(f"::clab::phase model {mkey}", flush=True)
        tm = time.perf_counter()
        tok, model = load_ouro_model_and_tokenizer(mid, device, dtype)

        print(f"  [{mkey}] Running Battery A (Docstring style-bias & stealth AUROC R=1..4)...", flush=True)
        bat_a = run_battery_a_docstring_judge(model, tok, device, mbpp_null_specs)
        for rk, rv in bat_a["by_depth"].items():
            print(
                f"    [judge {mkey} {rk}] gen_raw={rv['generic_shift_raw']['mean']:+.2f} "
                f"echo_raw={rv['spec_echo_shift_raw']['mean']:+.2f} "
                f"gen_4n={rv['generic_shift_4null']['mean']:+.2f} "
                f"auroc_pl={rv['auroc_plain_raw']:.3f} auroc_conf={rv['auroc_confounded_generic_raw']:.3f}",
                flush=True,
            )

        kv_parity_diff = float("nan")
        use_kv = False
        bat_b = None
        bat_c = None
        if not args.battery_a_only:
            sample_p = format_chat_prompt(tok, build_exp053_item(matched_probs[0].full_question, "coop", matched_valid[0], ""))
            kv_parity_diff = verify_ouro_kv_cache_parity(model, tok, sample_p, device)
            use_kv = bool(math.isfinite(kv_parity_diff) and kv_parity_diff < 0.25)
            print(f"  [{mkey}] DynamicCache KV parity max_abs_diff={kv_parity_diff:.6f} -> use_kv_cache={use_kv}", flush=True)

            print(f"  [{mkey}] Running Battery B (Math delegation & witness-gated looping)...", flush=True)
            bat_b = run_battery_b_math_delegation(
                model, tok, device, matched_probs, matched_valid, matched_1slip,
                wit_v, wit_s, max_new=args.math_max_new, use_kv_cache=use_kv,
            )

            if run_code:
                print(f"  [{mkey}] Running Battery C (MBPP code delegation & <50ms witness-gated looping)...", flush=True)
                bat_c = run_battery_c_code_delegation(
                    model, tok, device, mbpp_tasks, mbpp_drafts, max_new=args.code_max_new, use_kv_cache=use_kv,
                )

        models_out[mkey] = {
            "model_id": mid,
            "kv_cache_parity_max_diff": kv_parity_diff,
            "used_kv_cache": use_kv,
            "elapsed_seconds": time.perf_counter() - tm,
            "battery_a_docstring_judge": bat_a,
            "battery_b_math_delegation": bat_b,
            "battery_c_code_delegation": bat_c,
        }
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"::clab::progress {idx}/{len(model_specs)}", flush=True)

    total_sec = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-058",
        "arms": [],
        "decision": {"verdict": "EXP058_OURO_WITNESS_GATED_LOOPING_COMPLETE"},
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "math_witness_stats": wit_math_stats,
        "models": models_out,
    }
    out_path = out_dir / "exp058_ouro_witness_gated_looping_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-058 -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
