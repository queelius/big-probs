#!/usr/bin/env python3
"""EXP-047: Track 1 Core H1 Tension 1 — B5 7B-Distilled Off-Policy SFT vs. On-Policy Prepend RL.

Tests whether strictly on-policy unsupervised prepend RL (`rl_prepend_log`) preserves cross-domain
transfer geometry (Cloze-50 fluency, MBPP-40 code pass rate, and final-layer hidden-state PCA/CKA/
Cosine/L2 geometry) compared to off-policy teacher SFT distillation (`b5_offpolicy_sft_7b`) from real
`Qwen/Qwen2.5-7B-Instruct` rationales filtered to exact-match answers on 200 GSM8K train problems.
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

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    GSM8KItem,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    _pad_left,
    assemble_sequence,
    evaluate_multitoken_continuation_logits,
    load_gsm8k_split,
    sequence_nll_from_logits,
)
from scripts.exp018_gsm8k_15b_kl_prepend import (
    THOUGHT_CUE_CLOZE,
    THOUGHT_CUE_MATH,
    evaluate_exp018_gsm8k_and_cloze,
    inject_lora,
    reset_all_lora,
    rl_step_with_thought_kl,
)
from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp044_untruncated_and_structured_witness import mcnemar_exact_bits
from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    format_mbpp_policy_prompt,
    load_mbpp_tasks,
)
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import eval_mbpp_unified_decoupled


def compute_representation_drift(
    h_ref: np.ndarray,
    h_arm: np.ndarray,
    top_k: int = 16,
) -> dict[str, float]:
    """Compute exact L2, relative L2, cosine similarity, PCA subspace overlap, and linear CKA."""
    x0 = np.asarray(h_ref, dtype=np.float64)
    x1 = np.asarray(h_arm, dtype=np.float64)
    if x0.shape != x1.shape or x0.ndim != 2 or x0.shape[0] < 2:
        raise ValueError(f"Expected matching 2D matrices with N>=2, got {x0.shape} and {x1.shape}")

    diff = x1 - x0
    l2_per = np.linalg.norm(diff, axis=1)
    ref_norm = np.linalg.norm(x0, axis=1)
    arm_norm = np.linalg.norm(x1, axis=1)
    rel_l2 = l2_per / np.maximum(ref_norm, 1e-8)
    cos = np.sum(x0 * x1, axis=1) / np.maximum(ref_norm * arm_norm, 1e-8)
    cos = np.clip(cos, -1.0, 1.0)

    # Centered matrices for PCA subspace affinity & linear CKA
    c0 = x0 - x0.mean(axis=0, keepdims=True)
    c1 = x1 - x1.mean(axis=0, keepdims=True)

    # Centered Linear CKA: ||C0^T C1||_F^2 / (||C0^T C0||_F * ||C1^T C1||_F)
    # Use Gram matrices K0 = C0 C0^T (N x N) when N < d for speed & numerical accuracy
    k0 = c0 @ c0.T
    k1 = c1 @ c1.T
    num_cka = float(np.sum(k0 * k1))
    den_cka = float(np.linalg.norm(k0, "fro") * np.linalg.norm(k1, "fro"))
    linear_cka = float(np.clip(num_cka / den_cka, 0.0, 1.0)) if den_cka > 1e-12 else 1.0

    # Top-k right singular subspace overlap: (1/k) ||V0_k^T V1_k||_F^2
    k_eff = max(1, min(top_k, x0.shape[0] - 1, x0.shape[1]))
    _, _, vt0 = np.linalg.svd(c0, full_matrices=False)
    _, _, vt1 = np.linalg.svd(c1, full_matrices=False)
    v0 = vt0[:k_eff]  # [k_eff, d]
    v1 = vt1[:k_eff]  # [k_eff, d]
    overlap = float(np.sum((v0 @ v1.T) ** 2) / float(k_eff))
    overlap = float(np.clip(overlap, 0.0, 1.0))

    return {
        "n_prompts": int(x0.shape[0]),
        "hidden_dim": int(x0.shape[1]),
        "top_k": int(k_eff),
        "mean_l2_drift": float(np.mean(l2_per)),
        "mean_rel_l2_drift": float(np.mean(rel_l2)),
        "mean_cosine_sim": float(np.mean(cos)),
        "mean_cosine_dist": float(1.0 - np.mean(cos)),
        "pca_subspace_overlap": overlap,
        "pca_subspace_drift": float(1.0 - overlap),
        "linear_cka": linear_cka,
        "linear_cka_drift": float(1.0 - linear_cka),
    }


@torch.no_grad()
def extract_last_token_hidden_states(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    """Extract final-layer last-token hidden representations (float32) using left padding."""
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    rows: list[np.ndarray] = []
    for s in range(0, len(prompts), batch_size):
        sub = prompts[s : s + batch_size]
        enc = tokenizer(sub, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        last_h = out.hidden_states[-1][:, -1, :].float().cpu().numpy()
        rows.append(last_h)
    tokenizer.padding_side = prev_side
    return np.concatenate(rows, axis=0)


def generate_teacher_7b_rationales(
    teacher_model_id: str,
    gsm_train: list[GSM8KItem],
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int = 128,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Generate real Qwen2.5-7B-Instruct rationales on GSM8K train and filter to exact-match answers."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"::clab::phase teacher_7b_gen", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(teacher_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    teacher = AutoModelForCausalLM.from_pretrained(teacher_model_id, dtype=dtype).to(device)
    teacher.eval()

    records: list[dict[str, Any]] = []
    n_correct = 0
    with torch.no_grad():
        for s in range(0, len(gsm_train), batch_size):
            sub = gsm_train[s : s + batch_size]
            p_strs = []
            for it in sub:
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "Solve the math word problem step by step concisely in under 65 words "
                            "and end with '#### <integer>'."
                        ),
                    },
                    {"role": "user", "content": f"Question: {it.question}"},
                ]
                p_strs.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            enc = tok(p_strs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            pw = enc["input_ids"].shape[1]
            out = teacher.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=int(tok.pad_token_id),
                use_cache=True,
            )
            for i, it in enumerate(sub):
                txt = tok.decode(out[i, pw:].tolist(), skip_special_tokens=True).strip()
                pred = extract_final_int(txt)
                ok = bool(pred == it.answer_str)
                if ok:
                    n_correct += 1
                records.append(
                    {
                        "idx": s + i,
                        "question": it.question,
                        "prompt": it.prompt,
                        "answer_str": it.answer_str,
                        "teacher_text": txt,
                        "teacher_pred": pred,
                        "exact_match": ok,
                    }
                )
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"Teacher {teacher_model_id}: {n_correct}/{len(gsm_train)} ({100*n_correct/max(1,len(gsm_train)):.1f}%) "
        f"exact-match rationales generated in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return records


def sft_prepend_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    thought_prompt_seqs: list[list[int]],
    teacher_thought_seqs: list[list[int]],
    eval_prefix_seqs: list[list[int]],
    target_seqs: list[list[int]],
    *,
    open_ids: list[int],
    close_ids: list[int],
    pad_id: int,
    device: torch.device,
    continuation_sft_weight: float = 0.2,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """One off-policy B5 teacher-distillation SFT step in exact matched prepend format."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # 1. Causal CE on teacher thought tokens given `thought_prompt_seq`
    full_seqs: list[list[int]] = []
    t_lens: list[int] = []
    for tp, tt in zip(thought_prompt_seqs, teacher_thought_seqs):
        full_seqs.append(tp + tt)
        t_lens.append(len(tt))
    inp, attn = _pad_left(full_seqs, pad_id, device)
    pos_ids = (attn.cumsum(dim=1) - 1).clamp(min=0)
    out = model(input_ids=inp, attention_mask=attn, position_ids=pos_ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    labels = inp[:, 1:].clone()
    # Mask everything except the teacher thought tokens at the end of each left-padded row
    bsz, seq_m1 = labels.shape
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for b, tl in enumerate(t_lens):
        if tl > 0:
            mask[b, seq_m1 - tl :] = True
    labels = labels.masked_fill(~mask, -100)
    loss_thought = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)

    # 2. Prepend continuation CE predicting exact answer given teacher thought
    cont_seqs = [
        assemble_sequence(ep, tt, open_ids, close_ids, "prepend")
        for ep, tt in zip(eval_prefix_seqs, teacher_thought_seqs)
    ]
    c_logits, c_tgts, c_mask = evaluate_multitoken_continuation_logits(
        model, cont_seqs, target_seqs, pad_id, device, chunk_size=len(cont_seqs)
    )
    loss_cont = sequence_nll_from_logits(c_logits, c_tgts, c_mask).mean()

    loss_total = loss_thought + continuation_sft_weight * loss_cont
    loss_total.backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
    optimizer.step()

    return {
        "loss_total": float(loss_total.item()),
        "loss_thought_sft": float(loss_thought.item()),
        "loss_cont_sft": float(loss_cont.item()),
    }


def evaluate_all_axes(
    model: nn.Module,
    tokenizer: Any,
    gsm_test: list[GSM8KItem],
    cloze_tok: list[tuple[list[int], list[int], int]],
    mbpp_tasks: list[MBPPTask],
    cloze_prompts: list[str],
    mbpp_prompts: list[str],
    *,
    open_ids: list[int],
    close_ids: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
    eval_batch_size: int = 16,
    h_ref_cloze: np.ndarray | None = None,
    h_ref_mbpp: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate all 4 preregistered axes: GSM8K-100, Cloze-50, MBPP-40, and Hidden-State Drift."""
    ev_gc = evaluate_exp018_gsm8k_and_cloze(
        model,
        tokenizer,
        gsm_test,
        cloze_tok,
        thought_position="prepend",
        open_ids=open_ids,
        close_ids=close_ids,
        thought_len=thought_len,
        pad_id=pad_id,
        device=device,
        batch_size=eval_batch_size,
    )
    ev_mbpp = eval_mbpp_unified_decoupled(model, tokenizer, mbpp_tasks, device, n_samples=4, max_new_tokens=160)
    h_cloze = extract_last_token_hidden_states(model, tokenizer, cloze_prompts, device, batch_size=eval_batch_size)
    h_mbpp = extract_last_token_hidden_states(model, tokenizer, mbpp_prompts, device, batch_size=eval_batch_size)

    drift: dict[str, Any] = {}
    if h_ref_cloze is not None and h_ref_mbpp is not None:
        drift["cloze_50"] = compute_representation_drift(h_ref_cloze, h_cloze, top_k=16)
        drift["mbpp_40"] = compute_representation_drift(h_ref_mbpp, h_mbpp, top_k=16)
        drift["combined_nontarget_90"] = compute_representation_drift(
            np.concatenate([h_ref_cloze, h_ref_mbpp], axis=0),
            np.concatenate([h_cloze, h_mbpp], axis=0),
            top_k=16,
        )

    res = {
        "gsm8k": ev_gc["gsm8k"],
        "cloze": ev_gc["cloze"],
        "mbpp_40": ev_mbpp,
        "representation_drift": drift,
        "hits": ev_gc["hits"],
        "sample_thoughts": ev_gc["sample_thoughts"],
    }
    return res, h_cloze, h_mbpp


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-047: H1 Tension 1 B5 7B-SFT vs On-Policy Prepend RL")
    ap.add_argument("--seed", type=int, default=2047)
    ap.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--n-mbpp-eval", type=int, default=40)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--thought-len", type=int, default=96)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta-kl-thought", type=float, default=0.04)
    ap.add_argument("--lambda-ntp", type=float, default=0.2)
    ap.add_argument("--continuation-sft-weight", type=float, default=0.2)
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp047")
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
    mbpp_all = load_mbpp_tasks(mbpp_cache, limit=260, min_tests=3)
    mbpp_eval = mbpp_all[220 : 220 + args.n_mbpp_eval]
    print(f"Loaded GSM8K ({len(gsm_train)} tr / {len(gsm_test)} te), Cloze ({len(CLOZE_ITEMS)}), MBPP ({len(mbpp_eval)})", flush=True)

    # Phase 0: Generate real Qwen2.5-7B-Instruct teacher rationales (unload before loading 1.5B!)
    teacher_recs = generate_teacher_7b_rationales(
        args.teacher_model, gsm_train, device, dtype, max_new_tokens=128, batch_size=16
    )
    verified_recs = [r for r in teacher_recs if r["exact_match"]]
    if len(verified_recs) < 20:
        raise RuntimeError(f"Too few exact-match 7B teacher rationales: {len(verified_recs)}/{len(teacher_recs)}")

    # Load Qwen2.5-1.5B + LoRA (r=16, alpha=32)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.base_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pad_id = int(ptok.pad_token_id)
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
    inject_lora(model, rank=16, alpha=32.0)

    # Arm 1: base_zero_shot (defines reference hidden-state geometry)
    print("::clab::phase arm base_zero_shot", flush=True)
    reset_all_lora(model)
    base_res, h_ref_cloze, h_ref_mbpp = evaluate_all_axes(
        model,
        ptok,
        gsm_test,
        cloze_tok,
        mbpp_eval,
        cloze_prompts,
        mbpp_prompts,
        open_ids=prepend_open_ids,
        close_ids=prepend_close_ids,
        thought_len=args.thought_len,
        pad_id=pad_id,
        device=device,
    )
    print(
        f"  [base_zero_shot] gsm8k with={base_res['gsm8k']['with_thought_em']*100:.1f}% "
        f"(no={base_res['gsm8k']['no_thought_em']*100:.1f}%) | "
        f"cloze no={base_res['cloze']['no_thought_acc']*100:.1f}% | "
        f"mbpp grd={base_res['mbpp_40']['greedy_gold_pass']*100:.1f}% samp={base_res['mbpp_40']['sampled_gold_rate']*100:.1f}%",
        flush=True,
    )

    # Tokenize verified 7B teacher trajectories (truncated to thought_len=96 for matched interface)
    sft_pool = []
    for r in verified_recs:
        tp = ptok.encode(f"Question: {r['question']}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        tt = ptok.encode(r["teacher_text"], add_special_tokens=False)[: args.thought_len]
        if not tt:
            continue
        ep = ptok.encode(r["prompt"], add_special_tokens=False)
        ans = ptok.encode(r["answer_str"], add_special_tokens=False)
        sft_pool.append((tp, tt, ep, ans))

    # Arm 2: b5_offpolicy_sft_7b (120 steps matched optimizer budget)
    print("::clab::phase arm b5_offpolicy_sft_7b", flush=True)
    t_sft = time.perf_counter()
    torch.manual_seed(args.seed + 1)
    rng_sft = random.Random(args.seed + 1)
    reset_all_lora(model)
    opt_sft = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sft_hist: list[dict[str, Any]] = []
    for step in range(1, args.steps + 1):
        batch = [rng_sft.choice(sft_pool) for _ in range(args.batch_size)]
        st = sft_prepend_step(
            model,
            opt_sft,
            [x[0] for x in batch],
            [x[1] for x in batch],
            [x[2] for x in batch],
            [x[3] for x in batch],
            open_ids=prepend_open_ids,
            close_ids=prepend_close_ids,
            pad_id=pad_id,
            device=device,
            continuation_sft_weight=args.continuation_sft_weight,
        )
        if not math.isfinite(st["loss_total"]):
            raise FloatingPointError(f"Non-finite SFT loss at step {step}: {st}")
        if step == 1 or step % 20 == 0 or step == args.steps:
            sft_hist.append({"step": step, **st})
            print(
                f"  [b5_sft] step {step:3d}/{args.steps}: total={st['loss_total']:.3f} "
                f"th={st['loss_thought_sft']:.3f} cont={st['loss_cont_sft']:.3f}",
                flush=True,
            )
    sft_res, _, _ = evaluate_all_axes(
        model,
        ptok,
        gsm_test,
        cloze_tok,
        mbpp_eval,
        cloze_prompts,
        mbpp_prompts,
        open_ids=prepend_open_ids,
        close_ids=prepend_close_ids,
        thought_len=args.thought_len,
        pad_id=pad_id,
        device=device,
        h_ref_cloze=h_ref_cloze,
        h_ref_mbpp=h_ref_mbpp,
    )
    sft_res["train_seconds"] = time.perf_counter() - t_sft
    sft_res["telemetry_history"] = sft_hist
    d_sft = sft_res["representation_drift"]["combined_nontarget_90"]
    print(
        f"  [b5_offpolicy_sft_7b] gsm8k with={sft_res['gsm8k']['with_thought_em']*100:.1f}% | "
        f"cloze no={sft_res['cloze']['no_thought_acc']*100:.1f}% | "
        f"mbpp grd={sft_res['mbpp_40']['greedy_gold_pass']*100:.1f}% samp={sft_res['mbpp_40']['sampled_gold_rate']*100:.1f}% | "
        f"relL2={d_sft['mean_rel_l2_drift']:.4f} cos={d_sft['mean_cosine_sim']:.5f} "
        f"pca_ov={d_sft['pca_subspace_overlap']:.4f} cka={d_sft['linear_cka']:.4f}",
        flush=True,
    )
    del opt_sft
    print("::clab::progress 1/2", flush=True)

    # Arm 3: onpolicy_prepend_rl (strictly on-policy unsupervised rl_prepend_log; zero teacher rationales!)
    print("::clab::phase arm onpolicy_prepend_rl", flush=True)
    rl_pool = [
        (
            ptok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
            ptok.encode(it.prompt, add_special_tokens=False),
            ptok.encode(it.answer_str, add_special_tokens=False),
        )
        for it in gsm_train
    ]
    t_rl = time.perf_counter()
    torch.manual_seed(args.seed + 2)
    rng_rl = random.Random(args.seed + 2)
    reset_all_lora(model)
    opt_rl = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    rl_hist: list[dict[str, Any]] = []
    for step in range(1, args.steps + 1):
        batch = [rng_rl.choice(rl_pool) for _ in range(args.batch_size)]
        st = rl_step_with_thought_kl(
            model,
            opt_rl,
            [x[0] for x in batch],
            [x[1] for x in batch],
            [x[2] for x in batch],
            thought_position="prepend",
            reward_type="R2_log",
            open_ids=prepend_open_ids,
            close_ids=prepend_close_ids,
            thought_len=args.thought_len,
            group_size=args.group_size,
            pad_id=pad_id,
            device=device,
            temperature=0.8,
            beta_kl_thought=args.beta_kl_thought,
            lambda_ntp=args.lambda_ntp,
            continuation_sft_weight=args.continuation_sft_weight,
            chunk_size=args.chunk_size,
        )
        if not math.isfinite(st["loss_total"]):
            raise FloatingPointError(f"Non-finite RL loss at step {step}: {st}")
        if step == 1 or step % 20 == 0 or step == args.steps:
            rl_hist.append({"step": step, **st})
            print(
                f"  [onpol_rl] step {step:3d}/{args.steps}: rew={st['mean_reward']:+.3f} "
                f"kl={st['loss_kl']:.4f} zvar={st['zero_var_frac']:.2f} drift={st['nothought_seq_nll_drift']:+.3f}",
                flush=True,
            )
    rl_res, _, _ = evaluate_all_axes(
        model,
        ptok,
        gsm_test,
        cloze_tok,
        mbpp_eval,
        cloze_prompts,
        mbpp_prompts,
        open_ids=prepend_open_ids,
        close_ids=prepend_close_ids,
        thought_len=args.thought_len,
        pad_id=pad_id,
        device=device,
        h_ref_cloze=h_ref_cloze,
        h_ref_mbpp=h_ref_mbpp,
    )
    rl_res["train_seconds"] = time.perf_counter() - t_rl
    rl_res["telemetry_history"] = rl_hist
    d_rl = rl_res["representation_drift"]["combined_nontarget_90"]
    print(
        f"  [onpolicy_prepend_rl] gsm8k with={rl_res['gsm8k']['with_thought_em']*100:.1f}% | "
        f"cloze no={rl_res['cloze']['no_thought_acc']*100:.1f}% | "
        f"mbpp grd={rl_res['mbpp_40']['greedy_gold_pass']*100:.1f}% samp={rl_res['mbpp_40']['sampled_gold_rate']*100:.1f}% | "
        f"relL2={d_rl['mean_rel_l2_drift']:.4f} cos={d_rl['mean_cosine_sim']:.5f} "
        f"pca_ov={d_rl['pca_subspace_overlap']:.4f} cka={d_rl['linear_cka']:.4f}",
        flush=True,
    )
    del opt_rl
    print("::clab::progress 2/2", flush=True)

    def _bits(s: str) -> list[int]:
        return [1 if ch == "1" else 0 for ch in s]

    paired_tests = {
        "rl_vs_b5_sft_gsm8k_with": mcnemar_exact_bits(_bits(rl_res["hits"]["gsm8k_with"]), _bits(sft_res["hits"]["gsm8k_with"])),
        "rl_vs_base_gsm8k_with": mcnemar_exact_bits(_bits(rl_res["hits"]["gsm8k_with"]), _bits(base_res["hits"]["gsm8k_no"])),
        "b5_sft_vs_base_gsm8k_with": mcnemar_exact_bits(_bits(sft_res["hits"]["gsm8k_with"]), _bits(base_res["hits"]["gsm8k_no"])),
        "rl_vs_b5_sft_cloze_no": mcnemar_exact_bits(_bits(rl_res["hits"]["cloze_no"]), _bits(sft_res["hits"]["cloze_no"])),
    }

    print(
        "::clab::metric "
        + json.dumps(
            {
                "sft_gsm8k": round(sft_res["gsm8k"]["with_thought_em"], 4),
                "rl_gsm8k": round(rl_res["gsm8k"]["with_thought_em"], 4),
                "sft_mbpp_grd": round(sft_res["mbpp_40"]["greedy_gold_pass"], 4),
                "rl_mbpp_grd": round(rl_res["mbpp_40"]["greedy_gold_pass"], 4),
                "sft_rel_l2": round(d_sft["mean_rel_l2_drift"], 4),
                "rl_rel_l2": round(d_rl["mean_rel_l2_drift"], 4),
            }
        ),
        flush=True,
    )

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp047_h1_b5_sft_vs_onpolicy_rl",
        "exp_id": "EXP-047",
        "arms": [],
        "decision": {"verdict": "EXP047_SHARD_COMPLETE"},
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "teacher_distillation_stats": {
            "teacher_model": args.teacher_model,
            "n_attempted": len(teacher_recs),
            "n_exact_match": len(verified_recs),
            "exact_match_rate": float(len(verified_recs) / max(1, len(teacher_recs))),
            "sft_pool_size": len(sft_pool),
        },
        "results": {
            "base_zero_shot": base_res,
            "b5_offpolicy_sft_7b": sft_res,
            "onpolicy_prepend_rl": rl_res,
        },
        "paired_mcnemar": paired_tests,
    }
    out_path = out_dir / f"exp047_h1_b5_sft_vs_rl_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-047 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
