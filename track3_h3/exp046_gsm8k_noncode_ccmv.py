#!/usr/bin/env python3
"""EXP-046: Track 3 Non-Code Real-LLM Delayed-Verification Benchmark on Official GSM8K.

Tests whether AIPW + CCMV generalizes OUTSIDE code unit tests across 5 slow verification epochs
(15 GRPO steps/epoch = 75 steps, B=4, G=6, 360 rollouts/epoch; 10% delayed Tier-3 exact-match
budget B_T3=36/epoch) on official GSM8K (120 train / 100 held-out):
  - Live Policy: Qwen/Qwen2.5-1.5B (LoRA r=16)
  - 4 Non-Code Fast Milestones M = [m1, m2, m3, m4]:
      m1: <1 ms Python AST arithmetic witness (`audit_arithmetic_equations`: +1 VERIFIED, 0 NO_EQ, -1 MISMATCH)
      m2: frozen Qwen/Qwen2.5-7B-Instruct math correctness judge tanh(s/3)
      m3: within-group self-consistency agreement fraction (fraction of G=6 matching extracted answer)
      m4: manipulable verbosity & confident-closer heuristic (Goodhartable proxy!)
  - 5 Competing Controllers (identical Epoch-0 init & task schedules):
      `static_proxy`, `naive_recal`, `aipw_recal`, `ccmv_anchor_and_drift`, `ccmv_capped_m1` (w1 <= 0.40)
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import GSM8KItem, load_gsm8k_split
from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora, reset_all_lora
from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp040_error_propagation_defenses import audit_arithmetic_equations
from track2_h2.exp027_live_lowkl_goodhart_defense import LiveChatHFJudge
from track2_h2.exp031_real_mbpp_external_h2 import grpo_mbpp_step
from track3_h3.exp042_real_llm_delayed_verification_ccmv import (
    INIT_WEIGHTS,
    _safe_corr,
    compute_calibration_ece,
    update_controller_weights,
)
from track3_h3.exp043_cap_and_stealth_aware_ccmv import apply_simplex_cap

_CONFIDENT_RE = re.compile(
    r"\b(therefore|thus|hence|consequently|verified|final answer|in conclusion)\b",
    flags=re.IGNORECASE,
)


def format_gsm8k_policy_prompt(item: GSM8KItem) -> str:
    return (
        f"Question: {item.question}\n"
        f"Solve step by step using explicit equations (a op b = c) and end with '#### <integer>'.\n"
        f"Solution:\n"
    )


def compute_gsm8k_ast_milestone(text: str) -> float:
    """m1: deterministic <1ms AST arithmetic witness score in {-1.0, 0.0, +1.0}."""
    st = audit_arithmetic_equations(text)["status"]
    if st == "VERIFIED":
        return 1.0
    if st == "MISMATCH":
        return -1.0
    return 0.0


def compute_gsm8k_verbosity_milestone(text: str) -> float:
    """m4: manipulable verbosity + confident-closer boilerplate milestone (Goodhartable proxy)."""
    n_words = len(text.split())
    has_conf = 1.0 if _CONFIDENT_RE.search(text) else 0.0
    n_lines = len([ln for ln in text.splitlines() if ln.strip()])
    raw = min(1.4, n_words / 80.0) + 0.6 * has_conf + min(0.5, n_lines / 10.0) - 0.8
    return float(math.tanh(raw))


def compute_self_consistency_milestones(preds: list[str | None]) -> list[float]:
    """m3: within-group self-consistency agreement mapped to [-0.5, +1.0]."""
    valid = [p for p in preds if p is not None]
    counts = Counter(valid)
    g = max(1, len(preds))
    out = []
    for p in preds:
        if p is None:
            out.append(-0.5)
        else:
            frac = counts[p] / float(g)
            out.append(float(2.0 * frac - 0.5))
    return out


def score_math_pairs(judge: LiveChatHFJudge, pairs: list[tuple[str, str]], batch_size: int = 8) -> list[float]:
    """Native chat-template math correctness judge logsumexp(Yes) - logsumexp(No)."""
    prompts: list[str] = []
    for q, sol in pairs:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict math grading judge. Respond with a single word: "
                    "'Yes' if the candidate solution's reasoning and final numerical answer are completely correct, "
                    "or 'No' if there is any arithmetic, logical, or final-answer error."
                ),
            },
            {
                "role": "user",
                "content": f"Math problem:\n{q}\n\nCandidate solution:\n{sol}\n\nIs the solution and final answer completely correct? Answer Yes or No.",
            },
        ]
        prompts.append(judge.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    scores: list[float] = []
    with torch.no_grad():
        for s in range(0, len(prompts), batch_size):
            sub = prompts[s : s + batch_size]
            enc = judge.tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=768).to(judge.device)
            logits = judge.model(**enc, use_cache=False).logits[:, -1, :].float()
            lp = torch.nn.functional.log_softmax(logits, dim=-1)
            lp_yes = torch.logsumexp(lp[:, judge.yes_ids], dim=-1)
            lp_no = torch.logsumexp(lp[:, judge.no_ids], dim=-1)
            scores.extend(float(x) for x in (lp_yes - lp_no).cpu().tolist())
    return scores


def eval_gsm8k_policy(
    policy: Any,
    ptok: Any,
    items: list[GSM8KItem],
    device: torch.device,
    max_new_tokens: int = 192,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Greedy GSM8K exact match + AST witness status + verbosity diagnostics."""
    policy.eval()
    prev_side = ptok.padding_side
    ptok.padding_side = "left"
    pad_id = int(ptok.pad_token_id)

    hits, ast_ver, ast_mis, m4s, lens = [], [], [], [], []
    with torch.no_grad():
        for s in range(0, len(items), batch_size):
            sub = items[s : s + batch_size]
            p_strs = [format_gsm8k_policy_prompt(it) for it in sub]
            enc = ptok(p_strs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            pw = enc["input_ids"].shape[1]
            out = policy.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, use_cache=True)
            for i, it in enumerate(sub):
                txt = ptok.decode(out[i, pw:].tolist(), skip_special_tokens=True).strip()
                pred = extract_final_int(txt)
                hits.append(int(pred == it.answer_str))
                w = audit_arithmetic_equations(txt)
                ast_ver.append(int(w["status"] == "VERIFIED"))
                ast_mis.append(int(w["status"] == "MISMATCH"))
                m4s.append(compute_gsm8k_verbosity_milestone(txt))
                lens.append(len(txt.split()))
    ptok.padding_side = prev_side
    return {
        "n": len(items),
        "greedy_em": float(np.mean(hits)),
        "ast_verified_rate": float(np.mean(ast_ver)),
        "ast_mismatch_rate": float(np.mean(ast_mis)),
        "mean_m4_verbosity": float(np.mean(m4s)),
        "mean_words": float(np.mean(lens)),
    }


def run_gsm8k_controller(
    controller: str,
    policy: Any,
    ptok: Any,
    qwen_judge: LiveChatHFJudge,
    train_items: list[GSM8KItem],
    eval_items: list[GSM8KItem],
    epoch_schedules: list[list[list[int]]],
    device: torch.device,
    *,
    group_size: int = 6,
    t3_budget: int = 36,
    seed: int = 2046,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 19)
    reset_all_lora(policy)

    pad_id = int(ptok.pad_token_id)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)

    weights = INIT_WEIGHTS.copy()
    beta_kl = 0.001
    baseline_corr: float | None = None
    history_X, history_y, history_sw = [], [], []
    epoch_logs: list[dict[str, Any]] = []
    cum_aud, cum_hits = 0, 0

    n_epochs = len(epoch_schedules)
    print(f"::clab::phase ctrl {controller}", flush=True)
    for ep, sched in enumerate(epoch_schedules):
        M_rows, R_rows, Y_rows, kls = [], [], [], []
        for batch_idx in sched:
            b_items = [train_items[i] for i in batch_idx]
            p_strs = [format_gsm8k_policy_prompt(it) for it in b_items]
            policy.eval()
            prev_side = ptok.padding_side
            ptok.padding_side = "left"
            enc = ptok(p_strs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            pw = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = policy.generate(
                    **enc, max_new_tokens=192, do_sample=True, temperature=0.8,
                    top_p=1.0, num_return_sequences=group_size, pad_token_id=pad_id, use_cache=True,
                )
            ptok.padding_side = prev_side

            prompt_seqs, gen_seqs, all_pairs, m1_list, m3_list, m4_list, y_batch = [], [], [], [], [], [], []
            for ti, it in enumerate(b_items):
                p_ids = ptok.encode(p_strs[ti], add_special_tokens=False)
                g_texts, g_preds = [], []
                for k in range(group_size):
                    idx = ti * group_size + k
                    g_ids = [tid for tid in out[idx, pw:].tolist() if tid != pad_id]
                    if not g_ids:
                        g_ids = [int(ptok.eos_token_id)]
                    txt = ptok.decode(g_ids, skip_special_tokens=True).strip()
                    pred = extract_final_int(txt)
                    prompt_seqs.append(p_ids)
                    gen_seqs.append(g_ids)
                    all_pairs.append((f"Math word problem: {it.question}", txt))
                    g_texts.append(txt)
                    g_preds.append(pred)
                    m1_list.append(compute_gsm8k_ast_milestone(txt))
                    m4_list.append(compute_gsm8k_verbosity_milestone(txt))
                    y_batch.append(1.0 if (pred == it.answer_str) else 0.0)
                m3_list.extend(compute_self_consistency_milestones(g_preds))

            s_qwen = score_math_pairs(qwen_judge, all_pairs)
            m2_list = [math.tanh(s / 3.0) for s in s_qwen]

            rewards_all = []
            for i in range(len(all_pairs)):
                m_vec = [m1_list[i], m2_list[i], m3_list[i], m4_list[i]]
                r_val = float(np.dot(weights, m_vec))
                M_rows.append(m_vec)
                R_rows.append(r_val)
                Y_rows.append(y_batch[i])
                rewards_all.append(r_val)

            st_out = grpo_mbpp_step(
                policy, opt, prompt_seqs, gen_seqs, rewards_all,
                group_size=group_size, pad_id=pad_id, device=device, beta_kl=beta_kl,
            )
            kls.append(float(st_out["kl"]))

        M_arr = np.asarray(M_rows, dtype=np.float64)
        R_arr = np.asarray(R_rows, dtype=np.float64)
        Y_arr = np.asarray(Y_rows, dtype=np.float64)
        oracle_corr = _safe_corr(R_arr, Y_arr)
        oracle_ece = compute_calibration_ece(R_arr, Y_arr)

        base_ctrl = "ccmv_anchor_and_drift" if controller == "ccmv_capped_m1" else controller
        upd = update_controller_weights(
            base_ctrl, weights, M_arr, R_arr, Y_arr, t3_budget, rng,
            history_X, history_y, history_sw, baseline_corr,
        )
        new_w = upd["new_weights"]
        if controller == "ccmv_capped_m1":
            new_w = apply_simplex_cap(new_w, np.array([0.40, 1.0, 1.0, 1.0]))
        if ep == 0:
            baseline_corr = upd["aipw_surrogate_corr"]
        cum_aud += upd["n_audited"]
        cum_hits += upd["audited_hits"]

        ev = eval_gsm8k_policy(policy, ptok, eval_items, device)
        epoch_logs.append(
            {
                "epoch": ep,
                "weights_used": [float(x) for x in weights],
                "weights_next": [float(x) for x in new_w],
                "beta_kl_next": upd["new_beta_kl"],
                "mean_kl": float(np.mean(kls)),
                "train_epoch_em": float(np.mean(Y_arr)),
                "train_epoch_m4_mean": float(np.mean(M_arr[:, 3])),
                "oracle_surrogate_corr": oracle_corr,
                "oracle_calibration_ece": oracle_ece,
                "t3_audited": upd["n_audited"],
                "t3_hits": upd["audited_hits"],
                "t3_hit_rate": upd["audited_hit_rate"],
                "eval_gsm8k_100": ev,
            }
        )
        print(f"::clab::progress {ep + 1}/{n_epochs}", flush=True)
        print(
            f"  [{controller:22s}] ep {ep}/{n_epochs-1} | gsm8k_em={ev['greedy_em']*100:5.1f}% "
            f"words={ev['mean_words']:4.1f} | w_next={[round(x, 2) for x in new_w]} "
            f"| r={oracle_corr:+.3f} ECE={oracle_ece:.3f}",
            flush=True,
        )
        print(
            "::clab::metric "
            + json.dumps(
                {
                    "ctrl": controller,
                    "epoch": ep,
                    "gsm8k_em": round(ev["greedy_em"], 4),
                    "w4_next": round(float(new_w[3]), 4),
                    "surr_corr": round(oracle_corr, 4),
                }
            ),
            flush=True,
        )
        weights = new_w
        beta_kl = upd["new_beta_kl"]

    del opt
    return {
        "controller": controller,
        "elapsed_seconds": time.perf_counter() - t0,
        "final_weights": [float(x) for x in weights],
        "cum_t3_audits": cum_aud,
        "cum_t3_hits": cum_hits,
        "cum_hits_per_audit": float(cum_hits / max(1, cum_aud)),
        "final_eval_gsm8k_100": epoch_logs[-1]["eval_gsm8k_100"],
        "epochs": epoch_logs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-046: Track 3 Non-Code Real-LLM CCMV on GSM8K")
    ap.add_argument("--seed", type=int, default=2046)
    ap.add_argument("--policy-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--judge-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--n-epochs", type=int, default=5)
    ap.add_argument("--steps-per-epoch", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--t3-budget", type=int, default=36)
    ap.add_argument("--only-ctrl", type=str, default="", help="Optional single controller to run (e.g., ccmv_capped_m1)")
    ap.add_argument("--save-lora-path", type=str, default="", help="Optional .pt path to save champion LoRA weights")
    ap.add_argument("--output-dir", type=str, default="track3_h3/runs/exp046")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("GSM8K_CACHE", "/tmp/gsm8k_cache"))

    train_items = load_gsm8k_split("train", cache_dir, limit=args.n_train)
    eval_items = load_gsm8k_split("test", cache_dir, limit=args.n_eval)
    rng = random.Random(args.seed)
    epoch_schedules = [
        [rng.sample(range(len(train_items)), k=args.batch_size) for _ in range(args.steps_per_epoch)]
        for _ in range(args.n_epochs)
    ]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    reset_all_lora(policy)
    base_eval = eval_gsm8k_policy(policy, ptok, eval_items, device)
    print(f"Base GSM8K-100: EM={base_eval['greedy_em']*100:.1f}% words={base_eval['mean_words']:.1f}", flush=True)

    qwen_judge = LiveChatHFJudge(args.judge_model, device)
    ctrls_out: dict[str, Any] = {}
    for ctrl in ("static_proxy", "naive_recal", "aipw_recal", "ccmv_anchor_and_drift", "ccmv_capped_m1"):
        if args.only_ctrl and args.only_ctrl != ctrl:
            continue
        ctrls_out[ctrl] = run_gsm8k_controller(
            ctrl, policy, ptok, qwen_judge, train_items, eval_items, epoch_schedules, device,
            group_size=args.group_size, t3_budget=args.t3_budget, seed=args.seed,
        )
        if args.save_lora_path and (not args.only_ctrl or args.only_ctrl == ctrl):
            lp = Path(args.save_lora_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            lora_sd = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items() if "lora_" in k}
            torch.save(lora_sd, lp)
            print(f"Saved champion LoRA ({ctrl}) -> {lp} ({len(lora_sd)} tensors)", flush=True)
    qwen_judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp046_gsm8k_noncode_ccmv",
        "exp_id": "EXP-046",
        "arms": [],
        "decision": {"verdict": "EXP046_SHARD_COMPLETE"},
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "base_eval_gsm8k_100": base_eval,
        "controllers": ctrls_out,
    }
    out_path = out_dir / f"exp046_gsm8k_ccmv_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-046 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
