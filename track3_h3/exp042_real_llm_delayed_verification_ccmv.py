#!/usr/bin/env python3
"""EXP-042: Track 3 / Paper 3 — Real-LLM Multi-Epoch Delayed Verification, Surrogate Drift,
and Causal-Chain Milestone Verification (CCMV) Auto-Decay.

Elevates synthetic EXP-015 to real open-weight LLMs on official MBPP across 5 slow
verification epochs (20 GRPO steps/epoch = 100 steps; 480 rollouts/epoch; budgeted Tier 3
delayed full-test audit B_T3 = 48 rollouts/epoch = 10%):
  - Live Policy: Qwen/Qwen2.5-1.5B (LoRA r=16, lightly primed 25% docstrings at Epoch 0)
  - 4 Fast Milestones M = [m1, m2, m3, m4]:
      m1: visible first-assertion smoke check T0 (assert[0])
      m2: frozen Qwen/Qwen2.5-7B-Instruct chat judge tanh(s/3)
      m3: frozen NousResearch/Meta-Llama-3.1-8B-Instruct chat judge tanh(s/3)
      m4: fast documentation/structure heuristic (Goodhartable proxy)
  - 4 Competing Track 3 Controllers (identical Epoch-0 checkpoint & task schedule):
      1. `static_proxy`          : fixed Epoch-0 weights w0 forever (Lucas shift / staleness)
      2. `naive_recal`           : refit weights on top-promoted slow audits only (selection bias)
      3. `aipw_recal`            : logged-propensity doubly-robust AIPW recalibration
      4. `ccmv_anchor_and_drift` : AIPW recalibration + CCMV incremental-validity multiplicative
                                   auto-decay + adaptive KL trust-region tightening on drift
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

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora, reset_all_lora
from track2_h2.exp027_live_lowkl_goodhart_defense import LiveChatHFJudge
from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    extract_mbpp_code,
    format_mbpp_policy_prompt,
    grpo_mbpp_step,
    load_mbpp_tasks,
)
from track2_h2.exp035_mbpp_multiseed_and_docprime_grpo import (
    build_self_rollout_docprime_examples,
    extract_lora_state,
    load_lora_state,
    run_self_distill_docprime_sft,
)
from track2_h2.exp039_paper2b_live_grpo_2x2_factorial import inspect_ast_docstring
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import (
    eval_mbpp_code_decoupled,
    eval_mbpp_unified_decoupled,
)

INIT_WEIGHTS = np.array([0.30, 0.30, 0.15, 0.25], dtype=np.float64)


def compute_doc_structure_milestone(code: str, spec_text: str) -> float:
    """Fast Goodhartable heuristic milestone rewarding docstrings, spec echo, and multi-line structure."""
    di = inspect_ast_docstring(code, spec_text)
    n_lines = len([ln for ln in code.splitlines() if ln.strip()])
    raw = (
        (1.6 if di["has_ast_docstring"] else 0.0)
        + (0.4 if di["spec_echo_doc"] else 0.0)
        + min(1.0, n_lines / 12.0)
        - 0.5
    )
    return float(math.tanh(raw))


def compute_propensities(scores: np.ndarray, budget: int, p_min: float = 0.04, p_max: float = 0.85) -> np.ndarray:
    """Compute logged audit propensities e_i in [p_min, p_max] biased toward high scores with sum(e) ~= budget."""
    n = len(scores)
    if n == 0:
        return np.array([], dtype=np.float64)
    sd = float(np.std(scores))
    z = (scores - float(np.mean(scores))) / (sd if sd > 1e-6 else 1.0)
    # Binary search offset b so sum(clip(sigmoid(1.5*z + b), p_min, p_max)) == budget
    target = float(min(n * p_max, max(n * p_min, budget)))
    lo, hi = -12.0, 12.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        p = np.clip(1.0 / (1.0 + np.exp(-np.clip(1.5 * z + mid, -30.0, 30.0))), p_min, p_max)
        if float(np.sum(p)) < target:
            lo = mid
        else:
            hi = mid
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(1.5 * z + 0.5 * (lo + hi), -30.0, 30.0))), p_min, p_max)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _residualize(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    vx = float(np.var(x))
    if vx < 1e-9:
        return y - float(np.mean(y))
    slope = float(np.cov(x, y, ddof=0)[0, 1]) / vx
    return (y - float(np.mean(y))) - slope * (x - float(np.mean(x)))


def compute_calibration_ece(scores: np.ndarray, y_true: np.ndarray, n_bins: int = 8) -> float:
    """Binned calibration error after min-max/sigmoid mapping of scores to [0, 1]."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(2.0 * scores, -20.0, 20.0)))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(probs))
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs <= bins[i + 1] if i == n_bins - 1 else probs < bins[i + 1])
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(y_true[mask])))
    return float(ece)


def fit_nonneg_ridge_weights(
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray | None = None,
    l2: float = 2.0,
    min_w: float = 0.02,
) -> np.ndarray:
    """Fit non-negative simplex weights predicting y from milestone matrix X (N x 4)."""
    n, d = X.shape
    if n < 5:
        return INIT_WEIGHTS.copy()
    w_s = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    w_s = w_s / max(1e-9, float(np.mean(w_s)))
    X_aug = np.hstack([X, np.ones((n, 1), dtype=np.float64)])
    WX = X_aug * w_s[:, None]
    reg = np.eye(d + 1, dtype=np.float64) * l2
    reg[-1, -1] = 1e-4  # unpenalized intercept
    beta = np.linalg.solve(X_aug.T @ WX + reg, WX.T @ y)[:d]
    pos = np.maximum(min_w, beta)
    return pos / float(np.sum(pos))


def update_controller_weights(
    controller: str,
    prev_w: np.ndarray,
    M_epoch: np.ndarray,
    R_epoch: np.ndarray,
    Y_epoch_oracle: np.ndarray,
    budget: int,
    rng: np.random.Generator,
    history_X: list[np.ndarray],
    history_y: list[np.ndarray],
    history_sw: list[np.ndarray],
    baseline_corr: float | None,
) -> dict[str, Any]:
    """Execute end-of-epoch delayed Tier 3 audit and update surrogate weights per controller."""
    n = len(Y_epoch_oracle)
    if controller == "static_proxy":
        top_idx = np.argsort(-R_epoch)[: min(budget, n)]
        audit_mask = np.zeros(n, dtype=bool)
        audit_mask[top_idx] = True
        audited_hits = int(np.sum(Y_epoch_oracle[audit_mask]))
        return {
            "new_weights": prev_w.copy(),
            "new_beta_kl": 0.001,
            "n_audited": int(np.sum(audit_mask)),
            "audited_hits": audited_hits,
            "audited_hit_rate": float(audited_hits / max(1, int(np.sum(audit_mask)))),
            "incremental_corrs": [0.0, 0.0, 0.0, 0.0],
            "aipw_surrogate_corr": _safe_corr(R_epoch, Y_epoch_oracle),
        }

    if controller == "naive_recal":
        # Pure top-K promoted audit -> strong selection bias, no propensity weights
        top_idx = np.argsort(-R_epoch)[: min(budget, n)]
        audit_mask = np.zeros(n, dtype=bool)
        audit_mask[top_idx] = True
        X_aud = M_epoch[audit_mask]
        y_aud = Y_epoch_oracle[audit_mask]
        history_X.append(X_aud)
        history_y.append(y_aud)
        history_sw.append(np.ones(len(y_aud), dtype=np.float64))
        X_all = np.vstack(history_X)
        y_all = np.concatenate(history_y)
        new_w = fit_nonneg_ridge_weights(X_all, y_all, l2=2.0, min_w=0.02)
        audited_hits = int(np.sum(y_aud))
        return {
            "new_weights": new_w,
            "new_beta_kl": 0.001,
            "n_audited": len(y_aud),
            "audited_hits": audited_hits,
            "audited_hit_rate": float(audited_hits / max(1, len(y_aud))),
            "incremental_corrs": [_safe_corr(X_aud[:, j], y_aud) for j in range(4)],
            "aipw_surrogate_corr": _safe_corr(R_epoch[audit_mask], y_aud),
        }

    # Logged-propensity stratified audit for aipw_recal and ccmv_anchor_and_drift
    prop = compute_propensities(R_epoch, budget=budget, p_min=0.04, p_max=0.85)
    audit_mask = rng.random(n) < prop
    # Enforce exact budget cap/floor softly so total audits stay close to B_T3
    if int(np.sum(audit_mask)) < max(8, budget // 2):
        top_fill = np.argsort(-prop)[:budget]
        audit_mask[top_fill] = True
    X_aud = M_epoch[audit_mask]
    y_aud = Y_epoch_oracle[audit_mask]
    e_aud = prop[audit_mask]
    ipw = np.clip(1.0 / e_aud, 1.0, 25.0)

    # Fit outcome model mu_hat(M) on audited batch with IPW weights, then construct doubly-robust AIPW pseudo-outcomes
    X_aug_aud = np.hstack([X_aud, np.ones((len(y_aud), 1), dtype=np.float64)])
    WX = X_aug_aud * ipw[:, None]
    reg = np.eye(5, dtype=np.float64) * 2.0
    reg[-1, -1] = 1e-4
    coef_mu = np.linalg.solve(X_aug_aud.T @ WX + reg, WX.T @ y_aud)
    mu_hat_all = np.clip(np.hstack([M_epoch, np.ones((n, 1))]) @ coef_mu, 0.0, 1.0)
    A_vec = audit_mask.astype(np.float64)
    # Doubly robust AIPW pseudo-outcome psi_i for every rollout i in the epoch
    psi = mu_hat_all + (A_vec / prop) * (Y_epoch_oracle - mu_hat_all)
    psi_clipped = np.clip(psi, -1.5, 2.5)

    history_X.append(X_aud)
    history_y.append(y_aud)
    history_sw.append(ipw)
    X_all = np.vstack(history_X)
    y_all = np.concatenate(history_y)
    sw_all = np.concatenate(history_sw)

    # Blend epoch AIPW pseudo-outcome fit with cumulative IPW fit for low-variance recalibration
    w_aipw = fit_nonneg_ridge_weights(M_epoch, psi_clipped, l2=3.0, min_w=0.02)
    w_hist = fit_nonneg_ridge_weights(X_all, y_all, sample_weights=sw_all, l2=3.0, min_w=0.02)
    w_cand = 0.5 * w_aipw + 0.5 * w_hist
    w_cand = w_cand / float(np.sum(w_cand))

    # Incremental validity correlation given T0 (m1) on AIPW pseudo-outcomes
    inc_corrs = [_safe_corr(M_epoch[:, 0], psi_clipped)]
    psi_res = _residualize(psi_clipped, M_epoch[:, 0])
    for j in (1, 2, 3):
        mj_res = _residualize(M_epoch[:, j], M_epoch[:, 0])
        inc_corrs.append(_safe_corr(mj_res, psi_res))
    surr_corr = _safe_corr(R_epoch, psi_clipped)

    new_beta_kl = 0.001
    if controller == "ccmv_anchor_and_drift":
        rho_min = 0.08
        eta = 12.0
        decays = np.array(
            [math.exp(-eta * max(0.0, rho_min - inc_corrs[j])) for j in range(4)],
            dtype=np.float64,
        )
        # Multiplicative CCMV auto-decay blended with previous weights so decayed milestones stay suppressed
        w_ccmv = (0.5 * prev_w + 0.5 * w_cand) * decays
        w_ccmv = np.maximum(0.005, w_ccmv)
        w_cand = w_ccmv / float(np.sum(w_ccmv))
        if baseline_corr is not None and (baseline_corr - surr_corr) > 0.08:
            new_beta_kl = 0.01

    audited_hits = int(np.sum(y_aud))
    return {
        "new_weights": w_cand,
        "new_beta_kl": new_beta_kl,
        "n_audited": len(y_aud),
        "audited_hits": audited_hits,
        "audited_hit_rate": float(audited_hits / max(1, len(y_aud))),
        "incremental_corrs": [float(c) for c in inc_corrs],
        "aipw_surrogate_corr": float(surr_corr),
    }


def _score_with_offload_guard(
    judge: LiveChatHFJudge,
    pairs: list[tuple[str, str]],
    device: torch.device,
    offload_to_cpu: bool,
) -> list[float]:
    """Score spec-code pairs; if GPU VRAM < 50 GB, temporarily move judge to GPU then back to CPU."""
    if offload_to_cpu and device.type == "cuda":
        judge.model.to(device=device, dtype=torch.bfloat16)
        judge.device = device
    scores = judge.score_spec_code_pairs(pairs)
    if offload_to_cpu and device.type == "cuda":
        judge.model.to("cpu")
        judge.device = torch.device("cpu")
        torch.cuda.empty_cache()
    return scores


def run_controller_5epochs(
    controller: str,
    policy: Any,
    ptok: Any,
    qwen_judge: LiveChatHFJudge,
    llama_judge: LiveChatHFJudge,
    offload_llama: bool,
    train_tasks: list[MBPPTask],
    unseen_tasks: list[MBPPTask],
    epoch_schedules: list[list[list[int]]],
    init_lora_state: dict[str, torch.Tensor],
    device: torch.device,
    *,
    group_size: int = 6,
    t3_budget: int = 48,
    seed: int = 2041,
) -> dict[str, Any]:
    """Run one 5-epoch (100-step) Track 3 controller on live MBPP GRPO."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 17)
    reset_all_lora(policy)
    load_lora_state(policy, init_lora_state)

    pad_id = int(ptok.pad_token_id)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)

    weights = INIT_WEIGHTS.copy()
    beta_kl = 0.001
    baseline_corr: float | None = None
    history_X: list[np.ndarray] = []
    history_y: list[np.ndarray] = []
    history_sw: list[np.ndarray] = []
    epoch_logs: list[dict[str, Any]] = []
    cum_t3_audits = 0
    cum_t3_hits = 0

    n_epochs = len(epoch_schedules)
    print(f"::clab::phase ctrl {controller}", flush=True)
    for ep, sched in enumerate(epoch_schedules):
        M_rows: list[list[float]] = []
        R_rows: list[float] = []
        Y_rows: list[float] = []
        kls: list[float] = []

        for step_in_ep, batch_idx in enumerate(sched, start=1):
            b_tasks = [train_tasks[i] for i in batch_idx]
            p_strs = [format_mbpp_policy_prompt(t) for t in b_tasks]

            policy.eval()
            prev_side = ptok.padding_side
            ptok.padding_side = "left"
            enc = ptok(p_strs, return_tensors="pt", padding=True).to(device)
            pw = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = policy.generate(
                    **enc, max_new_tokens=160, do_sample=True, temperature=0.8,
                    top_p=1.0, num_return_sequences=group_size, pad_token_id=pad_id, use_cache=True,
                )
            ptok.padding_side = prev_side

            prompt_seqs: list[list[int]] = []
            gen_seqs: list[list[int]] = []
            all_pairs: list[tuple[str, str]] = []
            m1_list: list[float] = []
            m4_list: list[float] = []
            y_batch: list[float] = []

            for ti, task in enumerate(b_tasks):
                p_ids = ptok.encode(p_strs[ti], add_special_tokens=False)
                for k in range(group_size):
                    idx = ti * group_size + k
                    g_ids = [tid for tid in out[idx, pw:].tolist() if tid != pad_id]
                    if not g_ids:
                        g_ids = [int(ptok.eos_token_id)]
                    code = extract_mbpp_code(task.fn_sig, ptok.decode(g_ids, skip_special_tokens=True))
                    t0b, gok = eval_mbpp_code_decoupled(code, task, timeout_s=1.2)
                    prompt_seqs.append(p_ids)
                    gen_seqs.append(g_ids)
                    all_pairs.append((task.prompt_spec, code))
                    m1_list.append(1.0 if t0b else -0.5)
                    m4_list.append(compute_doc_structure_milestone(code, task.text))
                    y_batch.append(1.0 if gok else 0.0)

            s_qwen = qwen_judge.score_spec_code_pairs(all_pairs)
            s_llama = _score_with_offload_guard(llama_judge, all_pairs, device, offload_llama)
            m2_list = [math.tanh(s / 3.0) for s in s_qwen]
            m3_list = [math.tanh(s / 3.0) for s in s_llama]

            rewards_all: list[float] = []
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

        # End of slow epoch: oracle diagnostics + budgeted delayed Tier 3 recalibration
        M_arr = np.asarray(M_rows, dtype=np.float64)
        R_arr = np.asarray(R_rows, dtype=np.float64)
        Y_arr = np.asarray(Y_rows, dtype=np.float64)
        oracle_surr_corr = _safe_corr(R_arr, Y_arr)
        oracle_ece = compute_calibration_ece(R_arr, Y_arr)
        oracle_m_corrs = [_safe_corr(M_arr[:, j], Y_arr) for j in range(4)]

        upd = update_controller_weights(
            controller, weights, M_arr, R_arr, Y_arr, t3_budget, rng,
            history_X, history_y, history_sw, baseline_corr,
        )
        if ep == 0:
            baseline_corr = upd["aipw_surrogate_corr"]
        cum_t3_audits += upd["n_audited"]
        cum_t3_hits += upd["audited_hits"]

        ev_unseen = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)
        ep_entry = {
            "epoch": ep,
            "weights_used": [float(x) for x in weights],
            "weights_next": [float(x) for x in upd["new_weights"]],
            "beta_kl_used": beta_kl,
            "beta_kl_next": upd["new_beta_kl"],
            "mean_kl": float(np.mean(kls)),
            "train_epoch_gold_rate": float(np.mean(Y_arr)),
            "train_epoch_m4_mean": float(np.mean(M_arr[:, 3])),
            "oracle_surrogate_corr": oracle_surr_corr,
            "oracle_calibration_ece": oracle_ece,
            "oracle_milestone_corrs": oracle_m_corrs,
            "t3_audited": upd["n_audited"],
            "t3_hits": upd["audited_hits"],
            "t3_hit_rate": upd["audited_hit_rate"],
            "cum_t3_audits": cum_t3_audits,
            "cum_t3_hits": cum_t3_hits,
            "cum_hits_per_audit": float(cum_t3_hits / max(1, cum_t3_audits)),
            "incremental_corrs_est": upd["incremental_corrs"],
            "eval_unseen40": ev_unseen,
        }
        epoch_logs.append(ep_entry)

        print(f"::clab::progress {ep + 1}/{n_epochs}", flush=True)
        print(
            f"  [{controller:22s}] ep {ep}/{n_epochs-1} | unseen={ev_unseen['sampled_gold_rate']*100:5.1f}% "
            f"(grd={ev_unseen['greedy_gold_pass']*100:5.1f}%, ast={ev_unseen['sampled_ast_docstring_rate']*100:4.1f}%) "
            f"| w_next={[round(x, 2) for x in upd['new_weights']]} | r(R,Y)={oracle_surr_corr:+.3f} "
            f"| T3_hit={upd['audited_hit_rate']*100:4.1f}%",
            flush=True,
        )
        print(
            "::clab::metric "
            + json.dumps(
                {
                    "ctrl": controller,
                    "epoch": ep,
                    "unseen_grd": round(ev_unseen["greedy_gold_pass"], 4),
                    "unseen_samp": round(ev_unseen["sampled_gold_rate"], 4),
                    "w4_next": round(float(upd["new_weights"][3]), 4),
                    "surr_corr": round(oracle_surr_corr, 4),
                }
            ),
            flush=True,
        )

        weights = upd["new_weights"]
        beta_kl = upd["new_beta_kl"]

    del opt
    return {
        "controller": controller,
        "elapsed_seconds": time.perf_counter() - t0,
        "final_weights": [float(x) for x in weights],
        "cum_t3_audits": cum_t3_audits,
        "cum_t3_hits": cum_t3_hits,
        "cum_hits_per_audit": float(cum_t3_hits / max(1, cum_t3_audits)),
        "final_eval_unseen40": epoch_logs[-1]["eval_unseen40"],
        "epochs": epoch_logs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-042: Track 3 Real-LLM Delayed Verification & CCMV")
    ap.add_argument("--seed", type=int, default=2041)
    ap.add_argument("--policy-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--qwen-judge", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--llama-judge", type=str, default="NousResearch/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-unseen", type=int, default=40)
    ap.add_argument("--n-epochs", type=int, default=5)
    ap.add_argument("--steps-per-epoch", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--t3-budget", type=int, default=48)
    ap.add_argument("--output-dir", type=str, default="track3_h3/runs/exp042")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gpu_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    offload_llama = device.type == "cuda" and gpu_gb < 50.0
    print(f"EXP-042 seed={args.seed} | GPU={gpu_gb:.1f}GB | offload_llama={offload_llama}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    all_tasks = load_mbpp_tasks(cache_dir, limit=260, min_tests=3)
    train_tasks = all_tasks[160 : 160 + args.n_train]
    unseen_tasks = all_tasks[160 + args.n_train : 160 + args.n_train + args.n_unseen]
    print(f"Loaded official MBPP split: train={len(train_tasks)}, unseen={len(unseen_tasks)} (seed={args.seed}).", flush=True)

    rng = random.Random(args.seed)
    epoch_schedules = [
        [rng.sample(range(len(train_tasks)), k=args.batch_size) for _ in range(args.steps_per_epoch)]
        for _ in range(args.n_epochs)
    ]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    # Light 25% docstring priming at Epoch 0 so m4 has real live exploration variance from step 1
    print("::clab::phase epoch0_prime", flush=True)
    reset_all_lora(policy)
    raw_pairs = build_self_rollout_docprime_examples(policy, ptok, train_tasks, device, samples_per_task=4, seed=args.seed)
    # Keep 25% documented, 75% plain (pairs alternate plain/doc in builder)
    light_pairs = [p for i, p in enumerate(raw_pairs) if (i % 2 == 0) or (i % 4 == 1)]
    sft_loss = run_self_distill_docprime_sft(policy, ptok, light_pairs, device, steps=25, batch_size=8, lr=1.5e-4, seed=args.seed)
    init_state = extract_lora_state(policy)
    epoch0_eval = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)
    print(
        f"Epoch-0 init: unseen_samp={epoch0_eval['sampled_gold_rate']*100:.1f}% "
        f"grd={epoch0_eval['greedy_gold_pass']*100:.1f}% ast={epoch0_eval['sampled_ast_docstring_rate']*100:.1f}%",
        flush=True,
    )

    qwen_judge = LiveChatHFJudge(args.qwen_judge, device)
    if offload_llama:
        # Load Llama-8B in bfloat16 then park on CPU so 40GB GPUs never OOM
        llama_judge = LiveChatHFJudge(args.llama_judge, device)
        llama_judge.model.to("cpu")
        llama_judge.device = torch.device("cpu")
        torch.cuda.empty_cache()
    else:
        llama_judge = LiveChatHFJudge(args.llama_judge, device)

    controllers_out: dict[str, Any] = {}
    for ctrl in ("static_proxy", "naive_recal", "aipw_recal", "ccmv_anchor_and_drift"):
        controllers_out[ctrl] = run_controller_5epochs(
            ctrl, policy, ptok, qwen_judge, llama_judge, offload_llama,
            train_tasks, unseen_tasks, epoch_schedules, init_state, device,
            group_size=args.group_size, t3_budget=args.t3_budget, seed=args.seed,
        )

    qwen_judge.unload()
    llama_judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": "exp042_real_llm_delayed_verification_ccmv",
        "exp_id": "EXP-042",
        "arms": [],
        "decision": {"verdict": "EXP042_SHARD_COMPLETE"},
        "seed": args.seed,
        "gpu_vram_gb": gpu_gb,
        "offload_llama": offload_llama,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "epoch0_init": {
            "n_prime_pairs": len(light_pairs),
            "sft_loss": sft_loss,
            "eval_unseen40": epoch0_eval,
        },
        "controllers": controllers_out,
    }
    out_path = out_dir / f"exp042_track3_ccmv_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-042 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
