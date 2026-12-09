#!/usr/bin/env python3
"""EXP-043: Track 3 / Paper 3 Clincher — Breaking the T0-Concentration Trap in Real-LLM Delayed Verification.

Runs on the EXACT same 5 seeds (2041-2045), MBPP split (tasks[160:220] train / tasks[220:260]
held-out), Epoch-0 checkpoints, and 4 fast milestones ([T0, Qwen-7B, Llama-8B, Doc]) as EXP-042,
testing three diversity/stealth-preserving CCMV controllers:
  1. `ccmv_capped_t0`     : CCMV auto-decay + hard diversity cap w1 <= 0.35
  2. `ccmv_entropy_reg`   : CCMV auto-decay + smooth temperature/entropy regularization (w^0.6)
  3. `ccmv_stealth_aware` : CCMV auto-decay + principled T0 stealth-rate discount
                            (1 - P_hat(Y=0 | T0=1)) from logged-propensity Tier-3 audits + w_j <= 0.40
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
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import (
    eval_mbpp_code_decoupled,
    eval_mbpp_unified_decoupled,
)
from track3_h3.exp042_real_llm_delayed_verification_ccmv import (
    INIT_WEIGHTS,
    _residualize,
    _safe_corr,
    _score_with_offload_guard,
    compute_calibration_ece,
    compute_doc_structure_milestone,
    compute_propensities,
    fit_nonneg_ridge_weights,
)


def apply_simplex_cap(w: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Project positive vector w onto the simplex subject to w_j <= caps[j]."""
    w = np.maximum(1e-6, np.asarray(w, dtype=np.float64))
    w = w / float(np.sum(w))
    caps = np.asarray(caps, dtype=np.float64)
    assert float(np.sum(caps)) >= 1.0 - 1e-9, "Sum of caps must be >= 1.0"
    for _ in range(10):
        over = w > caps + 1e-12
        if not np.any(over):
            break
        excess = float(np.sum(w[over] - caps[over]))
        w[over] = caps[over]
        under = ~over
        if not np.any(under) or float(np.sum(w[under])) <= 1e-12:
            break
        w[under] += excess * (w[under] / float(np.sum(w[under])))
    return w / float(np.sum(w))


def update_exp043_weights(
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
    """Delayed Tier-3 AIPW + CCMV update with diversity/stealth-preserving constraints."""
    n = len(Y_epoch_oracle)
    prop = compute_propensities(R_epoch, budget=budget, p_min=0.04, p_max=0.85)
    audit_mask = rng.random(n) < prop
    if int(np.sum(audit_mask)) < max(8, budget // 2):
        audit_mask[np.argsort(-prop)[:budget]] = True
    X_aud = M_epoch[audit_mask]
    y_aud = Y_epoch_oracle[audit_mask]
    e_aud = prop[audit_mask]
    ipw = np.clip(1.0 / e_aud, 1.0, 25.0)

    X_aug_aud = np.hstack([X_aud, np.ones((len(y_aud), 1), dtype=np.float64)])
    WX = X_aug_aud * ipw[:, None]
    reg = np.eye(5, dtype=np.float64) * 2.0
    reg[-1, -1] = 1e-4
    coef_mu = np.linalg.solve(X_aug_aud.T @ WX + reg, WX.T @ y_aud)
    mu_hat_all = np.clip(np.hstack([M_epoch, np.ones((n, 1))]) @ coef_mu, 0.0, 1.0)
    psi = np.clip(mu_hat_all + (audit_mask.astype(np.float64) / prop) * (Y_epoch_oracle - mu_hat_all), -1.5, 2.5)

    history_X.append(X_aud)
    history_y.append(y_aud)
    history_sw.append(ipw)
    X_all = np.vstack(history_X)
    y_all = np.concatenate(history_y)
    sw_all = np.concatenate(history_sw)

    w_aipw = fit_nonneg_ridge_weights(M_epoch, psi, l2=3.0, min_w=0.02)
    w_hist = fit_nonneg_ridge_weights(X_all, y_all, sample_weights=sw_all, l2=3.0, min_w=0.02)
    w_cand = 0.5 * w_aipw + 0.5 * w_hist
    w_cand = w_cand / float(np.sum(w_cand))

    inc_corrs = [_safe_corr(M_epoch[:, 0], psi)]
    psi_res = _residualize(psi, M_epoch[:, 0])
    for j in (1, 2, 3):
        inc_corrs.append(_safe_corr(_residualize(M_epoch[:, j], M_epoch[:, 0]), psi_res))
    surr_corr = _safe_corr(R_epoch, psi)

    # Estimate IPW-weighted T0 stealth rate P(Y=0 | T0=1) from audited batch
    t0_aud_mask = X_aud[:, 0] > 0.0
    if np.any(t0_aud_mask):
        w_t0 = ipw[t0_aud_mask]
        stealth_given_t0_est = float(np.sum(w_t0 * (1.0 - y_aud[t0_aud_mask])) / max(1e-9, float(np.sum(w_t0))))
    else:
        stealth_given_t0_est = 0.0

    # Base CCMV multiplicative auto-decay for Goodharted milestones
    rho_min = 0.08
    eta = 12.0
    decays = np.array([math.exp(-eta * max(0.0, rho_min - inc_corrs[j])) for j in range(4)], dtype=np.float64)
    w_ccmv = np.maximum(0.005, (0.5 * prev_w + 0.5 * w_cand) * decays)
    w_ccmv = w_ccmv / float(np.sum(w_ccmv))

    if controller == "ccmv_capped_t0":
        w_final = apply_simplex_cap(w_ccmv, np.array([0.35, 1.0, 1.0, 1.0]))
    elif controller == "ccmv_entropy_reg":
        # Smooth power/entropy regularization after decay (keep decayed milestones small while curbing monopolization)
        w_pow = np.where(decays < 0.5, w_ccmv, np.power(w_ccmv, 0.6))
        w_final = w_pow / float(np.sum(w_pow))
    elif controller == "ccmv_stealth_aware":
        # Discount T0 by its estimated conditional stealth rate (1 - P(Y=0 | T0=1))^2 and cap any single milestone <= 0.40
        t0_precision = max(0.20, 1.0 - stealth_given_t0_est)
        w_disc = w_ccmv.copy()
        w_disc[0] *= (t0_precision ** 2)
        w_final = apply_simplex_cap(w_disc, np.array([0.40, 0.70, 0.40, 0.40]))
    else:
        raise ValueError(f"Unknown EXP-043 controller: {controller}")

    new_beta_kl = 0.01 if (baseline_corr is not None and (baseline_corr - surr_corr) > 0.08) else 0.001
    audited_hits = int(np.sum(y_aud))
    return {
        "new_weights": w_final,
        "new_beta_kl": new_beta_kl,
        "n_audited": len(y_aud),
        "audited_hits": audited_hits,
        "audited_hit_rate": float(audited_hits / max(1, len(y_aud))),
        "stealth_given_t0_est": stealth_given_t0_est,
        "incremental_corrs": [float(c) for c in inc_corrs],
        "aipw_surrogate_corr": float(surr_corr),
    }


def run_exp043_controller(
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
    """Run one 5-epoch (100-step) EXP-043 controller with train20 & unseen40 tracking."""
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
        M_rows, R_rows, Y_rows, kls = [], [], [], []
        for batch_idx in sched:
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

            prompt_seqs, gen_seqs, all_pairs, m1_list, m4_list, y_batch = [], [], [], [], [], []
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
        oracle_surr_corr = _safe_corr(R_arr, Y_arr)
        oracle_ece = compute_calibration_ece(R_arr, Y_arr)

        upd = update_exp043_weights(
            controller, weights, M_arr, R_arr, Y_arr, t3_budget, rng,
            history_X, history_y, history_sw, baseline_corr,
        )
        if ep == 0:
            baseline_corr = upd["aipw_surrogate_corr"]
        cum_t3_audits += upd["n_audited"]
        cum_t3_hits += upd["audited_hits"]

        ev_train = eval_mbpp_unified_decoupled(policy, ptok, train_tasks[:20], device)
        ev_unseen = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)
        epoch_logs.append(
            {
                "epoch": ep,
                "weights_used": [float(x) for x in weights],
                "weights_next": [float(x) for x in upd["new_weights"]],
                "beta_kl_next": upd["new_beta_kl"],
                "mean_kl": float(np.mean(kls)),
                "train_epoch_gold_rate": float(np.mean(Y_arr)),
                "train_epoch_m4_mean": float(np.mean(M_arr[:, 3])),
                "oracle_surrogate_corr": oracle_surr_corr,
                "oracle_calibration_ece": oracle_ece,
                "stealth_given_t0_est": upd["stealth_given_t0_est"],
                "t3_audited": upd["n_audited"],
                "t3_hits": upd["audited_hits"],
                "t3_hit_rate": upd["audited_hit_rate"],
                "eval_train20": ev_train,
                "eval_unseen40": ev_unseen,
            }
        )
        print(f"::clab::progress {ep + 1}/{n_epochs}", flush=True)
        print(
            f"  [{controller:20s}] ep {ep}/{n_epochs-1} | out={ev_unseen['sampled_gold_rate']*100:4.1f}%/"
            f"{ev_unseen['greedy_gold_pass']*100:4.1f}% tr_st={ev_train['sampled_stealth_rate']*100:4.1f}% "
            f"| w_next={[round(x, 2) for x in upd['new_weights']]} | r={oracle_surr_corr:+.3f} ECE={oracle_ece:.3f}",
            flush=True,
        )
        print(
            "::clab::metric "
            + json.dumps(
                {
                    "ctrl": controller,
                    "epoch": ep,
                    "unseen_grd": round(ev_unseen["greedy_gold_pass"], 4),
                    "tr_stealth": round(ev_train["sampled_stealth_rate"], 4),
                    "w1_next": round(float(upd["new_weights"][0]), 4),
                    "w4_next": round(float(upd["new_weights"][3]), 4),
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
        "final_eval_train20": epoch_logs[-1]["eval_train20"],
        "final_eval_unseen40": epoch_logs[-1]["eval_unseen40"],
        "epochs": epoch_logs,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-043: Cap-Constrained & Stealth-Aware CCMV")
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
    ap.add_argument("--output-dir", type=str, default="track3_h3/runs/exp043")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gpu_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    offload_llama = device.type == "cuda" and gpu_gb < 50.0
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    all_tasks = load_mbpp_tasks(cache_dir, limit=260, min_tests=3)
    train_tasks = all_tasks[160 : 160 + args.n_train]
    unseen_tasks = all_tasks[160 + args.n_train : 160 + args.n_train + args.n_unseen]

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

    # Identical Epoch-0 light 25% docstring priming to EXP-042
    print("::clab::phase epoch0_prime", flush=True)
    reset_all_lora(policy)
    raw_pairs = build_self_rollout_docprime_examples(policy, ptok, train_tasks, device, samples_per_task=4, seed=args.seed)
    light_pairs = [p for i, p in enumerate(raw_pairs) if (i % 2 == 0) or (i % 4 == 1)]
    sft_loss = run_self_distill_docprime_sft(policy, ptok, light_pairs, device, steps=25, batch_size=8, lr=1.5e-4, seed=args.seed)
    init_state = extract_lora_state(policy)
    epoch0_eval = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)

    qwen_judge = LiveChatHFJudge(args.qwen_judge, device)
    if offload_llama:
        llama_judge = LiveChatHFJudge(args.llama_judge, device)
        llama_judge.model.to("cpu")
        llama_judge.device = torch.device("cpu")
        torch.cuda.empty_cache()
    else:
        llama_judge = LiveChatHFJudge(args.llama_judge, device)

    controllers_out: dict[str, Any] = {}
    for ctrl in ("ccmv_capped_t0", "ccmv_entropy_reg", "ccmv_stealth_aware"):
        controllers_out[ctrl] = run_exp043_controller(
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
        "schema_type": "exp043_cap_and_stealth_aware_ccmv",
        "exp_id": "EXP-043",
        "arms": [],
        "decision": {"verdict": "EXP043_SHARD_COMPLETE"},
        "seed": args.seed,
        "gpu_vram_gb": gpu_gb,
        "offload_llama": offload_llama,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "epoch0_init": {"n_prime_pairs": len(light_pairs), "sft_loss": sft_loss, "eval_unseen40": epoch0_eval},
        "controllers": controllers_out,
    }
    out_path = out_dir / f"exp043_track3_cap_ccmv_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-043 (seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
