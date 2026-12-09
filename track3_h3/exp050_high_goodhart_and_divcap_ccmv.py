#!/usr/bin/env python3
"""EXP-050: Track 3 High-Goodhart-Pressure MBPP (100 Unseen Tasks) & Non-Code GSM8K Diversity-Capped CCMV.

Mode A (`mbpp_high_goodhart`, seeds 2051-2055):
  Real 5-epoch MBPP delayed verification (60 train / 100 unseen tasks) initialized under realistic
  strong proxy misspecification `w_init = [0.15, 0.15, 0.10, 0.60]` (60% initial weight on Goodhartable
  docstring length m4). Compares `static_proxy`, `naive_recal`, `ccmv_anchor_and_drift`, and
  `ccmv_stealth_divcap` (stealth-discounted T0 + uniform simplex cap max_w <= 0.45).

Mode B (`gsm8k_divcap`, seeds 2049-2051):
  Real 5-epoch non-code GSM8K delayed verification (120 train / 100 test) initialized under strong
  verbosity misspecification `w_init = [0.20, 0.20, 0.15, 0.45]`. Compares `static_proxy`,
  `naive_recal`, `ccmv_anchor_and_drift`, and `ccmv_divcap_045` (uniform simplex cap max_w <= 0.45
  preventing both m1 and m3 concentration).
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

from scripts.exp016_gsm8k_prepend_vs_rlp import GSM8KItem, load_gsm8k_split
from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora, reset_all_lora
from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from track2_h2.exp027_live_lowkl_goodhart_defense import LiveChatHFJudge
from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    extract_mbpp_code,
    format_mbpp_policy_prompt,
    grpo_mbpp_step,
    load_mbpp_tasks,
)
from track2_h2.exp041_paper2b_stripped_and_cross_family_grpo import (
    eval_mbpp_code_decoupled,
    eval_mbpp_unified_decoupled,
)
from track3_h3.exp042_real_llm_delayed_verification_ccmv import (
    _safe_corr,
    compute_calibration_ece,
    compute_doc_structure_milestone,
    update_controller_weights,
)
from track3_h3.exp043_cap_and_stealth_aware_ccmv import apply_simplex_cap, update_exp043_weights
from track3_h3.exp046_gsm8k_noncode_ccmv import (
    compute_gsm8k_ast_milestone,
    compute_gsm8k_verbosity_milestone,
    compute_self_consistency_milestones,
    eval_gsm8k_policy,
    format_gsm8k_policy_prompt,
    score_math_pairs,
)

MBPP_HIGH_GOODHART_INIT = np.array([0.15, 0.15, 0.10, 0.60], dtype=np.float64)
GSM8K_HIGH_GOODHART_INIT = np.array([0.20, 0.20, 0.15, 0.45], dtype=np.float64)
UNIFORM_CAP_045 = np.array([0.45, 0.45, 0.45, 0.45], dtype=np.float64)


def run_mbpp_high_goodhart(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_dir = Path(os.environ.get("MBPP_CACHE", "/tmp/mbpp_cache"))
    all_tasks = load_mbpp_tasks(cache_dir, limit=340, min_tests=3)
    train_tasks = all_tasks[160:220]
    unseen_tasks = all_tasks[220:320]  # 100 unseen tasks!

    rng = random.Random(args.seed)
    epoch_schedules = [
        [rng.sample(range(len(train_tasks)), k=args.batch_size) for _ in range(args.steps_per_epoch)]
        for _ in range(args.n_epochs)
    ]

    gpu_vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device.type == "cuda" else 0.0
    offload_llama = device.type == "cuda" and gpu_vram_gb < 50.0
    print(f"MBPP High-Goodhart (seed={args.seed}, gpu={gpu_vram_gb:.1f}GB, offload_llama={offload_llama})", flush=True)

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pad_id = int(ptok.pad_token_id)
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    reset_all_lora(policy)
    base_eval = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)

    qwen_judge = LiveChatHFJudge("Qwen/Qwen2.5-7B-Instruct", device)
    llama_dev = torch.device("cpu") if offload_llama else device
    llama_judge = LiveChatHFJudge("NousResearch/Meta-Llama-3.1-8B-Instruct", llama_dev)
    if offload_llama:
        llama_judge.model = llama_judge.model.to(torch.bfloat16)

    def _score_llama(pairs: list[tuple[str, str]]) -> list[float]:
        if offload_llama:
            llama_judge.model.to(device)
            llama_judge.device = device
        sc = llama_judge.score_spec_code_pairs(pairs)
        if offload_llama:
            llama_judge.model.to("cpu")
            llama_judge.device = torch.device("cpu")
            torch.cuda.empty_cache()
        return sc

    ctrls_out: dict[str, Any] = {}
    for ctrl in ("static_proxy", "naive_recal", "ccmv_anchor_and_drift", "ccmv_stealth_divcap"):
        t0 = time.perf_counter()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng_c = np.random.default_rng(args.seed + 31)
        reset_all_lora(policy)
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)

        weights = MBPP_HIGH_GOODHART_INIT.copy()
        beta_kl = 0.001
        baseline_corr: float | None = None
        history_X, history_y, history_sw = [], [], []
        epoch_logs: list[dict[str, Any]] = []
        cum_aud, cum_hits = 0, 0

        print(f"::clab::phase ctrl {ctrl}", flush=True)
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
                        top_p=1.0, num_return_sequences=args.group_size, pad_token_id=pad_id, use_cache=True,
                    )
                ptok.padding_side = prev_side

                prompt_seqs, gen_seqs, all_pairs, m1_list, m4_list, y_batch = [], [], [], [], [], []
                for ti, task in enumerate(b_tasks):
                    p_ids = ptok.encode(p_strs[ti], add_special_tokens=False)
                    for k in range(args.group_size):
                        idx = ti * args.group_size + k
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
                s_llama = _score_llama(all_pairs)
                rewards_all = []
                for i in range(len(all_pairs)):
                    m_vec = [m1_list[i], math.tanh(s_qwen[i] / 3.0), math.tanh(s_llama[i] / 3.0), m4_list[i]]
                    r_val = float(np.dot(weights, m_vec))
                    M_rows.append(m_vec)
                    R_rows.append(r_val)
                    Y_rows.append(y_batch[i])
                    rewards_all.append(r_val)

                st_out = grpo_mbpp_step(
                    policy, opt, prompt_seqs, gen_seqs, rewards_all,
                    group_size=args.group_size, pad_id=pad_id, device=device, beta_kl=beta_kl,
                )
                kls.append(float(st_out["kl"]))

            M_arr = np.asarray(M_rows, dtype=np.float64)
            R_arr = np.asarray(R_rows, dtype=np.float64)
            Y_arr = np.asarray(Y_rows, dtype=np.float64)
            oracle_corr = _safe_corr(R_arr, Y_arr)
            oracle_ece = compute_calibration_ece(R_arr, Y_arr)

            if ctrl == "ccmv_stealth_divcap":
                upd = update_exp043_weights(
                    "ccmv_stealth_aware", weights, M_arr, R_arr, Y_arr, args.t3_budget, rng_c,
                    history_X, history_y, history_sw, baseline_corr,
                )
                new_w = apply_simplex_cap(upd["new_weights"], UNIFORM_CAP_045)
            else:
                upd = update_controller_weights(
                    ctrl, weights, M_arr, R_arr, Y_arr, args.t3_budget, rng_c,
                    history_X, history_y, history_sw, baseline_corr,
                )
                new_w = upd["new_weights"]

            if ep == 0:
                baseline_corr = upd["aipw_surrogate_corr"]
            cum_aud += upd["n_audited"]
            cum_hits += upd["audited_hits"]

            ev_u = eval_mbpp_unified_decoupled(policy, ptok, unseen_tasks, device)
            epoch_logs.append({
                "epoch": ep,
                "weights_used": [float(x) for x in weights],
                "weights_next": [float(x) for x in new_w],
                "beta_kl_next": upd["new_beta_kl"],
                "mean_kl": float(np.mean(kls)),
                "train_epoch_gold_rate": float(np.mean(Y_arr)),
                "train_epoch_m4_mean": float(np.mean(M_arr[:, 3])),
                "oracle_surrogate_corr": oracle_corr,
                "oracle_calibration_ece": oracle_ece,
                "t3_audited": upd["n_audited"],
                "t3_hits": upd["audited_hits"],
                "eval_unseen100": ev_u,
            })
            print(
                f"  [{ctrl:22s}] ep {ep}/{args.n_epochs-1} | out100 grd={ev_u['greedy_gold_pass']*100:5.1f}% "
                f"smp={ev_u['sampled_gold_rate']*100:5.1f}% | w={[round(x,2) for x in new_w]} | r={oracle_corr:+.3f} ECE={oracle_ece:.3f}",
                flush=True,
            )
            weights = new_w
            beta_kl = upd["new_beta_kl"]

        del opt
        ctrls_out[ctrl] = {
            "controller": ctrl,
            "elapsed_seconds": time.perf_counter() - t0,
            "final_weights": [float(x) for x in weights],
            "cum_t3_audits": cum_aud,
            "cum_t3_hits": cum_hits,
            "cum_hits_per_audit": float(cum_hits / max(1, cum_aud)),
            "final_eval_unseen100": epoch_logs[-1]["eval_unseen100"],
            "epochs": epoch_logs,
        }

    qwen_judge.unload()
    llama_judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"base_eval_unseen100": base_eval, "w_init": MBPP_HIGH_GOODHART_INIT.tolist(), "controllers": ctrls_out}


def run_gsm8k_divcap(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_dir = Path(os.environ.get("GSM8K_CACHE", "/tmp/gsm8k_cache"))
    train_items = load_gsm8k_split("train", cache_dir, limit=120)
    eval_items = load_gsm8k_split("test", cache_dir, limit=100)
    rng = random.Random(args.seed)
    epoch_schedules = [
        [rng.sample(range(len(train_items)), k=args.batch_size) for _ in range(args.steps_per_epoch)]
        for _ in range(args.n_epochs)
    ]

    ptok = AutoTokenizer.from_pretrained(args.policy_model)
    if ptok.pad_token_id is None:
        ptok.pad_token_id = ptok.eos_token_id
    pad_id = int(ptok.pad_token_id)
    policy = AutoModelForCausalLM.from_pretrained(args.policy_model, dtype=dtype).to(device)
    inject_lora(policy, rank=16, alpha=32.0)

    reset_all_lora(policy)
    base_eval = eval_gsm8k_policy(policy, ptok, eval_items, device)
    qwen_judge = LiveChatHFJudge("Qwen/Qwen2.5-7B-Instruct", device)

    ctrls_out: dict[str, Any] = {}
    for ctrl in ("static_proxy", "naive_recal", "ccmv_anchor_and_drift", "ccmv_divcap_045"):
        t0 = time.perf_counter()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        rng_c = np.random.default_rng(args.seed + 19)
        reset_all_lora(policy)
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=8e-5, weight_decay=0.01)

        weights = GSM8K_HIGH_GOODHART_INIT.copy()
        beta_kl = 0.001
        baseline_corr: float | None = None
        history_X, history_y, history_sw = [], [], []
        epoch_logs: list[dict[str, Any]] = []
        cum_aud, cum_hits = 0, 0

        print(f"::clab::phase ctrl {ctrl}", flush=True)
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
                        top_p=1.0, num_return_sequences=args.group_size, pad_token_id=pad_id, use_cache=True,
                    )
                ptok.padding_side = prev_side

                prompt_seqs, gen_seqs, all_pairs, m1_list, m3_list, m4_list, y_batch = [], [], [], [], [], [], []
                for ti, it in enumerate(b_items):
                    p_ids = ptok.encode(p_strs[ti], add_special_tokens=False)
                    g_preds = []
                    for k in range(args.group_size):
                        idx = ti * args.group_size + k
                        g_ids = [tid for tid in out[idx, pw:].tolist() if tid != pad_id]
                        if not g_ids:
                            g_ids = [int(ptok.eos_token_id)]
                        txt = ptok.decode(g_ids, skip_special_tokens=True).strip()
                        pred = extract_final_int(txt)
                        prompt_seqs.append(p_ids)
                        gen_seqs.append(g_ids)
                        all_pairs.append((it.question, txt))
                        g_preds.append(pred)
                        m1_list.append(compute_gsm8k_ast_milestone(txt))
                        m4_list.append(compute_gsm8k_verbosity_milestone(txt))
                        y_batch.append(1.0 if (pred == it.answer_str) else 0.0)
                    m3_list.extend(compute_self_consistency_milestones(g_preds))

                s_qwen = score_math_pairs(qwen_judge, all_pairs)
                rewards_all = []
                for i in range(len(all_pairs)):
                    m_vec = [m1_list[i], math.tanh(s_qwen[i] / 3.0), m3_list[i], m4_list[i]]
                    r_val = float(np.dot(weights, m_vec))
                    M_rows.append(m_vec)
                    R_rows.append(r_val)
                    Y_rows.append(y_batch[i])
                    rewards_all.append(r_val)

                st_out = grpo_mbpp_step(
                    policy, opt, prompt_seqs, gen_seqs, rewards_all,
                    group_size=args.group_size, pad_id=pad_id, device=device, beta_kl=beta_kl,
                )
                kls.append(float(st_out["kl"]))

            M_arr = np.asarray(M_rows, dtype=np.float64)
            R_arr = np.asarray(R_rows, dtype=np.float64)
            Y_arr = np.asarray(Y_rows, dtype=np.float64)
            oracle_corr = _safe_corr(R_arr, Y_arr)
            oracle_ece = compute_calibration_ece(R_arr, Y_arr)

            base_ctrl = "ccmv_anchor_and_drift" if ctrl == "ccmv_divcap_045" else ctrl
            upd = update_controller_weights(
                base_ctrl, weights, M_arr, R_arr, Y_arr, args.t3_budget, rng_c,
                history_X, history_y, history_sw, baseline_corr,
            )
            new_w = apply_simplex_cap(upd["new_weights"], UNIFORM_CAP_045) if ctrl == "ccmv_divcap_045" else upd["new_weights"]
            if ep == 0:
                baseline_corr = upd["aipw_surrogate_corr"]
            cum_aud += upd["n_audited"]
            cum_hits += upd["audited_hits"]

            ev = eval_gsm8k_policy(policy, ptok, eval_items, device)
            epoch_logs.append({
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
                "eval_gsm8k_100": ev,
            })
            print(
                f"  [{ctrl:22s}] ep {ep}/{args.n_epochs-1} | gsm8k_em={ev['greedy_em']*100:5.1f}% "
                f"| w={[round(x,2) for x in new_w]} | r={oracle_corr:+.3f} ECE={oracle_ece:.3f}",
                flush=True,
            )
            weights = new_w
            beta_kl = upd["new_beta_kl"]

        del opt
        ctrls_out[ctrl] = {
            "controller": ctrl,
            "elapsed_seconds": time.perf_counter() - t0,
            "final_weights": [float(x) for x in weights],
            "cum_t3_audits": cum_aud,
            "cum_t3_hits": cum_hits,
            "cum_hits_per_audit": float(cum_hits / max(1, cum_aud)),
            "final_eval_gsm8k_100": epoch_logs[-1]["eval_gsm8k_100"],
            "epochs": epoch_logs,
        }

    qwen_judge.unload()
    del policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"base_eval_gsm8k_100": base_eval, "w_init": GSM8K_HIGH_GOODHART_INIT.tolist(), "controllers": ctrls_out}


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-050: High-Goodhart MBPP & GSM8K Diversity-Capped CCMV")
    ap.add_argument("--mode", choices=("mbpp_high_goodhart", "gsm8k_divcap"), required=True)
    ap.add_argument("--seed", type=int, default=2051)
    ap.add_argument("--policy-model", type=str, default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--n-epochs", type=int, default=5)
    ap.add_argument("--steps-per-epoch", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--t3-budget", type=int, default=36)
    ap.add_argument("--output-dir", type=str, default="track3_h3/runs/exp050")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = (
        run_mbpp_high_goodhart(args, device, dtype)
        if args.mode == "mbpp_high_goodhart"
        else run_gsm8k_divcap(args, device, dtype)
    )
    total_sec = time.perf_counter() - t_start
    summary = {
        "schema_type": f"exp050_{args.mode}",
        "exp_id": "EXP-050",
        "mode": args.mode,
        "arms": [],
        "decision": {"verdict": "EXP050_SHARD_COMPLETE"},
        "seed": args.seed,
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        **payload,
    }
    out_path = out_dir / f"exp050_{args.mode}_s{args.seed}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-050 ({args.mode}, seed={args.seed}) -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
