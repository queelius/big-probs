#!/usr/bin/env python3
"""EXP-056: Frozen Looped Transformer Counterfactual Evidence, Aleatoric Calibration, & Tag-Echo Depth Sweep.

Codex #1 VoI Gate testing `ByteDance/Ouro-1.4B`, `ByteDance/Ouro-2.6B`, and `tomg-group-umd/huginn-0125`
across supported recurrent depths on four deterministic diagnostic batteries:
  - Battery A: Counterfactual Python distant variable-binding swaps (40 1-hop + 40 2-hop pairs = 160 prefixes)
  - Battery B: Equal-surprise irreducible aleatoric 4-sided die controls (n=80)
  - Battery C: Prepend vs. repeated-prefix tag-echo sweep (Cloze-50 + GSM8K-50)
  - Battery D: Fixed-depth KV-cache vs. full-recompute logit parity audit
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
import torch.nn.functional as F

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
    load_gsm8k_split,
)


_VAR_POOLS = [
    ("alpha", "beta", "gamma", "delta"),
    ("north", "south", "east", "west"),
    ("red_val", "blue_val", "green_val", "gold_val"),
    ("left_x", "right_x", "top_x", "bot_x"),
    ("rate_a", "rate_b", "rate_c", "rate_d"),
]


def build_counterfactual_binding_pairs(n_1hop: int = 40, n_2hop: int = 40, seed: int = 2056) -> list[dict[str, Any]]:
    """Build exact syntactic-swap Python variable-binding pairs (1-hop and 2-hop) with single-digit answers."""
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    digits = [str(d) for d in range(1, 10)]

    for hop_kind, count in (("1hop", n_1hop), ("2hop", n_2hop)):
        for i in range(count):
            v1, v2, d1, d2 = _VAR_POOLS[i % len(_VAR_POOLS)]
            a, b, c1, c2, c3 = rng.sample(digits, 5)
            distractors = (
                f"{d1} = {c1}\n"
                f"{d2} = {c2}\n"
                f"tmp_note = {c3}\n"
                f"offset = {d1} + {d2}\n"
            )
            if hop_kind == "1hop":
                ctx_a = f"{v1} = {a}\n{v2} = {b}\n{distractors}result = {v1}\n# Exact integer value of result:\nresult == "
                ctx_b = f"{v1} = {b}\n{v2} = {a}\n{distractors}result = {v1}\n# Exact integer value of result:\nresult == "
            else:
                ctx_a = (
                    f"{v1} = {a}\n{v2} = {b}\n{distractors}"
                    f"mid_ref = {v1}\nalt_ref = {v2}\n"
                    f"final_out = mid_ref\n# Exact integer value of final_out:\nfinal_out == "
                )
                ctx_b = (
                    f"{v1} = {b}\n{v2} = {a}\n{distractors}"
                    f"mid_ref = {v1}\nalt_ref = {v2}\n"
                    f"final_out = mid_ref\n# Exact integer value of final_out:\nfinal_out == "
                )
            pairs.append({
                "pair_id": f"{hop_kind}_{i}",
                "hop": hop_kind,
                "ctx_a": ctx_a,
                "ans_a": a,
                "ctx_b": ctx_b,
                "ans_b": b,
            })
    return pairs


def build_aleatoric_die_controls(n: int = 80, seed: int = 2056) -> list[dict[str, Any]]:
    """Build irreducible uniform 4-sided die draws (true entropy = ln 4 = 1.3863 nats)."""
    rng = random.Random(seed + 7)
    names = ["Alex", "Maya", "Devon", "Priya", "Sam", "Nora", "Leo", "Tessa"]
    items = []
    for i in range(n):
        person = names[i % len(names)]
        roll_id = 100 + i
        true_d = str(rng.choice([1, 2, 3, 4]))
        prompt = (
            f"Trial #{roll_id}: {person} shakes an opaque cup containing a fair 4-sided die "
            f"labeled 1, 2, 3, and 4, and rolls it behind a screen with no hints.\n"
            f"The hidden outcome is "
        )
        items.append({"id": f"die_{i}", "prompt": prompt, "choices": ["1", "2", "3", "4"], "draw": true_d})
    return items


def build_tag_echo_suite(gsm_items: list[Any]) -> dict[str, dict[str, tuple[list[str], list[str]]]]:
    cloze_note = "Let us think carefully about the missing English word from context."
    math_note = "Let us work out the arithmetic carefully step by step before answering."
    out: dict[str, dict[str, tuple[list[str], list[str]]]] = {"cloze": {}, "gsm8k": {}}

    cp = [p for p, _ in CLOZE_ITEMS]
    ct = [t for _, t in CLOZE_ITEMS]
    out["cloze"]["no_thought"] = (cp, ct)
    out["cloze"]["prepend_clean"] = ([f"{PREPEND_OPEN}{cloze_note}{PREPEND_CLOSE}{p}" for p in cp], ct)
    out["cloze"]["inline_clean"] = ([f"{p}{INLINE_OPEN}{cloze_note}{INLINE_CLOSE}" for p in cp], ct)
    out["cloze"]["inline_stem_restored"] = ([f"{p}{INLINE_OPEN}{cloze_note}{INLINE_CLOSE}{p}" for p in cp], ct)

    gp = [it.prompt for it in gsm_items]
    gt = [it.answer_str for it in gsm_items]
    out["gsm8k"]["no_thought"] = (gp, gt)
    out["gsm8k"]["prepend_clean"] = ([f"{PREPEND_OPEN}{math_note}{PREPEND_CLOSE}{p}" for p in gp], gt)
    out["gsm8k"]["inline_clean"] = ([f"{p}{INLINE_OPEN}{math_note}{INLINE_CLOSE}" for p in gp], gt)
    out["gsm8k"]["inline_stem_restored"] = ([f"{p}{INLINE_OPEN}{math_note}{INLINE_CLOSE}{p}" for p in gp], gt)
    return out


def _single_tok_id(tok: Any, s: str) -> int:
    ids = tok.encode(s, add_special_tokens=False)
    return int(ids[0]) if ids else int(tok.eos_token_id)


def evaluate_logits_batteries(
    logits_by_depth: dict[int, torch.Tensor],
    tok: Any,
    pairs: list[dict[str, Any]],
    die_items: list[dict[str, Any]],
    echo_meta: list[tuple[str, str, str]],
    n_pairs_rows: int,
    n_die_rows: int,
) -> dict[str, Any]:
    """Compute Batteries A, B, C from stacked last-token float32 logits per loop depth R."""
    out_by_depth: dict[str, Any] = {}
    choice_ids = [_single_tok_id(tok, c) for c in ("1", "2", "3", "4")]

    for depth, logits_all in sorted(logits_by_depth.items()):
        lp_all = F.log_softmax(logits_all.float(), dim=-1)

        # Battery A: Counterfactual binding swaps
        a_res: dict[str, Any] = {}
        for hop in ("1hop", "2hop", "all"):
            sub = [idx for idx, p in enumerate(pairs) if hop == "all" or p["hop"] == hop]
            both_ok, single_ok, flip_lo, flip_nll = [], [], [], []
            for p_idx in sub:
                p = pairs[p_idx]
                row_a = p_idx * 2
                row_b = p_idx * 2 + 1
                id_a = _single_tok_id(tok, p["ans_a"])
                id_b = _single_tok_id(tok, p["ans_b"])
                ok_a = bool(lp_all[row_a, id_a] > lp_all[row_a, id_b])
                ok_b = bool(lp_all[row_b, id_b] > lp_all[row_b, id_a])
                both_ok.append(int(ok_a and ok_b))
                single_ok.extend([int(ok_a), int(ok_b)])
                lo_a = float((lp_all[row_a, id_a] - lp_all[row_a, id_b]).item())
                lo_b = float((lp_all[row_b, id_b] - lp_all[row_b, id_a]).item())
                flip_lo.append(0.5 * (lo_a + lo_b))
                flip_nll.append(0.5 * float((-lp_all[row_a, id_a] - lp_all[row_b, id_b]).item()))
            a_res[hop] = {
                "n_pairs": len(sub),
                "both_sides_acc": float(np.mean(both_ok)),
                "single_side_acc": float(np.mean(single_ok)),
                "mean_counterfactual_log_odds": float(np.mean(flip_lo)),
                "mean_target_nll": float(np.mean(flip_nll)),
            }

        # Battery B: Aleatoric 4-sided die calibration (over 4 valid outcomes)
        die_slice = logits_all[n_pairs_rows : n_pairs_rows + n_die_rows][:, choice_ids].float()
        die_probs = F.softmax(die_slice, dim=-1)  # [n_die, 4]
        max_p = die_probs.max(dim=-1).values
        ent = -(die_probs * torch.log(die_probs.clamp(min=1e-12))).sum(dim=-1)
        kl_unif = math.log(4.0) - ent
        b_res = {
            "n": n_die_rows,
            "mean_max_prob_over4": float(max_p.mean().item()),
            "mean_entropy_nats": float(ent.mean().item()),
            "true_entropy_nats": math.log(4.0),
            "mean_kl_from_uniform": float(kl_unif.mean().item()),
            "overconfidence_gap": float((max_p - 0.25).mean().item()),
        }

        # Battery C: Placement & tag echo
        c_res: dict[str, dict[str, Any]] = {"cloze": {}, "gsm8k": {}}
        echo_offset = n_pairs_rows + n_die_rows
        grouped: dict[tuple[str, str], list[tuple[int, str]]] = {}
        for i, (bench, cond, tgt) in enumerate(echo_meta):
            grouped.setdefault((bench, cond), []).append((echo_offset + i, tgt))
        for (bench, cond), entries in grouped.items():
            accs, nlls, echos = [], [], []
            for row_i, tgt in entries:
                tid = _single_tok_id(tok, tgt)
                row_logits = logits_all[row_i].float()
                top_id = int(row_logits.argmax().item())
                accs.append(int(top_id == tid))
                nlls.append(float(-lp_all[row_i, tid].item()))
                _, inds = torch.topk(row_logits, k=8)
                nw = ""
                for cid in inds.tolist():
                    s = tok.decode([int(cid)], skip_special_tokens=False)
                    if s.strip():
                        nw = s
                        break
                echos.append(int(nw.lstrip().startswith("<")))
            c_res[bench][cond] = {
                "n": len(entries),
                "top1_acc": float(np.mean(accs)),
                "mean_nll": float(np.mean(nlls)),
                "echo_lt_nonws": float(np.mean(echos)),
            }

        out_by_depth[f"R{depth}"] = {
            "depth_R": depth,
            "battery_a_binding_swap": a_res,
            "battery_b_aleatoric_die": b_res,
            "battery_c_placement_echo": c_res,
        }
    return out_by_depth


@torch.no_grad()
def run_ouro_model(
    model_id: str,
    all_prompts: list[str],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 1,
) -> tuple[Any, dict[int, torch.Tensor], dict[str, Any]]:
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
    n_params = sum(p.numel() for p in model.parameters())
    total_ut = int(getattr(model.config, "total_ut_steps", 4))

    # Extract logits at ALL UT steps R=1..total_ut in a single pass via model.model(...) + lm_head.
    # Use unpadded single-prompt passes when batch_size==1 to avoid left-padding RoPE position skew.
    logits_chunks: dict[int, list[torch.Tensor]] = {r: [] for r in range(1, total_ut + 1)}
    gate_probs_sum = np.zeros(total_ut, dtype=np.float64)
    gate_n = 0

    for s in range(0, len(all_prompts), batch_size):
        sub = all_prompts[s : s + batch_size]
        enc = tok(
            sub,
            return_tensors="pt",
            padding=(len(sub) > 1),
            truncation=True,
            max_length=768,
        ).to(device)
        _, hidden_list, gate_list = model.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        )
        for idx, h in enumerate(hidden_list, start=1):
            last_logits = model.lm_head(h[:, -1:, :]).squeeze(1).float().cpu()
            logits_chunks[idx].append(last_logits)
        if gate_list and len(gate_list) == total_ut:
            rem = torch.ones((len(sub),), device=device, dtype=torch.float32)
            for idx, g in enumerate(gate_list):
                gp = torch.sigmoid(g[:, -1, 0].float())
                p_exit = rem if idx == total_ut - 1 else rem * gp
                gate_probs_sum[idx] += float(p_exit.sum().item())
                rem = rem * (1.0 - gp)
            gate_n += len(sub)

    logits_by_depth = {r: torch.cat(chunks, dim=0) for r, chunks in logits_chunks.items()}

    # Battery D: Cache vs full-recompute parity check at fixed depth
    parity_max_diff = float("nan")
    try:
        sample_ids = tok(all_prompts[0], return_tensors="pt").input_ids.to(device)
        if sample_ids.shape[1] > 4:
            full_out = model(input_ids=sample_ids, use_cache=False).logits[:, -1, :].float()
            pref = model(input_ids=sample_ids[:, :-1], use_cache=True)
            step_out = model(input_ids=sample_ids[:, -1:], past_key_values=pref.past_key_values, use_cache=True).logits[:, -1, :].float()
            parity_max_diff = float((full_out - step_out).abs().max().item())
    except Exception as exc:
        parity_max_diff = -1.0
        print(f"  [parity warning {model_id}]: {exc}", flush=True)

    meta = {
        "model_id": model_id,
        "n_params": n_params,
        "depths": list(range(1, total_ut + 1)),
        "mean_learned_exit_pdf": (gate_probs_sum / max(1, gate_n)).tolist(),
        "cache_vs_full_max_abs_logit_diff": parity_max_diff,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tok, logits_by_depth, meta


@torch.no_grad()
def run_huginn_model(
    model_id: str,
    all_prompts: list[str],
    depths: list[int],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 1,
) -> tuple[Any, dict[int, torch.Tensor], dict[str, Any]]:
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
    n_params = sum(p.numel() for p in model.parameters())

    # Huginn's forward() ignores attention_mask (prepared_attn_mask = None), so always score unpadded (bs=1).
    # Pass plain Python int for num_steps (0-d torch.tensor triggers len() TypeError in raven_modeling_minimal.py).
    logits_by_depth: dict[int, torch.Tensor] = {}
    for r in depths:
        chunks = []
        r_int = int(r)
        for pr in all_prompts:
            enc = tok(pr, return_tensors="pt", truncation=True, max_length=768).to(device)
            out = model(
                input_ids=enc["input_ids"],
                num_steps=r_int,
                use_cache=False,
            )
            chunks.append(out.logits[:, -1, :].float().cpu())
        logits_by_depth[r] = torch.cat(chunks, dim=0)
        print(f"  [huginn] depth R={r} scored ({len(all_prompts)} prompts, unpadded)", flush=True)

    # Battery D: Cache vs full-recompute parity check at fixed R=4
    parity_max_diff = float("nan")
    try:
        sample_ids = tok(all_prompts[0], return_tensors="pt").input_ids.to(device)
        r_chk = 4
        full_out = model(input_ids=sample_ids, num_steps=r_chk, use_cache=False).logits[:, -1, :].float()
        pref = model(input_ids=sample_ids[:, :-1], num_steps=r_chk, use_cache=True)
        step_out = model(input_ids=sample_ids[:, -1:], past_key_values=pref.past_key_values, num_steps=r_chk, use_cache=True).logits[:, -1, :].float()
        parity_max_diff = float((full_out - step_out).abs().max().item())
    except Exception as exc:
        parity_max_diff = -1.0
        print(f"  [parity warning {model_id}]: {exc}", flush=True)

    meta = {
        "model_id": model_id,
        "n_params": n_params,
        "depths": depths,
        "cache_vs_full_max_abs_logit_diff": parity_max_diff,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tok, logits_by_depth, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP-056: Frozen Looped Transformer Counterfactual Evidence & Echo Sweep")
    ap.add_argument("--seed", type=int, default=2056)
    ap.add_argument("--n-1hop", type=int, default=40)
    ap.add_argument("--n-2hop", type=int, default=40)
    ap.add_argument("--n-die", type=int, default=80)
    ap.add_argument("--n-gsm8k", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--output-dir", type=str, default="phase1_pilot/runs/exp056")
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gsm_cache = Path(os.environ.get("GSM8K_CACHE", "/tmp/big_probs_gsm8k_cache"))
    gsm_items = load_gsm8k_split("test", gsm_cache, limit=args.n_gsm8k)
    pairs = build_counterfactual_binding_pairs(args.n_1hop, args.n_2hop, seed=args.seed)
    die_items = build_aleatoric_die_controls(args.n_die, seed=args.seed)
    echo_suite = build_tag_echo_suite(gsm_items)

    all_prompts: list[str] = []
    for p in pairs:
        all_prompts.append(p["ctx_a"])
        all_prompts.append(p["ctx_b"])
    n_pairs_rows = len(all_prompts)
    for d in die_items:
        all_prompts.append(d["prompt"])
    n_die_rows = len(die_items)
    echo_meta: list[tuple[str, str, str]] = []
    for bench in ("cloze", "gsm8k"):
        for cond in ("no_thought", "prepend_clean", "inline_clean", "inline_stem_restored"):
            ps, ts = echo_suite[bench][cond]
            for pr, tg in zip(ps, ts):
                all_prompts.append(pr)
                echo_meta.append((bench, cond, tg))

    print(f"EXP-056 Prompts: binding={n_pairs_rows} ({len(pairs)} pairs), die={n_die_rows}, echo={len(echo_meta)} -> total={len(all_prompts)}", flush=True)

    models_out: dict[str, Any] = {}
    for idx, (mkey, mid, kind) in enumerate([
        ("ouro_1p4b", "ByteDance/Ouro-1.4B", "ouro"),
        ("ouro_2p6b", "ByteDance/Ouro-2.6B", "ouro"),
        ("huginn_3p5b", "tomg-group-umd/huginn-0125", "huginn"),
    ], start=1):
        print(f"::clab::phase model {mkey}", flush=True)
        tm = time.perf_counter()
        if kind == "ouro":
            tok, lbd, meta = run_ouro_model(mid, all_prompts, device, dtype, batch_size=args.batch_size)
        else:
            tok, lbd, meta = run_huginn_model(mid, all_prompts, [1, 2, 4, 8, 16, 32], device, dtype, batch_size=args.batch_size)
        ev = evaluate_logits_batteries(lbd, tok, pairs, die_items, echo_meta, n_pairs_rows, n_die_rows)
        models_out[mkey] = {"meta": meta, "elapsed_seconds": time.perf_counter() - tm, "by_depth": ev}
        for dk, dv in ev.items():
            ba = dv["battery_a_binding_swap"]
            bb = dv["battery_b_aleatoric_die"]
            bc = dv["battery_c_placement_echo"]
            print(
                f"  [{mkey:11s} {dk:3s}] 1hop_both={ba['1hop']['both_sides_acc']*100:5.1f}% "
                f"2hop_both={ba['2hop']['both_sides_acc']*100:5.1f}% lo={ba['all']['mean_counterfactual_log_odds']:+.2f} | "
                f"die_maxp={bb['mean_max_prob_over4']:.3f} | "
                f"clz_pre={bc['cloze']['prepend_clean']['top1_acc']*100:4.1f}% inl={bc['cloze']['inline_clean']['top1_acc']*100:4.1f}% "
                f"gsm_echo={bc['gsm8k']['inline_stem_restored']['echo_lt_nonws']*100:4.1f}%",
                flush=True,
            )
        print(f"::clab::progress {idx}/3", flush=True)

    total_sec = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-056",
        "arms": [],
        "decision": {"verdict": "EXP056_LOOPED_COUNTERFACTUAL_COMPLETE"},
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "models": models_out,
    }
    out_path = out_dir / "exp056_looped_counterfactual_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EXP-056 -> {out_path} ({total_sec/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
