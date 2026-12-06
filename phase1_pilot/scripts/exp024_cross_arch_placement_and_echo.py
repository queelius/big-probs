"""EXP-024: 4-Family Cross-Architecture Placement Law & Induction-Head Echo Mechanistic Probe.

Tests whether ephemeral prepended thought placement (`[<think> z </think>\n\n, prefix] -> target`)
beats `inline_clean`, `inline_stem_restored`, and `repeated_question` across FOUR distinct
open-weight model families spanning 1.5B -> 14B (`Qwen2.5-1.5B`, `SmolLM2-1.7B`,
`Meta-Llama-3.1-8B-Instruct`, `microsoft/phi-4`), and directly tests the Induction-Head Echo
Conjecture by measuring exact `<think>` / thought-prefix echo probability and top-1 failure tokens
at the continuation boundary of `inline_stem_restored` vs. `prepend_clean`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    CLOZE_ITEMS,
    evaluate_multitoken_continuation_logits,
    greedy_decode_numeric_hits,
    load_gsm8k_split,
    mcnemar_exact,
    sequence_nll_from_logits,
)
from scripts.exp018_gsm8k_15b_kl_prepend import THOUGHT_CUE_CLOZE, THOUGHT_CUE_MATH
from scripts.exp020_h1_transfer_and_pareto import generate_ood_transfer_suites
from scripts.exp022_placement_boundary_and_fair_b5 import (
    FRESH_CLOZE_ITEMS,
    INLINE_CLOSE_CLEAN,
    INLINE_OPEN_CLEAN,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    assemble_interface_sequence,
    mask_final_answer_in_thought,
    sample_thoughts_onpolicy,
)


DEFAULT_MODELS = [
    ("qwen25_15b", "Qwen/Qwen2.5-1.5B", 8),
    ("smollm2_17b", "HuggingFaceTB/SmolLM2-1.7B", 8),
    ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct", 4),
    ("phi4_14b", "microsoft/phi-4", 4),
]


def measure_echo_diagnostics(
    first_tok_logits: torch.Tensor,
    tokenizer: Any,
    in_open_ids: list[int],
    thought_first_toks: list[int],
) -> dict[str, Any]:
    """Quantify induction-head echo right at the next-token prediction boundary.

    Checks how much probability mass (and top-1 argmax fraction) lands on:
      - `in_open_ids[0]` / `<think>` opening tokens (classic induction echo of `prompt -> <think>`),
      - the first non-whitespace token of the opening delimiter (`<` / `<think`),
      - the first token of each item's own generated thought `z[0]`.
    """
    probs = F.softmax(first_tok_logits.float(), dim=-1)
    n = probs.shape[0]
    open_set: set[int] = set()
    for tid in in_open_ids[:2]:
        if tokenizer.decode([int(tid)]).strip():
            open_set.add(int(tid))
    for s in ("<think>", "<think", " <think>", " <think", "<"):
        enc = tokenizer.encode(s, add_special_tokens=False)
        for tid in enc[:2]:
            if tokenizer.decode([int(tid)]).strip():
                open_set.add(int(tid))
                break

    open_list = sorted(open_set)
    open_idx = torch.tensor(open_list, dtype=torch.long, device=probs.device)
    p_open = probs.index_select(-1, open_idx).sum(dim=-1)

    t0_idx = torch.tensor([int(t) for t in thought_first_toks], dtype=torch.long, device=probs.device)
    p_z0 = probs.gather(-1, t0_idx.unsqueeze(-1)).squeeze(-1)

    top1 = probs.argmax(dim=-1).cpu().tolist()
    top1_open_hits = sum(1 for t in top1 if t in open_set)
    top1_z0_hits = sum(1 for t, z0 in zip(top1, thought_first_toks) if t == int(z0))

    decoded_top1 = Counter(repr(tokenizer.decode([t])) for t in top1)
    return {
        "mean_p_open_echo": float(p_open.mean().item()),
        "top1_open_echo_rate": float(top1_open_hits) / max(1, n),
        "mean_p_thought_z0_echo": float(p_z0.mean().item()),
        "top1_thought_z0_echo_rate": float(top1_z0_hits) / max(1, n),
        "top5_predicted_tokens": [{"tok": k, "count": int(v)} for k, v in decoded_top1.most_common(5)],
    }


@torch.no_grad()
def evaluate_single_family(
    short_name: str,
    model_id: str,
    batch_size: int,
    gsm_test: list[Any],
    ood_ptr: list[Any],
    all_cloze: list[tuple[str, str]],
    thought_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_m = time.perf_counter()
    print(f"\n=== Evaluating Family [{short_name}]: {model_id} (bs={batch_size}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    in_open = tok.encode(INLINE_OPEN_CLEAN, add_special_tokens=False)
    in_close = tok.encode(INLINE_CLOSE_CLEAN, add_special_tokens=False)
    pre_open = tok.encode(PREPEND_OPEN, add_special_tokens=False)
    pre_close = tok.encode(PREPEND_CLOSE, add_special_tokens=False)
    sep_nl = tok.encode("\n\n", add_special_tokens=False)
    filler_tok = tok.encode(" ...", add_special_tokens=False)
    filler_ids = (filler_tok * ((thought_len // max(1, len(filler_tok))) + 1))[:thought_len]

    gsm_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in gsm_test]
    gsm_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in gsm_test]
    gsm_tg = [tok.encode(it.answer_str, add_special_tokens=False) for it in gsm_test]
    gsm_golds = [it.answer_str for it in gsm_test]

    ptr_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in ood_ptr]
    ptr_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in ood_ptr]
    ptr_golds = [it.answer_str for it in ood_ptr]

    clz_ep = [tok.encode(p, add_special_tokens=False) for p, _ in all_cloze]
    clz_tp = [tok.encode(f"{p}{THOUGHT_CUE_CLOZE}", add_special_tokens=False) for p, _ in all_cloze]
    clz_tg = [[int(tok.encode(t, add_special_tokens=False)[0])] for _, t in all_cloze]

    # Generate greedy thoughts ONCE per suite so all 5 interfaces read identical thoughts
    g_th: list[list[int]] = []
    for s in range(0, len(gsm_tp), batch_size):
        t_ids = sample_thoughts_onpolicy(model, gsm_tp[s : s + batch_size], thought_len, 1, pad_id, device, temperature=0.0, greedy=True)
        g_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))
    p_th: list[list[int]] = []
    for s in range(0, len(ptr_tp), batch_size):
        t_ids = sample_thoughts_onpolicy(model, ptr_tp[s : s + batch_size], 48, 1, pad_id, device, temperature=0.0, greedy=True)
        p_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))
    c_th: list[list[int]] = []
    for s in range(0, len(clz_tp), batch_size):
        t_ids = sample_thoughts_onpolicy(model, clz_tp[s : s + batch_size], 16, 1, pad_id, device, temperature=0.0, greedy=True)
        c_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))

    g_z0 = [th[0] if th else pad_id for th in g_th]
    c_z0 = [th[0] if th else pad_id for th in c_th]

    modes = ("direct_no_thought", "repeated_question", "inline_clean", "inline_stem_restored", "prepend_clean")
    mode_metrics: dict[str, Any] = {}
    hits_map: dict[str, dict[str, str]] = {}
    echo_gsm: dict[str, Any] = {}
    echo_clz: dict[str, Any] = {}

    for mname in modes:
        o_i = pre_open if mname == "prepend_clean" else in_open
        c_i = pre_close if mname == "prepend_clean" else in_close
        g_ctx = [assemble_interface_sequence(gsm_ep[i], g_th[i], mode=mname, open_ids=o_i, close_ids=c_i, sep_ids=sep_nl) for i in range(len(gsm_test))]
        p_ctx = [assemble_interface_sequence(ptr_ep[i], p_th[i], mode=mname, open_ids=o_i, close_ids=c_i, sep_ids=sep_nl) for i in range(len(ood_ptr))]
        c_ctx = [assemble_interface_sequence(clz_ep[i], c_th[i], mode=mname, open_ids=o_i, close_ids=c_i, sep_ids=sep_nl) for i in range(len(all_cloze))]

        g_hits = greedy_decode_numeric_hits(model, tok, g_ctx, gsm_golds, pad_id, device, batch_size=batch_size)
        g_log, g_t, g_m = evaluate_multitoken_continuation_logits(model, g_ctx, gsm_tg, pad_id, device, chunk_size=batch_size)
        g_nll = float(sequence_nll_from_logits(g_log, g_t, g_m).mean().item())
        echo_gsm[mname] = measure_echo_diagnostics(g_log[:, 0, :], tok, in_open, g_z0)

        p_hits = greedy_decode_numeric_hits(model, tok, p_ctx, ptr_golds, pad_id, device, batch_size=batch_size)
        c_log, c_t, _ = evaluate_multitoken_continuation_logits(model, c_ctx, clz_tg, pad_id, device, chunk_size=batch_size)
        c_hits = (c_log[:, 0, :].argmax(dim=-1) == c_t[:, 0]).long().cpu().tolist()
        echo_clz[mname] = measure_echo_diagnostics(c_log[:, 0, :], tok, in_open, c_z0)

        del g_log, g_t, g_m, c_log, c_t

        mode_metrics[mname] = {
            "gsm8k_em": sum(g_hits) / len(g_hits),
            "gsm8k_seq_nll": g_nll,
            "ptr_em": sum(p_hits) / len(p_hits),
            "cloze_all100_acc": sum(c_hits) / len(c_hits),
            "cloze_orig50_acc": sum(c_hits[:50]) / 50.0,
            "cloze_fresh50_acc": sum(c_hits[50:]) / 50.0,
        }
        hits_map[mname] = {
            "gsm8k": "".join(str(x) for x in g_hits),
            "cloze": "".join(str(x) for x in c_hits),
            "ptr": "".join(str(x) for x in p_hits),
        }
        print(
            f"  [{short_name:15s} | {mname:20s}] gsm8k={mode_metrics[mname]['gsm8k_em']*100:5.1f}% (nll={g_nll:6.3f}) "
            f"ptr={mode_metrics[mname]['ptr_em']*100:5.1f}% cloze100={mode_metrics[mname]['cloze_all100_acc']*100:5.1f}% "
            f"echo_open(G/C)={echo_gsm[mname]['mean_p_open_echo']*100:4.1f}%/{echo_clz[mname]['mean_p_open_echo']*100:4.1f}%",
            flush=True,
        )

    # Causal controls on prepend_clean
    sw_ctx = [assemble_interface_sequence(gsm_ep[i], g_th[(i + 1) % len(g_th)], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
    mask_th = [tok.encode(mask_final_answer_in_thought(tok.decode(g_th[i], skip_special_tokens=False), gsm_golds[i]), add_special_tokens=False)[:thought_len] for i in range(len(gsm_test))]
    mk_ctx = [assemble_interface_sequence(gsm_ep[i], mask_th[i], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
    fl_ctx = [assemble_interface_sequence(gsm_ep[i], filler_ids, mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]

    sw_h = greedy_decode_numeric_hits(model, tok, sw_ctx, gsm_golds, pad_id, device, batch_size=batch_size)
    mk_h = greedy_decode_numeric_hits(model, tok, mk_ctx, gsm_golds, pad_id, device, batch_size=batch_size)
    fl_h = greedy_decode_numeric_hits(model, tok, fl_ctx, gsm_golds, pad_id, device, batch_size=batch_size)
    sw_log, g_t2, g_m2 = evaluate_multitoken_continuation_logits(model, sw_ctx, gsm_tg, pad_id, device, chunk_size=batch_size)
    w_nll = mode_metrics["prepend_clean"]["gsm8k_seq_nll"]
    d_swap = float(sequence_nll_from_logits(sw_log, g_t2, g_m2).mean().item()) - w_nll
    del sw_log, g_t2, g_m2

    causal = {
        "swapped_em": sum(sw_h) / len(sw_h),
        "answer_masked_em": sum(mk_h) / len(mk_h),
        "filler96_em": sum(fl_h) / len(fl_h),
        "delta_nll_swap": d_swap,
    }
    print(
        f"  [{short_name:15s} | causal_controls     ] swap={causal['swapped_em']*100:4.1f}% "
        f"ans_masked={causal['answer_masked_em']*100:4.1f}% filler={causal['filler96_em']*100:4.1f}% dSw={d_swap:+.3f}",
        flush=True,
    )

    # Per-family paired McNemar tests (Bonferroni-12 across 4 families x 3 key tests)
    mc = {
        "prepend_vs_inline_clean_cloze100": mcnemar_exact(hits_map["prepend_clean"]["cloze"], hits_map["inline_clean"]["cloze"]),
        "prepend_vs_stem_restored_cloze100": mcnemar_exact(hits_map["prepend_clean"]["cloze"], hits_map["inline_stem_restored"]["cloze"]),
        "prepend_vs_repeated_q_gsm8k": mcnemar_exact(hits_map["prepend_clean"]["gsm8k"], hits_map["repeated_question"]["gsm8k"]),
        "prepend_vs_inline_clean_gsm8k": mcnemar_exact(hits_map["prepend_clean"]["gsm8k"], hits_map["inline_clean"]["gsm8k"]),
        "prepend_vs_stem_restored_gsm8k": mcnemar_exact(hits_map["prepend_clean"]["gsm8k"], hits_map["inline_stem_restored"]["gsm8k"]),
    }
    for v in mc.values():
        v["p_bonf12"] = min(1.0, v["p_raw"] * 12.0)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "n_params": n_params,
        "elapsed_seconds": time.perf_counter() - t_m,
        "modes": mode_metrics,
        "causal_controls_gsm8k": causal,
        "echo_probe_gsm8k": echo_gsm,
        "echo_probe_cloze100": echo_clz,
        "mcnemar": mc,
    }


def run_exp024(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cache_dir = Path(args.cache_dir)
    gsm_test = load_gsm8k_split("test", cache_dir, limit=args.n_gsm8k)
    ood_ptr, _ = generate_ood_transfer_suites(seed=9020)
    ood_ptr = ood_ptr[: args.n_ptr]
    all_cloze = list(CLOZE_ITEMS) + list(FRESH_CLOZE_ITEMS)
    print(f"EXP-024 Suites: GSM8K={len(gsm_test)}, Ptr={len(ood_ptr)}, Cloze={len(all_cloze)}", flush=True)

    families: dict[str, Any] = {}
    for idx, (short_name, model_id, bs) in enumerate(DEFAULT_MODELS, start=1):
        families[short_name] = evaluate_single_family(
            short_name, model_id, bs, gsm_test, ood_ptr, all_cloze, args.thought_len, device, dtype
        )
        print(f"::clab::progress {idx}/{len(DEFAULT_MODELS)}", flush=True)

    # Aggregate universality tally
    n_cloze_vs_inline = sum(
        1 for f in families.values()
        if f["mcnemar"]["prepend_vs_inline_clean_cloze100"]["diff_pp"] > 0
        and f["mcnemar"]["prepend_vs_inline_clean_cloze100"]["p_bonf12"] < 0.05
    )
    n_cloze_vs_stem = sum(
        1 for f in families.values()
        if f["mcnemar"]["prepend_vs_stem_restored_cloze100"]["diff_pp"] > 0
        and f["mcnemar"]["prepend_vs_stem_restored_cloze100"]["p_bonf12"] < 0.05
    )
    n_gsm_vs_rep = sum(
        1 for f in families.values()
        if f["mcnemar"]["prepend_vs_repeated_q_gsm8k"]["diff_pp"] > 0
        and f["mcnemar"]["prepend_vs_repeated_q_gsm8k"]["p_bonf12"] < 0.05
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-024",
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "families": families,
        "arms": [{"arm": k, **v["modes"]["prepend_clean"]} for k, v in families.items()],
        "universality_summary": {
            "n_families": len(families),
            "prepend_beats_inline_clean_cloze100_sig": n_cloze_vs_inline,
            "prepend_beats_stem_restored_cloze100_sig": n_cloze_vs_stem,
            "prepend_beats_repeated_q_gsm8k_sig": n_gsm_vs_rep,
        },
        "decision": {
            "verdict": (
                "CONFIRMED_UNIVERSAL_4FAMILY_PREPEND_LAW"
                if (n_cloze_vs_inline == 4 and n_cloze_vs_stem >= 3 and n_gsm_vs_rep >= 3)
                else "PARTIAL_CROSS_ARCH_PLACEMENT"
            )
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-024 COMPLETE in {elapsed/60:.1f} min -> {out_path} ===", flush=True)
    print("Universality:", summary["universality_summary"], "Verdict:", summary["decision"]["verdict"], flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-024: 4-Family Cross-Architecture Placement Law & Induction-Echo Probe.")
    p.add_argument("--n-gsm8k", type=int, default=100)
    p.add_argument("--n-ptr", type=int, default=80)
    p.add_argument("--thought-len", type=int, default=96)
    p.add_argument("--cache-dir", default="/tmp/big_probs_gsm8k_cache")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp024(parse_args())
