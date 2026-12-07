#!/usr/bin/env python3
"""EXP-037: Causal Induction-Head Localization & Ablation on Repeated-Prefix Tag Echo.

Directly answers Astra 6.2's Paper 1B (RQ1) causal MechInterp question:
1. Localizes candidate copying / induction heads on a completely DISJOINT synthetic
   repeated-random-token calibration set (`[seq, seq]`, n=32, L=40) using the standard
   Olsson et al. prefix-matching attention score `attn[pos=i, key=i-L+1]`.
2. On held-out GSM8K-100 & Cloze-100 (exact EXP-024 evaluation sets), zero-ablates
   top-K induction heads (`K in {0, 4, 8, 16, 32}`) vs 3 seeds of LAYER-MATCHED
   random-K heads inside `self_attn.o_proj` input slices on `inline_stem_restored`.
3. Measures BOTH (a) opening `<` tag echo (`top1_open_echo_rate`, `mean_p_open_echo`)
   AND (b) held-out GSM8K EM / Cloze accuracy recovery—plus a control check on
   `prepend_clean`—precisely quantifying how much of the inline placement penalty is
   caused by copying-head tag echo vs residual context disruption.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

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
)
from scripts.exp018_gsm8k_15b_kl_prepend import THOUGHT_CUE_CLOZE, THOUGHT_CUE_MATH
from scripts.exp022_placement_boundary_and_fair_b5 import (
    FRESH_CLOZE_ITEMS,
    INLINE_CLOSE_CLEAN,
    INLINE_OPEN_CLEAN,
    PREPEND_CLOSE,
    PREPEND_OPEN,
    assemble_interface_sequence,
    sample_thoughts_onpolicy,
)
from scripts.exp024_cross_arch_placement_and_echo import measure_echo_diagnostics


DEFAULT_MODELS = [
    ("qwen25_15b", "Qwen/Qwen2.5-1.5B", 8),
    ("smollm2_17b", "HuggingFaceTB/SmolLM2-1.7B", 8),
]


def sample_layer_matched_random_heads(
    top_heads: list[tuple[int, int]],
    n_heads_per_layer: int,
    seed: int,
    exclude_top: bool = True,
) -> list[tuple[int, int]]:
    """Sample random heads with the EXACT same per-layer count as `top_heads`."""
    rng = random.Random(seed)
    by_layer: dict[int, set[int]] = {}
    for l_idx, h_idx in top_heads:
        by_layer.setdefault(l_idx, set()).add(h_idx)

    out: list[tuple[int, int]] = []
    for l_idx, chosen in sorted(by_layer.items()):
        k = len(chosen)
        pool = [h for h in range(n_heads_per_layer) if (not exclude_top or h not in chosen)]
        if len(pool) < k:
            pool = list(range(n_heads_per_layer))
        for h in rng.sample(pool, k=k):
            out.append((l_idx, h))
    return out


@contextmanager
def ablate_attention_heads(model: Any, heads_to_ablate: list[tuple[int, int]]) -> Iterator[None]:
    """Zero-ablate specific `(layer_idx, head_idx)` outputs right before `self_attn.o_proj`."""
    if not heads_to_ablate:
        yield
        return

    by_layer: dict[int, list[int]] = {}
    for l_idx, h_idx in heads_to_ablate:
        by_layer.setdefault(int(l_idx), []).append(int(h_idx))

    n_heads = int(model.config.num_attention_heads)
    hidden = int(model.config.hidden_size)
    head_dim = getattr(model.config, "head_dim", hidden // n_heads)
    layers = model.model.layers

    handles = []
    for l_idx, h_list in by_layer.items():
        o_proj = layers[l_idx].self_attn.o_proj

        def _make_hook(hs: list[int], hd: int):
            def _hook(_mod: Any, inp: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
                x = inp[0].clone()
                for h in hs:
                    x[..., h * hd : (h + 1) * hd] = 0.0
                return (x, *inp[1:])
            return _hook

        handles.append(o_proj.register_forward_pre_hook(_make_hook(h_list, int(head_dim))))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def compute_disjoint_induction_scores(
    model: Any,
    vocab_size: int,
    device: torch.device,
    n_seqs: int = 32,
    seg_len: int = 40,
    seed: int = 2037,
) -> list[dict[str, Any]]:
    """Rank every `(layer, head)` by Olsson et al. prefix-matching attention on disjoint random repeats."""
    rng = random.Random(seed)
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    scores = np.zeros((n_layers, n_heads), dtype=np.float64)

    lo_id = min(1000, max(10, vocab_size // 10))
    hi_id = max(lo_id + 100, vocab_size - 200)

    # Batch size 8 keeps eager attention memory tiny even on 12 GB GPUs
    batch_sz = 8
    seqs: list[list[int]] = []
    for _ in range(n_seqs):
        half = [rng.randint(lo_id, hi_id) for _ in range(seg_len)]
        seqs.append(half + half)

    for s in range(0, len(seqs), batch_sz):
        batch = torch.tensor(seqs[s : s + batch_sz], dtype=torch.long, device=device)
        out = model(input_ids=batch, output_attentions=True, use_cache=False)
        attns = out.attentions  # tuple[n_layers] of (B, H, 2L, 2L)
        # Induction position: query q in [seg_len, 2*seg_len - 1] attends to key (q - seg_len + 1)
        q_idx = torch.arange(seg_len, 2 * seg_len - 1, device=device)
        k_idx = q_idx - seg_len + 1
        for l_idx, a in enumerate(attns):
            # a: (B, H, T, T) -> gather (B, H, seg_len-1)
            ind_mass = a[:, :, q_idx, k_idx].float().mean(dim=(0, 2)).cpu().numpy()
            scores[l_idx] += ind_mass * (batch.shape[0] / float(n_seqs))
        del out, attns

    ranked: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        for h_idx in range(n_heads):
            ranked.append({
                "layer": l_idx,
                "head": h_idx,
                "induction_score": float(scores[l_idx, h_idx]),
            })
    ranked.sort(key=lambda r: r["induction_score"], reverse=True)
    return ranked


@torch.no_grad()
def eval_context_bundle(
    model: Any,
    tok: Any,
    gsm_ctx: list[list[int]],
    gsm_tg: list[list[int]],
    gsm_golds: list[str],
    gsm_z0: list[int],
    clz_ctx: list[list[int]],
    clz_tg: list[list[int]],
    in_open: list[int],
    pad_id: int,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    """Evaluate echo probability, top-1 `<` echo rate, GSM8K EM, and Cloze accuracy."""
    _, g_first = evaluate_multitoken_continuation_logits(
        model, gsm_ctx, gsm_tg, pad_id=pad_id, device=device, batch_size=batch_size
    )
    echo = measure_echo_diagnostics(g_first, tok, in_open, gsm_z0)
    g_hits = greedy_decode_numeric_hits(
        model, tok, gsm_ctx, gsm_golds, pad_id=pad_id, device=device, max_new_tokens=16, batch_size=batch_size
    )
    _, c_first = evaluate_multitoken_continuation_logits(
        model, clz_ctx, clz_tg, pad_id=pad_id, device=device, batch_size=batch_size
    )
    c_top1 = c_first.argmax(dim=-1).cpu().tolist()
    c_hits = [int(c_top1[i] == clz_tg[i][0]) for i in range(len(clz_tg))]
    return {
        "gsm8k_em": sum(g_hits) / max(1, len(g_hits)),
        "cloze_acc": sum(c_hits) / max(1, len(c_hits)),
        "top1_open_echo_rate": echo["top1_open_echo_rate"],
        "mean_p_open_echo": echo["mean_p_open_echo"],
        "top5_predicted_tokens": echo["top5_predicted_tokens"],
    }


@torch.no_grad()
def run_single_model_ablation(
    short_name: str,
    model_id: str,
    batch_size: int,
    gsm_test: list[Any],
    all_cloze: list[tuple[str, str]],
    ks: list[int],
    n_rand_seeds: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 2037,
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print(f"\n=== EXP-037 Causal Induction-Head Ablation [{short_name}]: {model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    # Eager attention required for clean per-head attention matrices during localization
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=dtype, attn_implementation="eager"
    ).to(device)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)

    ranked = compute_disjoint_induction_scores(model, vocab_size=len(tok), device=device, seed=seed)
    print(
        f"  Top-8 disjoint induction heads ({n_layers}L x {n_heads}H): "
        + ", ".join(f"L{r['layer']}H{r['head']}={r['induction_score']:.3f}" for r in ranked[:8]),
        flush=True,
    )

    in_open = tok.encode(INLINE_OPEN_CLEAN, add_special_tokens=False)
    in_close = tok.encode(INLINE_CLOSE_CLEAN, add_special_tokens=False)
    pre_open = tok.encode(PREPEND_OPEN, add_special_tokens=False)
    pre_close = tok.encode(PREPEND_CLOSE, add_special_tokens=False)
    sep_nl = tok.encode("\n\n", add_special_tokens=False)

    gsm_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in gsm_test]
    gsm_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in gsm_test]
    gsm_tg = [tok.encode(it.answer_str, add_special_tokens=False) for it in gsm_test]
    gsm_golds = [it.answer_str for it in gsm_test]

    clz_ep = [tok.encode(p, add_special_tokens=False) for p, _ in all_cloze]
    clz_tp = [tok.encode(f"{p}{THOUGHT_CUE_CLOZE}", add_special_tokens=False) for p, _ in all_cloze]
    clz_tg = [[int(tok.encode(t, add_special_tokens=False)[0])] for _, t in all_cloze]

    # Generate intact greedy thoughts ONCE so every ablation evaluates identical thoughts
    g_th: list[list[int]] = []
    for s in range(0, len(gsm_tp), batch_size):
        t_ids = sample_thoughts_onpolicy(model, gsm_tp[s : s + batch_size], 96, 1, pad_id, device, temperature=0.0, greedy=True)
        g_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))
    c_th: list[list[int]] = []
    for s in range(0, len(clz_tp), batch_size):
        t_ids = sample_thoughts_onpolicy(model, clz_tp[s : s + batch_size], 16, 1, pad_id, device, temperature=0.0, greedy=True)
        c_th.extend(t_ids[i, 0].tolist() for i in range(t_ids.shape[0]))
    g_z0 = [th[0] if th else pad_id for th in g_th]

    ir_gsm = [assemble_interface_sequence(gsm_ep[i], g_th[i], mode="inline_stem_restored", open_ids=in_open, close_ids=in_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
    ir_clz = [assemble_interface_sequence(clz_ep[i], c_th[i], mode="inline_stem_restored", open_ids=in_open, close_ids=in_close, sep_ids=sep_nl) for i in range(len(all_cloze))]
    pc_gsm = [assemble_interface_sequence(gsm_ep[i], g_th[i], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(gsm_test))]
    pc_clz = [assemble_interface_sequence(clz_ep[i], c_th[i], mode="prepend_clean", open_ids=pre_open, close_ids=pre_close, sep_ids=sep_nl) for i in range(len(all_cloze))]

    # Intact baselines
    intact_ir = eval_context_bundle(model, tok, ir_gsm, gsm_tg, gsm_golds, g_z0, ir_clz, clz_tg, in_open, pad_id, device, batch_size)
    intact_pc = eval_context_bundle(model, tok, pc_gsm, gsm_tg, gsm_golds, g_z0, pc_clz, clz_tg, in_open, pad_id, device, batch_size)
    print(
        f"  [INTACT inline_stem_restored] echo={intact_ir['top1_open_echo_rate']*100:5.1f}% (p={intact_ir['mean_p_open_echo']:.3f}) | "
        f"GSM8K={intact_ir['gsm8k_em']*100:5.1f}% | Cloze={intact_ir['cloze_acc']*100:5.1f}%",
        flush=True,
    )
    print(
        f"  [INTACT prepend_clean       ] echo={intact_pc['top1_open_echo_rate']*100:5.1f}% (p={intact_pc['mean_p_open_echo']:.3f}) | "
        f"GSM8K={intact_pc['gsm8k_em']*100:5.1f}% | Cloze={intact_pc['cloze_acc']*100:5.1f}%",
        flush=True,
    )

    sweep: dict[str, Any] = {}
    for k in ks:
        top_k = [(r["layer"], r["head"]) for r in ranked[:k]]
        with ablate_attention_heads(model, top_k):
            ir_top = eval_context_bundle(model, tok, ir_gsm, gsm_tg, gsm_golds, g_z0, ir_clz, clz_tg, in_open, pad_id, device, batch_size)
            pc_top = eval_context_bundle(model, tok, pc_gsm, gsm_tg, gsm_golds, g_z0, pc_clz, clz_tg, in_open, pad_id, device, batch_size)

        rand_runs = []
        for rs in range(n_rand_seeds):
            rk = sample_layer_matched_random_heads(top_k, n_heads_per_layer=n_heads, seed=seed * 100 + k * 10 + rs)
            with ablate_attention_heads(model, rk):
                ir_r = eval_context_bundle(model, tok, ir_gsm, gsm_tg, gsm_golds, g_z0, ir_clz, clz_tg, in_open, pad_id, device, batch_size)
            rand_runs.append(ir_r)

        rand_mean = {
            "gsm8k_em": float(np.mean([r["gsm8k_em"] for r in rand_runs])),
            "cloze_acc": float(np.mean([r["cloze_acc"] for r in rand_runs])),
            "top1_open_echo_rate": float(np.mean([r["top1_open_echo_rate"] for r in rand_runs])),
            "mean_p_open_echo": float(np.mean([r["mean_p_open_echo"] for r in rand_runs])),
        }
        sweep[f"k_{k}"] = {
            "k": k,
            "top_k_heads": top_k,
            "inline_stem_restored_top_k": ir_top,
            "inline_stem_restored_rand_mean": rand_mean,
            "inline_stem_restored_rand_seeds": rand_runs,
            "prepend_clean_top_k": pc_top,
        }
        print(
            f"  [K={k:2d}] TOP-K IR: echo={ir_top['top1_open_echo_rate']*100:5.1f}% (p={ir_top['mean_p_open_echo']:.3f}) "
            f"GSM8K={ir_top['gsm8k_em']*100:5.1f}% Cloze={ir_top['cloze_acc']*100:5.1f}% | "
            f"RAND-K IR: echo={rand_mean['top1_open_echo_rate']*100:5.1f}% (p={rand_mean['mean_p_open_echo']:.3f}) "
            f"GSM8K={rand_mean['gsm8k_em']*100:5.1f}% Cloze={rand_mean['cloze_acc']*100:5.1f}% | "
            f"TOP-K PRE: GSM8K={pc_top['gsm8k_em']*100:5.1f}% Cloze={pc_top['cloze_acc']*100:5.1f}%",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "elapsed_seconds": time.perf_counter() - t0,
        "top_32_induction_heads": ranked[:32],
        "intact_inline_stem_restored": intact_ir,
        "intact_prepend_clean": intact_pc,
        "ablation_sweep": sweep,
    }


def run_exp037(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("GSM_CACHE", "/tmp/big_probs_gsm8k_cache"))

    gsm_test = load_gsm8k_split("test", cache_dir, limit=args.n_gsm8k)
    all_cloze = list(CLOZE_ITEMS) + list(FRESH_CLOZE_ITEMS)
    ks = [int(x) for x in args.ks.split(",") if x.strip()]

    models_out: dict[str, Any] = {}
    for idx, (sname, mid, bs) in enumerate(DEFAULT_MODELS, start=1):
        models_out[sname] = run_single_model_ablation(
            sname, mid, bs, gsm_test, all_cloze, ks=ks,
            n_rand_seeds=args.n_rand_seeds, device=device, dtype=dtype, seed=args.seed,
        )
        print(f"::clab::progress {idx}/{len(DEFAULT_MODELS)}", flush=True)

    total_sec = time.time() - t_start
    summary = {
        "schema_type": "exp037_causal_induction_head_ablation",
        "exp_id": "EXP-037",
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "models": models_out,
        "arms": [],
        "decision": {"verdict": "CAUSAL_INDUCTION_ABLATION_COMPLETE"},
    }
    out_path = out_dir / "exp037_causal_induction_head_ablation_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== EXP-037 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-gsm8k", type=int, default=100)
    ap.add_argument("--ks", default="4,8,16,32")
    ap.add_argument("--n-rand-seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2037)
    ap.add_argument("--output-dir", default="runs/exp037")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp037(parse_args())
