"""EXP-012 Part B: Inline vs. Ephemeral Prepended Background Context on a pretrained B1 checkpoint.

Tests two questions on a 100%-competent `d=0` `B1` (`ntp`, `Query: <ans>k`) checkpoint:
  1. Zero-shot OOD disruption (0 RL steps): Does wedging `<think> z </think>` right before the
     answer (`inline`: `[prefix, <think> z </think>] -> target`) wreck a pretrained model, whereas
     prepending `<think> z </think>` as ephemeral background context at the start of the sequence
     (`prepend`: `[<think> z </think>, prefix] -> target`) preserves the natural `prefix -> target`
     boundary? Also measures random-token inline vs. prepend controls.
  2. Live SSL-as-RL adaptation (`SSLRLTrainer`, `R3_brier`, frozen reference anchor): Starting from
     the same pretrained `B1` checkpoint, compares `thought_position="inline"` vs. `"prepend"` on
     `d in {0, 1}` pointer chains, reporting `d=0` retention, `d=1` accuracy/NLL, no-thought
     anti-sabotage drift, `sigma=0` fraction, and causal faithfulness (`delta_nll_swap`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from probe_learnability import (  # noqa: E402
    DEFAULT_POINTER_POOL,
    MAX_SEQ_LEN,
    N_TRAIN,
    _load_init_checkpoint,
    _single_query,
    binding_holdout,
    pointer_binding_rows,
)

from phase1_pilot.config import ModelConfig, RLConfig  # noqa: E402
from phase1_pilot.data import PilotTokenizer, TokenizedDataset, collate_batch  # noqa: E402
from phase1_pilot.data.records import TokenizedSample  # noqa: E402
from phase1_pilot.models import (  # noqa: E402
    DiscreteThoughtHelper,
    build_model,
    count_parameters,
    estimate_inference_flops_per_token,
)
from phase1_pilot.rl import SSLRLTrainer  # noqa: E402
from phase1_pilot.train import resolve_device, set_seed  # noqa: E402


def _make_left_padded_prefixes(
    samples: list[TokenizedSample], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build left-aligned `(prefix_ids, prefix_mask, target_ids)` for a chunk of single-query samples."""
    max_p = max(s.prompt_len for s in samples)
    bsz = len(samples)
    prefix_ids = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
    prefix_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
    target_ids = torch.zeros((bsz, 1), dtype=torch.long, device=device)
    for i, s in enumerate(samples):
        pl = s.prompt_len
        prefix_ids[i, max_p - pl :] = torch.tensor(s.input_ids[:pl], dtype=torch.long, device=device)
        prefix_mask[i, max_p - pl :] = 1
        target_ids[i, 0] = s.target_ids[0]
    return prefix_ids, prefix_mask, target_ids


def _score_logits(logits: torch.Tensor, target_ids: torch.Tensor) -> tuple[list[int], float]:
    """Compute per-sample greedy hits and summed NLL from `[B, 1, V]` logits."""
    step_logits = logits[:, 0, :].float()
    targets = target_ids[:, 0]
    preds = step_logits.argmax(dim=-1)
    hits = (preds == targets).long().cpu().tolist()
    log_probs = torch.log_softmax(step_logits, dim=-1)
    nll = float((-log_probs[torch.arange(targets.shape[0], device=targets.device), targets]).sum().item())
    return hits, nll


@torch.no_grad()
def evaluate_placement(
    model: torch.nn.Module,
    helper: DiscreteThoughtHelper,
    cells: dict[str, list[TokenizedSample]],
    *,
    thought_position: str,
    thought_len: int,
    pad_id: int,
    vocab_size: int,
    device: torch.device,
    batch_size: int = 64,
    temperature: float = 0.0,
    eval_seed: int = 12345,
    include_random_control: bool = False,
) -> dict[str, Any]:
    """Evaluate no-thought, with-thought, swapped-thought faithfulness, and optional random-thought control."""
    model.eval()
    rng = torch.Generator(device=device)
    rng.manual_seed(eval_seed)

    results: dict[str, Any] = {}
    cell_hits: dict[str, dict[str, str]] = {}

    for key, samples in sorted(cells.items()):
        no_hits: list[int] = []
        with_hits: list[int] = []
        swap_hits: list[int] = []
        rand_hits: list[int] = []
        no_nll = with_nll = swap_nll = rand_nll = 0.0

        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            prefix_ids, prefix_mask, target_ids = _make_left_padded_prefixes(chunk, pad_id, device)
            bsz = prefix_ids.shape[0]

            # 1. Sample 1 thought per prompt (temperature <= 0.0 -> greedy)
            rollout = helper.sample_thoughts(
                model, prefix_ids, thought_len=thought_len, group_size=1,
                temperature=temperature, prefix_mask=prefix_mask,
            )
            thought_ids = rollout.thought_ids[:, 0, :]  # [B, L]

            # 2. Evaluate with-thought and without-thought
            cont = helper.evaluate_continuation_logits(
                model, prefix_ids, thought_ids, target_ids,
                prefix_mask=prefix_mask, thought_position=thought_position,
            )
            h_no, n_no = _score_logits(cont.without_thought, target_ids)
            h_w, n_w = _score_logits(cont.with_thought, target_ids)
            no_hits.extend(h_no)
            with_hits.extend(h_w)
            no_nll += n_no
            with_nll += n_w

            # 3. Causal faithfulness: swap thoughts cyclically across unrelated prompts
            swapped = torch.roll(thought_ids, shifts=1, dims=0) if bsz > 1 else thought_ids
            cont_swap = helper.evaluate_continuation_logits(
                model, prefix_ids, swapped, target_ids,
                prefix_mask=prefix_mask, thought_position=thought_position,
            )
            h_sw, n_sw = _score_logits(cont_swap.with_thought, target_ids)
            swap_hits.extend(h_sw)
            swap_nll += n_sw

            # 4. Optional random-token control (separates position OOD from sampled thought content)
            if include_random_control:
                rand_t = torch.randint(
                    low=8, high=vocab_size, size=(bsz, thought_len), generator=rng, device=device
                )
                cont_rand = helper.evaluate_continuation_logits(
                    model, prefix_ids, rand_t, target_ids,
                    prefix_mask=prefix_mask, thought_position=thought_position,
                )
                h_r, n_r = _score_logits(cont_rand.with_thought, target_ids)
                rand_hits.extend(h_r)
                rand_nll += n_r

        n = len(samples)
        cell_out: dict[str, Any] = {
            "n": n,
            "no_thought_acc": sum(no_hits) / n,
            "no_thought_nll": no_nll / n,
            "with_thought_acc": sum(with_hits) / n,
            "with_thought_nll": with_nll / n,
            "swap_thought_acc": sum(swap_hits) / n,
            "swap_thought_nll": swap_nll / n,
            "delta_nll_vs_nothought": (no_nll - with_nll) / n,
            "delta_nll_swap": (swap_nll - with_nll) / n,
        }
        cell_hits[key] = {
            "no_thought": "".join(str(h) for h in no_hits),
            "with_thought": "".join(str(h) for h in with_hits),
            "swap_thought": "".join(str(h) for h in swap_hits),
        }
        if include_random_control:
            cell_out["random_thought_acc"] = sum(rand_hits) / n
            cell_out["random_thought_nll"] = rand_nll / n
            cell_hits[key]["random_thought"] = "".join(str(h) for h in rand_hits)
        results[key] = cell_out

    return {"cells": results, "cell_hits": cell_hits}


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = resolve_device(args.device)
    tok = PilotTokenizer()

    # Build binding-set holdout pointer data matching EXP-012 Part A (eval_seed=9005)
    train_b = pointer_binding_rows(args.n_train, args.train_depths, args.seed, args.pool_size)
    eval_depths = tuple(sorted(set(args.train_depths) | set(args.ood_depths)))
    candidates = pointer_binding_rows(args.n_eval_candidates, eval_depths, args.eval_seed, args.pool_size)
    eval_b = binding_holdout(train_b, candidates)

    train_samples = _single_query(train_b, tok, kv_format=args.kv_format, query_format=args.query_format)
    eval_samples = _single_query(eval_b, tok, kv_format=args.kv_format, query_format=args.query_format)

    cells: dict[str, list[TokenizedSample]] = defaultdict(list)
    for s in eval_samples:
        split = "eval_id" if s.depth in args.train_depths else "eval_ood"
        cells[f"{split}|pointer_chain|d{s.depth}"].append(s)

    model_cfg = ModelConfig.preset(
        args.preset, vocab_size=tok.vocab_size, max_seq_len=MAX_SEQ_LEN, variant="ntp"
    )
    model = build_model(model_cfg, pause_token_id=tok.pause_id)
    if args.init_checkpoint:
        _load_init_checkpoint(model, args.init_checkpoint)
    model.to(device)

    helper = DiscreteThoughtHelper(
        think_start_id=tok.think_start_id,
        think_end_id=tok.think_end_id,
        pad_id=tok.pad_id,
    )

    # Phase 0: Zero-shot OOD disruption BEFORE any RL updates (compare both inline and prepend)
    t0 = time.perf_counter()
    zeroshot_inline = evaluate_placement(
        model, helper, cells,
        thought_position="inline", thought_len=args.thought_len,
        pad_id=tok.pad_id, vocab_size=tok.vocab_size, device=device,
        temperature=0.0, eval_seed=args.eval_seed + 11, include_random_control=True,
    )
    zeroshot_prepend = evaluate_placement(
        model, helper, cells,
        thought_position="prepend", thought_len=args.thought_len,
        pad_id=tok.pad_id, vocab_size=tok.vocab_size, device=device,
        temperature=0.0, eval_seed=args.eval_seed + 11, include_random_control=True,
    )

    # Phase 1: Live SSL-as-RL under the chosen thought_position
    rl_cfg = RLConfig(
        reward_type="R3_brier",
        filter_type="T0_all",
        interface="I1_discrete",
        thought_position=args.thought_position,
        group_size=args.group_size,
        thought_len=args.thought_len,
        n_ahead=1,
        lr=args.lr,
        lambda_ntp=args.lambda_ntp,
        ref_ema_decay=1.0,
    )
    trainer = SSLRLTrainer(
        model=model,
        rl_cfg=rl_cfg,
        pad_id=tok.pad_id,
        think_start_id=tok.think_start_id,
        think_end_id=tok.think_end_id,
        temperature=args.temperature,
        continuation_sft_weight=args.continuation_sft_weight,
        device=device,
    )

    collate = partial(collate_batch, pad_id=tok.pad_id)
    loader = DataLoader(TokenizedDataset(train_samples), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    loader_iter = iter(loader)

    telemetry_history: list[dict[str, Any]] = []
    log_every = max(1, args.rl_steps // 10)
    for step in range(1, args.rl_steps + 1):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)
        stats = trainer.train_step(batch)
        if not math.isfinite(stats["loss_total"]):
            raise FloatingPointError(f"Non-finite RL loss at step {step}: {stats}")
        if step == 1 or step % log_every == 0 or step == args.rl_steps:
            telemetry_history.append({"step": step, **stats})

    train_seconds = time.perf_counter() - t0

    # Phase 2: Post-RL evaluation (greedy + sampled thought, causal swap faithfulness, no-thought drift)
    post_rl_greedy = evaluate_placement(
        model, helper, cells,
        thought_position=args.thought_position, thought_len=args.thought_len,
        pad_id=tok.pad_id, vocab_size=tok.vocab_size, device=device,
        temperature=0.0, eval_seed=args.eval_seed + 29, include_random_control=True,
    )
    post_rl_sampled = evaluate_placement(
        model, helper, cells,
        thought_position=args.thought_position, thought_len=args.thought_len,
        pad_id=tok.pad_id, vocab_size=tok.vocab_size, device=device,
        temperature=args.temperature, eval_seed=args.eval_seed + 37, include_random_control=False,
    )

    # Extra FLOPs per token for discrete thought (thought_len + 2 delimiter tokens per hard answer)
    base_flops = estimate_inference_flops_per_token(model_cfg, seq_len=MAX_SEQ_LEN)
    thought_flops = estimate_inference_flops_per_token(
        model_cfg, seq_len=MAX_SEQ_LEN, extra_steps=args.thought_len + 2
    )

    return {
        "config": vars(args),
        "model_stats": {
            "n_params": count_parameters(model),
            "base_flops_per_token": base_flops,
            "with_thought_flops_per_token": thought_flops,
        },
        "holdout": {
            "candidates": len(candidates),
            "kept": len(eval_b),
            "dropped": len(candidates) - len(eval_b),
        },
        "train_seconds": train_seconds,
        "zeroshot_inline": zeroshot_inline,
        "zeroshot_prepend": zeroshot_prepend,
        "post_rl_greedy": post_rl_greedy,
        "post_rl_sampled": post_rl_sampled,
        "telemetry_history": telemetry_history,
        "final_telemetry": telemetry_history[-1] if telemetry_history else {},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--preset", default="micro-small")
    p.add_argument("--init-checkpoint", default=None, help="Pretrained B1 checkpoint to warm-start from")
    p.add_argument("--thought-position", choices=("inline", "prepend"), required=True)
    p.add_argument("--thought-len", type=int, default=4)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--rl-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lambda-ntp", type=float, default=0.2)
    p.add_argument("--continuation-sft-weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--train-depths", type=lambda s: tuple(int(x) for x in s.split(",")), default=(0, 1))
    p.add_argument("--ood-depths", type=lambda s: tuple(int(x) for x in s.split(",")), default=(2,))
    p.add_argument("--kv-format", choices=("equals", "adjacent"), default="equals")
    p.add_argument("--query-format", choices=("key_ans", "ans_key"), default="ans_key")
    p.add_argument("--pool-size", type=int, default=DEFAULT_POINTER_POOL)
    p.add_argument("--n-train", type=int, default=N_TRAIN)
    p.add_argument("--n-eval-candidates", type=int, default=1500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seed", type=int, default=9005)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    report = run_experiment(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== EXP-012 Thought Placement ({args.thought_position}) ===")
    for label, section in (
        ("zeroshot_inline", report["zeroshot_inline"]["cells"]),
        ("zeroshot_prepend", report["zeroshot_prepend"]["cells"]),
        ("post_rl_greedy", report["post_rl_greedy"]["cells"]),
    ):
        for k, c in section.items():
            print(
                f"  [{label:16s}] {k:34s} no={c['no_thought_acc']*100:5.1f}% "
                f"with={c['with_thought_acc']*100:5.1f}% swap={c['swap_thought_acc']*100:5.1f}% "
                f"dNLL_swap={c['delta_nll_swap']:+.3f}"
            )
    return report


if __name__ == "__main__":
    main()
