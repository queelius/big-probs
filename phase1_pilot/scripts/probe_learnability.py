"""Scoping probe: does one supervised NTP model leave the prompt-blind floor on Regime 1?

Trains a single `ntp` model and reports, per (split, task, depth) cell, greedy accuracy and
mean NLL of the first target token next to the prompt-blind reference (each task's answer
marginal from the training split, `eval/reference.py`). A cell whose NLL is not below the
reference has not learned to use the prompt.

Two task sets:
  - `stratified`: the pilot's own mix (`build_stratified_datasets`: 75% Regime 1, 15%
    Regime 2, 10% Regime 3) at the requested hop depths.
  - `pointer`: pure variable-lookup chains with no arithmetic, `v3=v7; v7=v12; v12=4`,
    three chains of equal depth per prompt (copying a random literal scores 1/3).
    Names come from `v0`..`v<pool-1>`; keep `--pool-size` at 16 so every name is one token.

`--answer-only` masks every label before `prompt_len`, so only target tokens are supervised.
The default loss is the pilot's: every next token of prompt and target.

Pointer runs also report `key_swap`: each chain head of fixed bindings is queried in turn
(`key_swap_probe`), which separates resolving the query from copying any listed literal.
`--eval-checkpoint` scores a saved probe model with the same flags instead of training one.

    uv run python scripts/probe_learnability.py --steps 3000 --output runs/probe.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from phase1_pilot.config import DataConfig, ModelConfig, TrainConfig
from phase1_pilot.data import PilotTokenizer, TokenizedDataset, build_stratified_datasets, collate_batch
from phase1_pilot.data.generators import tokenize_sample
from phase1_pilot.data.records import Sample, TokenizedSample
from phase1_pilot.eval.reference import prompt_blind_reference
from phase1_pilot.models import (
    build_model,
    count_parameters,
    default_extra_steps_for_config,
    estimate_inference_flops_per_token,
)
from phase1_pilot.train import model_device, resolve_device, set_seed, train_supervised

SEED = 42
POINTER_EVAL_SEED = 4242
N_TRAIN = 50000
MAX_SEQ_LEN = 192
LR = {"micro-small": 1.5e-3, "micro-large": 1.2e-3}

POINTER_CHAINS = 3
POINTER_MOD = 19
# `v0`..`v15` are single PilotTokenizer tokens. From `v16` on a name splits into two tokens
# whose first (`v1`, `v2`, `v3`) is itself a variable, so a larger pool confounds lookup with
# multi-token key matching. EXP-006's first pointer probes used 32 names; keep 16 otherwise.
DEFAULT_POINTER_POOL = 16


@dataclass(frozen=True)
class PointerBindings:
    """One prompt's bindings: chain heads, their literals, and the shuffled equations."""

    depth: int
    heads: list[str]
    literals: list[int]
    eqs: list[str]


def pointer_binding_rows(
    n: int, depths: tuple[int, ...], seed: int, pool_size: int = DEFAULT_POINTER_POOL
) -> list[PointerBindings]:
    """`n` binding sets of `POINTER_CHAINS` equal-depth copy chains, cycling `depths`."""
    pool = [f"v{i}" for i in range(pool_size)]
    if POINTER_CHAINS * (max(depths) + 1) > pool_size:
        raise ValueError(f"depth {max(depths)} needs {POINTER_CHAINS * (max(depths) + 1)} names; pool has {pool_size}")
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        d = depths[i % len(depths)]
        rows.append(PointerBindings(d, *_pointer_bindings(rng, d, pool)))
    return rows


def generate_pointer_chains(
    n: int, depths: tuple[int, ...], seed: int, pool_size: int = DEFAULT_POINTER_POOL
) -> list[Sample]:
    """`n` single-query prompts; the query is chain 0's head."""
    out = []
    for r in pointer_binding_rows(n, depths, seed, pool_size):
        prompt = _pointer_prompt(r.eqs, r.heads[0])
        out.append(
            Sample(prompt=prompt, target=str(r.literals[0]), full_text=prompt + str(r.literals[0]),
                   regime="algorithmic", task="pointer_chain", depth=r.depth, answer_span_start=len(prompt))
        )
    return out


def binding_signature(eqs: list[str]) -> frozenset[str]:
    """A binding set's identity, independent of equation order."""
    return frozenset(eqs)


def binding_holdout(train: list[PointerBindings], candidates: list[PointerBindings]) -> list[PointerBindings]:
    """`candidates` whose binding set never occurs in `train`, whatever the equation order or query."""
    seen = {binding_signature(r.eqs) for r in train}
    return [r for r in candidates if binding_signature(r.eqs) not in seen]


@dataclass(frozen=True)
class MultiQueryRow:
    """All chain heads queried in one sequence: `Ptr: ...; Query: a<ans>4; Query: b<ans>9; ...`.

    `answer_positions` index each queried head's answer slot in query order;
    `answer_ids` hold the gold answer token ID for each slot (so `input_ids[pos]` may hold
    a neutral `<sep>` placeholder when `answer_history="masked"`);
    `labelled_positions` is the subset supervised in training.
    """

    input_ids: list[int]
    answer_positions: list[int]
    labelled_positions: list[int]
    eqs: list[str]
    queries: list[str]
    depth: int
    answer_ids: list[int]


def _encode_bindings(eqs: list[str], tok: PilotTokenizer, kv_format: str = "equals") -> list[int]:
    """Encode pointer equations at the token-ID level so adjacent keys/values never merge.

    In `PilotTokenizer`, string concatenation like `v1` + `0` merges into `v10`. Encoding each
    token separately guarantees identical token count and zero merge collisions across formats:
      - `equals`:   `[k, '=', v]` (value at offset +2 from key)
      - `adjacent`: `[k, v, '=']` (value at offset +1 from key)
    """
    if kv_format not in ("equals", "adjacent"):
        raise ValueError(f"unknown kv_format {kv_format!r}")
    eq_tok = tok.encode("=")
    sep_tok = tok.encode("; ")
    ids = tok.encode("Ptr: ")
    for j, eq in enumerate(eqs):
        if j > 0:
            ids += sep_tok
        lhs, rhs = eq.split("=", 1)
        lhs_ids, rhs_ids = tok.encode(lhs), tok.encode(rhs)
        if kv_format == "equals":
            ids += lhs_ids + eq_tok + rhs_ids
        else:
            ids += lhs_ids + rhs_ids + eq_tok
    return ids


def _encode_query_segment(query: str, tok: PilotTokenizer, query_format: str = "key_ans") -> list[int]:
    """Encode `; Query: <query><ans>` (`key_ans`) or `; Query: <ans><query>` (`ans_key`)."""
    if query_format not in ("key_ans", "ans_key"):
        raise ValueError(f"unknown query_format {query_format!r}")
    prefix = tok.encode("; Query: ")
    q_ids = tok.encode(query)
    if query_format == "key_ans":
        return prefix + q_ids + [tok.ans_id]
    return prefix + [tok.ans_id] + q_ids


def _encode_pointer_prompt(
    eqs: list[str],
    query: str,
    tok: PilotTokenizer,
    kv_format: str = "equals",
    query_format: str = "key_ans",
) -> list[int]:
    """Token IDs of a single-query pointer prompt (without leading `<bos>`)."""
    return _encode_bindings(eqs, tok, kv_format) + _encode_query_segment(query, tok, query_format)


def multiquery_rows(
    bindings: list[PointerBindings],
    seed: int,
    tok: PilotTokenizer,
    labelled_queries: int = POINTER_CHAINS,
    kv_format: str = "equals",
    query_format: str = "key_ans",
    answer_history: str = "gold",
) -> list[MultiQueryRow]:
    """Query every head of each binding set once, in random order; label `labelled_queries` of them.

    Query order and label choice use their own random streams, so the label count never
    changes the inputs and the binding sets match `generate_pointer_chains` at the same seed.
    The first segment is exactly the single-query prompt of the first queried head in the
    chosen `(kv_format, query_format)`. When `answer_history="masked"`, each answer slot in
    `input_ids` holds `tok.sep_id` instead of the gold answer token so later queries cannot
    use elimination, while `answer_ids` and training labels still carry the gold answer.
    """
    if answer_history not in ("gold", "masked"):
        raise ValueError(f"unknown answer_history {answer_history!r}")
    order_rng, label_rng = random.Random(f"order-{seed}"), random.Random(f"labels-{seed}")
    out = []
    for r in bindings:
        order = order_rng.sample(range(POINTER_CHAINS), POINTER_CHAINS)
        ids = [tok.bos_id] + _encode_bindings(r.eqs, tok, kv_format)
        positions: list[int] = []
        answer_ids: list[int] = []
        for c in order:
            ids += _encode_query_segment(r.heads[c], tok, query_format)
            answer = tok.encode(str(r.literals[c]))
            if len(answer) != 1:
                raise ValueError(f"literal {r.literals[c]} is {len(answer)} tokens; answers must be one token")
            positions.append(len(ids))
            answer_ids.append(answer[0])
            ids.append(answer[0] if answer_history == "gold" else tok.sep_id)
        ids.append(tok.eos_id)
        out.append(MultiQueryRow(ids, positions, sorted(label_rng.sample(positions, labelled_queries)),
                                 r.eqs, [r.heads[c] for c in order], r.depth, answer_ids))
    return out


def generate_pointer_multiquery(
    n: int, depths: tuple[int, ...], seed: int, tok: PilotTokenizer,
    pool_size: int = DEFAULT_POINTER_POOL, labelled_queries: int = POINTER_CHAINS,
    kv_format: str = "equals", query_format: str = "key_ans", answer_history: str = "gold",
) -> list[MultiQueryRow]:
    return multiquery_rows(
        pointer_binding_rows(n, depths, seed, pool_size), seed, tok, labelled_queries,
        kv_format=kv_format, query_format=query_format, answer_history=answer_history,
    )


def multiquery_collate(rows: list[MultiQueryRow], pad_id: int) -> dict[str, torch.Tensor]:
    """Pad rows; supervise the labelled answers (from `answer_ids`) and the final `<eos>`, nothing else."""
    width = max(len(r.input_ids) for r in rows)
    input_ids = torch.full((len(rows), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(rows), width), dtype=torch.long)
    labels = torch.full((len(rows), width), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        input_ids[i, : len(r.input_ids)] = torch.tensor(r.input_ids)
        attention[i, : len(r.input_ids)] = 1
        pos_to_answer = dict(zip(r.answer_positions, r.answer_ids))
        for pos in r.labelled_positions:
            labels[i, pos] = pos_to_answer[pos]
        labels[i, len(r.input_ids) - 1] = r.input_ids[-1]  # <eos>
    return {"input_ids": input_ids, "attention_mask": attention, "labels": labels}


@torch.no_grad()
def multiquery_accuracy(model: torch.nn.Module, rows: list[MultiQueryRow], pad_id: int, batch_size: int = 64) -> dict[str, float]:
    """Greedy accuracy at each query position (`q1` is the first query) and over all queries."""
    hits: dict[str, list[bool]] = defaultdict(list)
    for s in range(0, len(rows), batch_size):
        chunk = rows[s : s + batch_size]
        batch = multiquery_collate(chunk, pad_id)
        device = model_device(model)
        preds = model(batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits.argmax(-1)
        for i, r in enumerate(chunk):
            for k, (pos, ans_id) in enumerate(zip(r.answer_positions, r.answer_ids)):
                hit = int(preds[i, pos - 1]) == ans_id
                hits[f"q{k + 1}"].append(hit)
                hits["all"].append(hit)
    return {k: sum(v) / len(v) for k, v in sorted(hits.items(), key=lambda kv: (kv[0] == "all", kv[0]))}


def _pointer_bindings(rng: random.Random, d: int, pool: list[str]) -> tuple[list[str], list[int], list[str]]:
    """Chain heads, their literals, and the shuffled equations of one depth-`d` prompt."""
    names = rng.sample(pool, POINTER_CHAINS * (d + 1))
    literals = rng.sample(range(POINTER_MOD), POINTER_CHAINS)
    eqs: list[str] = []
    for c in range(POINTER_CHAINS):
        chain = names[c * (d + 1) : (c + 1) * (d + 1)]
        eqs.append(f"{chain[-1]}={literals[c]}")
        eqs.extend(f"{chain[j]}={chain[j + 1]}" for j in range(d))
    rng.shuffle(eqs)
    return names[:: d + 1], literals, eqs


def _pointer_prompt(eqs: list[str], query: str) -> str:
    return f"Ptr: {'; '.join(eqs)}; Query: {query}<ans>"


def _forward_prompt_last_logits(
    model: torch.nn.Module,
    prompt_ids: list[int],
    device: torch.device,
    n_loops: int | None = None,
) -> torch.Tensor:
    """Next-token logits at the end of a prompt, matching training pause/latent/looped calls (`DE-003`)."""
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    unwrapped = model.module if hasattr(model, "module") else model
    params = inspect.signature(unwrapped.forward).parameters
    kwargs: dict[str, Any] = {}
    if "prompt_lens" in params:
        kwargs["prompt_lens"] = [len(prompt_ids)]
    if n_loops is not None and "n_loops" in params:
        kwargs["n_loops"] = n_loops
    return model(inp, **kwargs).logits[0, -1].float().cpu()


def _load_init_checkpoint(model: torch.nn.Module, checkpoint_path: str) -> None:
    """Strictly load weights from a checkpoint (supporting `ntp` -> wrapper `base_lm` warm-start)."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["model_state_dict"]
    has_base_prefix = any(k.startswith("base_lm.") for k in state)
    if hasattr(model, "base_lm") and not has_base_prefix:
        model.base_lm.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(state, strict=True)


@torch.no_grad()
def key_swap_probe(
    model: torch.nn.Module, tok: PilotTokenizer, depth: int, n: int = 200, seed: int = 777,
    pool_size: int = DEFAULT_POINTER_POOL, bindings: list[PointerBindings] | None = None,
    kv_format: str = "equals", query_format: str = "key_ans", n_loops: int | None = None,
) -> dict[str, float]:
    """Query each chain head of `n` fixed binding sets; report what the answer depends on.

    A model that resolves the query is right for all three keys. One that copies a listed
    literal without matching the key keeps its answer when the key changes and scores 1/3.
    """
    if bindings is None:  # fresh draws (EXP-006/007); they are not checked against training
        rng = random.Random(seed)
        pool = [f"v{i}" for i in range(pool_size)]
        bindings = [PointerBindings(depth, *_pointer_bindings(rng, depth, pool)) for _ in range(n)]
    if any(b.depth != depth for b in bindings):
        raise ValueError(f"key_swap_probe at depth {depth} was given bindings of another depth")
    n = len(bindings)
    device = model_device(model)
    mass = p_right = right = changed = all_right = 0.0
    for b in bindings:
        heads, literals, eqs = b.heads, b.literals, b.eqs
        cand = [tok.encode(str(x))[0] for x in literals]
        preds = []
        for head, target in zip(heads, cand):
            ids = [tok.bos_id] + _encode_pointer_prompt(eqs, head, tok, kv_format, query_format)
            probs = torch.softmax(_forward_prompt_last_logits(model, ids, device, n_loops=n_loops), -1)
            mass += float(probs[cand].sum())
            p_right += float(probs[target])
            preds.append(int(probs.argmax()))
        hits = [p == t for p, t in zip(preds, cand)]
        right += sum(hits)
        changed += len(set(preds)) > 1
        all_right += all(hits)
    queries = n * POINTER_CHAINS
    return {
        "n_prompts": n, "acc": right / queries, "mean_p_correct": p_right / queries,
        "mean_candidate_mass": mass / queries,
        "frac_prediction_changes_with_key": changed / n, "frac_all_keys_right": all_right / n,
    }


@torch.no_grad()
def score_cell_hits(
    model: torch.nn.Module,
    samples: list[TokenizedSample],
    n_loops: int | None = None,
) -> tuple[list[int], float]:
    """Per-sample greedy hit flags (0/1) and summed NLL of each sample's first answer token."""
    device = model_device(model)
    hits: list[int] = []
    nll = 0.0
    for s in samples:
        logits = _forward_prompt_last_logits(model, s.input_ids[: s.prompt_len], device, n_loops=n_loops)
        hits.append(int(int(logits.argmax()) == s.target_ids[0]))
        nll -= float(torch.log_softmax(logits, -1)[s.target_ids[0]])
    return hits, nll


@torch.no_grad()
def score_cell(model: torch.nn.Module, samples: list[TokenizedSample]) -> tuple[int, float]:
    """Greedy hits and summed NLL of each sample's first answer token, given its prompt."""
    hits, nll = score_cell_hits(model, samples)
    return sum(hits), nll


def answer_only_collate(items: list[TokenizedSample], pad_id: int) -> dict[str, Any]:
    """`collate_batch` with labels before each sample's `prompt_len` set to the ignore index."""
    batch = collate_batch(items, pad_id=pad_id)
    pos = torch.arange(batch["labels"].shape[1]).unsqueeze(0)
    batch["labels"] = batch["labels"].masked_fill(pos < batch["prompt_lens"].unsqueeze(1), -100)
    return batch


def _build_data(args: argparse.Namespace, tok: PilotTokenizer):
    """Train samples, the validation subset, and eval cells keyed `split|task|d<depth>`."""
    cells: dict[str, list[TokenizedSample]] = defaultdict(list)
    if args.tasks == "stratified":
        ds = build_stratified_datasets(
            DataConfig(seed=args.seed, train_depths=args.train_depths, eval_ood_depths=args.ood_depths,
                       n_train_samples=N_TRAIN, n_eval_samples=600, max_seq_len=MAX_SEQ_LEN),
            tok,
        )
        train, val = ds["train"].tokenized, ds["eval_id"].tokenized
        for split in ("eval_id", "eval_ood", "eval_aleatoric"):
            for s in ds[split].tokenized:
                cells[f"{split}|{s.task}|d{s.depth}"].append(s)
        return train, val, cells

    if args.holdout == "prompt":  # EXP-006: drop eval prompts whose tokens equal a train prompt
        train = [tokenize_sample(s, tok, MAX_SEQ_LEN) for s in generate_pointer_chains(N_TRAIN, args.train_depths, args.seed, args.pool_size)]
        seen = {tuple(t.input_ids) for t in train}
        depths = tuple(args.train_depths) + tuple(args.ood_depths)
        ev = [
            t for t in (tokenize_sample(s, tok, MAX_SEQ_LEN) for s in generate_pointer_chains(1500, depths, args.eval_seed, args.pool_size))
            if tuple(t.input_ids) not in seen
        ]
        val = [e for e in ev if e.depth in args.train_depths][:256]
        for s in ev:
            split = "eval_id" if s.depth in args.train_depths else "eval_ood"
            cells[f"{split}|{s.task}|d{s.depth}"].append(s)
        return train, val, cells
    raise AssertionError("pointer runs with --holdout bindings use _build_pointer_data")


def _single_query(
    rows: list[PointerBindings],
    tok: PilotTokenizer,
    kv_format: str = "equals",
    query_format: str = "key_ans",
) -> list[TokenizedSample]:
    """Each binding set as a single-query sample in `(kv_format, query_format)`."""
    out: list[TokenizedSample] = []
    for r in rows:
        prompt_ids = [tok.bos_id] + _encode_pointer_prompt(r.eqs, r.heads[0], tok, kv_format, query_format)
        target_ids = tok.encode(str(r.literals[0]))
        full_ids = (prompt_ids + target_ids + [tok.eos_id])[:MAX_SEQ_LEN]
        out.append(TokenizedSample(
            input_ids=full_ids, prompt_len=min(len(prompt_ids), len(full_ids)),
            target_ids=target_ids, regime="algorithmic", task="pointer_chain", depth=r.depth,
        ))
    return out


def _build_pointer_data(args: argparse.Namespace, tok: PilotTokenizer) -> dict[str, Any]:
    """Pointer data with a binding-set holdout (`--holdout bindings`).

    Training rows are single-query samples or multi-query rows built from the same binding
    sets. Eval binding sets never occur in training, in any equation order. Every arm is
    scored on the same single-query cells and the same multi-query rows, rendered in the
    arm's own `(kv_format, query_format, answer_history)`.
    """
    train_b = pointer_binding_rows(N_TRAIN, args.train_depths, args.seed, args.pool_size)
    depths = tuple(args.train_depths) + tuple(args.ood_depths)
    candidates = pointer_binding_rows(1500, depths, args.eval_seed, args.pool_size)
    eval_b = binding_holdout(train_b, candidates)
    single_train = _single_query(train_b, tok, args.kv_format, args.query_format)
    if args.queries_per_row == 1:
        train: list[Any] = single_train
    else:
        train = multiquery_rows(
            train_b, args.seed, tok, args.labelled_queries,
            kv_format=args.kv_format, query_format=args.query_format, answer_history=args.answer_history,
        )
    cells: dict[str, list[TokenizedSample]] = defaultdict(list)
    mq_eval: dict[str, list[MultiQueryRow]] = defaultdict(list)
    eval_mq = multiquery_rows(
        eval_b, args.eval_seed, tok, POINTER_CHAINS,
        kv_format=args.kv_format, query_format=args.query_format, answer_history=args.answer_history,
    )
    eval_single = _single_query(eval_b, tok, args.kv_format, args.query_format)
    for s, row in zip(eval_single, eval_mq):
        split = "eval_id" if s.depth in args.train_depths else "eval_ood"
        cells[f"{split}|{s.task}|d{s.depth}"].append(s)
        mq_eval[f"{split}|d{s.depth}"].append(row)
    val_rows = [r for r, b in zip(eval_mq, eval_b) if b.depth in args.train_depths][:256]
    val_single = [s for s in eval_single if s.depth in args.train_depths][:256]
    return {
        "train": train, "reference_train": single_train, "cells": cells, "multiquery": mq_eval,
        "val": val_rows if args.queries_per_row > 1 else val_single,
        "holdout": {"candidates": len(candidates), "kept": len(eval_b), "dropped": len(candidates) - len(eval_b)},
        "held_out_bindings": eval_b,
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    tok = PilotTokenizer()
    extra: dict[str, Any] = {}
    if args.tasks == "pointer" and args.holdout == "bindings":
        data = _build_pointer_data(args, tok)
        train, val, cells, reference_train = data["train"], data["val"], data["cells"], data["reference_train"]
        extra = {"multiquery_rows": data["multiquery"], "holdout": data["holdout"], "held_out_bindings": data["held_out_bindings"]}
    else:
        train, val, cells = _build_data(args, tok)
        reference_train = train
    if args.queries_per_row > 1:
        collate = partial(multiquery_collate, pad_id=tok.pad_id)
        train_loader = DataLoader(train, batch_size=32, shuffle=True, collate_fn=collate)
        val_loader = DataLoader(val, batch_size=64, collate_fn=collate)
    else:
        collate = partial(answer_only_collate if args.answer_only else collate_batch, pad_id=tok.pad_id)
        train_loader = DataLoader(TokenizedDataset(train), batch_size=32, shuffle=True, collate_fn=collate)
        val_loader = DataLoader(TokenizedDataset(val), batch_size=64, collate_fn=collate)
    model_cfg = ModelConfig.preset(
        args.preset, vocab_size=tok.vocab_size, max_seq_len=MAX_SEQ_LEN, variant=args.variant,
        n_pause_tokens=args.n_pause_tokens, n_latent_steps=args.n_latent_steps, n_loops=args.n_loops,
    )
    model = build_model(model_cfg, pause_token_id=tok.pause_id)

    lr = LR[args.preset] if args.lr is None else args.lr
    t0 = time.perf_counter()
    if args.eval_checkpoint:
        _load_init_checkpoint(model, args.eval_checkpoint)
        model.to(resolve_device(args.device))
        res = {"final_train_loss": None, "final_val_loss": None, "history": []}
    else:
        if args.init_checkpoint:
            _load_init_checkpoint(model, args.init_checkpoint)
        def abort_on_non_finite(step: int, record: dict[str, Any]) -> None:
            if not math.isfinite(record["train_loss"]):
                raise FloatingPointError(f"non-finite train loss {record['train_loss']} at step {step}")

        res = train_supervised(
            model, train_loader, val_loader,
            TrainConfig(preset=args.preset, batch_size=32, max_steps=args.steps, lr=lr,
                        log_every=max(1, args.steps // 10), output_dir=args.output + ".d", seed=args.seed, device=args.device),
            pad_id=tok.pad_id, step_callback=abort_on_non_finite,
        )
    train_seconds = time.perf_counter() - t0

    model.eval()
    out_cells: dict[str, Any] = {}
    cell_hits: dict[str, str] = {}
    with torch.no_grad():
        for key, samples in sorted(cells.items()):
            hits, nll = score_cell_hits(model, samples)
            correct = sum(hits)
            ref = prompt_blind_reference(reference_train, [s for s in samples])
            out_cells[key] = {
                "n": len(samples), "acc": correct / len(samples), "mean_nll": nll / len(samples),
                "prompt_blind_acc": ref.accuracy, "prompt_blind_nll": ref.mean_nll,
            }
            cell_hits[key] = "".join(str(h) for h in hits)
        held_out = extra.get("held_out_bindings")
        key_swap = (
            {f"d{d}": key_swap_probe(model, tok, d, pool_size=args.pool_size,
                                     kv_format=args.kv_format, query_format=args.query_format,
                                     **({} if held_out is None else {"bindings": [b for b in held_out if b.depth == d][:200]}))
             for d in (*args.train_depths, *args.ood_depths)}
            if args.tasks == "pointer" else {}
        )
        multiquery = (
            {
                key: {"n": len(rows), **multiquery_accuracy(model, rows, pad_id=tok.pad_id)}
                for key, rows in sorted(extra.get("multiquery_rows", {}).items())
            }
            if args.variant in ("ntp", "looped") else {}
        )
        eval_loops_report: dict[str, Any] = {}
        if args.variant == "looped" and args.eval_loops:
            for r in args.eval_loops:
                r_cells: dict[str, Any] = {}
                r_hits: dict[str, str] = {}
                for key, samples in sorted(cells.items()):
                    hits, nll = score_cell_hits(model, samples, n_loops=r)
                    correct = sum(hits)
                    r_cells[key] = {
                        "n": len(samples),
                        "acc": correct / len(samples),
                        "mean_nll": nll / len(samples),
                    }
                    r_hits[key] = "".join(str(h) for h in hits)
                r_cfg = ModelConfig.preset(
                    args.preset, vocab_size=tok.vocab_size, max_seq_len=MAX_SEQ_LEN,
                    variant="looped", n_loops=r,
                )
                eval_loops_report[str(r)] = {
                    "n_loops": r,
                    "flops_per_token": estimate_inference_flops_per_token(r_cfg, seq_len=MAX_SEQ_LEN),
                    "cells": r_cells,
                    "cell_hits": r_hits,
                }
    return {
        "config": {**vars(args), "n_train": N_TRAIN, "lr": lr, "batch_size": 32},
        "model_stats": {
            "n_params": count_parameters(model),
            "flops_per_token": estimate_inference_flops_per_token(
                model_cfg, seq_len=MAX_SEQ_LEN, extra_steps=default_extra_steps_for_config(model_cfg)
            ),
        },
        "train_seconds": train_seconds,
        "final_train_loss": res["final_train_loss"],
        "final_val_loss": res["final_val_loss"],
        "val_curve": [[h["step"], h["val_loss"]] for h in res["history"] if h.get("val_loss")],
        "cells": out_cells,
        "cell_hits": cell_hits,
        "key_swap": key_swap,
        "multiquery": multiquery,
        "eval_loops": eval_loops_report,
        "holdout": extra.get("holdout", {"mode": "prompt"}),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tasks", choices=("stratified", "pointer"), default="stratified")
    p.add_argument("--preset", choices=tuple(LR), default="micro-small")
    p.add_argument("--variant", choices=("ntp", "pause", "continuous_latent", "looped"), default="ntp",
                   help="model architecture variant (ntp=B1/B2, pause=B3, continuous_latent=B4, looped=Huginn-style)")
    p.add_argument("--n-pause-tokens", type=int, default=4, help="number of pause tokens when --variant pause")
    p.add_argument("--n-latent-steps", type=int, default=4, help="number of continuous latent steps when --variant continuous_latent")
    p.add_argument("--n-loops", type=int, default=3, help="recurrent core loops when --variant looped")
    p.add_argument("--eval-loops", type=lambda s: tuple(int(x) for x in s.split(",")) if s else (), default=(),
                   help="optional comma-separated test-time loop counts for dynamic unrolling eval (e.g. 3,4,5)")
    p.add_argument("--init-checkpoint", default=None,
                   help="warm-start weights from a saved checkpoint (strict load; supports ntp -> wrapper base_lm)")
    p.add_argument("--train-depths", type=lambda s: tuple(int(x) for x in s.split(",")), default=(2, 4))
    p.add_argument("--ood-depths", type=lambda s: tuple(int(x) for x in s.split(",")), default=(6, 8))
    p.add_argument("--answer-only", action="store_true")
    p.add_argument("--pool-size", type=int, default=DEFAULT_POINTER_POOL, help="pointer variable names v0..v<N-1>")
    p.add_argument("--queries-per-row", type=int, choices=(1, POINTER_CHAINS), default=1,
                   help=f"pointer inputs: 1 = one query per prompt (EXP-006); {POINTER_CHAINS} = every chain head queried in one row")
    p.add_argument("--labelled-queries", type=int, default=None,
                   help="answers supervised per multi-query row (default: all queries)")
    p.add_argument("--kv-format", choices=("equals", "adjacent"), default="equals",
                   help="pointer binding layout: equals ([k, '=', v]) or adjacent ([k, v, '='])")
    p.add_argument("--query-format", choices=("key_ans", "ans_key"), default="key_ans",
                   help="pointer query layout: key_ans (Query: k<ans>) or ans_key (Query: <ans>k)")
    p.add_argument("--answer-history", choices=("gold", "masked"), default="gold",
                   help="multi-query answer slots in input_ids: gold answer tokens or neutral <sep> placeholders")
    p.add_argument("--holdout", choices=("prompt", "bindings"), default="prompt",
                   help="pointer eval rows exclude train prompts (EXP-006) or every train binding set")
    p.add_argument("--eval-seed", type=int, default=POINTER_EVAL_SEED, help="seed of the pointer eval binding sets")
    p.add_argument("--seed", type=int, default=SEED, help="training data, model init, and dataloader seed (default 42)")
    p.add_argument("--lr", type=float, default=None, help="override preset learning rate (default: micro-small 1.5e-3)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--eval-checkpoint", default=None,
                   help="score this saved probe checkpoint (`<output>.d/checkpoint.pt`) instead of training")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu",
                   help="training and eval device (default cpu, as EXP-006 to EXP-008 ran); every arm of one experiment uses one device")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    if set(args.train_depths) & set(args.ood_depths):
        p.error("--train-depths and --ood-depths must be disjoint")
    if args.labelled_queries is None:
        args.labelled_queries = args.queries_per_row
    if not 1 <= args.labelled_queries <= args.queries_per_row:
        p.error(f"--labelled-queries must be between 1 and --queries-per-row ({args.queries_per_row})")
    if args.queries_per_row > 1 and args.holdout != "bindings":
        p.error("--queries-per-row > 1 needs --holdout bindings: a multi-query row contains every single-query prompt")
    if args.holdout == "bindings" and args.tasks != "pointer":
        p.error("--holdout bindings applies to --tasks pointer only")
    if (args.kv_format != "equals" or args.query_format != "key_ans") and (
        args.tasks != "pointer" or args.holdout != "bindings"
    ):
        p.error("--kv-format and --query-format non-defaults require --tasks pointer --holdout bindings")
    if args.answer_history != "gold" and (args.tasks != "pointer" or args.queries_per_row <= 1):
        p.error("--answer-history masked requires --tasks pointer --queries-per-row > 1")
    if args.variant in ("pause", "continuous_latent") and args.queries_per_row > 1:
        p.error("--variant pause/continuous_latent inserts one latent/pause block per row and requires --queries-per-row 1")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    report = run_probe(args)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    for key, c in report["cells"].items():
        print(f"{key:42s} acc {c['acc'] * 100:5.1f}% (blind {c['prompt_blind_acc'] * 100:5.1f}%)  "
              f"nll {c['mean_nll']:.3f} (blind {c['prompt_blind_nll']:.3f})  n={c['n']}")
    return report


if __name__ == "__main__":
    main()
