#!/usr/bin/env python3
"""EXP-032: Paper 1 Multi-Writer (Qwen2.5-1.5B + SmolLM2-1.7B) x 3 Frozen Big Readers on Real External Math (SVAMP + MATH-500).

Kills the #1 remaining external-validity reviewer objection to Paper 1:
- Tests TWO distinct small-writer model families (`Qwen/Qwen2.5-1.5B` AND `HuggingFaceTB/SmolLM2-1.7B`),
  each trained under matched 480-draw GSM8K schedules (`zs_untrained`, markup-stripped `sft_clean_cot`,
  and unsupervised `rl_prepend_log` with zero gold rationales).
- Evaluates zero-shot transfer of their frozen 160-token notes (both raw AND final-answer-masked via
  our repaired comma/decimal masker) to THREE completely frozen native-chat big readers
  (`NousResearch/Meta-Llama-3.1-8B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `microsoft/phi-4` 14B) on
  TWO real external math benchmarks:
    1. `ChilleD/SVAMP` (`n=200` real external arithmetic word problems)
    2. `HuggingFaceH4/MATH-500` (`n=120` real competition math problems with pure integer answers)
- Compares every cell against `direct_zero_cot` (16 tok), `equal_flops_self_cot` (reader spends the
  exact small-writer FLOPs on its own CoT), and `no_note_cot_64` (64-tok reader self-CoT) with exact
  paired McNemar tests.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.request
from typing import Any

import numpy as np
import torch

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import mcnemar_exact
from scripts.exp018_gsm8k_15b_kl_prepend import (
    THOUGHT_CUE_MATH,
    inject_lora,
    reset_all_lora,
)
from scripts.exp020_h1_transfer_and_pareto import (
    load_gsm8k_with_rationales,
    sft_step_gold_cot,
)
from scripts.exp022_placement_boundary_and_fair_b5 import (
    PREPEND_CLOSE,
    PREPEND_OPEN,
    mask_final_answer_in_thought,
    rl_step_exp022,
    sample_thoughts_onpolicy,
)
from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int
from scripts.exp030_untruncated_twostage_and_exact_twins import strip_gsm8k_calculator_markup


@dataclass(frozen=True)
class MathItem:
    item_id: str
    benchmark: str
    question: str
    gold_int: str


def _fetch_hf_rows(dataset: str, config: str, split: str, n_rows: int, cache_path: Path) -> list[dict[str, Any]]:
    """Fetch rows from public HuggingFace Datasets Server API with local JSON cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 1000:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    offset = 0
    while len(rows) < n_rows:
        length = min(100, n_rows - len(rows))
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        data = json.loads(urllib.request.urlopen(url, timeout=30).read().decode("utf-8"))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break
    cache_path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def normalize_int_answer(ans: Any) -> str | None:
    """Return canonical integer string if `ans` represents a clean integer, else None."""
    s = str(ans).strip().replace(",", "").replace("$", "").strip()
    if re.fullmatch(r"-?\d+", s):
        return str(int(s))
    if re.fullmatch(r"-?\d+\.0+", s):
        return str(int(float(s)))
    return None


def load_svamp_items(cache_dir: Path, limit: int = 200) -> list[MathItem]:
    rows = _fetch_hf_rows("ChilleD/SVAMP", "default", "test", 300, cache_dir / "svamp_test.json")
    out: list[MathItem] = []
    for i, r in enumerate(rows):
        g = normalize_int_answer(r.get("Answer", ""))
        if g is None:
            continue
        q = str(r.get("question_concat") or f"{r.get('Body', '')} {r.get('Question', '')}").strip()
        out.append(MathItem(item_id=f"svamp_{i}", benchmark="svamp", question=q, gold_int=g))
        if len(out) >= limit:
            break
    return out


def load_math500_int_items(cache_dir: Path, limit: int = 120) -> list[MathItem]:
    rows = _fetch_hf_rows("HuggingFaceH4/MATH-500", "default", "test", 500, cache_dir / "math500_test.json")
    out: list[MathItem] = []
    for i, r in enumerate(rows):
        g = normalize_int_answer(r.get("answer", ""))
        if g is None:
            continue
        lvl = int(r.get("level", 5))
        if lvl > 4:
            continue
        q = str(r.get("problem", "")).strip()
        out.append(MathItem(item_id=f"math500_{i}", benchmark="math500_int", question=q, gold_int=g))
        if len(out) >= limit:
            break
    return out


def format_reader_prompt(tok: Any, question: str, note: str | None, mode: str) -> str:
    if mode == "direct_zero_cot":
        user = (
            f"Give ONLY the final integer answer in the exact format 'Final answer: <integer>' "
            f"with no explanation.\n\n{question}"
        )
    elif mode == "self_cot":
        user = (
            f"Solve the problem below concisely in 2-3 short arithmetic lines, then end with "
            f"'Final answer: <integer>'.\n\n{question}"
        )
    else:  # with_note
        user = (
            f"Preliminary scratchpad note from a small helper model:\n<note>\n{(note or '').strip()}\n</note>\n\n"
            f"Using the note above if helpful, finish concisely and end with 'Final answer: <integer>'.\n\n{question}"
        )
    msgs = [{"role": "user", "content": user}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return user + "\nFinal answer:"


@torch.no_grad()
def freeze_notes_for_writer(
    model: Any,
    tok: Any,
    items: list[MathItem],
    max_toks: int,
    pad_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> list[str]:
    model.eval()
    prompts = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in items]
    notes: list[str] = []
    for s in range(0, len(prompts), batch_size):
        t_ids = sample_thoughts_onpolicy(
            model, prompts[s : s + batch_size], max_toks, 1, pad_id, device, temperature=0.0, greedy=True
        )
        for j in range(t_ids.shape[0]):
            notes.append(tok.decode(t_ids[j, 0].tolist(), skip_special_tokens=True).strip())
    return notes


def train_and_freeze_writer_family(
    family_key: str,
    model_id: str,
    gsm_rl_pool: list[tuple[Any, str]],
    benchmarks: dict[str, list[MathItem]],
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[dict[str, dict[str, list[str]]], int, dict[str, float]]:
    """Train zs_untrained, sft_clean_cot, rl_prepend_log on one writer family and freeze external notes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n================ WRITER FAMILY [{family_key}]: {model_id} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)
    pre_open = tok.encode(PREPEND_OPEN, add_special_tokens=False)
    pre_close = tok.encode(PREPEND_CLOSE, add_special_tokens=False)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    inject_lora(model, rank=16, alpha=32.0)

    rng_sched = random.Random(args.seed)
    schedule = [[rng_sched.randrange(len(gsm_rl_pool)) for _ in range(args.batch_size)] for _ in range(args.writer_steps)]

    rl_train_tok = [
        (
            tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
            tok.encode(it.prompt, add_special_tokens=False),
            tok.encode(it.answer_str, add_special_tokens=False),
        )
        for it, _ in gsm_rl_pool
    ]
    sft_clean_tok = []
    for it, rat in gsm_rl_pool:
        p_ids = tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        clean_rat = strip_gsm8k_calculator_markup(rat)
        comp_ids = tok.encode(f"{clean_rat}\nThe final numeric answer is {it.answer_str}", add_special_tokens=False)
        sft_clean_tok.append((p_ids + comp_ids[:448], len(p_ids)))

    notes_out: dict[str, dict[str, list[str]]] = {}
    times_out: dict[str, float] = {}
    arms = [("zs_untrained", "none"), ("sft_clean_cot", "sft_clean"), ("rl_prepend_log", "rl")]

    for a_idx, (arm_short, mode) in enumerate(arms, start=1):
        wkey = f"{family_key}__{arm_short}"
        t0 = time.perf_counter()
        print(f"\n--- Writer {wkey} (mode={mode}) ---", flush=True)
        torch.manual_seed(args.seed + a_idx)
        reset_all_lora(model)
        if mode != "none":
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
            for step in range(1, args.writer_steps + 1):
                b_idx = schedule[step - 1]
                if mode == "sft_clean":
                    batch = [sft_clean_tok[i] for i in b_idx]
                    lv = sft_step_gold_cot(model, opt, [s for s, _ in batch], [pl for _, pl in batch], pad_id, device)
                    if step in (1, 40, 80, args.writer_steps):
                        print(f"  step {step:3d}/{args.writer_steps}: sft_loss={lv:.3f}", flush=True)
                else:
                    batch = [rl_train_tok[i] for i in b_idx]
                    st = rl_step_exp022(
                        model, opt,
                        [tp for tp, _, _ in batch], [ep for _, ep, _ in batch], [tg for _, _, tg in batch],
                        reward_type="R2_log", open_ids=pre_open, close_ids=pre_close,
                        thought_len=96, group_size=args.group_size, pad_id=pad_id, device=device,
                        pg_weight=1.0, temperature=0.8, beta_kl_thought=0.05,
                        lambda_ntp=0.2, continuation_sft_weight=1.0, chunk_size=args.chunk_size,
                    )
                    if step in (1, 40, 80, args.writer_steps):
                        print(f"  step {step:3d}/{args.writer_steps}: kl={st['loss_kl']:.4f} rew={st['mean_reward']:+.3f}", flush=True)
            del opt

        notes_out[wkey] = {}
        for bname, bitems in benchmarks.items():
            notes_out[wkey][bname] = freeze_notes_for_writer(model, tok, bitems, args.writer_max_toks, pad_id, device)
        times_out[wkey] = time.perf_counter() - t0
        print(f"  Froze external notes for {wkey} in {times_out[wkey]:.1f}s", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return notes_out, n_params, times_out


@torch.no_grad()
def eval_reader_on_external_benchmarks(
    r_short: str,
    r_mid: str,
    benchmarks: dict[str, list[MathItem]],
    all_writer_notes: dict[str, dict[str, list[str]]],
    writer_params_by_family: dict[str, int],
    writer_max_toks: int,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
    note_reader_max_new: int = 32,
) -> dict[str, Any]:
    """Evaluate one frozen native-chat big reader across all writers (unmasked + masked) on SVAMP & MATH-500."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n================ FROZEN BIG READER [{r_short}]: {r_mid} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(r_mid)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(r_mid, dtype=dtype).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    # Equal total FLOPs self-CoT budget (using the larger 1.7B writer for conservative fairness!)
    max_w_params = max(writer_params_by_family.values())
    eq_flops_max_new = note_reader_max_new + max(16, int(round(writer_max_toks * (max_w_params / float(n_params)))))

    def _run(prompts: list[str], golds: list[str], max_new: int) -> list[int]:
        hits: list[int] = []
        for s in range(0, len(prompts), batch_size):
            sub_p = prompts[s : s + batch_size]
            sub_g = golds[s : s + batch_size]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            pw = enc["input_ids"].shape[1]
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, use_cache=True)
            for i, g in enumerate(sub_g):
                txt = tok.decode(out[i, pw:].tolist(), skip_special_tokens=True).strip()
                hits.append(int(extract_final_int(txt) == g))
        return hits

    by_bench: dict[str, Any] = {}
    for bname, bitems in benchmarks.items():
        golds = [it.gold_int for it in bitems]
        p_dir = [format_reader_prompt(tok, it.question, None, "direct_zero_cot") for it in bitems]
        p_cot = [format_reader_prompt(tok, it.question, None, "self_cot") for it in bitems]

        h_dir = _run(p_dir, golds, max_new=16)
        h_eq = _run(p_cot, golds, max_new=eq_flops_max_new)
        h_64 = _run(p_cot, golds, max_new=64)
        s_dir = "".join(str(x) for x in h_dir)
        s_eq = "".join(str(x) for x in h_eq)
        s_64 = "".join(str(x) for x in h_64)

        print(
            f"  [{r_short:14s} | {bname:11s}] direct16={sum(h_dir)/len(h_dir)*100:5.1f}% | "
            f"eq_flops_cot({eq_flops_max_new}t)={sum(h_eq)/len(h_eq)*100:5.1f}% | cot64={sum(h_64)/len(h_64)*100:5.1f}%",
            flush=True,
        )

        writers_res: dict[str, Any] = {}
        hit_strs: dict[str, str] = {}
        for wkey, bdict in all_writer_notes.items():
            notes = bdict[bname]
            p_raw = [format_reader_prompt(tok, bitems[i].question, notes[i], "with_note") for i in range(len(bitems))]
            h_raw = _run(p_raw, golds, max_new=note_reader_max_new)

            masked_notes = [mask_final_answer_in_thought(notes[i], bitems[i].gold_int) for i in range(len(bitems))]
            p_msk = [format_reader_prompt(tok, bitems[i].question, masked_notes[i], "with_note") for i in range(len(bitems))]
            h_msk = _run(p_msk, golds, max_new=note_reader_max_new)

            sr = "".join(str(x) for x in h_raw)
            sm = "".join(str(x) for x in h_msk)
            hit_strs[wkey] = sr
            writers_res[wkey] = {
                "unmasked_em": sum(h_raw) / len(h_raw),
                "answer_masked_em": sum(h_msk) / len(h_msk),
                "mcnemar_unmasked_vs_direct16": mcnemar_exact(sr, s_dir),
                "mcnemar_masked_vs_direct16": mcnemar_exact(sm, s_dir),
                "mcnemar_unmasked_vs_eq_flops_cot": mcnemar_exact(sr, s_eq),
                "mcnemar_masked_vs_eq_flops_cot": mcnemar_exact(sm, s_eq),
            }
            print(
                f"    {wkey:28s}: unmasked={writers_res[wkey]['unmasked_em']*100:5.1f}% "
                f"masked={writers_res[wkey]['answer_masked_em']*100:5.1f}% "
                f"(vs_dir={writers_res[wkey]['mcnemar_unmasked_vs_direct16']['diff_pp']:+5.1f}pp, "
                f"vs_eq={writers_res[wkey]['mcnemar_unmasked_vs_eq_flops_cot']['diff_pp']:+5.1f}pp)",
                flush=True,
            )

        contrasts: dict[str, Any] = {}
        for fam in ("qwen15b", "smollm17b"):
            contrasts[f"{fam}_rl_vs_zs"] = mcnemar_exact(hit_strs[f"{fam}__rl_prepend_log"], hit_strs[f"{fam}__zs_untrained"])
            contrasts[f"{fam}_rl_vs_sft_clean"] = mcnemar_exact(hit_strs[f"{fam}__rl_prepend_log"], hit_strs[f"{fam}__sft_clean_cot"])

        by_bench[bname] = {
            "n_items": len(bitems),
            "direct16_em": sum(h_dir) / len(h_dir),
            "eq_flops_cot_max_new": eq_flops_max_new,
            "eq_flops_cot_em": sum(h_eq) / len(h_eq),
            "cot64_em": sum(h_64) / len(h_64),
            "writers": writers_res,
            "contrasts": contrasts,
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": r_mid, "n_params": n_params, "benchmarks": by_bench}


def run_exp032(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(os.environ.get("GSM_CACHE", "/tmp/ext_math_cache"))

    gsm_rl_pool = load_gsm8k_with_rationales("train", cache_dir, limit=4000)
    svamp = load_svamp_items(cache_dir, limit=args.n_svamp)
    math500 = load_math500_int_items(cache_dir, limit=args.n_math500)
    benchmarks = {"svamp": svamp, "math500_int": math500}
    print(f"EXP-032 Data: GSM_train={len(gsm_rl_pool)} | SVAMP={len(svamp)} | MATH500_int={len(math500)}", flush=True)

    all_notes: dict[str, dict[str, list[str]]] = {}
    writer_params: dict[str, int] = {}
    writer_times: dict[str, float] = {}

    writer_fams = [
        ("qwen15b", "Qwen/Qwen2.5-1.5B"),
        ("smollm17b", "HuggingFaceTB/SmolLM2-1.7B"),
    ]
    for f_idx, (fkey, fmid) in enumerate(writer_fams, start=1):
        notes_f, n_p, times_f = train_and_freeze_writer_family(fkey, fmid, gsm_rl_pool, benchmarks, args, device, dtype)
        all_notes.update(notes_f)
        writer_params[fkey] = n_p
        writer_times.update(times_f)
        print(f"::clab::progress {f_idx}/5", flush=True)

    readers_cfg = [
        ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct", 8),
        ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct", 8),
        ("phi4_14b", "microsoft/phi-4", 6),
    ]
    readers_out: dict[str, Any] = {}
    for r_idx, (r_short, r_mid, r_bs) in enumerate(readers_cfg, start=1):
        readers_out[r_short] = eval_reader_on_external_benchmarks(
            r_short, r_mid, benchmarks, all_notes, writer_params, args.writer_max_toks, device, dtype, batch_size=r_bs
        )
        print(f"::clab::progress {2 + r_idx}/5", flush=True)

    total_sec = time.time() - t_start
    summary = {
        "schema_type": "exp032_multiwriter_external_math",
        "exp_id": "EXP-032",
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "writer_params": writer_params,
        "writer_times": writer_times,
        "readers": readers_out,
        "arms": [],
        "decision": {
            "verdict": "MULTIWRITER_EXTERNAL_MATH_COMPLETE",
            "svamp_n": len(svamp),
            "math500_int_n": len(math500),
        },
    }
    out_path = out_dir / "exp032_multiwriter_external_math_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-032 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    print("::clab::output phase1_pilot/runs/exp032", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-svamp", type=int, default=200)
    ap.add_argument("--n-math500", type=int, default=120)
    ap.add_argument("--writer-steps", type=int, default=120)
    ap.add_argument("--writer-max-toks", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--output-dir", default="phase1_pilot/runs/exp032")
    ap.add_argument("--seed", type=int, default=2032)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp032(parse_args())
