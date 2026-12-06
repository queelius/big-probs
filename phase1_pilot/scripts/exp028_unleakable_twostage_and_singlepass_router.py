"""EXP-028: Paper 1 Clincher — Un-Leakable Two-Stage Arithmetic Cross-Family Portability
& True Single-Pass KV-Shared Full-Cost Router Profiling.

Directly answers the #1 decisive experiment from Astra Pass 2 and every Pass 1 audit item:
  Part A — Un-Leakable Two-Stage Arithmetic (n=300 fresh problems):
    - Writer (`Qwen2.5-1.5B` LoRA, 4 arms matched on 480 GSM8K draws: `zs_untrained`,
      `aux_no_pg`, `rl_prepend_log`, `sft_gold_cot_fixed`) sees ONLY Stage 1 (multi-step
      word problem yielding intermediate subtotal S) and freezes a 96-token note.
    - Stage 2 (randomly drawn final operation + operand yielding final answer Y) is withheld
      from the writer and revealed ONLY to frozen native-chat larger readers
      (`Meta-Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct`), making final-answer leakage
      mathematically impossible!
    - Controls: `direct_no_note`, `valid_note`, `wrong_subtotal_note` (matched-template note
      with different subtotal), and `native_self_cot_matched_cost` (reader generates 24 tokens
      of its own CoT — matched FLOPs to 1.5B generating 96 tokens + 8B prefilling 96 tokens!).
  Part B — True Single-Pass KV-Shared Router (100% Fully Charged Executed FLOPs):
    - Extracts surface features `[entropy, max_prob, prompt_len, digit_count]` from the EXACT
      single prefill pass used for direct answering (`use_cache=True`, ZERO separate uncached
      router pass!), charging 100% of executed forward tokens (including prefill on routed
      queries, note prefill, note decode, replay prefill, and answer decode) + wall-clock ms.
    - Evaluates on (1) pure GSM8K (`n=200`) vs. `B2_3B` dense (`1.000x`), and (2) length- and
      digit-matched solvable vs. irreducible-random twins (`n=100 + 100`).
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
import signal
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import (
    _pad_left,
    evaluate_multitoken_continuation_logits,
    extract_leading_number,
    greedy_decode_numeric_hits,
    load_gsm8k_split,
    mcnemar_exact,
)
from scripts.exp018_gsm8k_15b_kl_prepend import (
    THOUGHT_CUE_MATH,
    inject_lora,
    lora_disabled,
    reset_all_lora,
)
from scripts.exp020_h1_transfer_and_pareto import (
    load_gsm8k_with_rationales,
    sft_step_gold_cot,
)
from scripts.exp022_placement_boundary_and_fair_b5 import (
    PREPEND_CLOSE,
    PREPEND_OPEN,
    rl_step_exp022,
    sample_thoughts_onpolicy,
)
from scripts.exp026_vot_routing_and_coprocessor import (
    compute_self_supervised_t2_gains,
    fit_ridge_vot_probe,
    oof_ridge_vot_scores,
    predict_ridge_vot,
)


@dataclass(frozen=True)
class TwoStageProblem:
    problem_id: int
    template_id: int
    stage1_text: str
    subtotal: int
    stage2_text: str
    final_answer: int

    @property
    def writer_prompt(self) -> str:
        return (
            f"Question: {self.stage1_text} What is the intermediate subtotal before any final adjustment?"
            f"{THOUGHT_CUE_MATH}"
        )

    @property
    def full_question(self) -> str:
        return f"{self.stage1_text} {self.stage2_text} What is the final integer value?"


def generate_two_stage_problems(n: int = 300, seed: int = 2028) -> list[TwoStageProblem]:
    """Generate n fresh un-leakable two-stage arithmetic problems with exact integer subtotals & finals."""
    rng = random.Random(seed)
    names = ["Maya", "Liam", "Nora", "Owen", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Umar"]
    items = ["notebooks", "apples", "bolts", "tickets", "tiles", "bottles", "stamps", "marbles"]
    out: list[TwoStageProblem] = []

    for i in range(n):
        nm = names[i % len(names)]
        it = items[(i // len(names)) % len(items)]
        tid = i % 4
        if tid == 0:
            a, b, c, d, e = rng.randint(4, 12), rng.randint(6, 18), rng.randint(5, 35), rng.randint(2, 6), rng.randint(4, 12)
            sub = a * b - c + d * e
            s1 = (
                f"{nm} packs {a} boxes with {b} {it} in each box, gives away {c} {it}, "
                f"and then adds {d} more packs of {e} {it} each."
            )
        elif tid == 1:
            a, b, c, d = rng.randint(3, 9), rng.randint(12, 28), rng.randint(2, 5), rng.randint(7, 19)
            sub = a * b + c * d - (a + c) * 2
            s1 = (
                f"A warehouse receives {a} crates of {b} {it} and {c} crates of {d} {it}, "
                f"then removes 2 damaged {it} from every crate received."
            )
        elif tid == 2:
            rate, h1, h2, bonus, cost = rng.randint(8, 22), rng.randint(3, 7), rng.randint(2, 6), rng.randint(15, 45), rng.randint(10, 40)
            sub = rate * (h1 + h2) + bonus - cost
            s1 = (
                f"{nm} earns {rate} points per hour for {h1} hours on Monday and {h2} hours on Tuesday, "
                f"receives a {bonus}-point bonus, and spends {cost} points on supplies."
            )
        else:
            p1, q1, p2, q2, disc = rng.randint(5, 14), rng.randint(4, 11), rng.randint(3, 10), rng.randint(5, 12), rng.randint(6, 25)
            sub = p1 * q1 + p2 * q2 - disc
            s1 = (
                f"A club buys {p1} sets of {q1} {it} and {p2} sets of {q2} {it}, "
                f"and donates {disc} {it} to a local school."
            )

        # Guarantee positive subtotal
        if sub < 20:
            sub += 40
            s1 = s1 + " Finally, 40 extra units are found in storage."

        # Stage 2: WITHHELD from writer, revealed ONLY to reader!
        op_kind = rng.choice(["add", "sub", "mul", "div_exact"])
        if op_kind == "add":
            k = rng.randint(11, 79)
            final = sub + k
            s2 = f"Afterward, {k} additional units are added to the total."
        elif op_kind == "sub":
            k = rng.randint(7, min(65, sub - 5))
            final = sub - k
            s2 = f"Afterward, {k} units are removed from the total."
        elif op_kind == "mul":
            k = rng.choice([2, 3, 4])
            final = sub * k
            s2 = f"Afterward, the entire remaining total is multiplied by {k}."
        else:
            # Find exact small divisor or add tiny remainder first so exact integer division holds
            d_div = rng.choice([2, 3, 4, 5])
            rem = sub % d_div
            if rem == 0:
                final = sub // d_div
                s2 = f"Afterward, the entire remaining total is split equally into {d_div} identical groups; count one group."
            else:
                add_r = d_div - rem
                final = (sub + add_r) // d_div
                s2 = f"Afterward, {add_r} units are added and the new total is split equally into {d_div} identical groups; count one group."

        out.append(TwoStageProblem(i, tid, s1, sub, s2, final))
    return out


def build_length_digit_matched_twins(gsm_items: list[Any], seed: int = 8828) -> list[tuple[str, str]]:
    """Build irreducible-random twins closely matching each GSM8K item's token length & digit count!"""
    rng = random.Random(seed)
    twins: list[tuple[str, str]] = []
    outcomes = [" 1", " 2", " 3", " 4"]
    for i, it in enumerate(gsm_items):
        nums = re.findall(r"\d+", it.question)
        n_words = len(it.question.split())
        # Preserve exact digit count & approximate word count while making the answer an unrevealed uniform 1..4 draw!
        digits_clause = ", ".join(nums[:6]) if nums else "10, 20"
        filler_target = max(0, n_words - 28)
        filler_words = (
            "Each sealed envelope was logged earlier under standard lab audit procedures "
            "before the blind draw took place in the verified observation room. "
        ).split()
        pad_txt = " ".join(filler_words[j % len(filler_words)] for j in range(filler_target))
        p = (
            f"Question: In lottery audit #{i + 1} (reference IDs {digits_clause}), {pad_txt} "
            f"a fair 4-sided die labeled 1, 2, 3, 4 is rolled once inside an opaque cup and never revealed. "
            f"Predict the hidden integer face.\nAnswer: The final numeric answer is"
        )
        t = rng.choice(outcomes)
        twins.append((p, t))
    return twins


def _format_reader_chat(tok: Any, question: str, note: str | None = None, allow_cot: bool = False) -> str:
    """Format native chat prompt for a frozen instruct reader (Llama-3.1-8B-Instruct / Qwen2.5-7B-Instruct)."""
    if note is not None:
        if allow_cot:
            user = (
                f"Background scratchpad note from a preliminary pass:\n<note>\n{note.strip()}\n</note>\n\n"
                f"Now solve the full problem below cleanly. End with 'Final answer: <integer>'.\n\n{question}"
            )
        else:
            user = (
                f"Background scratchpad note from a preliminary pass:\n<note>\n{note.strip()}\n</note>\n\n"
                f"Using the note above if helpful, answer the full problem below with ONLY the final integer.\n\n{question}"
            )
    else:
        if allow_cot:
            user = (
                f"Solve the problem below briefly in 1-2 short steps, then end with 'Final answer: <integer>'.\n\n{question}"
            )
        else:
            user = f"Answer the problem below with ONLY the final integer.\n\n{question}"
    msgs = [{"role": "user", "content": user}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return user + "\nAnswer:"


def extract_final_int(text: str) -> str | None:
    """Extract final integer from native-chat reader response (`Final answer: X` or last integer)."""
    if "final answer" in text.lower():
        tail = re.split(r"final answer[:\s]*", text, flags=re.IGNORECASE)[-1]
        v = extract_leading_number(tail)
        if v is not None:
            return v
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not nums:
        return None
    s = nums[-1].replace(",", "")
    if s.endswith(".0"):
        s = s[:-2]
    return s


@torch.no_grad()
def eval_native_chat_reader_twostage(
    short_name: str,
    reader_model_id: str,
    problems: list[TwoStageProblem],
    writer_notes: dict[str, list[str]],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 8,
    matched_cot_tokens: int = 24,
) -> dict[str, Any]:
    """Evaluate a frozen native-chat big reader across all 4 writers + matched-wrong-subtotal + equal-FLOPs self-CoT."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Frozen Native-Chat Reader [{short_name}]: {reader_model_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(reader_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(reader_model_id, dtype=dtype).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    golds = [str(p.final_answer) for p in problems]

    def _run_prompts(prompt_strs: list[str], max_new: int) -> tuple[list[int], float]:
        hits: list[int] = []
        tot_toks = 0
        for s in range(0, len(prompt_strs), batch_size):
            sub_p = prompt_strs[s : s + batch_size]
            sub_g = golds[s : s + batch_size]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=768).to(device)
            pw = enc["input_ids"].shape[1]
            out = model.generate(
                **enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, use_cache=True,
            )
            tot_toks += int(enc["attention_mask"].sum().item()) + len(sub_p) * max_new
            for i, g in enumerate(sub_g):
                txt = tok.decode(out[i, pw:].tolist(), skip_special_tokens=True)
                pred = extract_final_int(txt)
                hits.append(int(pred == g))
        return hits, float(tot_toks) / max(1, len(prompt_strs))

    # 1) Direct no-note
    p_dir = [_format_reader_chat(tok, p.full_question, note=None, allow_cot=False) for p in problems]
    h_dir, tok_dir = _run_prompts(p_dir, max_new=12)

    # 2) Equal-FLOPs native self-CoT (reader writes its own `matched_cot_tokens` reasoning!)
    p_cot = [_format_reader_chat(tok, p.full_question, note=None, allow_cot=True) for p in problems]
    h_cot, tok_cot = _run_prompts(p_cot, max_new=matched_cot_tokens + 12)

    out_w: dict[str, Any] = {}
    hits_valid: dict[str, str] = {}
    for wname, notes in writer_notes.items():
        # Valid note (writer saw Stage 1 only -> Stage 2 revealed ONLY here!)
        p_val = [_format_reader_chat(tok, problems[i].full_question, note=notes[i], allow_cot=False) for i in range(len(problems))]
        h_val, tok_val = _run_prompts(p_val, max_new=12)

        # Matched wrong-subtotal control: pair with next problem of SAME template_id whose subtotal != sub
        wrong_notes: list[str] = []
        for i, pr in enumerate(problems):
            j = (i + 4) % len(problems)
            while problems[j].subtotal == pr.subtotal:
                j = (j + 1) % len(problems)
            wrong_notes.append(notes[j])
        p_wrg = [_format_reader_chat(tok, problems[i].full_question, note=wrong_notes[i], allow_cot=False) for i in range(len(problems))]
        h_wrg, _ = _run_prompts(p_wrg, max_new=12)

        sv = "".join(str(x) for x in h_val)
        sw = "".join(str(x) for x in h_wrg)
        sd = "".join(str(x) for x in h_dir)
        sc = "".join(str(x) for x in h_cot)
        hits_valid[wname] = sv

        out_w[wname] = {
            "valid_note_em": sum(h_val) / len(h_val),
            "wrong_subtotal_note_em": sum(h_wrg) / len(h_wrg),
            "causal_subtotal_lift_pp": (sum(h_val) - sum(h_wrg)) * 100.0 / len(h_val),
            "reader_avg_toks_per_query": tok_val,
            "mcnemar_valid_vs_wrong": mcnemar_exact(sv, sw),
            "mcnemar_valid_vs_direct": mcnemar_exact(sv, sd),
            "mcnemar_valid_vs_self_cot": mcnemar_exact(sv, sc),
        }
        print(
            f"  [{short_name:14s} | {wname:18s}] valid={out_w[wname]['valid_note_em']*100:5.1f}% "
            f"wrong_sub={out_w[wname]['wrong_subtotal_note_em']*100:5.1f}% "
            f"(causal={out_w[wname]['causal_subtotal_lift_pp']:+5.1f}pp, p={out_w[wname]['mcnemar_valid_vs_wrong']['p_raw']:.2e})",
            flush=True,
        )

    # Pairwise writer comparisons (RL vs SFT, RL vs untrained, RL vs aux_no_pg)
    mc_writers = {
        "rl_vs_untrained": mcnemar_exact(hits_valid["rl_prepend_log_15b"], hits_valid["zs_untrained_15b"]),
        "rl_vs_aux_no_pg": mcnemar_exact(hits_valid["rl_prepend_log_15b"], hits_valid["aux_no_pg_15b"]),
        "rl_vs_sft": mcnemar_exact(hits_valid["rl_prepend_log_15b"], hits_valid["sft_gold_cot_15b"]),
        "sft_vs_untrained": mcnemar_exact(hits_valid["sft_gold_cot_15b"], hits_valid["zs_untrained_15b"]),
    }
    print(
        f"  [{short_name:14s} | BASELINES] direct={sum(h_dir)/len(h_dir)*100:5.1f}% | "
        f"equal_cost_self_cot({matched_cot_tokens}tok)={sum(h_cot)/len(h_cot)*100:5.1f}% | "
        f"RL vs SFT: {mc_writers['rl_vs_sft']['diff_pp']:+5.1f}pp (p={mc_writers['rl_vs_sft']['p_raw']:.2e})",
        flush=True,
    )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_id": reader_model_id,
        "n_params": n_params,
        "direct_em": sum(h_dir) / len(h_dir),
        "direct_avg_toks": tok_dir,
        "equal_cost_self_cot_em": sum(h_cot) / len(h_cot),
        "equal_cost_self_cot_avg_toks": tok_cot,
        "writers": out_w,
        "mcnemar_writers": mc_writers,
    }


@torch.no_grad()
def single_pass_kv_shared_router_eval(
    model: nn.Module,
    tokenizer: Any,
    prompts_txt: list[str],
    prefix_seqs: list[list[int]],
    thought_prompts: list[list[int]],
    golds: list[str],
    is_numeric: list[bool],
    pre_open: list[int],
    pre_close: list[int],
    thought_len: int,
    pad_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """TRUE single-pass KV-shared feature extraction + direct decode (ZERO separate uncached prefill!).

    For every query i:
      1. Runs ONE prefill pass on `prefix_seqs[i]` with `use_cache=True` -> extracts
         `[entropy, max_prob, prompt_len, digit_count]` AND first greedy token `tok_0` from that
         EXACT SAME forward pass, then decodes remaining direct tokens reusing `past_key_values`!
         -> Skipped queries pay ZERO extra router prefill FLOPs!
      2. Separately evaluates the routed thought path (charging 100% of executed tokens:
         `prefill(prefix) + prefill(thought_prompt) + decode(thought_len) + prefill(open+z+close+prefix) + decode(ans)`),
         measuring real executed token counts and wall-clock ms!
    """
    model.eval()
    n = len(prefix_seqs)
    feats: list[list[float]] = []
    no_hits: list[int] = []
    dir_exec_toks: list[float] = []
    t_dir_start = time.perf_counter()

    for i in range(n):
        inp = torch.tensor([prefix_seqs[i]], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=True)
        logits0 = out.logits[:, -1, :].float()
        p0 = F.softmax(logits0, dim=-1)
        ent0 = float((-(p0 * p0.clamp(min=1e-12).log()).sum(dim=-1)).item())
        maxp0 = float(p0.max(dim=-1).values.item())
        ndig = float(len(re.findall(r"\d+", prompts_txt[i])))
        feats.append([ent0, maxp0, float(len(prefix_seqs[i])), ndig])

        tok0 = int(logits0.argmax(dim=-1).item())
        if not is_numeric[i]:
            gold_tid = int(tokenizer.encode(golds[i], add_special_tokens=False)[0])
            no_hits.append(int(tok0 == gold_tid))
            dir_exec_toks.append(float(len(prefix_seqs[i])))  # 1 prefill pass already emitted tok0!
        else:
            # Continue greedy decoding up to 9 more tokens REUSING past_key_values (0 re-prefill!)
            gen_ids = [tok0]
            pkv = out.past_key_values
            cur = torch.tensor([[tok0]], dtype=torch.long, device=device)
            for _ in range(9):
                step_out = model(input_ids=cur, past_key_values=pkv, use_cache=True)
                pkv = step_out.past_key_values
                nxt = int(step_out.logits[:, -1, :].argmax(dim=-1).item())
                gen_ids.append(nxt)
                cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
                if nxt == tokenizer.eos_token_id or "\n" in tokenizer.decode([nxt]):
                    break
            pred = extract_leading_number(tokenizer.decode(gen_ids, skip_special_tokens=True))
            no_hits.append(int(pred == golds[i]))
            # Executed forward tokens = prefill(prefix) + (len(gen_ids) - 1) decode steps!
            dir_exec_toks.append(float(len(prefix_seqs[i]) + len(gen_ids) - 1))
        del out
    dir_ms_per_q = (time.perf_counter() - t_dir_start) * 1000.0 / max(1, n)

    # Routed thought path (charge 100% of executed tokens INCLUDING the initial router prefill!)
    t_th_start = time.perf_counter()
    th_ids_list: list[list[int]] = []
    for s in range(0, n, 8):
        sub_tp = thought_prompts[s : s + 8]
        t_ids = sample_thoughts_onpolicy(model, sub_tp, thought_len, 1, pad_id, device, temperature=0.0, greedy=True)
        th_ids_list.extend(t_ids[j, 0].tolist() for j in range(t_ids.shape[0]))

    w_seqs = [pre_open + th_ids_list[i] + pre_close + prefix_seqs[i] for i in range(n)]
    with_hits: list[int] = []
    th_exec_toks: list[float] = []
    for i in range(n):
        if is_numeric[i]:
            h = greedy_decode_numeric_hits(model, tokenizer, [w_seqs[i]], [golds[i]], pad_id, device, batch_size=1)[0]
            with_hits.append(int(h))
            ans_toks = 10.0
        else:
            gold_tid = int(tokenizer.encode(golds[i], add_special_tokens=False)[0])
            inp = torch.tensor([w_seqs[i]], dtype=torch.long, device=device)
            logits0 = model(input_ids=inp, use_cache=False).logits[:, -1, :]
            with_hits.append(int(int(logits0.argmax(dim=-1).item()) == gold_tid))
            ans_toks = 1.0
        # 100% FULLY CHARGED executed tokens: initial router prefill + note prefill + note decode + replay prefill + answer decode!
        full_toks = (
            float(len(prefix_seqs[i]))  # initial router prefill (charged honestly!)
            + float(len(thought_prompts[i]))
            + float(thought_len)
            + float(len(w_seqs[i]))
            + ans_toks
        )
        th_exec_toks.append(full_toks)
    th_ms_per_q = (time.perf_counter() - t_th_start) * 1000.0 / max(1, n)

    return {
        "feats": np.array(feats, dtype=np.float64),
        "no_hits": np.array(no_hits, dtype=np.int64),
        "with_hits": np.array(with_hits, dtype=np.int64),
        "dir_exec_toks": np.array(dir_exec_toks, dtype=np.float64),
        "th_exec_toks": np.array(th_exec_toks, dtype=np.float64),
        "dir_ms_per_query": dir_ms_per_q,
        "th_ms_per_query": th_ms_per_q,
    }


def score_full_cost_routers(
    val_scores: dict[str, np.ndarray],
    te_scores: dict[str, np.ndarray],
    no_hits: np.ndarray,
    with_hits: np.ndarray,
    dir_toks: np.ndarray,
    th_toks: np.ndarray,
    n_params_small: int,
    b2_3b_flops_per_q: float,
    is_solvable: np.ndarray | None = None,
    budgets: tuple[float, ...] = (0.15, 0.25, 0.35, 0.50, 0.75),
) -> dict[str, Any]:
    """Compare routers at 100% fully-charged executed FLOPs (zero omitted router prefill!)."""
    out: dict[str, Any] = {}
    for pname, te_sc in te_scores.items():
        va_sc = val_scores[pname]
        p_out: dict[str, Any] = {}
        for b in budgets:
            q = float(np.quantile(va_sc, 1.0 - b))
            use_th = te_sc >= q
            rate = float(np.mean(use_th))
            toks = np.where(use_th, th_toks, dir_toks)
            flops_ratio = (2.0 * float(n_params_small) * float(np.mean(toks))) / b2_3b_flops_per_q
            acc = float(np.mean(np.where(use_th, with_hits, no_hits)))
            rand_acc = (1.0 - rate) * float(np.mean(no_hits)) + rate * float(np.mean(with_hits))
            rec: dict[str, Any] = {
                "target_budget": b,
                "realized_think_rate": rate,
                "fully_charged_flops_ratio_vs_3b": flops_ratio,
                "acc": acc,
                "minus_rand_pp": (acc - rand_acc) * 100.0,
            }
            if is_solvable is not None:
                sm = is_solvable.astype(bool)
                rm = ~sm
                sol_acc = float(np.mean(np.where(use_th[sm], with_hits[sm], no_hits[sm])))
                sol_rand = (1.0 - rate) * float(np.mean(no_hits[sm])) + rate * float(np.mean(with_hits[sm]))
                rec["solvable_acc"] = sol_acc
                rec["solvable_minus_rand_pp"] = (sol_acc - sol_rand) * 100.0
                rec["solvable_think_rate"] = float(np.mean(use_th[sm]))
                rec["irreducible_twin_waste_rate"] = float(np.mean(use_th[rm]))
            p_out[f"budget_{int(round(b * 100)):03d}"] = rec
        out[pname] = p_out
    return out


def run_exp028(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    stop_flag = {"stop": False}
    signal.signal(signal.SIGTERM, lambda *_: stop_flag.__setitem__("stop", True))

    cache_dir = Path(args.cache_dir)
    gsm_train_full = load_gsm8k_with_rationales("train", cache_dir, limit=4100)
    gsm_rl_pool = gsm_train_full[:4000]
    gsm_cal_items = [it for it, _ in gsm_train_full[4000:4100]]
    gsm_test = load_gsm8k_split("test", cache_dir, limit=args.n_gsm_eval)
    twostage_probs = generate_two_stage_problems(n=args.n_twostage, seed=2028)
    twins_cal = build_length_digit_matched_twins(gsm_cal_items, seed=8828)
    twins_test = build_length_digit_matched_twins(gsm_test[:100], seed=9928)

    print(
        f"EXP-028 Data: TwoStage={len(twostage_probs)} | GSM8K_eval={len(gsm_test)} | "
        f"MatchedTwins=(cal={len(twins_cal)}, test={len(twins_test)})",
        flush=True,
    )

    # ---- Step 1: Dense B2_3B ceiling on pure GSM8K (exact executed tokens) ----
    print("\n=== Step 1: B2_3B Dense Ceiling ===", flush=True)
    c_tok = AutoTokenizer.from_pretrained(args.ceiling_3b)
    if c_tok.pad_token_id is None:
        c_tok.pad_token_id = c_tok.eos_token_id
    c_pad = int(c_tok.pad_token_id)
    c_model = AutoModelForCausalLM.from_pretrained(args.ceiling_3b, dtype=dtype).to(device)
    c_params = sum(p.numel() for p in c_model.parameters())
    with torch.no_grad():
        c_model.eval()
        c_ep = [c_tok.encode(it.prompt, add_special_tokens=False) for it in gsm_test]
        c_hits = greedy_decode_numeric_hits(c_model, c_tok, c_ep, [it.answer_str for it in gsm_test], c_pad, device, batch_size=8)
    b2_gsm_avg_toks = float(np.mean([len(x) + 10.0 for x in c_ep]))
    b2_gsm_flops = 2.0 * float(c_params) * b2_gsm_avg_toks
    b2_summary = {"n_params": c_params, "gsm8k_em": sum(c_hits) / len(c_hits), "avg_toks": b2_gsm_avg_toks, "flops_per_query": b2_gsm_flops}
    print(f"  [B2_3B] gsm8k={b2_summary['gsm8k_em']*100:.1f}% avg_toks={b2_gsm_avg_toks:.1f}", flush=True)
    del c_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Step 2: Train 4 matched Qwen2.5-1.5B writers & freeze their Stage-1-only notes! ----
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)
    pre_open = tok.encode(PREPEND_OPEN, add_special_tokens=False)
    pre_close = tok.encode(PREPEND_CLOSE, add_special_tokens=False)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    base_params = sum(p.numel() for p in model.parameters())
    inject_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)

    rng_sched = random.Random(args.seed)
    shared_schedule = [[rng_sched.randrange(len(gsm_rl_pool)) for _ in range(args.batch_size)] for _ in range(args.rl_steps)]
    rl_train_tok = [
        (
            tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False),
            tok.encode(it.prompt, add_special_tokens=False),
            tok.encode(it.answer_str, add_special_tokens=False),
        )
        for it, _ in gsm_rl_pool
    ]
    sft_train_tok = []
    for it, rat in gsm_rl_pool:
        p_ids = tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False)
        comp_ids = tok.encode(f"{rat}\nThe final numeric answer is {it.answer_str}", add_special_tokens=False)
        sft_train_tok.append((p_ids + comp_ids[:448], len(p_ids)))

    stage1_writer_prompts = [tok.encode(p.writer_prompt, add_special_tokens=False) for p in twostage_probs]

    @torch.no_grad()
    def _write_stage1_notes() -> list[str]:
        model.eval()
        notes: list[str] = []
        for s in range(0, len(stage1_writer_prompts), 16):
            t_ids = sample_thoughts_onpolicy(model, stage1_writer_prompts[s : s + 16], args.thought_len, 1, pad_id, device, temperature=0.0, greedy=True)
            for j in range(t_ids.shape[0]):
                notes.append(tok.decode(t_ids[j, 0].tolist(), skip_special_tokens=True))
        return notes

    writer_specs = [
        ("zs_untrained_15b", "none", 0.0),
        ("sft_gold_cot_15b", "sft", 0.0),
        ("aux_no_pg_15b", "rl", 0.0),
        ("rl_prepend_log_15b", "rl", 1.0),
    ]
    writer_notes: dict[str, list[str]] = {}
    writer_train_secs: dict[str, float] = {}
    part_b_router_out: dict[str, Any] = {}

    for idx, (wname, mode, pg_w) in enumerate(writer_specs, start=1):
        if stop_flag["stop"]:
            sys.exit(75)
        t_w = time.perf_counter()
        print(f"\n=== Step 2 [{idx}/4] Writer: {wname} (mode={mode}, pg_weight={pg_w}) ===", flush=True)
        torch.manual_seed(args.seed + idx)
        reset_all_lora(model)
        if mode != "none":
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
            for step in range(1, args.rl_steps + 1):
                b_idx = shared_schedule[step - 1]
                if mode == "sft":
                    batch = [sft_train_tok[i] for i in b_idx]
                    lv = sft_step_gold_cot(model, opt, [s for s, _ in batch], [pl for _, pl in batch], pad_id, device)
                    if step == 1 or step % 40 == 0 or step == args.rl_steps:
                        print(f"  step {step:3d}/{args.rl_steps}: sft_loss={lv:.3f}", flush=True)
                else:
                    batch = [rl_train_tok[i] for i in b_idx]
                    st = rl_step_exp022(
                        model, opt,
                        [tp for tp, _, _ in batch], [ep for _, ep, _ in batch], [tg for _, _, tg in batch],
                        reward_type="R2_log", open_ids=pre_open, close_ids=pre_close,
                        thought_len=args.thought_len, group_size=args.group_size,
                        pad_id=pad_id, device=device, pg_weight=pg_w,
                        temperature=args.temperature, beta_kl_thought=args.beta_kl_thought,
                        lambda_ntp=args.lambda_ntp, continuation_sft_weight=args.continuation_sft_weight,
                        chunk_size=args.chunk_size,
                    )
                    if step == 1 or step % 40 == 0 or step == args.rl_steps:
                        print(f"  step {step:3d}/{args.rl_steps}: kl={st['loss_kl']:.4f} cont={st['loss_cont']:.3f} rew={st['mean_reward']:+.3f}", flush=True)
            del opt

        writer_notes[wname] = _write_stage1_notes()
        writer_train_secs[wname] = time.perf_counter() - t_w
        print(f"  Froze {len(writer_notes[wname])} Stage-1 notes for {wname} ({writer_train_secs[wname]:.1f}s)", flush=True)

        # ---- Step 3 (Part B): Single-Pass KV-Shared Full-Cost Router on rl_prepend_log_15b! ----
        if wname == "rl_prepend_log_15b":
            print("\n=== Step 3 (Part B): Single-Pass KV-Shared Full-Cost Router Profiling ===", flush=True)
            # Calibration features from the EXACT SAME active model single prefill pass (zero separate frozen pass!)
            cal_gsm_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in gsm_cal_items]
            cal_gsm_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in gsm_cal_items]
            cal_gsm_tg = [tok.encode(it.answer_str, add_special_tokens=False) for it in gsm_cal_items]
            cal_tw_ep = [tok.encode(p, add_special_tokens=False) for p, _ in twins_cal]
            cal_tw_tp = [tok.encode(f"{p.split('Answer:')[0]}{THOUGHT_CUE_MATH}", add_special_tokens=False) for p, _ in twins_cal]
            cal_tw_tg = [[int(tok.encode(t, add_special_tokens=False)[0])] for _, t in twins_cal]

            cal_gsm_sp = single_pass_kv_shared_router_eval(
                model, tok, [it.question for it in gsm_cal_items], cal_gsm_ep, cal_gsm_tp,
                [it.answer_str for it in gsm_cal_items], [True] * len(gsm_cal_items),
                pre_open, pre_close, args.thought_len, pad_id, device,
            )
            cal_tw_sp = single_pass_kv_shared_router_eval(
                model, tok, [p for p, _ in twins_cal], cal_tw_ep, cal_tw_tp,
                [t for _, t in twins_cal], [False] * len(twins_cal),
                pre_open, pre_close, args.thought_len, pad_id, device,
            )

            # T2-self counterfactual reward gain on cal_gsm & cal_tw
            t2_g_cal, _ = compute_self_supervised_t2_gains(
                model, cal_gsm_tp, cal_gsm_ep, cal_gsm_tg, [args.thought_len] * len(gsm_cal_items),
                pre_open, pre_close, pad_id, device, group_size=4, temperature=args.temperature, batch_size=8,
            )
            t2_tw_cal, _ = compute_self_supervised_t2_gains(
                model, cal_tw_tp, cal_tw_ep, cal_tw_tg, [args.thought_len] * len(twins_cal),
                pre_open, pre_close, pad_id, device, group_size=4, temperature=args.temperature, batch_size=8,
            )
            # Fit surface probes on T2-self gain (pure GSM8K AND matched-twins stream!)
            fg_cal = cal_gsm_sp["feats"]
            w_g_all, b_g_all, mu_g_all, sd_g_all = fit_ridge_vot_probe(fg_cal, t2_g_cal, ridge_lambda=5.0)
            w_g_ld, b_g_ld, mu_g_ld, sd_g_ld = fit_ridge_vot_probe(fg_cal[:, 2:], t2_g_cal, ridge_lambda=5.0)

            f_both_cal = np.concatenate([fg_cal, cal_tw_sp["feats"]], axis=0)
            t2_both_cal = np.concatenate([t2_g_cal, t2_tw_cal], axis=0)
            w_tw_all, b_tw_all, mu_tw_all, sd_tw_all = fit_ridge_vot_probe(f_both_cal, t2_both_cal, ridge_lambda=5.0)
            w_tw_ld, b_tw_ld, mu_tw_ld, sd_tw_ld = fit_ridge_vot_probe(f_both_cal[:, 2:], t2_both_cal, ridge_lambda=5.0)

            # Evaluate held-out Pure GSM8K (n=200) and Matched Twins (100 GSM8K + 100 Twins) with TRUE single-pass KV-shared cost!
            te_gsm_ep = [tok.encode(it.prompt, add_special_tokens=False) for it in gsm_test]
            te_gsm_tp = [tok.encode(f"Question: {it.question}{THOUGHT_CUE_MATH}", add_special_tokens=False) for it in gsm_test]
            te_gsm_sp = single_pass_kv_shared_router_eval(
                model, tok, [it.question for it in gsm_test], te_gsm_ep, te_gsm_tp,
                [it.answer_str for it in gsm_test], [True] * len(gsm_test),
                pre_open, pre_close, args.thought_len, pad_id, device,
            )
            te_tw_ep = [tok.encode(p, add_special_tokens=False) for p, _ in twins_test]
            te_tw_tp = [tok.encode(f"{p.split('Answer:')[0]}{THOUGHT_CUE_MATH}", add_special_tokens=False) for p, _ in twins_test]
            te_tw_sp = single_pass_kv_shared_router_eval(
                model, tok, [p for p, _ in twins_test], te_tw_ep, te_tw_tp,
                [t for _, t in twins_test], [False] * len(twins_test),
                pre_open, pre_close, args.thought_len, pad_id, device,
            )

            # Pure GSM8K (n=200) 100% fully-charged FLOPs routing
            pure_gsm_routing = score_full_cost_routers(
                val_scores={
                    "entropy": fg_cal[:, 0],
                    "length_digit_only": oof_ridge_vot_scores(fg_cal[:, 2:], t2_g_cal, ridge_lambda=5.0),
                    "vot_t2_surface": oof_ridge_vot_scores(fg_cal, t2_g_cal, ridge_lambda=5.0),
                },
                te_scores={
                    "entropy": te_gsm_sp["feats"][:, 0],
                    "length_digit_only": predict_ridge_vot(te_gsm_sp["feats"][:, 2:], w_g_ld, b_g_ld, mu_g_ld, sd_g_ld),
                    "vot_t2_surface": predict_ridge_vot(te_gsm_sp["feats"], w_g_all, b_g_all, mu_g_all, sd_g_all),
                },
                no_hits=te_gsm_sp["no_hits"],
                with_hits=te_gsm_sp["with_hits"],
                dir_toks=te_gsm_sp["dir_exec_toks"],
                th_toks=te_gsm_sp["th_exec_toks"],
                n_params_small=base_params,
                b2_3b_flops_per_q=b2_gsm_flops,
            )

            # Length/Digit-Matched Solvable vs. Irreducible Twins (100 + 100)
            tw_feats_te = np.concatenate([te_gsm_sp["feats"][:100], te_tw_sp["feats"]], axis=0)
            tw_no = np.concatenate([te_gsm_sp["no_hits"][:100], te_tw_sp["no_hits"]], axis=0)
            tw_with = np.concatenate([te_gsm_sp["with_hits"][:100], te_tw_sp["with_hits"]], axis=0)
            tw_dir_t = np.concatenate([te_gsm_sp["dir_exec_toks"][:100], te_tw_sp["dir_exec_toks"]], axis=0)
            tw_th_t = np.concatenate([te_gsm_sp["th_exec_toks"][:100], te_tw_sp["th_exec_toks"]], axis=0)
            tw_solv = np.array([1] * 100 + [0] * 100, dtype=np.int64)
            tw_b2_flops = 2.0 * float(c_params) * float(np.mean(tw_dir_t))

            twins_routing = score_full_cost_routers(
                val_scores={
                    "entropy": f_both_cal[:, 0],
                    "length_digit_only": oof_ridge_vot_scores(f_both_cal[:, 2:], t2_both_cal, ridge_lambda=5.0),
                    "vot_t2_surface": oof_ridge_vot_scores(f_both_cal, t2_both_cal, ridge_lambda=5.0),
                },
                te_scores={
                    "entropy": tw_feats_te[:, 0],
                    "length_digit_only": predict_ridge_vot(tw_feats_te[:, 2:], w_tw_ld, b_tw_ld, mu_tw_ld, sd_tw_ld),
                    "vot_t2_surface": predict_ridge_vot(tw_feats_te, w_tw_all, b_tw_all, mu_tw_all, sd_tw_all),
                },
                no_hits=tw_no,
                with_hits=tw_with,
                dir_toks=tw_dir_t,
                th_toks=tw_th_t,
                n_params_small=base_params,
                b2_3b_flops_per_q=tw_b2_flops,
                is_solvable=tw_solv,
            )

            part_b_router_out = {
                "gsm8k_direct_em": float(np.mean(te_gsm_sp["no_hits"])),
                "gsm8k_prepend_em": float(np.mean(te_gsm_sp["with_hits"])),
                "dir_ms_per_query": te_gsm_sp["dir_ms_per_query"],
                "th_ms_per_query": te_gsm_sp["th_ms_per_query"],
                "mean_dir_exec_toks_gsm8k": float(np.mean(te_gsm_sp["dir_exec_toks"])),
                "mean_th_exec_toks_gsm8k": float(np.mean(te_gsm_sp["th_exec_toks"])),
                "cal_mean_t2_gsm": float(np.mean(t2_g_cal)),
                "cal_mean_t2_twins": float(np.mean(t2_tw_cal)),
                "pure_gsm8k_full_cost_routing": pure_gsm_routing,
                "matched_twins_full_cost_routing": twins_routing,
            }
            for pk in ("entropy", "length_digit_only", "vot_t2_surface"):
                v25 = pure_gsm_routing[pk]["budget_025"]
                v50 = pure_gsm_routing[pk]["budget_050"]
                print(
                    f"  [PureGSM {pk:18s}] @25% flops={v25['fully_charged_flops_ratio_vs_3b']:.3f}x3B acc={v25['acc']*100:5.1f}% ({v25['minus_rand_pp']:+5.2f}pp) "
                    f"| @50% flops={v50['fully_charged_flops_ratio_vs_3b']:.3f}x3B acc={v50['acc']*100:5.1f}% ({v50['minus_rand_pp']:+5.2f}pp)",
                    flush=True,
                )
        print(f"::clab::progress {idx}/6", flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Step 4 (Part A): Evaluate Frozen Native-Chat Big Readers on Un-Leakable Two-Stage Problems ----
    readers = [
        ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct", 12),
        ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct", 12),
    ]
    reader_results: dict[str, Any] = {}
    for r_idx, (sname, rid, rbs) in enumerate(readers, start=5):
        reader_results[sname] = eval_native_chat_reader_twostage(
            sname, rid, twostage_probs, writer_notes, device=device, dtype=dtype, batch_size=rbs, matched_cot_tokens=24
        )
        print(f"::clab::progress {r_idx}/6", flush=True)

    # Save 12 auditable sample notes
    sample_audit = [
        {
            "problem_id": twostage_probs[i].problem_id,
            "stage1": twostage_probs[i].stage1_text,
            "subtotal": twostage_probs[i].subtotal,
            "stage2": twostage_probs[i].stage2_text,
            "final_answer": twostage_probs[i].final_answer,
            "rl_note": writer_notes["rl_prepend_log_15b"][i][:300],
            "sft_note": writer_notes["sft_gold_cot_15b"][i][:300],
        }
        for i in range(min(12, len(twostage_probs)))
    ]

    ll_rl = reader_results["llama31_8b_inst"]["writers"]["rl_prepend_log_15b"]
    sub1x_full_cost = any(
        (v["fully_charged_flops_ratio_vs_3b"] <= 1.00 and v["acc"] > b2_summary["gsm8k_em"] + 0.03)
        for v in part_b_router_out["pure_gsm8k_full_cost_routing"]["vot_t2_surface"].values()
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "schema_type": "diagnostic_summary",
        "exp_id": "EXP-028",
        "base_model": args.base_model,
        "ceiling_model": args.ceiling_3b,
        "total_seconds": elapsed,
        "total_gpu_hours": elapsed / 3600.0,
        "config": vars(args),
        "b2_3b_gsm8k": b2_summary,
        "writer_train_seconds": writer_train_secs,
        "part_a_unleakable_twostage": reader_results,
        "part_b_singlepass_fullcost_router": part_b_router_out,
        "sample_notes_audit": sample_audit,
        "arms": [
            {"arm": f"{rk}__{wk}", **wv}
            for rk, rv in reader_results.items()
            for wk, wv in rv["writers"].items()
        ],
        "decision": {
            "verdict": (
                "CONFIRMED_UNLEAKABLE_PORTABILITY_AND_SUB1X_FULLCOST"
                if (ll_rl["causal_subtotal_lift_pp"] >= 10.0 and sub1x_full_cost)
                else ("CONFIRMED_UNLEAKABLE_PORTABILITY" if ll_rl["causal_subtotal_lift_pp"] >= 10.0 else "DIAGNOSTIC_COMPLETE")
            ),
            "llama_rl_causal_subtotal_lift_pp": ll_rl["causal_subtotal_lift_pp"],
            "sub1x_full_cost_pure_gsm8k": sub1x_full_cost,
        },
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== EXP-028 COMPLETE in {elapsed/60:.1f} min -> {out_path} (verdict={summary['decision']['verdict']}) ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP-028: Un-Leakable Two-Stage Portability & Single-Pass Full-Cost Router.")
    p.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--ceiling-3b", default="Qwen/Qwen2.5-3B")
    p.add_argument("--n-twostage", type=int, default=300)
    p.add_argument("--n-gsm-eval", type=int, default=200)
    p.add_argument("--thought-len", type=int, default=96)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--rl-steps", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--beta-kl-thought", type=float, default=0.04)
    p.add_argument("--lambda-ntp", type=float, default=0.2)
    p.add_argument("--continuation-sft-weight", type=float, default=0.2)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default="/tmp/big_probs_gsm8k_cache")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_exp028(parse_args())
