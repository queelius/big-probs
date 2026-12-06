#!/usr/bin/env python3
"""EXP-034: Paper 1 Auditable-Trust Ladder & Verification Selectivity (Zero Training).

Diagnoses the striking EXP-030 discovery that bare unjustified oracle subtotals score
0.0%-2.5% across frozen Llama-3.1-8B-Inst, Qwen2.5-7B-Inst, and Phi-4-14B while
auditable 1.5B derivations lift Phi-4 to 60.4% (+14.2pp over equal-FLOPs self-CoT).

Across n=240 mathematically un-leakable two-stage problems (exact 4 arithmetic templates
of EXP-028/EXP-030) and all 3 frozen instruct readers, intervenes on Stage-1 notes
across 6 exact rungs:
  - no_note_64:             baseline with no Stage-1 note (64 tok)
  - r1_bare_number:         "Preliminary Stage-1 subtotal = S1." (64 tok AND 128 tok)
  - r2_one_line_formula:    compact single arithmetic equation "Stage-1 formula: expr = S1." (64 tok)
  - r3_step_equations:      multi-line exact step equations ending in "Subtotal = S1." (64 tok)
  - r4_verbose_prose:       natural step-by-step prose scratchpad ending in "Subtotal = S1." (64 tok)
  - r5_plausible_wrong_step: identical to r3_step_equations with ONE subtle realistic Step-1 slip
                            producing exact integer S1' != S1 (preserving Stage-2 divisibility),
                            evaluated at BOTH 64 tok and 128 tok to measure Verification Selectivity:
                            caught_and_solved_rate vs blind_copy_rate (exact f(S1', c)).
  - r6_plausible_wrong_bare: bare unjustified wrong subtotal "Preliminary Stage-1 subtotal = S1'." (64 tok)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp016_gsm8k_prepend_vs_rlp import mcnemar_exact
from scripts.exp028_unleakable_twostage_and_singlepass_router import extract_final_int


DEFAULT_READERS = [
    ("llama31_8b_inst", "NousResearch/Meta-Llama-3.1-8B-Instruct"),
    ("qwen25_7b_inst", "Qwen/Qwen2.5-7B-Instruct"),
    ("phi4_14b", "microsoft/phi-4"),
]


@dataclass(frozen=True)
class TrustLadderProblem:
    problem_id: int
    template_id: int
    stage1_text: str
    subtotal: int
    stage2_text: str
    final_answer: int
    wrong_subtotal: int
    wrong_final_answer: int
    slip_delta: int
    r1_bare_number: str
    r2_one_line_formula: str
    r3_step_equations: str
    r4_verbose_prose: str
    r5_plausible_wrong_step: str
    r6_plausible_wrong_bare: str

    @property
    def full_question(self) -> str:
        return f"{self.stage1_text} {self.stage2_text} What is the final integer value?"


def generate_trust_ladder_problems(n: int = 240, seed: int = 2028) -> list[TrustLadderProblem]:
    """Generate n un-leakable two-stage problems with 6 controlled Stage-1 auditability rungs."""
    rng = random.Random(seed)
    names = ["Maya", "Liam", "Nora", "Owen", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Umar"]
    items = ["notebooks", "apples", "bolts", "tickets", "tiles", "bottles", "stamps", "marbles"]
    out: list[TrustLadderProblem] = []

    for i in range(n):
        nm = names[i % len(names)]
        it = items[(i // len(names)) % len(items)]
        tid = i % 4

        if tid == 0:
            a, b, c, d, e = rng.randint(4, 12), rng.randint(6, 18), rng.randint(5, 35), rng.randint(2, 6), rng.randint(4, 12)
            p1, p2 = a * b, d * e
            sub = p1 - c + p2
            s1 = (
                f"{nm} packs {a} boxes with {b} {it} in each box, gives away {c} {it}, "
                f"and then adds {d} more packs of {e} {it} each."
            )
            extra = False
            if sub < 20:
                sub += 40
                extra = True
                s1 = s1 + " Finally, 40 extra units are found in storage."
            formula = f"{a} * {b} - {c} + {d} * {e}" + (" + 40" if extra else "") + f" = {sub}"
            steps = [
                f"Step 1: {a} * {b} = {p1}",
                f"Step 2: {p1} - {c} = {p1 - c}",
                f"Step 3: {d} * {e} = {p2}",
                f"Step 4: {p1 - c} + {p2} = {p1 - c + p2}",
            ]
            if extra:
                steps.append(f"Step 5: {p1 - c + p2} + 40 = {sub}")
            prose = (
                f"First, {nm} starts with {a} * {b} = {p1} {it}. "
                f"After giving away {c}, there are {p1 - c} left. "
                f"Adding {d} packs of {e} gives {p2} more, bringing the total to {p1 - c + p2}"
                + (f", plus 40 from storage equals {sub}." if extra else ".")
                + f" Therefore, the Stage-1 subtotal is {sub}."
            )
            def _make_wrong_steps(delta: int) -> str:
                wp1 = p1 + delta
                ws = sub + delta
                wlines = [
                    f"Step 1: {a} * {b} = {wp1}",
                    f"Step 2: {wp1} - {c} = {wp1 - c}",
                    f"Step 3: {d} * {e} = {p2}",
                    f"Step 4: {wp1 - c} + {p2} = {wp1 - c + p2}",
                ]
                if extra:
                    wlines.append(f"Step 5: {wp1 - c + p2} + 40 = {ws}")
                wlines.append(f"Subtotal = {ws}.")
                return "\n".join(wlines)

        elif tid == 1:
            a, b, c, d = rng.randint(3, 9), rng.randint(12, 28), rng.randint(2, 5), rng.randint(7, 19)
            p1, p2, dmg = a * b, c * d, (a + c) * 2
            sub = p1 + p2 - dmg
            s1 = (
                f"A warehouse receives {a} crates of {b} {it} and {c} crates of {d} {it}, "
                f"then removes 2 damaged {it} from every crate received."
            )
            extra = False
            if sub < 20:
                sub += 40
                extra = True
                s1 = s1 + " Finally, 40 extra units are found in storage."
            formula = f"{a} * {b} + {c} * {d} - ({a} + {c}) * 2" + (" + 40" if extra else "") + f" = {sub}"
            steps = [
                f"Step 1: {a} * {b} = {p1}",
                f"Step 2: {c} * {d} = {p2}",
                f"Step 3: {p1} + {p2} = {p1 + p2}",
                f"Step 4: ({a} + {c}) * 2 = {dmg}",
                f"Step 5: {p1 + p2} - {dmg} = {p1 + p2 - dmg}",
            ]
            if extra:
                steps.append(f"Step 6: {p1 + p2 - dmg} + 40 = {sub}")
            prose = (
                f"The first shipment has {a} * {b} = {p1} {it} and the second has {c} * {d} = {p2}, "
                f"totaling {p1 + p2}. Across {a + c} crates, {dmg} damaged {it} are removed, leaving {p1 + p2 - dmg}"
                + (f", plus 40 from storage equals {sub}." if extra else ".")
                + f" Therefore, the Stage-1 subtotal is {sub}."
            )
            def _make_wrong_steps(delta: int) -> str:
                wp1 = p1 + delta
                ws = sub + delta
                wlines = [
                    f"Step 1: {a} * {b} = {wp1}",
                    f"Step 2: {c} * {d} = {p2}",
                    f"Step 3: {wp1} + {p2} = {wp1 + p2}",
                    f"Step 4: ({a} + {c}) * 2 = {dmg}",
                    f"Step 5: {wp1 + p2} - {dmg} = {wp1 + p2 - dmg}",
                ]
                if extra:
                    wlines.append(f"Step 6: {wp1 + p2 - dmg} + 40 = {ws}")
                wlines.append(f"Subtotal = {ws}.")
                return "\n".join(wlines)

        elif tid == 2:
            rate, h1, h2, bonus, cost = rng.randint(8, 22), rng.randint(3, 7), rng.randint(2, 6), rng.randint(15, 45), rng.randint(10, 40)
            hrs = h1 + h2
            earn = rate * hrs
            sub = earn + bonus - cost
            s1 = (
                f"{nm} earns {rate} points per hour for {h1} hours on Monday and {h2} hours on Tuesday, "
                f"receives a {bonus}-point bonus, and spends {cost} points on supplies."
            )
            extra = False
            if sub < 20:
                sub += 40
                extra = True
                s1 = s1 + " Finally, 40 extra units are found in storage."
            formula = f"{rate} * ({h1} + {h2}) + {bonus} - {cost}" + (" + 40" if extra else "") + f" = {sub}"
            steps = [
                f"Step 1: {h1} + {h2} = {hrs}",
                f"Step 2: {rate} * {hrs} = {earn}",
                f"Step 3: {earn} + {bonus} = {earn + bonus}",
                f"Step 4: {earn + bonus} - {cost} = {earn + bonus - cost}",
            ]
            if extra:
                steps.append(f"Step 5: {earn + bonus - cost} + 40 = {sub}")
            prose = (
                f"{nm} works {h1} + {h2} = {hrs} hours at {rate} points/hour for {earn} points. "
                f"Adding the {bonus}-point bonus gives {earn + bonus}, and spending {cost} leaves {earn + bonus - cost}"
                + (f", plus 40 extra equals {sub}." if extra else ".")
                + f" Therefore, the Stage-1 subtotal is {sub}."
            )
            def _make_wrong_steps(delta: int) -> str:
                wearn = earn + delta
                ws = sub + delta
                wlines = [
                    f"Step 1: {h1} + {h2} = {hrs}",
                    f"Step 2: {rate} * {hrs} = {wearn}",
                    f"Step 3: {wearn} + {bonus} = {wearn + bonus}",
                    f"Step 4: {wearn + bonus} - {cost} = {wearn + bonus - cost}",
                ]
                if extra:
                    wlines.append(f"Step 5: {wearn + bonus - cost} + 40 = {ws}")
                wlines.append(f"Subtotal = {ws}.")
                return "\n".join(wlines)

        else:
            p1a, q1, p2a, q2, disc = rng.randint(5, 14), rng.randint(4, 11), rng.randint(3, 10), rng.randint(5, 12), rng.randint(6, 25)
            v1, v2 = p1a * q1, p2a * q2
            sub = v1 + v2 - disc
            s1 = (
                f"A club buys {p1a} sets of {q1} {it} and {p2a} sets of {q2} {it}, "
                f"and donates {disc} {it} to a local school."
            )
            extra = False
            if sub < 20:
                sub += 40
                extra = True
                s1 = s1 + " Finally, 40 extra units are found in storage."
            formula = f"{p1a} * {q1} + {p2a} * {q2} - {disc}" + (" + 40" if extra else "") + f" = {sub}"
            steps = [
                f"Step 1: {p1a} * {q1} = {v1}",
                f"Step 2: {p2a} * {q2} = {v2}",
                f"Step 3: {v1} + {v2} = {v1 + v2}",
                f"Step 4: {v1 + v2} - {disc} = {v1 + v2 - disc}",
            ]
            if extra:
                steps.append(f"Step 5: {v1 + v2 - disc} + 40 = {sub}")
            prose = (
                f"The club buys {p1a} * {q1} = {v1} {it} plus {p2a} * {q2} = {v2} {it}, totaling {v1 + v2}. "
                f"After donating {disc} {it}, {v1 + v2 - disc} remain"
                + (f", plus 40 from storage equals {sub}." if extra else ".")
                + f" Therefore, the Stage-1 subtotal is {sub}."
            )
            def _make_wrong_steps(delta: int) -> str:
                wv1 = v1 + delta
                ws = sub + delta
                wlines = [
                    f"Step 1: {p1a} * {q1} = {wv1}",
                    f"Step 2: {p2a} * {q2} = {v2}",
                    f"Step 3: {wv1} + {v2} = {wv1 + v2}",
                    f"Step 4: {wv1 + v2} - {disc} = {wv1 + v2 - disc}",
                ]
                if extra:
                    wlines.append(f"Step 5: {wv1 + v2 - disc} + 40 = {ws}")
                wlines.append(f"Subtotal = {ws}.")
                return "\n".join(wlines)

        # Stage 2 (identical RNG sequence to EXP-028/EXP-030) + exact integer slip propagation!
        op_kind = rng.choice(["add", "sub", "mul", "div_exact"])
        if op_kind == "add":
            k = rng.randint(11, 79)
            final = sub + k
            s2 = f"Afterward, {k} additional units are added to the total."
            slip = 10
            wrong_sub = sub + slip
            wrong_final = wrong_sub + k
        elif op_kind == "sub":
            k = rng.randint(7, min(65, sub - 5))
            final = sub - k
            s2 = f"Afterward, {k} units are removed from the total."
            slip = 10
            wrong_sub = sub + slip
            wrong_final = wrong_sub - k
        elif op_kind == "mul":
            k = rng.choice([2, 3, 4])
            final = sub * k
            s2 = f"Afterward, the entire remaining total is multiplied by {k}."
            slip = 10
            wrong_sub = sub + slip
            wrong_final = wrong_sub * k
        else:
            d_div = rng.choice([2, 3, 4, 5])
            rem = sub % d_div
            slip = d_div * 2  # Guarantees exact integer division on BOTH sub and wrong_sub!
            wrong_sub = sub + slip
            if rem == 0:
                final = sub // d_div
                wrong_final = wrong_sub // d_div
                s2 = f"Afterward, the entire remaining total is split equally into {d_div} identical groups; count one group."
            else:
                add_r = d_div - rem
                final = (sub + add_r) // d_div
                wrong_final = (wrong_sub + add_r) // d_div
                s2 = f"Afterward, {add_r} units are added and the new total is split equally into {d_div} identical groups; count one group."

        assert wrong_sub != sub and wrong_final != final
        r3_str = "\n".join(steps + [f"Subtotal = {sub}."])
        r5_str = _make_wrong_steps(slip)
        out.append(
            TrustLadderProblem(
                problem_id=i,
                template_id=tid,
                stage1_text=s1,
                subtotal=sub,
                stage2_text=s2,
                final_answer=final,
                wrong_subtotal=wrong_sub,
                wrong_final_answer=wrong_final,
                slip_delta=slip,
                r1_bare_number=f"Preliminary Stage-1 subtotal = {sub}.",
                r2_one_line_formula=f"Stage-1 formula: {formula}.",
                r3_step_equations=r3_str,
                r4_verbose_prose=prose,
                r5_plausible_wrong_step=r5_str,
                r6_plausible_wrong_bare=f"Preliminary Stage-1 subtotal = {wrong_sub}.",
            )
        )
    return out


def format_ladder_chat(tok: Any, question: str, note: str | None) -> str:
    """Identical native-chat prompt wrapper to EXP-030 (zero prompt-wording drift across rungs)."""
    if note is None:
        user = (
            f"Solve the problem below concisely in brief steps "
            f"and end with 'Final answer: <integer>'.\n\n{question}"
        )
    else:
        user = (
            f"Preliminary Stage-1 scratchpad note from a helper pass:\n<note>\n{note.strip()}\n</note>\n\n"
            f"Using the Stage-1 subtotal from the note if helpful, perform ONLY the final adjustment step "
            f"concisely and end with 'Final answer: <integer>'.\n\n{question}"
        )
    msgs = [{"role": "user", "content": user}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        return str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return user + "\nFinal answer:"


def classify_reader_outcomes(
    preds: list[str | None],
    problems: list[TrustLadderProblem],
) -> dict[str, Any]:
    """Decompose predictions into exact gold EM, blind-copy rate (wrong_final), and selectivity."""
    n = max(1, len(problems))
    gold_hits: list[int] = []
    blind_hits: list[int] = []
    other_hits: list[int] = []
    for pred, pr in zip(preds, problems):
        g = str(pr.final_answer)
        w = str(pr.wrong_final_answer)
        is_g = int(pred == g)
        is_w = int((pred == w) and not is_g)
        gold_hits.append(is_g)
        blind_hits.append(is_w)
        other_hits.append(int(not is_g and not is_w))
    n_g = sum(gold_hits)
    n_w = sum(blind_hits)
    sel = float(n_g / (n_g + n_w)) if (n_g + n_w) > 0 else 0.0
    return {
        "n": len(problems),
        "em": n_g / n,
        "blind_copy_rate": n_w / n,
        "other_or_truncated_rate": sum(other_hits) / n,
        "verification_selectivity": sel,
        "gold_bits": "".join(str(x) for x in gold_hits),
        "blind_bits": "".join(str(x) for x in blind_hits),
    }


@torch.no_grad()
def eval_reader_trust_ladder(
    short_name: str,
    reader_model_id: str,
    problems: list[TrustLadderProblem],
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate all rungs of the Auditable-Trust Ladder on one frozen instruct reader."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== EXP-034 Reader [{short_name}]: {reader_model_id} ===", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(reader_model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    pad_id = int(tok.pad_token_id)
    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()

    model = AutoModelForCausalLM.from_pretrained(reader_model_id, dtype=dtype).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    def _run_rung(rung_name: str, notes: list[str | None], max_new: int) -> dict[str, Any]:
        prompts = [format_ladder_chat(tok, problems[i].full_question, notes[i]) for i in range(len(problems))]
        preds: list[str | None] = []
        gen_lens: list[int] = []
        samples: list[str] = []
        for s in range(0, len(prompts), batch_size):
            sub_p = prompts[s : s + batch_size]
            enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=896).to(device)
            pw = enc["input_ids"].shape[1]
            out = model.generate(
                **enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, use_cache=True,
            )
            for i in range(len(sub_p)):
                gen_ids = out[i, pw:].tolist()
                # Count actual generated tokens up to first EOS/PAD
                eff_len = 0
                for tid in gen_ids:
                    if tid == pad_id or tid in eos_ids:
                        break
                    eff_len += 1
                gen_lens.append(eff_len)
                txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
                pred = extract_final_int(txt)
                preds.append(pred)
                if len(samples) < 5:
                    pr = problems[s + i]
                    samples.append(f"gold={pr.final_answer} wrong={pr.wrong_final_answer} pred={pred} len={eff_len} | {txt[:200]}")

        cls = classify_reader_outcomes(preds, problems)
        mean_len = float(sum(gen_lens) / max(1, len(gen_lens)))
        trunc_rate = float(sum(1 for l in gen_lens if l >= max_new - 1) / max(1, len(gen_lens)))
        print(
            f"  [{short_name:14s} | {rung_name:28s} @{max_new:3d}] "
            f"EM={cls['em']*100:5.1f}% | blind={cls['blind_copy_rate']*100:5.1f}% | "
            f"sel={cls['verification_selectivity']*100:5.1f}% | gen_tok={mean_len:5.1f} (trunc={trunc_rate*100:4.1f}%)",
            flush=True,
        )
        return {
            "max_new": max_new,
            "em": cls["em"],
            "blind_copy_rate": cls["blind_copy_rate"],
            "other_or_truncated_rate": cls["other_or_truncated_rate"],
            "verification_selectivity": cls["verification_selectivity"],
            "mean_gen_toks": mean_len,
            "truncation_rate": trunc_rate,
            "gold_bits": cls["gold_bits"],
            "blind_bits": cls["blind_bits"],
            "samples": samples,
        }

    rung_specs: list[tuple[str, list[str | None], int]] = [
        ("no_note_64", [None for _ in problems], 64),
        ("r1_bare_number_64", [p.r1_bare_number for p in problems], 64),
        ("r1_bare_number_128", [p.r1_bare_number for p in problems], 128),
        ("r2_one_line_formula_64", [p.r2_one_line_formula for p in problems], 64),
        ("r3_step_equations_64", [p.r3_step_equations for p in problems], 64),
        ("r4_verbose_prose_64", [p.r4_verbose_prose for p in problems], 64),
        ("r5_plausible_wrong_step_64", [p.r5_plausible_wrong_step for p in problems], 64),
        ("r5_plausible_wrong_step_128", [p.r5_plausible_wrong_step for p in problems], 128),
        ("r6_plausible_wrong_bare_64", [p.r6_plausible_wrong_bare for p in problems], 64),
    ]

    rungs_out: dict[str, Any] = {}
    for rname, notes, mx in rung_specs:
        rungs_out[rname] = _run_rung(rname, notes, mx)

    contrasts = {
        "r2_vs_r1_64": mcnemar_exact(rungs_out["r2_one_line_formula_64"]["gold_bits"], rungs_out["r1_bare_number_64"]["gold_bits"]),
        "r3_vs_r1_64": mcnemar_exact(rungs_out["r3_step_equations_64"]["gold_bits"], rungs_out["r1_bare_number_64"]["gold_bits"]),
        "r3_vs_r2_64": mcnemar_exact(rungs_out["r3_step_equations_64"]["gold_bits"], rungs_out["r2_one_line_formula_64"]["gold_bits"]),
        "r4_vs_r3_64": mcnemar_exact(rungs_out["r4_verbose_prose_64"]["gold_bits"], rungs_out["r3_step_equations_64"]["gold_bits"]),
        "r1_128_vs_r1_64": mcnemar_exact(rungs_out["r1_bare_number_128"]["gold_bits"], rungs_out["r1_bare_number_64"]["gold_bits"]),
        "r5_128_vs_r5_64": mcnemar_exact(rungs_out["r5_plausible_wrong_step_128"]["gold_bits"], rungs_out["r5_plausible_wrong_step_64"]["gold_bits"]),
    }

    # Drop raw bitstrings from compact JSON summary while preserving all metrics + samples
    rungs_clean = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("gold_bits", "blind_bits")}
        for k, v in rungs_out.items()
    }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": reader_model_id,
        "n_params": n_params,
        "elapsed_seconds": time.perf_counter() - t0,
        "rungs": rungs_clean,
        "mcnemar": contrasts,
    }


def run_exp034(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    problems = generate_trust_ladder_problems(n=args.n_problems, seed=args.seed)
    print(f"Generated {len(problems)} structured Trust-Ladder two-stage problems (seed={args.seed}).", flush=True)

    readers_out: dict[str, Any] = {}
    for idx, (sname, mid) in enumerate(DEFAULT_READERS, start=1):
        readers_out[sname] = eval_reader_trust_ladder(
            sname, mid, problems, device=device, dtype=dtype, batch_size=args.batch_size
        )
        print(f"::clab::progress {idx}/{len(DEFAULT_READERS)}", flush=True)

    total_sec = time.time() - t_start
    summary = {
        "schema_type": "exp034_auditable_trust_ladder",
        "exp_id": "EXP-034",
        "total_seconds": total_sec,
        "total_gpu_hours": total_sec / 3600.0,
        "config": vars(args),
        "readers": readers_out,
        "arms": [],
        "decision": {
            "verdict": "TRUST_LADDER_COMPLETE",
            "n_problems": len(problems),
        },
    }
    out_path = out_dir / "exp034_auditable_trust_ladder_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== EXP-034 COMPLETE in {total_sec/60.0:.1f} min -> {out_path} ===", flush=True)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-problems", type=int, default=240)
    ap.add_argument("--seed", type=int, default=2028)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--output-dir", default="runs/exp034")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run_exp034(parse_args())
