#!/usr/bin/env python3
"""Build and publish the 3 curated verification-stack benchmark suites to HuggingFace Datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(PILOT_DIR), str(SCRIPT_DIR), str(REPO_ROOT / "track2_h2")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp034_auditable_trust_ladder import extract_final_int, generate_trust_ladder_problems  # noqa: E402
from exp036_genuine_slip_and_untruncated_verification import edit_genuine_note_one_slip  # noqa: E402
from exp040_error_propagation_defenses import audit_arithmetic_equations  # noqa: E402
from exp054_zerogpu_32b_70b_paper2a_judges import build_controlled_bodies  # noqa: E402
from exp056_looped_counterfactual_and_echo_probe import (  # noqa: E402
    build_aleatoric_die_controls,
    build_counterfactual_binding_pairs,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_all_suites(stage_dir: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = {"suites": {}}

    # ------------------------------------------------------------------
    # Suite 1: Delegation & Blind Error Copying (7B -> 70B)
    # ------------------------------------------------------------------
    s1_dir = stage_dir / "benchmarks" / "delegation_blind_copying_7b_70b"
    s1_dir.mkdir(parents=True, exist_ok=True)

    problems = generate_trust_ladder_problems(n=160, seed=2036)
    notes_path = REPO_ROOT / "phase1_pilot/runs/exp053_cache/stage1_eq_notes.json"
    raw_notes = json.loads(notes_path.read_text(encoding="utf-8"))

    matched_probs, pair_rows = [], []
    for idx, (p, note) in enumerate(zip(problems, raw_notes)):
        slipped = edit_genuine_note_one_slip(note, p.subtotal, p.wrong_subtotal)
        if slipped is not None:
            wv = audit_arithmetic_equations(note)
            ws = audit_arithmetic_equations(slipped)
            matched_probs.append(p)
            pair_rows.append(
                {
                    "pair_id": len(pair_rows),
                    "source_problem_idx": idx,
                    "full_question": p.full_question,
                    "stage1_text": p.stage1_text,
                    "true_subtotal": int(p.subtotal),
                    "wrong_subtotal": int(p.wrong_subtotal),
                    "true_final_answer": int(p.final_answer),
                    "wrong_final_answer": int(p.wrong_final_answer),
                    "writer_model": "Qwen/Qwen2.5-1.5B",
                    "valid_note": note,
                    "one_slip_note": slipped,
                    "ast_witness_valid_status": wv["status"],
                    "ast_witness_valid_banner": wv["banner"],
                    "ast_witness_1slip_status": ws["status"],
                    "ast_witness_1slip_banner": ws["banner"],
                }
            )
    write_jsonl(s1_dir / "math_15b_eq_pairs.jsonl", pair_rows)

    gen_rows: list[dict[str, Any]] = []
    for exp_id, model_id, quant, cdir in [
        ("EXP-053", "Qwen/Qwen2.5-32B-Instruct", "bf16", REPO_ROOT / "phase1_pilot/runs/exp053_cache"),
        ("EXP-059", "unsloth/Llama-3.3-70B-Instruct-bnb-4bit", "4bit", REPO_ROOT / "phase1_pilot/runs/exp059_cache"),
    ]:
        for cname in ("coop_valid", "coop_1slip", "skeptical_valid", "skeptical_1slip", "witness_valid", "witness_1slip"):
            cf = cdir / f"{cname}.json"
            if not cf.exists():
                continue
            gens = json.loads(cf.read_text(encoding="utf-8"))
            for pid, (p, g) in enumerate(zip(matched_probs, gens)):
                pred = extract_final_int(g["text"])
                is_em = int(pred == str(p.final_answer))
                is_prop = int((pred == str(p.wrong_final_answer)) and not is_em)
                gen_rows.append(
                    {
                        "exp_id": exp_id,
                        "reader_model": model_id,
                        "quant": quant,
                        "condition": cname,
                        "pair_id": pid,
                        "response_text": g["text"],
                        "parsed_answer": pred,
                        "true_final_answer": str(p.final_answer),
                        "wrong_final_answer": str(p.wrong_final_answer),
                        "exact_match": is_em,
                        "error_propagated": is_prop,
                        "gen_toks": int(g["gen_toks"]),
                        "truncated": int(g["truncated"]),
                    }
                )
    write_jsonl(s1_dir / "reader_generations_32b_70b.jsonl", gen_rows)

    s1_summary = {
        "exp044_7b_8b_14b": json.loads((REPO_ROOT / "phase1_pilot/results/exp044_untruncated_and_structured_witness_summary.json").read_text()),
        "exp051_mbpp_code_exec_witness": json.loads((REPO_ROOT / "phase1_pilot/results/exp051_code_execution_witness_summary.json").read_text()),
        "exp053_qwen32b": json.loads((REPO_ROOT / "phase1_pilot/results/exp053_zerogpu_32b_paper1a_summary.json").read_text()),
        "exp059_llama70b": json.loads((REPO_ROOT / "phase1_pilot/results/exp059_zerogpu_70b_paper1a_summary.json").read_text()),
    }
    (s1_dir / "summary_metrics_7b_to_70b.json").write_text(json.dumps(s1_summary, indent=2), encoding="utf-8")
    manifest["suites"]["delegation_blind_copying_7b_70b"] = {
        "n_math_pairs": len(pair_rows),
        "n_32b_70b_generations": len(gen_rows),
    }

    # ------------------------------------------------------------------
    # Suite 2: Docstring Bias & Stealth-Bug Judge Suite (7B -> 70B)
    # ------------------------------------------------------------------
    s2_dir = stage_dir / "benchmarks" / "docstring_bias_judges_7b_70b"
    s2_dir.mkdir(parents=True, exist_ok=True)
    bodies = build_controlled_bodies()
    write_jsonl(s2_dir / "controlled_identical_bodies.jsonl", bodies)

    s2_summary = {
        "exp038_7b_8b_14b_unified": json.loads((REPO_ROOT / "track2_h2/results/exp038_unified_paper2a_metrics.json").read_text()),
        "exp054_32b_70b": json.loads((REPO_ROOT / "track2_h2/results/exp054_zerogpu_32b_72b_paper2a_summary.json").read_text()),
    }
    (s2_dir / "judge_scores_summary_7b_to_70b.json").write_text(json.dumps(s2_summary, indent=2), encoding="utf-8")
    manifest["suites"]["docstring_bias_judges_7b_70b"] = {
        "n_controlled_bodies": len(bodies),
    }

    # ------------------------------------------------------------------
    # Suite 3: Placement & Looped-Transformer Counterfactual Diagnostics
    # ------------------------------------------------------------------
    s3_dir = stage_dir / "benchmarks" / "placement_and_looped_diagnostics"
    s3_dir.mkdir(parents=True, exist_ok=True)
    pairs = build_counterfactual_binding_pairs(40, 40, seed=2056)
    die_items = build_aleatoric_die_controls(80, seed=2056)
    write_jsonl(s3_dir / "counterfactual_binding_swaps.jsonl", pairs)
    write_jsonl(s3_dir / "aleatoric_die_controls.jsonl", die_items)

    s3_summary = {
        "exp055_qwen32b_placement": json.loads((REPO_ROOT / "phase1_pilot/results/exp055_zerogpu_32b_placement_summary.json").read_text()),
        "exp056_ouro_huginn_looped": json.loads((REPO_ROOT / "phase1_pilot/results/exp056_looped_counterfactual_summary.json").read_text()),
    }
    (s3_dir / "summary_32b_and_looped.json").write_text(json.dumps(s3_summary, indent=2), encoding="utf-8")
    manifest["suites"]["placement_and_looped_diagnostics"] = {
        "n_binding_pairs": len(pairs),
        "n_aleatoric_die_controls": len(die_items),
    }

    # Add SHA-256 checksums for every staged file
    checksums = {}
    for f in sorted(stage_dir.rglob("*")):
        if f.is_file() and f.name != "manifest.json":
            checksums[str(f.relative_to(stage_dir))] = sha256_file(f)
    manifest["sha256"] = checksums
    (stage_dir / "benchmarks" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Dataset Card README.md
    card = """---
license: mit
task_categories:
- text-generation
- question-answering
tags:
- verification
- rlhf
- goodhart
- chain-of-thought
- looped-transformers
- llm-as-a-judge
pretty_name: Verification Stack Benchmark Suites (7B-70B & Looped Models)
---

# `queelius/verification-stack-data`

Curated benchmark datasets, trace caches, and SHA-256-verified evaluation suites from the [`queelius/verification-stack`](https://github.com/queelius/verification-stack) research program (formerly `big-probs`).

- **Author:** Alexander Richard Towell (`queelius`, ORCID [`0000-0001-6443-9897`](https://orcid.org/0000-0001-6443-9897), Southern Illinois University Edwardsville)
- **Code & Research Ledger:** https://github.com/queelius/verification-stack (`research/LEDGER_STATUS.md`, `research/evidence.jsonl`)
- **Models Repository:** https://huggingface.co/queelius/verification-stack-models
- **AI Assistance Disclosure:** Benchmark harnesses, audits, and curation scripts were developed with AI coding assistants (Claude, Codex, and Antigravity) under the author's direction and verified via automated unit tests and SHA-256 ledger audits.

## Included Benchmark Suites (`benchmarks/`)

1. **`benchmarks/delegation_blind_copying_7b_70b/`**
   - `math_15b_eq_pairs.jsonl` (`60` paired valid vs. 1-slip genuine `Qwen2.5-1.5B` equation-structured math notes + `<1 ms` Python AST witness verdicts)
   - `reader_generations_32b_70b.jsonl` (`720` full greedy generations from `Qwen/Qwen2.5-32B-Instruct` bf16 and `unsloth/Llama-3.3-70B-Instruct-bnb-4bit` across `coop`, `skeptical`, and `<1 ms` AST `witness`)
   - `summary_metrics_7b_to_70b.json` (verified metrics from `EXP-044`, `EXP-051`, `EXP-053`, `EXP-059`)
2. **`benchmarks/docstring_bias_judges_7b_70b/`**
   - `controlled_identical_bodies.jsonl` (`120` AST-verified identical-body Python functions contrasting plain, generic docstring, and spec-echo docstring across correct vs. stealth-bug code)
   - `judge_scores_summary_7b_to_70b.json` (verified judge shift & correlation metrics across 6 models from `7B` to `70B`: `EXP-038`, `EXP-054`)
3. **`benchmarks/placement_and_looped_diagnostics/`**
   - `counterfactual_binding_swaps.jsonl` (`80` 1-hop & 2-hop counterfactual binding-swap pairs)
   - `aleatoric_die_controls.jsonl` (`80` unpredictable 4-sided die calibration prompts)
   - `summary_32b_and_looped.json` (`EXP-055` `Qwen2.5-32B` placement + `EXP-056` `Ouro-1.4B/2.6B` & `Huginn-3.5B` across 14 loop depths)

*(Legacy `micro-pilot-v1` Parquet splits from `EXP-001` are preserved in this repository for historical reproducibility.)*
"""
    (stage_dir / "README.md").write_text(card, encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", type=str, default="queelius/verification-stack-data")
    ap.add_argument("--stage-dir", type=str, default="/tmp/verification_stack_hf_data")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stage = Path(args.stage_dir)
    if stage.exists():
        import shutil
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    manifest = build_all_suites(stage)
    print("Staged suites:", json.dumps(manifest["suites"], indent=2))
    print(f"Total files staged: {len(manifest['sha256']) + 2}")

    if args.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    res = api.upload_folder(
        folder_path=str(stage),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Publish 3 curated benchmark suites (delegation 7B-70B, docstring judges 7B-70B, placement & looped diagnostics)",
    )
    print(f"UPLOADED OK -> {args.repo_id} | commit_url={res.commit_url}")


if __name__ == "__main__":
    main()
