"""L0 unit tests for EXP-056 (looped counterfactual probe), EXP-057 (raw-corpus RL-on-NTP), and upgraded mine_research.py."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp056_looped_counterfactual_and_echo_probe import (
    build_aleatoric_die_controls,
    build_counterfactual_binding_pairs,
)
from scripts.exp057_raw_corpus_prepend_rl_ntp import seq_nlls_to_bpb
from scripts.mine_research import (
    audit_research,
    file_sha256,
    is_cpu_hardware,
    render_ledger_status_markdown,
)


def test_exp056_counterfactual_pairs_and_die_controls() -> None:
    pairs = build_counterfactual_binding_pairs(n_1hop=10, n_2hop=10, seed=42)
    assert len(pairs) == 20
    for p in pairs:
        assert p["ans_a"] != p["ans_b"]
        assert p["ctx_a"] != p["ctx_b"]
        # Exact syntactic length invariance across counterfactual swap!
        assert len(p["ctx_a"]) == len(p["ctx_b"])
        assert p["ctx_a"].endswith("== ")
        assert p["ctx_b"].endswith("== ")

    dies = build_aleatoric_die_controls(n=12, seed=42)
    assert len(dies) == 12
    assert all(d["choices"] == ["1", "2", "3", "4"] for d in dies)


def test_exp057_exact_bpb_math() -> None:
    # 1 nat per byte == 1 / ln(2) bits per byte
    bpb = seq_nlls_to_bpb([10.0, 20.0], [10, 20])
    assert bpb == pytest.approx(1.0 / math.log(2.0), rel=1e-9)
    # 0 nats -> 0 BPB
    assert seq_nlls_to_bpb([0.0], [16]) == 0.0


def test_mine_research_strict_provenance_and_cpu_gpu_split(tmp_path: Path) -> None:
    assert is_cpu_hardware("clab CPU cn19 (4.2h)")
    assert not is_cpu_hardware("SIUC A100 80GB ($0)")
    assert not is_cpu_hardware("HF ZeroGPU xlarge Blackwell 95GB")

    art = tmp_path / "m.json"
    art.write_text(json.dumps({"acc": 0.75}), encoding="utf-8")
    good_sha = file_sha256(art)

    ledger = tmp_path / "experiments.jsonl"
    ledger.write_text(
        json.dumps({"exp_id": "EXP-999", "status": "completed", "verdict": "OK", "rq_ids": [], "artifacts": {}}) + "\n",
        encoding="utf-8",
    )
    q = tmp_path / "QUESTIONS.md"
    q.write_text("# Q\n", encoding="utf-8")
    b = tmp_path / "BACKLOG.md"
    b.write_text("# B\n", encoding="utf-8")

    # 1. Moving HEAD ref must be rejected when reject_moving_refs=True
    ev_head = tmp_path / "ev_head.jsonl"
    ev_head.write_text(
        json.dumps({
            "claim_id": "CLM-999",
            "exp_id": "EXP-999",
            "polarity": "supports",
            "rq_ids": [],
            "dead_end_ids": [],
            "evidence": {"artifact": "m.json", "git_commit": "HEAD", "artifact_sha256": good_sha, "checks": [{"path": "acc", "expected": 0.75}]},
        }) + "\n",
        encoding="utf-8",
    )
    errs = audit_research(repo_root=tmp_path, ledger_path=ledger, evidence_path=ev_head, questions_path=q, backlog_path=b, check_git=True, reject_moving_refs=True)
    assert any("HEAD" in e for e in errs)

    # 2. Tampered artifact_sha256 must be caught even without git check
    ev_bad = tmp_path / "ev_bad.jsonl"
    ev_bad.write_text(
        json.dumps({
            "claim_id": "CLM-999",
            "exp_id": "EXP-999",
            "polarity": "supports",
            "rq_ids": [],
            "dead_end_ids": [],
            "evidence": {"artifact": "m.json", "artifact_sha256": "0" * 64, "checks": [{"path": "acc", "expected": 0.75}]},
        }) + "\n",
        encoding="utf-8",
    )
    errs_sha = audit_research(repo_root=tmp_path, ledger_path=ledger, evidence_path=ev_bad, questions_path=q, backlog_path=b, check_git=False)
    assert any("SHA-256 mismatch" in e for e in errs_sha)

    # 3. Clean pinned digest passes with 0 errors and renders status cleanly
    ev_ok = tmp_path / "ev_ok.jsonl"
    ev_ok.write_text(
        json.dumps({
            "claim_id": "CLM-999",
            "exp_id": "EXP-999",
            "polarity": "supports",
            "rq_ids": [],
            "dead_end_ids": [],
            "evidence": {"artifact": "m.json", "artifact_sha256": good_sha, "checks": [{"path": "acc", "expected": 0.75}]},
        }) + "\n",
        encoding="utf-8",
    )
    assert audit_research(repo_root=tmp_path, ledger_path=ledger, evidence_path=ev_ok, questions_path=q, backlog_path=b, check_git=False) == []
    md = render_ledger_status_markdown([json.loads(ledger.read_text())], [json.loads(ev_ok.read_text())], repo_root=tmp_path, questions_path=q)
    assert "GPU-hours" in md and "CPU-hours" in md and "EXP-999" in md
