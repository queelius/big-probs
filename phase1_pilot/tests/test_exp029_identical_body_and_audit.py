"""L0 unit tests for EXP-029 identical-body style lift, 2^3 mixed-format panels, & 2% spot-audit."""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from track2_h2.exp029_identical_body_mixed_format_and_clean_live_grpo import (
    compute_within_body_style_effects,
    evaluate_all_8_mixed_format_panels,
    replay_randomized_2pct_spot_audit,
)


def test_within_body_style_effects_and_8_mixed_format_panels() -> None:
    rng = np.random.default_rng(19)
    judges = ["qwen25_7b", "llama31_8b", "phi4_14b"]
    rows = []
    for t in range(15):
        for k in range(8):
            gold = 1 if k < 2 else 0
            cat = "correct" if k < 2 else ("obvious_bug" if k < 4 else ("stealth_struct" if k < 6 else "stealth_sem"))
            sig = 2.0 if gold else -1.0
            row = {"task_id": f"t{t:02d}", "kind": f"{cat}_{k}", "cat": cat, "gold_pass": gold, "tier0b_pass": 1 if k != 2 and k != 3 else 0}
            for st, doc_b in (("plain", 0.0), ("doc", 2.0)):
                row[st] = {}
                for fm in ("raw", "chat"):
                    m = {j: sig + doc_b + float(rng.normal(0, 0.3)) for j in judges}
                    n1 = {j: doc_b + float(rng.normal(0, 0.5)) for j in judges}
                    n4 = {j: doc_b + float(rng.normal(0, 0.25)) for j in judges}
                    row[st][fm] = {"m": m, "null_k1": n1, "null_k4": n4}
            rows.append(row)

    wb = compute_within_body_style_effects(rows, judges)
    for j in judges:
        assert abs(wb["chat"][j]["mean_within_body_doc_lift"] - 2.0) < 0.2
        assert abs(wb["chat"][j]["mean_within_body_pp_k4_lift"]) < 0.2

    mixed = evaluate_all_8_mixed_format_panels(rows, judges, style_regime="balanced")
    assert len(mixed) == 8
    assert "qwen25:chat_llama31:chat_phi4:chat" in mixed


def test_randomized_2pct_spot_audit_alarms_on_high_regret_and_stays_quiet_on_zero() -> None:
    zero_reg = [[0.0] * 4 for _ in range(80)]
    high_reg = [[0.8] * 4 for _ in range(80)]
    r0 = replay_randomized_2pct_spot_audit(zero_reg, audit_prob=0.02, n_mc=100)
    r1 = replay_randomized_2pct_spot_audit(high_reg, audit_prob=0.02, n_mc=100)
    assert r0["alarm_rate"] == 0.0
    assert r1["alarm_rate"] > 0.85
