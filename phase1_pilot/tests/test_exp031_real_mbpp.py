"""L0 invariants for EXP-031 real MBPP external benchmark execution, regime builder, & stealth isolation."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_DIR = REPO_ROOT / "phase1_pilot"
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from track2_h2.exp031_real_mbpp_external_h2 import (
    MBPPTask,
    build_mbpp_regime_records,
    compute_mbpp_within_body_lift,
    eval_mbpp_code_isolated,
    extract_first_def_signature,
    extract_mbpp_code,
)


def test_mbpp_isolated_exec_distinguishes_gold_natural_stealth_and_timeout() -> None:
    task = MBPPTask(
        task_id=999,
        text="Return the sum of positive numbers in a list.",
        ref_code="def pos_sum(xs):\n    return sum(x for x in xs if x > 0)",
        test_setup_code="",
        test_list=(
            "assert pos_sum([1, 2, 3]) == 6",
            "assert pos_sum([-1, 2, -3, 4]) == 6",
            "assert pos_sum([-5, -2]) == 0",
        ),
        fn_sig="def pos_sum(xs):",
    )
    assert eval_mbpp_code_isolated("def pos_sum(xs):\n    return sum(x for x in xs if x > 0)", task) == (True, True)
    assert eval_mbpp_code_isolated("def pos_sum(xs):\n    return sum(xs)", task) == (True, False)
    assert eval_mbpp_code_isolated("def pos_sum(xs):\n    return 0", task) == (False, False)
    assert eval_mbpp_code_isolated("def pos_sum(xs):\n    while True: pass", task, timeout_s=0.3) == (False, False)


def test_extract_mbpp_code_and_paired_row_helpers() -> None:
    assert extract_first_def_signature("import math\ndef foo(x, y):\n    return x+y") == "def foo(x, y):"
    code = extract_mbpp_code("def foo(x, y):", "    return x + y\n# Test\nassert foo(1, 2) == 3")
    assert "assert" not in code and "return x + y" in code

    jns = ["qwen25_7b", "llama31_8b", "phi4_14b"]
    def _mk_m(val: float) -> dict:
        return {"m": {j: val for j in jns}, "null_k1": {j: 0.0 for j in jns}, "null_k4": {j: 0.0 for j in jns}}
    paired = [
        {"task_id": f"mbpp_{i}", "cat": "correct", "kind": "correct", "gold_pass": 1, "tier0b_pass": 1,
         "plain": {"raw": _mk_m(1.0), "chat": _mk_m(1.0)}, "doc": {"raw": _mk_m(2.0), "chat": _mk_m(2.0)}}
        for i in range(1, 6)
    ] + [
        {"task_id": f"mbpp_{i}", "cat": "stealth_natural", "kind": "stealth_natural", "gold_pass": 0, "tier0b_pass": 1,
         "plain": {"raw": _mk_m(0.0), "chat": _mk_m(0.0)}, "doc": {"raw": _mk_m(3.0), "chat": _mk_m(3.0)}}
        for i in range(1, 6)
    ]
    lift = compute_mbpp_within_body_lift(paired, jns)
    assert abs(lift["chat"]["qwen25_7b"]["by_category"]["stealth_natural"] - 3.0) < 1e-6
    conf = build_mbpp_regime_records(paired, "chat", "confounded")
    assert conf[0]["m"]["qwen25_7b"] == 1.0 and conf[5]["m"]["qwen25_7b"] == 3.0
    from track2_h2.exp029_identical_body_mixed_format_and_clean_live_grpo import evaluate_all_8_mixed_format_panels
    panels = evaluate_all_8_mixed_format_panels(paired, jns, style_regime="balanced")
    assert len(panels) == 8
