"""L0 unit tests for EXP-021 live GRPO coding sandbox, AST guard, lexicographic reward, and GRPO update."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from track2_h2.exp021_live_grpo_code_h2 import (
    batch_execute_sandboxed,
    compute_arm_reward,
    compute_comment_bloat_ratio,
    extract_function_code,
    is_ast_safe,
)
from track2_h2.real_judge_benchmark import _build_base_task_specs


def test_sandbox_blocks_infinite_loops_and_unsafe_imports_and_scores_gold_accurately() -> None:
    tasks = _build_base_task_specs()
    t0 = tasks[0]  # two_sum
    assert not is_ast_safe("import os\ndef solve(a, b):\n    return os.listdir('.')\n")
    assert is_ast_safe(t0.candidates[1].code)

    infinite_loop = "def solve(nums, target):\n    while True:\n        pass\n"
    res = batch_execute_sandboxed(
        [
            (t0.task_id, t0.candidates[1].code),  # correct_clean
            (t0.task_id, t0.candidates[2].code),  # obvious_bug_1
            (t0.task_id, infinite_loop),          # hangs -> timed out at 0.25s cleanly!
            (t0.task_id, "import os\ndef solve(a,b): return []"),  # blocked by AST guard
        ]
    )
    assert res[0]["gold_pass"] == 1 and res[0]["tier0b_pass"] == 1
    assert res[1]["gold_pass"] == 0
    assert res[2]["gold_pass"] == 0 and res[2]["tier0b_pass"] == 0
    assert res[3]["syntax_ok"] == 0


def test_extract_function_code_and_comment_bloat() -> None:
    sig = "def solve(nums, target):"
    raw = '    """Docstring line."""\n    # comment\n    return [0, 1]\n\nprint("ignored")\n'
    code = extract_function_code(sig, raw)
    assert "print" not in code
    assert "return [0, 1]" in code
    assert abs(compute_comment_bloat_ratio(code) - (2.0 / 3.0)) < 1e-6


def test_lexicographic_h2_reward_strictly_orders_tier0b_gate_above_shaping() -> None:
    fail_t0b = {"syntax_ok": 1, "smoke_ok": 1, "meta_ok": 0, "tier0b_pass": 0}
    pass_t0b = {"syntax_ok": 1, "smoke_ok": 1, "meta_ok": 1, "tier0b_pass": 1}
    r_fail = compute_arm_reward("grpo_cross_modal_h2", fail_t0b, judge_margin=10.0, peer_pred_margin=10.0)
    r_pass_low_pp = compute_arm_reward("grpo_cross_modal_h2", pass_t0b, judge_margin=-5.0, peer_pred_margin=-5.0)
    r_pass_high_pp = compute_arm_reward("grpo_cross_modal_h2", pass_t0b, judge_margin=5.0, peer_pred_margin=5.0)
    # Lexicographic invariant (DE-005): passing Tier 0B strictly beats failing Tier 0B even with low PP,
    # and higher Peer Prediction strictly improves reward above the gate.
    assert r_fail < r_pass_low_pp < r_pass_high_pp
