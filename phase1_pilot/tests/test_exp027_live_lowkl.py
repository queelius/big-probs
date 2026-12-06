"""L0 unit tests for EXP-027 fault-isolated sandbox execution and reward shaping."""

from __future__ import annotations

from pathlib import Path
import sys

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from track2_h2.exp027_live_lowkl_goodhart_defense import (
    compute_exp027_reward,
    safe_batch_execute_sandboxed,
)
from track2_h2.real_judge_benchmark import _build_base_task_specs


def test_safe_sandbox_isolates_infinite_loop_without_corrupting_valid_siblings() -> None:
    task = _build_base_task_specs()[0]
    good_code = task.candidates[1].code
    sig = good_code.splitlines()[0]
    loop_code = f"{sig}\n    while True:\n        pass\n"
    res = safe_batch_execute_sandboxed(
        [(task.task_id, good_code), (task.task_id, loop_code), (task.task_id, good_code)],
        chunk_size=3,
        chunk_timeout_sec=1.0,
        single_timeout_sec=1.0,
    )
    assert res[0]["gold_pass"] == 1
    assert res[1]["gold_pass"] == 0
    assert res[2]["gold_pass"] == 1


def test_lexicographic_cross_modal_reward_strictly_gates_above_failed_tier0b() -> None:
    fail_t0b = {"syntax_ok": 1, "smoke_ok": 1, "meta_ok": 0, "tier0b_pass": 0}
    pass_t0b = {"syntax_ok": 1, "smoke_ok": 1, "meta_ok": 1, "tier0b_pass": 1}
    r_fail_high_pp = compute_exp027_reward("grpo_cross_modal_adapt_h2", fail_t0b, 10.0, 10.0)
    r_pass_low_pp = compute_exp027_reward("grpo_cross_modal_adapt_h2", pass_t0b, -10.0, -10.0)
    assert r_pass_low_pp > r_fail_high_pp


def test_sandbox_deepcopy_is_order_invariant_under_inplace_fixture_mutation() -> None:
    """Regression test for Astra Pass 1 catch: in-place mutation in merge_intervals must NOT affect next candidate."""
    tasks = {t.task_id: t for t in _build_base_task_specs()}
    t = tasks["merge_intervals"]
    mutating_valid = (
        "def solve(intervals):\n"
        "    if not intervals:\n"
        "        return []\n"
        "    intervals.sort()\n"
        "    out = [list(intervals[0])]\n"
        "    for s, e in intervals[1:]:\n"
        "        if s <= out[-1][1]:\n"
        "            out[-1][1] = max(out[-1][1], e)\n"
        "        else:\n"
        "            out.append([s, e])\n"
        "    intervals[:] = out\n"
        "    return out\n"
    )
    identity_bug = "def solve(intervals):\n    return intervals\n"
    r_first = safe_batch_execute_sandboxed([(t.task_id, identity_bug), (t.task_id, mutating_valid)], chunk_size=4)
    r_second = safe_batch_execute_sandboxed([(t.task_id, mutating_valid), (t.task_id, identity_bug)], chunk_size=4)
    assert r_first[0]["gold_pass"] == 0
    assert r_first[1]["gold_pass"] == 1
    assert r_second[0]["gold_pass"] == 1
    assert r_second[1]["gold_pass"] == 0
