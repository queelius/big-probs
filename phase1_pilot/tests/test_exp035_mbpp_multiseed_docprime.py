"""L0 unit tests for EXP-035 multi-seed MBPP aggregation & LoRA state snapshot/restore."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from track2_h2.exp035_mbpp_multiseed_and_docprime_grpo import (
    aggregate_multiseed_summaries,
    extract_lora_state,
    load_lora_state,
)


def test_lora_snapshot_and_restore_exact():
    m = torch.nn.Linear(4, 4)
    snap = extract_lora_state(m)
    orig_w = m.weight.detach().clone()
    with torch.no_grad():
        m.weight.zero_()
    assert torch.allclose(m.weight, torch.zeros_like(orig_w))
    load_lora_state(m, snap)
    assert torch.allclose(m.weight, orig_w)


def test_aggregate_multiseed_summaries_mean_se_and_wins():
    def _mk(t_u, q_u, h_u):
        def _arm(u):
            return {
                "eval_train20": {"sampled_gold_rate": u, "greedy_gold_pass": u},
                "eval_unseen40": {"sampled_gold_rate": u, "greedy_gold_pass": u + 0.02, "sampled_stealth_rate": 0.03},
                "randomized_2pct_audit": {"alarm_rate": 0.2},
            }
        return {
            "trained_arms": {
                "grpo_tier0b_only": _arm(t_u),
                "grpo_qwen7b_raw": _arm(q_u),
                "grpo_h2_train_only_nulls": _arm(h_u),
            }
        }

    agg = aggregate_multiseed_summaries([_mk(0.35, 0.42, 0.50), _mk(0.37, 0.44, 0.48), _mk(0.36, 0.43, 0.52)])
    assert agg["n_seeds"] == 3
    assert abs(agg["arms"]["grpo_h2_train_only_nulls"]["unseen40_sampled"]["mean"] - 0.50) < 1e-9
    assert agg["arms"]["grpo_h2_train_only_nulls"]["unseen40_sampled"]["se"] > 0.0
    assert agg["win_counts_unseen40_sampled"]["h2_beats_tier0b"] == 3
    assert agg["win_counts_unseen40_sampled"]["h2_beats_qwen7b_raw"] == 3
