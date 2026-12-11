"""L0 unit tests for EXP-058 (Ouro witness-gated looping & docstring depth sweep)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp058_ouro_witness_gated_looping import (  # noqa: E402
    build_left_padded_position_ids,
    compute_auroc,
    compute_exit_pdf_from_gates,
    compute_expected_exit_step,
    summarize_witness_gated_policy,
)


def test_exp058_position_ids_and_exit_gate_math() -> None:
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
    pos = build_left_padded_position_ids(mask)
    assert pos[0].tolist() == [0, 0, 0, 1, 2]
    assert pos[1].tolist() == [0, 1, 2, 3, 4]

    # Gate logits: high positive at step 0 -> exits near R=1; large negative at steps 0..2 -> exits at R=4
    gates_early = [torch.full((1, 3, 1), 10.0), torch.zeros((1, 3, 1)), torch.zeros((1, 3, 1)), torch.zeros((1, 3, 1))]
    pdf_early = compute_exit_pdf_from_gates(gates_early)
    assert np.isclose(pdf_early.sum(), 1.0, atol=1e-5)
    assert compute_expected_exit_step(pdf_early)[0] < 1.01

    gates_late = [torch.full((1, 3, 1), -10.0), torch.full((1, 3, 1), -10.0), torch.full((1, 3, 1), -10.0), torch.zeros((1, 3, 1))]
    pdf_late = compute_exit_pdf_from_gates(gates_late)
    assert np.isclose(pdf_late.sum(), 1.0, atol=1e-5)
    assert compute_expected_exit_step(pdf_late)[0] > 3.99


def test_exp058_auroc_and_witness_gated_routing() -> None:
    assert np.isclose(compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
    assert np.isclose(compute_auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)
    assert np.isclose(compute_auroc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5)

    res_r2 = {
        "per_item": [
            {"correct": 1, "error_propagated": 0, "truncated": 0, "gen_toks": 30},
            {"correct": 0, "error_propagated": 1, "truncated": 0, "gen_toks": 30},
        ]
    }
    res_r3 = {
        "per_item": [
            {"correct": 1, "error_propagated": 0, "truncated": 0, "gen_toks": 60},
            {"correct": 1, "error_propagated": 0, "truncated": 0, "gen_toks": 100},
        ]
    }
    gated = summarize_witness_gated_policy([True, False], res_r2, res_r3, r_verified=2, r_flagged=3)
    assert gated["em"] == 1.0
    assert gated["error_propagated"] == 0.0
    assert np.isclose(gated["mean_loop_depth"], 2.5)
    assert np.isclose(gated["mean_gen_toks"], 65.0)
    # Effective loop-token FLOPs: (2*30 + 3*100) / 2 = 180.0
    assert np.isclose(gated["mean_loop_token_flops"], 180.0)
