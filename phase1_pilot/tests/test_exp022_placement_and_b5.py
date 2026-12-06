"""L0 CPU unit tests for EXP-022 (5 placement interfaces, answer masking, exact FLOPs, benefit gate, aux-no-PG)."""

from __future__ import annotations

import sys
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import numpy as np
import torch
import torch.nn as nn

from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora
from scripts.exp022_placement_boundary_and_fair_b5 import (
    FRESH_CLOZE_ITEMS,
    INLINE_CLOSE_CLEAN,
    assemble_interface_sequence,
    compute_exact_end_to_end_flops_per_query,
    fit_and_eval_benefit_gate,
    mask_final_answer_in_thought,
    rl_step_exp022,
)


class _TinyOut:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _TinyOut:
        h = self.emb(input_ids)
        h = h + torch.tanh(self.q_proj(h))
        return _TinyOut(self.head(h))


def test_five_interfaces_and_clean_inline_delimiter() -> None:
    assert not INLINE_CLOSE_CLEAN.endswith(" "), "Must not have trailing space (double-space bug!)"
    assert len(FRESH_CLOZE_ITEMS) == 50
    p, z, o, c, sep = [1, 2], [9, 8], [10], [11], [12]
    assert assemble_interface_sequence(p, z, mode="direct_no_thought", open_ids=o, close_ids=c, sep_ids=sep) == [1, 2]
    assert assemble_interface_sequence(p, z, mode="repeated_question", open_ids=o, close_ids=c, sep_ids=sep) == [1, 2, 12, 1, 2]
    assert assemble_interface_sequence(p, z, mode="inline_clean", open_ids=o, close_ids=c, sep_ids=sep) == [1, 2, 10, 9, 8, 11]
    assert assemble_interface_sequence(p, z, mode="inline_stem_restored", open_ids=o, close_ids=c, sep_ids=sep) == [1, 2, 10, 9, 8, 11, 12, 1, 2]
    assert assemble_interface_sequence(p, z, mode="prepend_clean", open_ids=o, close_ids=c, sep_ids=sep) == [10, 9, 8, 11, 1, 2]


def test_mask_final_answer_preserves_other_numbers() -> None:
    txt = "First 180 / 10 = 18. So the answer is 18, not 118 or 180."
    masked = mask_final_answer_in_thought(txt, "18")
    assert "180" in masked and "118" in masked
    assert masked.count("[MASK]") == 2
    # Regression test: also mask comma-formatted and .0 variants (Astra Pass 1 catch)
    txt2 = "Total is $1,200 (or 1200.00 and 1200), not 12000 or 11,200."
    masked2 = mask_final_answer_in_thought(txt2, "1200")
    assert "$[MASK]" in masked2 and "1200.00" not in masked2
    assert "12000" in masked2 and "11,200" in masked2
    assert masked2.count("[MASK]") == 3


def test_exact_flops_includes_replay_and_benefit_gate_beats_anti_correlated_entropy() -> None:
    f_direct = compute_exact_end_to_end_flops_per_query(1000, 50.0, 10.0, 96, 10.0, 0.0)
    f_think = compute_exact_end_to_end_flops_per_query(1000, 50.0, 10.0, 96, 10.0, 1.0)
    # Thought path must strictly charge both prompt prefill + thought decode + reassembled context replay!
    assert f_think > 4.0 * f_direct

    # Construct synthetic math where LOW entropy (confidently wrong!) actually benefits from thinking,
    # while high feature #2 (`plen`) predicts thought benefit!
    rng = np.random.default_rng(0)
    n = 100
    ent_v = rng.uniform(0.1, 3.0, size=n)
    plen_v = 1.5 - ent_v + rng.normal(scale=0.1, size=n)
    feat_v = np.stack([ent_v, 1.0 / (1.0 + ent_v), plen_v, np.zeros(n)], axis=1)
    benefit_v = (plen_v > 0.0).astype(np.int64)
    no_v = np.zeros(n, dtype=np.int64)
    with_v = benefit_v.copy()

    ent_t = rng.uniform(0.1, 3.0, size=n)
    plen_t = 1.5 - ent_t + rng.normal(scale=0.1, size=n)
    feat_t = np.stack([ent_t, 1.0 / (1.0 + ent_t), plen_t, np.zeros(n)], axis=1)
    benefit_t = (plen_t > 0.0).astype(np.int64)
    res = fit_and_eval_benefit_gate(feat_v, no_v, with_v, feat_t, np.zeros(n, dtype=np.int64), benefit_t, ent_t)
    assert res["budget_050"]["gate_test_acc"] > res["budget_050"]["ent_test_acc"] + 0.35
    assert res["budget_050"]["gate_minus_rand_pp"] > 15.0


def test_rl_step_exp022_aux_no_pg_has_zero_pg_loss() -> None:
    torch.manual_seed(3)
    m = _TinyLM()
    inject_lora(m, rank=4, alpha=8.0)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    st = rl_step_exp022(
        m, opt, [[1, 2, 3], [2, 3, 4]], [[1, 2], [2, 3]], [[5, 6], [7]],
        reward_type="R2_log", open_ids=[10], close_ids=[11], thought_len=4, group_size=3,
        pad_id=0, device=torch.device("cpu"), pg_weight=0.0, chunk_size=2,
    )
    assert st["loss_pg"] == 0.0
    assert st["loss_cont"] > 0.0
