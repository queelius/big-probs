"""L0 CPU unit tests for EXP-020 (OOD transfer generators, B5 SFT step, representation drift, adaptive FLOPs Pareto)."""

from __future__ import annotations

import sys
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import torch
import torch.nn as nn

from scripts.exp018_gsm8k_15b_kl_prepend import inject_lora
from scripts.exp020_h1_transfer_and_pareto import (
    compute_adaptive_pareto_curve,
    compute_representation_and_weight_drift,
    generate_ood_transfer_suites,
    sft_step_gold_cot,
)


class _TinyOut:
    def __init__(self, logits: torch.Tensor, hidden: torch.Tensor) -> None:
        self.logits = logits
        self.hidden_states = (hidden,)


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
        output_hidden_states: bool = False,
    ) -> _TinyOut:
        h = self.emb(input_ids)
        h = h + torch.tanh(self.q_proj(h))
        return _TinyOut(self.head(h), h)


def test_ood_transfer_suites_deterministic_and_valid() -> None:
    ptr1, ar1 = generate_ood_transfer_suites(seed=9020)
    ptr2, ar2 = generate_ood_transfer_suites(seed=9020)
    assert len(ptr1) == 120 and len(ar1) == 100
    assert ptr1 == ptr2 and ar1 == ar2
    for it in ptr1 + ar1:
        assert it.answer_str.isdigit()
        assert "The final numeric answer is " in it.prompt


def test_sft_step_and_representation_drift_metrics() -> None:
    torch.manual_seed(0)
    m = _TinyLM()
    inject_lora(m, rank=4, alpha=8.0)
    # At step 0 (B=0), drift must be identically 0.0
    d0 = compute_representation_and_weight_drift(m, [[1, 2, 3], [4, 5]], pad_id=0, device=torch.device("cpu"))
    assert d0["lora_rel_frob_drift"] == 0.0
    assert abs(d0["cloze_hidden_cosine_drift"]) < 1e-6
    assert abs(d0["cloze_nexttok_kl_from_base"]) < 1e-6

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-2)
    loss = sft_step_gold_cot(m, opt, [[1, 2, 3, 4, 5], [2, 3, 4, 6]], [2, 2], pad_id=0, device=torch.device("cpu"))
    assert loss > 0.0 and torch.isfinite(torch.tensor(loss))

    d1 = compute_representation_and_weight_drift(m, [[1, 2, 3], [4, 5]], pad_id=0, device=torch.device("cpu"))
    assert d1["lora_rel_frob_drift"] > 0.0
    assert d1["cloze_nexttok_kl_from_base"] >= 0.0


def test_adaptive_entropy_pareto_beats_b2_below_1x_flops() -> None:
    # Hard GSM8K items have high entropy (3.0) and benefit from thinking (0 -> 1);
    # Easy Cloze items have low entropy (0.1) and already get 1 without thinking.
    curve = compute_adaptive_pareto_curve(
        gsm_entropies=[3.0] * 10,
        gsm_no_hits=[0] * 10,
        gsm_with_hits=[1] * 10,
        cloze_entropies=[0.1] * 10,
        cloze_no_hits=[1] * 10,
        cloze_with_hits=[1] * 10,
        param_ratio_vs_b2=0.5,
        thought_len=96,
        avg_prompt_len=80.0,
    )
    # At frac_060 (all 10 hard items think, 2 easy items think), GSM8K acc jumps to 1.0
    # and 80/20 stream FLOPs ratio stays < 0.70x of 3B dense!
    assert curve["frac_000"]["gsm8k_acc"] == 0.0
    assert curve["frac_060"]["gsm8k_acc"] == 1.0
    assert curve["frac_060"]["flops_ratio_vs_b2_80_20"] < 0.75
    assert curve["frac_100"]["flops_ratio_vs_b2_raw_mix"] > curve["frac_040"]["flops_ratio_vs_b2_raw_mix"]
