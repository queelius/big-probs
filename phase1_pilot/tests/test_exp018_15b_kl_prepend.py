"""L0 CPU unit tests for EXP-018 (LoRA zero-ref parity, Schulman K3 KL, and KL-regularized RL step)."""

from __future__ import annotations

import sys
from pathlib import Path

PILOT_DIR = Path(__file__).resolve().parents[1]
if str(PILOT_DIR) not in sys.path:
    sys.path.insert(0, str(PILOT_DIR))

import torch
import torch.nn as nn

from scripts.exp018_gsm8k_15b_kl_prepend import (
    LoRALinear,
    inject_lora,
    lora_disabled,
    reset_all_lora,
    rl_step_with_thought_kl,
    schulman_k3_kl,
)


class _TinyLMOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _TinyHFStyleLM(nn.Module):
    def __init__(self, vocab: int = 32, d: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _TinyLMOutput:
        h = self.emb(input_ids)
        h = h + torch.tanh(self.q_proj(h) + self.v_proj(h))
        return _TinyLMOutput(self.head(h))


def test_lora_injection_exact_zero_init_and_disabled_ref_parity() -> None:
    torch.manual_seed(0)
    m = _TinyHFStyleLM()
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
    logits_before = m(x).logits.detach().clone()

    n_rep = inject_lora(m, rank=4, alpha=8.0)
    assert n_rep == 2
    assert isinstance(m.q_proj, LoRALinear) and isinstance(m.v_proj, LoRALinear)
    # Exact bit-identity at step 0 (B=0)
    assert torch.allclose(m(x).logits, logits_before, atol=1e-6)

    # Mutate lora_b so adapted logits diverge, then verify lora_disabled restores exact base logits
    with torch.no_grad():
        m.q_proj.lora_b.fill_(0.5)
    assert not torch.allclose(m(x).logits, logits_before, atol=1e-4)
    with lora_disabled(m):
        assert torch.allclose(m(x).logits, logits_before, atol=1e-6)
    # After exiting context, adapter is re-enabled; reset restores step-0 identity
    assert not torch.allclose(m(x).logits, logits_before, atol=1e-4)
    reset_all_lora(m)
    assert torch.allclose(m(x).logits, logits_before, atol=1e-6)


def test_schulman_k3_kl_nonnegative_and_zero_at_match() -> None:
    lp = torch.tensor([-1.5, -0.2, -3.0], requires_grad=True)
    kl_same = schulman_k3_kl(lp, lp.detach())
    assert torch.allclose(kl_same, torch.zeros_like(lp), atol=1e-6)

    ref = torch.tensor([-1.0, -0.8, -2.0])
    kl_diff = schulman_k3_kl(lp, ref)
    assert bool((kl_diff > 0.0).all())
    kl_diff.mean().backward()
    assert lp.grad is not None and torch.isfinite(lp.grad).all()


def test_rl_step_with_thought_kl_runs_inline_and_prepend_and_updates_only_lora() -> None:
    torch.manual_seed(7)
    m = _TinyHFStyleLM(vocab=32, d=16)
    inject_lora(m, rank=4, alpha=8.0)
    base_w_before = m.q_proj.base.weight.detach().clone()

    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    tp = [[1, 2, 3, 4], [2, 3, 4, 5]]
    ep = [[1, 2, 6], [2, 3, 6]]
    tgts = [[7, 8], [9]]

    for pos, rew in (("inline", "R2_log"), ("prepend", "R3_brier")):
        stats = rl_step_with_thought_kl(
            m, opt, tp, ep, tgts,
            thought_position=pos, reward_type=rew,
            open_ids=[10], close_ids=[11],
            thought_len=4, group_size=3,
            pad_id=0, device=torch.device("cpu"),
            beta_kl_thought=0.05, chunk_size=2,
        )
        assert stats["loss_kl"] >= 0.0
        assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())

    # Base weights must remain 100% frozen (DE-002), while LoRA weights updated
    assert torch.equal(m.q_proj.base.weight, base_w_before)
    assert float(m.q_proj.lora_b.abs().sum().item()) > 0.0


def test_microbatched_backward_matches_full_batch_parameter_update_exactly() -> None:
    """Verify chunk_size=2 produces identical parameter updates to chunk_size=64 (exact math parity)."""
    import copy

    torch.manual_seed(11)
    m1 = _TinyHFStyleLM(vocab=32, d=16)
    inject_lora(m1, rank=4, alpha=8.0)
    m2 = copy.deepcopy(m1)

    opt1 = torch.optim.SGD([p for p in m1.parameters() if p.requires_grad], lr=0.1)
    opt2 = torch.optim.SGD([p for p in m2.parameters() if p.requires_grad], lr=0.1)
    tp = [[1, 2, 3, 4], [2, 3, 4, 5]]
    ep = [[1, 2, 6], [2, 3, 6]]
    tgts = [[7, 8], [9]]

    torch.manual_seed(99)
    s1 = rl_step_with_thought_kl(
        m1, opt1, tp, ep, tgts,
        thought_position="prepend", reward_type="R2_log",
        open_ids=[10], close_ids=[11], thought_len=4, group_size=4,
        pad_id=0, device=torch.device("cpu"), beta_kl_thought=0.04, chunk_size=2,
    )
    torch.manual_seed(99)
    s2 = rl_step_with_thought_kl(
        m2, opt2, tp, ep, tgts,
        thought_position="prepend", reward_type="R2_log",
        open_ids=[10], close_ids=[11], thought_len=4, group_size=4,
        pad_id=0, device=torch.device("cpu"), beta_kl_thought=0.04, chunk_size=64,
    )
    assert abs(s1["loss_total"] - s2["loss_total"]) < 1e-5
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-5)
