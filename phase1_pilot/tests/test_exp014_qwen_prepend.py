"""L0 unit tests for EXP-014 (`exp014_qwen_prepend_rl.py`) on CPU using a tiny LlamaLM adapter."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp014_qwen_prepend_rl as e14  # noqa: E402
from phase1_pilot.config import ModelConfig  # noqa: E402
from phase1_pilot.models import LlamaLM  # noqa: E402


class _HFAdapter(nn.Module):
    """Wraps our tiny `LlamaLM` with HuggingFace `CausalLM` forward signature for fast CPU L0 tests."""

    def __init__(self, lm: LlamaLM) -> None:
        super().__init__()
        self.lm = lm

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        return self.lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )


def _tiny_hf_model(vocab_size: int = 64) -> _HFAdapter:
    torch.manual_seed(17)
    cfg = ModelConfig(
        vocab_size=vocab_size,
        n_layers=2,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=128,
        dropout=0.0,
    )
    return _HFAdapter(LlamaLM(cfg))


def test_task_generators_are_deterministic_and_valid() -> None:
    p1 = e14.build_pointer_examples(10, depth=2, seed=99, split="eval_id")
    p2 = e14.build_pointer_examples(10, depth=2, seed=99, split="eval_id")
    assert p1 == p2
    assert all(ex.target_str in "0123456789" and len(ex.target_str) == 1 for ex in p1)

    a1 = e14.build_arith_2step_examples(10, seed=99, split="eval_id")
    assert all(ex.target_str in "0123456789" and len(ex.target_str) == 1 for ex in a1)
    assert len(e14.build_cloze_examples()) == 50


def test_prepend_and_inline_left_pad_logit_parity_de003() -> None:
    """Batched left-padded `forward_last_logits_hf` matches unpadded single-sequence forward to < 1e-4."""
    model = _tiny_hf_model()
    model.eval()
    pad_id = 0
    open_ids, close_ids = [3], [4]
    p0 = [10, 11, 12]
    p1 = [20, 21, 22, 23, 24, 25]
    t0, t1 = [30, 31], [40, 41]

    for pos in ("inline", "prepend"):
        s0 = e14.assemble_continuation_sequence(p0, t0, open_ids, close_ids, pos)
        s1 = e14.assemble_continuation_sequence(p1, t1, open_ids, close_ids, pos)
        with torch.no_grad():
            batched = e14.forward_last_logits_hf(model, [s0, s1], pad_id, torch.device("cpu"))
            u0 = model(torch.tensor([s0])).logits[0, -1]
            u1 = model(torch.tensor([s1])).logits[0, -1]
        assert float((batched[0] - u0).abs().max().item()) < 1e-4
        assert float((batched[1] - u1).abs().max().item()) < 1e-4


def test_rl_step_hf_recompute_parity_and_frozen_anchor_de002() -> None:
    """RL step runs cleanly for both inline and prepend, keeps ref_model frozen, and matches rollout logprobs."""
    model = _tiny_hf_model()
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_before = copy.deepcopy(ref_model.state_dict())

    prefixes = [[10, 11, 12, 13], [20, 21, 22, 23, 24, 25]]
    targets = [15, 27]
    framing = {
        "gen_suffix": [5],
        "inline_open": [3],
        "inline_close": [4],
        "prepend_open": [3],
        "prepend_close": [4],
    }

    # Check rollout-vs-recompute logprob parity (< 1e-4)
    model.eval()
    t_ids, old_lps = e14.sample_thoughts_hf(
        model, prefixes, framing["gen_suffix"], thought_len=4, group_size=2,
        pad_id=0, device=torch.device("cpu"), temperature=0.8, greedy=False,
    )
    with torch.no_grad():
        recomp_lps = e14.recompute_thought_logprobs_hf(
            model, prefixes, framing["gen_suffix"], t_ids, pad_id=0,
            device=torch.device("cpu"), temperature=0.8,
        )
    assert float((old_lps - recomp_lps).abs().max().item()) < 1e-4

    # Check live RL update for both inline and prepend
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for pos in ("inline", "prepend"):
        stats = e14.rl_step_hf(
            model, ref_model, opt, prefixes, targets,
            thought_position=pos, framing_ids=framing, thought_len=4,
            group_size=2, pad_id=0, device=torch.device("cpu"),
        )
        assert torch.isfinite(torch.tensor(stats["loss_total"]))

    # DE-002: ref_model must remain bit-identical
    for k, v in ref_model.state_dict().items():
        assert torch.equal(v, ref_before[k]), f"ref_model mutated on {k}"
