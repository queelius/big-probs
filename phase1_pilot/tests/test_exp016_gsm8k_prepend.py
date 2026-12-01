"""L0 unit tests for EXP-016 (`exp016_gsm8k_prepend_vs_rlp.py`) multi-token parity & RL invariants."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import exp016_gsm8k_prepend_vs_rlp as e16  # noqa: E402
from phase1_pilot.config import ModelConfig  # noqa: E402
from phase1_pilot.models import LlamaLM  # noqa: E402


class _TinyHF(nn.Module):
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


def _tiny_model(vocab_size: int = 64) -> _TinyHF:
    torch.manual_seed(29)
    return _TinyHF(
        LlamaLM(
            ModelConfig(
                vocab_size=vocab_size,
                n_layers=2,
                d_model=32,
                n_heads=4,
                n_kv_heads=2,
                d_ff=64,
                max_seq_len=128,
                dropout=0.0,
            )
        )
    )


def test_gsm8k_answer_parsers() -> None:
    assert e16.parse_gsm8k_gold_answer("Step 1... #### 1,250") == "1250"
    assert e16.parse_gsm8k_gold_answer("So total is #### $42.0") == "42"
    assert e16.parse_gsm8k_gold_answer("#### -17") == "-17"
    assert e16.extract_leading_number(" 72.\nNext") == "72"
    assert e16.extract_leading_number("$1,040 dollars") == "1040"
    assert e16.extract_leading_number("no number here") is None


def test_multitoken_continuation_logits_exact_parity_de003() -> None:
    """Variable-length batched multi-token continuation logits match unpadded single passes to <1e-4."""
    model = _tiny_model()
    model.eval()
    ctx_seqs = [[10, 11, 12], [20, 21, 22, 23, 24, 25]]
    tgt_seqs = [[30, 31], [40, 41, 42, 43]]
    with torch.no_grad():
        logits, tgts, mask = e16.evaluate_multitoken_continuation_logits(
            model, ctx_seqs, tgt_seqs, pad_id=0, device=torch.device("cpu"), chunk_size=2
        )
        assert logits.shape == (2, 4, 64)
        assert mask[0].tolist() == [True, True, False, False]
        assert mask[1].tolist() == [True, True, True, True]

        for b, (c, t) in enumerate(zip(ctx_seqs, tgt_seqs)):
            full = c + t[:-1]
            out = model(torch.tensor([full])).logits[0]
            expected = out[len(c) - 1 : len(c) - 1 + len(t)]
            diff = float((logits[b, : len(t)] - expected).abs().max().item())
            assert diff < 1e-4, f"Multi-token mismatch on row {b}: {diff}"


def test_rl_step_multitoken_2x2_and_frozen_anchor_de002() -> None:
    """All 4 arms ({inline, prepend} x {R2_log, R3_brier}) run cleanly and freeze ref_model."""
    model = _tiny_model()
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_before = copy.deepcopy(ref_model.state_dict())

    prefixes = [[10, 11, 12, 13], [20, 21, 22, 23, 24]]
    targets = [[30, 31], [40, 41, 42]]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for pos in ("inline", "prepend"):
        for rew in ("R2_log", "R3_brier"):
            stats = e16.rl_step_multitoken(
                model, ref_model, opt, prefixes, targets,
                thought_position=pos, reward_type=rew,
                gen_suffix_ids=[5], open_ids=[3], close_ids=[4],
                thought_len=4, group_size=2, pad_id=0,
                device=torch.device("cpu"), chunk_size=2,
            )
            assert torch.isfinite(torch.tensor(stats["loss_total"]))

    for k, v in ref_model.state_dict().items():
        assert torch.equal(v, ref_before[k]), f"ref_model mutated on {k}"
