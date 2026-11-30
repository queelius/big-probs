"""L0 unit tests for EXP-012: LoopedLlamaLM and ephemeral prepended background context (`thought_position="prepend"`)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from phase1_pilot.config import ModelConfig, RLConfig
from phase1_pilot.data import PilotTokenizer
from phase1_pilot.models import (
    DiscreteThoughtHelper,
    LlamaLM,
    LoopedLlamaLM,
    build_model,
    count_parameters,
    estimate_inference_flops_per_token,
    estimate_parameter_count,
)
from phase1_pilot.rl import SSLRLTrainer


def _tiny_cfg(variant: str = "looped", n_loops: int = 3) -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        n_layers=4,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=64,
        dropout=0.0,
        variant=variant,
        n_loops=n_loops,
    )


def test_looped_param_count_and_flops_scaling() -> None:
    cfg1 = _tiny_cfg("looped", n_loops=1)
    cfg3 = _tiny_cfg("looped", n_loops=3)
    cfg5 = _tiny_cfg("looped", n_loops=5)
    ntp_cfg = _tiny_cfg("ntp")

    model = build_model(cfg3)
    assert isinstance(model, LoopedLlamaLM)
    assert count_parameters(model) == estimate_parameter_count(cfg3)["total"]
    # Parameter count is identical regardless of n_loops, and equals NTP + d^2 (input_inject)
    assert estimate_parameter_count(cfg1)["total"] == estimate_parameter_count(cfg5)["total"]
    assert estimate_parameter_count(cfg3)["total"] - estimate_parameter_count(ntp_cfg)["total"] == cfg3.d_model * cfg3.d_model

    # Inference FLOPs/token scale strictly with n_loops
    f1 = estimate_inference_flops_per_token(cfg1, seq_len=64)
    f3 = estimate_inference_flops_per_token(cfg3, seq_len=64)
    f5 = estimate_inference_flops_per_token(cfg5, seq_len=64)
    assert f1 < f3 < f5


def test_looped_n1_matches_bare_llama_and_dynamic_unrolling_works() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg("looped", n_loops=3)
    model = build_model(cfg)
    assert isinstance(model, LoopedLlamaLM)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    # With zero-init input_inject, n_loops=1 equals bare LlamaLM to numerical precision
    with torch.no_grad():
        out_loop1 = model(x, n_loops=1).logits
        out_base = model.base_lm(x).logits
        out_loop3 = model(x, n_loops=3).logits
        out_loop5 = model(x, n_loops=5).logits
    assert torch.allclose(out_loop1, out_base, atol=1e-5)
    # Unrolling deeper changes representations cleanly with finite logits
    assert torch.isfinite(out_loop3).all() and torch.isfinite(out_loop5).all()
    assert not torch.allclose(out_loop1, out_loop3, atol=1e-4)
    assert not torch.allclose(out_loop3, out_loop5, atol=1e-4)


def test_looped_train_eval_logit_parity_de003() -> None:
    """DE-003 invariant: single-prompt eval path matches batched training path to < 1e-4."""
    import probe_learnability as pl

    torch.manual_seed(11)
    cfg = _tiny_cfg("looped", n_loops=3)
    model = build_model(cfg)
    model.eval()

    prompt_ids = [1, 10, 12, 15, 22, 7]
    full_ids = prompt_ids + [19, 2]
    with torch.no_grad():
        train_logits = model(torch.tensor([full_ids])).logits[0, len(prompt_ids) - 1]
        eval_logits = pl._forward_prompt_last_logits(model, prompt_ids, torch.device("cpu"))
        eval_logits_override = pl._forward_prompt_last_logits(model, prompt_ids, torch.device("cpu"), n_loops=3)
    max_diff = float((train_logits - eval_logits).abs().max().item())
    assert max_diff < 1e-4, f"Looped train/eval logit mismatch: {max_diff}"
    assert float((eval_logits - eval_logits_override).abs().max().item()) < 1e-6


def test_prepend_thought_matches_unpadded_sequence_to_1e4() -> None:
    """Left-padded batched `thought_position='prepend'` matches unpadded `[<think>, z, </think>, prefix, target[:-1]]`."""
    torch.manual_seed(19)
    cfg = _tiny_cfg("ntp")
    model = LlamaLM(cfg)
    model.eval()

    pad_id, start_id, end_id = 0, 3, 4
    helper = DiscreteThoughtHelper(think_start_id=start_id, think_end_id=end_id, pad_id=pad_id)

    # Batch of 2 prefixes with different lengths (left-padded with 2 pads on row 0)
    p0_real = [10, 11, 12, 13]
    p1_real = [20, 21, 22, 23, 24, 25]
    prefix_ids = torch.tensor([[pad_id, pad_id, *p0_real], p1_real], dtype=torch.long)
    prefix_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    thought_ids = torch.tensor(
        [
            [[30, 31, 32], [33, 34, 35]],
            [[40, 41, 42], [43, 44, 45]],
        ],
        dtype=torch.long,
    )  # [B=2, G=2, L=3]
    target_ids = torch.tensor([[50, 51], [52, 53]], dtype=torch.long)  # [B=2, m=2]

    with torch.no_grad():
        cont = helper.evaluate_continuation_logits(
            model,
            prefix_ids=prefix_ids,
            thought_ids=thought_ids,
            target_ids=target_ids,
            prefix_mask=prefix_mask,
            thought_position="prepend",
        )
        assert cont.with_thought.shape == (2, 2, 2, cfg.vocab_size)
        assert cont.without_thought.shape == (2, 2, cfg.vocab_size)

        # Verify every (b, g) slice against an explicit unpadded single-sequence forward pass
        for b, real_p in enumerate((p0_real, p1_real)):
            for g in range(2):
                seq = [start_id, *thought_ids[b, g].tolist(), end_id, *real_p, target_ids[b, 0].item()]
                out = model(torch.tensor([seq], dtype=torch.long)).logits[0]
                start_pos = (len(thought_ids[b, g]) + 2) + len(real_p) - 1
                expected = out[start_pos : start_pos + 2]
                diff = float((cont.with_thought[b, g] - expected).abs().max().item())
                assert diff < 1e-4, f"Prepend mismatch for b={b}, g={g}: max_diff={diff}"

        # Verify prepend actually differs from inline
        cont_inline = helper.evaluate_continuation_logits(
            model,
            prefix_ids=prefix_ids,
            thought_ids=thought_ids,
            target_ids=target_ids,
            prefix_mask=prefix_mask,
            thought_position="inline",
        )
        assert not torch.allclose(cont.with_thought, cont_inline.with_thought, atol=1e-4)


def test_rl_trainer_prepend_step_and_frozen_anchor_de002() -> None:
    """SSLRLTrainer runs cleanly with thought_position='prepend' and keeps ref_model strictly frozen."""
    torch.manual_seed(23)
    tok = PilotTokenizer()
    cfg = _tiny_cfg("ntp")
    cfg.vocab_size = tok.vocab_size
    model = LlamaLM(cfg)
    rl_cfg = RLConfig(
        reward_type="R3_brier",
        filter_type="T0_all",
        interface="I1_discrete",
        thought_position="prepend",
        group_size=2,
        thought_len=3,
        n_ahead=1,
        lr=1e-3,
        lambda_ntp=0.2,
        ref_ema_decay=1.0,
    )
    trainer = SSLRLTrainer(
        model=model,
        rl_cfg=rl_cfg,
        pad_id=tok.pad_id,
        think_start_id=tok.think_start_id,
        think_end_id=tok.think_end_id,
        continuation_sft_weight=0.5,
    )
    ref_before = copy.deepcopy(trainer.ref_model.state_dict())

    batch = {
        "input_ids": torch.tensor([[1, 10, 11, 12, 13, 14, 2], [1, 15, 16, 17, 18, 2, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]], dtype=torch.long),
        "prompt_lens": torch.tensor([5, 4], dtype=torch.long),
    }
    stats = trainer.train_step(batch)
    assert torch.isfinite(torch.tensor(stats["loss_total"]))
    # DE-002 invariant: ref_model weights must be bit-identical after update
    for k, v in trainer.ref_model.state_dict().items():
        assert torch.equal(v, ref_before[k]), f"ref_model mutated on {k}"


def test_rl_config_rejects_invalid_thought_position() -> None:
    with pytest.raises(ValueError, match="thought_position"):
        RLConfig(thought_position="middle")


def test_exp012_thought_placement_smoke(tmp_path: Path) -> None:
    """Fast CPU smoke test of exp012_thought_placement.py end-to-end."""
    import exp012_thought_placement as etp

    out = tmp_path / "t_prepend.json"
    args = etp.parse_args([
        "--thought-position", "prepend",
        "--rl-steps", "2",
        "--batch-size", "4",
        "--group-size", "2",
        "--thought-len", "2",
        "--n-train", "32",
        "--n-eval-candidates", "24",
        "--train-depths", "0",
        "--ood-depths", "1",
        "--output", str(out),
    ])
    report = etp.run_experiment(args)
    assert "zeroshot_inline" in report and "zeroshot_prepend" in report
    assert "post_rl_greedy" in report and "post_rl_sampled" in report
    assert len(report["telemetry_history"]) >= 1
    assert report["model_stats"]["with_thought_flops_per_token"] > report["model_stats"]["base_flops_per_token"]
