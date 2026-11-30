"""Tests for scripts/probe_learnability.py: the pointer-chain task and answer-only labels."""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from phase1_pilot.data import PilotTokenizer
from phase1_pilot.data.generators import tokenize_sample

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "probe_learnability.py"
_spec = importlib.util.spec_from_file_location("probe_learnability", _SCRIPT)
probe = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = probe  # dataclasses resolve their module through sys.modules
assert _spec.loader is not None
_spec.loader.exec_module(probe)


def _resolve(prompt: str) -> tuple[str, int]:
    """Follow the query through the bindings; return (answer, hops taken)."""
    body = prompt.removeprefix("Ptr: ").removesuffix("<ans>")
    eqs, query = body.rsplit("; Query: ", 1)
    binding = dict(e.split("=") for e in eqs.split("; "))
    node, hops = query, 0
    while not binding[node].isdigit():
        node, hops = binding[node], hops + 1
    return binding[node], hops


@pytest.mark.parametrize("depth", [0, 1, 2, 4, 8])
def test_pointer_target_is_reached_by_exactly_depth_hops(depth):
    for s in probe.generate_pointer_chains(50, (depth,), seed=3, pool_size=32):
        answer, hops = _resolve(s.prompt)
        assert answer == s.target
        assert hops == depth and s.depth == depth


def test_pointer_prompt_has_three_chains_with_distinct_literals():
    for s in probe.generate_pointer_chains(50, (3,), seed=5):
        literals = re.findall(r"=(\d+)", s.prompt)
        assert len(literals) == probe.POINTER_CHAINS
        assert len(set(literals)) == probe.POINTER_CHAINS
        names = re.findall(r"(v\d+)=", s.prompt)
        assert len(names) == len(set(names)) == probe.POINTER_CHAINS * 4


def test_default_pool_names_are_single_pilot_tokens():
    tok = PilotTokenizer()
    for s in probe.generate_pointer_chains(200, (0, 1, 2, 4), seed=11):
        for name in re.findall(r"v\d+", s.prompt):
            assert len(tok.encode(name, add_bos=False, add_eos=False)) == 1, name


def test_pool_too_small_for_depth_is_rejected():
    with pytest.raises(ValueError, match="needs 18 names"):
        probe.generate_pointer_chains(1, (5,), seed=0, pool_size=16)


def test_pointer_generator_is_deterministic_and_cycles_depths():
    a = probe.generate_pointer_chains(6, (1, 2, 3), seed=9)
    b = probe.generate_pointer_chains(6, (1, 2, 3), seed=9)
    assert [s.prompt for s in a] == [s.prompt for s in b]
    assert [s.depth for s in a] == [1, 2, 3, 1, 2, 3]


def test_answer_only_collate_supervises_only_target_tokens():
    tok = PilotTokenizer()
    samples = [tokenize_sample(s, tok, 192) for s in probe.generate_pointer_chains(3, (1, 2, 3), seed=1)]
    batch = probe.answer_only_collate(samples, pad_id=tok.pad_id)
    for i, s in enumerate(samples):
        row = batch["labels"][i]
        kept = (row != -100).nonzero().flatten().tolist()
        assert kept == list(range(s.prompt_len, len(s.input_ids)))
        # The target and the `<eos>` that `tokenize_sample` appends after it.
        assert row[kept].tolist() == s.target_ids + [tok.eos_id]


class _PromptRuleModel(torch.nn.Module):
    """Decodes the prompt and puts all last-position mass on the literal `rule(prompt)` names."""

    def __init__(self, rule):
        super().__init__()
        self.rule, self.tok = rule, PilotTokenizer()

    def forward(self, input_ids):
        prompt = self.tok.decode(input_ids[0].tolist(), skip_special_tokens=False)
        prompt = prompt.removeprefix("<bos>")
        logits = torch.full((1, input_ids.shape[1], self.tok.vocab_size), -1e4)
        logits[0, -1, self.tok.encode(self.rule(prompt))[0]] = 0.0
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("depth", [0, 2])
def test_key_swap_probe_separates_lookup_from_copying_a_listed_value(depth):
    tok = PilotTokenizer()
    oracle = probe.key_swap_probe(_PromptRuleModel(lambda p: _resolve(p)[0]), tok, depth, n=40, seed=1)
    assert oracle["acc"] == 1.0 and oracle["frac_all_keys_right"] == 1.0
    assert oracle["frac_prediction_changes_with_key"] == 1.0
    assert oracle["mean_candidate_mass"] == pytest.approx(1.0)

    copier = probe.key_swap_probe(_PromptRuleModel(lambda p: re.findall(r"=(\d+)", p)[0]), tok, depth, n=40, seed=1)
    assert copier["frac_prediction_changes_with_key"] == 0.0
    assert copier["mean_candidate_mass"] == pytest.approx(1.0)
    assert 0.2 < copier["acc"] < 0.5
    assert copier["frac_all_keys_right"] == 0.0


@pytest.mark.parametrize("depths,pool,digest", [
    ((0, 1), 16, "fc0fae1f1964e830aa615e737685c83601376df564cb9394daa49565915f8275"),
    ((1, 2, 3, 4), 32, "b2209fc54189ccff7563d8820e8d6eca17e44100215b62c1448f9c364c724639"),
])
def test_pointer_chains_match_exp006(depths, pool, digest):
    """Pins the first 200 train rows of two `EXP-006` pointer probes (seed 42)."""
    rows = probe.generate_pointer_chains(200, depths, seed=42, pool_size=pool)
    text = "\n".join(f"{s.prompt}|{s.target}" for s in rows)
    assert hashlib.sha256(text.encode()).hexdigest() == digest


def test_overlapping_depths_are_rejected():
    with pytest.raises(SystemExit):
        probe.parse_args(["--train-depths", "1,2", "--ood-depths", "2,3", "--output", "x.json"])


# --- Multi-query pointer rows (BL-12 step 2) ---------------------------------------------


def _segments(row, tok):
    """The decoded text before each answer position, and the decoded answer token."""
    return [
        (tok.decode(row.input_ids[1:p], skip_special_tokens=False), tok.decode([row.input_ids[p]]))
        for p in row.answer_positions
    ]


@pytest.mark.parametrize("labelled", [1, 3])
def test_multiquery_row_queries_every_head_once_and_labels_its_answer(labelled):
    tok = PilotTokenizer()
    rows = probe.generate_pointer_multiquery(60, (0, 1), seed=2, tok=tok, labelled_queries=labelled)
    for row in rows:
        assert len(row.answer_positions) == probe.POINTER_CHAINS
        assert len(row.labelled_positions) == labelled
        assert set(row.labelled_positions) <= set(row.answer_positions)
        assert row.input_ids[0] == tok.bos_id and row.input_ids[-1] == tok.eos_id
        segments = _segments(row, tok)
        # The first segment is exactly the single-query prompt for the first queried head.
        assert segments[0][0] == probe._pointer_prompt(row.eqs, row.queries[0])
        for (prefix, answer), query in zip(segments, row.queries):
            assert prefix.endswith(f"Query: {query}<ans>")
            assert answer == _resolve(probe._pointer_prompt(row.eqs, query))[0]
        assert len(set(row.queries)) == probe.POINTER_CHAINS


def test_multiquery_label_count_does_not_change_inputs():
    tok = PilotTokenizer()
    one = probe.generate_pointer_multiquery(40, (0,), seed=7, tok=tok, labelled_queries=1)
    three = probe.generate_pointer_multiquery(40, (0,), seed=7, tok=tok, labelled_queries=3)
    assert [r.input_ids for r in one] == [r.input_ids for r in three]
    assert len({r.labelled_positions[0] - r.answer_positions[0] for r in one}) > 1  # not always query 1


def test_multiquery_collate_supervises_labelled_answers_and_eos_only():
    tok = PilotTokenizer()
    rows = probe.generate_pointer_multiquery(4, (0, 1), seed=3, tok=tok, labelled_queries=1)
    batch = probe.multiquery_collate(rows, pad_id=tok.pad_id)
    for i, row in enumerate(rows):
        kept = (batch["labels"][i] != -100).nonzero().flatten().tolist()
        assert kept == sorted(row.labelled_positions + [len(row.input_ids) - 1])
        assert batch["labels"][i, kept].tolist() == [row.input_ids[p] for p in kept]
        assert int(batch["attention_mask"][i].sum()) == len(row.input_ids)


def test_binding_signature_ignores_equation_order():
    assert probe.binding_signature(["v1=3", "v2=5"]) == probe.binding_signature(["v2=5", "v1=3"])
    assert probe.binding_signature(["v1=3", "v2=5"]) != probe.binding_signature(["v1=3", "v2=6"])


def test_binding_holdout_drops_every_eval_row_whose_bindings_were_trained_on():
    train = probe.pointer_binding_rows(400, (0,), seed=1)
    reused = probe.pointer_binding_rows(5, (0,), seed=1)  # the first train rows again
    fresh = probe.pointer_binding_rows(200, (0,), seed=2)
    kept = probe.binding_holdout(train, reused + fresh)
    seen = {probe.binding_signature(r.eqs) for r in train}
    assert all(probe.binding_signature(r.eqs) not in seen for r in kept)
    assert not any(r in kept for r in reused) and len(kept) > 150


def test_binding_rows_drive_the_single_query_samples():
    rows = probe.pointer_binding_rows(20, (0, 1), seed=42)
    samples = probe.generate_pointer_chains(20, (0, 1), seed=42)
    assert [probe._pointer_prompt(r.eqs, r.heads[0]) for r in rows] == [s.prompt for s in samples]
    assert [str(r.literals[0]) for r in rows] == [s.target for s in samples]


def test_multiquery_accuracy_scores_each_query_position():
    tok = PilotTokenizer()
    rows = probe.generate_pointer_multiquery(30, (0,), seed=4, tok=tok, labelled_queries=3)

    class Oracle(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None):
            logits = torch.full((*input_ids.shape, tok.vocab_size), -1e4)
            for b, row in enumerate(input_ids.tolist()):
                for t in range(len(row) - 1):
                    logits[b, t, row[t + 1]] = 0.0
            return SimpleNamespace(logits=logits)

    acc = probe.multiquery_accuracy(Oracle(), rows, pad_id=tok.pad_id)
    assert acc == {"q1": 1.0, "q2": 1.0, "q3": 1.0, "all": 1.0}


@pytest.mark.parametrize("bad,message", [
    (["--queries-per-row", "3", "--holdout", "prompt"], "needs --holdout bindings"),
    (["--queries-per-row", "3", "--labelled-queries", "4", "--holdout", "bindings"], "--labelled-queries"),
    (["--queries-per-row", "1", "--labelled-queries", "2"], "--labelled-queries"),
])
def test_multiquery_flags_are_validated(bad, message, capsys):
    with pytest.raises(SystemExit):
        probe.parse_args(["--tasks", "pointer", *bad, "--output", "x.json"])
    err = capsys.readouterr().err
    assert message in err and "unrecognized" not in err


def test_labelled_queries_default_to_every_query():
    args = probe.parse_args(["--tasks", "pointer", "--queries-per-row", "3", "--holdout", "bindings", "--output", "x.json"])
    assert args.labelled_queries == 3


def test_multiquery_probe_runs_end_to_end_on_a_binding_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "N_TRAIN", 64)
    report = probe.main([
        "--tasks", "pointer", "--train-depths", "0", "--ood-depths", "1", "--answer-only",
        "--queries-per-row", "3", "--labelled-queries", "1", "--holdout", "bindings", "--eval-seed", "9001",
        "--steps", "2", "--threads", "1", "--output", str(tmp_path / "r.json"),
    ])
    assert set(report["multiquery"]) == {"eval_id|d0", "eval_ood|d1"}
    assert set(report["multiquery"]["eval_id|d0"]) == {"n", "q1", "q2", "q3", "all"}
    assert report["key_swap"] and report["cells"]
    assert report["holdout"]["dropped"] >= 0 and report["holdout"]["kept"] == sum(c["n"] for c in report["cells"].values())


def test_key_swap_probe_can_run_on_given_held_out_bindings():
    tok = PilotTokenizer()
    held_out = probe.pointer_binding_rows(30, (0,), seed=9001)
    oracle = probe.key_swap_probe(_PromptRuleModel(lambda p: _resolve(p)[0]), tok, 0, bindings=held_out)
    assert oracle["n_prompts"] == 30 and oracle["frac_all_keys_right"] == 1.0
    with pytest.raises(ValueError, match="depth"):
        probe.key_swap_probe(_PromptRuleModel(lambda p: _resolve(p)[0]), tok, 1, bindings=held_out)


def test_binding_holdout_run_key_swaps_only_held_out_bindings(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "N_TRAIN", 64)
    used: list = []
    real = probe.key_swap_probe
    monkeypatch.setattr(probe, "key_swap_probe", lambda *a, **kw: used.append(kw.get("bindings")) or real(*a, **kw))
    probe.main(["--tasks", "pointer", "--train-depths", "0", "--ood-depths", "1", "--answer-only",
                "--holdout", "bindings", "--eval-seed", "9001", "--steps", "1", "--threads", "1",
                "--output", str(tmp_path / "r.json")])
    train = {probe.binding_signature(r.eqs) for r in probe.pointer_binding_rows(64, (0,), probe.SEED)}
    assert used and all(b is not None for b in used)
    assert all(probe.binding_signature(r.eqs) not in train for b in used for r in b)


def test_non_finite_pointer_train_loss_aborts_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "N_TRAIN", 64)

    def fake_train(model, train_loader, val_loader, cfg, *, pad_id, step_callback):
        step_callback(1, {"train_loss": float("inf")})

    monkeypatch.setattr(probe, "train_supervised", fake_train)
    with pytest.raises(FloatingPointError, match="step 1"):
        probe.main(["--tasks", "pointer", "--train-depths", "0", "--ood-depths", "1", "--answer-only",
                    "--steps", "2", "--threads", "1", "--output", str(tmp_path / "r.json")])


# --- Format contrasts (BL-12 step 3 / EXP-009) --------------------------------------------


def test_token_level_equals_matches_string_encoding_for_all_keys_and_values():
    tok = PilotTokenizer()
    for i in range(16):
        for j in range(19):
            eqs = [f"v{i}={j}", f"v{(i + 1) % 16}={(j + 1) % 19}", f"v{(i + 2) % 16}={(j + 2) % 19}"]
            assert probe._encode_pointer_prompt(eqs, f"v{i}", tok, "equals", "key_ans") == tok.encode(
                probe._pointer_prompt(eqs, f"v{i}")
            )


def test_adjacent_avoids_token_merge_collisions_and_preserves_length():
    tok = PilotTokenizer()
    eqs = ["v1=0", "v1=5", "v2=17"]  # string concat `v10` would collide with token `v10`
    eq_ids = probe._encode_pointer_prompt(eqs, "v1", tok, "equals", "key_ans")
    adj_ids = probe._encode_pointer_prompt(eqs, "v1", tok, "adjacent", "key_ans")
    assert len(eq_ids) == len(adj_ids)
    eq_tok = tok.encode("=")[0]
    v1_tok, zero_tok, v10_tok = tok.encode("v1")[0], tok.encode("0")[0], tok.encode("v10")[0]
    assert v10_tok not in adj_ids
    # In `equals`, `v1`, `=`, `0` appear at offsets 0, +1, +2; in `adjacent`, `v1`, `0`, `=`.
    pos_eq = eq_ids.index(v1_tok)
    pos_adj = adj_ids.index(v1_tok)
    assert pos_eq == pos_adj
    assert eq_ids[pos_eq : pos_eq + 3] == [v1_tok, eq_tok, zero_tok]
    assert adj_ids[pos_adj : pos_adj + 3] == [v1_tok, zero_tok, eq_tok]


def test_ans_key_query_format_swaps_only_query_and_ans_tokens():
    tok = PilotTokenizer()
    eqs = ["v0=7", "v11=17", "v3=8"]
    ka = probe._encode_pointer_prompt(eqs, "v3", tok, "equals", "key_ans")
    ak = probe._encode_pointer_prompt(eqs, "v3", tok, "equals", "ans_key")
    assert len(ka) == len(ak)
    assert ka[:-2] == ak[:-2]
    assert ka[-2:] == [tok.encode("v3")[0], tok.ans_id]
    assert ak[-2:] == [tok.ans_id, tok.encode("v3")[0]]


def test_masked_answer_history_hides_gold_answers_in_inputs_but_keeps_gold_labels():
    tok = PilotTokenizer()
    bindings = probe.pointer_binding_rows(20, (0,), seed=5)
    gold = probe.multiquery_rows(bindings, 5, tok, 3, answer_history="gold")
    masked = probe.multiquery_rows(bindings, 5, tok, 3, answer_history="masked")
    for g, m in zip(gold, masked):
        assert len(g.input_ids) == len(m.input_ids)
        assert g.answer_positions == m.answer_positions
        assert g.labelled_positions == m.labelled_positions
        assert g.answer_ids == m.answer_ids
        for pos, ans_id in zip(m.answer_positions, m.answer_ids):
            assert g.input_ids[pos] == ans_id
            assert m.input_ids[pos] == tok.sep_id
            assert m.input_ids[pos] != ans_id
    batch = probe.multiquery_collate(masked, pad_id=tok.pad_id)
    for i, m in enumerate(masked):
        kept = (batch["labels"][i] != -100).nonzero().flatten().tolist()
        assert kept == sorted(m.labelled_positions + [len(m.input_ids) - 1])
        assert batch["labels"][i, m.labelled_positions].tolist() == m.answer_ids
        assert int(batch["labels"][i, len(m.input_ids) - 1]) == tok.eos_id

    class SepPredictor(torch.nn.Module):
        def forward(self, input_ids, attention_mask=None):
            logits = torch.full((*input_ids.shape, tok.vocab_size), -1e4)
            logits[:, :, tok.sep_id] = 0.0
            return SimpleNamespace(logits=logits)

    assert probe.multiquery_accuracy(SepPredictor(), masked, pad_id=tok.pad_id)["all"] == 0.0


@pytest.mark.parametrize("kv_format", ["equals", "adjacent"])
@pytest.mark.parametrize("query_format", ["key_ans", "ans_key"])
@pytest.mark.parametrize("answer_history", ["gold", "masked"])
def test_first_segment_of_multiquery_matches_single_query_across_all_formats(kv_format, query_format, answer_history):
    tok = PilotTokenizer()
    bindings = probe.pointer_binding_rows(15, (0, 1), seed=13)
    rows = probe.multiquery_rows(
        bindings, 13, tok, 3, kv_format=kv_format, query_format=query_format, answer_history=answer_history,
    )
    for row in rows:
        expected = [tok.bos_id] + probe._encode_pointer_prompt(row.eqs, row.queries[0], tok, kv_format, query_format)
        assert row.input_ids[: row.answer_positions[0]] == expected


def test_format_and_lr_flags_validated_and_forwarded(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        probe.parse_args(["--tasks", "pointer", "--kv-format", "adjacent", "--holdout", "prompt", "--output", "x.json"])
    with pytest.raises(SystemExit):
        probe.parse_args(["--tasks", "pointer", "--answer-history", "masked", "--queries-per-row", "1",
                          "--holdout", "bindings", "--output", "x.json"])

    monkeypatch.setattr(probe, "N_TRAIN", 64)
    report = probe.main([
        "--tasks", "pointer", "--train-depths", "0", "--ood-depths", "1", "--answer-only",
        "--queries-per-row", "3", "--kv-format", "adjacent", "--query-format", "ans_key",
        "--answer-history", "masked", "--holdout", "bindings", "--eval-seed", "9002",
        "--lr", "0.001", "--steps", "2", "--threads", "1", "--output", str(tmp_path / "r.json"),
    ])
    assert report["config"]["lr"] == pytest.approx(1e-3)
    assert report["config"]["kv_format"] == "adjacent"
    assert report["config"]["query_format"] == "ans_key"
    assert report["config"]["answer_history"] == "masked"
    for key, cell in report["cells"].items():
        bits = report["cell_hits"][key]
        assert len(bits) == cell["n"]
        assert bits.count("1") / len(bits) == pytest.approx(cell["acc"])


def test_seed_flag_and_multihop_ans_key_encoding(tmp_path, monkeypatch):
    tok = PilotTokenizer()
    for d in (0, 1, 2, 3):
        rows = probe.pointer_binding_rows(10, (d,), seed=137, pool_size=16)
        mq = probe.multiquery_rows(rows, 137, tok, 3, kv_format="equals", query_format="ans_key", answer_history="masked")
        sq = probe._single_query(rows, tok, kv_format="equals", query_format="ans_key")
        for r, s in zip(mq, sq):
            assert len(r.input_ids) <= probe.MAX_SEQ_LEN
            assert r.input_ids[0] == tok.bos_id and r.input_ids[-1] == tok.eos_id
            assert s.input_ids[s.prompt_len - 2] == tok.ans_id
            assert s.input_ids[s.prompt_len - 1] == tok.encode(rows[0].heads[0])[0] or s.prompt_len > 2
            assert r.input_ids[: r.answer_positions[0]] == [tok.bos_id] + probe._encode_pointer_prompt(
                r.eqs, r.queries[0], tok, "equals", "ans_key"
            )

    monkeypatch.setattr(probe, "N_TRAIN", 64)
    report = probe.main([
        "--tasks", "pointer", "--train-depths", "0,1,2", "--ood-depths", "3",
        "--queries-per-row", "1", "--query-format", "ans_key", "--holdout", "bindings",
        "--eval-seed", "9003", "--seed", "137", "--lr", "0.001", "--steps", "2", "--threads", "1",
        "--output", str(tmp_path / "r.json"),
    ])
    assert report["config"]["seed"] == 137
    assert report["config"]["answer_only"] is False
    assert set(report["cells"]) == {
        "eval_id|pointer_chain|d0", "eval_id|pointer_chain|d1",
        "eval_id|pointer_chain|d2", "eval_ood|pointer_chain|d3",
    }


@pytest.mark.parametrize("variant", ["ntp", "pause", "continuous_latent"])
def test_probe_eval_logits_match_training_forward_parity_under_1e4(variant):
    """DE-003 invariant: `_forward_prompt_last_logits` matches training forward at `prompt_len - 1`."""
    from phase1_pilot.config import ModelConfig
    from phase1_pilot.models import build_model

    torch.manual_seed(7)
    tok = PilotTokenizer()
    model = build_model(
        ModelConfig.preset("micro-small", vocab_size=tok.vocab_size, max_seq_len=probe.MAX_SEQ_LEN,
                           variant=variant, n_pause_tokens=4, n_latent_steps=4),
        pause_token_id=tok.pause_id,
    )
    model.eval()
    rows = probe.pointer_binding_rows(5, (0, 1), seed=19)
    samples = probe._single_query(rows, tok, kv_format="equals", query_format="ans_key")
    with torch.no_grad():
        for s in samples:
            full = torch.tensor([s.input_ids], dtype=torch.long)
            if variant == "ntp":
                train_logits = model(full).logits[0, s.prompt_len - 1].float()
            else:
                train_logits = model(full, prompt_lens=[s.prompt_len]).logits[0, s.prompt_len - 1].float()
            eval_logits = probe._forward_prompt_last_logits(model, s.input_ids[: s.prompt_len], torch.device("cpu"))
            max_diff = float((train_logits - eval_logits).abs().max())
            assert max_diff < 1e-4, f"{variant} train/eval logit skew: {max_diff}"


def test_init_checkpoint_transfers_ntp_backbone_strictly_into_wrappers_and_end_to_end(tmp_path, monkeypatch):
    from phase1_pilot.config import ModelConfig
    from phase1_pilot.models import build_model

    monkeypatch.setattr(probe, "N_TRAIN", 64)
    b1_out = tmp_path / "b1.json"
    probe.main([
        "--tasks", "pointer", "--train-depths", "0", "--ood-depths", "1",
        "--queries-per-row", "1", "--query-format", "ans_key", "--holdout", "bindings",
        "--eval-seed", "9004", "--lr", "0.001", "--steps", "2", "--threads", "1",
        "--output", str(b1_out),
    ])
    ckpt = str(b1_out) + ".d/checkpoint.pt"
    b1_state = torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"]

    tok = PilotTokenizer()
    for variant in ("pause", "continuous_latent"):
        w = build_model(
            ModelConfig.preset("micro-small", vocab_size=tok.vocab_size, max_seq_len=probe.MAX_SEQ_LEN, variant=variant),
            pause_token_id=tok.pause_id,
        )
        probe._load_init_checkpoint(w, ckpt)
        for k, v in b1_state.items():
            assert torch.equal(w.base_lm.state_dict()[k], v)

    # End-to-end warm-start run of pause variant on d=0,1
    b3_out = tmp_path / "b3.json"
    rep = probe.main([
        "--tasks", "pointer", "--variant", "pause", "--train-depths", "0,1", "--ood-depths", "2",
        "--queries-per-row", "1", "--query-format", "ans_key", "--holdout", "bindings",
        "--eval-seed", "9004", "--init-checkpoint", ckpt, "--lr", "0.001", "--steps", "2",
        "--threads", "1", "--output", str(b3_out),
    ])
    assert rep["config"]["variant"] == "pause" and rep["multiquery"] == {}
    assert set(rep["cells"]) == {"eval_id|pointer_chain|d0", "eval_id|pointer_chain|d1", "eval_ood|pointer_chain|d2"}
