"""Eval inputs follow the model's device, and `--device` reaches the trainer.

The dev machine has no GPU, so a stub model keeps its parameter on PyTorch's `meta`
device and records where each input arrives. A helper that leaves inputs on the CPU
fails here, as it would on CUDA.
"""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from phase1_pilot.data.tokenizer import PilotTokenizer

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


mqar = _load("trainer_check_mqar")
probe = _load("probe_learnability")


class _DeviceRecorder(torch.nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.empty(1, device="meta"))
        self.vocab, self.seen = vocab, []

    def forward(self, input_ids, attention_mask=None):
        self.seen.append(input_ids.device.type)
        if attention_mask is not None:
            self.seen.append(attention_mask.device.type)
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, self.vocab))


def test_mqar_answer_accuracy_moves_inputs_to_the_model_device():
    x, y = mqar.generate_mqar(8, seed=1)
    model = _DeviceRecorder(int(x.max()) + 1)
    mqar.answer_accuracy(model, x, y)
    assert model.seen and set(model.seen) == {"meta"}


def test_pointer_eval_helpers_move_inputs_to_the_model_device():
    tok = PilotTokenizer()
    bindings = probe.pointer_binding_rows(4, (0,), seed=3)
    rows = probe.multiquery_rows(bindings, 3, tok, 3)
    samples = probe._single_query(bindings, tok)
    for call in (
        lambda m: probe.multiquery_accuracy(m, rows, pad_id=tok.pad_id),
        lambda m: probe.key_swap_probe(m, tok, 0, bindings=bindings),
        lambda m: probe.score_cell(m, samples),
    ):
        model = _DeviceRecorder(tok.vocab_size)
        call(model)
        assert model.seen and set(model.seen) == {"meta"}


@pytest.mark.parametrize("script", ["mqar", "probe"])
def test_device_flag_defaults_to_cpu_and_reaches_the_trainer(script, tmp_path, monkeypatch):
    mod = {"mqar": mqar, "probe": probe}[script]
    assert mod.parse_args(["--output", "x.json"]).device == "cpu"
    seen = {}

    def fake_train(model, train_loader, val_loader, cfg, **kw):
        seen["device"] = cfg.device
        raise SystemExit(0)

    monkeypatch.setattr(mod, "train_supervised", fake_train)
    if script == "probe":
        monkeypatch.setattr(probe, "N_TRAIN", 64)
        argv = ["--tasks", "pointer", "--train-depths", "0", "--ood-depths", "1", "--answer-only", "--steps", "1"]
    else:
        argv = ["--steps", "1", "--n-train", "64", "--n-test", "32"]
    with pytest.raises(SystemExit):
        mod.main([*argv, "--threads", "1", "--device", "cpu", "--output", str(tmp_path / "r.json")])
    assert seen["device"] == "cpu"
    with pytest.raises(SystemExit):
        mod.parse_args(["--device", "tpu", "--output", "x.json"])


def test_model_device_is_the_parameter_device_and_cpu_without_parameters():
    from phase1_pilot.train import model_device
    assert model_device(_DeviceRecorder(4)).type == "meta"
    assert model_device(torch.nn.Identity()).type == "cpu"
