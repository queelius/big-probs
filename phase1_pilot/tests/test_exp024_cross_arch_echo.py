"""L0 unit tests for EXP-024 induction-head echo probe & cross-arch harness."""

from __future__ import annotations

from pathlib import Path
import sys
import torch

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp024_cross_arch_placement_and_echo import measure_echo_diagnostics


class _StubTok:
    def __init__(self) -> None:
        self.m = {"<think>": 10, "<think": 10, " <think>": 12, " <think": 12, "<": 10}
        self.rev = {10: "<think>", 11: "\n", 12: " <think>", 20: "42", 21: "Step"}

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [self.m[s]] if s in self.m else [20]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.rev.get(i, f"tok{i}") for i in ids)


def test_measure_echo_diagnostics_detects_open_tag_and_ignores_bare_newline() -> None:
    tok = _StubTok()
    # 4 examples: 2 predict `<think>` (id=10), 1 predicts bare newline (id=11 -> MUST NOT count!), 1 predicts z0 (id=21)
    logits = torch.full((4, 30), -5.0)
    logits[0, 10] = 8.0
    logits[1, 11] = 8.0
    logits[2, 10] = 8.0
    logits[3, 21] = 8.0
    diag = measure_echo_diagnostics(logits, tok, in_open_ids=[11, 10], thought_first_toks=[21, 21, 21, 21])
    assert diag["top1_open_echo_rate"] == 0.50
    assert diag["top1_thought_z0_echo_rate"] == 0.25
    assert diag["mean_p_open_echo"] > 0.45 and diag["mean_p_open_echo"] < 0.55
    assert diag["top5_predicted_tokens"][0]["count"] == 2
