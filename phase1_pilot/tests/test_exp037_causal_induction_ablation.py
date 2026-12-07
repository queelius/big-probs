"""L0 unit tests for EXP-037 causal induction-head ablation & layer-matched sampling."""

from __future__ import annotations

from collections import Counter
import sys
from types import SimpleNamespace
from pathlib import Path

import torch
import torch.nn as nn

PILOT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp037_causal_induction_head_ablation import (
    ablate_attention_heads,
    sample_layer_matched_random_heads,
)


def test_layer_matched_random_heads_exact_layer_counts_and_disjoint():
    top_heads = [(3, 0), (3, 2), (5, 1), (7, 4), (7, 5), (7, 6)]
    rand_heads = sample_layer_matched_random_heads(top_heads, n_heads_per_layer=12, seed=42, exclude_top=True)
    assert Counter(l for l, _ in rand_heads) == Counter(l for l, _ in top_heads)
    assert set(rand_heads).isdisjoint(set(top_heads))


def test_ablate_attention_heads_zeros_only_targeted_head_slices_and_restores():
    class TinyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(16, 16, bias=False)
            nn.init.eye_(self.self_attn.o_proj.weight)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_attention_heads=4, hidden_size=16, head_dim=4)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyLayer(), TinyLayer()])

    m = TinyModel()
    x = torch.ones(1, 3, 16)
    with ablate_attention_heads(m, [(0, 1), (1, 3)]):
        y0 = m.model.layers[0].self_attn.o_proj(x)
        y1 = m.model.layers[1].self_attn.o_proj(x)
    assert torch.allclose(y0[..., 4:8], torch.zeros(1, 3, 4))
    assert torch.allclose(y0[..., 0:4], torch.ones(1, 3, 4))
    assert torch.allclose(y1[..., 12:16], torch.zeros(1, 3, 4))
    assert torch.allclose(y1[..., 0:12], torch.ones(1, 3, 12))
    # Hook cleanly removed after context exit
    y0_after = m.model.layers[0].self_attn.o_proj(x)
    assert torch.allclose(y0_after, torch.ones(1, 3, 16))
