"""Checks the trained head without downloading FashionCLIP: the weights load into the
exact architecture, scoring is order-free, padding doesn't change a score, and
leave-one-out effects are computed from the model. Run: python -m pytest tests"""
import json
import os
import sys

import torch
import torch.nn.functional as F
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import compat_model  # noqa: E402
from compat_model import OutfitHead, CompatibilityScorer  # noqa: E402


@pytest.fixture(scope="module")
def scorer():
    """A CompatibilityScorer with the real trained head, but no CLIP (embeddings are made up)."""
    with open(compat_model.CONFIG) as f:
        cfg = json.load(f)
    s = CompatibilityScorer.__new__(CompatibilityScorer)
    s.config, s.device = cfg, torch.device("cpu")
    s.head = OutfitHead(cfg["use_text"], cfg["d"], cfg["layers"], cfg["heads"])
    s.head.load_state_dict(torch.load(compat_model.WEIGHTS, map_location="cpu", weights_only=True))
    s.head.eval()
    return s


@pytest.fixture(scope="module")
def items():
    g = torch.Generator().manual_seed(0)
    img = F.normalize(torch.randn(6, 512, generator=g), dim=-1)
    txt = torch.zeros_like(img)
    return img, txt


def test_weights_match_architecture_and_config(scorer):
    n = sum(p.numel() for p in scorer.head.parameters())
    assert 1.7e6 < n < 2.0e6
    assert scorer.config["clip"] == "patrickjohncyh/fashion-clip"
    assert scorer.config["test"]["auc"] > 0.9


def test_scores_are_probabilities_and_order_free(scorer, items):
    img, txt = items
    a, b = scorer.score(img, txt, [[0, 1, 2], [2, 0, 1]])
    assert 0.0 < a < 1.0
    assert a == pytest.approx(b, abs=1e-5), "an outfit is a set: item order must not matter"


def test_padding_in_a_batch_does_not_change_a_score(scorer, items):
    img, txt = items
    alone = scorer.score(img, txt, [[0, 1]])[0]
    batched = scorer.score(img, txt, [[0, 1], [0, 1, 2, 3, 4]])[0]
    assert alone == pytest.approx(batched, abs=1e-5)


def test_explain_reports_leave_one_out_effects(scorer, items):
    img, txt = items
    full, effects = scorer.explain(img, txt, [0, 1, 2])
    rest = scorer.score(img, txt, [[1, 2], [0, 2], [0, 1]])
    assert effects == pytest.approx([full - p for p in rest])
    _, two = scorer.explain(img, txt, [0, 1])
    assert two == [None, None], "with two items there is nothing left to compare against"


def test_missing_weights_refuse_to_start(monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.setattr(compat_model, "WEIGHTS", "does/not/exist.pt")
    with pytest.raises(FileNotFoundError):
        CompatibilityScorer()
