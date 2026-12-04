"""The served (ONNX) model must match the trained PyTorch head and behave like it."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
ort = pytest.importorskip("onnxruntime")
from onnx_scorer import OnnxScorer, preprocess  # noqa: E402
from PIL import Image  # noqa: E402


@pytest.fixture(scope="module")
def scorer():
    return OnnxScorer()


def unit(rng, n):
    x = rng.standard_normal((n, 512)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_head_matches_pytorch_photo_only(scorer):
    torch = pytest.importorskip("torch")
    from compat_model import OutfitHead

    cfg = scorer.config
    head = OutfitHead(cfg["use_text"], cfg["d"], cfg["layers"], cfg["heads"])
    head.load_state_dict(torch.load(os.path.join(ROOT, "weights", "outfit_head.pt"), map_location="cpu", weights_only=True))
    head.eval()
    img = unit(np.random.default_rng(1), 7)
    outfits = [[0, 1], [2, 3, 4], [0, 1, 2, 3, 4, 5, 6]]
    got = scorer.logits(img, outfits)
    for o, z in zip(outfits, got):
        t = torch.from_numpy(img[o])[None]
        with torch.no_grad():
            ref = head(t, torch.zeros_like(t), torch.zeros(1, len(o), dtype=torch.bool)).item()
        assert z == pytest.approx(ref, abs=1e-4)


def test_calibration_keeps_the_ranking(scorer):
    img = unit(np.random.default_rng(3), 8)
    outfits = [[0, 1, 2], [3, 4], [5, 6, 7], [1, 3, 5, 7]]
    z = scorer.logits(img, outfits)
    p = scorer.score(img, None, outfits)
    assert np.argsort(z).tolist() == np.argsort(p).tolist()
    assert all(0 < x < 1 for x in p)


def test_any_outfit_size_and_order(scorer):
    img = unit(np.random.default_rng(2), 6)
    a, b, c = scorer.score(img, None, [[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [0, 1]])
    assert a == pytest.approx(b, abs=1e-5)
    assert 0 < c < 1


def test_vision_embeddings_are_unit_length(scorer):
    ims = [Image.new("RGB", (300, 400), (200, 30, 30)), Image.new("RGB", (500, 200), (20, 20, 160))]
    img, _ = scorer.embed_items(ims)
    assert img.shape == (2, 512)
    assert np.allclose(np.linalg.norm(img, axis=1), 1, atol=1e-4)


def test_preprocess_matches_clip_layout():
    x = preprocess(Image.new("RGB", (640, 480), (255, 255, 255)))
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    # white normalised with CLIP's mean/std
    assert np.allclose(x[:, 0, 0], (1 - np.array([0.48145466, 0.4578275, 0.40821073])) / np.array([0.26862954, 0.26130258, 0.27577711]), atol=1e-4)


def test_missing_model_files_refuse_to_start(monkeypatch):
    import onnx_scorer

    monkeypatch.setattr(onnx_scorer, "W", os.path.join(ROOT, "does-not-exist"))
    with pytest.raises(FileNotFoundError):
        OnnxScorer()
