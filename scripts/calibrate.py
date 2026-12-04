"""Fit a temperature for the served model on Polyvore *validation* outfits.

The head is trained with binary cross-entropy and ends up overconfident: most outfits score
~0 or ~1, which reads as fake in a UI and makes per-item effects jump between extremes.
Temperature scaling (Guo et al., 2017) divides the logit by one number T fitted on held-out
data; it doesn't change the ranking (AUC), only how much each score can be trusted.

  python scripts/calibrate.py DATA_DIR
DATA_DIR holds valid_sample.json ([{label, items:[item_id,...]}]) and images/<item_id>.jpg.
Writes weights/serving_calibration.json, which onnx_scorer.py reads.
"""
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from onnx_scorer import OnnxScorer  # noqa: E402


def nll(logits, y, t):
    z = logits / t
    return float(np.mean(np.logaddexp(0, z) - y * z))


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def main(data):
    sample = json.load(open(os.path.join(data, "valid_sample.json")))
    s = OnnxScorer(calibrated=False)
    ids = sorted({i for o in sample for i in o["items"]})
    pos = {i: k for k, i in enumerate(ids)}
    emb, _ = s.embed_items([Image.open(os.path.join(data, "images", f"{i}.jpg")) for i in ids])
    logits = np.array(s.logits(emb, [[pos[i] for i in o["items"]] for o in sample]))
    y = np.array([o["label"] for o in sample], dtype=float)
    grid = np.exp(np.linspace(np.log(0.25), np.log(50), 400))
    t = float(grid[np.argmin([nll(logits, y, g) for g in grid])])
    p1, pt = 1 / (1 + np.exp(-logits)), 1 / (1 + np.exp(-logits / t))
    out = {
        "temperature": round(t, 3),
        "fitted_on": f"{len(sample)} Polyvore validation outfits (disjoint split, 2-6 items, photo only)",
        "nll": {"before": round(nll(logits, y, 1.0), 4), "after": round(nll(logits, y, t), 4)},
        "ece": {"before": round(ece(p1, y), 4), "after": round(ece(pt, y), 4)},
        "share_of_scores_below_2_or_above_98": {
            "before": round(float(np.mean((p1 < 0.02) | (p1 > 0.98))), 3),
            "after": round(float(np.mean((pt < 0.02) | (pt > 0.98))), 3),
        },
    }
    with open(os.path.join(ROOT, "weights", "serving_calibration.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
