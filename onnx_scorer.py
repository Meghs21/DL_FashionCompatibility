"""Serving-time scorer: the same model as compat_model.py, run with ONNX Runtime and no
PyTorch, so the app fits in a 512 MB instance.

- weights/fashionclip_vision_int8.onnx: FashionCLIP's image encoder, weights quantised to int8
- weights/outfit_head.onnx: the trained Transformer head, photo-only (text slots zero, which
  the model was trained to handle with 30% text dropout; photo-only test AUC 91.6)
Both are produced by scripts/export_onnx.py from the PyTorch weights.
"""
import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "weights")
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)


def preprocess(im, size=224):
    """CLIP preprocessing: shortest side to 224 (bicubic), centre crop 224, scale, normalise."""
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    im = im.crop((left, top, left + size, top + size))
    x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (x - MEAN) / STD


def describe(prob):
    """Plain-language band for a compatibility probability."""
    if prob >= 0.75:
        return "These pieces look like they were chosen to go together."
    if prob >= 0.5:
        return "A reasonable match; one piece could be swapped for a better fit."
    return "The model doesn't see these pieces as a coherent outfit."


class OnnxScorer:
    def __init__(self, calibrated=True):
        import onnxruntime as ort

        paths = [os.path.join(W, f) for f in ("fashionclip_vision_int8.onnx", "outfit_head.onnx")]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"Missing model files {missing}. Run scripts/export_onnx.py. The app won't run on random weights.")
        with open(os.path.join(W, "outfit_head_config.json")) as f:
            self.config = json.load(f)
        # Temperature fitted on validation outfits (scripts/calibrate.py); 1.0 = raw model.
        self.calibration = {"temperature": 1.0}
        cal = os.path.join(W, "serving_calibration.json")
        if calibrated and os.path.exists(cal):
            with open(cal) as f:
                self.calibration = json.load(f)
        self.temperature = float(self.calibration["temperature"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "2"))
        opts.enable_cpu_mem_arena = False  # keeps resident memory low on small instances
        self.vision = ort.InferenceSession(paths[0], opts, providers=["CPUExecutionProvider"])
        self.head = ort.InferenceSession(paths[1], opts, providers=["CPUExecutionProvider"])
        self.device = "cpu (onnxruntime)"

    def embed_items(self, images, texts=None):
        """Returns L2-normalised 512-d image embeddings, [N, 512]. Text isn't used when serving."""
        out = []
        for k in range(0, len(images), 16):
            x = np.stack([preprocess(im) for im in images[k:k + 16]])
            out.append(self.vision.run(None, {"pixel_values": x})[0])
        return np.concatenate(out), None

    def logits(self, img, outfits):
        """outfits: list of index lists into img (each 2+ items). Returns raw model logits."""
        n = max(len(o) for o in outfits)
        idx = np.zeros((len(outfits), n), dtype=np.int64)
        pad = np.ones((len(outfits), n), dtype=bool)
        for b, o in enumerate(outfits):
            idx[b, : len(o)] = o
            pad[b, : len(o)] = False
        out = []
        for k in range(0, len(outfits), 256):
            out.append(self.head.run(None, {"img": img[idx[k:k + 256]], "pad": pad[k:k + 256]})[0])
        return np.concatenate(out).astype(float).tolist()

    def score(self, img, txt, outfits):
        """Calibrated probability that each outfit is a real (compatible) one."""
        z = np.asarray(self.logits(img, outfits)) / self.temperature
        return (1.0 / (1.0 + np.exp(-z))).tolist()

    def explain(self, img, txt, outfit):
        """Full score plus each item's effect: the score drop when that item is left out."""
        full = self.score(img, txt, [outfit])[0]
        effects = [None] * len(outfit)
        if len(outfit) >= 3:
            rest = [[x for x in outfit if x != i] for i in outfit]
            for k, p in enumerate(self.score(img, txt, rest)):
                effects[k] = full - p
        return full, effects
