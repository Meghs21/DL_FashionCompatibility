"""Export the serving models to ONNX so the web app runs without PyTorch.

  weights/fashionclip_vision_int8.onnx  FashionCLIP image encoder + projection, L2-normalised
                                        output, weights quantised to int8 (dynamic quantisation)
  weights/outfit_head.onnx              the trained Transformer head, photo-only (text slots zero,
                                        as in training's text dropout), returns probabilities

Needs torch, transformers, onnx, onnxruntime (not needed by the app itself):
  python scripts/export_onnx.py [--check-images DIR]
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from compat_model import OutfitHead  # noqa: E402

W = os.path.join(ROOT, "weights")


class VisionEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return F.normalize(self.model(pixel_values=pixel_values).image_embeds, dim=-1)


class PhotoOnlyHead(nn.Module):
    """Returns raw logits (not probabilities): the model is overconfident, so the app applies a
    temperature fitted on the validation split (scripts/calibrate.py), and a float32 sigmoid
    that has already saturated to 0 or 1 can't be recalibrated."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, img, pad):
        return self.head(img, torch.zeros_like(img), pad)


def save_split(model, path, max_part_mb=90):
    """Save an ONNX model with its weights in external .bin files of at most max_part_mb each,
    so every file stays under GitHub's 100 MB limit. ONNX Runtime loads them as one model."""
    from onnx.external_data_helper import set_external_data
    import onnx

    base = os.path.splitext(os.path.basename(path))[0]
    for old in os.listdir(os.path.dirname(path)):
        if old.startswith(base) and old.endswith(".bin"):
            os.remove(os.path.join(os.path.dirname(path), old))
    part, used, limit = 1, 0, max_part_mb * 1_000_000
    for t in sorted(model.graph.initializer, key=lambda t: -len(t.raw_data)):
        if len(t.raw_data) < 1024:
            continue  # tiny tensors stay inside the .onnx file
        if used + len(t.raw_data) > limit:
            part, used = part + 1, 0
        set_external_data(t, location=f"{base}.part{part}.bin")
        used += len(t.raw_data)
    onnx.save_model(model, path)


def main():
    from transformers import CLIPVisionModelWithProjection
    from onnxruntime.quantization import QuantType, quantize_dynamic

    cfg = json.load(open(os.path.join(W, "outfit_head_config.json")))

    # 1. image encoder: fp32 export to a temp file, then int8 weights
    vision = VisionEncoder(CLIPVisionModelWithProjection.from_pretrained(cfg["clip"]).eval())
    tmp = os.path.join(tempfile.mkdtemp(), "vision_fp32.onnx")
    torch.onnx.export(vision, torch.randn(1, 3, 224, 224), tmp, input_names=["pixel_values"], output_names=["image_embeds"],
                      dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}}, opset_version=17, dynamo=False)
    # int8 weights everywhere except the first and last transformer layers and the output
    # projection: on 200 real test outfits that keeps AUC within 1 point of fp32 (84.6 vs 85.6),
    # where quantising every layer costs ~3 points and per-channel quantisation breaks it.
    import onnx
    import re

    names = [n.name for n in onnx.load(tmp).graph.node if n.op_type in ("MatMul", "Gemm")]
    keep_fp32 = [n for n in names if re.search(r"layers\.(0|11)/", n) or "projection" in n.lower()]
    q = os.path.join(os.path.dirname(tmp), "vision_int8.onnx")
    # MatMul/Gemm only: the patch-embedding Conv would become ConvInteger, which ONNX Runtime's
    # Linux CPU build doesn't implement (it does on Windows), so it stays fp32 (~9 MB).
    quantize_dynamic(tmp, q, weight_type=QuantType.QInt8, nodes_to_exclude=keep_fp32, op_types_to_quantize=["MatMul", "Gemm"])
    out_vision = os.path.join(W, "fashionclip_vision_int8.onnx")
    save_split(onnx.load(q), out_vision, max_part_mb=90)

    # 2. outfit head (small, kept in fp32)
    head = OutfitHead(cfg["use_text"], cfg["d"], cfg["layers"], cfg["heads"])
    head.load_state_dict(torch.load(os.path.join(W, "outfit_head.pt"), map_location="cpu", weights_only=True))
    head.eval()
    out_head = os.path.join(W, "outfit_head.onnx")
    # The dynamo exporter keeps batch and outfit size symbolic; the legacy tracer bakes the
    # traced outfit length into nn.MultiheadAttention's reshapes.
    batch, items = torch.export.Dim("batch", min=1, max=4096), torch.export.Dim("items", min=2, max=64)
    prog = torch.onnx.export(PhotoOnlyHead(head), (torch.randn(2, 4, 512), torch.zeros(2, 4, dtype=torch.bool)),
                             input_names=["img", "pad"], output_names=["logit"],
                             dynamic_shapes={"img": {0: batch, 1: items}, "pad": {0: batch, 1: items}},
                             opset_version=18, dynamo=True, external_data=False)
    prog.save(out_head, external_data=False)
    for p in (out_vision, out_head):
        print(f"wrote {os.path.relpath(p, ROOT)}  {os.path.getsize(p) / 1e6:.1f} MB")
    return vision, head


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-images", help="folder of .jpg/.png product photos to compare torch vs ONNX embeddings")
    args = ap.parse_args()
    vision, head = main()

    import onnxruntime as ort
    from onnx_scorer import preprocess  # the app's own preprocessing

    sv = ort.InferenceSession(os.path.join(W, "fashionclip_vision_int8.onnx"), providers=["CPUExecutionProvider"])
    sh = ort.InferenceSession(os.path.join(W, "outfit_head.onnx"), providers=["CPUExecutionProvider"])
    # head: identical maths, different runtime
    g = torch.Generator().manual_seed(0)
    img = F.normalize(torch.randn(3, 5, 512, generator=g), dim=-1)
    pad = torch.tensor([[0, 0, 0, 1, 1], [0, 0, 0, 0, 0], [0, 0, 1, 1, 1]], dtype=torch.bool)
    with torch.no_grad():
        ref = head(img, torch.zeros_like(img), pad).numpy()
    got = sh.run(None, {"img": img.numpy(), "pad": pad.numpy()})[0]
    print(f"head: max |torch - onnx| = {np.abs(ref - got).max():.2e}")
    if args.check_images:
        from PIL import Image
        files = sorted(f for f in os.listdir(args.check_images) if f.lower().endswith((".jpg", ".png")))[:64]
        x = np.stack([preprocess(Image.open(os.path.join(args.check_images, f))) for f in files])
        with torch.no_grad():
            ref = vision(torch.from_numpy(x)).numpy()
        got = sv.run(None, {"pixel_values": x})[0]
        cos = (ref * got).sum(-1)
        print(f"vision int8 vs fp32 on {len(files)} photos: cosine mean {cos.mean():.4f}, min {cos.min():.4f}")
