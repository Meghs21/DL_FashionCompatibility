"""Ethereal Atelier: outfit compatibility web app.

The model: FashionCLIP image encoder (int8 ONNX) + a Transformer trained on Polyvore Outfits
to score whole outfits (onnx_scorer.py). The front end (static/) encodes each photo once via
/api/embed and then rescores any combination through /api/score in milliseconds, so the UI
can react instantly as pieces are swapped.
"""
import io
import itertools
import math
import os

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from onnx_scorer import OnnxScorer, describe

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")
MAX_ITEMS = 64          # embeddings per /api/score request
MAX_OUTFITS = 2000      # outfits per /api/score request
MAX_OUTFIT_SIZE = 8
MAX_UPLOAD_FILES = 12   # images per /api/embed request

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

# Fails at startup if the model files are missing, instead of serving random scores.
scorer = OnnxScorer()
print(f"[ONLINE] Outfit model: {scorer.config['clip']} (int8 ONNX) + Transformer head, temperature {scorer.temperature}")


class BadRequest(Exception):
    pass


@app.errorhandler(BadRequest)
def bad_request(e):
    return jsonify({"error": str(e)}), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Upload too large (40 MB max per request)."}), 413


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith(("/api/", "/predict", "/mix_and_match", "/health")):
        return jsonify({"error": "Not found."}), 404
    return send_from_directory(STATIC, "404.html"), 404


def dominant_color(img):
    """Most common colour after quantising to 3 colours, ignoring near-white product backgrounds."""
    small = img.convert("RGB").resize((64, 64))
    q = small.quantize(colors=4, method=Image.Quantize.MEDIANCUT)
    pal = q.getpalette()
    for count, idx in sorted(q.getcolors(), reverse=True):
        r, g, b = pal[idx * 3: idx * 3 + 3]
        if min(r, g, b) < 235:  # skip the white studio background
            return f"#{r:02x}{g:02x}{b:02x}"
    r, g, b = pal[0:3]
    return f"#{r:02x}{g:02x}{b:02x}"


def read_images(files):
    images = []
    for f in files:
        try:
            im = Image.open(io.BytesIO(f.read()))
            im.thumbnail((640, 640))
            images.append(im.convert("RGB"))
        except (UnidentifiedImageError, OSError):
            raise BadRequest(f"{f.filename or 'A file'} isn't an image we can read.")
    return images


def score_payload(payload):
    """Validate {embeddings, outfits} and return calibrated scores (0-100)."""
    emb = payload.get("embeddings")
    outfits = payload.get("outfits")
    if not isinstance(emb, list) or not 2 <= len(emb) <= MAX_ITEMS:
        raise BadRequest(f"embeddings must be a list of 2 to {MAX_ITEMS} vectors.")
    try:
        x = np.asarray(emb, dtype=np.float32)
    except (TypeError, ValueError):
        raise BadRequest("embeddings must be numbers.")
    if x.ndim != 2 or x.shape[1] != 512 or not np.isfinite(x).all():
        raise BadRequest("each embedding must be 512 finite numbers.")
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    if not isinstance(outfits, list) or not 1 <= len(outfits) <= MAX_OUTFITS:
        raise BadRequest(f"outfits must be a list of 1 to {MAX_OUTFITS} outfits.")
    for o in outfits:
        if not isinstance(o, list) or not 2 <= len(o) <= MAX_OUTFIT_SIZE or len(set(o)) != len(o):
            raise BadRequest(f"each outfit needs 2 to {MAX_OUTFIT_SIZE} different items.")
        if not all(isinstance(i, int) and 0 <= i < len(x) for i in o):
            raise BadRequest("outfit entries must be indices into embeddings.")
    return [round(100 * p, 1) for p in scorer.score(x, None, outfits)]


# --------------------------------------------------------------------------- pages


@app.route("/")
def index():
    # Always revalidate the page so a deploy's new ?v= asset links are picked up at once.
    resp = send_from_directory(STATIC, "index.html")
    resp.headers["Cache-Control"] = "no-cache"
    return resp


@app.route("/static/<path:path>")
def static_files(path):
    resp = send_from_directory(STATIC, path)
    resp.headers["Cache-Control"] = "public, max-age=3600"
    return resp


@app.route("/health")
def health():
    return jsonify({
        "status": "online",
        "model": f"{scorer.config['clip']} (int8 ONNX, photo-only) + Transformer head",
        "checkpoint_loaded": True,
        "temperature": scorer.temperature,
        "test_metrics_photo_only": scorer.config["test_no_text"],
    })


# --------------------------------------------------------------------------- API used by the UI


@app.route("/api/embed", methods=["POST"])
def api_embed():
    files = request.files.getlist("images")
    if not 1 <= len(files) <= MAX_UPLOAD_FILES:
        raise BadRequest(f"Send 1 to {MAX_UPLOAD_FILES} images in the 'images' field.")
    images = read_images(files)
    emb, _ = scorer.embed_items(images)
    return jsonify({"items": [{"embedding": [round(float(v), 5) for v in e], "color": dominant_color(im)} for e, im in zip(emb, images)]})


@app.route("/api/score", methods=["POST"])
def api_score():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise BadRequest("Send JSON: {embeddings: [[512 numbers], ...], outfits: [[0, 1, 2], ...]}.")
    return jsonify({"scores": score_payload(payload), "temperature": scorer.temperature})


# --------------------------------------------------------------------------- simple API (one request)

SLOTS = ["top", "bottom", "footwear", "accessories"]


@app.route("/predict", methods=["POST"])
def predict():
    files = [request.files[s] for s in SLOTS if s in request.files and request.files[s].filename]
    if len(files) < 2:
        raise BadRequest("Upload at least 2 items (fields: top, bottom, footwear, accessories).")
    images = read_images(files)
    emb, _ = scorer.embed_items(images)
    prob, effects = scorer.explain(emb, None, list(range(len(images))))
    names = [s for s in SLOTS if s in request.files and request.files[s].filename]
    return jsonify({
        "compatibility": int(round(100 * prob)),
        "raw_prob": round(prob, 4),
        "verdict": describe(prob),
        "item_breakdown": [{"category": n.capitalize(), "effect": None if e is None else round(100 * e, 1), "color": dominant_color(im)}
                           for n, e, im in zip(names, effects, images)],
        "items_count": len(images),
    })


@app.route("/mix_and_match", methods=["POST"])
def mix_and_match():
    pools = {s: [] for s in SLOTS}
    for key in request.files:
        slot = next((s for s in SLOTS if s in key.lower()), None)
        if slot:
            pools[slot] += [f for f in request.files.getlist(key) if f.filename]
    if not pools["top"] or not pools["bottom"]:
        raise BadRequest("Mix & Match needs at least one top and one bottom.")
    names = [(s, f.filename) for s in SLOTS for f in pools[s]]
    if len(names) > MAX_ITEMS:
        raise BadRequest(f"At most {MAX_ITEMS} pieces.")
    images = read_images([f for s in SLOTS for f in pools[s]])
    emb, _ = scorer.embed_items(images)
    offsets, k = {}, 0
    for s in SLOTS:
        offsets[s] = list(range(k, k + len(pools[s])))
        k += len(pools[s])
    groups = [offsets[s] for s in SLOTS if offsets[s]]
    combos = [list(c) for c in itertools.islice(itertools.product(*groups), MAX_OUTFITS)]
    probs = scorer.score(emb, None, combos)
    ranked = sorted(zip(probs, combos), key=lambda r: -r[0])
    return jsonify({
        "total_combos_generated": len(combos),
        "top_outfits": [{"rank": r + 1, "compatibility": int(round(100 * p)),
                         "items": [{"category": names[i][0].capitalize(), "filename": names[i][1]} for i in c]}
                        for r, (p, c) in enumerate(ranked[:6])],
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[ONLINE] http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
