# 👗 Ethereal Atelier: Outfit Compatibility with FashionCLIP + a Set Transformer

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/encoder-FashionCLIP-yellow.svg)](https://huggingface.co/patrickjohncyh/fashion-clip)
[![Flask](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://flask.palletsprojects.com/)

**Live demo: [outfit-compatibility.onrender.com](https://outfit-compatibility.onrender.com)** (free instance: the first visit after a quiet spell takes about a minute to wake up).

Upload the pieces of an outfit (top, bottom, shoes, accessory) and the model scores how well they go together. The model is trained on the **Polyvore Outfits** benchmark and reaches **92.5 AUC** and **60.2% fill-in-the-blank accuracy** on its disjoint test split.

## Results

Polyvore Outfits, **disjoint** split (no item appears in both train and test): 33,990 training outfits, 30,290 test outfits and 15,145 fill-in-the-blank questions over 152,785 items. Mean ± std over 3 seeds:

| Outfit model / input | Compat. AUC | Compat. accuracy | Fill-in-the-blank | AUC, photo only | FITB, photo only |
|---|---|---|---|---|---|
| BiLSTM / image | 89.8 ± 0.2 | 81.4 ± 0.3 | 53.6 ± 0.1 | | |
| BiLSTM / image + text | 90.7 ± 0.1 | 82.1 ± 0.3 | 54.9 ± 0.7 | 89.3 ± 0.1 | 53.3 ± 0.2 |
| Transformer / image | 91.1 ± 0.1 | 83.1 ± 0.1 | 58.0 ± 0.6 | | |
| **Transformer / image + text** | **92.5 ± 0.2** | **84.6 ± 0.1** | **60.2 ± 0.4** | **91.6 ± 0.2** | **59.4 ± 0.3** |

- **Compatibility**: is this set of items a real outfit or a random mix? (balanced, 50% positives)
- **Fill-in-the-blank (FITB)**: given an outfit with one item missing, pick the right item out of 4 candidates (chance = 25%).
- **Photo only**: the same model with the text removed, which is what the web app sees when you only upload pictures.

**End to end through the web app.** 200 random test outfits (100 real, 100 fake) with 2–4 items each, the most the upload form takes, sent as photos only to `POST /predict`:

| Serving model | Size | RAM (peak) | AUC | Accuracy |
|---|---|---|---|---|
| PyTorch, fp32 FashionCLIP | 600 MB + PyTorch | ~1.5 GB | 85.6 | 78.0% |
| **ONNX Runtime, int8 FashionCLIP (deployed)** | **147 MB, no PyTorch** | **under 300 MB** | **86.0** | **78.0%** |

The preprocessing gives the same embeddings as the training notebook (cosine ≥ 0.9996), so the gap to 91.6 comes from these smaller outfits (less evidence per outfit) and the small sample, not from the serving code. The int8 image encoder scores the same as fp32 here (86.0 vs 85.6 is within noise) and lets the app run in a free 512 MB instance (see [Serving in 512 MB](#serving-in-512-mb)).

What the comparison shows: attention over the whole outfit beats reading items in sequence (+1.3 AUC, +4.4 pts FITB on images), and item titles help both models. Per-run numbers are in [`results/all_runs.csv`](results/all_runs.csv); the training curve of the shipped model is below.

![training curve](results/training_curve.png)

## How it works

```
item photo ─┐
            ├─► FashionCLIP (frozen) ─► 512-d image + 512-d text embedding per item
item title ─┘                                   │
                                                ▼
           outfit = set of items ─► Transformer encoder (trained) ─► compatibility score
```

1. **Encoder: FashionCLIP, frozen.** [FashionCLIP](https://huggingface.co/patrickjohncyh/fashion-clip) (a CLIP ViT-B/32 adapted to fashion) turns each item's photo and title into 512-d embeddings. It isn't fine-tuned: every item is encoded once and cached, so training the outfit model takes about 2 minutes per run on a T4.
2. **Outfit model: a small Transformer, trained.** Two encoder layers, 4 heads, width 256, about 1.8M parameters ([`compat_model.py`](compat_model.py)). A learned `[CLS]` token reads the whole outfit and a linear layer gives the score. There is **no positional encoding**, because an outfit is a set: "shoes, top, jeans" and "top, jeans, shoes" must score the same (checked in [`tests/`](tests/test_compat_model.py)).
3. **Text dropout.** During training each item's text embedding is zeroed 30% of the time, so one model works with or without titles. The app sends an item's description when you give one and zeros otherwise.
4. **Training.** Binary cross-entropy on the official compatibility pairs, AdamW with a one-cycle schedule, 40 epochs, the checkpoint with the best validation AUC. The whole pipeline (data parsing, embedding, 4 setups × 3 seeds, results table) is one notebook: [`notebooks/fashion_compat_kaggle.ipynb`](notebooks/fashion_compat_kaggle.ipynb), run on a free Kaggle T4.

## Serving in 512 MB

FashionCLIP plus PyTorch needs about 1.5 GB of RAM, three times a free web instance. [`scripts/export_onnx.py`](scripts/export_onnx.py) exports the serving path to ONNX and the app runs it with ONNX Runtime ([`onnx_scorer.py`](onnx_scorer.py)), with no PyTorch installed:

- **Image encoder:** FashionCLIP's vision tower plus projection, with the matrix multiplications quantised to int8 (dynamic quantisation), except in the first and last transformer layers and the projection. The patch-embedding convolution also stays fp32: quantised it becomes `ConvInteger`, which ONNX Runtime implements on Windows but not in its Linux CPU build (the first deploy failed on exactly that), and leaving it out also raised embedding agreement with fp32 from 0.955 to 0.985. Measured on the same 200 real outfits: quantising everything costs ~3 AUC points, per-channel quantisation breaks the model (AUC 61), and this mix matches fp32 (86.0 vs 85.6).
- **Outfit head:** exported with PyTorch's dynamo exporter so the outfit size stays dynamic (the older tracer bakes the traced length into the attention reshapes); it matches PyTorch to 6e-8.
- **Photo only:** the served head gets zero text embeddings, which the model was trained for (30% text dropout; photo-only test AUC 91.6).
- The encoder's weights are split into two files under 100 MB each (ONNX external data), so they live in this repo.

Result: 147 MB of model files, about 215 MB of RAM once loaded and under 300 MB while serving, about 60 ms per photo on a laptop CPU.

## The web app

Three tools, each a direct use of the model, plus an explainer:

- **Check an outfit.** Add 2–6 pieces (upload, drag and drop, paste, or a phone camera). The score updates instantly as pieces are swapped, with **what each piece adds**: how many points the score loses without it, computed by the model (leave-one-out), not a template. When one piece drags the outfit down, the page offers to find a better one.
- **Best combinations.** Several tops, bottoms, shoes and accessories in; every combination is scored and the strongest ones (and the one to avoid) come out ranked.
- **Complete a look.** The outfit so far plus a few options for the missing piece; the model ranks the options. This is the fill-in-the-blank task it was evaluated on (60.2% with 4 options, chance 25%). The built-in example is a real test-set question and shows which option the original outfit used.
- **How it works.** The architecture, the real metrics, the comparison table and the limitations.

**Instant rescoring on a slow server.** Each photo is encoded once by `POST /api/embed` (images in, 512-d embeddings and a dominant colour out). Everything after that, from swapping a piece to ranking 2,000 combinations, is one `POST /api/score` call on cached embeddings (`{embeddings: [[...512]], outfits: [[0, 1, 2], ...]}` in, scores out), which takes milliseconds even on a 0.1-CPU instance. Example outfits ship with precomputed embeddings, so they load with no model call at all.

**Calibrated scores.** The head is overconfident: raw scores cluster at 0 and 100, which reads as fake and makes per-piece effects jump between extremes. The served head returns logits, and [`scripts/calibrate.py`](scripts/calibrate.py) fits a temperature on Polyvore **validation** outfits (never test) so that a score of 80 means roughly 80% of such outfits are real. Temperature scaling doesn't change the ranking, only how far each score can be trusted; the fitted value and its effect are in [`weights/serving_calibration.json`](weights/serving_calibration.json).

`POST /predict` and `POST /mix_and_match` remain as one-request endpoints for API use. `GET /health` reports the model, temperature and test metrics; the app **refuses to start** if the trained weights are missing, so it can never serve scores from an untrained model.

*Earlier versions also had a fashion news feed, a "personal colour" analyser (it averaged the pixels of any photo, with no face detection) and static styling guides. They were removed because none of them used the model, and the analyser's results weren't meaningful.*

## Run it

```bash
git clone https://github.com/Meghs21/DL_FashionCompatibility.git
cd DL_FashionCompatibility
pip install -r requirements.txt        # serving only: onnxruntime, Flask, numpy, Pillow
python app.py                          # http://127.0.0.1:5000

pip install -r requirements-dev.txt    # PyTorch + transformers, for training, export and tests
python -m pytest tests
python scripts/export_onnx.py          # rebuild the ONNX files from weights/outfit_head.pt
```

Docker: `docker build -t outfit-compat . && docker run -p 5000:5000 outfit-compat`. Deployed on Render's free plan from [`render.yaml`](render.yaml) (one gunicorn worker, about 300 MB of RAM).

## Repository layout

```
app.py                        Flask app: page, /api/embed, /api/score, /predict, /mix_and_match
static/                       Front end (index.html, app.js, styles.css) and example outfits
onnx_scorer.py                What the app runs: int8 FashionCLIP + head with ONNX Runtime, calibrated
compat_model.py               OutfitHead (the Transformer) + the PyTorch scorer used for training/export
scripts/export_onnx.py        PyTorch -> ONNX export and int8 quantisation
scripts/calibrate.py          Fits the serving temperature on validation outfits
weights/                      Trained head (outfit_head.pt), config/test metrics, ONNX files, calibration
notebooks/                    The Kaggle training and evaluation notebook
results/                      Results table, all 12 runs, training curve
tests/                        Model, ONNX and API checks
legacy/                       v1: ResNet-18 + BiLSTM trained end to end (kept for reference)
docs/                         Design record for the site (DESIGN.md) and v1 notes
```

## Interview notes

- **Why freeze FashionCLIP instead of training a CNN end to end (as v1 did)?** A pretrained fashion encoder already separates styles and categories well. Freezing it makes each experiment minutes instead of hours, which is what made a 12-run comparison possible, and the scores went up.
- **Why a Transformer over a BiLSTM?** Compatibility depends on every pair of items, and self-attention compares all pairs directly; a BiLSTM has to carry that through a sequence order that doesn't exist. The comparison above measures the difference.
- **Why no positional encoding?** Outfits are unordered sets; without positions the model is order-invariant by construction.
- **What's trained vs reused?** Only the ~1.8M-parameter outfit Transformer is trained; FashionCLIP is used as-is.

## Dataset

Polyvore Outfits (disjoint split) from Vasileva et al., *Learning Type-Aware Embeddings for Fashion Compatibility*, ECCV 2018.
