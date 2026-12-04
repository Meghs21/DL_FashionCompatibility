"""Outfit compatibility model (v2): frozen FashionCLIP encoder + a small Transformer.

Training lives in notebooks/fashion_compat_kaggle.ipynb (Polyvore Outfits, disjoint
split). Each item is encoded once by FashionCLIP into a 512-d image embedding and an
optional 512-d text embedding (its title); OutfitHead looks at the whole outfit as a set
and returns one compatibility logit. Results: results/RESULTS.md.

The head was trained with 30% text dropout, so it also works on photos alone
(test AUC 91.6 without text vs 92.5 with it). Items without a description get a zero
text vector, exactly as in training.
"""
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.environ.get("OUTFIT_HEAD_WEIGHTS", os.path.join(HERE, "weights", "outfit_head.pt"))
CONFIG = os.environ.get("OUTFIT_HEAD_CONFIG", os.path.join(HERE, "weights", "outfit_head_config.json"))


class OutfitHead(nn.Module):
    """Same module as the notebook. No positional encoding: an outfit is a set."""

    def __init__(self, use_text=True, d=256, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.use_text = use_text
        self.proj = nn.Sequential(nn.Linear(512 * (2 if use_text else 1), d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, 1))

    def forward(self, img, txt, pad):  # img/txt: [B,N,512], pad: [B,N] True = padding
        h = self.proj(torch.cat([img, txt], -1) if self.use_text else img)
        h = torch.cat([self.cls.expand(h.size(0), -1, -1), h], 1)
        m = torch.cat([torch.zeros_like(pad[:, :1]), pad], 1)
        return self.out(self.enc(h, src_key_padding_mask=m)[:, 0]).squeeze(-1)


def _features(out, key):
    # transformers returns a tensor from get_*_features in 4.x and an output object in newer versions
    if torch.is_tensor(out):
        return out
    v = getattr(out, key, None)
    return v if v is not None else out.pooler_output


class CompatibilityScorer:
    """Loads FashionCLIP and the trained head once; scores outfits from item embeddings."""

    def __init__(self, device=None):
        from transformers import CLIPModel, CLIPProcessor  # imported here so tests can stub the encoder

        if not os.path.exists(WEIGHTS):
            raise FileNotFoundError(f"Trained weights not found at {WEIGHTS}. The app won't run on random weights.")
        with open(CONFIG) as f:
            self.config = json.load(f)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.head = OutfitHead(self.config.get("use_text", True), self.config["d"], self.config["layers"], self.config["heads"])
        self.head.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        self.head.to(self.device).eval()
        self.clip = CLIPModel.from_pretrained(self.config["clip"]).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.config["clip"])

    @torch.no_grad()
    def embed_items(self, images, texts=None):
        """images: list of PIL images; texts: optional list of descriptions (None/"" = no text).
        Returns (img [N,512], txt [N,512]) L2-normalised, as in training."""
        pixel = self.processor(images=[im.convert("RGB") for im in images], return_tensors="pt")["pixel_values"].to(self.device)
        img = F.normalize(_features(self.clip.get_image_features(pixel_values=pixel), "image_embeds").float(), dim=-1)
        txt = torch.zeros_like(img)
        texts = texts or [None] * len(images)
        idx = [i for i, t in enumerate(texts) if t and t.strip()]
        if idx:
            tok = self.processor(text=[texts[i].strip()[:300] for i in idx], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
            emb = F.normalize(_features(self.clip.get_text_features(**tok), "text_embeds").float(), dim=-1)
            txt[idx] = emb
        return img, txt

    @torch.no_grad()
    def score(self, img, txt, outfits):
        """outfits: list of index lists into img/txt (each at least 2 items). Returns probabilities."""
        n = max(len(o) for o in outfits)
        idx = torch.zeros(len(outfits), n, dtype=torch.long)
        pad = torch.ones(len(outfits), n, dtype=torch.bool)
        for b, o in enumerate(outfits):
            idx[b, : len(o)] = torch.tensor(o)
            pad[b, : len(o)] = False
        idx, pad = idx.to(self.device), pad.to(self.device)
        return torch.sigmoid(self.head(img[idx], txt[idx], pad)).cpu().tolist()

    def explain(self, img, txt, outfit):
        """Full score plus each item's effect: the score drop when that item is left out
        (positive = the item helps the outfit). Needs 3+ items to leave one out."""
        full = self.score(img, txt, [outfit])[0]
        effects = [None] * len(outfit)
        if len(outfit) >= 3:
            rest = [[x for x in outfit if x != i] for i in outfit]
            for k, p in enumerate(self.score(img, txt, rest)):
                effects[k] = full - p
        return full, effects


def describe(prob):
    """Plain-language band for a compatibility probability."""
    if prob >= 0.75:
        return "These pieces look like they were chosen to go together."
    if prob >= 0.5:
        return "A reasonable match; one piece could be swapped for a better fit."
    return "The model doesn't see these pieces as a coherent outfit."
