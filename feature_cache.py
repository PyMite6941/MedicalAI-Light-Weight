"""Precomputed encoder features for fusion training.

The fusion model freezes CLIP and Bio_ClinicalBERT and trains only the small
classifier head on top. That means the encoder outputs never change between
epochs, yet the original training loop re-ran both encoders on every image and
every symptom string in every epoch — on CPU that is the entire cost of
training, repeated N times for N epochs.

This module runs the encoders exactly once and hands the training loop plain
feature tensors, which turns each epoch into a few matrix multiplies.

Two caches, because the two sides behave differently:

* Images are fixed per row, so their features are cached by row and persisted
  to disk (keyed by a fingerprint of the dataset + encoder).
* Symptom text is NOT fixed: rows with no recorded symptoms get a randomly
  sampled template each epoch, which is deliberate augmentation. The text
  vocabulary is tiny and closed, though, so every possible string is encoded
  once into a lookup table and the random sampling still happens per epoch.
  The augmentation is preserved exactly; only the recomputation is removed.
"""

import hashlib
import os

import torch

CACHE_DIR = os.path.join(".cache", "features")
CACHE_VERSION = 1


def _fingerprint(image_paths, encoder_id):
    """Identify a cache by dataset content + encoder, so a changed dataset or a
    swapped encoder produces a different cache file instead of silently reusing
    stale vectors."""
    h = hashlib.sha256()
    h.update(f"v{CACHE_VERSION}|{encoder_id}|{len(image_paths)}".encode())
    for p in image_paths:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\0")
    return h.hexdigest()[:16]


@torch.no_grad()
def build_image_features(model, image_paths, batch_size=32, cache_dir=CACHE_DIR,
                         encoder_id="clip-vit-base-patch32", progress=None):
    """Encode every image once and return a [N, 512] float32 tensor.

    Cached to disk — a second training run over the same dataset skips the
    encode pass entirely.
    """
    from PIL import Image

    os.makedirs(cache_dir, exist_ok=True)
    key = _fingerprint(image_paths, encoder_id)
    cache_path = os.path.join(cache_dir, f"image_{key}.pt")

    if os.path.exists(cache_path):
        cached = torch.load(cache_path, weights_only=True)
        if cached.shape[0] == len(image_paths):
            if progress:
                progress(len(image_paths), len(image_paths), cached=True)
            return cached

    feats = []
    total = len(image_paths)
    for start in range(0, total, batch_size):
        chunk = image_paths[start:start + batch_size]
        images = []
        for p in chunk:
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception:
                # Match the dataset's behaviour for unreadable files rather
                # than dropping the row and desynchronising the labels.
                images.append(Image.new("RGB", (224, 224), color=128))
        feats.append(model.encode_images(images).float().cpu())
        for im in images:
            im.close()
        if progress:
            progress(min(start + batch_size, total), total, cached=False)

    out = torch.cat(feats, dim=0)
    tmp = cache_path + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, cache_path)
    return out


@torch.no_grad()
def build_text_features(model, texts, batch_size=64):
    """Encode each distinct symptom string once.

    Returns {text: [768] tensor}. The caller still samples which text a row
    uses on each epoch; only the encoding is shared.
    """
    unique = sorted(set(texts))
    table = {}
    for start in range(0, len(unique), batch_size):
        chunk = unique[start:start + batch_size]
        vecs = model.encode_symptoms(chunk).float().cpu()
        for text, vec in zip(chunk, vecs):
            table[text] = vec
    return table


class CachedFusionDataset(torch.utils.data.Dataset):
    """Serves precomputed features in place of raw images and text.

    Rows without recorded symptoms still draw a random template per access, so
    text augmentation behaves exactly as it did before caching.
    """

    def __init__(self, image_features, text_table, labels, row_texts, rng=None):
        self.image_features = image_features
        self.text_table = text_table
        self.labels = labels
        self.row_texts = row_texts  # list per row: fixed string, or list of candidates
        self.rng = rng or __import__("random").Random()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        choices = self.row_texts[idx]
        text = choices if isinstance(choices, str) else self.rng.choice(choices)
        return self.image_features[idx], self.text_table[text], self.labels[idx]


def collate_cached(batch):
    image_feats = torch.stack([b[0] for b in batch])
    text_feats = torch.stack([b[1] for b in batch])
    labels = torch.stack([b[2] for b in batch])
    return torch.cat([image_feats, text_feats], dim=-1), labels
