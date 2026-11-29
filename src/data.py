"""Data loading for the METU concrete crack dataset (crack / "Positive" class only).

All images are resized once, stored as a uint8 tensor (N, 3, H, W) and cached on disk,
so training does not need a DataLoader.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png"}


def find_crack_dir(root):
    """Return the folder holding the crack images.

    If the dataset was extracted as .../Positive and .../Negative, the Positive folder is used.
    Otherwise every image under `root` is used (useful for the synthetic smoke test).
    """
    root = Path(root)
    if root.name.lower() == "positive":
        return root
    for d in sorted(root.rglob("*")):
        if d.is_dir() and d.name.lower() == "positive":
            return d
    return root


def load_images(root, size=64, limit=None, cache_dir=None):
    """Load crack images as a uint8 tensor of shape (N, 3, size, size)."""
    crack_dir = find_crack_dir(root)
    cache = None
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        cache = Path(cache_dir) / f"crack_{size}_{limit}.pt"
        if cache.exists():
            return torch.load(cache)

    paths = sorted(p for p in crack_dir.rglob("*") if p.suffix.lower() in EXTS)
    if limit:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError(f"No images found under {crack_dir}")
    print(f"Loading {len(paths)} images from {crack_dir} at {size}x{size} ...")

    out = torch.empty(len(paths), 3, size, size, dtype=torch.uint8)
    for i, p in enumerate(paths):
        img = Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)
        out[i] = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)
    if cache is not None:
        torch.save(out, cache)
    return out


def to_float(x_uint8):
    """uint8 [0, 255] -> float [-1, 1]."""
    return x_uint8.float().div(127.5).sub(1.0)
