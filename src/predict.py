"""Map floods on any new GeoTIFF (e.g. a Sentinel-1 scene exported with scripts/export_s1_gee.py).

The input must have the same bands as training:
  s1   -> 2 bands VV, VH in dB
  s2   -> 13 Sentinel-2 bands (reflectance x 10000)
  s1s2 -> 2 S1 bands followed by 13 S2 bands

    python -m src.predict --ckpt runs/s1_unet_r34/best.pt --input scene.tif --out flood_map.tif
"""
import argparse

import numpy as np
import rasterio
import torch

from .evaluate import load_checkpoint
from .preprocess import prepare_input


def window_starts(size, tile, stride):
    if size <= tile:
        return [0]
    s = list(range(0, size - tile + 1, stride))
    if s[-1] != size - tile:
        s.append(size - tile)
    return s


@torch.no_grad()
def sliding_predict(model, x, device, tile=512, overlap=128, batch=4):
    """x: (C, H, W) normalised. Returns water probability (H, W)."""
    c, h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
    H, W = x.shape[1:]
    prob = np.zeros((H, W), np.float32)
    count = np.zeros((H, W), np.float32)
    # Taper weights so tile borders contribute less (removes seam artefacts).
    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1).astype(np.float32)
    wgt = np.outer(np.minimum(ramp, overlap or tile), np.minimum(ramp, overlap or tile))
    coords = [(i, j) for i in window_starts(H, tile, tile - overlap) for j in window_starts(W, tile, tile - overlap)]
    for k in range(0, len(coords), batch):
        chunk = coords[k:k + batch]
        xb = torch.from_numpy(np.stack([x[:, i:i + tile, j:j + tile] for i, j in chunk])).to(device)
        pb = model(xb).softmax(1)[:, 1].cpu().numpy()
        for (i, j), p in zip(chunk, pb):
            prob[i:i + tile, j:j + tile] += p * wgt
            count[i:i + tile, j:j + tile] += wgt
    return (prob / np.maximum(count, 1e-6))[:h, :w]
