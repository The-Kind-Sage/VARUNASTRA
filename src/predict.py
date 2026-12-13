"""Flood map for a new GeoTIFF scene with sliding-window inference.

    python -m src.predict --ckpt runs/s1_unet_r34/best.pt --input scene.tif --out flood_map.tif
                          [--threshold 0.5] [--save_prob]

Input bands must match the checkpoint's modality, in Sen1Floods11 order:
    s1   -> VV, VH in dB (e.g. scripts/export_s1_gee.py output). Extra bands after the first 2 are ignored,
            so a 15-band --with_s2 export also works with an s1 model.
    s2   -> 13 Sentinel-2 L1C bands (B1..B12 incl. B8A), reflectance x10000
    s1s2 -> 15 bands: VV, VH, then the 13 S2 bands (scripts/export_s1_gee.py --with_s2)
Output: uint8 GeoTIFF, same grid/CRS. Band 1 = mask (1 water, 0 not water, 255 no data);
with --save_prob band 2 = water probability in % (255 = no data).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch

from .evaluate import load_checkpoint
from .preprocess import N_S1, in_channels, preprocess_s1, preprocess_s2

NODATA_OUT = 255


def select_and_preprocess(img: np.ndarray, modality: str) -> np.ndarray:
    """(bands,H,W) raw scene -> (C,H,W) model input, using the same transforms as training."""
    need = in_channels(modality)
    if modality == "s1":
        if img.shape[0] < N_S1:
            raise ValueError(f"s1 model needs 2 bands (VV, VH), file has {img.shape[0]}")
        if img.shape[0] > N_S1:
            print(f"[predict] file has {img.shape[0]} bands; using bands 1-2 as VV, VH")
        return preprocess_s1(img[:N_S1])
    if img.shape[0] != need:
        raise ValueError(f"{modality} model needs {need} bands, file has {img.shape[0]}")
    if modality == "s2":
        return preprocess_s2(img)
    return np.concatenate([preprocess_s1(img[:N_S1]), preprocess_s2(img[N_S1:])], axis=0)


def taper_weights(tile: int, overlap: int) -> np.ndarray:
    """2-D blending window: linear ramp over `overlap` px at each edge, 1 in the centre.

    Overlapping tiles are averaged with these weights, so tile borders (where a CNN sees the
    least context) contribute little and no seams appear.
    """
    ramp = np.minimum(1.0, (np.arange(tile) + 0.5) / max(overlap, 1))
    w1 = np.minimum(ramp, ramp[::-1])
    return np.maximum(np.outer(w1, w1), 1e-3).astype(np.float32)


def _starts(size: int, tile: int, stride: int) -> list[int]:
    s = list(range(0, size - tile + 1, stride))
    if s[-1] != size - tile:
        s.append(size - tile)  # last tile flush with the edge
    return s


@torch.no_grad()
def sliding_window_prob(model, x: np.ndarray, device, tile=512, overlap=128,
                        batch_size=8, amp=True) -> np.ndarray:
    """Water probability (H,W) for a preprocessed (C,H,W) array."""
    c, h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:  # image smaller than a tile: pad by repeating edge pixels
        x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="edge")
    H, W = x.shape[1:]
    stride = tile - overlap
    weights = taper_weights(tile, overlap)
    acc = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    coords = [(r, q) for r in _starts(H, tile, stride) for q in _starts(W, tile, stride)]
    use_amp = amp and device.type == "cuda"

    for i in range(0, len(coords), batch_size):
        batch = coords[i:i + batch_size]
        xb = torch.from_numpy(np.stack([x[:, r:r + tile, q:q + tile] for r, q in batch])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
        prob = logits.float().softmax(1)[:, 1].cpu().numpy()
        for (r, q), pr in zip(batch, prob):
            acc[r:r + tile, q:q + tile] += pr * weights
            wsum[r:r + tile, q:q + tile] += weights
    return (acc / wsum)[:h, :w]


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description="Sliding-window flood mapping for a GeoTIFF")
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--save_prob", action="store_true", help="add band 2: water probability in %%")
    p.add_argument("--tile", type=int, default=512)
    p.add_argument("--overlap", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = load_checkpoint(args.ckpt, device)
    modality = cfg["data"]["modality"]

    with rasterio.open(args.input) as src:
        img = src.read().astype(np.float32)
        profile, src_nodata = src.profile, src.nodata
        crs, transform = src.crs, src.transform

    # No data = the radar bands (or, for s2 models, all bands) are non-finite or equal to the file's
    # nodata value. For s1s2, missing optical alone is not nodata: S2 = 0 means "no optical data"
    # (e.g. cloud-masked in export_s1_gee.py --with_s2) and the model still predicts from radar.
    check = img[:N_S1] if modality in ("s1", "s1s2") else img
    bad = ~np.isfinite(check)
    if src_nodata is not None and np.isfinite(src_nodata):
        bad |= check == src_nodata
    nodata = bad.all(axis=0)

    x = select_and_preprocess(img, modality)
    prob = sliding_window_prob(model, x, device, args.tile, args.overlap, args.batch_size,
                               cfg["train"].get("amp", True))

    mask = (prob >= args.threshold).astype(np.uint8)
    mask[nodata] = NODATA_OUT
    bands = [mask]
    if args.save_prob:
        pct = np.clip(np.round(prob * 100), 0, 100).astype(np.uint8)
        pct[nodata] = NODATA_OUT
        bands.append(pct)

    out_profile = {"driver": "GTiff", "height": mask.shape[0], "width": mask.shape[1],
                   "count": len(bands), "dtype": "uint8", "crs": crs, "transform": transform,
                   "nodata": NODATA_OUT, "compress": "deflate"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.out, "w", **out_profile) as dst:
        for i, b in enumerate(bands, 1):
            dst.write(b, i)
        dst.set_band_description(1, "water_mask")
        if args.save_prob:
            dst.set_band_description(2, "water_prob_pct")

    valid = ~nodata
    n_water = int((mask == 1).sum())
    stats = {"out": str(args.out), "valid_pixels": int(valid.sum()), "water_pixels": n_water,
             "water_pct": 100.0 * n_water / max(int(valid.sum()), 1)}
    msg = f"[predict] {args.out}: water {stats['water_pct']:.2f}% of valid pixels"
    if crs is not None and crs.is_projected:
        unit_m = crs.linear_units_factor[1]  # metres per CRS unit
        px_area_m2 = abs(transform.a * transform.e - transform.b * transform.d) * unit_m ** 2
        stats["water_km2"] = n_water * px_area_m2 / 1e6
        msg += f", {stats['water_km2']:.3f} km2"
    else:
        msg += " (CRS not projected: area not computed)"
    print(msg, flush=True)
    return stats


if __name__ == "__main__":
    main()
