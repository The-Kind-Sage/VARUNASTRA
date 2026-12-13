"""Sen1Floods11 hand-labeled split: chip listing, loading, augmentation and a torch Dataset.

Everything except the ``Sen1Floods11`` Dataset class works without torch, so the numpy
tests can run on a machine where torch is missing or broken.

Local layout (mirrors the GCS bucket), with ``root = data/sen1floods11/v1.1``:
    root/data/flood_events/HandLabeled/{S1Hand,S2Hand,LabelHand}/<chip>_<Kind>.tif
    root/splits/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .io_utils import read_raster
from .preprocess import MODALITIES, prepare_input, preprocess_label

try:  # torch is optional at import time (see module docstring)
    import torch
    from torch.utils.data import Dataset
except Exception:  # ImportError, or OSError if its DLLs are blocked
    torch = None
    Dataset = object

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",
}
S1_SUFFIX = "_S1Hand.tif"


def chip_path(root: str | Path, chip_id: str, kind: str) -> Path:
    """kind is one of S1Hand, S2Hand, LabelHand."""
    return Path(root) / "data" / "flood_events" / "HandLabeled" / kind / f"{chip_id}_{kind}.tif"


def list_chips(root: str | Path, split: str) -> list[str]:
    """Chip ids (e.g. 'Ghana_103272') for a split. CSVs have no header; column 0 is the S1 filename."""
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}; choose from {list(SPLIT_FILES)}")
    path = Path(root) / "splits" / "flood_handlabeled" / SPLIT_FILES[split]
    ids = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                name = row[0].strip()
                ids.append(name[: -len(S1_SUFFIX)] if name.endswith(S1_SUFFIX) else name)
    return ids


def load_chip(root: str | Path, chip_id: str, modality: str = "s1") -> tuple[np.ndarray, np.ndarray]:
    """Return (x float32 (C,H,W) preprocessed, y int64 (H,W) with 255 = no data)."""
    if modality not in MODALITIES:
        raise ValueError(f"unknown modality {modality!r}; choose from {MODALITIES}")
    s1 = read_raster(chip_path(root, chip_id, "S1Hand")) if "s1" in modality else None
    s2 = read_raster(chip_path(root, chip_id, "S2Hand")) if "s2" in modality else None
    x = prepare_input(s1=s1, s2=s2)
    y = preprocess_label(read_raster(chip_path(root, chip_id, "LabelHand")))
    return x, y


def augment(x: np.ndarray, y: np.ndarray, crop_size: int = 256,
            rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Random crop, random rot90 (k in 0..3) and random horizontal flip. Returns contiguous copies."""
    rng = rng if rng is not None else np.random.default_rng()
    h, w = y.shape
    if crop_size and (h > crop_size or w > crop_size):
        cs_h, cs_w = min(crop_size, h), min(crop_size, w)
        top = int(rng.integers(0, h - cs_h + 1))
        left = int(rng.integers(0, w - cs_w + 1))
        x = x[:, top:top + cs_h, left:left + cs_w]
        y = y[top:top + cs_h, left:left + cs_w]
    k = int(rng.integers(0, 4))
    if k:
        x = np.rot90(x, k, axes=(1, 2))
        y = np.rot90(y, k, axes=(0, 1))
    if rng.random() < 0.5:
        x = x[:, :, ::-1]
        y = y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def _smooth_field(h: int, w: int, rng: np.random.Generator, grid: int = 8) -> np.ndarray:
    """Smooth random field in [0,1): a coarse grid x grid of uniform noise, bilinearly upsampled."""
    def interp_matrix(n):  # (n, grid) linear-interpolation weights
        pos = np.linspace(0, grid - 1, n)
        lo = np.minimum(pos.astype(int), grid - 2)
        frac = pos - lo
        m = np.zeros((n, grid), np.float32)
        m[np.arange(n), lo] = 1 - frac
        m[np.arange(n), lo + 1] = frac
        return m
    coarse = rng.random((grid, grid)).astype(np.float32)
    return interp_matrix(h) @ coarse @ interp_matrix(w).T


# Relative brightness of a cloud in each S2 band (B1..B9, B10 cirrus, B11, B12): roughly flat and
# bright in VIS/NIR, dark in the water-vapour/cirrus bands, a bit lower in SWIR.
_CLOUD_SHAPE = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.15, 1.1, 1.2, 0.25, 0.03, 1.0, 0.75], np.float32)


def optical_dropout(x: np.ndarray, rng: np.random.Generator, n_s1: int = 2) -> np.ndarray:
    """Simulate unusable optical data on an s1s2 input (C,H,W); radar channels are never touched.

    1/3 of the time the S2 bands are zeroed (no optical acquisition, same as preprocess's NaN fill);
    2/3 of the time a random 20-100% of the chip is covered by smooth synthetic clouds.
    This forces the model to keep using radar instead of relying on optical alone.
    """
    x = x.copy()
    h, w = x.shape[1:]
    if rng.random() < 1 / 3:
        x[n_s1:] = 0.0
        return x
    cover = rng.uniform(0.2, 1.0)
    field = _smooth_field(h, w, rng)
    mask = field >= np.quantile(field, 1 - cover)
    brightness = rng.uniform(0.25, 0.7) * (0.8 + 0.4 * _smooth_field(h, w, rng, grid=16))   # (H,W)
    jitter = rng.uniform(0.85, 1.15, size=_CLOUD_SHAPE.shape).astype(np.float32)
    cloud = np.clip((_CLOUD_SHAPE * jitter)[:, None, None] * brightness[None], 0.0, 1.0)
    x[n_s1:, mask] = cloud[:, mask]
    return x


class Sen1Floods11(Dataset):
    """All chips of a split cached in RAM (~450 chips in the hand-labeled set, so this is cheap).

    train=True  -> random crop/rot/flip each time an item is fetched, plus (s1s2 only) optical
                   dropout with probability `optical_dropout`
    train=False -> full 512x512 chips, untouched
    """

    def __init__(self, root: str | Path, split: str, modality: str = "s1", train: bool = False,
                 crop_size: int = 256, seed: int = 0, verbose: bool = True, optical_dropout: float = 0.0):
        if torch is None:
            raise ImportError("Sen1Floods11 Dataset requires a working torch install")
        if optical_dropout and modality != "s1s2":
            raise ValueError("optical_dropout only applies to modality s1s2")
        self.root, self.split, self.modality = Path(root), split, modality
        self.train, self.crop_size, self.optical_dropout = train, crop_size, optical_dropout
        self.ids = list_chips(self.root, split)
        missing = [c for c in self.ids if not chip_path(self.root, c, "LabelHand").exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} {split} chips missing under {self.root} "
                                    f"(e.g. {missing[0]}); run scripts/download_sen1floods11.py")
        self.cache = [load_chip(self.root, c, modality) for c in self.ids]
        self.rng = np.random.default_rng(seed)
        if verbose:
            mb = sum(x.nbytes + y.nbytes for x, y in self.cache) / 1e6
            print(f"[data] {split}: {len(self.ids)} chips, modality={modality}, cached {mb:.0f} MB", flush=True)

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, i: int):
        x, y = self.cache[i]
        if self.train:
            x, y = augment(x, y, self.crop_size, self.rng)
            if self.optical_dropout and self.rng.random() < self.optical_dropout:
                x = optical_dropout(x, self.rng)
        return torch.from_numpy(x), torch.from_numpy(y)


def seed_worker(worker_id: int) -> None:
    """DataLoader worker_init_fn: give each worker its own numpy RNG (seeded from torch's per-worker seed)."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(info.seed % (2 ** 32))
