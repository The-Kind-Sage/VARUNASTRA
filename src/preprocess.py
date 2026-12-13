"""Input / label preprocessing shared by training, evaluation and inference.

Keep this the single source of truth: predict.py must transform a new scene exactly
the way training chips were transformed, or the model sees out-of-distribution input.
"""
from __future__ import annotations

import numpy as np

IGNORE_INDEX = 255          # label value skipped by the loss and the metrics
MODALITIES = ("s1", "s2", "s1s2")
N_S1, N_S2 = 2, 13          # S1: VV, VH | S2: B1..B12 incl. B8A

S1_NAN_FILL_DB = -30.0
S1_RANGES_DB = ((-30.0, 0.0),    # VV
                (-35.0, -5.0))   # VH
S2_SCALE = 10000.0


def preprocess_s1(s1: np.ndarray) -> np.ndarray:
    """(2,H,W) backscatter in dB -> float32 in [0,1]. NaN -> -30 dB, clip per band, min-max scale."""
    s1 = np.asarray(s1, dtype=np.float32)
    if s1.shape[0] != N_S1:
        raise ValueError(f"expected {N_S1} S1 bands (VV, VH), got shape {s1.shape}")
    s1 = np.where(np.isfinite(s1), s1, S1_NAN_FILL_DB)
    out = np.empty_like(s1)
    for b, (lo, hi) in enumerate(S1_RANGES_DB):
        out[b] = (np.clip(s1[b], lo, hi) - lo) / (hi - lo)
    return out


def preprocess_s2(s2: np.ndarray) -> np.ndarray:
    """(13,H,W) L1C reflectance x10000 -> float32 in [0,1]. NaN -> 0."""
    s2 = np.asarray(s2, dtype=np.float32)
    if s2.shape[0] != N_S2:
        raise ValueError(f"expected {N_S2} S2 bands, got shape {s2.shape}")
    s2 = np.where(np.isfinite(s2), s2, 0.0)
    return np.clip(s2 / S2_SCALE, 0.0, 1.0).astype(np.float32)


def preprocess_label(label: np.ndarray) -> np.ndarray:
    """LabelHand (-1 no data, 0 not water, 1 water) -> int64 (H,W) with no data = IGNORE_INDEX."""
    label = np.asarray(label)
    if label.ndim == 3:
        label = label[0]
    out = np.full(label.shape, IGNORE_INDEX, dtype=np.int64)
    out[label == 0] = 0
    out[label == 1] = 1
    return out


def prepare_input(s1: np.ndarray | None = None, s2: np.ndarray | None = None) -> np.ndarray:
    """Preprocess and stack the available modalities, S1 first then S2 -> (C,H,W) float32."""
    parts = []
    if s1 is not None:
        parts.append(preprocess_s1(s1))
    if s2 is not None:
        parts.append(preprocess_s2(s2))
    if not parts:
        raise ValueError("prepare_input needs s1 and/or s2")
    return np.ascontiguousarray(np.concatenate(parts, axis=0))


def in_channels(modality: str) -> int:
    """Number of model input channels for a modality: s1=2, s2=13, s1s2=15."""
    table = {"s1": N_S1, "s2": N_S2, "s1s2": N_S1 + N_S2}
    if modality not in table:
        raise ValueError(f"unknown modality {modality!r}; choose from {MODALITIES}")
    return table[modality]
