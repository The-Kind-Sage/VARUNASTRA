"""Band normalisation shared by training and inference (pure numpy, no torch)."""
import numpy as np

IGNORE_INDEX = 255

# Sentinel-1 GRD backscatter in dB (VV, VH). Clip to a sensible range, then scale to [0, 1].
S1_CLIP = np.array([[-30.0, 0.0],    # VV
                    [-35.0, -5.0]])  # VH

# Sentinel-2 L1C reflectance x 10000, 13 bands. Scale to roughly [0, 1].
S2_SCALE = 10000.0


def norm_s1(x: np.ndarray) -> np.ndarray:
    """x: (2, H, W) VV/VH in dB, may contain NaN."""
    x = np.nan_to_num(x.astype(np.float32), nan=S1_CLIP[0, 0])
    lo, hi = S1_CLIP[:, 0, None, None], S1_CLIP[:, 1, None, None]
    return ((np.clip(x, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def norm_s2(x: np.ndarray) -> np.ndarray:
    """x: (13, H, W) reflectance x 10000."""
    x = np.nan_to_num(x.astype(np.float32), nan=0.0)
    return np.clip(x / S2_SCALE, 0.0, 1.0).astype(np.float32)


def prepare_input(s1=None, s2=None) -> np.ndarray:
    parts = []
    if s1 is not None:
        parts.append(norm_s1(s1))
    if s2 is not None:
        parts.append(norm_s2(s2))
    if not parts:
        raise ValueError("Need at least one of s1 / s2")
    return np.concatenate(parts, axis=0)


def prepare_label(y: np.ndarray) -> np.ndarray:
    """Sen1Floods11 labels: -1 = no data, 0 = not water, 1 = water."""
    y = y.astype(np.int16)
    out = np.where(y < 0, IGNORE_INDEX, y).astype(np.int64)
    return out


def in_channels(modality: str) -> int:
    return {"s1": 2, "s2": 13, "s1s2": 15}[modality]
