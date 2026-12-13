"""GeoTIFF reading. Uses rasterio when available, falls back to tifffile (pure pixels, no georef)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import rasterio
except Exception:  # not installed, or its GDAL DLLs failed to load
    rasterio = None


def read_raster(path: str | Path) -> np.ndarray:
    """Read a (multi-band) GeoTIFF as an array shaped (bands, H, W) in its native dtype."""
    path = Path(path)
    if rasterio is not None:
        with rasterio.open(path) as src:
            return src.read()

    import tifffile
    arr = tifffile.imread(path)
    if arr.ndim == 2:
        arr = arr[None]
    elif arr.ndim == 3 and arr.shape[-1] < arr.shape[0] and arr.shape[-1] <= 32:
        # pixel-interleaved (H, W, bands) -> (bands, H, W)
        arr = np.moveaxis(arr, -1, 0)
    return np.ascontiguousarray(arr)
