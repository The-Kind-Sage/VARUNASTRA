"""GeoTIFF reading. Uses rasterio when installed, tifffile as a fallback."""
import numpy as np

try:
    import rasterio
except ImportError:  # pragma: no cover
    rasterio = None


def read_tif(path: str) -> np.ndarray:
    """Return array shaped (bands, H, W)."""
    if rasterio is not None:
        with rasterio.open(path) as src:
            return src.read()
    import tifffile
    a = tifffile.imread(path)
    if a.ndim == 2:
        a = a[None]
    elif a.shape[-1] < a.shape[0]:  # (H, W, C) -> (C, H, W)
        a = np.moveaxis(a, -1, 0)
    return a
