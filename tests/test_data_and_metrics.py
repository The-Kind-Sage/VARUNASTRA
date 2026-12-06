"""Torch-free checks of the data layer and metrics on a fake Sen1Floods11 layout.

    python tests/test_data_and_metrics.py
"""
import os
import sys
import tempfile

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import augment, list_chips, load_chip  # noqa: E402
from src.metrics import SegMetrics  # noqa: E402
from src.preprocess import IGNORE_INDEX, norm_s1  # noqa: E402


def make_fake_dataset(root, ids):
    base = os.path.join(root, "data", "flood_events", "HandLabeled")
    for sub in ("S1Hand", "S2Hand", "LabelHand"):
        os.makedirs(os.path.join(base, sub), exist_ok=True)
    rng = np.random.default_rng(0)
    for cid in ids:
        s1 = rng.uniform(-40, 5, (2, 512, 512)).astype(np.float32)
        s1[0, :4, :4] = np.nan
        tifffile.imwrite(os.path.join(base, "S1Hand", f"{cid}_S1Hand.tif"), s1)
        tifffile.imwrite(os.path.join(base, "S2Hand", f"{cid}_S2Hand.tif"),
                         rng.integers(0, 12000, (13, 512, 512)).astype(np.uint16))
        lab = rng.integers(-1, 2, (512, 512)).astype(np.int16)
        tifffile.imwrite(os.path.join(base, "LabelHand", f"{cid}_LabelHand.tif"), lab)
    os.makedirs(os.path.join(root, "splits", "flood_handlabeled"))
    with open(os.path.join(root, "splits", "flood_handlabeled", "flood_train_data.csv"), "w") as f:
        for cid in ids:
            f.write(f"{cid}_S1Hand.tif,{cid}_LabelHand.tif\n")


def main():
    with tempfile.TemporaryDirectory() as root:
        ids = ["Ghana_103272", "India_1018327"]
        make_fake_dataset(root, ids)
        assert list_chips(root, "train") == ids

        for modality, ch in (("s1", 2), ("s2", 13), ("s1s2", 15)):
            x, y = load_chip(root, ids[0], modality)
            assert x.shape == (ch, 512, 512) and x.dtype == np.float32, (modality, x.shape)
            assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
            assert set(np.unique(y)) <= {0, 1, IGNORE_INDEX}

        xa, ya = augment(x, y, 256, np.random.default_rng(1))
        assert xa.shape == (15, 256, 256) and ya.shape == (256, 256)

    assert np.allclose(norm_s1(np.array([[[-30.0]], [[-5.0]]])), [[[0.0]], [[1.0]]])

    m = SegMetrics(2)
    target = np.array([[1, 1, 0, IGNORE_INDEX]])
    pred = np.array([[1, 0, 0, 1]])
    m.update(pred, target)
    r = m.compute()
    assert abs(r["water_iou"] - 0.5) < 1e-9, r          # tp=1, fn=1, fp=0 (ignored px skipped)
    assert abs(r["water_precision"] - 1.0) < 1e-9
    assert abs(r["accuracy"] - 2 / 3) < 1e-9
    print("all checks passed")


if __name__ == "__main__":
    main()
