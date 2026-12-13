"""Torch-free tests: preprocessing, split listing, chip loading, augmentation, metrics.

Writes a tiny fake Sen1Floods11 tree with tifffile in a temp dir, so no download is needed.
Run directly (python tests/test_data_and_metrics.py) or with pytest.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import augment, chip_path, list_chips, load_chip, optical_dropout  # noqa: E402
from src.metrics import MetricAccumulator, compute_metrics, confusion_matrix  # noqa: E402
from src.preprocess import (IGNORE_INDEX, in_channels, prepare_input, preprocess_label,  # noqa: E402
                            preprocess_s1, preprocess_s2)

CHIPS = ["Ghana_103272", "India_1234"]
H = W = 64


def make_fake_dataset(root: Path) -> None:
    rng = np.random.default_rng(0)
    for cid in CHIPS:
        s1 = rng.uniform(-40, 5, (2, H, W)).astype(np.float32)
        s1[0, 0, 0] = np.nan
        s2 = rng.uniform(0, 12000, (13, H, W)).astype(np.float32)
        lab = rng.choice([-1, 0, 1], size=(H, W)).astype(np.int16)
        for kind, arr in (("S1Hand", s1), ("S2Hand", s2), ("LabelHand", lab)):
            p = chip_path(root, cid, kind)
            p.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(p, arr, photometric="minisblack", planarconfig="separate")
    split_dir = root / "splits" / "flood_handlabeled"
    split_dir.mkdir(parents=True, exist_ok=True)
    rows = "".join(f"{c}_S1Hand.tif,{c}_LabelHand.tif\n" for c in CHIPS)
    for name in ("flood_train_data.csv", "flood_valid_data.csv", "flood_test_data.csv",
                 "flood_bolivia_data.csv"):
        (split_dir / name).write_text(rows)


def test_preprocess():
    s1 = np.array([[[np.nan, -40.0, -15.0, 5.0]], [[np.nan, -40.0, -20.0, 0.0]]], np.float32)
    out = preprocess_s1(s1)
    assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1
    np.testing.assert_allclose(out[0, 0], [0.0, 0.0, 0.5, 1.0], atol=1e-6)  # VV [-30, 0]
    # VH range [-35, -5]; NaN is filled with -30 dB -> (−30+35)/30 = 1/6
    np.testing.assert_allclose(out[1, 0], [1 / 6, 0.0, 0.5, 1.0], atol=1e-6)

    s2 = np.full((13, 2, 2), 5000, np.float32)
    s2[0, 0, 0], s2[1, 0, 0] = np.nan, 20000
    out2 = preprocess_s2(s2)
    assert out2[0, 0, 0] == 0 and out2[1, 0, 0] == 1 and np.isclose(out2[2, 1, 1], 0.5)

    lab = preprocess_label(np.array([[-1, 0, 1]], np.int16))
    assert lab.dtype == np.int64 and lab.tolist() == [[IGNORE_INDEX, 0, 1]]

    assert prepare_input(s1=s1).shape[0] == 2
    assert prepare_input(s1=np.full((2, 2, 2), -10, np.float32), s2=s2).shape == (15, 2, 2)
    assert (in_channels("s1"), in_channels("s2"), in_channels("s1s2")) == (2, 13, 15)


def test_list_and_load():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_fake_dataset(root)
        assert list_chips(root, "train") == CHIPS
        assert list_chips(root, "bolivia") == CHIPS
        for modality, c in (("s1", 2), ("s2", 13), ("s1s2", 15)):
            x, y = load_chip(root, CHIPS[0], modality)
            assert x.shape == (c, H, W) and x.dtype == np.float32
            assert y.shape == (H, W) and y.dtype == np.int64
            assert np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
            assert set(np.unique(y)) <= {0, 1, IGNORE_INDEX}


def test_augment():
    rng = np.random.default_rng(1)
    x = rng.random((2, 64, 64)).astype(np.float32)
    y = (x[0] > 0.5).astype(np.int64)  # label tied to the input so we can check alignment
    for _ in range(20):
        xa, ya = augment(x, y, crop_size=32, rng=rng)
        assert xa.shape == (2, 32, 32) and ya.shape == (32, 32)
        assert xa.flags["C_CONTIGUOUS"] and ya.flags["C_CONTIGUOUS"]
        assert np.array_equal(ya, (xa[0] > 0.5).astype(np.int64))
    xa, ya = augment(x, y, crop_size=128, rng=rng)  # crop larger than image: no crop
    assert xa.shape == (2, 64, 64)


def test_optical_dropout():
    rng = np.random.default_rng(2)
    x = rng.random((15, 64, 64)).astype(np.float32)
    x0 = x.copy()
    zeroed = clouded = 0
    for _ in range(30):
        xd = optical_dropout(x, rng)
        assert xd.shape == x.shape and xd.dtype == np.float32
        assert np.array_equal(xd[:2], x[:2])                       # radar never touched
        assert not np.array_equal(xd[2:], x[2:])                   # optical always degraded
        assert xd.min() >= 0 and xd.max() <= 1
        if (xd[2:] == 0).all():
            zeroed += 1
        else:
            clouded += 1
    assert zeroed and clouded                                      # both modes occur
    assert np.array_equal(x, x0)                                   # input not modified in place


def test_metrics():
    target = np.array([0, 0, 1, 1, 1, IGNORE_INDEX])
    pred = np.array([0, 1, 1, 1, 0, 1])
    cm = confusion_matrix(pred, target)
    assert cm.tolist() == [[1, 1], [1, 2]]
    m = compute_metrics(cm)
    assert np.isclose(m["water_iou"], 2 / 4)
    assert np.isclose(m["water_f1"], 4 / 6)
    assert np.isclose(m["precision"], 2 / 3) and np.isclose(m["recall"], 2 / 3)
    assert np.isclose(m["miou"], (1 / 3 + 2 / 4) / 2)
    assert np.isclose(m["accuracy"], 3 / 5) and m["n_pixels"] == 5

    acc = MetricAccumulator()
    acc.update(pred[:3], target[:3])
    acc.update(pred[3:], target[3:])
    assert acc.cm.tolist() == cm.tolist()
    assert compute_metrics(np.array([[5, 0], [0, 0]]))["water_iou"] == 0.0  # no water: defined as 0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"All {len(tests)} tests passed.")
