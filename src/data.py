"""Sen1Floods11 hand-labeled dataset."""
import os

import numpy as np
import pandas as pd

from .io_utils import read_tif
from .preprocess import prepare_input, prepare_label

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",  # held-out country: tests generalisation
}


def list_chips(root: str, split: str) -> list:
    csv = os.path.join(root, "splits", "flood_handlabeled", SPLIT_FILES[split])
    df = pd.read_csv(csv, header=None)
    return [str(f).replace("_S1Hand.tif", "") for f in df[0]]


def load_chip(root: str, chip_id: str, modality: str):
    base = os.path.join(root, "data", "flood_events", "HandLabeled")
    s1 = read_tif(os.path.join(base, "S1Hand", f"{chip_id}_S1Hand.tif")) if "s1" in modality else None
    s2 = read_tif(os.path.join(base, "S2Hand", f"{chip_id}_S2Hand.tif")) if "s2" in modality else None
    y = read_tif(os.path.join(base, "LabelHand", f"{chip_id}_LabelHand.tif"))[0]
    return prepare_input(s1, s2), prepare_label(y)


def augment(x: np.ndarray, y: np.ndarray, crop: int, rng: np.random.Generator):
    """Random crop + 8-way dihedral flip/rotation (safe for overhead imagery)."""
    _, h, w = x.shape
    if crop and crop < h:
        i, j = rng.integers(0, h - crop + 1), rng.integers(0, w - crop + 1)
        x, y = x[:, i:i + crop, j:j + crop], y[i:i + crop, j:j + crop]
    k = int(rng.integers(0, 4))
    x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


try:
    import torch
    from torch.utils.data import Dataset

    class Sen1Floods11(Dataset):
        def __init__(self, root, split, modality="s1", crop_size=256, train=False, cache=True):
            self.root, self.modality = root, modality
            self.crop, self.train = crop_size, train
            self.ids = list_chips(root, split)
            self.rng = np.random.default_rng()
            # The hand-labeled set is small (~450 chips), so caching in RAM is cheap and fast.
            self.cache = [load_chip(root, c, modality) for c in self.ids] if cache else None

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            x, y = self.cache[i] if self.cache else load_chip(self.root, self.ids[i], self.modality)
            if self.train:
                x, y = augment(x, y, self.crop, self.rng)
            return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())

except ImportError:  # lets the numpy parts be imported without torch
    pass
