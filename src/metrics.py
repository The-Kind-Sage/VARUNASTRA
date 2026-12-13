"""Confusion-matrix segmentation metrics (numpy only). Class 1 = water."""
from __future__ import annotations

import numpy as np

from .preprocess import IGNORE_INDEX


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int = 2,
                     ignore_index: int = IGNORE_INDEX) -> np.ndarray:
    """cm[true, pred] counts over pixels where target != ignore_index."""
    pred, target = np.asarray(pred).ravel(), np.asarray(target).ravel()
    keep = target != ignore_index
    idx = num_classes * target[keep].astype(np.int64) + pred[keep].astype(np.int64)
    return np.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0  # undefined ratios (e.g. no water anywhere) reported as 0


def compute_metrics(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=np.float64)
    tp, fp, fn = cm[1, 1], cm[0, 1], cm[1, 0]
    ious = [_div(cm[c, c], cm[c, :].sum() + cm[:, c].sum() - cm[c, c]) for c in range(cm.shape[0])]
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    return {
        "water_iou": ious[1],
        "water_f1": _div(2 * tp, 2 * tp + fp + fn),
        "precision": precision,
        "recall": recall,
        "miou": float(np.mean(ious)),
        "accuracy": _div(np.trace(cm), cm.sum()),
        "n_pixels": int(cm.sum()),
    }


class MetricAccumulator:
    """Accumulate a confusion matrix over batches, then compute metrics once."""

    def __init__(self, num_classes: int = 2, ignore_index: int = IGNORE_INDEX):
        self.num_classes, self.ignore_index = num_classes, ignore_index
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        self.cm += confusion_matrix(pred, target, self.num_classes, self.ignore_index)

    def compute(self) -> dict:
        return compute_metrics(self.cm)
