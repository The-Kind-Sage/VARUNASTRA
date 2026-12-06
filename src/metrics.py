"""Confusion-matrix based segmentation metrics (numpy)."""
import numpy as np

from .preprocess import IGNORE_INDEX


class SegMetrics:
    def __init__(self, num_classes: int = 2):
        self.n = num_classes
        self.cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray):
        valid = target != IGNORE_INDEX
        p, t = pred[valid].astype(np.int64), target[valid].astype(np.int64)
        self.cm += np.bincount(t * self.n + p, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self) -> dict:
        tp = np.diag(self.cm).astype(np.float64)
        fp = self.cm.sum(0) - tp
        fn = self.cm.sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        prec = tp / np.maximum(tp + fp, 1)
        rec = tp / np.maximum(tp + fn, 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        return {
            "water_iou": float(iou[1]),
            "water_f1": float(f1[1]),
            "water_precision": float(prec[1]),
            "water_recall": float(rec[1]),
            "miou": float(iou.mean()),
            "accuracy": float(tp.sum() / max(self.cm.sum(), 1)),
        }
