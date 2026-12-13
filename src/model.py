"""Model builder (segmentation_models_pytorch) and the CE + Dice loss."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocess import IGNORE_INDEX


def build_model(arch: str = "Unet", encoder: str = "resnet34", encoder_weights: str | None = "imagenet",
                in_ch: int = 2, num_classes: int = 2) -> nn.Module:
    """Any smp architecture by name (Unet, UnetPlusPlus, DeepLabV3Plus, ...).

    With in_ch != 3, smp adapts the pretrained first conv to the 2/13/15 input channels
    (it reuses/cycles the RGB filters and rescales them), so ImageNet weights still help.
    """
    cls = getattr(smp, arch)
    return cls(encoder_name=encoder, encoder_weights=encoder_weights,
               in_channels=in_ch, classes=num_classes)


class FloodLoss(nn.Module):
    """Weighted cross-entropy (weights [1, water_class_weight]) + soft Dice on the water class.

    Pixels labelled IGNORE_INDEX (no data) are excluded from both terms.
    """

    def __init__(self, water_class_weight: float = 3.0, dice_weight: float = 1.0,
                 ignore_index: int = IGNORE_INDEX, eps: float = 1.0):
        super().__init__()
        self.register_buffer("class_weights", torch.tensor([1.0, float(water_class_weight)]))
        self.dice_weight, self.ignore_index, self.eps = dice_weight, ignore_index, eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.float()  # loss in fp32 even under autocast
        valid = target != self.ignore_index
        if not valid.any():  # all-nodata batch: CE would be NaN
            return logits.sum() * 0.0
        ce = F.cross_entropy(logits, target, weight=self.class_weights, ignore_index=self.ignore_index)

        p_water = logits.softmax(dim=1)[:, 1]
        v = valid.float()
        t = (target == 1).float() * v
        inter = (p_water * t).sum()
        denom = (p_water * v).sum() + t.sum()
        dice = 1.0 - (2.0 * inter + self.eps) / (denom + self.eps)
        return ce + self.dice_weight * dice
