import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocess import IGNORE_INDEX


def build_model(arch: str, encoder: str, encoder_weights, in_ch: int, num_classes: int) -> nn.Module:
    import segmentation_models_pytorch as smp
    cls = getattr(smp, arch)
    # smp adapts pretrained RGB weights to any number of input channels.
    return cls(encoder_name=encoder, encoder_weights=encoder_weights,
               in_channels=in_ch, classes=num_classes)


class CEDiceLoss(nn.Module):
    """Weighted cross-entropy + soft Dice on the water class, ignoring no-data pixels."""

    def __init__(self, water_weight=3.0, dice_weight=1.0):
        super().__init__()
        self.register_buffer("w", torch.tensor([1.0, water_weight]))
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w, ignore_index=IGNORE_INDEX)
        valid = (target != IGNORE_INDEX).float()
        p = logits.softmax(1)[:, 1] * valid
        t = (target == 1).float() * valid
        inter = (p * t).sum()
        dice = 1 - (2 * inter + 1) / (p.sum() + t.sum() + 1)
        return ce + self.dice_weight * dice
