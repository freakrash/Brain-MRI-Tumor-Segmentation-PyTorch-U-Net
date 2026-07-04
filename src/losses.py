"""Losses and metrics for segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_coefficient(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice on sigmoid probabilities. Shapes: (B, 1, H, W)."""
    probs = torch.sigmoid(logits)
    num = 2 * (probs * target).sum(dim=(1, 2, 3))
    den = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((num + eps) / (den + eps)).mean()


class DiceBCELoss(nn.Module):
    """Combined Dice + BCE — standard for class-imbalanced medical segmentation."""

    def __init__(self, dice_weight: float = 0.5):
        super().__init__()
        self.w = dice_weight

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        dice = 1 - dice_coefficient(logits, target)
        return self.w * dice + (1 - self.w) * bce


@torch.no_grad()
def hard_dice(logits: torch.Tensor, target: torch.Tensor, thresh: float = 0.5) -> float:
    """Thresholded Dice for evaluation."""
    pred = (torch.sigmoid(logits) > thresh).float()
    num = 2 * (pred * target).sum()
    den = pred.sum() + target.sum()
    return (num / den.clamp(min=1e-6)).item()
