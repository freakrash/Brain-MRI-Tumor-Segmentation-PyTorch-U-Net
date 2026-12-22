"""Losses and metrics for segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_coefficient(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice on sigmoid probabilities. Shapes: (B, 1, H, W).

    One Dice per sample, averaged over the batch. `eps` keeps the ratio
    defined for a sample whose target is empty: it is 1 when the predicted
    probabilities sum to zero and falls towards 0 as that sum grows past
    `eps` (a sum equal to `eps` already gives 0.5). `hard_dice` uses the
    same limits: 1 for empty against empty, 0 for any predicted foreground
    against an empty target.
    """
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
    """Thresholded Dice for evaluation, pooled over every pixel of the batch.

    When neither the thresholded prediction nor the target has a foreground
    pixel the ratio is 0/0. It is scored 1.0: predicting nothing where there
    is nothing is correct, and it is the value `dice_coefficient` gives for
    the same input. Any predicted foreground against an empty target scores 0.

    `src/evaluate.py` treats an empty reference differently on purpose: a
    whole validation case without tumour is refused there, because it would
    add a conventional 0 or 1 to a mean over patients.
    """
    pred = (torch.sigmoid(logits) > thresh).float()
    num = 2 * (pred * target).sum()
    den = pred.sum() + target.sum()
    if den.item() == 0:
        return 1.0
    return (num / den).item()
