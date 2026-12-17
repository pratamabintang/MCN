"""Loss functions for Landslide4Sense segmentation.

``BCEDiceLoss`` (used with ``num_classes=2`` logits ``[B, 2, H, W]``):

    loss = bce_weight * BCEWithLogits(logits, one_hot(mask))
         + dice_weight * (1 - SoftDice(sigmoid(logits[:, positive_class]), mask == positive_class))

- BCE treats each of the 2 output channels as an independent sigmoid against
  one-hot targets.
- Dice uses the *same* sigmoid activation on the landslide channel, so both
  terms optimise a consistent probability. Dice is computed over the whole
  batch (not per patch), which keeps it stable when many patches contain no
  landslide pixels. Dice handles the strong class imbalance; no extra class
  weighting is applied.
- Predictions are ``logits.argmax(1)``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.3,
        dice_weight: float = 0.7,
        positive_class: int = 1,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if bce_weight < 0 or dice_weight < 0 or bce_weight + dice_weight <= 0:
            raise ValueError("Loss weights must be non-negative and not both zero.")
        if smooth <= 0:
            raise ValueError("smooth must be positive.")
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.positive_class = positive_class
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError("Expected logits [B, C, H, W] and target [B, H, W].")
        num_classes = logits.shape[1]
        if num_classes < 2 or not 0 <= self.positive_class < num_classes:
            raise ValueError("BCEDiceLoss requires >= 2 classes and a valid positive_class.")
        logits = logits.float()
        one_hot = F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).float()
        bce = F.binary_cross_entropy_with_logits(logits, one_hot)

        prob = torch.sigmoid(logits[:, self.positive_class])
        positive = one_hot[:, self.positive_class]
        intersection = (prob * positive).sum()
        dice = (2.0 * intersection + self.smooth) / (
            prob.sum() + positive.sum() + self.smooth
        )
        return self.bce_weight * bce + self.dice_weight * (1.0 - dice)


__all__ = ["BCEDiceLoss"]
