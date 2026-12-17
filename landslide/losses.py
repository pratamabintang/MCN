"""Loss functions for Landslide4Sense segmentation.

``SegmentationLoss`` (used with ``num_classes=2`` logits ``[B, 2, H, W]``)::

    loss = bce_weight    * OHEM( soft BCEWithLogits(logits, [1 - s, s]) )
         + dice_weight   * (1 - SoftDice(sigmoid(logits[:, positive_class]), s))
         + lovasz_weight * LovaszSoftmax(softmax(logits), mask)

where ``mask`` is the hard label map (``ignore_index`` pixels are excluded from
every term) and ``s`` is the soft landslide target (equal to the mask for real
labels, the predicted probability for soft pseudo-labels).

- BCE treats each of the 2 output channels as an independent sigmoid against
  (soft) one-hot targets. With soft pseudo-labels this is the soft
  cross-entropy that tolerates label noise.
- OHEM: only the ``ohem_ratio`` fraction of valid pixels with the highest BCE
  is averaged (``1.0`` = plain mean, no mining).
- Dice uses the sigmoid of the landslide channel and is computed over the whole
  batch, which keeps it stable when many patches contain no landslide.
- Lovasz-Softmax (Berman et al., CVPR 2018) is a convex surrogate of the
  Jaccard loss over the softmax probabilities, averaged over the classes
  present in the batch. It matches ``argmax`` predictions.
- Predictions are ``logits.argmax(1)``.

``BCEDiceLoss`` is kept as an alias for backward compatibility
(``lovasz_weight=0``, ``ohem_ratio=1``).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = 255


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Gradient of the Lovasz extension w.r.t. sorted errors."""
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union
    if gt_sorted.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


def lovasz_softmax_flat(probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Lovasz-Softmax over ``probs [P, C]`` and ``labels [P]`` (classes present only)."""
    if probs.numel() == 0:
        return probs.sum() * 0.0
    losses = []
    for c in range(probs.shape[1]):
        foreground = (labels == c).float()
        if foreground.sum() == 0:
            continue
        errors = (foreground - probs[:, c]).abs()
        errors_sorted, permutation = torch.sort(errors, 0, descending=True)
        losses.append(torch.dot(errors_sorted, lovasz_grad(foreground[permutation])))
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


class SegmentationLoss(nn.Module):
    def __init__(
        self,
        bce_weight: float = 0.3,
        dice_weight: float = 0.7,
        lovasz_weight: float = 0.0,
        ohem_ratio: float = 1.0,
        positive_class: int = 1,
        smooth: float = 1.0,
        ignore_index: int = IGNORE_INDEX,
    ) -> None:
        super().__init__()
        weights = (bce_weight, dice_weight, lovasz_weight)
        if min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("Loss weights must be non-negative and not all zero.")
        if not 0.0 < ohem_ratio <= 1.0:
            raise ValueError("ohem_ratio must be in (0, 1].")
        if smooth <= 0:
            raise ValueError("smooth must be positive.")
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.lovasz_weight = float(lovasz_weight)
        self.ohem_ratio = float(ohem_ratio)
        self.positive_class = int(positive_class)
        self.smooth = float(smooth)
        self.ignore_index = int(ignore_index)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        soft_target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError("Expected logits [B, C, H, W] and target [B, H, W].")
        num_classes = logits.shape[1]
        if num_classes != 2 or not 0 <= self.positive_class < num_classes:
            raise ValueError("SegmentationLoss requires 2 classes and a valid positive_class.")
        logits = logits.float()
        target = target.long()
        valid = target != self.ignore_index
        hard = torch.where(valid, target, torch.zeros_like(target))
        if soft_target is None:
            soft = (hard == self.positive_class).float()
        else:
            soft = soft_target.float().clamp(0.0, 1.0)
        valid_f = valid.float()
        n_valid = int(valid.sum().item())
        loss = logits.sum() * 0.0
        if n_valid == 0:
            return loss

        if self.bce_weight > 0:
            # Soft one-hot targets: positive channel -> s, the other channel -> 1 - s.
            targets = torch.stack(
                [1.0 - soft, soft] if self.positive_class == 1 else [soft, 1.0 - soft], dim=1
            )
            pixel = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(1)
            pixel = pixel[valid]
            if self.ohem_ratio < 1.0:
                keep = max(1, int(math.ceil(self.ohem_ratio * pixel.numel())))
                pixel = torch.topk(pixel, keep, sorted=False).values
            loss = loss + self.bce_weight * pixel.mean()

        if self.dice_weight > 0:
            prob = torch.sigmoid(logits[:, self.positive_class]) * valid_f
            positive = soft * valid_f
            intersection = (prob * positive).sum()
            dice = (2.0 * intersection + self.smooth) / (
                prob.sum() + positive.sum() + self.smooth
            )
            loss = loss + self.dice_weight * (1.0 - dice)

        if self.lovasz_weight > 0:
            probs = torch.softmax(logits, dim=1).permute(0, 2, 3, 1).reshape(-1, num_classes)
            flat_valid = valid.reshape(-1)
            loss = loss + self.lovasz_weight * lovasz_softmax_flat(
                probs[flat_valid], hard.reshape(-1)[flat_valid]
            )
        return loss


BCEDiceLoss = SegmentationLoss

__all__ = ["BCEDiceLoss", "IGNORE_INDEX", "SegmentationLoss", "lovasz_softmax_flat"]
