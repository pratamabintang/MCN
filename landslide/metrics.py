"""Confusion-matrix based segmentation metrics."""

from __future__ import annotations

from typing import Dict

import torch


class SegmentationMetrics:
    """Accumulates a confusion matrix (rows = target, cols = prediction)."""

    def __init__(self, num_classes: int = 2, positive_class: int = 1) -> None:
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if not 0 <= positive_class < num_classes:
            raise ValueError("positive_class out of range.")
        self.num_classes = num_classes
        self.positive_class = positive_class
        self.confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def reset(self) -> None:
        self.confusion.zero_()

    @torch.no_grad()
    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.reshape(-1).to(torch.int64).cpu()
        target = target.reshape(-1).to(torch.int64).cpu()
        valid = (target >= 0) & (target < self.num_classes)
        index = target[valid] * self.num_classes + prediction[valid]
        self.confusion += torch.bincount(
            index, minlength=self.num_classes**2
        ).reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, float]:
        confusion = self.confusion.double()
        tp = confusion.diag()
        fp = confusion.sum(0) - tp
        fn = confusion.sum(1) - tp
        iou = tp / (tp + fp + fn).clamp(min=1)
        precision = tp / (tp + fp).clamp(min=1)
        recall = tp / (tp + fn).clamp(min=1)
        f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
        k = self.positive_class
        results = {
            "landslide_iou": iou[k].item(),
            "landslide_f1": f1[k].item(),
            "landslide_precision": precision[k].item(),
            "landslide_recall": recall[k].item(),
            "miou": iou.mean().item(),
            "pixel_accuracy": (tp.sum() / confusion.sum().clamp(min=1)).item(),
        }
        for c in range(self.num_classes):
            results[f"iou_class{c}"] = iou[c].item()
        return results


__all__ = ["SegmentationMetrics"]
