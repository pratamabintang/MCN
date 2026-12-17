"""Config loading, seeding, model construction and evaluation helpers."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from mecsafnet import MeCSAFNet

from .losses import BCEDiceLoss
from .metrics import SegmentationMetrics

Config = Dict[str, Any]


def load_config(path: str | Path) -> Config:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"Config {path} must be a YAML mapping.")
    return config


def apply_overrides(config: Config, overrides: Optional[Iterable[str]]) -> Config:
    """Apply ``key.sub=value`` overrides; values are parsed as YAML (``1e-4`` -> float)."""
    config = copy.deepcopy(config)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.sub=value.")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw)
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass
        node = config
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return config


def save_config(config: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def build_model(model_cfg: Config, num_bands: int, pretrained: Optional[bool] = None) -> MeCSAFNet:
    branch_channels: Optional[Sequence[int]] = model_cfg.get("branch_channels")
    return MeCSAFNet(
        in_channels=num_bands,
        num_classes=int(model_cfg["num_classes"]),
        variant=model_cfg.get("variant", "tiny"),
        branch_channels=branch_channels,
        rgb_indices=model_cfg.get("rgb_indices"),
        pretrained=model_cfg.get("pretrained", True) if pretrained is None else pretrained,
    )


def build_loss(loss_cfg: Config) -> nn.Module:
    name = loss_cfg.get("name", "bce_dice")
    if name != "bce_dice":
        raise ValueError(f"Unknown loss '{name}'.")
    return BCEDiceLoss(
        bce_weight=float(loss_cfg.get("bce_weight", 0.3)),
        dice_weight=float(loss_cfg.get("dice_weight", 0.7)),
        positive_class=int(loss_cfg.get("positive_class", 1)),
        smooth=float(loss_cfg.get("dice_smooth", 1.0)),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: Optional[nn.Module],
    device: torch.device,
    num_classes: int,
    positive_class: int = 1,
    amp: bool = False,
) -> Dict[str, float]:
    model.eval()
    metrics = SegmentationMetrics(num_classes, positive_class)
    total_loss, total_items = 0.0, 0
    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(images)
        if criterion is not None:
            total_loss += criterion(logits, masks).item() * images.shape[0]
            total_items += images.shape[0]
        metrics.update(logits.argmax(1), masks)
    results = metrics.compute()
    if criterion is not None:
        results["loss"] = total_loss / max(total_items, 1)
    return results


__all__ = [
    "apply_overrides",
    "build_loss",
    "build_model",
    "evaluate",
    "load_config",
    "save_config",
    "set_seed",
]
