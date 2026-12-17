"""Config loading, seeding, model construction, scale promotion, AdaBN and evaluation."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from mecsafnet import MeCSAFNet

from .losses import SegmentationLoss
from .metrics import SegmentationMetrics

Config = Dict[str, Any]
BNState = Dict[str, Dict[str, torch.Tensor]]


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
    """Composite BCE(OHEM, soft) + Dice + Lovasz loss; missing keys fall back to the baseline."""
    return SegmentationLoss(
        bce_weight=float(loss_cfg.get("bce_weight", 0.3)),
        dice_weight=float(loss_cfg.get("dice_weight", 0.7)),
        lovasz_weight=float(loss_cfg.get("lovasz_weight", 0.0)),
        ohem_ratio=float(loss_cfg.get("ohem_ratio", 1.0)),
        positive_class=int(loss_cfg.get("positive_class", 1)),
        smooth=float(loss_cfg.get("dice_smooth", 1.0)),
    )


def validate_input_size(input_size: int) -> int:
    input_size = int(input_size)
    if input_size < 128 or input_size % 128 != 0:
        raise ValueError(f"data.input_size must be a positive multiple of 128, got {input_size}.")
    return input_size


def forward_logits(model: nn.Module, images: torch.Tensor, input_size: int = 128) -> torch.Tensor:
    """Scale promotion: run ``model`` at ``input_size`` and return logits at the input size.

    Images are bilinearly upsampled to ``input_size`` x ``input_size``; the logits
    are area-averaged back to the original patch size, so loss, metrics and
    pseudo-labels always live on the native 128x128 label grid.
    """
    height, width = images.shape[-2:]
    if input_size == height and input_size == width:
        return model(images)
    scaled = F.interpolate(
        images, size=(input_size, input_size), mode="bilinear", align_corners=False
    )
    logits = model(scaled)
    return F.interpolate(logits.float(), size=(height, width), mode="area")


def _bn_layers(model: nn.Module) -> Dict[str, nn.modules.batchnorm._BatchNorm]:
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    }


def snapshot_bn(model: nn.Module) -> BNState:
    """Copy BatchNorm running statistics (and momentum) so they can be restored."""
    state: BNState = {}
    for name, bn in _bn_layers(model).items():
        state[name] = {
            "running_mean": bn.running_mean.detach().clone(),
            "running_var": bn.running_var.detach().clone(),
            "num_batches_tracked": bn.num_batches_tracked.detach().clone(),
            "momentum": bn.momentum,  # type: ignore[dict-item]
        }
    return state


def restore_bn(model: nn.Module, state: BNState) -> None:
    for name, bn in _bn_layers(model).items():
        saved = state[name]
        bn.running_mean.copy_(saved["running_mean"])
        bn.running_var.copy_(saved["running_var"])
        bn.num_batches_tracked.copy_(saved["num_batches_tracked"])
        bn.momentum = saved["momentum"]  # type: ignore[assignment]


@torch.no_grad()
def adapt_bn(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    input_size: int = 128,
    amp: bool = False,
) -> int:
    """AdaBN: re-estimate BatchNorm running statistics on the images of ``loader``.

    Labels are not used. Statistics are the exact cumulative average over all
    batches (``momentum=None``); every other module stays in eval mode (no
    stochastic depth). Returns the number of BatchNorm layers adapted.
    """
    layers = _bn_layers(model)
    if not layers:
        return 0
    model.eval()
    for bn in layers.values():
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            forward_logits(model, images, input_size)
    model.eval()
    return len(layers)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: Optional[nn.Module],
    device: torch.device,
    num_classes: int,
    positive_class: int = 1,
    amp: bool = False,
    input_size: int = 128,
    adabn: bool = False,
    restore: bool = True,
) -> Dict[str, float]:
    """Metrics on ``loader``; with ``adabn`` the BN statistics are first adapted to its images.

    ``restore=True`` puts the original (source) BN statistics back afterwards.
    """
    saved = snapshot_bn(model) if adabn and restore else None
    if adabn:
        adapt_bn(model, loader, device, input_size, amp)
    model.eval()
    metrics = SegmentationMetrics(num_classes, positive_class)
    total_loss, total_items = 0.0, 0
    for images, masks, *_ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = forward_logits(model, images, input_size)
        if criterion is not None:
            total_loss += criterion(logits, masks).item() * images.shape[0]
            total_items += images.shape[0]
        metrics.update(logits.argmax(1), masks)
    if saved is not None:
        restore_bn(model, saved)
    results = metrics.compute()
    if criterion is not None:
        results["loss"] = total_loss / max(total_items, 1)
    return results


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    positive_class: int = 1,
    amp: bool = False,
    input_size: int = 128,
    adabn: bool = False,
) -> Dict[int, np.ndarray]:
    """Softmax probability of ``positive_class`` per patch (``float16 [H, W]``), labels unused."""
    saved = snapshot_bn(model) if adabn else None
    if adabn:
        adapt_bn(model, loader, device, input_size, amp)
    model.eval()
    probs: Dict[int, np.ndarray] = {}
    for images, _, _, ids in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = forward_logits(model, images, input_size)
        positive = torch.softmax(logits.float(), dim=1)[:, positive_class]
        for patch_id, prob in zip(ids.tolist(), positive.cpu().numpy()):
            probs[int(patch_id)] = prob.astype(np.float16)
    if saved is not None:
        restore_bn(model, saved)
    return probs


__all__ = [
    "adapt_bn",
    "apply_overrides",
    "build_loss",
    "build_model",
    "evaluate",
    "forward_logits",
    "load_config",
    "predict_probs",
    "restore_bn",
    "save_config",
    "set_seed",
    "snapshot_bn",
    "validate_input_size",
]
