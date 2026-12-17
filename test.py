"""Evaluate a trained MeCSAFNet checkpoint on a Landslide4Sense split.

Example (Colab)::

    python test.py --checkpoint /content/drive/MyDrive/mecsafnet_runs/mecsafnet_tiny_l4s/best.pt \
        --split test --data-root /content/Landslide4Sense

Uses the config and normalisation statistics stored in the checkpoint
(``data.norm_mode``: train statistics, or the split's own statistics for
``per_split``), the same scale promotion (``data.input_size``) and, when
``model.adabn`` is on, BatchNorm statistics re-estimated on the split's images.
No blacklist filtering is applied during evaluation. Metrics are printed and
written to ``<checkpoint dir>/metrics_<split>.json`` (or ``--output``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from landslide.data import Landslide4SenseDataset, find_dataset_root, norm_stats_for_split
from landslide.engine import build_loss, build_model, evaluate, validate_input_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", help="train / val / test")
    parser.add_argument("--data-root", help="Override the data root stored in the checkpoint.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--output", help="Path of the metrics JSON file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint)
    # Own trusted checkpoint (contains config / metrics dicts), hence weights_only=False.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint["config"]
    data_cfg, model_cfg, train_cfg = cfg["data"], cfg["model"], cfg["train"]
    num_bands = int(data_cfg.get("num_bands", 14))

    root = find_dataset_root(args.data_root or data_cfg["root"])
    image_key = data_cfg.get("image_key", "img")
    norm_stats = norm_stats_for_split(checkpoint["norm_stats"], args.split, root, image_key, num_bands)
    dataset = Landslide4SenseDataset(
        root,
        args.split,
        norm_stats=norm_stats,
        augment=False,
        image_key=image_key,
        mask_key=data_cfg.get("mask_key", "mask"),
        num_bands=num_bands,
    )
    num_workers = args.num_workers if args.num_workers is not None else int(data_cfg.get("num_workers", 2))
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_model(model_cfg, num_bands, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    results = evaluate(
        model,
        loader,
        build_loss(cfg["loss"]),
        device,
        int(model_cfg["num_classes"]),
        int(cfg["loss"].get("positive_class", 1)),
        amp=bool(train_cfg.get("amp", True)),
        input_size=validate_input_size(data_cfg.get("input_size", 128)),
        adabn=bool(model_cfg.get("adabn", False)),
    )
    results.update(
        {
            "split": args.split,
            "num_patches": len(dataset),
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "checkpoint_round": int(checkpoint.get("round", 0)),
            "norm_mode": checkpoint["norm_stats"].get("mode", "train"),
            "data_root": str(root),
        }
    )
    print(f"Results on '{args.split}' ({len(dataset)} patches):")
    for key, value in results.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    output = Path(args.output) if args.output else checkpoint_path.parent / f"metrics_{args.split}.json"
    output.write_text(json.dumps(results, indent=2))
    print(f"Saved metrics to {output}")


if __name__ == "__main__":
    main()
