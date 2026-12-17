"""Train MeCSAFNet on Landslide4Sense (12-band spectral + 2-band terrain branches).

Example (Colab)::

    python train.py --config configs/landslide4sense.yaml \
        --data-root /content/Landslide4Sense \
        --output-dir /content/drive/MyDrive/mecsafnet_runs

Outputs in ``<output_dir>/<run_name>/``: ``config.yaml`` (resolved), ``norm_stats.json``,
``history.csv``, ``last.pt`` (every epoch, used by ``--resume``) and ``best.pt``
(best validation ``train.selection_metric``).
"""

from __future__ import annotations

import argparse
import csv
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from landslide.data import (
    Landslide4SenseDataset,
    compute_norm_stats,
    find_dataset_root,
    list_patch_ids,
    load_blacklist,
    load_norm_stats,
    save_norm_stats,
)
from landslide.engine import (
    apply_overrides,
    build_loss,
    build_model,
    evaluate,
    load_config,
    save_config,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/landslide4sense.yaml")
    parser.add_argument("--data-root", help="Override data.root.")
    parser.add_argument("--output-dir", help="Override output_dir.")
    parser.add_argument("--run-name", help="Override run_name.")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        help="Resume from a checkpoint path, or 'auto' (= <run dir>/last.pt if present).",
    )
    parser.add_argument(
        "--override", nargs="*", default=[], help="Extra overrides, e.g. train.epochs=5"
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Debug: limit batches per epoch (smoke tests only).",
    )
    return parser.parse_args()


def lr_lambda_factory(total_steps: int, warmup_steps: int, min_ratio: float):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    shortcuts: List[str] = []
    if args.data_root:
        shortcuts.append(f"data.root={args.data_root}")
    if args.output_dir:
        shortcuts.append(f"output_dir={args.output_dir}")
    if args.run_name:
        shortcuts.append(f"run_name={args.run_name}")
    cfg = apply_overrides(cfg, shortcuts + list(args.override))

    data_cfg, model_cfg, train_cfg = cfg["data"], cfg["model"], cfg["train"]
    seed = int(cfg.get("seed", 42))
    set_seed(seed, bool(train_cfg.get("deterministic", False)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    resume_path = None
    if args.resume == "auto":
        candidate = run_dir / "last.pt"
        resume_path = candidate if candidate.is_file() else None
    elif args.resume:
        resume_path = Path(args.resume)

    # ---------------- data ----------------
    root = find_dataset_root(data_cfg["root"])
    num_bands = int(data_cfg.get("num_bands", 14))
    train_split, val_split = data_cfg.get("train_split", "train"), data_cfg.get("val_split", "val")
    all_train_ids = list_patch_ids(root, train_split)
    blacklist_removed: List[int] = []
    if data_cfg.get("use_blacklist", True):
        blacklist_path = root / data_cfg.get("blacklist_file", "blacklist.txt")
        if blacklist_path.is_file():
            blacklist = load_blacklist(blacklist_path)
            blacklist_removed = [i for i in all_train_ids if i in blacklist]
        else:
            print(f"[warn] blacklist enabled but {blacklist_path} not found; nothing removed.")
    removed_set = set(blacklist_removed)
    train_ids = [i for i in all_train_ids if i not in removed_set]
    print(
        f"Data root: {root}\nTrain patches: {len(all_train_ids)} -> {len(train_ids)} "
        f"after blacklist ({len(blacklist_removed)} removed)"
    )

    norm_path = run_dir / "norm_stats.json"
    if data_cfg.get("norm_stats_file"):
        norm_stats = load_norm_stats(data_cfg["norm_stats_file"])
    elif norm_path.is_file() and resume_path is not None:
        norm_stats = load_norm_stats(norm_path)
    else:
        print("Computing per-band normalisation statistics on the train split...")
        norm_stats = compute_norm_stats(
            root, train_split, train_ids, data_cfg.get("image_key", "img"), num_bands
        )
    save_norm_stats(norm_stats, norm_path)

    common = dict(
        norm_stats=norm_stats,
        image_key=data_cfg.get("image_key", "img"),
        mask_key=data_cfg.get("mask_key", "mask"),
        num_bands=num_bands,
    )
    train_set = Landslide4SenseDataset(
        root, train_split, ids=train_ids, augment=bool(data_cfg.get("augment", True)),
        seed=seed, **common,
    )
    val_set = Landslide4SenseDataset(root, val_split, **common)
    print(f"Val patches: {len(val_set)}")

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 2))
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader_kwargs: Dict[str, Any] = dict(
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_set) > batch_size,  # avoid BatchNorm on a size-1 last batch
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **loader_kwargs)

    # ---------------- model / optim ----------------
    model = build_model(model_cfg, num_bands).to(device)
    criterion = build_loss(cfg["loss"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"])
    )
    epochs = int(train_cfg["epochs"])
    steps_per_epoch = len(train_loader)
    if args.max_train_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_train_batches)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda_factory(
            total_steps=epochs * steps_per_epoch,
            warmup_steps=int(float(train_cfg.get("warmup_epochs", 0)) * steps_per_epoch),
            min_ratio=float(train_cfg.get("min_lr", 0.0)) / float(train_cfg["lr"]),
        ),
    )
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = train_cfg.get("grad_clip")
    selection_metric = train_cfg.get("selection_metric", "landslide_f1")
    num_classes = int(model_cfg["num_classes"])
    positive_class = int(cfg["loss"].get("positive_class", 1))

    start_epoch, best_score = 1, -math.inf
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_score"])
        print(f"Resumed from {resume_path} at epoch {start_epoch} (best {best_score:.4f})")

    cfg["_runtime"] = {
        "resolved_data_root": str(root),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "train_patches": len(train_ids),
        "val_patches": len(val_set),
        "blacklist_removed": len(blacklist_removed),
        "blacklist_removed_ids": blacklist_removed,
    }
    save_config(cfg, run_dir / "config.yaml")

    history_path = run_dir / "history.csv"
    fields = [
        "epoch", "lr", "train_loss", "val_loss", "landslide_iou", "landslide_f1",
        "landslide_precision", "landslide_recall", "miou", "pixel_accuracy", "seconds",
    ]
    if not history_path.is_file() or start_epoch == 1:
        with open(history_path, "w", newline="") as handle:
            csv.writer(handle).writerow(fields)

    # ---------------- loop ----------------
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        start = time.time()
        running, seen = 0.0, 0
        for step, (images, masks, _) in enumerate(train_loader):
            if args.max_train_batches and step >= args.max_train_batches:
                break
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits = model(images)
            loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            if grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * images.shape[0]
            seen += images.shape[0]
        train_loss = running / max(seen, 1)

        val = evaluate(model, val_loader, criterion, device, num_classes, positive_class, use_amp)
        elapsed = time.time() - start
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{epochs} | lr {lr:.2e} | train {train_loss:.4f} | "
            f"val {val['loss']:.4f} | IoU {val['landslide_iou']:.4f} | "
            f"F1 {val['landslide_f1']:.4f} | P {val['landslide_precision']:.4f} | "
            f"R {val['landslide_recall']:.4f} | mIoU {val['miou']:.4f} | {elapsed:.0f}s"
        )
        with open(history_path, "a", newline="") as handle:
            csv.writer(handle).writerow(
                [epoch, lr, train_loss, val["loss"]]
                + [val[k] for k in fields[4:10]]
                + [round(elapsed, 1)]
            )

        score = val[selection_metric]
        improved = score > best_score
        if improved:
            best_score = score
        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_score": best_score,
            "val_metrics": val,
            "config": cfg,
            "norm_stats": norm_stats,
        }
        torch.save(checkpoint, run_dir / "last.pt")
        if improved:
            torch.save(checkpoint, run_dir / "best.pt")
            print(f"  -> new best {selection_metric} = {best_score:.4f}, saved best.pt")

    print(f"Done. Best val {selection_metric}: {best_score:.4f}. Run dir: {run_dir}")


if __name__ == "__main__":
    main()
