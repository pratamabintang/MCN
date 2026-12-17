"""Train MeCSAFNet on Landslide4Sense with progressive pseudo-label refinement.

Pipeline (all parts configurable in ``configs/landslide4sense.yaml``):

- Round 0: supervised training on the train split (blacklist removed).
- Rounds 1..R (``pseudo.enabled``): the best model of round ``i`` predicts the
  unlabelled target splits (``pseudo.target_splits``; their masks are never
  read), pixels with predicted-class probability ``>= pseudo.threshold`` become
  pseudo-labels (others ignored), and round ``i + 1`` trains on train + target.
  Source and target batches are forwarded separately, so BatchNorm normalises
  each domain with its own batch statistics.
- Separated normalisation (``data.norm_mode: per_split``), spectral-only
  augmentation, scale promotion (``data.input_size``), OHEM/Lovasz/soft-BCE
  losses and AdaBN evaluation (``model.adabn``).

Example (Colab)::

    python train.py --config configs/landslide4sense.yaml --resume

Outputs in ``<output_dir>/<run_name>/``: ``config.yaml`` (resolved),
``norm_stats.json``, ``summary.json`` and one ``round_<k>/`` folder per round with
``history.csv``, ``best.pt`` (weights + metadata, best val
``train.selection_metric``), ``last.pt`` (full state for ``--resume``; deleted
once the round is complete), ``pseudo_<split>.npz`` (pseudo-labels for the next
round) and ``done.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from landslide.data import (
    Landslide4SenseDataset,
    compute_norm_stats,
    find_dataset_root,
    list_patch_ids,
    load_blacklist,
    load_norm_stats,
    norm_stats_for_split,
    resolve_split_dir,
    save_norm_stats,
    wrap_norm_stats,
)
from landslide.engine import (
    apply_overrides,
    build_loss,
    build_model,
    evaluate,
    forward_logits,
    load_config,
    predict_probs,
    save_config,
    set_seed,
    validate_input_size,
)

HISTORY_FIELDS = [
    "epoch", "lr", "train_loss", "target_loss", "val_loss", "landslide_iou", "landslide_f1",
    "landslide_precision", "landslide_recall", "miou", "pixel_accuracy", "seconds",
]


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
        help="Resume from a checkpoint path, or 'auto' (= first unfinished round of the run).",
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


def split_exists(root: Path, split: str) -> bool:
    try:
        resolve_split_dir(root, "images", split)
    except FileNotFoundError:
        return False
    return True


def save_pseudo(probs: Dict[int, np.ndarray], path: Path) -> None:
    ids = sorted(probs)
    np.savez_compressed(path, ids=np.asarray(ids, dtype=np.int64), probs=np.stack([probs[i] for i in ids]))


def load_pseudo(path: Path) -> Dict[int, np.ndarray]:
    with np.load(path) as data:
        return {int(i): p for i, p in zip(data["ids"], data["probs"])}


def cycle(loader: DataLoader) -> Iterator[Any]:
    while True:
        for batch in loader:
            yield batch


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
    pseudo_cfg: Dict[str, Any] = cfg.get("pseudo") or {}
    seed = int(cfg.get("seed", 42))
    set_seed(seed, bool(train_cfg.get("deterministic", False)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(cfg["output_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---------------- rounds / resume ----------------
    pseudo_enabled = bool(pseudo_cfg.get("enabled", False))
    total_rounds = 1 + (int(pseudo_cfg.get("rounds", 0)) if pseudo_enabled else 0)
    start_round, resume_path = 0, None
    if args.resume == "auto":
        while start_round < total_rounds and (run_dir / f"round_{start_round}" / "done.json").is_file():
            start_round += 1
        if start_round < total_rounds:
            candidate = run_dir / f"round_{start_round}" / "last.pt"
            resume_path = candidate if candidate.is_file() else None
    elif args.resume:
        resume_path = Path(args.resume)
        start_round = int(torch.load(resume_path, map_location="cpu", weights_only=False).get("round", 0))
    resuming = args.resume is not None
    if start_round >= total_rounds:
        print(f"All {total_rounds} round(s) already done in {run_dir}.")
        return

    # ---------------- data ----------------
    root = find_dataset_root(data_cfg["root"])
    num_bands = int(data_cfg.get("num_bands", 14))
    image_key = data_cfg.get("image_key", "img")
    train_split, val_split = data_cfg.get("train_split", "train"), data_cfg.get("val_split", "val")
    test_split = data_cfg.get("test_split", "test")
    target_splits: List[str] = list(pseudo_cfg.get("target_splits") or []) if pseudo_enabled else []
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

    norm_mode = data_cfg.get("norm_mode", "train")
    if norm_mode not in ("train", "per_split"):
        raise ValueError(f"data.norm_mode must be 'train' or 'per_split', got '{norm_mode}'.")
    norm_path = run_dir / "norm_stats.json"
    if data_cfg.get("norm_stats_file"):
        norm_stats = wrap_norm_stats(load_norm_stats(data_cfg["norm_stats_file"]))
    elif norm_path.is_file() and resuming:
        norm_stats = wrap_norm_stats(load_norm_stats(norm_path))
    else:
        print("Computing per-band normalisation statistics on the train split...")
        norm_stats = {
            "mode": norm_mode,
            "splits": {"train": compute_norm_stats(root, train_split, train_ids, image_key, num_bands)},
        }
    norm_stats["mode"] = norm_mode
    if norm_mode == "per_split":
        for split in dict.fromkeys([val_split, test_split, *target_splits]):
            if split_exists(root, split):
                norm_stats_for_split(norm_stats, split, root, image_key, num_bands)
    save_norm_stats(norm_stats, norm_path)

    input_size = validate_input_size(data_cfg.get("input_size", 128))
    spectral_aug: Optional[Dict[str, float]] = None
    if data_cfg.get("spectral_aug", False):
        spectral_aug = {
            "bands": int(data_cfg.get("spectral_bands", 12)),
            "prob": float(data_cfg.get("spectral_prob", 1.0)),
            "gain": float(data_cfg.get("spectral_gain", 0.0)),
            "shift": float(data_cfg.get("spectral_shift", 0.0)),
            "noise": float(data_cfg.get("spectral_noise", 0.0)),
        }
    augment = bool(data_cfg.get("augment", True))

    def make_dataset(split: str, **kwargs: Any) -> Landslide4SenseDataset:
        return Landslide4SenseDataset(
            root,
            split,
            norm_stats=norm_stats_for_split(norm_stats, split, root, image_key, num_bands),
            image_key=image_key,
            mask_key=data_cfg.get("mask_key", "mask"),
            num_bands=num_bands,
            **kwargs,
        )

    train_set = make_dataset(
        train_split, ids=train_ids, augment=augment, seed=seed, spectral_aug=spectral_aug
    )
    val_set = make_dataset(val_split)
    print(f"Val patches: {len(val_set)} | norm_mode={norm_mode} | input_size={input_size}")

    batch_size = int(train_cfg["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 2))
    loader_kwargs: Dict[str, Any] = dict(
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
    )

    def make_loader(dataset: Dataset, bs: int, shuffle: bool, loader_seed: int = seed) -> DataLoader:
        generator = torch.Generator()
        generator.manual_seed(loader_seed)
        return DataLoader(
            dataset,
            batch_size=bs,
            shuffle=shuffle,
            drop_last=shuffle and len(dataset) > bs,  # avoid BatchNorm on a size-1 last batch
            generator=generator,
            **loader_kwargs,
        )

    train_loader = make_loader(train_set, batch_size, shuffle=True)
    val_loader = make_loader(val_set, batch_size, shuffle=False)

    criterion = build_loss(cfg["loss"])
    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    grad_clip = train_cfg.get("grad_clip")
    selection_metric = train_cfg.get("selection_metric", "landslide_f1")
    num_classes = int(model_cfg["num_classes"])
    positive_class = int(cfg["loss"].get("positive_class", 1))
    adabn = bool(model_cfg.get("adabn", False))
    threshold = float(pseudo_cfg.get("threshold", 0.7))
    soft_labels = bool(pseudo_cfg.get("soft_labels", True))
    target_weight = float(pseudo_cfg.get("target_weight", 1.0))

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
        "total_rounds": total_rounds,
    }
    save_config(cfg, run_dir / "config.yaml")

    summary_path = run_dir / "summary.json"
    summary: Dict[str, Any] = (
        json.loads(summary_path.read_text()) if resuming and summary_path.is_file() else {}
    )

    # ---------------- rounds ----------------
    for round_idx in range(start_round, total_rounds):
        round_dir = run_dir / f"round_{round_idx}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_resume = resume_path if round_idx == start_round else None
        set_seed(seed + round_idx, bool(train_cfg.get("deterministic", False)))
        is_pseudo_round = round_idx > 0
        epochs = int(pseudo_cfg.get("epochs", 20) if is_pseudo_round else train_cfg["epochs"])
        peak_lr = float(pseudo_cfg.get("lr", train_cfg["lr"]) if is_pseudo_round else train_cfg["lr"])
        print(f"\n===== Round {round_idx}/{total_rounds - 1} | epochs {epochs} | lr {peak_lr:.1e} =====")

        # ---- model ----
        init_previous = is_pseudo_round and pseudo_cfg.get("init", "previous") == "previous"
        model = build_model(model_cfg, num_bands, pretrained=False if init_previous else None)
        if init_previous and round_resume is None:
            previous = torch.load(
                run_dir / f"round_{round_idx - 1}" / "best.pt", map_location="cpu", weights_only=False
            )
            model.load_state_dict(previous["model"])
            print(f"Initialised from round {round_idx - 1} best.pt (epoch {previous['epoch']}).")
        model = model.to(device)

        # ---- target (pseudo-labelled) data ----
        target_iter: Optional[Iterator[Any]] = None
        if is_pseudo_round:
            target_sets = []
            for split in target_splits:
                probs = load_pseudo(run_dir / f"round_{round_idx - 1}" / f"pseudo_{split}.npz")
                target_sets.append(
                    make_dataset(
                        split, augment=augment, seed=seed + 1000 * round_idx,
                        spectral_aug=spectral_aug, pseudo_probs=probs,
                        pseudo_threshold=threshold, pseudo_soft=soft_labels,
                    )
                )
            target_set = ConcatDataset(target_sets)
            target_loader = make_loader(
                target_set, int(pseudo_cfg.get("target_batch_size", 8)), shuffle=True,
                loader_seed=seed + round_idx,
            )
            target_iter = cycle(target_loader)
            print(f"Target patches with pseudo-labels: {len(target_set)} from {target_splits}")

        # ---- optimiser ----
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=peak_lr, weight_decay=float(train_cfg["weight_decay"])
        )
        steps_per_epoch = len(train_loader)
        if args.max_train_batches:
            steps_per_epoch = min(steps_per_epoch, args.max_train_batches)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda_factory(
                total_steps=epochs * steps_per_epoch,
                warmup_steps=int(float(train_cfg.get("warmup_epochs", 0)) * steps_per_epoch),
                min_ratio=float(train_cfg.get("min_lr", 0.0)) / peak_lr,
            ),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        start_epoch, best_score = 1, -math.inf
        if round_resume is not None:
            checkpoint = torch.load(round_resume, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            start_epoch = int(checkpoint["epoch"]) + 1
            best_score = float(checkpoint["best_score"])
            print(f"Resumed from {round_resume} at epoch {start_epoch} (best {best_score:.4f})")

        history_path = round_dir / "history.csv"
        if not history_path.is_file() or start_epoch == 1:
            with open(history_path, "w", newline="") as handle:
                csv.writer(handle).writerow(HISTORY_FIELDS)

        # ---- epochs ----
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            start = time.time()
            running, target_running, seen = 0.0, 0.0, 0
            for step, (images, masks, soft, _) in enumerate(train_loader):
                if args.max_train_batches and step >= args.max_train_batches:
                    break
                images = images.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                soft = soft.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_amp):
                    logits = forward_logits(model, images, input_size)
                loss = criterion(logits, masks, soft)
                total = loss
                if target_iter is not None:
                    t_images, t_masks, t_soft, _ = next(target_iter)
                    t_images = t_images.to(device, non_blocking=True)
                    with torch.autocast(device.type, enabled=use_amp):
                        t_logits = forward_logits(model, t_images, input_size)
                    target_loss = criterion(
                        t_logits, t_masks.to(device, non_blocking=True), t_soft.to(device, non_blocking=True)
                    )
                    total = loss + target_weight * target_loss
                    target_running += target_loss.item() * images.shape[0]
                scaler.scale(total).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running += loss.item() * images.shape[0]
                seen += images.shape[0]
            train_loss = running / max(seen, 1)
            target_loss_avg = target_running / max(seen, 1) if target_iter is not None else float("nan")

            val = evaluate(
                model, val_loader, criterion, device, num_classes, positive_class, use_amp,
                input_size=input_size, adabn=adabn,
            )
            elapsed = time.time() - start
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"R{round_idx} Epoch {epoch:03d}/{epochs} | lr {lr:.2e} | train {train_loss:.4f} | "
                f"tgt {target_loss_avg:.4f} | val {val['loss']:.4f} | IoU {val['landslide_iou']:.4f} | "
                f"F1 {val['landslide_f1']:.4f} | P {val['landslide_precision']:.4f} | "
                f"R {val['landslide_recall']:.4f} | mIoU {val['miou']:.4f} | {elapsed:.0f}s"
            )
            with open(history_path, "a", newline="") as handle:
                csv.writer(handle).writerow(
                    [epoch, lr, train_loss, target_loss_avg, val["loss"]]
                    + [val[k] for k in HISTORY_FIELDS[5:11]]
                    + [round(elapsed, 1)]
                )

            score = val[selection_metric]
            improved = score > best_score
            if improved:
                best_score = score
            meta = {
                "model": model.state_dict(),
                "epoch": epoch,
                "round": round_idx,
                "best_score": best_score,
                "val_metrics": val,
                "config": cfg,
                "norm_stats": norm_stats,
            }
            torch.save(
                {
                    **meta,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                round_dir / "last.pt",
            )
            if improved:
                torch.save(meta, round_dir / "best.pt")
                print(f"  -> new best {selection_metric} = {best_score:.4f}, saved best.pt")

        # ---- end of round: pseudo-labels for the next round ----
        best = torch.load(round_dir / "best.pt", map_location=device, weights_only=False)
        round_info: Dict[str, Any] = {
            "best_epoch": int(best["epoch"]),
            "best_score": float(best["best_score"]),
            "val_metrics": best["val_metrics"],
            "pseudo": {},
        }
        if round_idx < total_rounds - 1:
            model.load_state_dict(best["model"])
            for split in target_splits:
                dataset = make_dataset(split, augment=False, require_masks=False)
                loader = make_loader(dataset, batch_size, shuffle=False)
                probs = predict_probs(
                    model, loader, device, positive_class, use_amp, input_size, adabn=adabn
                )
                save_pseudo(probs, round_dir / f"pseudo_{split}.npz")
                stacked = np.stack(list(probs.values())).astype(np.float32)
                confident = (stacked >= threshold) | (stacked <= 1.0 - threshold)
                stats = {
                    "patches": len(probs),
                    "confident_fraction": float(confident.mean()),
                    "landslide_fraction": float((stacked >= threshold).mean()),
                }
                round_info["pseudo"][split] = stats
                print(
                    f"Pseudo-labels for '{split}': {stats['patches']} patches, "
                    f"{100 * stats['confident_fraction']:.2f}% pixels kept, "
                    f"{100 * stats['landslide_fraction']:.3f}% landslide"
                )
        summary[f"round_{round_idx}"] = round_info
        summary_path.write_text(json.dumps(summary, indent=2))
        (round_dir / "done.json").write_text(json.dumps(round_info, indent=2))
        (round_dir / "last.pt").unlink(missing_ok=True)  # frees Drive space; best.pt is kept
        print(
            f"Round {round_idx} done. Best val {selection_metric}: {round_info['best_score']:.4f} "
            f"(epoch {round_info['best_epoch']})."
        )
        del model, optimizer, scheduler, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    final = run_dir / f"round_{total_rounds - 1}" / "best.pt"
    print(f"Done. Final checkpoint: {final}")


if __name__ == "__main__":
    main()
