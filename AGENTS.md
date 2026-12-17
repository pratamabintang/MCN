# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project Overview

This repository contains a PyTorch implementation of **MeCSAFNet** (*Multi-encoder ConvNeXt Network with Smooth Attentional Feature Fusion for Multispectral Semantic Segmentation*, Ramos et al., Neurocomputing 2026) for multispectral semantic segmentation, along with local workspace support for the **Landslide4Sense** dataset.

## Repository Structure

- `mecsafnet.py` — Core PyTorch architecture exporting `MeCSAFNet`, along with internal building blocks (`ASAU`, `DecoderBlock`, `up_and_add`, `SpatialAttention`, `ChannelAttention`, `CBAM`, `FPNFuse`, `ConvNeXtDecoderBranch`).
- `requirements.txt` — Python dependencies (`torch`, `torchvision`, `h5py`, `numpy`, `pyyaml`).
- `landslide/` — Landslide4Sense experiment package: `data.py` (HDF5 dataset, blacklist, train / separated per-split normalisation, flips + spectral-only jitter, pseudo-label targets), `losses.py` (`SegmentationLoss`: OHEM soft-BCE + Dice + Lovász-Softmax, ignore index 255; `BCEDiceLoss` alias), `metrics.py` (`SegmentationMetrics`), `engine.py` (config, seeding, model/loss builders, scale promotion `forward_logits`, AdaBN, `evaluate`, `predict_probs`).
- `configs/landslide4sense.yaml` — Single experiment config (all hyperparameters).
- `train.py` / `test.py` — Multi-round training (round 0 supervised, rounds 1..R progressive pseudo-label refinement; `--resume` continues the first unfinished round; per round `round_<k>/{best.pt,last.pt,history.csv,pseudo_<split>.npz,done.json}`, plus `summary.json`) and checkpoint evaluation.
- `notebooks/landslide4sense_colab.ipynb` — Colab entry point (clone, install, download data, train, test).
- `datasets/` — Local, gitignored dataset storage.
  - `datasets/landslide4senses/` — **Small local sample only** of Landslide4Sense 128×128 multispectral patches (14 bands: Sentinel-2 B1–B12, ALOS PALSAR slope B13, DEM B14) and pixel-wise binary masks (`0` = non-landslide, `1` = landslide).
  - Note: On disk, splits live under `images/{train,val,test}/image_*.h5` and `annotations/{train,val,test}/mask_*.h5` (the validation folder is named `val/`, not `validation/` as written in the dataset README). Auxiliary metadata files include `blacklist.txt`, `class1_train.txt`, and `class1_validation.txt`.

## Architecture & Key Contracts (`mecsafnet.py`)

When modifying or integrating `MeCSAFNet(in_channels, num_classes, variant="base")`, preserve these invariants unless explicitly asked to change them:

- **Input channels (`in_channels`)**: Must be between `4` and `6` inclusive.
  - Channels `0:3` (`x[:, :3]`) feed `visible_branch` (RGB ConvNeXt encoder-decoder).
  - Channels `3:` (`x[:, 3:]`, 1–3 bands) feed `non_visible_branch`, whose ConvNeXt input stem is adapted by averaging the pretrained RGB stem weights across the channel dimension and repeating to `in_channels - 3`.
- **Spatial dimensions**: Input tensors must have shape `[batch, in_channels, height, width]` with both `height` and `width` divisible by `128`.
- **Backbone variants (`variant`)**: One of `"tiny"`, `"small"`, `"base"`, or `"large"` (case-insensitive). Instantiating `MeCSAFNet` loads ImageNet-pretrained `torchvision.models.convnext_*` weights by default.
- **Output**: Raw unnormalized logits of shape `[batch, num_classes, height, width]` (`num_classes >= 1`).

> **Note:** The Landslide4Sense experiment below needs a 12-band + 2-band split (14 input channels), which the current 4–6 channel contract does not allow. Changing this contract for the experiment is approved, but do it in a way that does not break the default behavior (see "Landslide4Sense Experiment Rules").

## Landslide4Sense Experiment Rules

### Runtime environment

- **All training, evaluation, and full-dataset work runs in Google Colab**, not on this machine. The local device cannot run the model at scale.
- Locally, run only lightweight checks: `py_compile`, imports, and tiny CPU forward passes on the local sample (when possible).
- Ship the experiment as Colab-ready code: a notebook (e.g. `notebooks/landslide4sense_colab.ipynb`) and/or scripts that the notebook calls. The notebook must work from a fresh runtime: clone/upload repo, `pip install -r requirements.txt`, download data, train, evaluate.
- Detect the device with `torch.device("cuda" if torch.cuda.is_available() else "cpu")`. Never hard-code local Windows paths. Make paths configurable, defaulting to Colab paths (e.g. `/content/...`).
- Save checkpoints and logs to a configurable output directory (e.g. a mounted Google Drive folder like `/content/drive/MyDrive/...`) so they persist after the Colab session ends.

### Dataset source

- The full dataset is a `.zip` on Google Drive: <https://drive.google.com/file/d/1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk/view?usp=sharing> (file ID `1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk`).
- **Do NOT download the full dataset to this local machine** — not with `gdown`, browser, `curl`, or any other way. Download and unzip it **only inside the Colab runtime** (e.g. `gdown --id 1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk` or copy from mounted Drive, then unzip to `/content/`).
- The full dataset uses the same layout as the local sample: `images/{train,val,test}/image_*.h5`, `annotations/{train,val,test}/mask_*.h5`, plus `blacklist.txt`, `class1_train.txt`, `class1_validation.txt`. Code tested on the local sample must work unchanged on the full dataset (only the root path changes).
- After unzipping, check the extracted root path (the zip may contain a top-level folder) and validate split folders before training.

### Band / branch assignment

Bands are 1-indexed in the dataset docs. Channel indices below are 0-indexed tensor indices on the 14-channel `[C, H, W]` patch:

| Branch | Dataset bands | Content | Tensor slice | Channels |
| :-- | :-- | :-- | :-- | :-: |
| Branch 1 (`visible_branch` / spectral) | B1–B12 | Sentinel-2 multispectral | `x[:, 0:12]` | 12 |
| Branch 2 (`non_visible_branch` / terrain) | B13–B14 | ALOS PALSAR slope + DEM | `x[:, 12:14]` | 2 |

- Use all 14 bands, in this order. Do not reorder, drop, or add derived bands unless explicitly asked.
- Branch channel counts / slice points must be configurable (e.g. a `branch_channels=(12, 2)` style argument), not hard-coded only for Landslide4Sense.
- Keep the original default (`in_channels` 4–6, RGB-first 3 + 1–3 split) working so existing usage does not break.
- The ConvNeXt stem for any branch with ≠3 input channels must be adapted from pretrained weights in a documented way (e.g. the existing mean-RGB-repeat approach). Any special mapping (e.g. reusing RGB weights for B4/B3/B2) must be explicit and configurable.

### Data handling

- Load `.h5` files with `h5py` (add `h5py` and `numpy` to `requirements.txt`). Check the dataset keys (e.g. `img` / `mask`) and array layout (HWC vs CHW) instead of guessing, and convert to `[C, H, W]` float32.
- Masks are binary (`0` = non-landslide, `1` = landslide). Use `num_classes=2` with cross-entropy, or `num_classes=1` with BCE/Dice — state which one is used. Landslide pixels are a small minority, so handle class imbalance explicitly (e.g. weighted loss, Dice/Focal) and document it.
- Normalization: per-band statistics are stored in the run's `norm_stats.json` and every checkpoint. `data.norm_mode: train` = train-split statistics applied to every split (strictly inductive); `per_split` = separated normalisation, each split normalised with its own image statistics (transductive UDA, approved; labels are never read).
- `blacklist.txt`: excluding listed patches must be a configurable option (default on for training, and log how many were removed).
- 128×128 patches already meet the divisible-by-128 requirement. Augmentations must keep this shape and apply the same geometric transform to image and mask.
- Use `val/` for model selection. Report final metrics on `test/` only if test masks exist and are valid.
- Transductive UDA is approved: unlabelled val/test **images** may be used (separated normalisation, AdaBN, pseudo-labels). Val/test **masks** must never be used for training or pseudo-labels (val masks only for model selection / reporting). No model ensembling.

### Experiment reproducibility & reporting

- Set and log random seeds. Keep all hyperparameters (variant, lr, batch size, epochs, loss, normalization, branch split, blacklist usage) in one config that is saved with each run.
- Report at least landslide-class IoU, F1, precision, recall, and overall mIoU on the validation set.
- Never commit the dataset zip, extracted data, checkpoints, or Colab outputs. Clear large notebook outputs before committing.

### Hyperparameters & notebook configuration

- `configs/landslide4sense.yaml` is the reference config. The Colab notebook must expose **every** hyperparameter in a single editable `HPARAMS` dict (one cell, with a short comment per key) that mirrors the YAML structure exactly. The notebook writes `HPARAMS` to a run YAML and calls `train.py --config <run yaml>`; do not scatter hyperparameters across `--override` flags or other cells.
- The notebook asserts that `HPARAMS` and `configs/landslide4sense.yaml` have identical keys. Keep this check passing.
- When adding, renaming, or removing a hyperparameter, update **all** of: the YAML config, the code that reads it (`landslide/engine.py`, `train.py`, `test.py`, `landslide/data.py`), the notebook `HPARAMS` cell, and the table below. Defaults must match between the YAML and the notebook.
- Write floats in YAML with a decimal point (`1.0e-4`, not `1e-4`), because PyYAML loads `1e-4` as a string.
- `train.py` saves the resolved config (plus runtime info) to `<output_dir>/<run_name>/config.yaml` and inside every checkpoint. `test.py` reads the model, loss and normalisation settings from the checkpoint, not from the YAML.

| Key | Default | Meaning |
| :-- | :-- | :-- |
| `seed` | `42` | Seed for Python, NumPy, torch and the DataLoader |
| `run_name` | `mecsafnet_tiny_l4s_uda` | Run folder under `output_dir` |
| `output_dir` | `/content/drive/MyDrive/mecsafnet_runs` | Where checkpoints and logs go (Drive) |
| `data.root` | `/content/Landslide4Sense` | Dataset path (searched up to 3 levels for `images/` + `annotations/`) |
| `data.train_split` / `val_split` / `test_split` | `train` / `val` / `test` | Split folder names (`val` ↔ `validation` both accepted) |
| `data.image_key` / `mask_key` | `img` / `mask` | HDF5 keys |
| `data.num_bands` | `14` | Input bands, original order |
| `data.use_blacklist` | `true` | Drop `blacklist.txt` patches from train only |
| `data.blacklist_file` | `blacklist.txt` | Relative to the data root |
| `data.norm_mode` | `per_split` | `train` = train stats for every split; `per_split` = separated normalisation (each split's own image stats) |
| `data.norm_stats_file` | `null` | `null` = compute per-band mean/std on train (after blacklist); else JSON used as train stats |
| `data.input_size` | `256` | Scale promotion: patches bilinearly upsampled to this size (multiple of 128), logits area-pooled back to 128; `128` = off |
| `data.augment` | `true` | Random H/V flips + 90° rotations (train + pseudo-labelled target) |
| `data.spectral_aug` | `true` | Radiometric jitter on the first `spectral_bands` channels only (needs `augment`) |
| `data.spectral_bands` | `12` | B1–B12 jittered; slope/DEM untouched |
| `data.spectral_prob` | `0.8` | Probability of jittering a patch |
| `data.spectral_gain` / `spectral_shift` / `spectral_noise` | `0.1` / `0.1` / `0.02` | Per-band gain `U(1±g)`, shift `U(±s)`, Gaussian noise std (normalised units) |
| `data.num_workers` | `2` | DataLoader workers |
| `model.variant` | `tiny` | ConvNeXt `tiny` / `small` / `base` / `large` |
| `model.num_classes` | `2` | Output channels (prediction = argmax) |
| `model.branch_channels` | `[12, 2]` | Branch 1 = `x[:, 0:12]`, branch 2 = `x[:, 12:14]` |
| `model.rgb_indices` | `[3, 2, 1]` | Branch-1 channels given the pretrained R/G/B stem kernels (B4/B3/B2); `null` = mean kernels only |
| `model.pretrained` | `true` | ImageNet ConvNeXt weights |
| `model.adabn` | `true` | AdaBN: re-estimate the 11 decoder/FPN BatchNorm stats on each evaluated / pseudo-labelled split's images |
| `loss.bce_weight` / `dice_weight` / `lovasz_weight` | `0.3` / `0.0` / `0.7` | Soft one-hot sigmoid BCE + batch soft Dice (sigmoid landslide logit) + Lovász-Softmax (baseline run: `0.3` / `0.7` / `0.0`) |
| `loss.ohem_ratio` | `0.25` | Fraction of hardest valid pixels averaged in BCE; `1.0` = no OHEM |
| `loss.dice_smooth` | `1.0` | Dice smoothing term |
| `loss.positive_class` | `1` | Landslide class index |
| `train.epochs` | `50` | Number of epochs (round 0) |
| `train.batch_size` | `16` | Train/val batch size (last partial train batch dropped) |
| `train.lr` | `1.0e-4` | AdamW peak learning rate |
| `train.weight_decay` | `1.0e-4` | AdamW weight decay |
| `train.warmup_epochs` | `2` | Linear warmup, then per-step cosine decay |
| `train.min_lr` | `1.0e-6` | Cosine floor |
| `train.amp` | `true` | Mixed precision (CUDA only) |
| `train.grad_clip` | `1.0` | Max gradient norm; `null` disables |
| `train.selection_metric` | `landslide_f1` | Val metric that picks `best.pt`, maximised (any `SegmentationMetrics` key, e.g. `landslide_iou`, `miou`; not `loss`) |
| `train.deterministic` | `false` | cuDNN deterministic mode (slower) |
| `pseudo.enabled` | `true` | Progressive pseudo-label refinement after round 0 |
| `pseudo.rounds` | `3` | Refinement rounds |
| `pseudo.target_splits` | `[val, test]` | Unlabelled splits that receive pseudo-labels (masks never read) |
| `pseudo.threshold` | `0.7` | Pixel kept if predicted-class softmax prob ≥ threshold, else ignored (255) |
| `pseudo.soft_labels` | `true` | Soft BCE targets = predicted prob (soft CE); `false` = hard 0/1 |
| `pseudo.epochs` | `20` | Epochs per refinement round |
| `pseudo.lr` | `5.0e-5` | Peak lr per refinement round (same warmup / cosine / `min_lr`) |
| `pseudo.init` | `previous` | `previous` = fine-tune previous round's `best.pt`; `pretrained` = fresh ImageNet init |
| `pseudo.target_batch_size` | `8` | Target batch forwarded separately (own BN batch stats) each source step |
| `pseudo.target_weight` | `1.0` | Weight of the target loss |

## Setup & Verification

- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- Syntax check:
  ```bash
  python -m py_compile mecsafnet.py
  ```
- Forward-pass sanity check (requires cached or downloadable `torchvision` ConvNeXt weights):
  ```bash
  python -c "import torch; from mecsafnet import MeCSAFNet; m = MeCSAFNet(4, 2, 'tiny'); print(m(torch.randn(1, 4, 128, 128)).shape)"
  ```

## Guidelines for Changes

- **Style & typing**: Follow the style in `mecsafnet.py` (`from __future__ import annotations`, explicit type annotations, concise docstrings, explicit `__all__` exports, and clear `ValueError`/`TypeError` checks for invalid inputs).
- **Dataset integration**: Landslide4Sense patches have 14 bands. For the planned experiment, use the B1–B12 / B13–B14 branch split defined in "Landslide4Sense Experiment Rules". Any dataset loader or training script must make band ordering, normalization, and any use of `blacklist.txt` explicit and configurable.
- **Git hygiene**: Never commit datasets (`datasets/`), HDF5/NumPy/GeoTIFF files, model weights/checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`), or training logs. Keep `.gitignore` updated if new artifact directories are introduced.
- **Dependencies**: If adding new packages (e.g., `h5py`, `numpy`, `albumentations`, `pytest`), update `requirements.txt` accordingly.
