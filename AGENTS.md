# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project Overview

This repository contains a PyTorch implementation of **MeCSAFNet** (*Multi-encoder ConvNeXt Network with Smooth Attentional Feature Fusion for Multispectral Semantic Segmentation*, Ramos et al., Neurocomputing 2026) for multispectral semantic segmentation, along with local workspace support for the **Landslide4Sense** dataset.

## Repository Structure

- `mecsafnet.py` — Core PyTorch architecture exporting `MeCSAFNet`, along with internal building blocks (`ASAU`, `DecoderBlock`, `up_and_add`, `SpatialAttention`, `ChannelAttention`, `CBAM`, `FPNFuse`, `ConvNeXtDecoderBranch`).
- `requirements.txt` — Minimal Python dependencies (`torch`, `torchvision`).
- `datasets/` — Local, gitignored dataset storage.
  - `datasets/landslide4senses/` — Landslide4Sense 128×128 multispectral patches (14 bands: Sentinel-2 B1–B12, ALOS PALSAR slope B13, DEM B14) and pixel-wise binary masks (`0` = non-landslide, `1` = landslide).
  - Note: On disk, splits live under `images/{train,val,test}/image_*.h5` and `annotations/{train,val,test}/mask_*.h5` (the validation folder is named `val/`, not `validation/` as written in the dataset README). Auxiliary metadata files include `blacklist.txt`, `class1_train.txt`, and `class1_validation.txt`.

## Architecture & Key Contracts (`mecsafnet.py`)

When modifying or integrating `MeCSAFNet(in_channels, num_classes, variant="base")`, preserve these invariants unless explicitly asked to change them:

- **Input channels (`in_channels`)**: Must be between `4` and `6` inclusive.
  - Channels `0:3` (`x[:, :3]`) feed `visible_branch` (RGB ConvNeXt encoder-decoder).
  - Channels `3:` (`x[:, 3:]`, 1–3 bands) feed `non_visible_branch`, whose ConvNeXt input stem is adapted by averaging the pretrained RGB stem weights across the channel dimension and repeating to `in_channels - 3`.
- **Spatial dimensions**: Input tensors must have shape `[batch, in_channels, height, width]` with both `height` and `width` divisible by `128`.
- **Backbone variants (`variant`)**: One of `"tiny"`, `"small"`, `"base"`, or `"large"` (case-insensitive). Instantiating `MeCSAFNet` loads ImageNet-pretrained `torchvision.models.convnext_*` weights by default.
- **Output**: Raw unnormalized logits of shape `[batch, num_classes, height, width]` (`num_classes >= 1`).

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
- **Dataset integration**: Landslide4Sense patches have 14 bands while `MeCSAFNet` expects 4–6 channels (RGB first, followed by 1–3 non-visible/derived bands). Any dataset loader or training script should make band ordering, normalization, and any use of `blacklist.txt` explicit and configurable.
- **Git hygiene**: Never commit datasets (`datasets/`), HDF5/NumPy/GeoTIFF files, model weights/checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`), or training logs. Keep `.gitignore` updated if new artifact directories are introduced.
- **Dependencies**: If adding new packages (e.g., `h5py`, `numpy`, `albumentations`, `pytest`), update `requirements.txt` accordingly.
