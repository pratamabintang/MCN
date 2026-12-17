"""Landslide4Sense HDF5 dataset, normalisation statistics and augmentation.

On-disk layout (identical for the local sample and the full dataset)::

    <root>/images/{train,val,test}/image_<id>.h5        key "img",  (128, 128, 14) HWC
    <root>/annotations/{train,val,test}/mask_<id>.h5    key "mask", (128, 128) uint8
    <root>/blacklist.txt                                one patch id per line

Images are converted to ``[C, H, W]`` float32 with all 14 bands kept in the
original order (B1-B12 Sentinel-2, B13 slope, B14 DEM). NaN/Inf values are
replaced with 0 before normalisation.

Normalisation statistics are stored as::

    {"mode": "train" | "per_split", "splits": {"train": {...}, "val": {...}, ...}}

- ``train``: every split is normalised with the train-split statistics.
- ``per_split`` (separated normalisation): every split is normalised with the
  per-band statistics of its own images (labels are never read).

Target (unlabelled) splits can be loaded with pseudo-labels instead of the
on-disk masks: pixels whose predicted-class probability is below a threshold
get the ignore index ``IGNORE_INDEX`` (255).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

PathLike = Union[str, Path]

IGNORE_INDEX = 255
_ID_PATTERN = re.compile(r"(\d+)")
_SPLIT_ALIASES = {
    "val": ("val", "validation"),
    "validation": ("validation", "val"),
}


def find_dataset_root(path: PathLike, max_depth: int = 3) -> Path:
    """Return the first directory under ``path`` containing ``images/`` and ``annotations/``."""
    start = Path(path)
    if not start.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {start}")
    frontier = [start]
    for _ in range(max_depth + 1):
        next_frontier: List[Path] = []
        for directory in frontier:
            if (directory / "images").is_dir() and (directory / "annotations").is_dir():
                return directory
            next_frontier.extend(
                sorted(child for child in directory.iterdir() if child.is_dir())
            )
        frontier = next_frontier
    raise FileNotFoundError(
        f"No directory with 'images/' and 'annotations/' found under {start} "
        f"(searched {max_depth} levels deep)."
    )


def resolve_split_dir(root: PathLike, kind: str, split: str) -> Path:
    """Resolve ``<root>/<kind>/<split>``, accepting both ``val`` and ``validation``."""
    base = Path(root) / kind
    for name in _SPLIT_ALIASES.get(split, (split,)):
        candidate = base / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Split folder '{split}' not found in {base}.")


def _parse_id(name: str) -> int:
    match = _ID_PATTERN.search(name)
    if match is None:
        raise ValueError(f"Cannot parse a patch id from '{name}'.")
    return int(match.group(1))


def list_patch_ids(root: PathLike, split: str) -> List[int]:
    """Sorted numeric patch ids available in ``images/<split>``."""
    image_dir = resolve_split_dir(root, "images", split)
    return sorted(_parse_id(path.stem) for path in image_dir.glob("image_*.h5"))


def load_blacklist(path: PathLike) -> Set[int]:
    """Parse blacklist ids; lines may look like ``12``, ``image_12`` or ``image_12.h5``."""
    ids: Set[int] = set()
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.add(_parse_id(line))
    return ids


def read_image(path: PathLike, key: str = "img", num_bands: int = 14) -> np.ndarray:
    """Read one patch as ``[C, H, W]`` float32 (NaN/Inf -> 0)."""
    with h5py.File(path, "r") as handle:
        if key not in handle:
            raise KeyError(f"Key '{key}' not in {path}; available: {list(handle.keys())}")
        array = np.asarray(handle[key][()])
    if array.ndim != 3:
        raise ValueError(f"Expected a 3-D image in {path}, got shape {array.shape}.")
    if array.shape[-1] == num_bands:
        array = array.transpose(2, 0, 1)
    elif array.shape[0] != num_bands:
        raise ValueError(f"Cannot find {num_bands} bands in {path} with shape {array.shape}.")
    array = np.nan_to_num(array.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(array)


def read_mask(path: PathLike, key: str = "mask") -> np.ndarray:
    """Read one mask as ``[H, W]`` int64 with values in {0, 1}."""
    with h5py.File(path, "r") as handle:
        if key not in handle:
            raise KeyError(f"Key '{key}' not in {path}; available: {list(handle.keys())}")
        array = np.asarray(handle[key][()])
    if array.ndim == 3 and 1 in (array.shape[0], array.shape[-1]):
        array = array.squeeze()
    if array.ndim != 2:
        raise ValueError(f"Expected a 2-D mask in {path}, got shape {array.shape}.")
    return array.astype(np.int64)


def compute_norm_stats(
    root: PathLike,
    split: str,
    ids: Sequence[int],
    image_key: str = "img",
    num_bands: int = 14,
) -> Dict[str, object]:
    """Per-band mean/std over all pixels of ``ids`` (float64 accumulation)."""
    if not ids:
        raise ValueError("Cannot compute normalisation statistics from zero patches.")
    image_dir = resolve_split_dir(root, "images", split)
    total = np.zeros(num_bands, dtype=np.float64)
    total_sq = np.zeros(num_bands, dtype=np.float64)
    count = 0
    for patch_id in ids:
        image = read_image(image_dir / f"image_{patch_id}.h5", image_key, num_bands)
        flat = image.reshape(num_bands, -1).astype(np.float64)
        total += flat.sum(axis=1)
        total_sq += (flat * flat).sum(axis=1)
        count += flat.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean * mean, 0.0))
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "split": split,
        "num_patches": len(ids),
        "num_pixels": int(count),
    }


def save_norm_stats(stats: Dict[str, object], path: PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(stats, indent=2))


def load_norm_stats(path: PathLike) -> Dict[str, object]:
    return json.loads(Path(path).read_text())


def wrap_norm_stats(stats: Dict[str, object], mode: str = "train") -> Dict[str, object]:
    """Convert a legacy ``{"mean", "std"}`` dict (train stats) to the split-keyed format."""
    if "splits" in stats:
        return stats
    return {"mode": mode, "splits": {"train": stats}}


def norm_stats_for_split(
    stats: Dict[str, object],
    split: str,
    root: Optional[PathLike] = None,
    image_key: str = "img",
    num_bands: int = 14,
) -> Dict[str, object]:
    """Statistics used to normalise ``split``.

    ``per_split`` mode: the stored statistics of ``split`` if present, otherwise
    computed on the fly from the split's images (requires ``root``).
    ``train`` mode (or legacy dicts): the train statistics.
    """
    stats = wrap_norm_stats(stats)
    splits: Dict[str, Dict[str, object]] = stats["splits"]  # type: ignore[assignment]
    if stats.get("mode") == "per_split":
        for name in _SPLIT_ALIASES.get(split, (split,)):
            if name in splits:
                return splits[name]
        if root is None:
            raise ValueError(f"No stored statistics for split '{split}' and no root given.")
        print(f"Computing separated normalisation statistics on '{split}' images...")
        computed = compute_norm_stats(root, split, list_patch_ids(root, split), image_key, num_bands)
        splits[split] = computed
        return computed
    return splits["train"]


def spectral_jitter(
    image: np.ndarray,
    rng: np.random.Generator,
    num_bands: int,
    gain: float,
    shift: float,
    noise: float,
) -> np.ndarray:
    """Radiometric perturbation of the first ``num_bands`` channels only.

    Applied to the *normalised* image: per-band gain ``U(1-gain, 1+gain)``,
    per-band additive shift ``U(-shift, shift)`` and i.i.d. Gaussian noise with
    std ``noise``. Channels ``num_bands:`` (slope / DEM) are left untouched.
    """
    image = np.array(image, dtype=np.float32, copy=True)
    bands = image[:num_bands]
    if gain > 0:
        bands *= rng.uniform(1.0 - gain, 1.0 + gain, size=(num_bands, 1, 1)).astype(np.float32)
    if shift > 0:
        bands += rng.uniform(-shift, shift, size=(num_bands, 1, 1)).astype(np.float32)
    if noise > 0:
        bands += rng.normal(0.0, noise, size=bands.shape).astype(np.float32)
    image[:num_bands] = bands
    return image


def random_flip_rotate(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
    *extra: np.ndarray,
) -> Tuple[np.ndarray, ...]:
    """Identical random H/V flip + 90-degree rotation for ``[C,H,W]`` image and ``[H,W]`` maps.

    ``extra`` ``[H,W]`` arrays (e.g. soft pseudo-labels) get the same transform.
    """
    maps = [mask, *extra]
    if rng.random() < 0.5:
        image, maps = image[:, :, ::-1], [m[:, ::-1] for m in maps]
    if rng.random() < 0.5:
        image, maps = image[:, ::-1, :], [m[::-1, :] for m in maps]
    k = int(rng.integers(0, 4))
    if k:
        image = np.rot90(image, k, axes=(1, 2))
        maps = [np.rot90(m, k, axes=(0, 1)) for m in maps]
    return (np.ascontiguousarray(image), *(np.ascontiguousarray(m) for m in maps))


def pseudo_targets(
    prob: np.ndarray, threshold: float, soft: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Hard (ignore-aware) and soft targets from a landslide probability map.

    A pixel is kept when the probability of its predicted class is ``>=
    threshold`` (i.e. ``p >= t`` -> 1, ``p <= 1 - t`` -> 0); other pixels get
    ``IGNORE_INDEX``. The soft target is ``p`` itself (``soft=True``) or the hard
    label (``soft=False``).
    """
    prob = prob.astype(np.float32)
    mask = np.full(prob.shape, IGNORE_INDEX, dtype=np.int64)
    mask[prob >= threshold] = 1
    mask[prob <= 1.0 - threshold] = 0
    target = prob if soft else (prob >= 0.5).astype(np.float32)
    return mask, target


class Landslide4SenseDataset(Dataset):
    """Returns ``(image [C,H,W] float32, mask [H,W] int64, soft [H,W] float32, patch_id)``.

    ``mask`` holds 0/1 (or ``IGNORE_INDEX`` for unconfident pseudo-label pixels);
    ``soft`` is the landslide target probability (equal to the mask for real labels).

    - ``pseudo_probs``: ``{patch_id: [H,W] landslide probability}``. When given, the
      on-disk masks are never read and targets come from :func:`pseudo_targets`.
    - ``spectral_aug``: ``dict(bands, prob, gain, shift, noise)`` for
      :func:`spectral_jitter` (applied only when ``augment=True``).
    - ``require_masks=False`` allows splits without annotations (images only).
    """

    def __init__(
        self,
        root: PathLike,
        split: str,
        ids: Optional[Iterable[int]] = None,
        norm_stats: Optional[Dict[str, object]] = None,
        augment: bool = False,
        image_key: str = "img",
        mask_key: str = "mask",
        num_bands: int = 14,
        seed: int = 0,
        spectral_aug: Optional[Dict[str, float]] = None,
        pseudo_probs: Optional[Dict[int, np.ndarray]] = None,
        pseudo_threshold: float = 0.7,
        pseudo_soft: bool = True,
        require_masks: bool = True,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_dir = resolve_split_dir(self.root, "images", split)
        self.pseudo_probs = pseudo_probs
        self.pseudo_threshold = float(pseudo_threshold)
        self.pseudo_soft = bool(pseudo_soft)
        self.has_masks = pseudo_probs is None and require_masks
        self.mask_dir: Optional[Path] = (
            resolve_split_dir(self.root, "annotations", split) if self.has_masks else None
        )
        if ids is not None:
            self.ids = sorted(ids)
        elif pseudo_probs is not None:
            self.ids = sorted(pseudo_probs)
        else:
            self.ids = list_patch_ids(self.root, split)
        if not self.ids:
            raise ValueError(f"No patches found for split '{split}' in {self.root}.")
        if pseudo_probs is not None:
            absent = [i for i in self.ids if i not in pseudo_probs]
            if absent:
                raise KeyError(f"{len(absent)} ids have no pseudo-label (e.g. {absent[0]}).")
        if self.mask_dir is not None:
            missing = [i for i in self.ids if not (self.mask_dir / f"mask_{i}.h5").is_file()]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} masks missing in {self.mask_dir} (e.g. mask_{missing[0]}.h5)."
                )
        self.spectral_aug = dict(spectral_aug) if spectral_aug else None
        if self.spectral_aug is not None:
            bands = int(self.spectral_aug.get("bands", 12))
            if not 1 <= bands <= num_bands:
                raise ValueError(f"spectral_aug bands must be in [1, {num_bands}], got {bands}.")
        self.augment = augment
        self.image_key = image_key
        self.mask_key = mask_key
        self.num_bands = num_bands
        self.seed = seed
        self._rng: Optional[np.random.Generator] = None
        if norm_stats is not None:
            mean = np.asarray(norm_stats["mean"], dtype=np.float32)
            std = np.asarray(norm_stats["std"], dtype=np.float32)
            if mean.shape != (num_bands,) or std.shape != (num_bands,):
                raise ValueError(f"norm_stats must have {num_bands} values for mean and std.")
            self.mean: Optional[np.ndarray] = mean[:, None, None]
            self.std: Optional[np.ndarray] = std[:, None, None]
        else:
            self.mean = self.std = None

    def __len__(self) -> int:
        return len(self.ids)

    def _generator(self) -> np.random.Generator:
        # Lazily created so each DataLoader worker gets its own seeded stream.
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            worker = info.id if info is not None else 0
            self._rng = np.random.default_rng([self.seed, worker, torch.initial_seed() % 2**32])
        return self._rng

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        patch_id = self.ids[index]
        image = read_image(
            self.image_dir / f"image_{patch_id}.h5", self.image_key, self.num_bands
        )
        if self.pseudo_probs is not None:
            mask, soft = pseudo_targets(
                self.pseudo_probs[patch_id], self.pseudo_threshold, self.pseudo_soft
            )
        elif self.mask_dir is not None:
            mask = read_mask(self.mask_dir / f"mask_{patch_id}.h5", self.mask_key)
            soft = mask.astype(np.float32)
        else:
            mask = np.full(image.shape[1:], IGNORE_INDEX, dtype=np.int64)
            soft = np.zeros(image.shape[1:], dtype=np.float32)
        if self.mean is not None:
            image = (image - self.mean) / self.std
        if self.augment:
            rng = self._generator()
            aug = self.spectral_aug
            if aug is not None and rng.random() < float(aug.get("prob", 1.0)):
                image = spectral_jitter(
                    image,
                    rng,
                    int(aug.get("bands", 12)),
                    float(aug.get("gain", 0.0)),
                    float(aug.get("shift", 0.0)),
                    float(aug.get("noise", 0.0)),
                )
            image, mask, soft = random_flip_rotate(image, mask, rng, soft)
        return (
            torch.from_numpy(image.astype(np.float32)),
            torch.from_numpy(mask),
            torch.from_numpy(soft.astype(np.float32)),
            patch_id,
        )


__all__ = [
    "IGNORE_INDEX",
    "Landslide4SenseDataset",
    "compute_norm_stats",
    "find_dataset_root",
    "list_patch_ids",
    "load_blacklist",
    "load_norm_stats",
    "norm_stats_for_split",
    "pseudo_targets",
    "random_flip_rotate",
    "read_image",
    "read_mask",
    "resolve_split_dir",
    "save_norm_stats",
    "spectral_jitter",
    "wrap_norm_stats",
]
