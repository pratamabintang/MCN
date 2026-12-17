"""Landslide4Sense HDF5 dataset, normalisation statistics and augmentation.

On-disk layout (identical for the local sample and the full dataset)::

    <root>/images/{train,val,test}/image_<id>.h5        key "img",  (128, 128, 14) HWC
    <root>/annotations/{train,val,test}/mask_<id>.h5    key "mask", (128, 128) uint8
    <root>/blacklist.txt                                one patch id per line

Images are converted to ``[C, H, W]`` float32 with all 14 bands kept in the
original order (B1-B12 Sentinel-2, B13 slope, B14 DEM). NaN/Inf values are
replaced with 0 before normalisation.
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


def random_flip_rotate(
    image: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Identical random H/V flip + 90-degree rotation for ``[C,H,W]`` image and ``[H,W]`` mask."""
    if rng.random() < 0.5:
        image, mask = image[:, :, ::-1], mask[:, ::-1]
    if rng.random() < 0.5:
        image, mask = image[:, ::-1, :], mask[::-1, :]
    k = int(rng.integers(0, 4))
    if k:
        image, mask = np.rot90(image, k, axes=(1, 2)), np.rot90(mask, k, axes=(0, 1))
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


class Landslide4SenseDataset(Dataset):
    """Returns ``(image [C,H,W] float32, mask [H,W] int64, patch_id)``."""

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
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_dir = resolve_split_dir(self.root, "images", split)
        self.mask_dir = resolve_split_dir(self.root, "annotations", split)
        self.ids = sorted(ids) if ids is not None else list_patch_ids(self.root, split)
        if not self.ids:
            raise ValueError(f"No patches found for split '{split}' in {self.root}.")
        missing = [i for i in self.ids if not (self.mask_dir / f"mask_{i}.h5").is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} masks missing in {self.mask_dir} (e.g. mask_{missing[0]}.h5)."
            )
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

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        patch_id = self.ids[index]
        image = read_image(
            self.image_dir / f"image_{patch_id}.h5", self.image_key, self.num_bands
        )
        mask = read_mask(self.mask_dir / f"mask_{patch_id}.h5", self.mask_key)
        if self.mean is not None:
            image = (image - self.mean) / self.std
        if self.augment:
            image, mask = random_flip_rotate(image, mask, self._generator())
        return torch.from_numpy(image.astype(np.float32)), torch.from_numpy(mask), patch_id


__all__ = [
    "Landslide4SenseDataset",
    "compute_norm_stats",
    "find_dataset_root",
    "list_patch_ids",
    "load_blacklist",
    "load_norm_stats",
    "random_flip_rotate",
    "read_image",
    "read_mask",
    "resolve_split_dir",
    "save_norm_stats",
]
