"""Paired optical/SAR segmentation dataset used by the public trainer."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SUPPORTED = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def _read(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            import tifffile

            array = tifffile.imread(path)
        except ImportError:
            array = np.asarray(Image.open(path))
    else:
        array = np.asarray(Image.open(path))
    if array.ndim == 2:
        array = array[..., None]
    if array.ndim == 3 and array.shape[0] <= 4 and array.shape[-1] > 4:
        array = np.moveaxis(array, 0, -1)
    return array


def _by_stem(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    files = {path.stem: path for path in folder.iterdir() if path.suffix.lower() in SUPPORTED}
    if not files:
        raise FileNotFoundError(f"No supported files found in {folder}")
    return files


class PairedSegmentationDataset(Dataset):
    """Read ``root/{opt,sar,lbl}`` pairs matched by filename stem."""

    def __init__(self, root: str | Path, dataset_config: dict, augment: bool = False):
        self.root = Path(root)
        self.augment = augment
        self.optical = _by_stem(self.root / "opt")
        self.sar = _by_stem(self.root / "sar")
        self.labels = _by_stem(self.root / "lbl")
        stems = sorted(self.optical.keys() & self.sar.keys() & self.labels.keys())
        if not stems:
            raise RuntimeError(f"No same-stem opt/sar/lbl triplets in {self.root}")
        missing = (self.labels.keys() - self.optical.keys()) | (self.labels.keys() - self.sar.keys())
        if missing:
            raise RuntimeError(f"Missing optical or SAR pair for: {sorted(missing)[:5]}")
        self.stems = stems
        self.optical_mean = np.asarray(dataset_config["optical_mean"], dtype=np.float32)
        self.optical_std = np.asarray(dataset_config["optical_std"], dtype=np.float32)
        self.sar_mean = np.asarray(dataset_config["sar_mean"], dtype=np.float32)
        self.sar_std = np.asarray(dataset_config["sar_std"], dtype=np.float32)

    @staticmethod
    def _normalize(array: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
        if array.shape[-1] != len(mean):
            raise ValueError(f"Expected {len(mean)} channels, received {array.shape}")
        scale = 255.0 if np.issubdtype(array.dtype, np.integer) else 1.0
        array = array.astype(np.float32) / scale
        array = (array - mean) / std
        return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, index: int):
        stem = self.stems[index]
        optical = _read(self.optical[stem])
        sar = _read(self.sar[stem])
        label = _read(self.labels[stem])[..., 0]
        if optical.shape[:2] != sar.shape[:2] or optical.shape[:2] != label.shape[:2]:
            raise ValueError(f"Spatial mismatch for pair {stem}")
        if self.augment and random.random() < 0.5:
            optical, sar, label = np.flip(optical, 1), np.flip(sar, 1), np.flip(label, 1)
        if self.augment and random.random() < 0.5:
            optical, sar, label = np.flip(optical, 0), np.flip(sar, 0), np.flip(label, 0)
        return (
            self._normalize(optical, self.optical_mean, self.optical_std),
            self._normalize(sar, self.sar_mean, self.sar_std),
            torch.from_numpy(np.ascontiguousarray(label)).long(),
            stem,
        )

