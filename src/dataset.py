"""Dataset for Medical Segmentation Decathlon Task01_BrainTumour (BraTS-style).

Loads 4-modality NIfTI volumes, extracts axial slices containing tumor,
applies z-score normalization per modality, separately on each 2D slice.

Download data: http://medicaldecathlon.com (Task01_BrainTumour)
"""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset


def zscore(x: np.ndarray) -> np.ndarray:
    """Z-score `x` using the mean and SD of its voxels with positive intensity.

    Voxels that are not positive (background) are set to 0. An array without
    any positive voxel is returned unchanged. The dataset calls this on one
    modality of one 2D slice at a time, so the statistics are per slice, not
    per volume.
    """
    mask = x > 0
    if mask.sum() == 0:
        return x
    mu, sigma = x[mask].mean(), x[mask].std() + 1e-8
    x = (x - mu) / sigma
    x[~mask] = 0
    return x


def split_cases(data_root, split: str, val_fraction: float) -> list:
    """Return the `dataset.json` training entries that belong to `split`.

    Cases are sorted by image path; the first `val_fraction` of them are the
    validation cases and the rest are the training cases. The split is fixed,
    not random, so every script that calls this sees the same cases.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    with open(Path(data_root) / "dataset.json") as f:
        meta = json.load(f)
    cases = sorted(meta["training"], key=lambda c: c["image"])
    n_val = int(len(cases) * val_fraction)
    return cases[n_val:] if split == "train" else cases[:n_val]


class BrainTumourSlices(Dataset):
    """Axial-slice dataset. Binary target = whole tumor (any label > 0)."""

    def __init__(self, data_root: str, split: str = "train", val_fraction: float = 0.2,
                 min_tumor_pixels: int = 10, transform=None):
        self.root = Path(data_root)
        self.transform = transform
        self.cases = split_cases(self.root, split, val_fraction)

        # Index slices with sufficient tumor so training isn't dominated by empty slices
        self.index = []  # (case_idx, slice_idx)
        for ci, case in enumerate(self.cases):
            lbl = nib.load(self.root / case["label"].lstrip("./")).get_fdata()
            tumor_per_slice = (lbl > 0).sum(axis=(0, 1))
            for si in np.where(tumor_per_slice >= min_tumor_pixels)[0]:
                self.index.append((ci, int(si)))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ci, si = self.index[i]
        case = self.cases[ci]
        img = nib.load(self.root / case["image"].lstrip("./")).get_fdata()  # (H, W, D, 4)
        lbl = nib.load(self.root / case["label"].lstrip("./")).get_fdata()  # (H, W, D)

        x = img[:, :, si, :].transpose(2, 0, 1)  # (4, H, W)
        x = np.stack([zscore(m) for m in x]).astype(np.float32)
        y = (lbl[:, :, si] > 0).astype(np.float32)[None]  # (1, H, W)

        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.transform:
            x, y = self.transform(x, y)
        return x, y
