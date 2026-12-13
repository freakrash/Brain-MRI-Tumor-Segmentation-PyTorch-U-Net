"""Per-case evaluation: one 3D Dice per patient volume, averaged over patients.

Unlike the "val Dice" printed by `src/train.py`, every axial slice of a case is
predicted and scored, including slices without tumour, and the Dice is computed
once per case over the whole volume.

Usage:
    python -m src.evaluate --data-root /path/to/Task01_BrainTumour \
        --checkpoint checkpoints/best.pt --out results/val_dice.json

With `--out`, the per-case values, their summary and the settings that produced
them are saved as JSON, so a reported number has a record behind it.
"""

import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .dataset import split_cases, zscore
from .model import UNet


def dice_3d(pred: np.ndarray, target: np.ndarray) -> float:
    """Dice between two binary volumes of the same shape.

    Dice is undefined when the reference has no foreground, so an empty
    `target` raises instead of returning a conventional 0 or 1. An empty
    `pred` against a non-empty `target` is a complete miss and scores 0.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape}, target {target.shape}")
    pred = pred.astype(bool)
    target = target.astype(bool)
    n_target = int(target.sum())
    if n_target == 0:
        raise ValueError("Dice is undefined for a reference volume without foreground")
    overlap = int((pred & target).sum())
    return 2.0 * overlap / (int(pred.sum()) + n_target)


@torch.no_grad()
def predict_volume(model, image: np.ndarray, device: str, batch_size: int,
                   threshold: float) -> np.ndarray:
    """Predict a binary (H, W, D) mask for one (H, W, D, C) image volume.

    Each axial slice is normalised exactly as in `BrainTumourSlices` (z-score
    per modality on that slice's non-zero voxels) and all D slices are
    predicted, in order.
    """
    if image.ndim != 4:
        raise ValueError(f"expected an (H, W, D, C) volume, got shape {image.shape}")
    depth = image.shape[2]
    slices = np.stack([
        np.stack([zscore(m) for m in image[:, :, si, :].transpose(2, 0, 1)])
        for si in range(depth)
    ]).astype(np.float32)  # (D, C, H, W)

    model.eval()
    masks = []
    for start in range(0, depth, batch_size):
        x = torch.from_numpy(slices[start:start + batch_size]).to(device)
        masks.append((torch.sigmoid(model(x)) > threshold)[:, 0].cpu().numpy())
    return np.concatenate(masks).transpose(1, 2, 0)  # (H, W, D)


def evaluate_cases(model, data_root, split: str, val_fraction: float, device: str,
                   batch_size: int, threshold: float) -> list:
    """Return `(image path, 3D Dice)` for every case of `split`.

    The target is whole tumour (any label > 0), as in training.
    """
    root = Path(data_root)
    results = []
    for case in split_cases(root, split, val_fraction):
        image = nib.load(root / case["image"].lstrip("./")).get_fdata()
        label = nib.load(root / case["label"].lstrip("./")).get_fdata()
        pred = predict_volume(model, image, device, batch_size, threshold)
        results.append((case["image"], dice_3d(pred, label > 0)))
    return results


def summarise(dices: list) -> dict:
    """Mean, sample SD and median of the per-case Dice values.

    The SD of a single case is undefined and is returned as None.
    """
    if not dices:
        raise ValueError("no Dice values to summarise")
    return {
        "mean": statistics.mean(dices),
        "sd": statistics.stdev(dices) if len(dices) > 1 else None,
        "median": statistics.median(dices),
    }


def sha256_of_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_record(results: list, checkpoint, split: str, val_fraction: float,
                 threshold: float) -> dict:
    """Everything needed to trace a reported per-case Dice back to its inputs.

    The checkpoint is recorded by file name and SHA-256, so the record does not
    hold a machine-specific path yet still identifies the exact weights. Dice
    values are stored unrounded. Batch size is left out because it does not
    change the result.
    """
    dices = [d for _, d in results]
    return {
        "metric": "3D Dice per case, whole tumour (label > 0), all axial slices",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": Path(checkpoint).name,
        "checkpoint_sha256": sha256_of_file(checkpoint),
        "split": split,
        "val_fraction": val_fraction,
        "threshold": threshold,
        "n_cases": len(dices),
        "summary": summarise(dices),
        "cases": [{"image": name, "dice": dice} for name, dice in results],
    }


def write_record(record: dict, out) -> None:
    """Write `record` as JSON to `out`, refusing to replace an existing file."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:  # "x" fails if the file exists
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="must equal the value used for training (default of BrainTumourSlices)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--out", default=None,
                   help="save the per-case Dice values, their summary and the settings as JSON "
                        "to this path; an existing file is never overwritten")
    args = p.parse_args(argv)

    # Checked before the evaluation so a long run is not lost at the last step.
    if args.out is not None and Path(args.out).exists():
        raise SystemExit(f"--out {args.out} already exists; refusing to overwrite a saved record")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(in_channels=4, num_classes=1).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))

    results = evaluate_cases(model, args.data_root, args.split, args.val_fraction,
                             device, args.batch_size, args.threshold)
    if not results:
        raise SystemExit(f"no cases in split {args.split!r}")
    for name, dice in results:
        print(f"{name}\t{dice:.4f}")
    summary = summarise([d for _, d in results])
    sd = "undefined (n=1)" if summary["sd"] is None else f"{summary['sd']:.4f}"
    print(f"Per-case 3D Dice ({args.split}, n={len(results)}): "
          f"mean {summary['mean']:.4f}, SD {sd}, median {summary['median']:.4f}")
    if args.out is not None:
        write_record(build_record(results, args.checkpoint, args.split, args.val_fraction,
                                  args.threshold), args.out)
        print(f"Saved record to {args.out}")
    return results


if __name__ == "__main__":
    main()
