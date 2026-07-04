"""Overlay predicted vs ground-truth masks on FLAIR slices — portfolio figures.

Usage:
    python -m src.visualize --data-root /path/to/Task01_BrainTumour \
        --checkpoint checkpoints/best.pt --n 6 --out figures/
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import BrainTumourSlices
from .model import UNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--out", default="figures")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = UNet(in_channels=4, num_classes=1).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    ds = BrainTumourSlices(args.data_root, split="val")
    dl = DataLoader(ds, batch_size=1, shuffle=True)
    Path(args.out).mkdir(exist_ok=True)

    fig, axes = plt.subplots(args.n, 3, figsize=(9, 3 * args.n))
    with torch.no_grad():
        for i, (x, y) in enumerate(dl):
            if i >= args.n:
                break
            pred = (torch.sigmoid(model(x.to(device))) > 0.5).cpu().numpy()[0, 0]
            flair = x.numpy()[0, 0]
            gt = y.numpy()[0, 0]
            for j, (img, title) in enumerate(
                [(None, "FLAIR"), (gt, "Ground truth"), (pred, "Prediction")]
            ):
                ax = axes[i, j]
                ax.imshow(flair, cmap="gray")
                if img is not None:
                    ax.imshow(np.ma.masked_where(img == 0, img), cmap="autumn", alpha=0.5)
                ax.set_title(title if i == 0 else "")
                ax.axis("off")

    plt.tight_layout()
    out_path = Path(args.out) / "predictions.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
