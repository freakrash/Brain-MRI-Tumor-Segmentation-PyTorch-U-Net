"""Training script.

Usage:
    python -m src.train --data-root /path/to/Task01_BrainTumour --epochs 50
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import BrainTumourSlices
from .losses import DiceBCELoss, hard_dice
from .model import UNet


def train_step(model, x, y, criterion, opt, scaler, device: str) -> float:
    """Run one optimisation step on one batch and return the batch loss.

    Mixed precision is used only on CUDA; on CPU the autocast context and the
    gradient scaler are disabled and the step is a plain backward + update.
    """
    use_amp = device == "cuda"
    x, y = x.to(device), y.to(device)
    opt.zero_grad()
    with torch.autocast(device_type=device, enabled=use_amp):
        loss = criterion(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.item()


def main(argv=None):
    """Train and keep the checkpoint with the best validation Dice.

    `argv` defaults to the command line; tests pass a list instead.
    """
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader worker processes (0 loads in the main process)")
    args = p.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = BrainTumourSlices(args.data_root, split="train")
    val_ds = BrainTumourSlices(args.data_root, split="val")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers,
                          pin_memory=(device == "cuda"))  # pinning only speeds up CUDA copies
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.num_workers)

    model = UNet(in_channels=4, num_classes=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    criterion = DiceBCELoss()
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))

    Path(args.out).mkdir(exist_ok=True)
    best_dice = 0.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for x, y in train_dl:
            loss = train_step(model, x, y, criterion, opt, scaler, device)
            train_loss += loss * x.size(0)
        sched.step()

        model.eval()
        dices = []
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                dices.append(hard_dice(model(x), y))
        val_dice = sum(dices) / max(len(dices), 1)
        print(f"epoch {epoch+1:03d} | loss {train_loss/len(train_ds):.4f} | val Dice {val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), Path(args.out) / "best.pt")

    print(f"Best val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
