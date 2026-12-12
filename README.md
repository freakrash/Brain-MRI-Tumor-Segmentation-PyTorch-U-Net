# Brain MRI Tumor Segmentation — PyTorch U-Net

Whole-tumor segmentation on multi-modal brain MRI (FLAIR, T1, T1ce, T2) using a 2D U-Net, written for the [Medical Segmentation Decathlon](http://medicaldecathlon.com) Task01_BrainTumour dataset (BraTS-derived, 484 labeled cases).

**Status: not yet trained; results pending.** This repository holds the training and evaluation code only. No completed training run is recorded here yet, so there are no metrics, checkpoints or prediction figures to show.

## Highlights

- Multi-modal input (4 MRI sequences as channels), per-modality z-score normalization on brain voxels only
- Combined Dice + BCE loss to handle severe foreground/background class imbalance
- Mixed-precision training (AMP), cosine LR schedule, tumor-slice sampling to avoid empty-slice domination
- Instance normalization (standard for medical imaging, robust to small batch sizes)
- Reproducible train/val split, best-checkpoint selection on validation Dice

## Results

Pending. No validation Dice is reported because no completed training run exists yet.
The validation Dice and a figure of predictions will be added here once a real training run exists.

## Setup

```bash
pip install -r requirements.txt
# Download Task01_BrainTumour from http://medicaldecathlon.com and extract
```

## Train

```bash
python -m src.train --data-root /path/to/Task01_BrainTumour --epochs 50
```

## Generate prediction figures

This needs a checkpoint from a completed training run and writes `figures/predictions.png`.

```bash
python -m src.visualize --data-root /path/to/Task01_BrainTumour --checkpoint checkpoints/best.pt
```

## Tests

[![tests](https://github.com/freakrash/Brain-MRI-Tumor-Segmentation-PyTorch-U-Net/actions/workflows/tests.yml/badge.svg)](https://github.com/freakrash/Brain-MRI-Tumor-Segmentation-PyTorch-U-Net/actions/workflows/tests.yml)

```bash
pip install pytest
pytest
```

The same tests run on every push through GitHub Actions (`.github/workflows/tests.yml`, Python 3.11, CPU only). The tests need no dataset:

- `test_losses.py` checks the Dice metric and the Dice + BCE loss against hand-computed values on small synthetic masks.
- `test_train_step.py` is a smoke test. It writes a few tiny random NIfTI volumes to a temporary folder, loads them through the dataset class and runs the training step used by `src/train.py` on the CPU. It shows that data loading, model, loss and optimiser run together; it is not evidence of segmentation quality.

## Structure

```
src/
  model.py      # U-Net architecture
  dataset.py    # NIfTI loading, normalization, tumor-slice indexing
  losses.py     # Dice+BCE loss, Dice metric
  train.py      # AMP training loop, checkpointing
  visualize.py  # Prediction overlay figures
tests/
  test_losses.py  # Known-value tests for the Dice metric and loss
  test_train_step.py  # Smoke test: one training step on a tiny random volume
```

## Notes

Research/portfolio project on public data — not a medical device and not for clinical use.
