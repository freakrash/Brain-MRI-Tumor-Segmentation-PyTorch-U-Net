# Brain MRI Tumor Segmentation — PyTorch U-Net

Whole-tumor segmentation on multi-modal brain MRI (FLAIR, T1, T1ce, T2) using a 2D U-Net, trained on the [Medical Segmentation Decathlon](http://medicaldecathlon.com) Task01_BrainTumour dataset (BraTS-derived, 484 labeled cases).

![predictions](figures/predictions.png)

## Highlights

- Multi-modal input (4 MRI sequences as channels), per-modality z-score normalization on brain voxels only
- Combined Dice + BCE loss to handle severe foreground/background class imbalance
- Mixed-precision training (AMP), cosine LR schedule, tumor-slice sampling to avoid empty-slice domination
- Instance normalization (standard for medical imaging, robust to small batch sizes)
- Reproducible train/val split, best-checkpoint selection on validation Dice

## Results

| Metric | Validation |
|---|---|
| Dice (whole tumor) | _fill in after training_ |

Typical published 2D U-Net baselines on this task reach ~0.85–0.90 whole-tumor Dice.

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

```bash
python -m src.visualize --data-root /path/to/Task01_BrainTumour --checkpoint checkpoints/best.pt
```

## Structure

```
src/
  model.py      # U-Net architecture
  dataset.py    # NIfTI loading, normalization, tumor-slice indexing
  losses.py     # Dice+BCE loss, Dice metric
  train.py      # AMP training loop, checkpointing
  visualize.py  # Prediction overlay figures
```

## Notes

Research/portfolio project on public data — not a medical device and not for clinical use.
