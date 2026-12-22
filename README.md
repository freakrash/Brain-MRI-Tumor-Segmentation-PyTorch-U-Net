# Brain MRI Tumor Segmentation — PyTorch U-Net

Whole-tumor segmentation on multi-modal brain MRI (FLAIR, T1, T1ce, T2) using a 2D U-Net, written for the [Medical Segmentation Decathlon](http://medicaldecathlon.com) Task01_BrainTumour dataset (BraTS-derived, 484 labeled cases).

**Status: not yet trained; results pending.** This repository holds the training and evaluation code only. No completed training run is recorded here yet, so there are no metrics, checkpoints or prediction figures to show.

## Highlights

- Multi-modal input (4 MRI sequences as channels). Each 2D slice is z-scored separately per modality, using only that slice's voxels with positive intensity; background stays 0. The statistics are per slice, not per volume, so intensity differences between slices of one scan are removed
- Combined Dice + BCE loss to handle severe foreground/background class imbalance
- Mixed-precision training (AMP), cosine LR schedule, tumor-slice sampling to avoid empty-slice domination
- Instance normalization (standard for medical imaging, robust to small batch sizes)
- Fixed train/val split by sorted case order, best-checkpoint selection on validation Dice (computed on tumour slices only; see Results)

## Results

Pending. No validation Dice is reported because no completed training run exists yet.
The validation Dice and a figure of predictions will be added here once a real training run exists.

### What the validation Dice in `src/train.py` measures

When a number is reported, it will be the "val Dice" printed by `src/train.py` unless stated otherwise. That number is narrower than the per-case Dice used in the BraTS and Decathlon literature and must not be compared with it:

- **Tumour slices only.** `BrainTumourSlices` keeps an axial slice only if it has at least 10 tumour pixels (`min_tumor_pixels`), and it applies this to the validation split as well as the training split. Slices without tumour are never scored, so false positives on tumour-free slices do not lower the number.
- **Pooled per batch, not per case.** `hard_dice` thresholds the sigmoid output at 0.5 and computes one Dice over all pixels of a batch of 2D slices. The epoch value is the unweighted mean over batches, so a smaller last batch counts as much as a full one. It is not a 3D Dice per patient averaged over patients. A batch with no tumour pixel and no predicted pixel scores 1 (the same value the soft Dice in the loss gives); with the 10-pixel slice filter this case does not occur in `src/train.py`. `src/evaluate.py` instead refuses a validation case without tumour.
- **No held-out test set.** The validation cases are the first 20% of the Decathlon training cases in sorted file order (a fixed split, not a random one). The same cases select the best checkpoint, so the best validation Dice is an optimistic estimate.

`src/evaluate.py` computes the stricter number: it predicts every axial slice of each validation case, tumour-free slices included, computes one 3D Dice per case and reports the mean, SD and median over cases. It has been checked on synthetic volumes only (see Tests); it has not been run on a trained model, so no per-case Dice is reported here. It uses the same validation cases that select the checkpoint, so it is still not a held-out test result.

## Setup

```bash
pip install -r requirements.txt
# Download Task01_BrainTumour from http://medicaldecathlon.com and extract
```

## Train

```bash
python -m src.train --data-root /path/to/Task01_BrainTumour --epochs 50
```

Data loading uses 4 worker processes by default; `--num-workers 0` loads in the main process, which is slower but easier to debug. Memory pinning is used only on a CUDA GPU. The checkpoint with the highest validation Dice is saved as `checkpoints/best.pt` (change the folder with `--out`).

**Limit: the loss assumes every training slice has tumour.** The soft Dice in the loss (`dice_coefficient`, `eps=1e-6`) is computed per slice. On a slice with no tumour pixel it is near 1 only if the predicted probabilities over the whole slice add up to much less than 1e-6. A correct, confident background prediction does not: probability 0.001 on every pixel of a 240x240 slice adds up to 57.6 and gives a Dice of about 2e-8, so that slice adds a Dice loss term of almost 1 for a correct answer. This cannot happen with the default `min_tumor_pixels=10`, because every slice the dataset keeps has at least 10 tumour pixels. Do not train with `min_tumor_pixels=0` without changing the loss first (for example a larger smoothing term, or leaving tumour-free slices out of the Dice part); either change alters training, so results from before and after would not be comparable. The BCE part of the loss and the validation metric `hard_dice` are not affected.

## Evaluate per case

This needs a checkpoint from a completed training run. It prints one 3D Dice per validation case and their mean, SD and median.

```bash
python -m src.evaluate --data-root /path/to/Task01_BrainTumour --checkpoint checkpoints/best.pt \
    --out results/val_dice.json
```

`--out` is optional. It saves a JSON record of the run: the unrounded Dice of every case, the mean, SD and median, and the settings that produced them (checkpoint file name and SHA-256, split, validation fraction, threshold, time of the run). An existing file is never overwritten, so a saved record cannot be replaced by a later run by accident.

## Generate prediction figures

This needs a checkpoint from a completed training run and writes `figures/predictions.png`.

```bash
python -m src.visualize --data-root /path/to/Task01_BrainTumour --checkpoint checkpoints/best.pt
```

## Tests

[![tests](https://github.com/freakrash/Brain-MRI-Tumor-Segmentation-PyTorch-U-Net/actions/workflows/tests.yml/badge.svg)](https://github.com/freakrash/Brain-MRI-Tumor-Segmentation-PyTorch-U-Net/actions/workflows/tests.yml)

```bash
pip install -r requirements-dev.txt   # requirements.txt plus pytest
pytest
```

The same tests run on every push through GitHub Actions (`.github/workflows/tests.yml`, Python 3.11, CPU only). The tests need no dataset:

- `test_losses.py` checks the Dice metric and the Dice + BCE loss against hand-computed values on small synthetic masks, including that the evaluation Dice pools the pixels of a batch and that both Dice functions score empty against empty as 1 and a false positive on an empty target as 0.
- `test_evaluate.py` checks the per-case 3D Dice against hand-computed values, using small synthetic volumes and stub models with a known output (all foreground, all background, exact tumour). It confirms that tumour-free slices are scored and that slices are reassembled in order, and that the record saved by `--out` holds the same values and settings as the run.
- `test_dataset.py` checks the z-score normalization: on each slice the non-zero voxels end with mean 0 and SD 1, background stays 0, an empty slice is returned unchanged, and two slices of one volume are normalized separately.
- `test_train_step.py` is a smoke test. It writes a few tiny random NIfTI volumes to a temporary folder, loads them through the dataset class and runs the training step used by `src/train.py` on the CPU. It also runs the script's `main()` for one epoch (training, validation, logging) and checks that the saved checkpoint loads back into the U-Net, and that `--num-workers` reaches both data loaders. It shows that data loading, model, loss, optimiser and checkpointing run together; it is not evidence of segmentation quality.

## Structure

```
src/
  model.py      # U-Net architecture
  dataset.py    # NIfTI loading, normalization, tumor-slice indexing
  losses.py     # Dice+BCE loss, Dice metric
  train.py      # AMP training loop, checkpointing
  evaluate.py   # Per-case 3D Dice over all slices of each validation case, optional JSON record
  visualize.py  # Prediction overlay figures
tests/
  test_losses.py  # Known-value tests for the Dice metric and loss
  test_evaluate.py  # Known-value tests for the per-case 3D Dice
  test_dataset.py  # Tests for the per-slice z-score normalization
  test_train_step.py  # Smoke test: one training step and one full epoch on tiny random volumes
```

## Notes

Research/portfolio project on public data — not a medical device and not for clinical use.
