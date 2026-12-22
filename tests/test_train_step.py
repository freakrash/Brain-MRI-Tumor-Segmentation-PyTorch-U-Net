"""Smoke test: one real training step on a tiny random volume.

A small Decathlon-style dataset (random 4-modality NIfTI volumes with a
synthetic square "tumour") is written to a temporary folder, read back through
`BrainTumourSlices`, and passed through the same `train_step` that
`src/train.py` uses in its training loop. This proves the data loading, model,
loss and optimiser run together; it says nothing about segmentation quality.
"""

import json
import math

import nibabel as nib
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.dataset import BrainTumourSlices
from src.losses import DiceBCELoss
from src.model import UNet
from src.train import train_step

# The U-Net pools four times, so height and width must be multiples of 16.
HEIGHT, WIDTH, DEPTH, MODALITIES = 32, 32, 4, 4
N_CASES = 5
TUMOUR_SLICES = (1, 2)  # slices 0 and 3 are left without tumour
SEED = 0
LEARNING_RATE = 3e-4  # the default of src/train.py


def write_case(root, name, rng):
    """Write one random image volume and its label volume as NIfTI files."""
    image = rng.uniform(1.0, 100.0, size=(HEIGHT, WIDTH, DEPTH, MODALITIES)).astype(np.float32)
    label = np.zeros((HEIGHT, WIDTH, DEPTH), dtype=np.uint8)
    for s in TUMOUR_SLICES:
        label[8:20, 10:22, s] = 1  # 144 tumour pixels per slice
    nib.save(nib.Nifti1Image(image, np.eye(4)), root / "imagesTr" / f"{name}.nii.gz")
    nib.save(nib.Nifti1Image(label, np.eye(4)), root / "labelsTr" / f"{name}.nii.gz")
    return {"image": f"./imagesTr/{name}.nii.gz", "label": f"./labelsTr/{name}.nii.gz"}


@pytest.fixture
def data_root(tmp_path):
    rng = np.random.default_rng(SEED)
    (tmp_path / "imagesTr").mkdir()
    (tmp_path / "labelsTr").mkdir()
    cases = [write_case(tmp_path, f"case_{i:03d}", rng) for i in range(N_CASES)]
    (tmp_path / "dataset.json").write_text(json.dumps({"training": cases}))
    return tmp_path


@pytest.fixture
def training_parts():
    torch.manual_seed(SEED)
    model = UNet(in_channels=MODALITIES, num_classes=1)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scaler = torch.amp.GradScaler(enabled=False)  # CPU: no mixed precision
    return model, DiceBCELoss(), opt, scaler


def first_batch(data_root):
    dataset = BrainTumourSlices(str(data_root), split="train")
    return next(iter(DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)))


def test_dataset_indexes_only_tumour_slices(data_root):
    """4 of the 5 cases are training cases, each with 2 tumour slices."""
    train = BrainTumourSlices(str(data_root), split="train")
    val = BrainTumourSlices(str(data_root), split="val")

    assert len(train) == 4 * len(TUMOUR_SLICES)
    assert len(val) == 1 * len(TUMOUR_SLICES)
    assert {slice_idx for _, slice_idx in train.index} == set(TUMOUR_SLICES)
    # The validation split is filtered the same way: tumour-free slices are not scored.
    assert {slice_idx for _, slice_idx in val.index} == set(TUMOUR_SLICES)


def test_batch_has_expected_shape_and_binary_target(data_root):
    x, y = first_batch(data_root)

    assert x.shape == (4, MODALITIES, HEIGHT, WIDTH)
    assert y.shape == (4, 1, HEIGHT, WIDTH)
    assert x.dtype == torch.float32 and y.dtype == torch.float32
    assert set(y.unique().tolist()) == {0.0, 1.0}
    assert y.sum().item() == 4 * 144


def test_one_training_step_runs_and_updates_the_model(data_root, training_parts):
    model, criterion, opt, scaler = training_parts
    x, y = first_batch(data_root)
    before = [p.detach().clone() for p in model.parameters()]

    model.train()
    loss = train_step(model, x, y, criterion, opt, scaler, device="cpu")

    assert isinstance(loss, float)
    assert math.isfinite(loss) and loss > 0.0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} has a non-finite gradient"
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_repeated_steps_on_one_batch_reduce_the_loss(data_root, training_parts):
    """Ten steps on the same batch must lower the loss if gradients are wired correctly."""
    model, criterion, opt, scaler = training_parts
    x, y = first_batch(data_root)

    model.train()
    losses = [train_step(model, x, y, criterion, opt, scaler, device="cpu") for _ in range(10)]

    assert losses[-1] < losses[0]


def run_main(data_root, out, *extra):
    """Run the training script's main() on the synthetic dataset, one worker-free epoch."""
    from src.train import main

    torch.manual_seed(SEED)
    main(["--data-root", str(data_root), "--epochs", "1", "--batch-size", "4",
          "--num-workers", "0", "--out", str(out), *extra])


def test_main_runs_one_epoch_and_saves_a_loadable_checkpoint(data_root, tmp_path, capsys):
    """The whole epoch loop: training, validation, logging and checkpoint saving."""
    out = tmp_path / "checkpoints"
    run_main(data_root, out)

    lines = capsys.readouterr().out.splitlines()
    epoch_lines = [line for line in lines if line.startswith("epoch ")]
    assert len(epoch_lines) == 1 and epoch_lines[0].startswith("epoch 001 | loss ")
    val_dice = float(epoch_lines[0].rsplit("val Dice ", 1)[1])
    assert 0.0 < val_dice <= 1.0
    assert lines[-1] == f"Best val Dice: {val_dice:.4f}"

    checkpoint = out / "best.pt"
    assert checkpoint.is_file()
    model = UNet(in_channels=MODALITIES, num_classes=1)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))  # strict: every key matches


def test_num_workers_option_reaches_both_loaders(data_root, tmp_path, monkeypatch):
    import src.train

    seen = []
    real_loader = src.train.DataLoader

    def recording_loader(*args, **kwargs):
        seen.append(kwargs.get("num_workers"))
        return real_loader(*args, **kwargs)

    monkeypatch.setattr(src.train, "DataLoader", recording_loader)
    run_main(data_root, tmp_path / "checkpoints")
    assert seen == [0, 0]
