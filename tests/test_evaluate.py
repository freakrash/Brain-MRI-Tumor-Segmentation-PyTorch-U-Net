"""Known-value tests for the per-case 3D Dice evaluation.

Volumes are small synthetic NIfTI files written to a temporary folder. The
"models" are stubs with a known output, so every expected Dice is computed by
hand; no trained network and no MRI data are involved.
"""

import json

import nibabel as nib
import numpy as np
import pytest
import torch

from src.dataset import BrainTumourSlices, split_cases
from src.evaluate import dice_3d, evaluate_cases, main, predict_volume
from src.model import UNet

# The U-Net pools four times and uses instance norm, so 32x32 is the smallest
# slice it accepts (2x2 at the bottleneck).
HEIGHT, WIDTH, DEPTH, MODALITIES = 32, 32, 4, 4
VOXELS = HEIGHT * WIDTH * DEPTH  # 4096
N_CASES = 5
VAL_FRACTION = 0.4  # int(5 * 0.4) = 2 validation cases: case_000 and case_001
TOL = 1e-9

# Tumour boxes (rows, cols, slice) per case. Slices not listed have no tumour.
# case_000: 4x4 on slices 1 and 2, at different positions -> 32 voxels
# case_001: 8x8 on slice 0 only                           -> 64 voxels
BOXES = {
    0: [((2, 6), (2, 6), 1), ((8, 12), (9, 13), 2)],
    1: [((4, 12), (4, 12), 0)],
}
DEFAULT_BOXES = [((0, 4), (0, 4), 3)]
TUMOUR_VOXELS = {0: 32, 1: 64}


class ConstantLogit(torch.nn.Module):
    """Predicts the same logit for every pixel."""

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0], 1, *x.shape[2:]), self.value)


class BrightIsTumour(torch.nn.Module):
    """Foreground wherever the first (z-scored) modality is above its slice mean."""

    def forward(self, x):
        return torch.where(x[:, :1] > 0, 20.0, -20.0)


def write_case(root, i):
    """Image is 1 everywhere and 100 inside the tumour, in all modalities."""
    label = np.zeros((HEIGHT, WIDTH, DEPTH), dtype=np.uint8)
    for (r0, r1), (c0, c1), s in BOXES.get(i, DEFAULT_BOXES):
        label[r0:r1, c0:c1, s] = 1
    image = np.where(label[..., None] > 0, 100.0, 1.0) * np.ones(MODALITIES)
    name = f"case_{i:03d}"
    nib.save(nib.Nifti1Image(image.astype(np.float32), np.eye(4)), root / "imagesTr" / f"{name}.nii.gz")
    nib.save(nib.Nifti1Image(label, np.eye(4)), root / "labelsTr" / f"{name}.nii.gz")
    return {"image": f"./imagesTr/{name}.nii.gz", "label": f"./labelsTr/{name}.nii.gz"}


@pytest.fixture
def data_root(tmp_path):
    (tmp_path / "imagesTr").mkdir()
    (tmp_path / "labelsTr").mkdir()
    # Written in reverse order: the split must depend on the sorted paths only.
    cases = [write_case(tmp_path, i) for i in reversed(range(N_CASES))]
    (tmp_path / "dataset.json").write_text(json.dumps({"training": cases}))
    return tmp_path


def run(model, data_root, **overrides):
    kwargs = dict(split="val", val_fraction=VAL_FRACTION, device="cpu", batch_size=3, threshold=0.5)
    kwargs.update(overrides)
    return evaluate_cases(model, data_root, **kwargs)


def box(shape, rows, cols, slices):
    m = np.zeros(shape, dtype=bool)
    m[rows, cols, slices] = True
    return m


# --- dice_3d -----------------------------------------------------------------

SHAPE = (4, 4, 3)
TARGET = box(SHAPE, slice(0, 2), slice(0, 2), slice(0, 2))  # 8 voxels


@pytest.mark.parametrize("pred, expected", [
    pytest.param(TARGET.copy(), 1.0, id="perfect"),                                    # 2*8/(8+8)
    pytest.param(box(SHAPE, slice(2, 4), slice(2, 4), slice(0, 2)), 0.0, id="disjoint"),
    pytest.param(box(SHAPE, slice(0, 2), slice(0, 2), slice(1, 3)), 0.5, id="half"),   # 2*4/(8+8)
    pytest.param(np.ones(SHAPE, dtype=bool), 2 / 7, id="all-foreground"),              # 2*8/(48+8)
    pytest.param(np.zeros(SHAPE, dtype=bool), 0.0, id="empty-prediction"),
])
def test_dice_3d_known_values(pred, expected):
    assert dice_3d(pred, TARGET) == pytest.approx(expected, abs=TOL)


def test_dice_3d_refuses_an_empty_reference():
    with pytest.raises(ValueError, match="undefined"):
        dice_3d(TARGET, np.zeros(SHAPE, dtype=bool))


def test_dice_3d_refuses_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        dice_3d(np.zeros((4, 4, 2), dtype=bool), TARGET)


# --- split -------------------------------------------------------------------

def test_split_cases_matches_the_training_dataset(data_root):
    val = split_cases(data_root, "val", VAL_FRACTION)
    train = split_cases(data_root, "train", VAL_FRACTION)

    assert [c["image"] for c in val] == ["./imagesTr/case_000.nii.gz", "./imagesTr/case_001.nii.gz"]
    assert len(train) == 3
    assert BrainTumourSlices(str(data_root), split="val", val_fraction=VAL_FRACTION).cases == val
    assert BrainTumourSlices(str(data_root), split="train", val_fraction=VAL_FRACTION).cases == train


def test_split_cases_refuses_an_unknown_split(data_root):
    with pytest.raises(ValueError, match="split must be"):
        split_cases(data_root, "test", VAL_FRACTION)


# --- per-case evaluation -----------------------------------------------------

def test_all_foreground_model_scores_every_slice_of_each_case(data_root):
    """Predicting foreground everywhere gives Dice 2*T / (V + T) per case.

    V is the full volume (4096 voxels), so tumour-free slices count against the
    model. Had only tumour slices been scored, case_000 would give
    2*32/(2048+32) instead of 2*32/(4096+32).
    """
    results = run(ConstantLogit(20.0), data_root)

    assert [name for name, _ in results] == ["./imagesTr/case_000.nii.gz", "./imagesTr/case_001.nii.gz"]
    expected = [2 * t / (VOXELS + t) for t in (TUMOUR_VOXELS[0], TUMOUR_VOXELS[1])]
    assert [d for _, d in results] == pytest.approx(expected, abs=TOL)
    assert expected == pytest.approx([64 / 4128, 128 / 4160], abs=TOL)


def test_all_background_model_scores_zero(data_root):
    assert [d for _, d in run(ConstantLogit(-20.0), data_root)] == [0.0, 0.0]


def test_model_that_finds_the_tumour_scores_one(data_root):
    """Tumour sits at a different place on each slice, so this also checks that
    predicted slices are reassembled in the right order and orientation."""
    assert [d for _, d in run(BrightIsTumour(), data_root)] == [1.0, 1.0]


def test_result_does_not_depend_on_batch_size(data_root):
    assert run(BrightIsTumour(), data_root, batch_size=1) == run(BrightIsTumour(), data_root, batch_size=8)


def test_predict_volume_returns_a_mask_of_the_volume_shape(data_root):
    image = nib.load(data_root / "imagesTr" / "case_000.nii.gz").get_fdata()
    pred = predict_volume(BrightIsTumour(), image, device="cpu", batch_size=3, threshold=0.5)

    assert pred.shape == (HEIGHT, WIDTH, DEPTH) and pred.dtype == bool
    assert pred.sum() == TUMOUR_VOXELS[0]
    assert not pred[:, :, 0].any() and not pred[:, :, 3].any()


def test_command_line_runs_with_a_saved_checkpoint(data_root, tmp_path, capsys):
    """Smoke test of the script with an untrained U-Net: it runs and reports
    one Dice per validation case. The values themselves mean nothing."""
    torch.manual_seed(0)
    checkpoint = tmp_path / "random.pt"
    torch.save(UNet(in_channels=MODALITIES, num_classes=1).state_dict(), checkpoint)

    results = main(["--data-root", str(data_root), "--checkpoint", str(checkpoint),
                    "--val-fraction", str(VAL_FRACTION), "--batch-size", "2"])

    assert len(results) == 2
    assert all(0.0 <= d <= 1.0 for _, d in results)
    assert "Per-case 3D Dice (val, n=2)" in capsys.readouterr().out
