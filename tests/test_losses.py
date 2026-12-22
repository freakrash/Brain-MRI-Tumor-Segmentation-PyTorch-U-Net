"""Known-value tests for the Dice metric and the Dice + BCE loss.

All tensors are small synthetic masks; no MRI data is needed.
"""

import math

import pytest
import torch

from src.losses import DiceBCELoss, dice_coefficient, hard_dice

# A logit of +/-20 gives a sigmoid probability within 2.1e-9 of 1 or 0, so the
# soft Dice of a "confident" prediction equals the Dice of the binary mask to
# far better than the tolerance used below.
CONFIDENT = 20.0
TOL = 1e-6


def mask(rows, cols, shape=(4, 4)):
    """Binary (1, 1, H, W) mask with ones on the given row and column slices."""
    m = torch.zeros(1, 1, *shape)
    m[0, 0, rows, cols] = 1.0
    return m


def confident_logits(binary_mask):
    """Logits that predict `binary_mask` with near-certain probability."""
    return (binary_mask * 2 - 1) * CONFIDENT


# Three reference cases on a 4x4 image. Each mask has 4 foreground pixels.
TARGET = mask(slice(0, 2), slice(0, 2))            # top-left 2x2
PRED_PERFECT = TARGET.clone()                      # overlap 4 -> Dice 2*4/(4+4) = 1
PRED_DISJOINT = mask(slice(2, 4), slice(2, 4))     # overlap 0 -> Dice 0
PRED_HALF = mask(slice(0, 2), slice(1, 3))         # overlap 2 -> Dice 2*2/(4+4) = 0.5

CASES = [
    pytest.param(PRED_PERFECT, 1.0, id="perfect-overlap"),
    pytest.param(PRED_DISJOINT, 0.0, id="no-overlap"),
    pytest.param(PRED_HALF, 0.5, id="half-overlap"),
]


@pytest.mark.parametrize("pred, expected", CASES)
def test_hard_dice_known_values(pred, expected):
    assert hard_dice(confident_logits(pred), TARGET) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("pred, expected", CASES)
def test_soft_dice_known_values(pred, expected):
    got = dice_coefficient(confident_logits(pred), TARGET).item()
    assert got == pytest.approx(expected, abs=TOL)


def test_hard_dice_thresholds_probabilities_at_one_half():
    # Logit +0.1 is probability 0.525 (foreground); logit -0.1 is 0.475 (background).
    weak_logits = (PRED_HALF * 2 - 1) * 0.1
    assert hard_dice(weak_logits, TARGET) == pytest.approx(0.5, abs=TOL)
    # With a stricter threshold nothing is predicted, so the overlap is zero.
    assert hard_dice(weak_logits, TARGET, thresh=0.9) == pytest.approx(0.0, abs=TOL)


def test_hard_dice_pools_the_pixels_of_a_batch():
    """The evaluation Dice is one Dice over the whole batch, not a per-sample mean.

    Sample A: target 4 px, prediction identical      -> overlap 4, Dice 1.
    Sample B: target 12 px, prediction 4 px disjoint -> overlap 0, Dice 0.
    Pooled:   2*4 / ((4 + 4) + (4 + 12)) = 8/24 = 1/3; the per-sample mean is 1/2.
    """
    target_b = mask(slice(0, 3), slice(0, 4))
    pred_b = mask(slice(3, 4), slice(0, 4))
    target = torch.cat([TARGET, target_b])
    logits = torch.cat([confident_logits(PRED_PERFECT), confident_logits(pred_b)])

    assert hard_dice(logits, target) == pytest.approx(1 / 3, abs=TOL)
    assert hard_dice(logits[:1], target[:1]) == pytest.approx(1.0, abs=TOL)
    assert hard_dice(logits[1:], target[1:]) == pytest.approx(0.0, abs=TOL)


EMPTY = torch.zeros(1, 1, 4, 4)
# sigmoid(-1000) is exactly 0 in float32, so no probability mass is predicted.
NOTHING_PREDICTED = torch.full((1, 1, 4, 4), -1000.0)


def test_both_dice_functions_score_empty_against_empty_as_one():
    # No predicted and no reference foreground: 0/0, scored 1 by convention.
    assert hard_dice(NOTHING_PREDICTED, EMPTY) == 1.0
    assert dice_coefficient(NOTHING_PREDICTED, EMPTY).item() == 1.0
    # The hard Dice only sees the thresholded mask, so weak background logits
    # (probability 0.475 everywhere) are also "nothing predicted".
    assert hard_dice(torch.full((1, 1, 4, 4), -0.1), EMPTY) == 1.0


def test_both_dice_functions_score_a_false_positive_on_an_empty_target_as_zero():
    one_pixel = mask(slice(0, 1), slice(0, 1))
    assert hard_dice(confident_logits(one_pixel), EMPTY) == 0.0
    assert hard_dice(confident_logits(1 - EMPTY), EMPTY) == 0.0
    # Soft Dice: 16 pixels at probability 1 -> eps / (16 + eps) = 6.25e-8.
    got = dice_coefficient(confident_logits(1 - EMPTY), EMPTY).item()
    assert got == pytest.approx(1e-6 / (16 + 1e-6), abs=1e-9)


def test_soft_dice_on_an_empty_target_falls_as_probability_mass_grows():
    # Zero logits: 16 pixels at probability 0.5 -> eps / (8 + eps) = 1.25e-7.
    # Only a prediction with no probability mass scores 1 (first test above).
    got = dice_coefficient(torch.zeros(1, 1, 4, 4), EMPTY).item()
    assert got == pytest.approx(1e-6 / (8 + 1e-6), abs=1e-9)


def test_hard_dice_empty_convention_applies_to_the_pooled_batch_only():
    # One empty-against-empty sample pooled with a half-overlap sample adds
    # nothing to numerator or denominator: the batch scores 0.5, not a mean
    # of 1 and 0.5.
    logits = torch.cat([NOTHING_PREDICTED, confident_logits(PRED_HALF)])
    target = torch.cat([EMPTY, TARGET])
    assert hard_dice(logits, target) == pytest.approx(0.5, abs=TOL)


def test_soft_dice_is_averaged_per_sample():
    # The metric is the mean of per-sample Dice, not Dice over pooled pixels.
    # The two samples have different mask sizes so the definitions disagree.
    big_target = mask(slice(0, 4), slice(0, 2))        # 8 foreground pixels
    big_pred = mask(slice(0, 4), slice(2, 4))          # 8 pixels, disjoint
    logits = torch.cat([confident_logits(PRED_PERFECT), confident_logits(big_pred)])
    target = torch.cat([TARGET, big_target])
    # Per-sample mean: (1 + 0) / 2 = 0.5.  Pooled: 2*4 / (12 + 12) = 1/3.
    assert dice_coefficient(logits, target).item() == pytest.approx(0.5, abs=TOL)


def test_dice_bce_loss_is_zero_for_a_perfect_confident_prediction():
    loss = DiceBCELoss()(confident_logits(TARGET), TARGET).item()
    assert loss == pytest.approx(0.0, abs=TOL)


def test_dice_bce_loss_known_value_for_uninformative_logits():
    # Zero logits give probability 0.5 everywhere. With a target that is half
    # foreground (8 of 16 pixels):
    #   soft Dice = 2 * (0.5 * 8) / (0.5 * 16 + 8) = 0.5  -> Dice term 0.5
    #   BCE       = -ln(0.5) = ln 2 for every pixel
    #   loss      = 0.5 * 0.5 + 0.5 * ln 2
    target = mask(slice(0, 4), slice(0, 2))
    logits = torch.zeros_like(target)
    loss = DiceBCELoss(dice_weight=0.5)(logits, target).item()
    assert loss == pytest.approx(0.25 + 0.5 * math.log(2), abs=TOL)


def test_dice_weight_selects_the_two_terms():
    target = mask(slice(0, 4), slice(0, 2))
    logits = torch.zeros_like(target)
    assert DiceBCELoss(dice_weight=1.0)(logits, target).item() == pytest.approx(0.5, abs=TOL)
    assert DiceBCELoss(dice_weight=0.0)(logits, target).item() == pytest.approx(math.log(2), abs=TOL)


def test_loss_is_lower_for_a_better_prediction():
    criterion = DiceBCELoss()
    perfect = criterion(confident_logits(PRED_PERFECT), TARGET).item()
    half = criterion(confident_logits(PRED_HALF), TARGET).item()
    disjoint = criterion(confident_logits(PRED_DISJOINT), TARGET).item()
    assert perfect < half < disjoint


def test_loss_gradient_reaches_the_logits():
    logits = torch.zeros_like(TARGET, requires_grad=True)
    DiceBCELoss()(logits, TARGET).backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum().item() > 0
