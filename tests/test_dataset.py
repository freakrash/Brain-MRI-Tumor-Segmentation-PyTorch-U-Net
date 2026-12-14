"""Tests for `zscore`, the intensity normalization used for training and evaluation.

`zscore` works on one 2D slice of one modality: the mean and SD come from that
slice's non-zero voxels only, and background voxels are set to 0. These tests
pin that behaviour, including that it is per slice and not per volume.
"""

import numpy as np
import pytest

from src.dataset import zscore


def _slice_with_background(rng, fg_mean, fg_sd):
    x = np.zeros((16, 16))
    x[4:12, 4:12] = rng.normal(fg_mean, fg_sd, size=(8, 8)).clip(min=1.0)
    return x


def test_nonzero_voxels_get_mean_0_and_sd_1():
    rng = np.random.default_rng(0)
    x = _slice_with_background(rng, fg_mean=500.0, fg_sd=80.0)
    mask = x > 0
    z = zscore(x.copy())
    assert z[mask].mean() == pytest.approx(0.0, abs=1e-6)
    assert z[mask].std() == pytest.approx(1.0, abs=1e-6)


def test_background_stays_zero():
    rng = np.random.default_rng(1)
    x = _slice_with_background(rng, fg_mean=300.0, fg_sd=50.0)
    z = zscore(x.copy())
    assert np.all(z[x == 0] == 0)


def test_empty_slice_is_returned_unchanged():
    x = np.zeros((8, 8))
    np.testing.assert_array_equal(zscore(x.copy()), x)


def test_known_values():
    # Non-zero voxels 1, 2, 3: mean 2, population SD sqrt(2/3).
    x = np.array([[0.0, 1.0], [2.0, 3.0]])
    sd = np.sqrt(2.0 / 3.0)
    expected = np.array([[0.0, -1.0 / sd], [0.0, 1.0 / sd]])
    np.testing.assert_allclose(zscore(x.copy()), expected, rtol=1e-6)


def test_slices_are_normalized_separately_not_per_volume():
    # Two slices of one volume with very different brightness. Per-slice
    # normalization brings both to mean 0; whole-volume statistics would not.
    rng = np.random.default_rng(2)
    dark = _slice_with_background(rng, fg_mean=100.0, fg_sd=10.0)
    bright = _slice_with_background(rng, fg_mean=1000.0, fg_sd=10.0)
    for x in (dark, bright):
        mask = x > 0
        assert zscore(x.copy())[mask].mean() == pytest.approx(0.0, abs=1e-6)

    volume = np.stack([dark, bright])
    mask = volume > 0
    vol_mean, vol_sd = volume[mask].mean(), volume[mask].std()
    dark_under_volume_stats = (dark[dark > 0] - vol_mean) / vol_sd
    assert dark_under_volume_stats.mean() < -0.5
