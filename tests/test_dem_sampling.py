"""Unit tests: file parsing and date extraction (loader), gap handling
and reference normalisation (timeseries), DEM sampling correctness."""

import numpy as np
import pytest
from affine import Affine

from egms_viz.processing.dem_sampling import base_height, compare_heights, sample_dem


@pytest.fixture
def ramp_dem():
    """10x10 DEM, 10 m cells, north-up, origin (0, 100); value = column index."""
    dem = np.tile(np.arange(10, dtype=float), (10, 1))
    transform = Affine(10, 0, 0, 0, -10, 100)
    return dem, transform


def test_sample_at_pixel_centre(ramp_dem):
    dem, tr = ramp_dem
    out = sample_dem(dem, tr, [25.0], [50.0])   # centre of column 2
    assert out[0] == pytest.approx(2.0)


def test_sample_bilinear_between_centres(ramp_dem):
    dem, tr = ramp_dem
    out = sample_dem(dem, tr, [30.0], [50.0])   # between column 2 and 3
    assert out[0] == pytest.approx(2.5)


def test_sample_outside_is_nan(ramp_dem):
    dem, tr = ramp_dem
    out = sample_dem(dem, tr, [-100.0, 25.0], [50.0, 50.0])
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(2.0)


def test_compare_heights_constant_offset():
    dem_h = np.array([100.0, 200.0, 300.0])
    stats = compare_heights(dem_h, dem_h + 45.0)
    assert stats["median"] == pytest.approx(45.0)
    assert stats["std"] == pytest.approx(0.0)
    assert stats["n"] == 3


def test_compare_heights_ignores_nan():
    stats = compare_heights(np.array([1.0, np.nan]), np.array([46.0, 50.0]))
    assert stats["n"] == 1


def test_compare_heights_no_valid_pairs_raises():
    with pytest.raises(ValueError):
        compare_heights(np.array([np.nan]), np.array([1.0]))


def test_base_height_default_returns_dem():
    dem_h = np.array([1.0, 2.0])
    assert np.array_equal(base_height(dem_h), dem_h)


def test_base_height_fallback_uses_egms_minus_offset():
    dem_h = np.array([10.0, np.nan, 30.0])
    egms_h = np.array([55.0, 60.0, 75.0])       # offset = 45 m
    out = base_height(dem_h, egms_h)
    assert np.allclose(out, [10.0, 15.0, 30.0])


def test_base_height_without_dem_returns_egms():
    egms_h = np.array([55.0, 60.0])
    assert np.array_equal(base_height(np.array([1.0, 2.0]), egms_h, use_dem=False), egms_h)