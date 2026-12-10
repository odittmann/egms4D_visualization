"""Unit tests: file parsing and date extraction (loader), gap handling
and reference normalisation (timeseries), DEM sampling correctness."""

import numpy as np
import pandas as pd
import pytest

from egms_viz.processing.timeseries import prepare_timeseries

DATES = pd.date_range("2020-01-01", periods=5, freq="D")


def test_normalize_to_first_epoch():
    out, idx = prepare_timeseries(np.array([[5.0, 6, 7, 8, 9]]), DATES)
    assert np.allclose(out, [[0, 1, 2, 3, 4]])
    assert len(idx) == 5


def test_no_normalize_keeps_values():
    vals = np.array([[5.0, 6, 7, 8, 9]])
    out, _ = prepare_timeseries(vals, DATES, normalize=False)
    assert np.allclose(out, vals)


def test_gap_is_interpolated():
    vals = np.array([[1.0, np.nan, 3.0, 4.0, 5.0]])
    out, _ = prepare_timeseries(vals, DATES, normalize=False)
    assert out[0, 1] == pytest.approx(2.0)


def test_fill_gaps_disabled_keeps_nan():
    vals = np.array([[1.0, np.nan, 3.0, 4.0, 5.0]])
    out, _ = prepare_timeseries(vals, DATES, fill_gaps=False, normalize=False)
    assert np.isnan(out[0, 1])


def test_max_gap_epochs_limits_filling():
    vals = np.array([[0.0, np.nan, np.nan, np.nan, 4.0]])
    out, _ = prepare_timeseries(vals, DATES, max_gap_epochs=1, normalize=False)
    assert np.isnan(out).sum() == 3   # gap longer than limit stays completely NaN


def test_short_gap_within_limit_is_filled():
    vals = np.array([[0.0, np.nan, 2.0, 3.0, 4.0]])
    out, _ = prepare_timeseries(vals, DATES, max_gap_epochs=1, normalize=False)
    assert out[0, 1] == pytest.approx(1.0)


def test_leading_nan_not_extrapolated_and_normalized_by_first_valid():
    vals = np.array([[np.nan, 2.0, 3.0, 4.0, 5.0]])
    out, _ = prepare_timeseries(vals, DATES)
    assert np.isnan(out[0, 0])
    assert out[0, 1] == pytest.approx(0.0)
    assert out[0, 4] == pytest.approx(3.0)


def test_all_nan_row_stays_nan():
    vals = np.array([[np.nan] * 5, [1.0, 2, 3, 4, 5]])
    out, _ = prepare_timeseries(vals, DATES)
    assert np.isnan(out[0]).all()
    assert not np.isnan(out[1]).any()


def test_unsorted_dates_are_sorted():
    dates = DATES[::-1]
    vals = np.array([[4.0, 3, 2, 1, 0]])      # chronologically 0..4
    out, idx = prepare_timeseries(vals, dates, normalize=False)
    assert idx.is_monotonic_increasing
    assert np.allclose(out, [[0, 1, 2, 3, 4]])


def test_regular_grid_resampling():
    dates = pd.to_datetime(["2020-01-01", "2020-01-03", "2020-01-05"])
    out, idx = prepare_timeseries(np.array([[0.0, 2.0, 4.0]]), dates,
                                  regular_grid_freq="1D", normalize=False)
    assert len(idx) == 5
    assert np.allclose(out, [[0, 1, 2, 3, 4]])


def test_smoothing_keeps_constant_series():
    out, _ = prepare_timeseries(np.full((1, 5), 3.0), DATES,
                                smooth_window=3, normalize=False)
    assert np.allclose(out, 3.0)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        prepare_timeseries(np.zeros((2, 4)), DATES)