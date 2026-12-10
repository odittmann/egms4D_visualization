"""Prepares displacement time series for animation.

Handles NaN gaps, optional interpolation to a regular time grid, optional
smoothing, and normalisation to the first epoch (zero reference).
Gaps longer than `max_gap_epochs` are kept completely as NaN (no partial filling).
Outputs an array of shape (n_points, n_epochs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d


def prepare_timeseries(
    values: np.ndarray,
    dates,
    regular_grid_freq: str | None = None,   # e.g. "12D" or "MS"
    fill_gaps: bool = True,
    max_gap_epochs: int | None = None,
    smooth_window: int | None = None,        # in epochs, odd recommended
    normalize: bool = True,
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Return (array[n_points, n_epochs], DatetimeIndex).

    Parameters
    ----------
    max_gap_epochs : Maximum length of a NaN gap (in original epochs) that is
        interpolated. Longer gaps stay NaN completely. None = fill all gaps.
        With `regular_grid_freq`, the gap length is measured in original epochs
        as well (NaN runs in the input data).
    """
    values = np.asarray(values, float)
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    if values.ndim != 2 or values.shape[1] != len(idx):
        raise ValueError("values must have shape (n_points, n_epochs) matching dates.")

    order = np.argsort(idx.values)
    idx, values = idx[order], values[:, order]

    # Mask of gaps that are too long (computed on the original epochs)
    long_gap = _long_gap_mask(np.isnan(values), max_gap_epochs) if fill_gaps else None

    df = pd.DataFrame(values.T, index=idx)
    mask_df = pd.DataFrame(long_gap.T if long_gap is not None else False, index=idx,
                           columns=df.columns).astype(float)

    if regular_grid_freq:
        grid = pd.date_range(idx.min(), idx.max(), freq=regular_grid_freq)
        union = df.index.union(grid)
        df = df.reindex(union).interpolate(method="time", limit_area="inside").loc[grid]
        mask_df = (mask_df.reindex(union).interpolate(method="time", limit_area="inside")
                   .loc[grid])
        long_gap = mask_df.to_numpy().T > 0
    elif fill_gaps:
        df = df.interpolate(method="time", limit_area="inside")

    out = df.to_numpy().T.copy()

    if long_gap is not None:
        out[long_gap] = np.nan

    if smooth_window and smooth_window > 1:
        nan_mask = np.isnan(out)
        filled = pd.DataFrame(out.T).ffill().bfill().to_numpy().T
        out = uniform_filter1d(filled, size=smooth_window, axis=1, mode="nearest")
        out[nan_mask] = np.nan

    if normalize:
        first = _first_valid(out)
        out = out - first[:, None]

    return out, pd.DatetimeIndex(df.index)


def _long_gap_mask(nan: np.ndarray, max_len: int | None) -> np.ndarray:
    """True for NaN cells that belong to a run longer than `max_len` (per row)."""
    if max_len is None:
        return np.zeros_like(nan, bool)
    res = np.zeros_like(nan, bool)
    for i, row in enumerate(nan):
        if not row.any():
            continue
        padded = np.concatenate([[False], row, [False]]).astype(np.int8)
        d = np.diff(padded)
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for s, e in zip(starts, ends):
            if e - s > max_len:
                res[i, s:e] = True
    return res


def _first_valid(arr: np.ndarray) -> np.ndarray:
    """First non-NaN value per row (NaN if row is entirely NaN)."""
    valid = ~np.isnan(arr)
    first_idx = valid.argmax(axis=1)
    first = arr[np.arange(arr.shape[0]), first_idx]
    first[~valid.any(axis=1)] = np.nan
    return first