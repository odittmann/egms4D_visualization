"""Samples DEM elevation at PSI locations (bilinear interpolation).

Provides the base height for each point, so that motion is plotted
relative to the real topography. Compares DEM height with the EGMS
ellipsoidal height and documents the offset.
"""
from __future__ import annotations

import logging

import numpy as np
from affine import Affine
from scipy.ndimage import map_coordinates

log = logging.getLogger(__name__)


def sample_dem(dem: np.ndarray, transform: Affine, x, y) -> np.ndarray:
    """Bilinear sampling of the DEM at (x, y) in the DEM's CRS.

    Points outside the DEM or on NaN cells return NaN.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    inverse = ~transform
    col = inverse.a * x + inverse.b * y + inverse.c
    row = inverse.d * x + inverse.e * y + inverse.f
    # pixel centres are at +0.5 -> shift to index space
    col -= 0.5
    row -= 0.5

    inside = (row >= 0) & (row <= dem.shape[0] - 1) & (col >= 0) & (col <= dem.shape[1] - 1)
    out = np.full(x.shape, np.nan)
    if inside.any():
        out[inside] = map_coordinates(
            dem.astype(float), [row[inside], col[inside]],
            order=1, mode="nearest", cval=np.nan,
        )
    n_out = int((~inside).sum())
    if n_out:
        log.warning("%d of %d points lie outside the DEM.", n_out, x.size)
    return out


def compare_heights(dem_h: np.ndarray, egms_h: np.ndarray) -> dict:
    """Compare DEM height with EGMS ellipsoidal height and log the offset.

    EGMS heights are ellipsoidal (ETRS89), DEMs are usually orthometric
    (geoid-based). The difference includes the geoid undulation
    (approx. 40-50 m in Central Europe) plus DEM errors.
    """
    diff = np.asarray(egms_h, float) - np.asarray(dem_h, float)
    valid = diff[np.isfinite(diff)]
    if valid.size == 0:
        raise ValueError("No valid height pairs to compare.")
    stats = {
        "n": int(valid.size),
        "mean": float(valid.mean()),
        "median": float(np.median(valid)),
        "std": float(valid.std()),
        "min": float(valid.min()),
        "max": float(valid.max()),
    }
    log.info(
        "EGMS(ellipsoidal) - DEM: median=%.2f m, mean=%.2f m, std=%.2f m (n=%d)",
        stats["median"], stats["mean"], stats["std"], stats["n"],
    )
    return stats


def base_height(dem_h: np.ndarray, egms_h: np.ndarray | None = None,
                use_dem: bool = True) -> np.ndarray:
    """Base height for plotting. Default: DEM height (consistent with terrain).

    Falls back to EGMS height minus the median offset where DEM is NaN.
    """
    if use_dem and egms_h is None:
        return dem_h
    if not use_dem:
        return np.asarray(egms_h, float)
    offset = np.nanmedian(np.asarray(egms_h, float) - dem_h)
    return np.where(np.isfinite(dem_h), dem_h, np.asarray(egms_h, float) - offset)