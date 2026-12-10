"""Point filtering and subsampling.

Filters points by velocity outliers and by area of interest (AOI), then reduces
the point count through random or stratified sampling. This keeps the Plotly
animation performant.

All functions return positional indices or boolean masks. The same selection
can therefore be applied to the displacement array of shape
``(n_points, n_epochs)``.

Note:
    EGMS Level 3 ortho products carry no temporal coherence, so no coherence
    filter is applied.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pyproj import Transformer

from ..config import AOIConfig, QualityConfig

log = logging.getLogger(__name__)


def velocity_mask(df: pd.DataFrame, cfg: QualityConfig) -> np.ndarray:
    """Flag points that are not velocity outliers.

    Supported methods, selected via ``cfg.velocity_outlier_method``:

    * ``'none'``: keep all finite values.
    * ``'mad'``: robust z-score ``|v - median| / (1.4826 * MAD)``. Points with a
      score less than or equal to ``cfg.velocity_z_max`` are kept. If the MAD is
      zero, only finiteness is checked.
    * ``'percentile'``: keep values between the percentiles in
      ``cfg.velocity_percentiles``.

    Args:
        df: DataFrame containing the velocity column named in ``cfg.columns``.
        cfg: Quality configuration.

    Returns:
        Boolean array of length ``len(df)``. ``True`` marks points to keep.
    """
    v = df[cfg.columns.velocity].to_numpy(float)
    finite = np.isfinite(v)
    method = cfg.velocity_outlier_method
    if method == "none" or not finite.any():
        return finite
    if method == "mad":
        med = np.nanmedian(v)
        mad = np.nanmedian(np.abs(v - med))
        if mad == 0:
            return finite
        z = np.abs(v - med) / (1.4826 * mad)
        return finite & (z <= cfg.velocity_z_max)
    lo, hi = np.nanpercentile(v, cfg.velocity_percentiles)
    return finite & (v >= lo) & (v <= hi)


def aoi_bbox_in_crs(aoi: AOIConfig, target_crs: int | str) -> tuple[float, float, float, float]:
    """Transform the AOI bounding box into another CRS.

    The bbox edges are densified with 20 sample points per edge before
    transformation, so curved edges are captured. The result is the enclosing
    bbox of the transformed edges.

    Args:
        aoi: AOI configuration with ``bbox`` as ``(xmin, ymin, xmax, ymax)`` and
            its ``crs``.
        target_crs: CRS to transform into.

    Returns:
        Tuple ``(xmin, ymin, xmax, ymax)`` in ``target_crs``.
    """
    xmin, ymin, xmax, ymax = aoi.bbox
    if str(aoi.crs) == str(target_crs):
        return xmin, ymin, xmax, ymax
    tr = Transformer.from_crs(aoi.crs, target_crs, always_xy=True)
    t = np.linspace(0, 1, 20)
    xs = np.concatenate([xmin + t * (xmax - xmin)] * 2 + [np.full(20, xmin), np.full(20, xmax)])
    ys = np.concatenate([np.full(20, ymin), np.full(20, ymax)] + [ymin + t * (ymax - ymin)] * 2)
    tx, ty = tr.transform(xs, ys)
    return float(np.min(tx)), float(np.min(ty)), float(np.max(tx)), float(np.max(ty))


def aoi_mask(df: pd.DataFrame, cfg: QualityConfig, aoi: AOIConfig | None,
             data_crs: int | str = 3035) -> np.ndarray:
    """Flag points that lie inside the AOI bounding box.

    The test is done in the AOI's own CRS. Point coordinates are transformed
    from ``data_crs`` if the two CRSs differ.

    Args:
        df: DataFrame with easting and northing columns named in ``cfg.columns``.
        cfg: Quality configuration.
        aoi: AOI configuration, or ``None`` to keep all points.
        data_crs: CRS of the point coordinates in ``df``. Defaults to EPSG:3035.

    Returns:
        Boolean array of length ``len(df)``. ``True`` marks points inside the AOI.
    """
    if aoi is None:
        return np.ones(len(df), bool)
    xmin, ymin, xmax, ymax = aoi.bbox
    x = df[cfg.columns.easting].to_numpy(float)
    y = df[cfg.columns.northing].to_numpy(float)
    if str(aoi.crs) != str(data_crs):
        tr = Transformer.from_crs(data_crs, aoi.crs, always_xy=True)
        x, y = tr.transform(x, y)
    return (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)


def subsample_indices(x: np.ndarray, y: np.ndarray, cfg: QualityConfig) -> np.ndarray:
    """Select at most ``cfg.max_points`` points and return their sorted indices.

    Sampling modes, selected via ``cfg.sampling``:

    * ``'random'``: uniform random choice without replacement.
    * ``'stratified'``: one random point per grid cell of size
      ``cfg.cell_size_m``. If there are still too many cells, a random subset of
      the selected cells is kept. If there are too few, the budget is filled up
      with random remaining points.

    The result is reproducible through ``cfg.seed``.

    Args:
        x: X coordinates of the candidate points.
        y: Y coordinates of the candidate points, same length as ``x``.
        cfg: Quality configuration.

    Returns:
        Sorted array of positional indices into ``x`` and ``y``. If there are
        already at most ``cfg.max_points`` points, or ``max_points`` is ``None``,
        all indices are returned.
    """
    n = len(x)
    idx = np.arange(n)
    if cfg.max_points is None or n <= cfg.max_points:
        return idx

    rng = np.random.default_rng(cfg.seed)
    if cfg.sampling == "random":
        return np.sort(rng.choice(idx, cfg.max_points, replace=False))

    cx = np.floor((x - np.nanmin(x)) / cfg.cell_size_m).astype(np.int64)
    cy = np.floor((y - np.nanmin(y)) / cfg.cell_size_m).astype(np.int64)
    cell = cx * (cy.max() + 1) + cy
    perm = rng.permutation(n)                     # random representative per cell
    _, first = np.unique(cell[perm], return_index=True)
    chosen = perm[first]
    if len(chosen) > cfg.max_points:
        chosen = rng.choice(chosen, cfg.max_points, replace=False)
    elif len(chosen) < cfg.max_points:
        # fill up with random remaining points to use the full budget
        rest = np.setdiff1d(idx, chosen, assume_unique=False)
        extra = rng.choice(rest, cfg.max_points - len(chosen), replace=False)
        chosen = np.concatenate([chosen, extra])
    return np.sort(chosen)


def select_points(df: pd.DataFrame, cfg: QualityConfig, aoi: AOIConfig | None = None,
                  data_crs: int | str = 3035) -> np.ndarray:
    """Apply the AOI and velocity filters, then subsample the remaining points.

    Logs the number of points after each stage at INFO level.

    Args:
        df: DataFrame with the point data.
        cfg: Quality configuration.
        aoi: Optional AOI configuration.
        data_crs: CRS of the point coordinates in ``df``.

    Returns:
        Positional indices into ``df``. Use them with ``df.iloc[idx]`` or
        ``arr[idx]``.

    Raises:
        ValueError: If no points remain after filtering.
    """
    n0 = len(df)
    m_aoi = aoi_mask(df, cfg, aoi, data_crs)
    m_vel = velocity_mask(df, cfg)
    mask = m_aoi & m_vel
    log.info("Points: %d total | AOI: %d | velocity: %d | all filters: %d",
             n0, m_aoi.sum(), m_vel.sum(), mask.sum())

    kept = np.flatnonzero(mask)
    if kept.size == 0:
        raise ValueError("No points left after filtering; relax the quality settings.")

    x = df[cfg.columns.easting].to_numpy(float)[kept]
    y = df[cfg.columns.northing].to_numpy(float)[kept]
    sub = kept[subsample_indices(x, y, cfg)]
    log.info("After subsampling (%s): %d points.", cfg.sampling, sub.size)
    return sub