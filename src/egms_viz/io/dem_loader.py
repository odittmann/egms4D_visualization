"""Loads a DEM raster directly in the target CRS, cropped to a bounding box.

Uses a WarpedVRT so that only the needed window is read and reprojected,
instead of reprojecting the whole DEM. Nodata is converted to NaN.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

log = logging.getLogger(__name__)


def load_dem(
    path: str | Path,
    dst_crs: CRS | int,
    bounds: tuple[float, float, float, float],
    resampling: Resampling = Resampling.bilinear,
) -> tuple[np.ndarray, Affine]:
    """Read the DEM window `bounds` (xmin, ymin, xmax, ymax in dst_crs).

    The window is clipped to the extent of the DEM. Points outside the DEM
    extent therefore get NaN heights later (see dem_sampling.sample_dem).

    Returns
    -------
    (array float32 with NaN as nodata, affine transform), north-up.
    """
    dst_crs = CRS.from_user_input(dst_crs)
    xmin, ymin, xmax, ymax = bounds
    with rasterio.open(path) as src:
        with WarpedVRT(src, crs=dst_crs.to_wkt(), resampling=resampling) as vrt:
            t = vrt.transform
            c0, r0 = ~t * (xmin, ymax)
            c1, r1 = ~t * (xmax, ymin)
            col0 = max(math.floor(c0), 0)
            row0 = max(math.floor(r0), 0)
            col1 = min(math.ceil(c1), vrt.width)
            row1 = min(math.ceil(r1), vrt.height)
            if col1 <= col0 or row1 <= row0:
                raise ValueError("Requested bounds do not overlap the DEM "
                                 "(check DEM extent and CRS).")
            win = Window(col0, row0, col1 - col0, row1 - row0)
            data = vrt.read(1, window=win, masked=True)
            transform = vrt.window_transform(win)

    dem = np.ma.filled(data.astype("float32"), np.nan)
    if not np.isfinite(dem).any():
        raise ValueError("DEM window contains no valid data (check CRS/extent).")
    log.info("DEM window: %d x %d px, cell %.1f m, %.0f%% valid.",
             dem.shape[1], dem.shape[0], abs(transform.a),
             100 * np.isfinite(dem).mean())
    return dem, transform