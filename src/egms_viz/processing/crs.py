"""Coordinate reference system (CRS) helpers.

Reprojects EGMS (ETRS89-LAEA, EPSG:3035) and DEM data into a common metric
CRS, such as UTM, so that the X, Y and Z axes share the same units.
"""
from __future__ import annotations

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.warp import Resampling, calculate_default_transform, reproject

EGMS_CRS = CRS.from_epsg(3035)


def estimate_utm_crs(x: np.ndarray, y: np.ndarray, src_crs: CRS | int = EGMS_CRS) -> CRS:
    """Determine the UTM zone for the centroid of a set of points.

    The centroid is computed as the NaN-ignoring mean of ``x`` and ``y``, then
    transformed to WGS 84 longitude and latitude to select the zone.

    Args:
        x: Easting or X coordinates in ``src_crs``.
        y: Northing or Y coordinates in ``src_crs``.
        src_crs: CRS of the input coordinates. Defaults to EGMS (EPSG:3035).

    Returns:
        The UTM CRS (EPSG 326xx for the northern hemisphere, 327xx for the
        southern hemisphere).
    """
    src = CRS.from_user_input(src_crs)
    to_ll = Transformer.from_crs(src, 4326, always_xy=True)
    lon, lat = to_ll.transform(np.nanmean(x), np.nanmean(y))
    zone = int((lon + 180) // 6) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def reproject_points(x, y, src_crs, dst_crs) -> tuple[np.ndarray, np.ndarray]:
    """Reproject point coordinates from one CRS to another.

    The operation is vectorised. Inputs are converted to float arrays.

    Args:
        x: X coordinates in ``src_crs``.
        y: Y coordinates in ``src_crs``.
        src_crs: Source CRS.
        dst_crs: Target CRS.

    Returns:
        Tuple ``(x, y)`` of NumPy arrays in ``dst_crs``.
    """
    tr = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    xt, yt = tr.transform(np.asarray(x, float), np.asarray(y, float))
    return np.asarray(xt), np.asarray(yt)


def reproject_dem(dem_path, dst_crs, resolution: float | None = None, resampling=Resampling.bilinear):
    """Reproject a DEM raster to a new CRS.

    Nodata cells in the source are converted to NaN in the output.

    Args:
        dem_path: Path to the DEM raster. Band 1 is used.
        dst_crs: Target CRS, anything accepted by ``pyproj.CRS.from_user_input``.
        resolution: Target pixel size in units of ``dst_crs``. If ``None``, rasterio
            derives it from the source.
        resampling: Resampling method, default ``Resampling.bilinear``.

    Returns:
        Tuple ``(array, transform, crs)`` with the reprojected ``float32`` array
        of shape ``(height, width)``, its affine transform, and the target CRS.
    """
    dst_crs = CRS.from_user_input(dst_crs)
    with rasterio.open(dem_path) as src:
        transform, w, h = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds, resolution=resolution
        )
        dst = np.full((h, w), np.nan, dtype="float32")
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return dst, transform, dst_crs