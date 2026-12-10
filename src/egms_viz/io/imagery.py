"""Load an RGB image (GeoTIFF) onto the DEM grid and optionally blend in hillshade."""
from __future__ import annotations

import numpy as np
import rasterio
from affine import Affine
from pyproj import CRS
from rasterio.warp import Resampling, reproject


def load_imagery(path, dem_shape, transform: Affine, dst_crs,
                 hillshade: np.ndarray | None = None, shade_strength: float = 0.5):
    """Resample the first three bands of a raster onto the DEM grid.

    Each band is reprojected with bilinear resampling to the DEM's transform and
    CRS. Values above 255 (e.g. 16-bit Sentinel-2 reflectance) are rescaled so
    that the 99th percentile maps to 255. If a hillshade is given, the RGB values
    are darkened or brightened by it.

    Args:
        path: Path to the source GeoTIFF. Must have at least three bands.
        dem_shape: Target grid shape as ``(rows, cols)``.
        transform: Affine transform of the target (DEM) grid.
        dst_crs: Target CRS, anything accepted by ``pyproj.CRS.from_user_input``.
        hillshade: Optional hillshade array of shape ``(rows, cols)`` with values
            in [0, 1].
        shade_strength: Blend factor for the hillshade, 0 disables its effect and
            1 applies it fully.

    Returns:
        ``uint8`` array of shape ``(rows, cols, 3)`` with values in [0, 255].
    """
    dst_crs = CRS.from_user_input(dst_crs)
    rows, cols = dem_shape
    out = np.zeros((3, rows, cols), dtype="float32")
    with rasterio.open(path) as src:
        for b in range(3):
            reproject(
                source=rasterio.band(src, b + 1), destination=out[b],
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=transform, dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )
    rgb = np.moveaxis(out, 0, -1)
    if rgb.max() > 255:                       # e.g. 16-bit Sentinel-2 reflectance
        rgb = rgb / np.nanpercentile(rgb, 99) * 255
    if hillshade is not None:
        rgb = rgb * ((1 - shade_strength) + shade_strength * hillshade[..., None])
    return np.clip(rgb, 0, 255).astype("uint8")