"""Build the static 3D terrain surface (``go.Surface``) from the DEM,
including colour map, lighting and an optional hillshade or orthophoto texture.
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from affine import Affine
from PIL import Image


def dem_axes(dem: np.ndarray, transform: Affine) -> tuple[np.ndarray, np.ndarray]:
    """Return the pixel-centre coordinate vectors of the DEM.

    Args:
        dem: DEM array of shape ``(rows, cols)``.
        transform: Affine transform of the DEM.

    Returns:
        Tuple ``(x, y)`` with ascending coordinate vectors for columns and rows.
    """
    rows, cols = dem.shape
    x = transform.c + (np.arange(cols) + 0.5) * transform.a
    y = transform.f + (np.arange(rows) + 0.5) * transform.e
    return x, y


def hillshade(dem: np.ndarray, cellsize: float, azimuth: float = 315, altitude: float = 45) -> np.ndarray:
    """Compute a simple hillshade.

    The DEM must be north-up.

    Args:
        dem: DEM array of shape ``(rows, cols)``.
        cellsize: Cell size in the same units as the DEM heights.
        azimuth: Sun azimuth in degrees, clockwise from north.
        altitude: Sun altitude above the horizon in degrees.

    Returns:
        Hillshade array with values in [0, 1].
    """
    az = np.radians(360 - azimuth + 90)
    alt = np.radians(altitude)
    dz_dy, dz_dx = np.gradient(dem, cellsize)
    slope = np.arctan(np.hypot(dz_dx, dz_dy))
    aspect = np.arctan2(dz_dy, -dz_dx)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


def rgb_to_surface_texture(rgb: np.ndarray, n_colors: int = 256):
    """Quantise an RGB image for use as a ``go.Surface`` texture.

    Args:
        rgb: RGB image of shape ``(rows, cols, 3)`` with dtype ``uint8``.
        n_colors: Number of palette colours after quantisation.

    Returns:
        Tuple ``(indices, colorscale)``. ``indices`` is a float array of palette
        indices, and ``colorscale`` is a Plotly colour scale built from the palette.
    """
    img = Image.fromarray(rgb).quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    idx = np.asarray(img, dtype=float)
    pal = np.array(img.getpalette()[: 3 * n_colors]).reshape(-1, 3)
    n = len(pal)
    colorscale = [[i / (n - 1), f"rgb({r},{g},{b})"] for i, (r, g, b) in enumerate(pal)]
    return idx, colorscale


def crop_to_bbox(
    dem: np.ndarray,
    transform: Affine,
    bbox: tuple[float, float, float, float],
    texture: np.ndarray | None = None,
) -> tuple[np.ndarray, Affine, np.ndarray | None]:
    """Crop the DEM, and an optional texture on the same grid, to a bounding box.

    The bbox is given in the DEM's CRS. The crop is clipped to the array bounds.

    Args:
        dem: DEM array of shape ``(rows, cols)``.
        transform: Affine transform of the DEM.
        bbox: Bounding box ``(xmin, ymin, xmax, ymax)`` in the DEM's CRS.
        texture: Optional texture on the same grid as the DEM.

    Returns:
        Tuple ``(dem, transform, texture)`` with the cropped arrays and the
        updated affine transform. ``texture`` is ``None`` if none was given.

    Raises:
        ValueError: If the bbox does not overlap the DEM.
    """
    xmin, ymin, xmax, ymax = bbox
    rows, cols = dem.shape
    inv = ~transform
    # Pixel coordinates of all bbox corners (robust for any transform sign)
    cc, rr = zip(*(inv * (x, y) for x in (xmin, xmax) for y in (ymin, ymax)))
    c0 = max(int(np.floor(min(cc))), 0)
    c1 = min(int(np.ceil(max(cc))), cols)
    r0 = max(int(np.floor(min(rr))), 0)
    r1 = min(int(np.ceil(max(rr))), rows)
    if c1 <= c0 or r1 <= r0:
        raise ValueError("AOI does not overlap the DEM; check CRS and bbox.")

    dem_c = dem[r0:r1, c0:c1]
    tex_c = None if texture is None else texture[r0:r1, c0:c1]
    return dem_c, transform * Affine.translation(c0, r0), tex_c


def build_terrain(
    dem: np.ndarray,
    transform: Affine,
    step: int = 2,
    texture: np.ndarray | None = None,
    colorscale: str = "Earth",
    opacity: float = 1.0,
    show_colorbar: bool = True,
) -> go.Surface:
    """Create a static ``go.Surface`` of the terrain.

    Args:
        dem: DEM array of shape ``(rows, cols)`` with heights in metres.
        transform: Affine transform of the DEM.
        step: Decimation factor for the grid, to improve performance.
        texture: Optional texture. Either a 2D grey array with values in
            [0, 1] (for example a hillshade), or an RGB array of shape
            ``(rows, cols, 3)`` with dtype ``uint8``.
        colorscale: Plotly colour scale used when there is no texture.
        opacity: Opacity of the surface, from 0 to 1.
        show_colorbar: Whether to show the colour bar when there is no texture.

    Returns:
        The configured ``go.Surface`` trace.
    """
    x, y = dem_axes(dem, transform)
    z = dem[::step, ::step]
    xs, ys = x[::step], y[::step]
    tex = None if texture is None else texture[::step, ::step]

    # Raster rows run north to south, but the surface needs y ascending
    if ys[0] > ys[-1]:
        ys, z = ys[::-1], z[::-1]
        tex = None if tex is None else tex[::-1]

    kwargs = dict(
        x=xs, y=ys, z=z,
        opacity=opacity,
        lighting=dict(ambient=0.8, diffuse=0.5, specular=0.05, roughness=0.9, fresnel=0.1),
        lightposition=dict(x=-5000, y=5000, z=8000),
        name="DEM",
        hoverinfo="skip",
        contours=dict(x=dict(show=False), y=dict(show=False), z=dict(show=False)),
    )

    if tex is None:
        kwargs.update(colorscale=colorscale, showscale=show_colorbar)
        if show_colorbar:
            kwargs["colorbar"] = dict(title="Height [m]", x=-0.05, len=0.5)
    elif tex.ndim == 3:                       # RGB imagery
        idx, cs = rgb_to_surface_texture(np.ascontiguousarray(tex))
        kwargs.update(surfacecolor=idx, colorscale=cs,
                      cmin=0, cmax=len(cs) - 1, showscale=False)
    else:                                     # Grey texture, for example hillshade
        kwargs.update(surfacecolor=tex, colorscale="Greys",
                      cmin=float(np.nanmin(tex)), cmax=float(np.nanmax(tex)),
                      showscale=False)
    return go.Surface(**kwargs)