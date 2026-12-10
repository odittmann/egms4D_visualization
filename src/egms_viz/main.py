"""Pipeline entry point: config -> load -> filter -> reproject -> DEM sampling
-> time series -> figure -> HTML export.

Usage: From project root:
    python -m src.egms_viz.main [--exaggeration 100] [--config config/config.yml] 
                                [--no-suffix] [--log-level DEBUG] [--log-file logs/run.log]
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import replace

import numpy as np
from pyproj import CRS
from rasterio.enums import Resampling

from .config import Config, load_config
from .io.dem_loader import load_dem
from .io.egms_loader import load_egms
from .io.imagery import load_imagery
from .processing.crs import estimate_utm_crs, reproject_points
from .processing.dem_sampling import base_height, compare_heights, sample_dem
from .processing.quality import select_points, aoi_bbox_in_crs
from .processing.timeseries import prepare_timeseries
from .utils.logging_setup import setup_logging
from .visualization.figure_builder import build_figure, export_html
from .visualization.terrain import build_terrain, hillshade, crop_to_bbox


log = logging.getLogger(__name__)


def run(cfg: Config):
    """Execute the full pipeline and write the interactive HTML figure.

    Steps:
        1. Load the EGMS data and filter the points in the original CRS.
        2. Reproject the points to a common metric CRS (UTM).
        3. Load the DEM for the points' extent and sample it at the points.
        4. Build the displacement time series.
        5. Drop points without a base height or without valid displacement.
        6. Build the terrain surface and the figure, then export it.

    Args:
        cfg: Validated project configuration.

    Returns:
        Path of the exported HTML file.

    Raises:
        ValueError: If no points remain for plotting.
    """
    # 1) Load and filter in the original EGMS CRS (fewer points to transform later)
    egms = load_egms(cfg.paths.egms_dir, cfg.egms.id_column)
    col = cfg.quality.columns
    idx = select_points(egms.meta, cfg.quality, cfg.aoi, cfg.crs.egms)
    meta = egms.meta.iloc[idx].reset_index(drop=True)
    disp = egms.displacement[idx]

    # 2) Reproject points to a common metric CRS
    x0 = meta[col.easting].to_numpy(float)
    y0 = meta[col.northing].to_numpy(float)
    target = (estimate_utm_crs(x0, y0, cfg.crs.egms) if cfg.crs.target == "auto"
              else CRS.from_epsg(cfg.crs.target))
    log.info("Target CRS: %s", target.to_string())
    x, y = reproject_points(x0, y0, cfg.crs.egms, target)

    # 3) DEM (cropped to the points' extent, plus buffer) and sampling
    buf = cfg.dem.buffer_m
    bounds = (x.min() - buf, y.min() - buf, x.max() + buf, y.max() + buf)
    dem, transform = load_dem(cfg.paths.dem_path, target, bounds,
                              Resampling[cfg.dem.resampling])
    dem_h = sample_dem(dem, transform, x, y)
    hcol = cfg.egms.height_column
    egms_h = meta[hcol].to_numpy(float) if hcol in meta.columns else None
    if egms_h is not None:
        compare_heights(dem_h, egms_h)
    else:
        log.warning("Height column '%s' not found; no DEM/EGMS comparison.", hcol)
    z_base = base_height(dem_h, egms_h)

    # 4) Time series
    t = cfg.timeseries
    arr, dates = prepare_timeseries(
        disp, egms.dates,
        regular_grid_freq=t.regular_grid_freq, fill_gaps=t.fill_gaps,
        max_gap_epochs=t.max_gap_epochs, smooth_window=t.smooth_window,
        normalize=t.normalize,
    )

    # 5) Drop points without base height or without any valid displacement
    keep = np.isfinite(z_base) & np.isfinite(arr).any(axis=1)
    log.info("Dropping %d points (no height / no valid displacement).", int((~keep).sum()))
    x, y, z_base, arr = x[keep], y[keep], z_base[keep], arr[keep]
    if x.size == 0:
        raise ValueError("No points left for plotting.")

    # 6) Terrain texture and figure
    p = cfg.plot
    hs = hillshade(dem, abs(transform.a), p.sun_azimuth, p.sun_altitude)
    if p.imagery_path:
        # Orthophoto as texture, darkened or brightened by the hillshade
        texture = load_imagery(p.imagery_path, dem.shape, transform, target,
                               hillshade=hs, shade_strength=p.imagery_shade_strength)
    else:
        texture = hs if p.use_hillshade else None

    # Crop DEM and texture to the AOI (after hillshade to avoid edge artefacts)
    dem_v, transform_v = dem, transform
    if cfg.aoi is not None:
        bbox_t = aoi_bbox_in_crs(cfg.aoi, target)
        dem_v, transform_v, texture = crop_to_bbox(dem, transform, bbox_t, texture)
        log.info("DEM cropped to AOI: %s -> %s", dem.shape, dem_v.shape)

    terrain = build_terrain(dem_v, transform_v, step=p.terrain_step, texture=texture,
                            colorscale=p.terrain_colorscale)

    # Context note shown in the lower left corner of the figure
    note = (f"Vertical exaggeration of displacement: ×{p.exaggeration:g}<br>"
            f"Imagery: Sentinel II enhanced RGB (2026-09-08)<br>"
            f"DEM: Copernicus GLO-30")

    fig = build_figure(
        terrain, x, y, z_base, arr, dates.tolist(),
        exaggeration=p.exaggeration,
        frame_duration_ms=p.frame_duration_ms,
        marker_size=p.marker_size,
        colorscale=p.colorscale,
        symmetric_range_mm=p.symmetric_range_mm,
        range_percentile=p.range_percentile,
        z_aspect=p.z_aspect,
        camera_eye=p.camera_eye,
        context_note=note,
    )
    return export_html(fig, cfg.paths.output_html,
                       page_title=f"{p.title} (x{p.exaggeration:g})")


def _apply_overrides(cfg: Config, exaggeration: float | None, suffix: bool) -> Config:
    """Return a copy of the configuration with CLI overrides applied.

    The config objects are immutable, so ``dataclasses.replace`` creates new
    instances instead of changing the existing ones.

    Args:
        cfg: The configuration loaded from file.
        exaggeration: New vertical exaggeration, or ``None`` to keep the config value.
        suffix: If ``True`` and an exaggeration is given, append ``_x<value>``
            to the output file name, for example ``figure_x100.html``.

    Returns:
        The updated configuration.

    Raises:
        ValueError: If ``exaggeration`` is not greater than zero.
    """
    if exaggeration is None:
        return cfg
    if exaggeration <= 0:
        raise ValueError("--exaggeration must be > 0.")
    cfg = replace(cfg, plot=replace(cfg.plot, exaggeration=exaggeration))
    if suffix:
        out = cfg.paths.output_html
        name = f"{out.stem}_x{exaggeration:g}{out.suffix}"
        cfg = replace(cfg, paths=replace(cfg.paths, output_html=out.with_name(name)))
    return cfg


def main() -> None:
    """Parse command-line arguments, load the configuration and run the pipeline.

    Command-line options override the corresponding values in ``config.yml``.
    Logging is set up after the configuration is loaded, so the log level and
    file can be taken from either source.
    """
    parser = argparse.ArgumentParser(description="EGMS PSI 4D visualisation")
    parser.add_argument("--config", default=None, help="Path to config.yml")
    parser.add_argument("--exaggeration", type=float, default=None,
                        help="Overrides plot.exaggeration from the config")
    parser.add_argument("--no-suffix", action="store_true",
                        help="Do not append _x<value> to the output file name")
    parser.add_argument("--log-level", default=None,
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Overrides logging.level from the config")
    parser.add_argument("--log-file", default=None,
                        help="Overrides logging.file from the config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = _apply_overrides(cfg, args.exaggeration, suffix=not args.no_suffix)
    setup_logging(args.log_level or cfg.logging.level,
                  args.log_file or cfg.logging.file,
                  cfg.logging.file_level)
    run(cfg)


if __name__ == "__main__":
    main()