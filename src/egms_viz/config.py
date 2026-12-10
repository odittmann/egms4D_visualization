"""Load and validate ``config.yml`` into a typed configuration object (dataclass).

Single source of truth for paths, AOI, CRS, exaggeration factor and plot options.
Relative paths are resolved against the project root, which is the parent of the
config folder.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yml"


@dataclass(frozen=True)
class PathsConfig:
    """Input and output paths."""
    egms_dir: Path
    dem_path: Path
    output_html: Path


@dataclass(frozen=True)
class CRSConfig:
    """Coordinate reference system settings.

    Attributes:
        egms: EPSG code of the EGMS data, default 3035.
        target: ``"auto"`` to pick a UTM zone, or an EPSG code.
    """
    egms: int = 3035
    target: int | str = "auto"


@dataclass(frozen=True)
class AOIConfig:
    """Area of interest.

    Attributes:
        crs: CRS of the bounding box.
        bbox: Bounding box ``(xmin, ymin, xmax, ymax)``.
    """
    crs: int
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class EGMSConfig:
    """Column names in the EGMS data."""
    height_column: str = "height"
    id_column: str = "pid"


@dataclass(frozen=True)
class DEMConfig:
    """DEM processing settings.

    Attributes:
        buffer_m: Buffer around the AOI in metres.
        resampling: Resampling method: ``nearest``, ``bilinear`` or ``cubic``.
    """
    buffer_m: float = 200.0
    resampling: str = "bilinear"


@dataclass(frozen=True)
class ColumnsConfig:
    """Column names for velocity and coordinates."""
    velocity: str = "mean_velocity"
    easting: str = "easting"
    northing: str = "northing"


@dataclass(frozen=True)
class QualityConfig:
    """Point quality and subsampling settings.

    Attributes:
        velocity_outlier_method: ``mad``, ``percentile`` or ``none``.
        velocity_z_max: Maximum robust z-score for the ``mad`` method.
        velocity_percentiles: Lower and upper percentiles for the ``percentile`` method.
        max_points: Maximum number of points after subsampling, or ``None``.
        sampling: ``random`` or ``stratified``.
        cell_size_m: Grid cell size in metres for stratified sampling.
        seed: Random seed for reproducible sampling.
        columns: Column names in the data.
    """
    velocity_outlier_method: str = "mad"
    velocity_z_max: float = 5.0
    velocity_percentiles: tuple[float, float] = (1.0, 99.0)
    max_points: int | None = 20000
    sampling: str = "stratified"
    cell_size_m: float = 100.0
    seed: int = 42
    columns: ColumnsConfig = field(default_factory=ColumnsConfig)


@dataclass(frozen=True)
class TimeseriesConfig:
    """Time series processing settings.

    Attributes:
        regular_grid_freq: Target frequency for a regular time grid, or ``None``.
        fill_gaps: Whether to interpolate gaps.
        max_gap_epochs: Maximum gap length in epochs that is filled.
        smooth_window: Window length for smoothing, or ``None``.
        normalize: Whether to normalise the time series.
    """
    regular_grid_freq: str | None = None
    fill_gaps: bool = True
    max_gap_epochs: int | None = 3
    smooth_window: int | None = None
    normalize: bool = True


@dataclass(frozen=True)
class PlotConfig:
    """Plot and visualisation settings.

    Attributes:
        exaggeration: Vertical exaggeration of the displacement.
        frame_duration_ms: Duration of one animation frame in milliseconds.
        marker_size: Marker size of the PSI points.
        colorscale: Plotly colour scale name for the points.
        symmetric_range_mm: Colour range of ±value in mm, or ``None`` for automatic.
        range_percentile: Percentile of |displacement| for the automatic range.
        terrain_step: Decimation factor of the terrain grid.
        terrain_colorscale: Colour scale for the terrain without texture.
        use_hillshade: Whether to use a hillshade texture for the terrain.
        sun_azimuth: Sun azimuth for the hillshade, in degrees.
        sun_altitude: Sun altitude for the hillshade, in degrees.
        z_aspect: Z-axis aspect ratio of the scene.
        camera_eye: Initial camera position ``(x, y, z)``.
        imagery_path: Optional RGB GeoTIFF used as texture.
        imagery_shade_strength: Blend factor of the hillshade on the imagery, from 0 to 1.
        title: Title of the figure.
    """
    exaggeration: float = 100.0
    frame_duration_ms: int = 200
    marker_size: float = 3.0
    colorscale: str = "RdBu"
    symmetric_range_mm: float | None = None
    range_percentile: float = 98.0
    terrain_step: int = 2
    terrain_colorscale: str = "Earth"
    use_hillshade: bool = True
    sun_azimuth: float = 315.0
    sun_altitude: float = 45.0
    z_aspect: float = 0.35
    camera_eye: tuple[float, float, float] = (1.4, -1.6, 0.9)
    imagery_path: Path | None = None
    imagery_shade_strength: float = 0.5
    title: str = "EGMS PSI ground motion in 4D"


@dataclass(frozen=True)
class DeformationConfig:
    """Settings for local deformation and the fade effect.

    Attributes:
        enabled: Whether the deformation effect is active.
        radius_m: Search radius in metres.
        max_neighbors: Maximum number of neighbours considered.
        fade_eps: Fade threshold.
        exaggeration_min: Minimum exaggeration factor.
        exaggeration_max: Maximum exaggeration factor.
        exaggeration_step: Step size of the exaggeration factor.
    """
    enabled: bool = True
    radius_m: float = 300.0
    max_neighbors: int = 30
    fade_eps: float = 0.1
    exaggeration_min: float = 1.0
    exaggeration_max: float = 1000.0
    exaggeration_step: float = 10.0


@dataclass(frozen=True)
class LoggingConfig:
    """Logging settings.

    Attributes:
        level: Console log level.
        file: Optional log file path.
        file_level: Log level for the file.
    """
    level: str = "INFO"
    file: Path | None = None
    file_level: str = "DEBUG"


@dataclass(frozen=True)
class Config:
    """Complete, validated project configuration."""
    paths: PathsConfig
    crs: CRSConfig
    aoi: AOIConfig | None
    egms: EGMSConfig
    dem: DEMConfig
    quality: QualityConfig
    timeseries: TimeseriesConfig
    plot: PlotConfig
    logging: LoggingConfig


def _build(cls, data: dict[str, Any] | None, section: str):
    """Instantiate a dataclass from a dictionary and reject unknown keys.

    Args:
        cls: The dataclass to instantiate.
        data: Dictionary with the values, or ``None``.
        section: Name of the config section, used in error messages.

    Returns:
        An instance of ``cls``.

    Raises:
        ValueError: If unknown keys are present.
    """
    data = data or {}
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {sorted(unknown)}")
    return cls(**data)


def _validate(cfg: Config) -> None:
    """Check the configuration values for consistency.

    Args:
        cfg: The configuration to validate.

    Raises:
        ValueError: If a value is outside its allowed range or set.
    """
    q, p, t = cfg.quality, cfg.plot, cfg.timeseries
    levels = {"DEBUG", "INFO", "WARNING", "ERROR"}

    if q.velocity_outlier_method not in {"mad", "percentile", "none"}:
        raise ValueError("quality.velocity_outlier_method must be mad | percentile | none.")
    if q.sampling not in {"random", "stratified"}:
        raise ValueError("quality.sampling must be random | stratified.")
    if q.max_points is not None and q.max_points <= 0:
        raise ValueError("quality.max_points must be > 0.")
    if q.cell_size_m <= 0:
        raise ValueError("quality.cell_size_m must be > 0.")

    if t.smooth_window is not None and t.smooth_window < 1:
        raise ValueError("timeseries.smooth_window must be >= 1.")

    if p.exaggeration <= 0:
        raise ValueError("plot.exaggeration must be > 0.")
    if p.terrain_step < 1:
        raise ValueError("plot.terrain_step must be >= 1.")
    if not 0 < p.range_percentile <= 100:
        raise ValueError("plot.range_percentile must be in (0, 100].")
    if p.z_aspect <= 0:
        raise ValueError("plot.z_aspect must be > 0.")
    if len(p.camera_eye) != 3:
        raise ValueError("plot.camera_eye needs exactly 3 values [x, y, z].")
    if not 0 <= p.imagery_shade_strength <= 1:
        raise ValueError("plot.imagery_shade_strength must be in [0, 1].")

    if cfg.crs.target != "auto" and not isinstance(cfg.crs.target, int):
        raise ValueError("crs.target must be 'auto' or an EPSG code.")
    if cfg.aoi is not None:
        xmin, ymin, xmax, ymax = cfg.aoi.bbox
        if xmin >= xmax or ymin >= ymax:
            raise ValueError("aoi.bbox must be [xmin, ymin, xmax, ymax] with min < max.")

    if cfg.dem.resampling not in {"nearest", "bilinear", "cubic"}:
        raise ValueError("dem.resampling must be nearest | bilinear | cubic.")
    if cfg.dem.buffer_m < 0:
        raise ValueError("dem.buffer_m must be >= 0.")

    if cfg.logging.level not in levels or cfg.logging.file_level not in levels:
        raise ValueError(f"logging.level / file_level must be one of {sorted(levels)}.")


def load_config(path: str | Path | None = None) -> Config:
    """Read, validate and return the configuration.

    Args:
        path: Path to ``config.yml``. Defaults to ``<project root>/config/config.yml``.

    Returns:
        The validated ``Config`` object.

    Raises:
        ValueError: If required keys are missing, unknown keys are present, or
            values are invalid.
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    root = path.resolve().parent.parent

    def resolve(p: str | Path) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (root / p).resolve()

    # paths
    paths_raw = raw.get("paths") or {}
    missing = {"egms_dir", "dem_path", "output_html"} - set(paths_raw)
    if missing:
        raise ValueError(f"Missing key(s) in 'paths': {sorted(missing)}")
    unknown = set(paths_raw) - {"egms_dir", "dem_path", "output_html"}
    if unknown:
        raise ValueError(f"Unknown key(s) in 'paths': {sorted(unknown)}")
    paths = PathsConfig(**{k: resolve(v) for k, v in paths_raw.items()})

    # quality
    q_raw = dict(raw.get("quality") or {})
    q_raw["columns"] = _build(ColumnsConfig, q_raw.get("columns"), "quality.columns")
    if "velocity_percentiles" in q_raw:
        q_raw["velocity_percentiles"] = tuple(q_raw["velocity_percentiles"])
    quality = _build(QualityConfig, q_raw, "quality")

    # aoi
    aoi = None
    if raw.get("aoi"):
        a = dict(raw["aoi"])
        a["bbox"] = tuple(float(v) for v in a.get("bbox", ()))
        if len(a["bbox"]) != 4:
            raise ValueError("aoi.bbox needs exactly 4 values.")
        aoi = _build(AOIConfig, a, "aoi")

    # plot
    plot_raw = dict(raw.get("plot") or {})
    if plot_raw.get("imagery_path"):
        plot_raw["imagery_path"] = resolve(plot_raw["imagery_path"])
    if "camera_eye" in plot_raw:
        plot_raw["camera_eye"] = tuple(float(v) for v in plot_raw["camera_eye"])

    # logging
    log_raw = dict(raw.get("logging") or {})
    if log_raw.get("file"):
        log_raw["file"] = resolve(log_raw["file"])

    cfg = Config(
        paths=paths,
        crs=_build(CRSConfig, raw.get("crs"), "crs"),
        aoi=aoi,
        egms=_build(EGMSConfig, raw.get("egms"), "egms"),
        dem=_build(DEMConfig, raw.get("dem"), "dem"),
        quality=quality,
        timeseries=_build(TimeseriesConfig, raw.get("timeseries"), "timeseries"),
        plot=_build(PlotConfig, plot_raw, "plot"),
        logging=_build(LoggingConfig, log_raw, "logging"),
    )
    _validate(cfg)
    return cfg