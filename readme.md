# EGMS 4D Visualisation

Interactive 4D visualisation of ground movements using EGMS displacement data and a 3D Digital Elevation Model (DEM).

The project combines temporal PSI measurements from the European Ground Motion Service (EGMS) with real terrain elevation to create an animated 3D scene using **Plotly**. The result is a standalone HTML file with play/pause controls and a time slider.

**Example study area:** Reykjanes Peninsula, Iceland (volcanic deformation near Svartsengi and Grindavík).

## Features

- Load EGMS CSV data and extract displacement time series.
- Filter measurements by area of interest (AOI), temporal coherence and velocity outliers.
- Reduce point density through random or stratified subsampling.
- Automatically determine a suitable UTM coordinate reference system or use a custom CRS.
- Load and reproject only the required DEM area.
- Sample terrain elevation at individual PSI locations using bilinear interpolation.
- Compare EGMS and DEM heights and log their vertical offset.
- Prepare time series through gap filling, optional resampling, smoothing and normalisation.
- Visualise terrain using hillshade or optional RGB satellite imagery.
- Animate PSI points in 3D with a diverging displacement colour scale.
- Adjust vertical exaggeration through configuration or CLI arguments.
- Export the complete animation as a standalone HTML file.

## Visualisation

The 3D scene consists of two main elements:

1. **Terrain:** A static DEM surface, optionally textured with hillshade or satellite imagery.
2. **PSI points:** Individual measurement points whose vertical positions change over time according to their displacement values.

The plotted height is calculated as:

```text
z = DEM height + exaggeration * displacement[mm] * 0.001
```

Vertical exaggeration applies only to the displacement, not to the terrain. Point colours always represent the original displacement values in millimetres.

Red indicates uplift, blue indicates subsidence, and light grey represents values close to zero.

**Important:** The vertical movement is a visual simplification of the EGMS displacement measurements. The interpretation depends on the selected EGMS product and its measurement geometry.

## Project Structure

```text
2D3D4DVis/
├── config/
│   └── config.yml
├── data/
│   ├── egms/
│   ├── dem/
│   └── imagery/
├── output/
├── logs/
├── tests/
├── environment.yml
├── pyproject.toml
└── src/egms_viz/
    ├── config.py
    ├── main.py
    ├── io/
    │   ├── egms_loader.py
    │   ├── dem_loader.py
    │   └── imagery.py
    ├── processing/
    │   ├── crs.py
    │   ├── quality.py
    │   ├── dem_sampling.py
    │   └── timeseries.py
    ├── utils/
    │   └── logging_setup.py
    └── visualization/
        ├── terrain.py
        ├── points.py
        ├── frames.py
        └── figure_builder.py
```

All subfolders inside `src/egms_viz/` require an `__init__.py` file.

## Installation

Python >= 3.10 is required. The recommended environment uses Conda.

```bash
conda env create -f environment.yml
conda activate egms4d
pip install -e . --no-deps
```

Alternatively, create the environment manually:

```bash
conda create -n egms4d python=3.11 -c conda-forge -y
conda activate egms4d

conda install -c conda-forge \
  numpy pandas scipy pyproj rasterio affine \
  plotly pyyaml pillow pytest -y

pip install -e . --no-deps
```

## Data

### EGMS

Source: https://egms.land.copernicus.eu

Download the required displacement data as CSV files and place them in:

```text
data/egms/
```

The project expects configurable point attributes such as point ID, coordinates, height, mean velocity and temporal coherence, together with date-based displacement columns.

Select a consistent EGMS product and measurement geometry. Do not mix ascending and descending LOS measurements without appropriate processing.

### Digital Elevation Model

A raw elevation GeoTIFF is required (single band, floating point, elevation in metres).

Possible sources include:

- Copernicus DEM GLO-30
- ArcticDEM
- National Land Survey of Iceland (LMI)

Place the DEM at:

```text
data/dem/dem.tif
```

The DEM must cover all selected PSI points plus the configured buffer.

### Satellite Imagery (Optional)

An RGB GeoTIFF can be used to texture the terrain instead of a calculated hillshade.

Place the image in:

```text
data/imagery/
```

The image must contain at least three bands and a valid CRS. Cloud- and snow-free imagery is recommended.

## Usage

Run the visualisation with the default configuration:

```bash
python -m src.egms_viz.main --config config/config.yml
```

Override the vertical exaggeration:

```bash
python -m src.egms_vit.main --exaggeration 500
```

Other available commands:

```bash
python -m src.egms_vit.main --exaggeration 50 --no-suffix

python -m src.egms_vit.main \
  --log-level DEBUG \
  --log-file logs/run.log

pytest -v
```

The generated HTML file is saved in `output/` and can be opened directly in a web browser.

### Command-line Arguments

| Argument         | Description                                    |
| ---------------- | ---------------------------------------------- |
| `--config`       | Configuration file path                        |
| `--exaggeration` | Override vertical exaggeration                 |
| `--no-suffix`    | Disable exaggeration suffix in output filename |
| `--log-level`    | Override logging level                         |
| `--log-file`     | Specify log file                               |

## Configuration

All main settings are controlled through:

```text
config/config.yml
```

The configuration includes:

- **paths:** Input data and output locations
- **crs:** Source and target coordinate systems
- **aoi:** Bounding box and AOI coordinate system
- **egms:** CSV column names and identifiers
- **dem:** Buffer and resampling settings
- **quality:** Coherence threshold, outlier filtering and subsampling
- **timeseries:** Gap filling, resampling, smoothing and normalisation
- **plot:** Exaggeration, colours, terrain, imagery, camera and animation settings
- **logging:** Console and file logging

Example settings:

```yaml
aoi:
  crs: 4326
  bbox: [-22.74, 63.80, -22.39, 63.88]

quality:
  min_coherence: 0.7
  max_points: 15000

timeseries:
  fill_gaps: true
  max_gap_epochs: 3

plot:
  exaggeration: 200.0
  colorscale: RdBu
  imagery_path: data/imagery/sentinel2.tif
  imagery_shade_strength: 0.5
  title: EGMS PSI ground motion, Reykjanes
```

## Processing Workflow

1. Load and validate the YAML configuration.
2. Read EGMS CSV files and separate metadata from displacement time series.
3. Filter points by AOI, temporal coherence and velocity.
4. Subsample measurements to control computational load.
5. Reproject points into a suitable metric CRS.
6. Load the required DEM window and sample elevation at PSI locations.
7. Compare EGMS and DEM heights.
8. Prepare time series through gap filling, optional resampling, smoothing and normalisation.
9. Construct the terrain surface and PSI point trace.
10. Generate animation frames, controls and time slider.
11. Export the interactive scene as HTML.

## Scientific Considerations

- **Vertical exaggeration:** Displacements are amplified for visibility. The exaggeration factor must be considered when interpreting the animation.
- **Measurement geometry:** The selected EGMS L3 Ortho product provides vertically projected displacement values. These can be represented as vertical movements in the 3D scene.
- **Height references:** EGMS ellipsoidal heights and DEM orthometric heights use different vertical reference systems. Their offset is logged during processing.
- **Static terrain:** Only PSI points move during the animation. The DEM remains unchanged.
- **Missing data:** Short gaps can be interpolated. Longer gaps remain missing, and leading/trailing gaps are not extrapolated.
- **Data coverage:** Snow, vegetation and other unfavourable surface conditions can reduce measurement availability.
- **Performance:** HTML file size and rendering requirements increase with the number of points and animation epochs.

## Tests

Run the test suite with:

```bash
pytest -v
```

The current tests cover the EGMS loader, DEM sampling and time series processing.

## Data Credits

- EGMS: Copernicus Land Monitoring Service, European Environment Agency (EEA).
- DEM: Copernicus DEM GLO-30 / selected alternative DEM provider.
- Satellite imagery: Contains modified Copernicus Sentinel data 2026, where applicable.
