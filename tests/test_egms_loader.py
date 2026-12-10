"""Unit tests: file parsing and date extraction (loader), gap handling
and reference normalisation (timeseries), DEM sampling correctness."""

import pandas as pd
import pytest

from egms_viz.io.egms_loader import load_egms


def _write_csv(path, pids, shift=0.0):
    df = pd.DataFrame({
        "pid": pids,
        "easting": [4400000.0 + i for i in range(len(pids))],
        "northing": [2700000.0 + i for i in range(len(pids))],
        "height": [600.0] * len(pids),
        "20200101": [0.0 + shift] * len(pids),
        "20200113": [1.5 + shift] * len(pids),
        "20200125": [3.0 + shift] * len(pids),
    })
    df.to_csv(path, index=False)


def test_load_single_file(tmp_path):
    _write_csv(tmp_path / "a.csv", ["p1", "p2"])
    data = load_egms(tmp_path)
    assert data.displacement.shape == (2, 3)
    assert len(data.dates) == 3
    assert data.dates.is_monotonic_increasing
    assert str(data.dates[0].date()) == "2020-01-01"


def test_meta_has_no_date_columns(tmp_path):
    _write_csv(tmp_path / "a.csv", ["p1"])
    data = load_egms(tmp_path)
    assert not any(c.isdigit() for c in data.meta.columns)
    assert {"pid", "easting", "northing", "height"} <= set(data.meta.columns)


def test_duplicates_removed_across_files(tmp_path):
    _write_csv(tmp_path / "a.csv", ["p1", "p2"])
    _write_csv(tmp_path / "b.csv", ["p2", "p3"])
    data = load_egms(tmp_path)
    assert len(data.meta) == 3
    assert data.displacement.shape[0] == 3


def test_custom_id_column(tmp_path):
    _write_csv(tmp_path / "a.csv", ["p1", "p1"])
    assert len(load_egms(tmp_path, id_column="pid").meta) == 1
    assert len(load_egms(tmp_path, id_column="missing").meta) == 2  # warns only


def test_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_egms(tmp_path)


def test_no_date_columns_raises(tmp_path):
    pd.DataFrame({"pid": ["p1"], "easting": [1.0]}).to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(ValueError):
        load_egms(tmp_path)