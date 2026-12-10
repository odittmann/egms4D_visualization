"""Loads EGMS Explorer CSV files (L2a/L2b) into metadata + displacement array.

Date columns (YYYYMMDD) are split from the attribute columns. Several CSV files
(e.g. neighbouring tiles) are concatenated and de-duplicated by the ID column.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DATE_COL = re.compile(r"^\d{8}$")


@dataclass
class EGMSData:
    meta: pd.DataFrame            # one row per point, attribute columns only
    displacement: np.ndarray      # (n_points, n_epochs) [mm]
    dates: pd.DatetimeIndex       # length n_epochs, sorted


def load_egms(egms_dir: str | Path, id_column: str = "pid") -> EGMSData:
    """Read all CSV files in `egms_dir`.

    Parameters
    ----------
    egms_dir : Folder containing the EGMS CSV files.
    id_column : Unique point ID column used to remove duplicates
        (e.g. points in overlapping tiles).

    Notes
    -----
    Files from different tracks have different acquisition dates. The date
    columns are united and missing epochs are NaN (handled in timeseries.py).
    """
    files = sorted(Path(egms_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {egms_dir}")

    frames = []
    for f in files:
        header = pd.read_csv(f, nrows=0).columns
        dtypes = {c: "float32" for c in header if DATE_COL.match(c)}
        frames.append(pd.read_csv(f, dtype=dtypes))
        log.info("Read %s: %d points", f.name, len(frames[-1]))

    df = pd.concat(frames, ignore_index=True)
    if id_column in df.columns:
        n = len(df)
        df = df.drop_duplicates(id_column).reset_index(drop=True)
        if len(df) < n:
            log.info("Removed %d duplicate points (%s).", n - len(df), id_column)
    else:
        log.warning("ID column '%s' not found; duplicates not removed.", id_column)

    date_cols = sorted(c for c in df.columns if DATE_COL.match(c))
    if not date_cols:
        raise ValueError("No date columns (YYYYMMDD) found in the EGMS files.")

    dates = pd.DatetimeIndex(pd.to_datetime(date_cols, format="%Y%m%d"))
    disp = df[date_cols].to_numpy(dtype=float)
    meta = df.drop(columns=date_cols)
    log.info("EGMS: %d points, %d epochs (%s to %s).",
             len(meta), len(dates), dates[0].date(), dates[-1].date())
    return EGMSData(meta=meta, displacement=disp, dates=dates)