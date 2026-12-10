"""Generates one go.Frame per acquisition date.

Only the PSI point trace is updated per frame (z position, colour and hover
data). The terrain trace stays static, which keeps the HTML file small.
Point z = DEM height + vertical exaggeration * displacement.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import plotly.graph_objects as go

logger = logging.getLogger(__name__)

MM_TO_M = 1e-3


def compute_z(z_base: np.ndarray, disp_mm: np.ndarray, exaggeration: float) -> np.ndarray:
    """Return plotted heights in metres.

    Parameters
    ----------
    z_base : (n_points,) DEM height at each PSI location [m].
    disp_mm : (n_points,) displacement of one epoch, relative to the first epoch [mm].
    exaggeration : Vertical exaggeration applied to the displacement only.
    """
    return z_base + exaggeration * disp_mm * MM_TO_M


def build_frames(
    z_base: np.ndarray,
    displacement: np.ndarray,
    dates: Sequence,
    exaggeration: float,
    points_trace_index: int = 1,
) -> list[go.Frame]:
    """Create one frame per epoch.

    Parameters
    ----------
    z_base : (n_points,) DEM heights [m].
    displacement : (n_points, n_epochs) displacement time series [mm].
    dates : Sequence of n_epochs dates (datetime-like).
    exaggeration : Vertical exaggeration factor for displacement.
    points_trace_index : Index of the PSI trace in fig.data (terrain = 0).
    """
    if displacement.shape[1] != len(dates):
        raise ValueError("Number of epochs does not match number of dates.")

    frames = []
    for k, date in enumerate(dates):
        d = displacement[:, k]
        frames.append(
            go.Frame(
                name=str(k),
                traces=[points_trace_index],
                data=[
                    go.Scatter3d(
                        z=compute_z(z_base, d, exaggeration),
                        marker=dict(color=d),
                        customdata=d,
                    )
                ],
                layout=go.Layout(title_text=f"Ground motion – {np.datetime_as_string(np.datetime64(date), unit='D')}"),
            )
        )
    logger.info("Built %d frames for %d points.", len(frames), displacement.shape[0])
    return frames