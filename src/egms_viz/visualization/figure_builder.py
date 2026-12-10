"""Assemble the final figure: terrain, PSI points and frames, slider,
play/pause buttons, camera, colour bar and orientation aids (scale bar,
north arrow, context note). Export the result as a standalone HTML file.
"""
from __future__ import annotations

import html as html_lib
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import plotly.graph_objects as go

from .frames import build_frames, compute_z

logger = logging.getLogger(__name__)

# Diverging scale with a neutral grey centre (visible on bright imagery)
GREY_DIVERGING = [
    [1.0, "rgb(178,24,43)"],    # red: strong uplift
    [0.75, "rgb(239,138,98)"],
    [0.5, "rgb(150,150,150)"],  # neutral centre
    [0.25, "rgb(103,169,207)"],
    [0.0, "rgb(33,102,172)"],   # blue: strong subsidience
]

BG = "rgb(10,12,16)"              # dark anthracite background
FG = "rgb(230,232,236)"           # light grey for lines and text
FG_DIM = "rgb(140,145,155)"       # muted colour for slider and other elements
CTRL_BG = "rgb(24,27,33)"         # button background
CTRL_ACTIVE = "rgb(70,76,90)"     # active or hovered button


def _orientation_traces(x: np.ndarray, y: np.ndarray, z_ref: float,
                        scale_km: float | None = None,
                        corner: str = "se") -> list[go.Scatter3d]:
    """Create the scale bar and north arrow as static white 3D traces.

    Both sit at the same height (``z_ref``) and on the same baseline (``y0``).
    If ``scale_km`` is not given, the nearest "nice" length (0.5, 1, 2, 5, 10,
    20 km) to 20 % of the horizontal extent is used.

    Args:
        x: X coordinates of the points, in metres.
        y: Y coordinates of the points, in metres.
        z_ref: Reference height for the traces, in metres.
        scale_km: Length of the scale bar in kilometres, or ``None`` for automatic.
        corner: ``"se"`` places the elements in the lower right (default),
            ``"sw"`` in the lower left.

    Returns:
        List with the scale bar trace and the north arrow trace.
    """
    dx, dy = float(np.ptp(x)), float(np.ptp(y))
    if scale_km is None:
        raw = 0.2 * dx / 1000
        scale_km = min((0.5, 1, 2, 5, 10, 20), key=lambda v: abs(v - raw))
    length = scale_km * 1000
    y0 = y.min() + 0.04 * dy
    arrow_len = 0.10 * dy
    gap = 0.06 * dx
    font = dict(size=14, color=FG)
    line = dict(color=FG, width=6)

    if corner == "sw":
        xs0 = x.min() + 0.04 * dx          # start of scale bar
        xs1 = xs0 + length
        xa = xs1 + gap                     # north arrow right of the bar
    else:
        xs1 = x.max() - 0.04 * dx          # end of scale bar at the right edge
        xs0 = xs1 - length
        xa = xs0 - gap                     # north arrow left of the bar

    scale = go.Scatter3d(
        x=[xs0, xs1], y=[y0, y0], z=[z_ref-200, z_ref-200],
        mode="lines+text", line=line,
        text=["", f"{scale_km:g} km"], textposition="top center", textfont=font,
        hoverinfo="skip", showlegend=False, name="scale",
    )
    north = go.Scatter3d(
        x=[xa, xa], y=[y0, y0 + arrow_len], z=[z_ref-200, z_ref-200],
        mode="lines+text", line=line,
        text=["", "N"], textposition="top center", textfont=font,
        hoverinfo="skip", showlegend=False, name="north",
    )
    return [scale, north]


def _animate_args(duration_ms: int) -> dict:
    """Return common animation arguments.

    ``redraw=True`` is required for Scatter3d traces to update correctly.

    Args:
        duration_ms: Duration of a single frame in milliseconds.

    Returns:
        Dictionary of arguments for Plotly's ``animate`` method.
    """
    return dict(
        frame=dict(duration=duration_ms, redraw=True),
        transition=dict(duration=0),
        mode="immediate",
        fromcurrent=True,
    )


def build_figure(
    terrain_trace: go.Surface,
    x: np.ndarray,
    y: np.ndarray,
    z_base: np.ndarray,
    displacement: np.ndarray,
    dates: Sequence,
    exaggeration: float = 100.0,
    frame_duration_ms: int = 200,
    marker_size: float = 3.0,
    colorscale: str = "RdBu",
    symmetric_range_mm: float | None = None,
    range_percentile: float = 98.0,
    z_aspect: float = 0.35,
    camera_eye: Sequence[float] = (1.4, -1.6, 0.9),
    context_note: str = "",
) -> go.Figure:
    """Build the animated 4D figure.

    Args:
        terrain_trace: Static DEM surface from ``terrain.py``, with real heights in metres.
        x: PSI X coordinates in a metric CRS, shape ``(n_points,)``, in metres.
        y: PSI Y coordinates in a metric CRS, shape ``(n_points,)``, in metres.
        z_base: DEM height at each PSI point, shape ``(n_points,)``, in metres.
        displacement: Displacement per point and epoch, shape
            ``(n_points, n_epochs)``, in millimetres. The first epoch is zero.
        dates: Acquisition dates, length ``n_epochs``.
        exaggeration: Vertical exaggeration of the displacement. Document it in the report.
        frame_duration_ms: Duration of a single animation frame in milliseconds.
        marker_size: Marker size of the PSI points.
        colorscale: Plotly colour scale name, or ``"grey_diverging"`` for the custom scale.
        symmetric_range_mm: Colour range of ±value in millimetres. If ``None``,
            the ``range_percentile`` of |displacement| is used.
        range_percentile: Percentile of |displacement| used when
            ``symmetric_range_mm`` is ``None``.
        z_aspect: Z-axis aspect ratio of the scene, relative to x.
        camera_eye: Initial camera position ``(x, y, z)``.
        context_note: Small note in the lower left, for example on exaggeration or sources.

    Returns:
        The assembled Plotly figure.
    """
    if symmetric_range_mm is None:
        symmetric_range_mm = float(np.nanpercentile(np.abs(displacement), range_percentile))

    d0 = displacement[:, 0]
    points_trace = go.Scatter3d(
        x=x, y=y, z=compute_z(z_base, d0, exaggeration),
        mode="markers",
        showlegend=False,
        marker=dict(
            size=marker_size,
            color=d0,
            colorscale=GREY_DIVERGING if colorscale == "grey_diverging" else colorscale,
            cmin=-symmetric_range_mm,
            cmax=symmetric_range_mm,
            colorbar=dict(
                title=dict(text="Vertical Displacement (mm)", font=dict(color=FG)),
                tickfont=dict(color=FG),
                len=0.6, x=0.98, thickness=14,
                outlinewidth=0,
            ),
        ),
        customdata=d0,
        hovertemplate="E: %{x:.0f} m<br>N: %{y:.0f} m<br>"
                      "Displacement: %{customdata:.1f} mm<extra></extra>",
    )

    # The points trace must stay at index 1, because frames update traces=[1]
    fig = go.Figure(data=[terrain_trace, points_trace])
    fig.frames = build_frames(z_base, displacement, dates, exaggeration, points_trace_index=1)

    # Fixed z-range so the axis does not rescale during the animation
    z_pad = exaggeration * np.nanmax(np.abs(displacement)) * 1e-3
    terrain_z = np.asarray(terrain_trace.z, dtype=float)
    z_min = float(min(np.nanmin(terrain_z), np.nanmin(z_base) - z_pad))
    z_max = float(max(np.nanmax(terrain_z), np.nanmax(z_base) + z_pad))

    # Orientation aids (static traces appended after the points trace)
    z_ref = float(np.nanmax(terrain_z))
    for tr in _orientation_traces(x, y, z_ref):
        fig.add_trace(tr)

    bottom_margin = 110

    # Controls: buttons, slider and DEM switch in one row
    steps = [
        dict(
            method="animate",
            label=str(np.datetime_as_string(np.datetime64(d), unit="D")),
            args=[[str(k)], _animate_args(0)],
        )
        for k, d in enumerate(dates)
    ]
    play_buttons = dict(
        type="buttons", direction="left",
        x=0.02, xanchor="left", y=0.01, yanchor="top",
        pad=dict(t=20, b=20, l=10, r=10),
        buttons=[
            dict(label="▶ Play", method="animate",
                 args=[None, _animate_args(frame_duration_ms)]),
            dict(label="⏸ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False),
                                    mode="immediate", transition=dict(duration=0))]),
        ],
    )
    dem_buttons = dict(
        type="buttons", direction="left",
        x=1.0, xanchor="right", y=0.01, yanchor="top",
        pad=dict(t=20, b=20, l=10, r=10),
        buttons=[
            dict(label="DEM on", method="restyle", args=[{"visible": True}, [0]]),
            dict(label="DEM off", method="restyle", args=[{"visible": False}, [0]]),
        ],
    )
    btn_style = dict(
        bgcolor=CTRL_BG, bordercolor=FG_DIM, borderwidth=1,
        font=dict(color=FG, size=12),
        active=-1,
    )
    play_buttons.update(btn_style)
    dem_buttons.update(btn_style)
    buttons = [play_buttons, dem_buttons]

    sliders = [dict(
        active=0,
        x=0.20, len=0.62, xanchor="left", y=0.01, yanchor="top",
        pad=dict(t=10, b=20, l=10, r=10),
        currentvalue=dict(prefix="Date: ", xanchor="left", offset=10,
                          font=dict(color=FG, size=13)),
        font=dict(color=FG_DIM, size=10),
        bgcolor=FG_DIM,
        activebgcolor=FG,
        bordercolor=FG_DIM,
        tickcolor=FG_DIM,
        ticklen=4,
        steps=steps,
    )]

    annotations = []
    if context_note:
        annotations.append(dict(
            text=context_note, xref="paper", yref="paper",
            x=1, y=0, xanchor="right", yanchor="bottom",
            yshift=-bottom_margin + 8,
            showarrow=False, align="right",
            font=dict(size=10, color=FG_DIM),
            bgcolor="rgba(0,0,0,0)",
        ))

    dx, dy = float(np.ptp(x)), float(np.ptp(y))
    ratio_xy = dy / dx if dx > 0 else 1.0
    eye = dict(x=camera_eye[0], y=camera_eye[1], z=camera_eye[2])

    axis_off = dict(visible=False, showbackground=False)

    fig.update_layout(
        template="none",
        # uirevision="keep",
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(color=FG),
        updatemenus=buttons,
        sliders=sliders,
        annotations=annotations,
        scene=dict(
            uirevision="keep",
            bgcolor=BG,
            xaxis=axis_off,
            yaxis=axis_off,
            zaxis=dict(
                visible=True,
                title=dict(text="Height (m)", font=dict(color=FG)),
                tickfont=dict(color=FG),
                range=[z_min, z_max],
                showbackground=False,
                showgrid=True,
                gridcolor="rgba(255,255,255,0.12)",
                zeroline=False,
                linecolor=FG_DIM,
            ),
            aspectmode="manual",
            aspectratio=dict(x=1, y=ratio_xy, z=z_aspect),
            camera=dict(eye=eye),
        ),
        margin=dict(l=0, r=0, t=0, b=bottom_margin),
    )
    return fig


def export_html(fig: go.Figure, path: str | Path, page_title: str = "EGMS PSI 4D") -> Path:
    """Write a standalone interactive HTML file with Plotly JS loaded from a CDN.

    Adds the page title and CSS for the control buttons to the generated HTML.

    Args:
        fig: The figure to export.
        path: Target file path. Parent directories are created if needed.
        page_title: Browser tab title.

    Returns:
        The path of the written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs="cdn", auto_play=False,
                   default_width="100%", default_height="100vh")
    content = path.read_text(encoding="utf-8")
    css = f"""<style>
html,body{{margin:0;background:{BG};}}
.updatemenu-item-rect{{fill:{CTRL_BG} !important;stroke:{FG_DIM};transition:fill .15s;}}
.updatemenu-item-rect:hover{{fill:{CTRL_ACTIVE} !important;}}
.updatemenu-button:hover .updatemenu-item-rect{{fill:{CTRL_ACTIVE} !important;}}
.updatemenu-item-text{{fill:{FG} !important;}}
</style>"""
    content = content.replace(
        "<head>",
        f"<head>\n<title>{html_lib.escape(page_title)}</title>\n{css}", 1)
    
    js = """
<script>
document.addEventListener("DOMContentLoaded", function () {
    const gd = document.querySelector(".plotly-graph-div");
    if (!gd) return;

    let dragging = false;

    gd.addEventListener("pointerdown", function (event) {
        // Nur Interaktionen innerhalb der 3D-Szene
        if (!event.target.closest(".gl-container")) return;

        dragging = true;

        Plotly.animate(gd, [null], {
            mode: "immediate",
            frame: { duration: 0, redraw: false },
            transition: { duration: 0 }
        });
    });

    function resumeAnimation() {
        if (!dragging) return;

        dragging = false;

        Plotly.animate(gd, null, {
            mode: "immediate",
            frame: { duration: 200, redraw: true },
            transition: { duration: 0 },
            fromcurrent: true
        });
    }

    window.addEventListener("pointerup", resumeAnimation);
    window.addEventListener("pointercancel", resumeAnimation);
});
</script>
"""

    content = content.replace("</body>", js + "\n</body>")

    path.write_text(content, encoding="utf-8")
    logger.info("Figure exported to %s", path)
    return path