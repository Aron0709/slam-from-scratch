"""Plot helpers shared by the scripts (matplotlib only)."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Ellipse

from .geometry import Array

# fixed colour per method (validated categorical order: blue, orange, aqua, yellow, magenta, green, violet)
COLORS = {
    "truth": "#3a3a3a",
    "Dead reckoning": "#f47230",
    "EKF-SLAM": "#257de0",
    "EKF-SLAM (NN)": "#6a4ce2",
    "EKF-SLAM (JCBB)": "#ee7fac",
    "Graph-SLAM": "#00b894",
    "Pose graph (loop closures)": "#008a17",
}


def style_axes(ax: Axes) -> None:
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#666666", labelsize=8)


def cov_ellipse(mean: Array, cov: Array, nsig: float = 3.0, **kw: object) -> Ellipse:
    """Ellipse patch for the ``nsig``-sigma contour of a 2D Gaussian."""
    vals, vecs = np.linalg.eigh(cov[:2, :2])
    vals = np.maximum(vals, 1e-12)
    ang = float(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])))
    w, h = 2 * nsig * np.sqrt(vals[1]), 2 * nsig * np.sqrt(vals[0])
    return Ellipse((float(mean[0]), float(mean[1])), w, h, angle=ang, fill=False, **kw)  # type: ignore[arg-type]
