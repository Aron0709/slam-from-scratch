"""2D lidar on a wall-segment world, point-to-line ICP and scan-matching degeneracy analysis.

Degeneracy detection follows Zhang, Kaess & Singh, "On degeneracy of optimization-based state
estimation problems", ICRA 2016: eigen-decompose the scan-matching normal matrix H = JᵀJ;
eigen-directions with λ below a threshold are not constrained by the geometry. The *solution
remapping* step only updates the estimate along well-constrained eigenvectors and keeps the
initial guess (here: wheel odometry) along the degenerate ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geometry import Array, wrap_angle


def raycast(segments: Array, pose: Array, angles: Array, max_range: float) -> Array:
    """Ranges from ``pose`` along robot-frame ``angles`` to the closest segment (inf = no hit)."""
    th = pose[2] + angles
    d = np.c_[np.cos(th), np.sin(th)]  # (B, 2)
    p = pose[:2]
    a, b = segments[:, :2], segments[:, 2:]
    s = b - a  # (K, 2)
    # solve p + t d = a + u s  ->  t = cross(a - p, s) / cross(d, s), u = cross(a - p, d) / cross(d, s)
    ap = a - p
    den = d[:, 0:1] * s[None, :, 1] - d[:, 1:2] * s[None, :, 0]  # (B, K)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ap[None, :, 0] * s[None, :, 1] - ap[None, :, 1] * s[None, :, 0]) / den
        u = (ap[None, :, 0] * d[:, 1:2] - ap[None, :, 1] * d[:, 0:1]) / den
    hit = (np.abs(den) > 1e-12) & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
    t = np.where(hit, t, np.inf)
    r = t.min(axis=1)
    return np.asarray(np.where(r <= max_range, r, np.inf), dtype=np.float64)


def scan_points(ranges: Array, angles: Array) -> Array:
    """Finite returns as (N, 2) points in the sensor frame."""
    ok = np.isfinite(ranges)
    return np.c_[ranges[ok] * np.cos(angles[ok]), ranges[ok] * np.sin(angles[ok])]


def estimate_normals(points: Array, k: int = 7) -> tuple[Array, Array]:
    """Unit normals from PCA of k nearest neighbours; also returns a planarity score in [0, 1]."""
    tree = cKDTree(points)
    _, nn = tree.query(points, k=min(k, len(points)))
    nb = points[nn]  # (N, k, 2)
    c = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", c, c)
    w, v = np.linalg.eigh(cov)
    normals = v[:, :, 0]  # eigenvector of the smallest eigenvalue
    planarity = 1.0 - w[:, 0] / np.maximum(w[:, 1], 1e-12)
    return np.asarray(normals, dtype=np.float64), np.asarray(planarity, dtype=np.float64)


@dataclass
class ICPResult:
    delta: Array  # relative pose (x, y, theta) of the source scan in the reference frame
    hessian: Array  # 3x3 JᵀJ at the solution (unit-weight residuals, m² units)
    eigvals: Array  # ascending eigenvalues of ``hessian``
    eigvecs: Array  # columns = eigenvectors
    degenerate: np.ndarray  # bool per eigen-direction
    n_matches: int
    rmse: float


def icp_point_to_line(
    ref: Array,
    src: Array,
    init: Array,
    iterations: int = 20,
    max_dist: float = 0.5,
    degeneracy_threshold: float | None = None,
) -> ICPResult:
    """Align ``src`` (sensor frame of the new scan) to ``ref`` (sensor frame of the old scan).

    Minimises Σ (nᵢ · (T pᵢ − qᵢ))² with Gauss–Newton. If ``degeneracy_threshold`` is given, each
    step is solved only in the span of eigenvectors of JᵀJ with λ ≥ threshold (solution
    remapping); the degenerate directions keep the initial guess.
    """
    tree = cKDTree(ref)
    normals, planarity = estimate_normals(ref)
    x = np.asarray(init, dtype=np.float64).copy()
    H = np.zeros((3, 3))
    n_match, rmse = 0, float("nan")
    evals, evecs = np.zeros(3), np.eye(3)
    degenerate = np.zeros(3, bool)
    for _ in range(iterations):
        c, s = np.cos(x[2]), np.sin(x[2])
        R = np.array([[c, -s], [s, c]])
        p = src @ R.T + x[:2]
        dist, nn = tree.query(p)
        ok = (dist < max_dist) & (planarity[nn] > 0.8)
        if ok.sum() < 6:
            break
        q, n, ps = ref[nn[ok]], normals[nn[ok]], src[ok]
        r = np.sum(n * (p[ok] - q), axis=1)
        dRp = ps @ np.array([[-s, -c], [c, -s]]).T  # d(R p)/dθ
        J = np.c_[n, np.sum(n * dRp, axis=1)]
        H = J.T @ J
        g = J.T @ r
        evals, evecs = np.linalg.eigh(H)
        if degeneracy_threshold is not None:
            degenerate = evals < degeneracy_threshold
        else:
            degenerate = np.zeros(3, bool)
        good = ~degenerate & (evals > 1e-9)
        # step restricted to the well-constrained eigen-directions
        V = evecs[:, good]
        dx = -V @ ((V.T @ g) / evals[good])
        x = x + dx
        x[2] = wrap_angle(float(x[2]))
        n_match, rmse = int(ok.sum()), float(np.sqrt(np.mean(r * r)))
        if np.linalg.norm(dx) < 1e-6:
            break
    return ICPResult(x, H, evals, evecs, degenerate, n_match, rmse)
