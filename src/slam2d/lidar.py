"""2D lidar on a wall-segment world, point-to-line ICP and scan-matching degeneracy analysis.

Degeneracy detection follows Zhang, Kaess & Singh, "On degeneracy of optimization-based state
estimation problems", ICRA 2016: eigen-decompose the scan-matching normal matrix H = JᵀJ;
eigen-directions with λ below a threshold are not constrained by the geometry. The *solution
remapping* step only updates the estimate along well-constrained eigenvectors and keeps the
initial guess (here: wheel odometry) along the degenerate ones.

Units caveat (found in round 2): the parameters are (m, m, rad), so JᵀJ mixes m⁰, m¹ and m² entries
and its eigenvectors mix translation and rotation. In the tunnel the degenerate eigenvector is
(axis, ε) with ε ≈ −H_xθ / H_θθ ≠ 0. Remapping along that mixed vector pins the *combination*
x + εθ at the odometry guess, which is the *conditional* minimum over (y, θ) at fixed x: any bias
in the scan's weak axial information leaks into the heading through H_xθ. ``remap="translation"``
instead takes the full Newton step (the Schur-complement / *marginal* step for y and θ) and then
resets only the pure-translation component along the degenerate axis to the initial guess.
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
    remap: str = "eigen",
) -> ICPResult:
    """Align ``src`` (sensor frame of the new scan) to ``ref`` (sensor frame of the old scan).

    Minimises Σ (nᵢ · (T pᵢ − qᵢ))² with Gauss–Newton. If ``degeneracy_threshold`` is given, each
    step is solved only in the span of eigenvectors of JᵀJ with λ ≥ threshold (solution
    remapping); the degenerate directions keep the initial guess.

    ``remap`` selects how the degenerate direction is kept at the initial guess:

    * ``"eigen"`` – Zhang et al.'s solution remapping on the raw (mixed-unit) eigenvectors: the step
      is restricted to the well-constrained eigen-directions (round-1 behaviour).
    * ``"translation"`` – full Gauss–Newton step (marginal in y, θ), then the step's component along
      the degenerate *translation* axis d (the eigenvector's x/y part, normalised, θ part 0) is
      removed, so the axial translation stays at the initial guess and the heading is untouched.
    """
    if remap not in ("eigen", "translation"):
        raise ValueError(f"unknown remap {remap!r}")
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
        if remap == "eigen" or not degenerate.any():
            # step restricted to the well-constrained eigen-directions
            V = evecs[:, good]
            dx = -V @ ((V.T @ g) / evals[good])
        else:
            nz = evals > 1e-9
            dx = -evecs[:, nz] @ ((evecs[:, nz].T @ g) / evals[nz])  # full (pseudo-inverse) step
        x = x + dx
        x[2] = wrap_angle(float(x[2]))
        n_match, rmse = int(ok.sum()), float(np.sqrt(np.mean(r * r)))
        if np.linalg.norm(dx) < 1e-6:
            break
    if remap == "translation" and degenerate.any():
        # keep the axial translation at the initial guess; y and θ stay at the full solution
        D = degenerate_translation_axes(evecs[:, degenerate])
        x = x - D @ (D.T @ (x - np.asarray(init, dtype=np.float64)))
    return ICPResult(x, H, evals, evecs, degenerate, n_match, rmse)


def degenerate_translation_axes(V_deg: Array) -> Array:
    """Pure-translation directions (columns, θ entry 0, orthonormal) of degenerate eigenvectors.

    The eigenvectors of the mixed-unit ICP Hessian carry a small heading component; physically the
    unobservable motion in a corridor is a translation, so only the (x, y) part is kept.
    """
    T = np.zeros((3, V_deg.shape[1]))
    T[:2] = V_deg[:2]
    keep = np.linalg.norm(T, axis=0) > 1e-6
    if not keep.any():
        return np.zeros((3, 0))
    Q, _ = np.linalg.qr(T[:, keep])
    return np.asarray(Q, dtype=np.float64)
