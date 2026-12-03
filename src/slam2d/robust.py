"""Robust pose-graph back ends that survive false loop closures.

All methods only re-weight the *loop-closure* factors (odometry is trusted) and are solved as a
sequence of weighted least-squares problems with the existing sparse LM solver
(iteratively re-weighted least squares, IRLS):

* ``huber``  – Huber kernel (convex; bounded influence but never zero).
* ``dcs``    – Dynamic Covariance Scaling, Agarwal et al., ICRA 2013. Scale
  ``s = min(1, 2Φ / (Φ + χ²))`` on the residual, i.e. weight ``s²``.
* ``gnc-gm`` – Graduated Non-Convexity with the Geman–McClure loss.
* ``gnc-tls`` – Graduated Non-Convexity with the truncated least squares loss
  (Yang, Antonante, Tzoumas & Carlone, "Graduated Non-Convexity for Robust Spatial Perception:
  From Non-Minimal Solvers to Global Outlier Rejection", RA-L 2020).

GNC starts from a convex surrogate of the robust loss (controlled by μ), solves it, then makes the
surrogate gradually less convex and re-solves from the previous solution. The weight updates are
the closed forms of Yang et al. (2020), Prop. 3 (GM) and Prop. 4 (TLS).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from .geometry import Array, wrap_angle
from .graph_slam import FactorGraph

METHODS = ("lm", "huber", "dcs", "gnc-gm", "gnc-tls")


def between_residuals_sq(g: FactorGraph, idx: np.ndarray, sqrt_w: list[Array]) -> Array:
    """Squared whitened residual ‖W e‖² of between factors ``idx`` using unweighted ``sqrt_w``."""
    P = g.poses
    bi = np.asarray(g.b_i)[idx]
    bj = np.asarray(g.b_j)[idx]
    Z = np.asarray(g.b_z)[idx]
    W = np.asarray(sqrt_w)
    xi, xj = P[bi], P[bj]
    ci, si = np.cos(xi[:, 2]), np.sin(xi[:, 2])
    cz, sz = np.cos(Z[:, 2]), np.sin(Z[:, 2])
    dx, dy = xj[:, 0] - xi[:, 0], xj[:, 1] - xi[:, 1]
    tx, ty = ci * dx + si * dy, -si * dx + ci * dy
    ex, ey = tx - Z[:, 0], ty - Z[:, 1]
    e = np.c_[cz * ex + sz * ey, -sz * ex + cz * ey, wrap_angle(xj[:, 2] - xi[:, 2] - Z[:, 2])]
    we = np.einsum("kab,kb->ka", W, e)
    return np.asarray(np.sum(we * we, axis=1), dtype=np.float64)


# ---------------------------------------------------------------------- weight functions
def huber_weights(r2: Array, k: float) -> Array:
    r = np.sqrt(r2)
    return np.where(r <= k, 1.0, k / np.maximum(r, 1e-12))


def dcs_weights(r2: Array, phi: float) -> Array:
    s = np.minimum(1.0, 2.0 * phi / (phi + r2))
    return np.asarray(s * s, dtype=np.float64)


def gnc_tls_weights(r2: Array, c2: float, mu: float) -> Array:
    """Closed-form TLS weight update of Yang et al. 2020 (Prop. 4)."""
    lo = mu / (mu + 1.0) * c2
    hi = (mu + 1.0) / mu * c2
    mid = np.sqrt(c2 * mu * (mu + 1.0) / np.maximum(r2, 1e-12)) - mu
    w = np.where(r2 <= lo, 1.0, np.where(r2 >= hi, 0.0, mid))
    return np.asarray(np.clip(w, 0.0, 1.0), dtype=np.float64)


def gnc_gm_weights(r2: Array, c2: float, mu: float) -> Array:
    """Closed-form Geman–McClure weight update of Yang et al. 2020 (Prop. 3)."""
    return np.asarray((mu * c2 / (r2 + mu * c2)) ** 2, dtype=np.float64)


@dataclass
class RobustResult:
    poses: Array
    weights: Array  # final weight of every robust factor (1 = inlier, 0 = rejected)
    outer_iterations: int
    lm_iterations: int
    seconds: float
    history: list[Array] = field(default_factory=list)  # weights after every outer iteration


def robust_optimize(
    g: FactorGraph,
    robust_idx: list[int] | np.ndarray,
    method: str = "gnc-tls",
    confidence: float = 0.99,
    max_outer: int = 100,
    inner_iter: int = 15,
    gnc_factor: float = 1.4,
    huber_k: float | None = None,
    dcs_phi: float = 1.0,
    warm_start: str = "ls",
) -> RobustResult:
    """Optimise ``g`` in place, treating the between factors ``robust_idx`` as possible outliers.

    ``confidence`` sets the inlier threshold c̄² = χ²₃(confidence) on the whitened residual
    ‖W e‖² for GNC (and the Huber corner k = c̄ unless given).

    ``warm_start="ls"`` starts the robust iterations from the plain least-squares solution with
    every loop closure (the textbook GNC/IRLS start); ``"odometry"`` starts them from the initial
    guess in ``g`` (chained odometry), which the false closures have not distorted yet.
    """
    t0 = time.perf_counter()
    idx = np.asarray(robust_idx, dtype=np.int64)
    w0 = [g.b_w[int(k)].copy() for k in idx]
    weights = np.ones(len(idx))
    c2 = float(chi2.ppf(confidence, 3))
    k_huber = float(np.sqrt(c2)) if huber_k is None else huber_k
    history: list[Array] = []
    lm_its = 0

    def set_weights(w: Array) -> None:
        for n, k in enumerate(idx):
            g.b_w[int(k)] = np.sqrt(w[n]) * w0[n]

    def solve(max_iter: int) -> None:
        nonlocal lm_its
        res = g.optimize(method="lm", max_iter=max_iter)
        lm_its += res.iterations

    if method == "lm" or len(idx) == 0:
        solve(100)
        return RobustResult(g.poses, weights, 1, lm_its, time.perf_counter() - t0, [weights.copy()])

    # step 0: plain least squares (the convex limit of every GNC surrogate)
    if warm_start == "ls":
        solve(100)
    elif warm_start != "odometry":
        raise ValueError(f"unknown warm_start {warm_start!r}")
    it = 0
    if method in ("huber", "dcs"):
        for it in range(1, max_outer + 1):  # noqa: B007 (``it`` is reported after the loop)
            r2 = between_residuals_sq(g, idx, w0)
            new = huber_weights(r2, k_huber) if method == "huber" else dcs_weights(r2, dcs_phi)
            history.append(new.copy())
            change = float(np.max(np.abs(new - weights)))
            weights = new
            set_weights(weights)
            solve(inner_iter)
            if change < 1e-3:
                break
    elif method in ("gnc-tls", "gnc-gm"):
        r2 = between_residuals_sq(g, idx, w0)
        rmax2 = float(np.max(r2))
        if method == "gnc-tls":
            mu = c2 / max(2.0 * rmax2 - c2, 1e-9)
            if mu <= 0 or 2.0 * rmax2 <= c2:  # every residual already inside the threshold
                mu = 1e6
        else:
            mu = max(2.0 * rmax2 / c2, 1.0)
        for it in range(1, max_outer + 1):
            if method == "gnc-tls":
                weights = gnc_tls_weights(r2, c2, mu)
            else:
                weights = gnc_gm_weights(r2, c2, mu)
            history.append(weights.copy())
            set_weights(weights)
            solve(inner_iter)
            r2 = between_residuals_sq(g, idx, w0)
            if method == "gnc-tls":
                # converged once every weight is binary (Yang et al.) or μ is huge
                binary = bool(np.all((weights < 1e-6) | (weights > 1 - 1e-6)))
                if (binary and it > 1) or mu > 1e5:
                    break
                mu *= gnc_factor
            else:
                if mu <= 1.0:
                    # at the final kernel, keep re-weighting until the weights settle (plain IRLS)
                    settled = float(np.max(np.abs(gnc_gm_weights(r2, c2, mu) - weights))) < 1e-3
                    if settled or it >= max_outer - 1:
                        break
                mu = max(mu / gnc_factor, 1.0)
        if method == "gnc-gm":
            weights = gnc_gm_weights(r2, c2, 1.0)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    set_weights(weights)
    return RobustResult(g.poses, weights, it, lm_its, time.perf_counter() - t0, history)


def classify(weights: Array, threshold: float = 0.5) -> np.ndarray:
    """Boolean inlier mask from final weights."""
    return np.asarray(weights >= threshold)
