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
* ``sc``     – Switchable Constraints, Sünderhauf & Protzel, IROS 2012: one switch variable
  s ∈ [0, 1] per loop closure, residual s·W e, switch prior (1 − s)/Ξ; poses and switches are
  optimised *jointly* with LM (``switchable_optimize``).
* ``aeros``  – adaptive robust kernel in the spirit of AEROS (Ramezani, Mattamala & Fallon,
  "AEROS: AdaptivE RObust least-Squares for graph-based SLAM", Front. Robot. AI 2022), built on
  Barron's general kernel ρ(r; α, c). The shape α is a latent variable: it is re-estimated from
  the current residuals by minimising the truncated negative log-likelihood
  Σ ρ(rᵢ; α) + N log Z(α) over α ∈ [α_min, 2] (continuous, bounded 1-D search), and the poses
  are then re-solved with the IRLS weights of that kernel; the two steps alternate.

GNC starts from a convex surrogate of the robust loss (controlled by μ), solves it, then makes the
surrogate gradually less convex and re-solves from the previous solution. The weight updates are
the closed forms of Yang et al. (2020), Prop. 3 (GM) and Prop. 4 (TLS).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.stats import chi2

from .geometry import Array, wrap_angle
from .graph_slam import FactorGraph

METHODS = ("lm", "huber", "dcs", "gnc-gm", "gnc-tls", "sc", "aeros")


def between_residuals_sq(g: FactorGraph, idx: np.ndarray, sqrt_w: list[Array]) -> Array:
    """Squared whitened residual ‖W e‖² of between factors ``idx`` using unweighted ``sqrt_w``."""
    we = between_whitened(g, g.poses, idx, sqrt_w)
    return np.asarray(np.sum(we * we, axis=1), dtype=np.float64)


def between_whitened(g: FactorGraph, P: Array, idx: np.ndarray, sqrt_w: list[Array]) -> Array:
    """Whitened residual vectors W e (k, 3) of between factors ``idx`` at poses ``P``."""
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
    return np.asarray(np.einsum("kab,kb->ka", W, e), dtype=np.float64)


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


# ---------------------------------------------------------------------- Barron / AEROS kernel
def barron_rho(r: Array, alpha: float, c: float = 1.0) -> Array:
    """Barron's general robust loss ρ(r; α, c) (CVPR 2019); α = 2 is ½(r/c)², α = 0 Cauchy-like,
    α → −∞ Welsch. The removable singularities at α = 0 and α = 2 are handled explicitly."""
    x2 = np.square(np.asarray(r, dtype=np.float64) / c)
    if abs(alpha - 2.0) < 1e-6:
        return np.asarray(0.5 * x2, dtype=np.float64)
    if abs(alpha) < 1e-6:
        return np.asarray(np.log1p(0.5 * x2), dtype=np.float64)
    b = abs(alpha - 2.0)
    return np.asarray(b / alpha * ((x2 / b + 1.0) ** (alpha / 2.0) - 1.0), dtype=np.float64)


def barron_weights(r2: Array, alpha: float, c: float = 1.0) -> Array:
    """IRLS weight ρ'(r)/r · c² (so w = 1 for α = 2) of Barron's loss, from squared residuals."""
    x2 = np.asarray(r2, dtype=np.float64) / (c * c)
    if abs(alpha - 2.0) < 1e-6:
        return np.ones_like(x2)
    b = abs(alpha - 2.0)
    return np.asarray((x2 / b + 1.0) ** (alpha / 2.0 - 1.0), dtype=np.float64)


_ALPHA_GRID = np.linspace(-10.0, 2.0, 241)


@lru_cache(maxsize=8)
def _log_partition_table(c: float, tau: float, n: int = 4001) -> Array:
    """log Z(α) = log ∫_{−τ}^{τ} exp(−ρ(r; α, c)) dr on ``_ALPHA_GRID`` (truncated: for α < 0 the
    kernel's density is not normalisable without the truncation)."""
    r = np.linspace(-tau, tau, n)
    dr = float(r[1] - r[0])
    out = []
    for a in _ALPHA_GRID:
        f = np.exp(-barron_rho(r, float(a), c))
        out.append(np.log(float(np.sum(f[1:] + f[:-1])) * 0.5 * dr))  # trapezoidal rule
    return np.array(out)


def adaptive_alpha(r: Array, c: float = 1.0, tau: float = 30.0, alpha_min: float = -10.0) -> float:
    """α* = argmin_α Σ ρ(rᵢ; α, c) + N log Z(α) over [alpha_min, 2] (bounded scalar search)."""
    from scipy.optimize import minimize_scalar

    logz = _log_partition_table(c, tau)
    rr = np.minimum(np.abs(np.asarray(r, dtype=np.float64)), tau)

    def nll(a: float) -> float:
        return float(np.sum(barron_rho(rr, a, c)) + len(rr) * np.interp(a, _ALPHA_GRID, logz))

    res = minimize_scalar(nll, bounds=(alpha_min, 2.0), method="bounded", options={"xatol": 1e-3})
    return float(res.x)


@dataclass
class RobustResult:
    poses: Array
    weights: Array  # final weight of every robust factor (1 = inlier, 0 = rejected)
    outer_iterations: int
    lm_iterations: int
    seconds: float
    history: list[Array] = field(default_factory=list)  # weights after every outer iteration
    alphas: list[float] = field(default_factory=list)  # AEROS: kernel shape α per outer iteration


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
    sc_xi: float = 1.0,
    aeros_c: float = 1.0,
    incremental_batch: int = 25,
) -> RobustResult:
    """Optimise ``g`` in place, treating the between factors ``robust_idx`` as possible outliers.

    ``confidence`` sets the inlier threshold c̄² = χ²₃(confidence) on the whitened residual
    ‖W e‖² for GNC (and the Huber corner k = c̄ unless given).

    ``warm_start="ls"`` starts the robust iterations from the plain least-squares solution with
    every loop closure (the textbook GNC/IRLS start); ``"odometry"`` starts them from the initial
    guess in ``g`` (chained odometry), which the false closures have not distorted yet.
    ``"incremental"`` re-solves growing prefixes of the trajectory (``incremental_batch`` poses at a
    time), each warm-started from the previous solution plus chained odometry for the new poses —
    the online setting switchable constraints were designed for (see ``incremental_optimize``).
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
    if warm_start == "incremental":
        return incremental_optimize(g, idx, method, batch=incremental_batch, sc_xi=sc_xi, aeros_c=aeros_c)
    if method == "sc":
        if warm_start == "ls":
            solve(100)
        elif warm_start != "odometry":
            raise ValueError(f"unknown warm_start {warm_start!r}")
        res = switchable_optimize(g, idx, xi=sc_xi)
        res.lm_iterations += lm_its
        res.seconds = time.perf_counter() - t0
        return res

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
    elif method == "aeros":
        # alternate: (1) fit the kernel shape α to the current residuals, (2) IRLS pose solve
        alphas: list[float] = []
        for it in range(1, max_outer + 1):  # noqa: B007
            r2 = between_residuals_sq(g, idx, w0)
            alpha = adaptive_alpha(np.sqrt(r2), c=aeros_c)
            alphas.append(alpha)
            new = barron_weights(r2, alpha, aeros_c)
            history.append(new.copy())
            change = float(np.max(np.abs(new - weights)))
            weights = new
            set_weights(weights)
            solve(inner_iter)
            if change < 1e-3 and it > 1:
                break
        set_weights(weights)
        out = RobustResult(g.poses, weights, it, lm_its, time.perf_counter() - t0, history)
        out.alphas = alphas
        return out
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    set_weights(weights)
    return RobustResult(g.poses, weights, it, lm_its, time.perf_counter() - t0, history)


def switchable_optimize(
    g: FactorGraph,
    robust_idx: list[int] | np.ndarray,
    xi: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-7,
    lam0: float = 1e-4,
) -> RobustResult:
    """Switchable constraints (Sünderhauf & Protzel 2012), solved jointly with sparse LM.

    State = poses + one switch s_k ∈ [0, 1] per robust factor. The robust factor's whitened
    residual becomes ψ(s)·W e with the linear switch function ψ(s) = s, and every switch gets a
    prior (γ − s)/Ξ with γ = 1 (``xi`` = Ξ). ∂(sWe)/∂s = We, ∂(sWe)/∂x = s·∂(We)/∂x. Switches are
    clamped to [0, 1] after each step. The graph's weights are set to s_k² · Ω on return so the
    result matches the IRLS interface; ``weights`` are s_k².
    """
    t0 = time.perf_counter()
    idx = np.asarray(robust_idx, dtype=np.int64)
    m = len(idx)
    w0 = [g.b_w[int(k)].copy() for k in idx]
    n3 = 3 * g.n_poses
    if len(g.landmarks):
        raise ValueError("switchable_optimize supports pose graphs only")
    # row offset of between factor k in FactorGraph.linearize: prior (3 rows) then 3 per factor
    row0 = (3 if g.prior is not None else 0) + 3 * idx

    def evaluate(P: Array, s: Array, jac: bool) -> tuple[Array, sp.csr_matrix | None]:
        for n, k in enumerate(idx):
            g.b_w[int(k)] = s[n] * w0[n]
        r, J = g.linearize(P.ravel(), jacobian=jac)
        r_sw = (s - 1.0) / xi
        rr = np.concatenate([r, r_sw])
        if not jac:
            return rr, None
        assert J is not None
        we = between_whitened(g, P, idx, w0)  # (m, 3) = ∂ residual / ∂ s
        rows = (row0[:, None] + np.arange(3)[None, :]).ravel()
        cols = np.repeat(n3 + np.arange(m), 3)
        Js = sp.csr_matrix((we.ravel(), (rows, cols)), shape=(J.shape[0], n3 + m))
        Jp = sp.hstack([J, sp.csr_matrix((J.shape[0], m))])
        Jsw = sp.csr_matrix((np.full(m, 1.0 / xi), (np.arange(m), n3 + np.arange(m))), shape=(m, n3 + m))
        return rr, sp.vstack([Jp + Js, Jsw]).tocsr()

    P = g.poses.copy()
    s = np.ones(m)
    r, J = evaluate(P, s, True)
    c = 0.5 * float(r @ r)
    lam = lam0
    it = 0
    history: list[Array] = []
    for it in range(1, max_iter + 1):  # noqa: B007 (``it`` is reported after the loop)
        assert J is not None
        H = (J.T @ J).tocsc()
        gvec = J.T @ r
        accepted = False
        while True:
            A = H + sp.diags(lam * np.maximum(H.diagonal(), 1e-9))
            dx = spla.spsolve(A.tocsc(), -gvec)
            P_new = P + dx[:n3].reshape(-1, 3)
            P_new[:, 2] = wrap_angle(P_new[:, 2])
            s_new = np.clip(s + dx[n3:], 0.0, 1.0)
            r_new, _ = evaluate(P_new, s_new, False)
            c_new = 0.5 * float(r_new @ r_new)
            if c_new < c:
                accepted = True
                lam = max(lam / 10, 1e-12)
                break
            lam *= 10
            if lam > 1e10:
                break
        if not accepted:
            break
        rel = (c - c_new) / max(c, 1e-12)
        P, s, c = P_new, s_new, c_new
        history.append(s * s)
        r, J = evaluate(P, s, True)
        if np.linalg.norm(dx) < tol or abs(rel) < tol:
            break
    evaluate(P, s, False)  # leaves g.b_w = s·W0
    g.poses = P.copy()
    return RobustResult(g.poses, s * s, it, it, time.perf_counter() - t0, history)


def classify(weights: Array, threshold: float = 0.5) -> np.ndarray:
    """Boolean inlier mask from final weights."""
    return np.asarray(weights >= threshold)


def incremental_optimize(
    g: FactorGraph,
    robust_idx: list[int] | np.ndarray,
    method: str,
    batch: int = 25,
    sc_xi: float = 1.0,
    aeros_c: float = 1.0,
) -> RobustResult:
    """Batch-incremental robust solve: poses 0..T for T = batch, 2·batch, …, N−1.

    Each prefix graph holds every factor whose poses are all ≤ T. Its initial guess is the previous
    prefix's solution, extended by chaining the odometry factors (consecutive-pose between factors
    that are not robust) for the new poses. This mimics an online back end: when a loop closure
    arrives, the current estimate has drifted only since the last solve, so true closures have small
    residuals and false ones large. Only the last prefix (= the full graph) is returned; ``g`` is
    updated in place. ``seconds`` covers all prefix solves.
    """
    from .geometry import compose

    t0 = time.perf_counter()
    idx = np.asarray(robust_idx, dtype=np.int64)
    robust_set = set(int(k) for k in idx)
    N = g.n_poses
    bi, bj = np.asarray(g.b_i), np.asarray(g.b_j)
    hi = np.maximum(bi, bj)
    odo = {int(bi[k]): k for k in range(len(bi)) if k not in robust_set and bj[k] == bi[k] + 1}
    est = g.poses[:1].copy()
    ends = list(range(batch, N - 1, batch)) + [N - 1]
    lm_its, outer = 0, 0
    res: RobustResult | None = None
    sub_to_full: np.ndarray = np.zeros(0, dtype=np.int64)
    for T in ends:
        init = [p for p in est]
        for k in range(len(est), T + 1):
            init.append(compose(init[-1], g.b_z[odo[k - 1]]))
        sub = FactorGraph(poses=np.array(init))
        sub.prior, sub.prior_w = g.prior, g.prior_w
        sub_idx: list[int] = []
        members = np.flatnonzero(hi <= T)
        for m in members.tolist():
            n = sub.add_between(int(bi[m]), int(bj[m]), g.b_z[m], sqrt_info=g.b_w[m])
            if m in robust_set:
                sub_idx.append(n)
        res = robust_optimize(sub, sub_idx, method=method, warm_start="odometry", sc_xi=sc_xi, aeros_c=aeros_c)
        lm_its += res.lm_iterations
        outer += res.outer_iterations
        est = sub.poses.copy()
        sub_to_full = members
    assert res is not None
    # copy back: poses and the robust factors' final weights (order of idx)
    g.poses = est
    pos = {int(k): n for n, k in enumerate(sub_to_full)}
    w_full = np.ones(len(idx))
    sub_robust = [pos[int(k)] for k in idx]  # sub-graph factor index of each robust factor
    sub_rank = {n: r for r, n in enumerate(sorted(sub_robust))}
    for r, k in enumerate(idx):
        w_full[r] = res.weights[sub_rank[pos[int(k)]]]
        g.b_w[int(k)] = np.sqrt(w_full[r]) * g.b_w[int(k)]
    out = RobustResult(g.poses, w_full, outer, lm_its, time.perf_counter() - t0, res.history)
    out.alphas = res.alphas
    return out
