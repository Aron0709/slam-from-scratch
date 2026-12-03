"""Sparse non-linear least-squares SLAM back end (pose graph + landmarks).

Variables are robot poses (x, y, theta) and, optionally, 2D point landmarks. Factors:

* ``between``: relative-pose constraint (odometry or loop closure), g2o error convention
  ``e = t2v(Z⁻¹ · (Xi⁻¹ · Xj))``
* ``range_bearing``: landmark observation ``e = h(x_i, l_k) - z``
* ``prior``: anchors pose 0 (fixes the gauge freedom)

The whitened Jacobian is assembled as a ``scipy.sparse`` matrix and the normal equations are
solved with sparse LU (SuperLU) inside Gauss-Newton or Levenberg-Marquardt iterations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import Array, inverse_range_bearing, wrap_angle
from .simulation import SimData


def _sqrt_info(cov_or_info: Array, is_info: bool = False) -> Array:
    """Upper-triangular W with WᵀW = Ω (information)."""
    info = cov_or_info if is_info else np.linalg.inv(cov_or_info)
    return np.asarray(np.linalg.cholesky(info).T)


@dataclass
class FactorGraph:
    poses: Array  # (N, 3) current estimate
    landmarks: Array = field(default_factory=lambda: np.zeros((0, 2)))  # (M, 2)
    # between factors
    b_i: list[int] = field(default_factory=list)
    b_j: list[int] = field(default_factory=list)
    b_z: list[Array] = field(default_factory=list)
    b_w: list[Array] = field(default_factory=list)
    # range-bearing factors
    rb_i: list[int] = field(default_factory=list)
    rb_l: list[int] = field(default_factory=list)
    rb_z: list[Array] = field(default_factory=list)
    rb_w: list[Array] = field(default_factory=list)
    # prior on pose 0
    prior: Array | None = None
    prior_w: Array = field(default_factory=lambda: np.eye(3) * 1e3)

    # -------------------------------------------------------------- building
    def add_between(
        self,
        i: int,
        j: int,
        z: Array,
        cov: Array | None = None,
        info: Array | None = None,
        sqrt_info: Array | None = None,
    ) -> int:
        """Add a relative-pose factor; returns its index. ``sqrt_info`` (W with WᵀW = Ω) may be
        rank-deficient, which lets a factor constrain only some directions."""
        self.b_i.append(i)
        self.b_j.append(j)
        self.b_z.append(np.asarray(z, dtype=float))
        if sqrt_info is not None:
            self.b_w.append(np.asarray(sqrt_info, dtype=float))
        elif info is not None:
            self.b_w.append(_sqrt_info(info, True))
        else:
            self.b_w.append(_sqrt_info(np.asarray(cov)))
        return len(self.b_i) - 1

    def add_range_bearing(self, i: int, lm: int, z: Array, cov: Array) -> None:
        self.rb_i.append(i)
        self.rb_l.append(lm)
        self.rb_z.append(np.asarray(z, dtype=float))
        self.rb_w.append(_sqrt_info(cov))

    @property
    def n_poses(self) -> int:
        return len(self.poses)

    @property
    def n_vars(self) -> int:
        return 3 * len(self.poses) + 2 * len(self.landmarks)

    @property
    def n_factors(self) -> int:
        return len(self.b_i) + len(self.rb_i) + (self.prior is not None)

    # -------------------------------------------------------------- linearisation
    def _pack(self) -> Array:
        return np.concatenate([self.poses.ravel(), self.landmarks.ravel()])

    def _unpack(self, x: Array) -> tuple[Array, Array]:
        n3 = 3 * len(self.poses)
        return x[:n3].reshape(-1, 3), x[n3:].reshape(-1, 2)

    def linearize(self, x: Array, jacobian: bool = True) -> tuple[Array, sp.csr_matrix | None]:
        """Whitened residual vector r and sparse Jacobian J at state ``x``."""
        P, L = self._unpack(x)
        n3 = 3 * len(P)
        res: list[Array] = []
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[Array] = []
        r0 = 0

        def add_block(jac: Array, col_start: np.ndarray, width: int, row0: int, m: int) -> None:
            # jac: (k, m, width) dense blocks; col_start: (k,)
            k = jac.shape[0]
            rr = row0 + m * np.arange(k)[:, None, None] + np.arange(m)[None, :, None]
            cc = col_start[:, None, None] + np.arange(width)[None, None, :]
            rows.append(np.broadcast_to(rr, jac.shape).ravel())
            cols.append(np.broadcast_to(cc, jac.shape).ravel())
            vals.append(jac.ravel())

        # ---- prior
        if self.prior is not None:
            e = P[0] - self.prior
            e[2] = wrap_angle(float(e[2]))
            res.append(self.prior_w @ e)
            if jacobian:
                add_block(self.prior_w[None], np.array([0]), 3, r0, 3)
            r0 += 3

        # ---- between factors
        if self.b_i:
            bi, bj = np.asarray(self.b_i), np.asarray(self.b_j)
            Z, W = np.asarray(self.b_z), np.asarray(self.b_w)
            k = len(bi)
            xi, xj = P[bi], P[bj]
            ci, si = np.cos(xi[:, 2]), np.sin(xi[:, 2])
            cz, sz = np.cos(Z[:, 2]), np.sin(Z[:, 2])
            dx, dy = xj[:, 0] - xi[:, 0], xj[:, 1] - xi[:, 1]
            # translation of Xi^-1 Xj
            tx, ty = ci * dx + si * dy, -si * dx + ci * dy
            ex, ey = tx - Z[:, 0], ty - Z[:, 1]
            e = np.c_[cz * ex + sz * ey, -sz * ex + cz * ey, wrap_angle(xj[:, 2] - xi[:, 2] - Z[:, 2])]
            res.append(np.einsum("kab,kb->ka", W, e).ravel())
            if jacobian:
                RzT = np.zeros((k, 2, 2))
                RzT[:, 0, 0], RzT[:, 0, 1], RzT[:, 1, 0], RzT[:, 1, 1] = cz, sz, -sz, cz
                RiT = np.zeros((k, 2, 2))
                RiT[:, 0, 0], RiT[:, 0, 1], RiT[:, 1, 0], RiT[:, 1, 1] = ci, si, -si, ci
                dRiT = np.c_[-si * dx + ci * dy, -ci * dx - si * dy]  # d(RiᵀΔt)/dθi
                A = np.zeros((k, 3, 3))  # d e / d xi
                B = np.zeros((k, 3, 3))  # d e / d xj
                A[:, :2, :2] = -RzT @ RiT
                A[:, :2, 2] = np.einsum("kab,kb->ka", RzT, dRiT)
                A[:, 2, 2] = -1.0
                B[:, :2, :2] = RzT @ RiT
                B[:, 2, 2] = 1.0
                add_block(W @ A, 3 * bi, 3, r0, 3)
                add_block(W @ B, 3 * bj, 3, r0, 3)
            r0 += 3 * k

        # ---- range-bearing factors
        if self.rb_i:
            pi_, li = np.asarray(self.rb_i), np.asarray(self.rb_l)
            Z, W = np.asarray(self.rb_z), np.asarray(self.rb_w)
            k = len(pi_)
            xp, lm = P[pi_], L[li]
            dx, dy = lm[:, 0] - xp[:, 0], lm[:, 1] - xp[:, 1]
            q = dx * dx + dy * dy
            r = np.sqrt(q)
            e = np.c_[r - Z[:, 0], wrap_angle(np.arctan2(dy, dx) - xp[:, 2] - Z[:, 1])]
            res.append(np.einsum("kab,kb->ka", W, e).ravel())
            if jacobian:
                Hp = np.zeros((k, 2, 3))
                Hp[:, 0, 0], Hp[:, 0, 1] = -dx / r, -dy / r
                Hp[:, 1, 0], Hp[:, 1, 1], Hp[:, 1, 2] = dy / q, -dx / q, -1.0
                Hl = np.zeros((k, 2, 2))
                Hl[:, 0, 0], Hl[:, 0, 1] = dx / r, dy / r
                Hl[:, 1, 0], Hl[:, 1, 1] = -dy / q, dx / q
                add_block(W @ Hp, 3 * pi_, 3, r0, 2)
                add_block(W @ Hl, n3 + 2 * li, 2, r0, 2)
            r0 += 2 * k

        rvec = np.concatenate(res) if res else np.zeros(0)
        if not jacobian:
            return rvec, None
        J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r0, len(x)))
        return rvec, J

    def cost(self, x: Array | None = None) -> float:
        r, _ = self.linearize(self._pack() if x is None else x, jacobian=False)
        return 0.5 * float(r @ r)

    # -------------------------------------------------------------- solving
    def optimize(
        self,
        method: str = "lm",
        max_iter: int = 50,
        tol: float = 1e-6,
        lam0: float = 1e-4,
        verbose: bool = False,
    ) -> OptResult:
        """Minimise ½‖r(x)‖² with Gauss-Newton (``"gn"``) or Levenberg-Marquardt (``"lm"``)."""
        t0 = time.perf_counter()
        x = self._pack()
        r, J = self.linearize(x)
        c = 0.5 * float(r @ r)
        history = [c]
        lam = lam0
        it = 0
        for it in range(1, max_iter + 1):
            assert J is not None
            H = (J.T @ J).tocsc()
            g = J.T @ r
            accepted = False
            while True:
                if method == "lm":
                    A = H + sp.diags(lam * np.maximum(H.diagonal(), 1e-9))
                else:
                    A = H
                dx = spla.spsolve(A.tocsc(), -g)
                x_new = self._retract(x, dx)
                r_new, _ = self.linearize(x_new, jacobian=False)
                c_new = 0.5 * float(r_new @ r_new)
                if method == "gn" or c_new < c:
                    accepted = True
                    lam = max(lam / 10, 1e-12)
                    break
                lam *= 10
                if lam > 1e10:
                    break
            if not accepted:
                break
            rel = (c - c_new) / max(c, 1e-12)
            x, c = x_new, c_new
            history.append(c)
            if verbose:
                print(f"iter {it:3d} cost {c:.6g} |dx| {np.linalg.norm(dx):.3g} lambda {lam:.1e}")
            r, J = self.linearize(x)
            if np.linalg.norm(dx) < tol or abs(rel) < tol:
                break
        self.poses, self.landmarks = self._unpack(x)
        self.poses = self.poses.copy()
        self.landmarks = self.landmarks.copy()
        return OptResult(iterations=it, cost_history=history, seconds=time.perf_counter() - t0)

    def _retract(self, x: Array, dx: Array) -> Array:
        x_new = x + dx
        n3 = 3 * len(self.poses)
        x_new[2:n3:3] = wrap_angle(x_new[2:n3:3])
        return x_new

    def marginals(self, poses: list[int] | None = None, landmarks: list[int] | None = None) -> dict[str, Array]:
        """Marginal covariances (blocks of H⁻¹) for selected variables via one sparse LU."""
        x = self._pack()
        _, J = self.linearize(x)
        assert J is not None
        lu = spla.splu((J.T @ J).tocsc())
        n3 = 3 * len(self.poses)
        out: dict[str, Array] = {}
        if poses:
            cols = np.concatenate([3 * np.asarray(poses)[:, None] + np.arange(3)]).ravel()
            E = np.zeros((len(x), len(cols)))
            E[cols, np.arange(len(cols))] = 1.0
            X = lu.solve(E)
            out["poses"] = np.array([X[cols[3 * k : 3 * k + 3], 3 * k : 3 * k + 3] for k in range(len(poses))])
        if landmarks:
            cols = (n3 + 2 * np.asarray(landmarks)[:, None] + np.arange(2)).ravel()
            E = np.zeros((len(x), len(cols)))
            E[cols, np.arange(len(cols))] = 1.0
            X = lu.solve(E)
            out["landmarks"] = np.array([X[cols[2 * k : 2 * k + 2], 2 * k : 2 * k + 2] for k in range(len(landmarks))])
        return out


@dataclass
class OptResult:
    iterations: int
    cost_history: list[float]
    seconds: float


@dataclass
class GraphResult:
    poses: Array
    landmarks: Array
    landmark_ids: list[int]
    graph: FactorGraph
    opt: OptResult


def build_graph(
    data: SimData,
    init_poses: Array,
    upto: int | None = None,
    use_landmarks: bool = True,
    use_loop_closures: bool = False,
    init_landmarks: dict[int, Array] | None = None,
) -> tuple[FactorGraph, list[int]]:
    """Build the factor graph for steps 0..upto from simulator data (known data association).

    Landmarks are initialised from their first observation through ``init_poses`` unless an
    estimate is passed in ``init_landmarks`` (warm start).
    """
    cfg = data.config
    T = data.n_steps if upto is None else upto
    g = FactorGraph(poses=np.array(init_poses[: T + 1], dtype=float))
    g.prior = data.true_poses[0].copy()
    for k in range(T):
        g.add_between(k, k + 1, data.odometry[k], cov=cfg.odom_cov)
    if use_loop_closures:
        for i, j, z in data.loop_closures:
            if j <= T:
                g.add_between(i, j, z, cov=cfg.lc_cov)
    lm_ids: list[int] = []
    if use_landmarks:
        index: dict[int, int] = {}
        init: list[Array] = []
        for k in range(T + 1):
            scan = data.scans[k]
            for lid, z in zip(scan.ids, scan.z):
                lid = int(lid)
                if lid not in index:
                    index[lid] = len(lm_ids)
                    lm_ids.append(lid)
                    if init_landmarks is not None and lid in init_landmarks:
                        init.append(init_landmarks[lid])
                    else:
                        init.append(inverse_range_bearing(g.poses[k], z)[0])
                g.add_range_bearing(k, index[lid], z, cfg.meas_cov)
        g.landmarks = np.array(init).reshape(-1, 2)
    return g, lm_ids


def run_graph_slam(
    data: SimData,
    init_poses: Array,
    use_landmarks: bool = True,
    use_loop_closures: bool = False,
    method: str = "lm",
) -> GraphResult:
    g, ids = build_graph(data, init_poses, use_landmarks=use_landmarks, use_loop_closures=use_loop_closures)
    opt = g.optimize(method=method)
    return GraphResult(g.poses, g.landmarks, ids, g, opt)
