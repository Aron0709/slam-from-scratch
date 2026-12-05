"""Degenerate featureless tunnel: lidar odometry with and without degeneracy handling.

World: a feature-rich start hall, a long straight tunnel with smooth parallel walls, and an
end hall. Inside the tunnel every lidar return lies on one of two parallel lines, so scan
matching constrains lateral offset and heading but not the motion *along* the tunnel.

Three estimators share the same data:

* ``wheel``  – wheel odometry only (dead reckoning).
* ``naive``  – pose graph with wheel odometry + full-rank ICP factors (fixed covariance), ICP
  solved in all three directions.
* ``aware``  – degeneracy-aware: ICP with solution remapping, and the ICP factor's information is
  projected onto the well-constrained eigen-directions only, so wheel odometry alone decides the
  motion along the degenerate axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import Array, between, compose
from .graph_slam import FactorGraph
from .lidar import ICPResult, degenerate_translation_axes, icp_point_to_line, raycast, scan_points


@dataclass(frozen=True)
class TunnelConfig:
    hall_size: float = 12.0
    tunnel_length: float = 80.0
    tunnel_width: float = 3.0
    step_length: float = 0.5
    weave: float = 0.25  # lateral sinusoid amplitude of the driven path [m]
    odom_sigma: tuple[float, float, float] = (0.02, 0.01, float(np.deg2rad(0.3)))
    n_beams: int = 360
    max_range: float = 12.0
    range_sigma: float = 0.02
    icp_sigma: tuple[float, float, float] = (0.01, 0.01, float(np.deg2rad(0.1)))
    # λ_min(JᵀJ) is ~130 in the halls and ~1.5-3.5 inside the tunnel (see results/tunnel.md)
    degeneracy_threshold: float = 10.0
    # how the degenerate direction is handled (see ``lidar.icp_point_to_line``): "translation" keeps
    # only the pure axial translation at the odometry guess (round 2); "eigen" remaps along the
    # mixed-unit eigenvector of JᵀJ (round 1), which biases the heading and hence the lateral error
    remap: str = "translation"

    @property
    def odom_cov(self) -> Array:
        return np.diag(np.square(self.odom_sigma))

    @property
    def angles(self) -> Array:
        return np.linspace(-np.pi, np.pi, self.n_beams, endpoint=False)


def tunnel_segments(cfg: TunnelConfig = TunnelConfig()) -> Array:
    """Walls (K, 4): start hall [-H, 0], tunnel [0, L], end hall [L, L + H], with pillars."""
    H, L, w = cfg.hall_size, cfg.tunnel_length, cfg.tunnel_width / 2
    segs: list[list[float]] = []

    def box(cx: float, cy: float, sx: float, sy: float) -> None:
        x0, x1, y0, y1 = cx - sx, cx + sx, cy - sy, cy + sy
        segs.extend([[x0, y0, x1, y0], [x1, y0, x1, y1], [x1, y1, x0, y1], [x0, y1, x0, y0]])

    for x0, sign in ((0.0, -1.0), (L, 1.0)):
        xf = x0 + sign * H  # far wall
        segs += [
            [x0, w, x0, H / 2],
            [x0, -w, x0, -H / 2],
            [x0, H / 2, xf, H / 2],
            [x0, -H / 2, xf, -H / 2],
            [xf, -H / 2, xf, H / 2],
        ]
        for dx, dy in ((0.3, 2.5), (0.55, -3.0), (0.8, 1.2)):
            box(x0 + sign * dx * H, dy, 0.4, 0.4)
    segs += [[0.0, w, L, w], [0.0, -w, L, -w]]
    return np.array(segs, dtype=np.float64)


@dataclass
class TunnelData:
    config: TunnelConfig
    segments: Array
    true_poses: Array
    odometry: Array
    scans: list[Array]  # sensor-frame points per pose


def simulate_tunnel(cfg: TunnelConfig = TunnelConfig(), seed: int = 0) -> TunnelData:
    rng = np.random.default_rng(seed)
    segs = tunnel_segments(cfg)
    x = np.arange(-0.7 * cfg.hall_size, cfg.tunnel_length + 0.7 * cfg.hall_size, cfg.step_length)
    y = cfg.weave * np.sin(2 * np.pi * x / 15.0)
    th = np.arctan2(np.gradient(y), np.gradient(x))
    true_poses = np.c_[x, y, th]
    rel = np.array([between(true_poses[k], true_poses[k + 1]) for k in range(len(x) - 1)])
    odo = rel + rng.normal(0, 1, rel.shape) * np.asarray(cfg.odom_sigma)
    scans = []
    for p in true_poses:
        r = raycast(segs, p, cfg.angles, cfg.max_range)
        r = r + rng.normal(0, cfg.range_sigma, r.shape)
        scans.append(scan_points(r, cfg.angles))
    return TunnelData(cfg, segs, true_poses, odo, scans)


def dead_reckon(start: Array, odometry: Array) -> Array:
    poses = [np.asarray(start, dtype=np.float64)]
    for u in odometry:
        poses.append(compose(poses[-1], u))
    return np.array(poses)


@dataclass
class TunnelResult:
    poses: Array
    icp: list[ICPResult] = field(default_factory=list)
    graph: FactorGraph | None = None

    def position_cov(self, k: int) -> Array:
        """2x2 marginal position covariance of pose ``k`` (from the pose graph's JᵀJ)."""
        if self.graph is None:
            raise ValueError("no graph for this estimator")
        return np.asarray(self.graph.marginals(poses=[k])["poses"][0][:2, :2], dtype=np.float64)

    @property
    def min_eigvals(self) -> Array:
        return np.array([r.eigvals[0] for r in self.icp])

    @property
    def degenerate_steps(self) -> np.ndarray:
        return np.array([bool(r.degenerate.any()) for r in self.icp])


def run_tunnel(data: TunnelData, mode: str = "aware", remap: str | None = None) -> TunnelResult:
    """Estimate the trajectory with ``mode`` in {"wheel", "naive", "aware"}.

    ``remap`` overrides ``data.config.remap`` ("translation" = round-2 fix, "eigen" = round 1).
    """
    cfg = data.config if remap is None else replace(data.config, remap=remap)
    dr = dead_reckon(data.true_poses[0], data.odometry)
    if mode == "wheel":
        return TunnelResult(dr)
    if mode not in ("naive", "aware"):
        raise ValueError(mode)
    thr = cfg.degeneracy_threshold if mode == "aware" else None
    g = FactorGraph(poses=dr.copy())
    g.prior = data.true_poses[0].copy()
    W_icp = np.diag(1.0 / np.asarray(cfg.icp_sigma))
    icps: list[ICPResult] = []
    for k, u in enumerate(data.odometry):
        g.add_between(k, k + 1, u, cov=cfg.odom_cov)
        res = icp_point_to_line(data.scans[k], data.scans[k + 1], init=u, degeneracy_threshold=thr, remap=cfg.remap)
        icps.append(res)
        if mode == "aware" and res.degenerate.any():
            P = icp_information_projector(res, cfg.remap)  # frame of scan k
            # the factor error is expressed in the measurement frame; rotate it back to scan k's frame
            c, s = np.cos(res.delta[2]), np.sin(res.delta[2])
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            g.add_between(k, k + 1, res.delta, sqrt_info=W_icp @ P @ Rz)
        else:
            g.add_between(k, k + 1, res.delta, sqrt_info=W_icp)
    g.optimize(method="lm", max_iter=30)
    return TunnelResult(g.poses, icps, g)


def icp_information_projector(res: ICPResult, remap: str = "translation") -> Array:
    """3×3 projector P (frame of the reference scan) that removes the degenerate direction(s).

    ``"translation"`` removes the pure axial translation only (θ row/column untouched), so the
    factor keeps its full heading and lateral information. ``"eigen"`` (round 1) projects onto the
    well-constrained eigenvectors of the mixed-unit JᵀJ, which couples heading and axial motion.
    """
    if remap == "eigen":
        V = res.eigvecs[:, ~res.degenerate]
        return np.asarray(V @ V.T, dtype=np.float64)
    D = degenerate_translation_axes(res.eigvecs[:, res.degenerate])
    return np.asarray(np.eye(3) - D @ D.T, dtype=np.float64)


def tunnel_mask(data: TunnelData) -> np.ndarray:
    """Poses inside the tunnel section."""
    x = data.true_poses[:, 0]
    return np.asarray((x > 0.0) & (x < data.config.tunnel_length))
