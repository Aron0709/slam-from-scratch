"""Perceptual-aliasing world: a "ladder" building of identical parallel corridors.

Every corridor has the same length, width and the same repeating wall features, so a place scan
in corridor *a* is indistinguishable from the same place in corridor *b*. A scan matcher that
trusts appearance therefore reports *false* loop closures between them. The false relative pose
is exactly what the matcher would return: it aligns the scan at pose j as if pose j were in
pose i's corridor, i.e. ``z = (Xi)⁻¹ ⊕ A(Xj)`` with ``A`` the translation that maps one
corridor onto the other.

The robot drives a serpentine through all corridors, returns along the side connector and
repeats, so genuine loop closures appear on the second lap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Array, between, compose, wrap_angle
from .graph_slam import FactorGraph
from .robust import robust_optimize


@dataclass(frozen=True)
class AliasConfig:
    n_corridors: int = 4
    length: float = 40.0  # corridor length (x)
    spacing: float = 8.0  # distance between corridor centre lines (y)
    width: float = 2.4
    laps: float = 2.0
    corner_radius: float = 2.5
    step_length: float = 1.0
    max_turn: float = 0.45
    odom_sigma: tuple[float, float, float] = (0.03, 0.02, float(np.deg2rad(0.3)))
    # loop-closure (scan-matcher) model
    lc_radius: float = 1.5
    lc_min_gap: int = 40
    lc_every: int = 2
    lc_sigma: tuple[float, float, float] = (0.05, 0.05, float(np.deg2rad(1.0)))
    feature_every: float = 5.0  # pillars/door niches repeat every ... m in every corridor

    @property
    def odom_cov(self) -> Array:
        return np.diag(np.square(self.odom_sigma))

    @property
    def lc_cov(self) -> Array:
        return np.diag(np.square(self.lc_sigma))

    def corridor_y(self, c: int) -> float:
        return c * self.spacing


@dataclass
class AliasData:
    config: AliasConfig
    true_poses: Array
    odometry: Array
    corridor: np.ndarray  # corridor index per pose (-1 in connectors)
    inliers: list[tuple[int, int, Array]]
    outliers: list[tuple[int, int, Array]] = field(default_factory=list)

    @property
    def loop_closures(self) -> list[tuple[int, int, Array]]:
        return self.inliers + self.outliers

    @property
    def is_outlier(self) -> np.ndarray:
        return np.r_[np.zeros(len(self.inliers), bool), np.ones(len(self.outliers), bool)]


def route(cfg: AliasConfig) -> Array:
    """Closed serpentine through all corridors, returning along the x = 0 connector."""
    L, n = cfg.length, cfg.n_corridors
    pts: list[tuple[float, float]] = [(0.0, 0.0)]
    for c in range(n):
        y = cfg.corridor_y(c)
        x_end = L if c % 2 == 0 else 0.0
        pts.append((x_end, y))
        if c < n - 1:
            pts.append((x_end, cfg.corridor_y(c + 1)))
    if pts[-1][0] != 0.0:  # odd number of corridors ends at x = L: come back along the last one
        pts.append((0.0, pts[-1][1]))
    pts.append((0.0, 0.0))
    poly = np.array(pts, dtype=np.float64)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.arange(0.0, s[-1], 0.25)
    return np.c_[np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])]


def wall_segments(cfg: AliasConfig) -> Array:
    """Walls of the ladder building as (K, 4) segments [x0, y0, x1, y1]."""
    L, w, n = cfg.length, cfg.width, cfg.n_corridors
    h = w / 2
    ytop = cfg.corridor_y(n - 1)
    segs: list[list[float]] = [
        [-h, -h, -h, ytop + h],  # outer connector walls
        [L + h, -h, L + h, ytop + h],
        [-h, -h, L + h, -h],  # bottom / top
        [-h, ytop + h, L + h, ytop + h],
    ]
    for c in range(n):
        y = cfg.corridor_y(c)
        if c > 0:
            segs.append([h, y - h, L - h, y - h])
        if c < n - 1:
            segs.append([h, y + h, L - h, y + h])
            # inner connector walls between corridors
            segs.append([h, y + h, h, cfg.corridor_y(c + 1) - h])
            segs.append([L - h, y + h, L - h, cfg.corridor_y(c + 1) - h])
    # identical repeating niches (short wall stubs) in every corridor -> perceptual aliasing
    xs = np.arange(cfg.feature_every, L - 1.0, cfg.feature_every)
    for c in range(n):
        y = cfg.corridor_y(c)
        for x in xs:
            segs.append([x, y + h, x, y + h - 0.35])
            segs.append([x + 1.2, y - h, x + 1.2, y - h + 0.35])
    return np.array(segs, dtype=np.float64)


def _drive(path: Array, n_steps: int, step: float, max_turn: float) -> list[Array]:
    heading0 = float(np.arctan2(path[1, 1] - path[0, 1], path[1, 0] - path[0, 0]))
    poses = [np.array([path[0, 0], path[0, 1], heading0])]
    target, lookahead = 0, max(2.0, 2.0 * step)
    for _ in range(n_steps):
        p = poses[-1]
        while np.linalg.norm(path[target % len(path)] - p[:2]) < lookahead:
            target += 1
        tx, ty = path[target % len(path)]
        err = wrap_angle(float(np.arctan2(ty - p[1], tx - p[0]) - p[2]))
        poses.append(compose(p, np.array([step, 0.0, float(np.clip(err, -max_turn, max_turn))])))
    return poses


def corridor_of(cfg: AliasConfig, pose: Array) -> int:
    """Index of the corridor the pose lies in (straight, feature-rich section only), else -1."""
    margin = 3.0
    if not (margin < pose[0] < cfg.length - margin):
        return -1
    c = int(round(pose[1] / cfg.spacing))
    if 0 <= c < cfg.n_corridors and abs(pose[1] - cfg.corridor_y(c)) < cfg.width / 2:
        return c
    return -1


def simulate_aliasing(cfg: AliasConfig = AliasConfig(), seed: int = 0, outlier_ratio: float = 0.0) -> AliasData:
    """Drive the building, record odometry, true loop closures and aliased (false) ones.

    ``outlier_ratio`` is the fraction of *all* loop closures that are false.
    """
    rng = np.random.default_rng(seed)
    path = route(cfg)
    perim = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    n_steps = int(cfg.laps * perim / cfg.step_length)
    true_poses = np.array(_drive(path, n_steps, cfg.step_length, cfg.max_turn))
    rel = np.array([between(true_poses[k], true_poses[k + 1]) for k in range(n_steps)])
    odo = rel + rng.normal(0, 1, rel.shape) * np.asarray(cfg.odom_sigma)
    corridor = np.array([corridor_of(cfg, p) for p in true_poses])
    sig = np.asarray(cfg.lc_sigma)

    inliers: list[tuple[int, int, Array]] = []
    for j in range(cfg.lc_min_gap, len(true_poses), cfg.lc_every):
        old = true_poses[: j - cfg.lc_min_gap + 1]
        dist = np.linalg.norm(old[:, :2] - true_poses[j, :2], axis=1)
        dth = np.abs(wrap_angle(old[:, 2] - true_poses[j, 2]))
        ok = (dist < cfg.lc_radius) & (dth < np.pi / 4)
        if ok.any():
            i = int(np.argmin(np.where(ok, dist, np.inf)))
            inliers.append((i, j, between(true_poses[i], true_poses[j]) + rng.normal(0, 1, 3) * sig))

    outliers: list[tuple[int, int, Array]] = []
    if outlier_ratio > 0:
        n_out = int(round(outlier_ratio / (1.0 - outlier_ratio) * len(inliers)))
        cand_j = np.flatnonzero(corridor >= 0)
        tries = 0
        while len(outliers) < n_out and tries < 100 * max(n_out, 1):
            tries += 1
            j = int(rng.choice(cand_j))
            cj = corridor[j]
            # look-alike places: other corridor, same x (± 1 m), same travel direction
            dx = np.abs(true_poses[:, 0] - true_poses[j, 0])
            dth = np.abs(wrap_angle(true_poses[:, 2] - true_poses[j, 2]))
            ok = (corridor >= 0) & (corridor != cj) & (dx < 1.0) & (dth < np.pi / 4)
            ok &= np.abs(np.arange(len(true_poses)) - j) > cfg.lc_min_gap
            if not ok.any():
                continue
            i = int(rng.choice(np.flatnonzero(ok)))
            a, b = min(i, j), max(i, j)
            # the matcher believes pose b sits in pose a's corridor
            shift = cfg.corridor_y(corridor[a]) - cfg.corridor_y(corridor[b])
            fake_b = true_poses[b] + np.array([0.0, shift, 0.0])
            outliers.append((a, b, between(true_poses[a], fake_b) + rng.normal(0, 1, 3) * sig))
    return AliasData(cfg, true_poses, odo, corridor, inliers, outliers)


def dead_reckon(start: Array, odometry: Array) -> Array:
    poses = [np.asarray(start, dtype=np.float64)]
    for u in odometry:
        poses.append(compose(poses[-1], u))
    return np.array(poses)


def build_pose_graph(data: AliasData) -> tuple[FactorGraph, list[int]]:
    """Odometry chain + all loop closures; returns the graph and the loop-closure factor indices."""
    cfg = data.config
    g = FactorGraph(poses=dead_reckon(data.true_poses[0], data.odometry))
    g.prior = data.true_poses[0].copy()
    for k, u in enumerate(data.odometry):
        g.add_between(k, k + 1, u, cov=cfg.odom_cov)
    lc_idx = [g.add_between(i, j, z, cov=cfg.lc_cov) for i, j, z in data.loop_closures]
    return g, lc_idx


# benchmark variants: name -> (robust method, warm start)
VARIANTS: dict[str, tuple[str, str]] = {
    "LM (plain least squares)": ("lm", "ls"),
    "Huber": ("huber", "ls"),
    "DCS": ("dcs", "ls"),
    "GNC-GM": ("gnc-gm", "ls"),
    "GNC-TLS (LS start)": ("gnc-tls", "ls"),
    "GNC-TLS (odometry start)": ("gnc-tls", "odometry"),
    "SC (LS start)": ("sc", "ls"),
    "SC (odometry start)": ("sc", "odometry"),
    "SC (incremental)": ("sc", "incremental"),
    "AEROS (LS start)": ("aeros", "ls"),
    "AEROS (odometry start)": ("aeros", "odometry"),
}


def solve_aliasing(
    data: AliasData, method: str = "gnc-tls", warm_start: str = "odometry", poses_upto: int | None = None
) -> tuple[Array, Array]:
    """Run one back end on the aliasing data; returns (poses, final loop-closure weights).

    ``poses_upto`` solves the prefix 0..poses_upto only (incremental view used by the GIF).
    """
    if poses_upto is not None:
        data = AliasData(
            data.config,
            data.true_poses[: poses_upto + 1],
            data.odometry[:poses_upto],
            data.corridor[: poses_upto + 1],
            [c for c in data.inliers if c[1] <= poses_upto],
            [c for c in data.outliers if c[1] <= poses_upto],
        )
    g, lc_idx = build_pose_graph(data)
    res = robust_optimize(g, lc_idx, method=method, warm_start=warm_start)
    return res.poses, res.weights
