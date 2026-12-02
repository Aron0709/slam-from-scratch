"""Simulated 2D world: landmarks, a looping route, noisy odometry and a range-bearing sensor."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Array, between, compose, wrap_angle


@dataclass(frozen=True)
class SimConfig:
    """All knobs of the simulator. Units: metres, radians, one step = one odometry reading."""

    n_landmarks: int = 60
    route_width: float = 36.0
    route_height: float = 22.0
    corner_radius: float = 5.0
    laps: float = 1.35
    step_length: float = 0.5
    max_turn: float = 0.25
    # odometry noise (std dev per step, robot frame: forward, lateral, heading)
    odom_sigma: tuple[float, float, float] = (0.05, 0.02, np.deg2rad(0.8))
    # sensor
    range_sigma: float = 0.15
    bearing_sigma: float = np.deg2rad(2.0)
    max_range: float = 10.0
    fov: float = np.deg2rad(140.0)
    # landmark placement: lateral offset from the route
    lm_offset: tuple[float, float] = (1.5, 6.0)
    # simulated scan-matching loop closures (used by the pure pose-graph variant)
    lc_radius: float = 2.0
    lc_min_gap: int = 80
    lc_every: int = 2
    lc_sigma: tuple[float, float, float] = (0.05, 0.05, np.deg2rad(1.0))

    @property
    def odom_cov(self) -> Array:
        return np.diag(np.square(self.odom_sigma))

    @property
    def meas_cov(self) -> Array:
        return np.diag([self.range_sigma**2, self.bearing_sigma**2])

    @property
    def lc_cov(self) -> Array:
        return np.diag(np.square(self.lc_sigma))


@dataclass
class Scan:
    """Measurements taken at one pose: landmark ids (ground truth) and (range, bearing) rows."""

    ids: np.ndarray
    z: Array

    def __len__(self) -> int:
        return len(self.ids)


@dataclass
class SimData:
    config: SimConfig
    landmarks: Array  # (N, 2)
    true_poses: Array  # (T+1, 3)
    odometry: Array  # (T, 3) noisy relative motion between consecutive poses
    scans: list[Scan]  # length T+1, scan k taken at pose k
    loop_closures: list[tuple[int, int, Array]] = field(default_factory=list)

    @property
    def n_steps(self) -> int:
        return len(self.odometry)


def route_waypoints(cfg: SimConfig, n: int = 400) -> Array:
    """Densely sampled rounded rectangle (counter-clockwise), starting mid bottom edge."""
    w, h, r = cfg.route_width, cfg.route_height, cfg.corner_radius
    pts: list[Array] = []
    corners = [(w - r, r, -np.pi / 2), (w - r, h - r, 0.0), (r, h - r, np.pi / 2), (r, r, np.pi)]
    for cx, cy, a0 in corners:
        a = np.linspace(a0, a0 + np.pi / 2, 12)
        pts.append(np.c_[cx + r * np.cos(a), cy + r * np.sin(a)])
    poly = np.vstack(pts)
    poly = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], n, endpoint=False)
    path = np.c_[np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])]
    # start in the middle of the bottom edge
    start = int(np.argmin(np.abs(path[:, 0] - w / 2) + np.abs(path[:, 1])))
    return np.roll(path, -start, axis=0) - np.array([w / 2, h / 2])


def place_landmarks(cfg: SimConfig, rng: np.random.Generator, path: Array) -> Array:
    """Scatter landmarks on both sides of the route at a random lateral offset."""
    idx = rng.integers(0, len(path), cfg.n_landmarks)
    tang = np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    normal = np.c_[-tang[:, 1], tang[:, 0]]
    side = rng.choice([-1.0, 1.0], cfg.n_landmarks)
    off = rng.uniform(*cfg.lm_offset, cfg.n_landmarks) * side
    jitter = rng.normal(0, 0.5, (cfg.n_landmarks, 2))
    return np.asarray(path[idx] + normal[idx] * off[:, None] + jitter, dtype=float)


def observe(cfg: SimConfig, pose: Array, landmarks: Array, rng: np.random.Generator | None) -> Scan:
    """Range-bearing scan with limited range and field of view; noisy if ``rng`` is given."""
    d = landmarks - pose[:2]
    rng_ = np.hypot(d[:, 0], d[:, 1])
    brg = wrap_angle(np.arctan2(d[:, 1], d[:, 0]) - pose[2])
    vis = (rng_ < cfg.max_range) & (np.abs(brg) < cfg.fov / 2)
    ids = np.flatnonzero(vis)
    z = np.c_[rng_[ids], brg[ids]]
    if rng is not None:
        z = z + rng.normal(0, 1, z.shape) * np.array([cfg.range_sigma, cfg.bearing_sigma])
        z[:, 1] = wrap_angle(z[:, 1])
    return Scan(ids=ids, z=z)


def simulate(cfg: SimConfig = SimConfig(), seed: int = 0) -> SimData:
    """Drive the route with a pure-pursuit controller and record noisy sensor data."""
    rng = np.random.default_rng(seed)
    path = route_waypoints(cfg)
    landmarks = place_landmarks(cfg, rng, path)
    perimeter = float(np.sum(np.linalg.norm(np.diff(np.vstack([path, path[:1]]), axis=0), axis=1)))
    n_steps = int(cfg.laps * perimeter / cfg.step_length)

    heading0 = float(np.arctan2(*(path[1] - path[0])[::-1]))
    poses = [np.array([path[0, 0], path[0, 1], heading0])]
    odo = []
    target = 0
    lookahead = 2.0
    for _ in range(n_steps):
        p = poses[-1]
        # advance target waypoint until it is `lookahead` metres away
        while np.linalg.norm(path[target % len(path)] - p[:2]) < lookahead:
            target += 1
        tx, ty = path[target % len(path)]
        err = wrap_angle(float(np.arctan2(ty - p[1], tx - p[0]) - p[2]))
        u_true = np.array([cfg.step_length, 0.0, float(np.clip(err, -cfg.max_turn, cfg.max_turn))])
        poses.append(compose(p, u_true))
        u_meas = u_true + rng.normal(0, 1, 3) * np.asarray(cfg.odom_sigma)
        odo.append(u_meas)
    true_poses = np.array(poses)
    scans = [observe(cfg, p, landmarks, rng) for p in true_poses]

    # simulated scan-matcher: relative pose to the closest old pose when revisiting a place
    lcs: list[tuple[int, int, Array]] = []
    for j in range(cfg.lc_min_gap, len(true_poses), cfg.lc_every):
        old = true_poses[: j - cfg.lc_min_gap + 1]
        dist = np.linalg.norm(old[:, :2] - true_poses[j, :2], axis=1)
        dth = np.abs(wrap_angle(old[:, 2] - true_poses[j, 2]))
        ok = (dist < cfg.lc_radius) & (dth < np.pi / 4)
        if ok.any():
            i = int(np.argmin(np.where(ok, dist, np.inf)))
            z = between(true_poses[i], true_poses[j]) + rng.normal(0, 1, 3) * np.asarray(cfg.lc_sigma)
            lcs.append((i, j, z))
    return SimData(cfg, landmarks, true_poses, np.array(odo), scans, lcs)
