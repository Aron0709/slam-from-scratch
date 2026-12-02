"""EKF-SLAM with a joint state [robot pose, landmark_1, ..., landmark_n].

Supports known data association (landmark IDs given by the simulator) and unknown data
association via individual-compatibility nearest neighbour with a Mahalanobis gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from .geometry import (
    Array,
    compose,
    compose_jacobians,
    inverse_range_bearing,
    range_bearing,
    range_bearing_jacobians,
    wrap_angle,
)
from .simulation import SimData


def dead_reckoning(start: Array, odometry: Array) -> Array:
    """Integrate odometry without any correction. Returns (T+1, 3) poses."""
    poses = [np.asarray(start, dtype=float)]
    for u in odometry:
        poses.append(compose(poses[-1], u))
    return np.array(poses)


@dataclass
class AssociationStats:
    associated: int = 0
    correct: int = 0
    new_landmarks: int = 0
    rejected: int = 0  # ambiguous: between association gate and new-landmark gate

    @property
    def accuracy(self) -> float:
        return self.correct / self.associated if self.associated else float("nan")


@dataclass
class EKFSLAM:
    """Extended Kalman filter SLAM.

    Parameters
    ----------
    Q, R : odometry noise (3x3, robot frame) and measurement noise (2x2, range/bearing).
    association : ``"known"`` (simulator IDs), ``"nn"`` (Mahalanobis-gated nearest neighbour,
        one measurement at a time) or ``"jcbb"`` (joint compatibility branch and bound,
        Neira & Tardós 2001, over the whole scan).
    gate_prob : chi-square probability for accepting an association (2 DoF).
    new_prob : chi-square probability above which an unmatched measurement spawns a landmark.
    reject_ambiguous : skip a measurement if a second landmark also falls inside the gate.
    """

    Q: Array
    R: Array
    start: Array
    association: str = "known"
    gate_prob: float = 0.99
    new_prob: float = 0.9999
    reject_ambiguous: bool = True
    capacity: int = 64
    mu: Array = field(init=False)
    P: Array = field(init=False)
    n: int = field(init=False, default=0)
    slot_of_id: dict[int, int] = field(init=False, default_factory=dict)
    id_of_slot: list[int] = field(init=False, default_factory=list)
    stats: AssociationStats = field(init=False, default_factory=AssociationStats)

    def __post_init__(self) -> None:
        dim = 3 + 2 * self.capacity
        self.mu = np.zeros(dim)
        self.mu[:3] = self.start
        self.P = np.zeros((dim, dim))
        self._gate = float(chi2.ppf(self.gate_prob, 2))
        self._gate_new = float(chi2.ppf(self.new_prob, 2))

    # ------------------------------------------------------------------ helpers
    @property
    def dim(self) -> int:
        return 3 + 2 * self.n

    @property
    def pose(self) -> Array:
        return self.mu[:3].copy()

    @property
    def pose_cov(self) -> Array:
        return self.P[:3, :3].copy()

    def landmarks(self) -> Array:
        return self.mu[3 : self.dim].reshape(-1, 2).copy()

    def landmark_cov(self, slot: int) -> Array:
        i = 3 + 2 * slot
        return self.P[i : i + 2, i : i + 2].copy()

    def _grow(self) -> None:
        old = self.capacity
        self.capacity *= 2
        dim = 3 + 2 * self.capacity
        mu, P = np.zeros(dim), np.zeros((dim, dim))
        d = 3 + 2 * old
        mu[:d], P[:d, :d] = self.mu, self.P
        self.mu, self.P = mu, P

    # ------------------------------------------------------------------ filter
    def predict(self, u: Array) -> None:
        """Motion update with relative odometry ``u`` (robot frame). Costs O(n)."""
        d = self.dim
        fx, fu = compose_jacobians(self.mu[:3], u)
        self.mu[:3] = compose(self.mu[:3], u)
        P = self.P
        P[:3, :3] = fx @ P[:3, :3] @ fx.T + fu @ self.Q @ fu.T
        P[:3, 3:d] = fx @ P[:3, 3:d]
        P[3:d, :3] = P[:3, 3:d].T

    def add_landmark(self, z: Array, true_id: int = -1) -> int:
        """Augment the state with a landmark initialised from measurement ``z``."""
        if self.n == self.capacity:
            self._grow()
        d = self.dim
        lm, gp, gz = inverse_range_bearing(self.mu[:3], z)
        self.mu[d : d + 2] = lm
        P = self.P
        P[d : d + 2, d : d + 2] = gp @ P[:3, :3] @ gp.T + gz @ self.R @ gz.T
        P[d : d + 2, :d] = gp @ P[:3, :d]
        P[:d, d : d + 2] = P[d : d + 2, :d].T
        slot = self.n
        self.n += 1
        self.id_of_slot.append(true_id)
        if self.association == "known":
            self.slot_of_id[true_id] = slot
        return slot

    def _innovation(self, z: Array, slot: int) -> tuple[Array, Array, Array, Array]:
        j = 3 + 2 * slot
        lm = self.mu[j : j + 2]
        hp, hl = range_bearing_jacobians(self.mu[:3], lm)
        nu = z - range_bearing(self.mu[:3], lm)
        nu[1] = wrap_angle(float(nu[1]))
        H = np.hstack([hp, hl])  # 2x5, acting on [pose, landmark]
        idx = np.r_[0:3, j : j + 2]
        S = H @ self.P[np.ix_(idx, idx)] @ H.T + self.R
        return nu, H, S, idx

    def update(self, z: Array, slot: int) -> float:
        """Kalman update with one range-bearing measurement. Returns its Mahalanobis distance².

        The Jacobian is sparse (pose + one landmark), so P Hᵀ is O(n) and the covariance
        update is the O(n²) part.
        """
        d = self.dim
        nu, H, S, idx = self._innovation(z, slot)
        PHt = self.P[:d, idx] @ H.T  # (d, 2)
        S_inv = np.linalg.inv(S)
        K = PHt @ S_inv
        self.mu[:d] += K @ nu
        self.mu[2] = wrap_angle(float(self.mu[2]))
        # Joseph form would be O(n^3); use the symmetric O(n^2) form P -= K S Kᵀ
        self.P[:d, :d] -= K @ PHt.T
        self.P[:d, :d] = 0.5 * (self.P[:d, :d] + self.P[:d, :d].T)
        return float(nu @ S_inv @ nu)

    def _mahalanobis_all(self, z: Array) -> Array:
        """Vectorised Mahalanobis distance² of ``z`` to every landmark in the map."""
        if self.n == 0:
            return np.empty(0)
        x, y, th = self.mu[:3]
        L = self.landmarks()
        dx, dy = L[:, 0] - x, L[:, 1] - y
        q = dx * dx + dy * dy
        r = np.sqrt(q)
        zhat = np.c_[r, np.arctan2(dy, dx) - th]
        nu = z - zhat
        nu[:, 1] = wrap_angle(nu[:, 1])
        n = self.n
        H = np.zeros((n, 2, 5))
        H[:, 0, 0], H[:, 0, 1] = -dx / r, -dy / r
        H[:, 1, 0], H[:, 1, 1], H[:, 1, 2] = dy / q, -dx / q, -1.0
        H[:, 0, 3], H[:, 0, 4] = dx / r, dy / r
        H[:, 1, 3], H[:, 1, 4] = -dy / q, dx / q
        Pj = np.zeros((n, 5, 5))
        Pj[:, :3, :3] = self.P[:3, :3]
        lm_idx = 3 + 2 * np.arange(n)
        for a in range(2):
            Pj[:, :3, 3 + a] = self.P[:3, lm_idx + a].T
            Pj[:, 3 + a, :3] = self.P[lm_idx + a, :3]
            for b in range(2):
                Pj[:, 3 + a, 3 + b] = self.P[lm_idx + a, lm_idx + b]
        S = H @ Pj @ H.transpose(0, 2, 1) + self.R
        sol = np.linalg.solve(S, nu[:, :, None])[:, :, 0]
        return np.asarray(np.einsum("ij,ij->i", nu, sol))

    def correct(self, ids: np.ndarray, zs: Array) -> None:
        """Process one scan (sequential updates). ``ids`` are only used for scoring unless known."""
        if self.association == "known":
            for i, z in zip(ids, zs):
                slot = self.slot_of_id.get(int(i))
                if slot is None:
                    self.add_landmark(z, int(i))
                else:
                    self.update(z, slot)
            return
        if self.association == "jcbb":
            self._correct_jcbb(ids, zs)
            return
        used: set[int] = set()
        for i, z in zip(ids, zs):
            d2 = self._mahalanobis_all(z)
            if used:
                d2[list(used)] = np.inf
            best = int(np.argmin(d2)) if len(d2) else -1
            n_in_gate = int(np.sum(d2 < self._gate))
            if self.reject_ambiguous and n_in_gate > 1:
                self.stats.rejected += 1
            elif best >= 0 and d2[best] < self._gate:
                self._associate(z, best, int(i))
                used.add(best)
            elif best < 0 or d2[best] > self._gate_new:
                used.add(self.add_landmark(z, int(i)))
                self.stats.new_landmarks += 1
            else:
                self.stats.rejected += 1

    def _associate(self, z: Array, slot: int, true_id: int) -> None:
        self.update(z, slot)
        self.stats.associated += 1
        self.stats.correct += int(self.id_of_slot[slot] == true_id)

    # ------------------------------------------------------------------ JCBB
    def _joint_d2(self, zs: Array, pairs: list[tuple[int, int]]) -> float:
        """Joint Mahalanobis distance² of a set of (measurement, landmark) pairings."""
        k = len(pairs)
        slots = [j for _, j in pairs]
        idx = np.r_[0:3, np.concatenate([[3 + 2 * j, 4 + 2 * j] for j in slots])]
        H = np.zeros((2 * k, len(idx)))
        nu = np.zeros(2 * k)
        for a, (i, j) in enumerate(pairs):
            lm = self.mu[3 + 2 * j : 5 + 2 * j]
            hp, hl = range_bearing_jacobians(self.mu[:3], lm)
            H[2 * a : 2 * a + 2, :3] = hp
            H[2 * a : 2 * a + 2, 3 + 2 * a : 5 + 2 * a] = hl
            e = zs[i] - range_bearing(self.mu[:3], lm)
            e[1] = wrap_angle(float(e[1]))
            nu[2 * a : 2 * a + 2] = e
        S = H @ self.P[np.ix_(idx, idx)] @ H.T + np.kron(np.eye(k), self.R)
        return float(nu @ np.linalg.solve(S, nu))

    def _correct_jcbb(self, ids: np.ndarray, zs: Array) -> None:
        m = len(zs)
        if m == 0:
            return
        d2_all = [self._mahalanobis_all(z) for z in zs]
        cands = [list(np.flatnonzero(d2 < self._gate)[np.argsort(d2[d2 < self._gate])]) for d2 in d2_all]
        best: list[int | None] = [None] * m
        best_score = (0, -np.inf)  # (number of pairings, -joint d2)
        thresholds = {k: float(chi2.ppf(self.gate_prob, 2 * k)) for k in range(1, m + 1)}

        def recurse(i: int, hyp: list[int | None], pairs: list[tuple[int, int]], jd2: float) -> None:
            nonlocal best, best_score
            if i == m:
                score = (len(pairs), -jd2)
                if score > best_score:
                    best, best_score = list(hyp), score
                return
            for j in cands[i]:
                if any(j == pj for _, pj in pairs):
                    continue
                new_pairs = pairs + [(i, int(j))]
                d2 = self._joint_d2(zs, new_pairs)
                if d2 < thresholds[len(new_pairs)]:
                    recurse(i + 1, hyp + [int(j)], new_pairs, d2)
            # star branch (measurement i unpaired) only if it can still beat the best
            if len(pairs) + (m - i - 1) >= best_score[0]:
                recurse(i + 1, hyp + [None], pairs, jd2)

        recurse(0, [], [], 0.0)
        for i, (tid, z) in enumerate(zip(ids, zs)):
            j = best[i]
            if j is not None:
                self._associate(z, j, int(tid))
        for i, (tid, z) in enumerate(zip(ids, zs)):
            if best[i] is None:
                d2 = self._mahalanobis_all(z)
                if len(d2) == 0 or float(np.min(d2)) > self._gate_new:
                    self.add_landmark(z, int(tid))
                    self.stats.new_landmarks += 1
                else:
                    self.stats.rejected += 1

    def step(self, u: Array, ids: np.ndarray, zs: Array) -> None:
        self.predict(u)
        self.correct(ids, zs)


@dataclass
class EKFResult:
    poses: Array  # (T+1, 3) filtered poses
    pose_covs: Array  # (T+1, 3, 3)
    landmarks: Array  # (n, 2)
    landmark_ids: list[int]  # ground-truth id that created each slot
    filt: EKFSLAM


def run_ekf(data: SimData, association: str = "known", **kwargs: float | bool) -> EKFResult:
    cfg = data.config
    ekf = EKFSLAM(cfg.odom_cov, cfg.meas_cov, data.true_poses[0], association=association, **kwargs)  # type: ignore[arg-type]
    ekf.correct(data.scans[0].ids, data.scans[0].z)
    poses, covs = [ekf.pose], [ekf.pose_cov]
    for u, scan in zip(data.odometry, data.scans[1:]):
        ekf.step(u, scan.ids, scan.z)
        poses.append(ekf.pose)
        covs.append(ekf.pose_cov)
    return EKFResult(np.array(poses), np.array(covs), ekf.landmarks(), list(ekf.id_of_slot), ekf)
