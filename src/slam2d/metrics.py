"""Evaluation metrics: ATE, landmark error, NEES."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from .geometry import Array, inverse_range_bearing, wrap_angle
from .simulation import SimData


def ate_rmse(est: Array, truth: Array) -> float:
    """Absolute trajectory error (RMSE of position), no alignment.

    All methods are anchored at the known start pose, so the map frame is defined and an
    alignment step would only hide drift.
    """
    d = est[:, :2] - truth[:, :2]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def heading_rmse(est: Array, truth: Array) -> float:
    e = wrap_angle(est[:, 2] - truth[:, 2])
    return float(np.sqrt(np.mean(e * e)))


def align_se2(est: Array, truth: Array) -> tuple[Array, Array]:
    """Least-squares rigid 2D alignment (Umeyama, no scale) of est -> truth. Returns (R, t)."""
    mu_e, mu_t = est.mean(axis=0), truth.mean(axis=0)
    C = (truth - mu_t).T @ (est - mu_e)
    U, _, Vt = np.linalg.svd(C)
    D = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mu_t - R @ mu_e


def ate_rmse_aligned(est: Array, truth: Array) -> float:
    R, t = align_se2(est[:, :2], truth[:, :2])
    d = est[:, :2] @ R.T + t - truth[:, :2]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def landmark_rmse(est: Array, est_ids: list[int], truth: Array) -> float:
    """RMSE between each estimated landmark and the true landmark it was created from."""
    if len(est_ids) == 0:
        return float("nan")
    d = est - truth[np.asarray(est_ids)]
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def dead_reckoning_map(data: SimData, poses: Array) -> tuple[Array, list[int]]:
    """Baseline map: average of all landmark observations projected through ``poses``."""
    acc: dict[int, list[Array]] = {}
    for k, scan in enumerate(data.scans):
        for lid, z in zip(scan.ids, scan.z):
            acc.setdefault(int(lid), []).append(inverse_range_bearing(poses[k], z)[0])
    ids = sorted(acc)
    return np.array([np.mean(acc[i], axis=0) for i in ids]).reshape(-1, 2), ids


def pose_nees(est: Array, covs: Array, truth: Array) -> Array:
    """Normalised estimation error squared of the pose at each time step: eᵀP⁻¹e."""
    e = est - truth
    e[:, 2] = wrap_angle(e[:, 2])
    sol = np.linalg.solve(covs, e[:, :, None])[:, :, 0]
    return np.asarray(np.einsum("ij,ij->i", e, sol))


def nees_bounds(dof: int, n_runs: int, prob: float = 0.95) -> tuple[float, float]:
    """Two-sided chi² bounds for the NEES averaged over ``n_runs`` Monte-Carlo runs."""
    a = (1 - prob) / 2
    return (
        float(chi2.ppf(a, dof * n_runs) / n_runs),
        float(chi2.ppf(1 - a, dof * n_runs) / n_runs),
    )


def rpe_rmse(est: Array, truth: Array, delta: int = 10) -> tuple[float, float]:
    """Relative pose error over ``delta`` steps: (translation RMSE [m], rotation RMSE [rad]).

    Compares the relative motion est_k⁻¹ est_{k+δ} with the true one (Sturm et al. 2012),
    so it measures local consistency independently of the global frame.
    """
    from .geometry import between

    if len(est) <= delta:
        return float("nan"), float("nan")
    errs = np.array(
        [between(between(truth[k], truth[k + delta]), between(est[k], est[k + delta])) for k in range(len(est) - delta)]
    )
    return float(np.sqrt(np.mean(np.sum(errs[:, :2] ** 2, axis=1)))), float(np.sqrt(np.mean(errs[:, 2] ** 2)))
