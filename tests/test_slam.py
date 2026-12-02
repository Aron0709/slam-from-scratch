from dataclasses import replace

import numpy as np
import pytest

from slam2d.ekf_slam import dead_reckoning, run_ekf
from slam2d.g2o import load_g2o
from slam2d.graph_slam import FactorGraph, build_graph, run_graph_slam
from slam2d.metrics import ate_rmse, ate_rmse_aligned, landmark_rmse, nees_bounds, pose_nees
from slam2d.simulation import SimConfig, simulate

# a shorter route keeps the test-suite fast
CFG = replace(SimConfig(), laps=1.15)


@pytest.fixture(scope="module")
def data():
    return simulate(CFG, seed=3)


def test_simulation_shapes_and_fov(data):
    T = data.n_steps
    assert data.true_poses.shape == (T + 1, 3)
    assert data.odometry.shape == (T, 3)
    assert len(data.scans) == T + 1
    for scan in data.scans:
        assert np.all(scan.z[:, 0] < CFG.max_range + 1.0)
        assert np.all(np.abs(scan.z[:, 1]) < CFG.fov / 2 + 0.2)
    assert len(data.loop_closures) > 0


def test_noise_free_odometry_reproduces_truth():
    cfg = replace(CFG, odom_sigma=(0.0, 0.0, 0.0))
    d = simulate(cfg, 0)
    np.testing.assert_allclose(dead_reckoning(d.true_poses[0], d.odometry), d.true_poses, atol=1e-9)


def test_ekf_beats_dead_reckoning(data):
    dr = dead_reckoning(data.true_poses[0], data.odometry)
    ekf = run_ekf(data, "known")
    assert ate_rmse(ekf.poses, data.true_poses) < 0.5 * ate_rmse(dr, data.true_poses)
    assert landmark_rmse(ekf.landmarks, ekf.landmark_ids, data.landmarks) < 1.5
    # covariance stays symmetric positive definite
    P = ekf.filt.P[: ekf.filt.dim, : ekf.filt.dim]
    np.testing.assert_allclose(P, P.T, atol=1e-9)
    assert np.linalg.eigvalsh(P).min() > -1e-9


@pytest.mark.parametrize("assoc", ["nn", "jcbb"])
def test_unknown_association_on_low_noise(assoc):
    cfg = replace(CFG, odom_sigma=(0.02, 0.01, np.deg2rad(0.2)))
    d = simulate(cfg, 2)
    ekf = run_ekf(d, assoc)
    assert ekf.filt.stats.accuracy > 0.95
    dr = dead_reckoning(d.true_poses[0], d.odometry)
    assert ate_rmse(ekf.poses, d.true_poses) < ate_rmse(dr, d.true_poses)


def test_graph_slam_beats_ekf_and_is_consistent(data):
    dr = dead_reckoning(data.true_poses[0], data.odometry)
    ekf = run_ekf(data, "known")
    g = run_graph_slam(data, dr)
    assert g.opt.cost_history[-1] < 0.05 * g.opt.cost_history[0]
    assert ate_rmse(g.poses, data.true_poses) < ate_rmse(ekf.poses, data.true_poses)
    # chi2 of the solution should be near the degrees of freedom (residual dims - variables)
    r, _ = g.graph.linearize(g.graph._pack(), jacobian=False)
    dof = len(r) - g.graph.n_vars
    assert 0.6 * dof < r @ r < 1.6 * dof


def test_gauss_newton_and_lm_agree(data):
    dr = dead_reckoning(data.true_poses[0], data.odometry)
    a = run_graph_slam(data, dr, use_landmarks=False, use_loop_closures=True, method="gn")
    b = run_graph_slam(data, dr, use_landmarks=False, use_loop_closures=True, method="lm")
    np.testing.assert_allclose(a.poses, b.poses, atol=1e-4)


def test_graph_jacobian_matches_numerical(data):
    dr = dead_reckoning(data.true_poses[0], data.odometry)
    g, _ = build_graph(data, dr, upto=30, use_loop_closures=True)
    x = g._pack() + np.random.default_rng(0).normal(0, 0.05, g.n_vars)
    _, J = g.linearize(x)
    Jn = np.zeros(J.shape)
    for i in range(len(x)):
        dx = np.zeros_like(x)
        dx[i] = 1e-6
        rp, _ = g.linearize(x + dx, jacobian=False)
        rm, _ = g.linearize(x - dx, jacobian=False)
        Jn[:, i] = (rp - rm) / 2e-6
    np.testing.assert_allclose(J.toarray(), Jn, atol=1e-4)


def test_marginals_match_dense_inverse(data):
    dr = dead_reckoning(data.true_poses[0], data.odometry)
    g, _ = build_graph(data, dr, upto=20)
    g.optimize()
    _, J = g.linearize(g._pack())
    cov = np.linalg.inv((J.T @ J).toarray())
    m = g.marginals(poses=[5], landmarks=[0])
    np.testing.assert_allclose(m["poses"][0], cov[15:18, 15:18], rtol=1e-6, atol=1e-12)
    n3 = 3 * g.n_poses
    np.testing.assert_allclose(m["landmarks"][0], cov[n3 : n3 + 2, n3 : n3 + 2], rtol=1e-6, atol=1e-12)


def test_g2o_roundtrip(tmp_path):
    # square loop with a loop-closure edge and a perturbed initial guess
    lines = ["VERTEX_SE2 0 0 0 0"]
    for i, (x, y, th) in enumerate([(1.2, 0.1, 1.4), (0.8, 1.3, 3.3), (-0.2, 0.9, -1.4)], start=1):
        lines.append(f"VERTEX_SE2 {i} {x} {y} {th}")
    info = "100 0 0 100 0 1000"
    for i in range(3):
        lines.append(f"EDGE_SE2 {i} {i + 1} 1 0 1.5707963 {info}")
    lines.append(f"EDGE_SE2 3 0 1 0 1.5707963 {info}")
    p = tmp_path / "square.g2o"
    p.write_text("\n".join(lines) + "\n")
    g = load_g2o(p)
    g.optimize(method="gn")
    expected = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    np.testing.assert_allclose(g.poses[:, :2], expected, atol=1e-6)
    g2 = load_g2o(p, init="odometry")
    np.testing.assert_allclose(g2.poses[:3, :2], expected[:3], atol=1e-6)


def test_metrics():
    t = np.c_[np.linspace(0, 10, 50), np.zeros(50), np.zeros(50)]
    shifted = t + np.array([1.0, 0.0, 0.0])
    assert ate_rmse(shifted, t) == pytest.approx(1.0)
    assert ate_rmse_aligned(shifted, t) == pytest.approx(0.0, abs=1e-9)
    covs = np.repeat(np.eye(3)[None], 50, axis=0)
    assert pose_nees(shifted, covs, t) == pytest.approx(np.ones(50))
    lo, hi = nees_bounds(3, 30)
    assert lo < 3 < hi


def test_factor_graph_prior_only():
    g = FactorGraph(poses=np.array([[1.0, 1.0, 1.0]]))
    g.prior = np.zeros(3)
    g.optimize()
    np.testing.assert_allclose(g.poses[0], 0, atol=1e-9)
