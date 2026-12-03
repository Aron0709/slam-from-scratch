"""Tests for the edge cases: robust back ends under perceptual aliasing, tunnel degeneracy, MuJoCo lidar."""

from dataclasses import replace

import numpy as np
import pytest

from slam2d.aliasing import AliasConfig, build_pose_graph, simulate_aliasing
from slam2d.geometry import between
from slam2d.graph_slam import FactorGraph
from slam2d.lidar import icp_point_to_line, raycast, scan_points
from slam2d.metrics import ate_rmse, rpe_rmse
from slam2d.robust import gnc_gm_weights, gnc_tls_weights, robust_optimize
from slam2d.tunnel import TunnelConfig, run_tunnel, simulate_tunnel, tunnel_segments

ALIAS = replace(AliasConfig(), laps=1.6)


def test_gnc_weight_closed_forms():
    c2 = 9.0
    r2 = np.array([0.0, 1.0, 100.0, 1e6])
    w = gnc_tls_weights(r2, c2, mu=1.0)
    assert w[0] == 1.0 and w[-1] == 0.0 and np.all(np.diff(w) <= 0)
    # μ → ∞ turns TLS into a hard threshold at c̄²
    np.testing.assert_array_equal(gnc_tls_weights(np.array([8.9, 9.1]), c2, mu=1e8), [1.0, 0.0])
    g = gnc_gm_weights(r2, c2, mu=1.0)
    assert g[0] == 1.0 and np.all(np.diff(g) < 0) and g[-1] < 1e-8
    # large μ: GM surrogate ≈ least squares (all weights ≈ 1)
    assert np.all(gnc_gm_weights(r2[:3], c2, mu=1e9) > 0.99)


def test_rpe_zero_for_identical_and_shifted_trajectory():
    t = np.c_[np.arange(30.0), np.zeros(30), np.zeros(30)]
    assert rpe_rmse(t, t) == (0.0, 0.0)
    shifted = t + np.array([5.0, -2.0, 0.0])  # a global offset does not change relative motion
    assert rpe_rmse(shifted, t)[0] < 1e-12


def test_aliasing_outliers_are_false_and_inliers_true():
    d = simulate_aliasing(ALIAS, seed=1, outlier_ratio=0.3)
    n_in, n_out = len(d.inliers), len(d.outliers)
    assert n_in > 20 and abs(n_out / (n_in + n_out) - 0.3) < 0.02
    P = d.true_poses
    err_in = [np.linalg.norm(between(P[i], P[j])[:2] - z[:2]) for i, j, z in d.inliers]
    err_out = [np.linalg.norm(between(P[i], P[j])[:2] - z[:2]) for i, j, z in d.outliers]
    assert max(err_in) < 0.3  # noise only
    assert min(err_out) > ALIAS.spacing - 1.0  # wrong by one corridor or more


def test_rank_deficient_factor_constrains_only_some_directions():
    g = FactorGraph(poses=np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.2]]))
    g.prior = np.zeros(3)
    # factor A: full relative pose (1, 0, 0) but weak
    g.add_between(0, 1, np.array([1.0, 0.0, 0.0]), cov=np.eye(3))
    # factor B: says (3, 0.2, 0) but only y and θ are trusted (x row is zero). The error lives in
    # the frame of the measurement, so θ_z = 0 keeps "x" aligned with pose 0's x axis here.
    g.add_between(0, 1, np.array([3.0, 0.2, 0.0]), sqrt_info=np.diag([0.0, 100.0, 100.0]))
    g.optimize()
    x, y, th = g.poses[1]
    assert abs(x - 1.0) < 0.05  # x from factor A only
    assert abs(y - 0.2) < 0.01 and abs(th) < 0.01  # y, θ from factor B


@pytest.fixture(scope="module")
def alias_data():
    return simulate_aliasing(ALIAS, seed=2, outlier_ratio=0.4)


def test_plain_lm_breaks_and_gnc_tls_survives_aliasing(alias_data):
    d = alias_data
    g, idx = build_pose_graph(d)
    lm = robust_optimize(g, idx, method="lm")
    ate_lm = ate_rmse(lm.poses, d.true_poses)

    g, idx = build_pose_graph(d)
    gnc = robust_optimize(g, idx, method="gnc-tls", warm_start="odometry")
    ate_gnc = ate_rmse(gnc.poses, d.true_poses)
    kept = gnc.weights >= 0.5
    assert ate_lm > 5.0
    assert ate_gnc < 1.0
    assert not np.any(kept & d.is_outlier)  # every false closure rejected
    assert np.mean(kept[~d.is_outlier]) > 0.95  # almost every true one kept


def test_icp_recovers_motion_in_feature_rich_hall():
    cfg = TunnelConfig()
    segs = tunnel_segments(cfg)
    p0, p1 = np.array([-6.0, 0.3, 0.05]), np.array([-5.6, 0.2, 0.12])
    ref = scan_points(raycast(segs, p0, cfg.angles, cfg.max_range), cfg.angles)
    src = scan_points(raycast(segs, p1, cfg.angles, cfg.max_range), cfg.angles)
    res = icp_point_to_line(ref, src, init=np.zeros(3), degeneracy_threshold=cfg.degeneracy_threshold)
    np.testing.assert_allclose(res.delta, between(p0, p1), atol=2e-3)
    assert not res.degenerate.any()


def test_tunnel_degeneracy_detected_along_axis():
    cfg = TunnelConfig()
    segs = tunnel_segments(cfg)
    p0, p1 = np.array([40.0, 0.1, 0.0]), np.array([40.5, 0.1, 0.0])
    ref = scan_points(raycast(segs, p0, cfg.angles, cfg.max_range), cfg.angles)
    src = scan_points(raycast(segs, p1, cfg.angles, cfg.max_range), cfg.angles)
    init = np.array([0.45, 0.0, 0.0])  # odometry guess, 5 cm short
    res = icp_point_to_line(ref, src, init=init, degeneracy_threshold=cfg.degeneracy_threshold)
    assert res.degenerate.sum() == 1
    v = res.eigvecs[:, 0]
    assert abs(v[0]) > 0.99  # degenerate direction = tunnel axis
    assert abs(res.delta[0] - init[0]) < 1e-9  # axial motion left at the odometry guess
    assert abs(res.delta[1]) < 1e-3  # lateral offset still solved


def test_degeneracy_aware_fusion_is_consistent_and_naive_is_not():
    d = simulate_tunnel(TunnelConfig(), seed=0)
    inside = np.flatnonzero((d.true_poses[:, 0] > 0) & (d.true_poses[:, 0] < d.config.tunnel_length))
    k = int(inside[-1])
    out = {}
    for mode in ("naive", "aware"):
        r = run_tunnel(d, mode)
        err = abs(r.poses[k, 0] - d.true_poses[k, 0])
        out[mode] = (err, err / np.sqrt(r.position_cov(k)[0, 0]))
    assert out["aware"][0] < out["naive"][0]
    assert out["aware"][1] < 3.0  # error within 3σ of the reported covariance
    assert out["naive"][1] > 3.0  # naive fusion is over-confident along the tunnel


def test_mujoco_lidar_matches_2d_raycaster():
    pytest.importorskip("mujoco")
    from slam2d.mujoco_scene import Scene

    cfg = TunnelConfig()
    segs = tunnel_segments(cfg)
    scene = Scene(segs, wall_thickness=0.002)
    for pose in (np.array([-5.0, 1.0, 0.3]), np.array([30.0, 0.2, -0.1]), np.array([82.0, -2.0, 2.0])):
        scene.set_pose(pose)
        a = scene.lidar(cfg.angles, cfg.max_range)
        b = raycast(segs, pose, cfg.angles, cfg.max_range)
        assert np.array_equal(np.isfinite(a), np.isfinite(b))
        ok = np.isfinite(a)
        assert np.median(np.abs(a[ok] - b[ok])) < 2e-3
        assert np.max(np.abs(a[ok] - b[ok])) < 0.03
