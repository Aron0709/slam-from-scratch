"""Round 2: switchable constraints, AEROS-style adaptive kernel, and the tunnel heading/lateral fix."""

from dataclasses import replace

import numpy as np
import pytest

from slam2d.aliasing import AliasConfig, build_pose_graph, simulate_aliasing
from slam2d.geometry import wrap_angle
from slam2d.graph_slam import FactorGraph
from slam2d.lidar import degenerate_translation_axes, icp_point_to_line, raycast, scan_points
from slam2d.metrics import ate_rmse
from slam2d.robust import (
    adaptive_alpha,
    barron_rho,
    barron_weights,
    between_residuals_sq,
    robust_optimize,
    switchable_optimize,
)
from slam2d.tunnel import TunnelConfig, icp_information_projector, run_tunnel, simulate_tunnel, tunnel_segments

ALIAS = replace(AliasConfig(), laps=1.6)


# ----------------------------------------------------------------------------- Barron / AEROS
def test_barron_special_cases_and_continuity():
    r = np.linspace(-5, 5, 11)
    np.testing.assert_allclose(barron_rho(r, 2.0), 0.5 * r**2)
    np.testing.assert_allclose(barron_rho(r, 0.0), np.log1p(0.5 * r**2))
    # the general formula approaches the special cases continuously
    np.testing.assert_allclose(barron_rho(r, 2.0 - 1e-4), 0.5 * r**2, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(barron_rho(r, 1e-4), np.log1p(0.5 * r**2), rtol=1e-3, atol=1e-6)
    # α = 1: pseudo-Huber √(r²+1) − 1
    np.testing.assert_allclose(barron_rho(r, 1.0), np.sqrt(r**2 + 1) - 1)


@pytest.mark.parametrize("alpha", [2.0, 1.0, 0.0, -2.0, -8.0])
def test_barron_irls_weight_is_derivative_over_r(alpha):
    r = np.linspace(0.1, 6.0, 25)
    h = 1e-6
    drho = (barron_rho(r + h, alpha) - barron_rho(r - h, alpha)) / (2 * h)
    np.testing.assert_allclose(barron_weights(r**2, alpha), drho / r, rtol=1e-5, atol=1e-9)


def test_adaptive_alpha_tracks_the_tails():
    rng = np.random.default_rng(0)
    gauss = np.abs(rng.normal(size=400))
    heavy = np.abs(np.r_[rng.normal(size=150), rng.uniform(-30, 30, 250)])
    a_g, a_h = adaptive_alpha(gauss), adaptive_alpha(heavy)
    assert a_g > 1.5  # Gaussian residuals → (close to) least squares
    assert a_h < 0.0  # many gross outliers → redescending kernel
    assert -10.0 <= a_h <= 2.0


# ----------------------------------------------------------------------------- switchable constraints
def test_switch_reaches_closed_form_stationary_point():
    """With linear ψ(s)=s and prior Ξ, the optimum satisfies s = Φ / (Φ + χ²), Φ = Ξ⁻² (0 < s < 1)."""
    g = FactorGraph(poses=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    g.prior = np.zeros(3)
    g.add_between(0, 1, np.array([1.0, 0.0, 0.0]), cov=np.diag([0.01, 0.01, 0.001]) ** 2)
    lc = g.add_between(0, 1, np.array([1.05, 0.02, 0.0]), cov=np.diag([0.02, 0.02, 0.01]) ** 2)
    w0 = [g.b_w[lc].copy()]
    xi = 0.7
    res = switchable_optimize(g, [lc], xi=xi)
    s = float(np.sqrt(res.weights[0]))
    chi2 = float(between_residuals_sq(g, np.array([lc]), w0)[0])
    phi = 1.0 / xi**2
    assert 0.0 < s < 1.0
    assert s == pytest.approx(phi / (phi + chi2), rel=1e-3)


def test_switch_turns_off_a_gross_outlier_and_keeps_a_good_closure():
    poses = np.c_[np.arange(6.0), np.zeros(6), np.zeros(6)]
    g = FactorGraph(poses=poses.copy())
    g.prior = np.zeros(3)
    for k in range(5):
        g.add_between(k, k + 1, np.array([1.0, 0.0, 0.0]), cov=np.diag([0.01, 0.01, 0.002]) ** 2)
    good = g.add_between(0, 5, np.array([5.0, 0.0, 0.0]), cov=np.diag([0.05, 0.05, 0.02]) ** 2)
    bad = g.add_between(0, 5, np.array([5.0, 8.0, 0.0]), cov=np.diag([0.05, 0.05, 0.02]) ** 2)
    res = robust_optimize(g, [good, bad], method="sc", warm_start="odometry")
    assert res.weights[0] > 0.9 and res.weights[1] < 1e-3
    assert np.max(np.abs(g.poses - poses)) < 1e-3


@pytest.fixture(scope="module")
def alias_data():
    return simulate_aliasing(ALIAS, seed=2, outlier_ratio=0.4)


def test_sc_from_ls_start_rejects_every_false_closure(alias_data):
    d = alias_data
    g, idx = build_pose_graph(d)
    res = robust_optimize(g, idx, method="sc", warm_start="ls")
    kept = res.weights >= 0.5
    assert not np.any(kept & d.is_outlier)


def test_aeros_from_ls_start_survives_aliasing(alias_data):
    d = alias_data
    g, idx = build_pose_graph(d)
    lm = robust_optimize(g, idx, method="lm")
    ate_lm = ate_rmse(lm.poses, d.true_poses)
    g, idx = build_pose_graph(d)
    res = robust_optimize(g, idx, method="aeros", warm_start="ls")
    assert ate_rmse(res.poses, d.true_poses) < 1.0 < ate_lm
    assert res.alphas and res.alphas[-1] < 2.0  # the fitted kernel became robust
    assert not np.any((res.weights >= 0.5) & d.is_outlier)


def test_incremental_wrapper_returns_full_graph_weights(alias_data):
    d = alias_data
    g, idx = build_pose_graph(d)
    res = robust_optimize(g, idx, method="lm", warm_start="incremental", incremental_batch=60)
    g2, idx2 = build_pose_graph(d)
    ref = robust_optimize(g2, idx2, method="lm")
    assert res.weights.shape == (len(idx),)
    # plain least squares has a unique minimum here: the incremental path must land on it
    assert ate_rmse(res.poses, ref.poses) < 1e-3


# ----------------------------------------------------------------------------- tunnel fix
def _tunnel_scans(p0, p1):
    cfg = TunnelConfig()
    segs = tunnel_segments(cfg)
    ref = scan_points(raycast(segs, p0, cfg.angles, cfg.max_range), cfg.angles)
    src = scan_points(raycast(segs, p1, cfg.angles, cfg.max_range), cfg.angles)
    return cfg, ref, src


def test_translation_remap_keeps_axial_guess_and_full_solution_heading():
    cfg, ref, src = _tunnel_scans(np.array([40.0, 0.1, 0.02]), np.array([40.5, 0.12, 0.03]))
    init = np.array([0.45, 0.0, 0.0])  # odometry guess, 5 cm short
    full = icp_point_to_line(ref, src, init=init)  # no degeneracy handling
    fix = icp_point_to_line(ref, src, init=init, degeneracy_threshold=cfg.degeneracy_threshold, remap="translation")
    assert fix.degenerate.sum() == 1
    D = degenerate_translation_axes(fix.eigvecs[:, fix.degenerate])
    assert D[2, 0] == 0.0  # pure translation, no heading component
    assert float(D[:, 0] @ (fix.delta - init)) == pytest.approx(0.0, abs=1e-9)  # axial stays at the guess
    assert fix.delta[2] == pytest.approx(full.delta[2], abs=1e-9)  # heading = full ICP solution
    assert fix.delta[2] == pytest.approx(0.01, abs=2e-4)


def test_translation_projector_leaves_heading_information_untouched():
    cfg, ref, src = _tunnel_scans(np.array([30.0, 0.0, 0.05]), np.array([30.5, 0.02, 0.05]))
    res = icp_point_to_line(ref, src, init=np.array([0.5, 0.0, 0.0]), degeneracy_threshold=cfg.degeneracy_threshold)
    P_new = icp_information_projector(res, "translation")
    P_old = icp_information_projector(res, "eigen")
    D = degenerate_translation_axes(res.eigvecs[:, res.degenerate])
    np.testing.assert_allclose(P_new @ D, 0.0, atol=1e-12)
    np.testing.assert_allclose(P_new[2], [0.0, 0.0, 1.0], atol=1e-12)  # θ row: identity
    # the round-1 projector removes the mixed eigenvector, which carries a heading component
    v = res.eigvecs[:, res.degenerate][:, 0]
    np.testing.assert_allclose(P_old @ v, 0.0, atol=1e-12)
    assert abs(v[2]) > 0.0


def test_round2_cuts_lateral_and_heading_error_in_tunnel():
    d = simulate_tunnel(TunnelConfig(), seed=0)
    inside = (d.true_poses[:, 0] > 0) & (d.true_poses[:, 0] < d.config.tunnel_length)
    k = int(np.flatnonzero(inside)[-1])
    out = {}
    for remap in ("eigen", "translation"):
        p = run_tunnel(d, "aware", remap=remap).poses
        lat = abs(p[k, 1] - d.true_poses[k, 1])
        head = float(np.sqrt(np.mean(wrap_angle(p[inside, 2] - d.true_poses[inside, 2]) ** 2)))
        out[remap] = (lat, head, abs(p[k, 0] - d.true_poses[k, 0]))
    assert out["translation"][0] < 0.7 * out["eigen"][0]
    assert out["translation"][1] < out["eigen"][1]
    assert out["translation"][2] == pytest.approx(out["eigen"][2], abs=0.02)  # axial fix unchanged
