"""Where does the extra lateral error of the round-1 degeneracy-aware tunnel estimate come from?

    python scripts/tunnel_diagnostics.py --seeds 10

Writes results/tunnel_diagnostics.json. Checks, over the same seeds as tunnel_benchmark.py:

1. How much heading the degenerate eigenvector of the (mixed-unit) ICP Hessian carries.
2. Hypothesis "units bug in the 3×3 information matrix": replace the Euclidean projector
   W·P (P = V_good V_goodᵀ in raw m/rad coordinates) with the Ω-consistent one that removes the
   degenerate direction in *whitened* coordinates, and compare the lateral error at the exit.
3. The per-step ICP heading error summed over the tunnel, for ICP without remapping, with
   round-1 eigenvector remapping and with round-2 axial-translation remapping (a non-zero sum is a
   heading bias, which integrates into lateral error).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from slam2d.geometry import between, wrap_angle
from slam2d.graph_slam import FactorGraph
from slam2d.lidar import icp_point_to_line
from slam2d.tunnel import TunnelConfig, TunnelData, dead_reckon, simulate_tunnel, tunnel_mask

ROOT = Path(__file__).resolve().parents[1]


def solve_with_projector(data: TunnelData, icps: list, whitened: bool) -> np.ndarray:
    """Round-1 pipeline (eigenvector remap); projector either Euclidean (round 1) or Ω-consistent."""
    cfg = data.config
    g = FactorGraph(poses=dead_reckon(data.true_poses[0], data.odometry))
    g.prior = data.true_poses[0].copy()
    W_icp = np.diag(1.0 / np.asarray(cfg.icp_sigma))
    for k, u in enumerate(data.odometry):
        g.add_between(k, k + 1, u, cov=cfg.odom_cov)
        res = icps[k]
        c, s = np.cos(res.delta[2]), np.sin(res.delta[2])
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        if res.degenerate.any():
            if whitened:
                Q, _ = np.linalg.qr(W_icp @ res.eigvecs[:, res.degenerate])
                W = (np.eye(3) - Q @ Q.T) @ W_icp @ Rz
            else:
                V = res.eigvecs[:, ~res.degenerate]
                W = W_icp @ V @ V.T @ Rz
        else:
            W = W_icp
        g.add_between(k, k + 1, res.delta, sqrt_info=W)
    g.optimize(method="lm", max_iter=30)
    return g.poses


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    cfg = TunnelConfig()
    theta_comp: list[float] = []
    lat = {"euclidean_projector": [], "whitened_projector": []}  # type: dict[str, list[float]]
    head_sum = {"none": [], "eigen": [], "translation": []}  # type: dict[str, list[float]]
    axial_full: list[float] = []
    for seed in range(args.seeds):
        data = simulate_tunnel(cfg, seed)
        inside = tunnel_mask(data)
        k_exit = int(np.flatnonzero(inside)[-1])
        step_in = inside[1:] & inside[:-1]
        truth_rel = np.array([between(data.true_poses[k], data.true_poses[k + 1]) for k in range(len(data.odometry))])
        icps: dict[str, list] = {"none": [], "eigen": [], "translation": []}
        for k, u in enumerate(data.odometry):
            a, b = data.scans[k], data.scans[k + 1]
            icps["none"].append(icp_point_to_line(a, b, init=u))
            for remap in ("eigen", "translation"):
                icps[remap].append(
                    icp_point_to_line(a, b, init=u, degeneracy_threshold=cfg.degeneracy_threshold, remap=remap)
                )
        for r, keep in zip(icps["eigen"], step_in):
            if keep and r.degenerate.any():
                theta_comp.append(abs(float(r.eigvecs[2, 0])))
        for key, lst in icps.items():
            d_th = np.array([r.delta[2] for r in lst]) - truth_rel[:, 2]
            head_sum[key].append(float(np.rad2deg(np.sum(wrap_angle(d_th[step_in])))))
        d_x = np.array([r.delta[0] for r in icps["none"]]) - truth_rel[:, 0]
        axial_full.append(float(np.mean(d_x[step_in])))
        for name, wh in (("euclidean_projector", False), ("whitened_projector", True)):
            p = solve_with_projector(data, icps["eigen"], wh)
            lat[name].append(float(abs(p[k_exit, 1] - data.true_poses[k_exit, 1])))
        print(f"seed {seed} done", flush=True)

    tc = np.array(theta_comp)
    out = {
        "seeds": args.seeds,
        "degenerate_eigvec_abs_theta_component": {
            "median": float(np.median(tc)),
            "p95": float(np.percentile(tc, 95)),
            "max": float(np.max(tc)),
            "n_steps": int(len(tc)),
        },
        "lateral_err_exit_round1_remap_m": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_seed": v} for k, v in lat.items()
        },
        "icp_heading_error_summed_over_tunnel_deg": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n_positive": int(np.sum(np.array(v) > 0)),
                "per_seed": v}
            for k, v in head_sum.items()
        },
        "icp_axial_error_per_step_full_solve_m": {
            "mean": float(np.mean(axial_full)),
            "n_negative_seeds": int(np.sum(np.array(axial_full) < 0)),
            "per_seed": axial_full,
        },
    }
    (ROOT / "results" / "tunnel_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
