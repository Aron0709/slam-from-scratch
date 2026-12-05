"""Degenerate tunnel: drift with and without degeneracy-aware scan matching.

    python scripts/tunnel_benchmark.py --seeds 10

Writes results/tunnel.csv, results/tunnel.md and media/tunnel_degeneracy.png.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from slam2d.geometry import wrap_angle
from slam2d.metrics import ate_rmse, rpe_rmse
from slam2d.tunnel import TunnelConfig, run_tunnel, simulate_tunnel, tunnel_mask

ROOT = Path(__file__).resolve().parents[1]
# key -> (run_tunnel mode, remap, display name)
MODES = {
    "wheel": ("wheel", None, "Wheel odometry only"),
    "naive": ("naive", None, "Naive ICP fusion"),
    "aware_r1": ("aware", "eigen", "Degeneracy-aware, round 1 (eigenvector remap)"),
    "aware": ("aware", "translation", "Degeneracy-aware, round 2 (axial-translation remap)"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    cfg = TunnelConfig()
    rows: list[dict[str, float | int | str]] = []
    keep: dict[str, object] = {}
    for seed in range(args.seeds):
        data = simulate_tunnel(cfg, seed)
        truth = data.true_poses
        inside = tunnel_mask(data)
        k_exit = int(np.flatnonzero(inside)[-1])
        for key, (mode, remap, name) in MODES.items():
            res = run_tunnel(data, mode, remap=remap)
            err = res.poses[:, :2] - truth[:, :2]
            head_err = np.rad2deg(wrap_angle(res.poses[:, 2] - truth[:, 2]))
            row: dict[str, float | int | str] = {
                "seed": seed,
                "method": name,
                "ate": ate_rmse(res.poses, truth),
                "rpe": rpe_rmse(res.poses, truth)[0],
                "axial_err_exit": float(err[k_exit, 0]),
                "lateral_err_exit": float(err[k_exit, 1]),
                "heading_err_exit_deg": float(head_err[k_exit]),
                "lateral_rmse_tunnel": float(np.sqrt(np.mean(err[inside, 1] ** 2))),
                "heading_rmse_tunnel_deg": float(np.sqrt(np.mean(head_err[inside] ** 2))),
                "max_axial_err_tunnel": float(np.max(np.abs(err[inside, 0]))),
                "final_err": float(np.linalg.norm(err[-1])),
            }
            if res.graph is not None:
                sx = float(np.sqrt(res.position_cov(k_exit)[0, 0]))
                row["sigma_axial_exit"] = sx
                row["norm_axial_err_exit"] = abs(float(err[k_exit, 0])) / sx
                row["degenerate_steps"] = int(res.degenerate_steps.sum())
            else:
                row["sigma_axial_exit"] = float("nan")
                row["norm_axial_err_exit"] = float("nan")
                row["degenerate_steps"] = 0
            rows.append(row)
            if seed == 0:
                keep[key] = res
        if seed == 0:
            keep["data"] = data
        print(f"seed {seed} done", flush=True)

    with (ROOT / "results" / "tunnel.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    def col(name: str, key: str) -> np.ndarray:
        return np.array([float(r[key]) for r in rows if r["method"] == name])

    n_tunnel = int(tunnel_mask(keep["data"]).sum())  # type: ignore[arg-type]
    lines = [
        f"# Degenerate tunnel: {args.seeds} seeds",
        "",
        f"{cfg.tunnel_length:.0f} m × {cfg.tunnel_width:.0f} m tunnel between two {cfg.hall_size:.0f} m halls, "
        f"{cfg.n_beams}-beam lidar, {cfg.max_range:.0f} m range, σ_r = {100 * cfg.range_sigma:.0f} cm; "
        f"{n_tunnel} of {len(keep['data'].true_poses)} poses inside the tunnel.",  # type: ignore[attr-defined]
        f"Degeneracy threshold on λ_min(JᵀJ): {cfg.degeneracy_threshold}.",
        "",
        "Mean ± std over seeds (|·| = absolute value per seed first).",
        "",
        "| Method | ATE [m] | RPE 10 steps [m] | \\|axial err\\| at tunnel exit [m] "
        "| max \\|axial err\\| in tunnel [m] | reported σ_axial at exit [m] | \\|axial err\\| / σ "
        "| final pos. err [m] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    def ms(a: np.ndarray) -> str:
        return "–" if np.all(np.isnan(a)) else f"{np.mean(a):.3f} ± {np.std(a):.3f}"

    for _, _, name in MODES.values():
        lines.append(
            f"| {name} | {ms(col(name, 'ate'))} | {ms(col(name, 'rpe'))} | {ms(np.abs(col(name, 'axial_err_exit')))} "
            f"| {ms(col(name, 'max_axial_err_tunnel'))} | {ms(col(name, 'sigma_axial_exit'))} "
            f"| {ms(col(name, 'norm_axial_err_exit'))} | {ms(col(name, 'final_err'))} |"
        )
    lines += [
        "",
        "## Lateral / longitudinal / heading error (round-1 vs round-2 degeneracy handling)",
        "",
        "| Method | \\|lateral err\\| at exit [m] | signed lateral at exit [m] | lateral RMSE in tunnel [m] "
        "| \\|axial err\\| at exit [m] | \\|heading err\\| at exit [°] | heading RMSE in tunnel [°] |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, _, name in MODES.values():
        lines.append(
            f"| {name} | {ms(np.abs(col(name, 'lateral_err_exit')))} | {ms(col(name, 'lateral_err_exit'))} "
            f"| {ms(col(name, 'lateral_rmse_tunnel'))} | {ms(np.abs(col(name, 'axial_err_exit')))} "
            f"| {ms(np.abs(col(name, 'heading_err_exit_deg')))} | {ms(col(name, 'heading_rmse_tunnel_deg'))} |"
        )
    deg = col(MODES["aware"][2], "degenerate_steps")
    lines += ["", f"Steps flagged degenerate (aware): {np.mean(deg):.1f} ± {np.std(deg):.1f} per run."]
    aware = keep["aware"]
    lam = aware.min_eigvals  # type: ignore[attr-defined]
    xs = keep["data"].true_poses[1:, 0]  # type: ignore[attr-defined]
    hall = (xs < -1) | (xs > cfg.tunnel_length + 1)
    mid = (xs > cfg.max_range + 2) & (xs < cfg.tunnel_length - cfg.max_range - 2)
    lines.append(
        f"Seed 0: λ_min median {np.median(lam[hall]):.1f} in the halls vs {np.median(lam[mid]):.2f} in the tunnel "
        f"interior (min {np.min(lam[hall]):.1f} / max {np.max(lam[mid]):.2f})."
    )
    (ROOT / "results" / "tunnel.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- plot: eigenvalue trace + axial error over x for seed 0
    data = keep["data"]
    truth = data.true_poses  # type: ignore[attr-defined]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True)
    ev = np.array([r.eigvals for r in aware.icp])  # type: ignore[attr-defined]
    for i, lab in enumerate(["λ₁ (min)", "λ₂", "λ₃"]):
        axes[0].semilogy(xs, ev[:, i], label=lab)
    axes[0].axhline(cfg.degeneracy_threshold, color="k", ls="--", lw=1, label="threshold")
    axes[0].set_ylabel(r"eigenvalues of ICP $J^\top J$")
    axes[0].legend(fontsize=8, ncol=4)
    colors = ["#888888", "#d62728", "#ff7f0e", "#2ca02c"]
    for (key, (_, _, name)), c in zip(MODES.items(), colors):
        res = keep[key]
        axes[1].plot(truth[:, 0], res.poses[:, 0] - truth[:, 0], color=c, label=name)  # type: ignore[attr-defined]
        if key != "wheel":
            axes[2].plot(truth[:, 0], res.poses[:, 1] - truth[:, 1], color=c, label=name)  # type: ignore[attr-defined]
    axes[1].set_ylabel("axial error x̂ − x [m]")
    axes[2].set_ylabel("lateral error ŷ − y [m]")
    axes[2].set_xlabel("true position along the tunnel x [m]")
    axes[1].legend(fontsize=7)
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.axvspan(0, cfg.tunnel_length, color="#ffe9a8", alpha=0.35, lw=0)
        ax.grid(alpha=0.3)
    axes[0].set_title("Tunnel section shaded; seed 0")
    fig.tight_layout()
    fig.savefig(ROOT / "media" / "tunnel_degeneracy.png", dpi=130)


if __name__ == "__main__":
    main()
