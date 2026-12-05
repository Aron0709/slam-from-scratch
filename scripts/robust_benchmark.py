"""Perceptual aliasing: ATE / RPE of plain LM vs robust back ends over the false-closure ratio.

    python scripts/robust_benchmark.py --seeds 10

    python scripts/robust_benchmark.py --seeds 10 --ratios 0.6 0.7 0.8 --tag _stress
    python scripts/robust_benchmark.py --seeds 10 --odom-sigma 0.04 0.02 0.6 --tag _highdrift

Writes results/robust_aliasing.csv, results/robust_aliasing.md and media/robust_ate_vs_outliers.png.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from slam2d.aliasing import VARIANTS, AliasConfig, build_pose_graph, dead_reckon, simulate_aliasing
from slam2d.metrics import ate_rmse, rpe_rmse
from slam2d.robust import robust_optimize

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. _stress)")
    ap.add_argument(
        "--odom-sigma",
        type=float,
        nargs=3,
        default=None,
        metavar=("FWD_M", "LAT_M", "HEAD_DEG"),
        help="override odometry noise per 1 m step (high-drift regime: 0.04 0.02 0.6)",
    )
    args = ap.parse_args()
    cfg = AliasConfig()
    if args.odom_sigma is not None:
        f, lat, h = args.odom_sigma
        cfg = replace(cfg, odom_sigma=(f, lat, float(np.deg2rad(h))))
    rows: list[dict[str, object]] = []
    for ratio in args.ratios:
        for seed in range(args.seeds):
            data = simulate_aliasing(cfg, seed=seed, outlier_ratio=ratio)
            truth = data.true_poses
            dr = dead_reckon(truth[0], data.odometry)
            is_out = data.is_outlier
            base = {"ratio": ratio, "seed": seed, "n_in": len(data.inliers), "n_out": len(data.outliers)}
            rows.append(
                {**base, "method": "Odometry only", "ate": ate_rmse(dr, truth), "rpe": rpe_rmse(dr, truth)[0]}
                | {"tp": np.nan, "fp": np.nan, "cpu_s": 0.0}
            )
            for name, (method, warm) in VARIANTS.items():
                g, idx = build_pose_graph(data)
                t0 = time.process_time()
                res = robust_optimize(g, idx, method=method, warm_start=warm)
                cpu = time.process_time() - t0
                keep = res.weights >= 0.5
                rows.append(
                    {
                        **base,
                        "method": name,
                        "ate": ate_rmse(res.poses, truth),
                        "rpe": rpe_rmse(res.poses, truth)[0],
                        "tp": int(np.sum(keep & ~is_out)),  # inlier closures kept
                        "fp": int(np.sum(keep & is_out)),  # false closures kept
                        "cpu_s": cpu,
                    }
                )
                if res.alphas:
                    rows[-1]["alpha"] = res.alphas[-1]
            print(f"ratio {ratio:.1f} seed {seed} done", flush=True)

    out_csv = ROOT / "results" / f"robust_aliasing{args.tag}.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*rows[0].keys(), "alpha"], restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    methods = ["Odometry only", *VARIANTS]

    def stat(method: str, ratio: float, key: str) -> np.ndarray:
        return np.array([float(r[key]) for r in rows if r["method"] == method and r["ratio"] == ratio])  # type: ignore[arg-type]

    lines = [
        f"# Perceptual aliasing: {args.seeds} seeds per outlier ratio",
        "",
        f"Ladder building with {cfg.n_corridors} identical {cfg.length:.0f} m corridors, {cfg.laps:.0f} laps, "
        "false loop closures between look-alike places. Odometry noise per 1 m step: "
        f"σ = ({100 * cfg.odom_sigma[0]:.0f} cm, {100 * cfg.odom_sigma[1]:.0f} cm, "
        f"{np.rad2deg(cfg.odom_sigma[2]):.1f}°).",
        "",
        "## ATE RMSE [m], median (max) over seeds",
        "",
        "| Method | " + " | ".join(f"{int(100 * r)} %" for r in args.ratios) + " |",
        "|---|" + "---|" * len(args.ratios),
    ]
    for m in methods:
        cells = []
        for r in args.ratios:
            a = stat(m, r, "ate")
            cells.append(f"{np.median(a):.2f} ({np.max(a):.2f})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "## RPE (10 steps) translation RMSE [m], median over seeds", ""]
    lines += ["| Method | " + " | ".join(f"{int(100 * r)} %" for r in args.ratios) + " |"]
    lines += ["|---|" + "---|" * len(args.ratios)]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(f"{np.median(stat(m, r, 'rpe')):.3f}" for r in args.ratios) + " |")
    lines += ["", "## Runs with ATE < 1 m (success rate)", ""]
    lines += ["| Method | " + " | ".join(f"{int(100 * r)} %" for r in args.ratios) + " |"]
    lines += ["|---|" + "---|" * len(args.ratios)]
    for m in methods:
        lines.append(
            f"| {m} | " + " | ".join(f"{np.sum(stat(m, r, 'ate') < 1.0)}/{args.seeds}" for r in args.ratios) + " |"
        )
    lines += ["", "## Closures kept (weight ≥ 0.5): inliers kept / false kept, summed over seeds", ""]
    lines += ["| Method | " + " | ".join(f"{int(100 * r)} %" for r in args.ratios) + " |"]
    lines += ["|---|" + "---|" * len(args.ratios)]
    for m in VARIANTS:
        cells = []
        for r in args.ratios:
            n_in = int(np.sum(stat(m, r, "n_in")))
            n_out = int(np.sum(stat(m, r, "n_out")))
            cells.append(f"{int(np.sum(stat(m, r, 'tp')))}/{n_in} · {int(np.sum(stat(m, r, 'fp')))}/{n_out}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines += ["", "## CPU time per solve [s], median", ""]
    lines += ["| Method | " + " | ".join(f"{int(100 * r)} %" for r in args.ratios) + " |"]
    lines += ["|---|" + "---|" * len(args.ratios)]
    for m in VARIANTS:
        lines.append(f"| {m} | " + " | ".join(f"{np.median(stat(m, r, 'cpu_s')):.2f}" for r in args.ratios) + " |")
    lines += ["", "## AEROS: fitted kernel shape α at convergence, median (min, max) over seeds", ""]
    lines += ["| Method | " + " | ".join(f"{int(100 * r)} %" for r in args.ratios) + " |"]
    lines += ["|---|" + "---|" * len(args.ratios)]
    for m in VARIANTS:
        if VARIANTS[m][0] != "aeros":
            continue
        cells = []
        for r in args.ratios:
            a = np.array([float(x["alpha"]) for x in rows if x["method"] == m and x["ratio"] == r])  # type: ignore[arg-type]
            cells.append(f"{np.median(a):.2f} ({np.min(a):.2f}, {np.max(a):.2f})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    (ROOT / "results" / f"robust_aliasing{args.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = [
        "#888888", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#1f77b4", "#2ca02c",
        "#e377c2", "#f7b6d2", "#bcbd22", "#17becf", "#9edae5",
    ]
    pct = 100 * np.asarray(args.ratios)
    for m, c in zip(methods, colors):
        for ax, key in zip(axes, ["ate", "rpe"]):
            med = np.array([np.median(stat(m, r, key)) for r in args.ratios])
            lo = np.array([np.percentile(stat(m, r, key), 25) for r in args.ratios])
            hi = np.array([np.percentile(stat(m, r, key), 75) for r in args.ratios])
            ls = "--" if m.startswith(("SC", "AEROS")) else "-"
            ax.plot(pct, med, "o" + ls, color=c, label=m, lw=2 if m == "GNC-TLS (odometry start)" else 1.3)
            ax.fill_between(pct, lo, hi, color=c, alpha=0.12)
    for ax, t in zip(axes, ["ATE RMSE [m]", "RPE (10 steps) translation [m]"]):
        ax.set_yscale("log")
        ax.set_xlabel("false loop closures [% of all closures]")
        ax.set_ylabel(t)
        ax.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=7, loc="center right")
    fig.suptitle(f"Perceptual aliasing: median and IQR over {args.seeds} seeds")
    fig.tight_layout()
    fig.savefig(ROOT / "media" / f"robust_ate_vs_outliers{args.tag}.png", dpi=130)


if __name__ == "__main__":
    main()
