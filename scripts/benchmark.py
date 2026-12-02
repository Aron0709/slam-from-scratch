"""Monte-Carlo comparison of all methods over N seeded runs.

Writes results/benchmark.csv, results/benchmark_summary.md, results/nees.npz and plots in media/.
Usage: python scripts/benchmark.py --runs 30
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from slam2d.ekf_slam import dead_reckoning, run_ekf
from slam2d.graph_slam import run_graph_slam
from slam2d.metrics import (
    ate_rmse,
    ate_rmse_aligned,
    dead_reckoning_map,
    landmark_rmse,
    nees_bounds,
    pose_nees,
)
from slam2d.simulation import SimConfig, simulate
from slam2d.viz import COLORS, style_axes

ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    "Dead reckoning",
    "EKF-SLAM",
    "EKF-SLAM (NN)",
    "EKF-SLAM (JCBB)",
    "Graph-SLAM",
    "Pose graph (loop closures)",
]


def run_seed(seed: int) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    data = simulate(SimConfig(), seed)
    truth = data.true_poses
    rows: list[dict[str, object]] = []
    nees: dict[str, np.ndarray] = {}

    def record(
        name: str, poses: np.ndarray, lms: np.ndarray | None, ids: list[int] | None, secs: float, **extra: object
    ) -> None:
        rows.append(
            dict(
                seed=seed,
                method=name,
                ate=ate_rmse(poses, truth),
                ate_aligned=ate_rmse_aligned(poses, truth),
                final_pos_err=float(np.linalg.norm(poses[-1, :2] - truth[-1, :2])),
                lm_rmse=landmark_rmse(lms, ids, data.landmarks) if lms is not None and ids is not None else np.nan,
                n_landmarks=len(ids) if ids is not None else 0,
                seconds=secs,
                **extra,
            )
        )

    t = time.process_time()
    dr = dead_reckoning(truth[0], data.odometry)
    secs = time.process_time() - t
    m, ids = dead_reckoning_map(data, dr)
    record("Dead reckoning", dr, m, ids, secs)

    for name, assoc in [("EKF-SLAM", "known"), ("EKF-SLAM (NN)", "nn"), ("EKF-SLAM (JCBB)", "jcbb")]:
        t = time.process_time()
        e = run_ekf(data, assoc)
        secs = time.process_time() - t
        st = e.filt.stats
        record(
            name,
            e.poses,
            e.landmarks,
            e.landmark_ids,
            secs,
            da_accuracy=st.accuracy if assoc != "known" else 1.0,
            da_rejected=st.rejected,
        )
        nees[name] = pose_nees(e.poses[1:], e.pose_covs[1:], truth[1:])

    t = time.process_time()
    g = run_graph_slam(data, dr, use_landmarks=True)
    secs = time.process_time() - t
    record("Graph-SLAM", g.poses, g.landmarks, g.landmark_ids, secs, iterations=g.opt.iterations)
    marg = g.graph.marginals(poses=list(range(1, len(g.poses))))["poses"]
    nees["Graph-SLAM"] = pose_nees(g.poses[1:], marg, truth[1:])

    t = time.process_time()
    pg = run_graph_slam(data, dr, use_landmarks=False, use_loop_closures=True)
    secs = time.process_time() - t
    record(
        "Pose graph (loop closures)",
        pg.poses,
        None,
        None,
        secs,
        iterations=pg.opt.iterations,
        n_loop_closures=len(data.loop_closures),
    )
    return rows, nees


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    args = ap.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "media").mkdir(exist_ok=True)

    all_rows: list[dict[str, object]] = []
    nees_all: dict[str, list[np.ndarray]] = {}
    t0 = time.perf_counter()
    for seed in range(args.runs):
        rows, nees = run_seed(seed)
        all_rows += rows
        for k, v in nees.items():
            nees_all.setdefault(k, []).append(v)
        print(f"seed {seed:2d} done ({time.perf_counter() - t0:.1f} s)", flush=True)

    keys = list(dict.fromkeys(k for r in all_rows for k in r))
    with open(ROOT / "results/benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)

    # ------------------------------------------------------------ summary table
    def col(method: str, key: str) -> np.ndarray:
        return np.array([float(r.get(key, np.nan)) for r in all_rows if r["method"] == method])  # type: ignore[arg-type]

    lines = [
        f"Monte-Carlo runs: {args.runs} seeds (0..{args.runs - 1}), mean ± std (median in brackets)\n",
        "| Method | ATE RMSE [m] | ATE aligned [m] | Final pos. err [m] | Landmark RMSE [m] | #landmarks "
        "| DA accuracy | CPU time / run [ms] |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def fmt(a: np.ndarray, p: int = 2) -> str:
        a = a[~np.isnan(a)]
        if len(a) == 0:
            return "–"
        return f"{a.mean():.{p}f} ± {a.std():.{p}f} ({np.median(a):.{p}f})"

    for mth in METHODS:
        da = col(mth, "da_accuracy")
        lines.append(
            f"| {mth} | {fmt(col(mth, 'ate'))} | {fmt(col(mth, 'ate_aligned'))} | {fmt(col(mth, 'final_pos_err'))} | "
            f"{fmt(col(mth, 'lm_rmse'))} | {col(mth, 'n_landmarks').mean():.1f} | "
            f"{(f'{100 * np.nanmean(da):.1f} %' if not np.all(np.isnan(da)) else '–')} | "
            f"{1000 * col(mth, 'seconds').mean():.0f} |"
        )
    lo, hi = nees_bounds(3, args.runs)
    lines.append("")
    lines.append(f"Pose NEES (3 DoF), averaged over runs and time; 95% band for the run-average: [{lo:.2f}, {hi:.2f}]")
    for k, v in nees_all.items():
        arr = np.array(v)
        avg = arr.mean(axis=0)
        frac = np.mean((avg >= lo) & (avg <= hi))
        lines.append(f"- {k}: mean NEES {avg.mean():.2f}, time steps inside band {100 * frac:.0f} %")
    it = col("Graph-SLAM", "iterations")
    lines.append(f"\nGraph-SLAM LM iterations: mean {it.mean():.1f}, max {it.max():.0f}")
    lc = col("Pose graph (loop closures)", "n_loop_closures")
    lines.append(f"Loop-closure edges per run: mean {lc.mean():.1f}")
    summary = "\n".join(lines)
    (ROOT / "results/benchmark_summary.md").write_text(summary + "\n")
    np.savez(ROOT / "results/nees.npz", **{k: np.array(v) for k, v in nees_all.items()})
    print(summary)

    # ------------------------------------------------------------ plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    short = {
        "Dead reckoning": "Dead\nreckoning",
        "EKF-SLAM": "EKF\n(known IDs)",
        "EKF-SLAM (NN)": "EKF\n(NN gate)",
        "EKF-SLAM (JCBB)": "EKF\n(JCBB)",
        "Graph-SLAM": "Graph-SLAM\n(landmarks)",
        "Pose graph (loop closures)": "Pose graph\n(loop clos.)",
    }
    for ax, key, title in [
        (axes[0], "ate", "Trajectory error (ATE RMSE)"),
        (axes[1], "lm_rmse", "Map error (landmark RMSE)"),
    ]:
        meths = [m for m in METHODS if not np.all(np.isnan(col(m, key)))]
        data = [col(m, key) for m in meths]
        bp = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.55,
            medianprops=dict(color="#191919", linewidth=1.5),
            flierprops=dict(marker="o", markersize=4, markerfacecolor="#9c9c9c", markeredgecolor="none"),
        )
        for patch, m in zip(bp["boxes"], meths):
            patch.set_facecolor(COLORS[m])
            patch.set_alpha(0.85)
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(meths) + 1), [short[m] for m in meths], fontsize=8)
        ax.set_yscale("log")
        ax.set_yticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel("metres (log scale)", fontsize=9, color="#666666")
        ax.set_title(title, fontsize=11, loc="left")
        style_axes(ax)
    fig.suptitle(f"{args.runs} seeded Monte-Carlo runs", fontsize=9, color="#666666", x=0.99, ha="right")
    fig.tight_layout()
    fig.savefig(ROOT / "media/benchmark_boxplot.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k in ["EKF-SLAM", "Graph-SLAM"]:
        avg = np.array(nees_all[k]).mean(axis=0)
        ax.plot(np.arange(1, len(avg) + 1), avg, color=COLORS[k], lw=1.6, label=f"{k} (mean {avg.mean():.1f})")
    ax.axhspan(lo, hi, color="#9c9c9c", alpha=0.25, lw=0, label=f"95% consistency band ({args.runs} runs)")
    ax.axhline(3, color="#666666", lw=0.8, ls="--")
    ax.set_xlabel("time step", fontsize=9)
    ax.set_ylabel("average pose NEES", fontsize=9)
    ax.set_title("Filter consistency: pose NEES (ideal = 3)", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(ROOT / "media/nees.png", dpi=150)
    print(f"total {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
