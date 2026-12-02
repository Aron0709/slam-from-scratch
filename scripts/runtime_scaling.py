"""Runtime scaling of EKF-SLAM vs graph SLAM with the number of landmarks.

The route stays fixed; only the landmark density changes. Writes results/runtime_scaling.csv and
media/runtime_scaling.png. Usage: python scripts/runtime_scaling.py
"""

from __future__ import annotations

import csv
import time
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from slam2d.ekf_slam import dead_reckoning, run_ekf
from slam2d.graph_slam import build_graph
from slam2d.metrics import ate_rmse
from slam2d.simulation import SimConfig, simulate
from slam2d.viz import COLORS, style_axes

ROOT = Path(__file__).resolve().parents[1]
COUNTS = [15, 30, 60, 120, 240, 480]
REPEATS = 3


def main() -> None:
    import sys

    if "--plot-only" in sys.argv:
        with open(ROOT / "results/runtime_scaling.csv") as f:
            plot([{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)])
        return
    rows = []
    for n in COUNTS:
        ekf_t, gb_t, gs_t, obs, ate_e, ate_g = [], [], [], [], [], []
        for seed in range(REPEATS if n <= 240 else 1):
            data = simulate(replace(SimConfig(), n_landmarks=n), seed)
            obs.append(sum(len(s) for s in data.scans))
            t = time.process_time()
            e = run_ekf(data, "known")
            ekf_t.append(time.process_time() - t)
            ate_e.append(ate_rmse(e.poses, data.true_poses))
            t = time.process_time()
            dr = dead_reckoning(data.true_poses[0], data.odometry)
            g, _ = build_graph(data, dr)
            gb_t.append(time.process_time() - t)
            t = time.process_time()
            g.optimize()
            gs_t.append(time.process_time() - t)
            ate_g.append(ate_rmse(g.poses, data.true_poses))
        row = dict(
            n_landmarks=n,
            observations=float(np.mean(obs)),
            ekf_s=float(np.median(ekf_t)),
            graph_build_s=float(np.median(gb_t)),
            graph_solve_s=float(np.median(gs_t)),
            ekf_ate=float(np.mean(ate_e)),
            graph_ate=float(np.mean(ate_g)),
        )
        rows.append(row)
        print({k: round(v, 3) for k, v in row.items()}, flush=True)

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results/runtime_scaling.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows)


def plot(rows: list[dict[str, float]]) -> None:
    n = np.array([r["n_landmarks"] for r in rows])
    ekf = np.array([r["ekf_s"] for r in rows])
    gtot = np.array([r["graph_build_s"] + r["graph_solve_s"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.loglog(n, ekf, "o-", color=COLORS["EKF-SLAM"], lw=2, ms=6, label="EKF-SLAM (whole run, known IDs)")
    ax.loglog(n, gtot, "s-", color=COLORS["Graph-SLAM"], lw=2, ms=6, label="Graph-SLAM (build + LM solve)")
    # empirical exponents from a log-log fit over the three largest sizes
    for y, name in [(ekf, "EKF-SLAM"), (gtot, "Graph-SLAM")]:
        slope = float(np.polyfit(np.log(n[-3:]), np.log(y[-3:]), 1)[0])
        ax.annotate(
            f"slope ≈ {slope:.1f}",
            (n[-1], y[-1]),
            xytext=(-60, 8),
            textcoords="offset points",
            fontsize=8,
            color="#666666",
        )
        print(f"{name}: log-log slope over largest three sizes = {slope:.2f}")
    ax.set_xticks(n, [str(int(v)) for v in n])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("number of landmarks in the world", fontsize=9)
    ax.set_ylabel("CPU seconds (process time, median)", fontsize=9)
    ax.set_title("Runtime scaling, 289-step route", fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(ROOT / "media/runtime_scaling.png", dpi=150)


if __name__ == "__main__":
    main()
