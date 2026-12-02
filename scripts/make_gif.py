"""Render media/slam_demo.gif: EKF-SLAM (left) vs incremental Graph-SLAM (right) on one seed.

Usage: python scripts/make_gif.py --seed 0 --every 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Wedge

from slam2d.ekf_slam import EKFSLAM, dead_reckoning
from slam2d.geometry import compose
from slam2d.graph_slam import build_graph
from slam2d.simulation import SimConfig, simulate
from slam2d.viz import COLORS, cov_ellipse, style_axes

ROOT = Path(__file__).resolve().parents[1]


def first_loop_closure(data_scans: list, min_gap: int = 100) -> int:  # type: ignore[type-arg]
    first_seen: dict[int, int] = {}
    for k, scan in enumerate(data_scans):
        for lid in scan.ids:
            lid = int(lid)
            if lid in first_seen and k - first_seen[lid] > min_gap:
                return k
            first_seen.setdefault(lid, k)
    return -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "media/slam_demo.gif"))
    ap.add_argument("--frame-png", default=str(ROOT / "media/slam_demo_frame.png"))
    args = ap.parse_args()

    data = simulate(SimConfig(), args.seed)
    cfg = data.config
    T = data.n_steps
    dr = dead_reckoning(data.true_poses[0], data.odometry)
    lc_step = first_loop_closure(data.scans)
    steps = list(range(0, T + 1, args.every))
    if steps[-1] != T:
        steps.append(T)
    if lc_step > 0 and lc_step not in steps:
        steps = sorted(steps + [lc_step - 1, lc_step])

    # ---------------------------------------------------------- precompute estimates per frame
    ekf = EKFSLAM(cfg.odom_cov, cfg.meas_cov, data.true_poses[0])
    ekf.correct(data.scans[0].ids, data.scans[0].z)
    ekf_traj = [ekf.pose]
    frames = []
    g_poses = data.true_poses[:1].copy()
    g_lms: dict[int, np.ndarray] = {}
    k_done = 0
    for k in steps:
        while k_done < k:
            ekf.step(data.odometry[k_done], data.scans[k_done + 1].ids, data.scans[k_done + 1].z)
            ekf_traj.append(ekf.pose)
            k_done += 1
        ekf_frame = dict(
            traj=np.array(ekf_traj),
            pose_cov=ekf.pose_cov,
            lms=ekf.landmarks(),
            lm_covs=[ekf.landmark_cov(i) for i in range(ekf.n)],
        )
        # graph: warm start from the previous solution, extend new poses with odometry
        init = list(g_poses)
        while len(init) < k + 1:
            init.append(compose(init[-1], data.odometry[len(init) - 1]))
        g, ids = build_graph(data, np.array(init), upto=k, init_landmarks=g_lms)
        if k > 0:
            g.optimize(max_iter=15)
        g_poses = g.poses.copy()
        g_lms = {lid: g.landmarks[i].copy() for i, lid in enumerate(ids)}
        marg = g.marginals(poses=[k], landmarks=list(range(len(ids)))) if k > 0 else {}
        graph_frame = dict(
            traj=g.poses.copy(),
            pose_cov=marg["poses"][0] if k > 0 else np.zeros((3, 3)),
            lms=g.landmarks.copy(),
            lm_covs=list(marg["landmarks"]) if k > 0 and len(ids) else [],
        )
        frames.append((k, ekf_frame, graph_frame))
        print(f"frame step {k}/{T}", end="\r", flush=True)
    print()

    # ---------------------------------------------------------- draw
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    lm = data.landmarks
    pad = 2.0
    xlim = (
        min(lm[:, 0].min(), data.true_poses[:, 0].min()) - pad,
        max(lm[:, 0].max(), data.true_poses[:, 0].max()) + pad,
    )
    ylim = (
        min(lm[:, 1].min(), data.true_poses[:, 1].min()) - pad,
        max(lm[:, 1].max(), data.true_poses[:, 1].max()) + pad,
    )
    titles = ["EKF-SLAM (filter: only the current pose is corrected)", "Graph-SLAM (re-optimises the whole trajectory)"]
    est_color = [COLORS["EKF-SLAM"], COLORS["Graph-SLAM"]]

    hold = 12
    seq = list(range(len(frames))) + [len(frames) - 1] * hold
    lc_frame = next((i for i, f in enumerate(frames) if f[0] >= lc_step), -1)

    def draw(fi: int) -> None:
        k, ef, gf = frames[fi]
        for p, (ax, fr) in enumerate(zip(axes, (ef, gf))):
            ax.clear()
            style_axes(ax)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            ax.set_title(titles[p], fontsize=9.5, loc="left")
            ax.plot(lm[:, 0], lm[:, 1], "+", color="#9c9c9c", ms=5, mew=1, zorder=1)
            ax.plot(
                data.true_poses[: k + 1, 0],
                data.true_poses[: k + 1, 1],
                color=COLORS["truth"],
                lw=1.4,
                label="ground truth",
                zorder=2,
            )
            ax.plot(
                dr[: k + 1, 0],
                dr[: k + 1, 1],
                "--",
                color=COLORS["Dead reckoning"],
                lw=1.2,
                label="dead reckoning",
                zorder=2,
            )
            tr = fr["traj"]
            ax.plot(tr[:, 0], tr[:, 1], color=est_color[p], lw=1.8, label="estimate", zorder=3)
            for m, c in zip(fr["lms"], fr["lm_covs"]):
                ax.add_patch(cov_ellipse(m, c, 3.0, color=est_color[p], lw=0.8, alpha=0.8))
            if len(fr["lms"]):
                ax.plot(fr["lms"][:, 0], fr["lms"][:, 1], ".", color=est_color[p], ms=4, zorder=4)
            pose = tr[-1]
            if k > 0:
                ax.add_patch(cov_ellipse(pose, fr["pose_cov"], 3.0, color="#191919", lw=1.2))
            ax.add_patch(
                Wedge(
                    (pose[0], pose[1]),
                    cfg.max_range,
                    np.degrees(pose[2] - cfg.fov / 2),
                    np.degrees(pose[2] + cfg.fov / 2),
                    color=est_color[p],
                    alpha=0.08,
                    lw=0,
                )
            )
            ax.plot(*pose[:2], "o", color=est_color[p], ms=6, mec="white", zorder=5)
            # measurement rays from the estimated pose
            scan = data.scans[k]
            for z in scan.z:
                e = pose[:2] + z[0] * np.array([np.cos(pose[2] + z[1]), np.sin(pose[2] + z[1])])
                ax.plot([pose[0], e[0]], [pose[1], e[1]], color=est_color[p], lw=0.5, alpha=0.6)
            if 0 <= lc_frame <= fi < lc_frame + 10:
                ax.text(
                    0.5,
                    0.52,
                    "loop closure!",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    fontsize=14,
                    color="#191919",
                    weight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9c9c9c", alpha=0.9),
                )
        fig.suptitle(f"step {k}/{T}   ·   ellipses = 3σ", fontsize=9, color="#666666", x=0.99, ha="right")

    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=COLORS["truth"], lw=1.4, label="ground truth"),
        Line2D([], [], color=COLORS["Dead reckoning"], lw=1.2, ls="--", label="dead reckoning (odometry only)"),
        Line2D([], [], color=COLORS["EKF-SLAM"], lw=1.8, label="EKF-SLAM estimate"),
        Line2D([], [], color=COLORS["Graph-SLAM"], lw=1.8, label="Graph-SLAM estimate"),
        Line2D([], [], color="#9c9c9c", marker="+", ls="", label="true landmarks"),
    ]
    fig.legend(handles=handles, loc="lower center", ncols=5, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.1, wspace=0.12)
    anim = FuncAnimation(fig, lambda i: draw(seq[i]), frames=len(seq), interval=90)
    anim.save(args.out, writer=PillowWriter(fps=11), dpi=90)
    # save two inspection frames: right after the loop closure and the final one
    for idx, suffix in [(lc_frame + 1, "_loop"), (len(frames) - 1, "")]:
        draw(idx)
        fig.savefig(args.frame_png.replace(".png", f"{suffix}.png"), dpi=100)
    if lc_frame > 0:
        draw(lc_frame - 1)
        fig.savefig(args.frame_png.replace(".png", "_before_loop.png"), dpi=100)
    print("loop closure at step", lc_step, "-> saved", args.out)


if __name__ == "__main__":
    main()
