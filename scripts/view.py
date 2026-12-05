"""Live MuJoCo viewer: drive the robot through the aliasing corridors or the featureless tunnel.

    python scripts/view.py --scene tunnel          # Linux / Windows
    mjpython scripts/view.py --scene aliasing      # macOS (launch_passive needs mjpython)

The robot is moved kinematically along the simulated ground-truth path (same world and seed as
the benchmarks). Every frame casts the planar lidar with ``mj_multiRay`` and draws the rays, the
true path (grey) and the back end's estimate (green: round-2 degeneracy-aware fusion in the tunnel,
GNC-TLS in the aliasing building; red: plain least squares / naive fusion for comparison).
Close the window or press Ctrl+C to stop. ``--loops 0`` repeats forever.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from slam2d.aliasing import AliasConfig, simulate_aliasing, solve_aliasing, wall_segments
from slam2d.geometry import Array
from slam2d.mujoco_scene import Scene, add_polyline, add_pose_marker, add_segment
from slam2d.tunnel import TunnelConfig, run_tunnel, simulate_tunnel

GREY = (0.25, 0.25, 0.25, 0.9)
GREEN = (0.10, 0.65, 0.25, 1.0)
RED = (0.88, 0.16, 0.14, 1.0)
RAY = (1.0, 0.8, 0.1, 0.5)


def prepare(scene_name: str, seed: int, ratio: float) -> tuple[Array, Array, Array, Array, float]:
    """(wall segments, true poses, good estimate, bad estimate, lidar range) for a scene."""
    if scene_name == "tunnel":
        tcfg = TunnelConfig()
        data = simulate_tunnel(tcfg, seed)
        good = run_tunnel(data, "aware").poses
        bad = run_tunnel(data, "naive").poses
        return data.segments, data.true_poses, good, bad, tcfg.max_range
    acfg = AliasConfig()
    adata = simulate_aliasing(acfg, seed=seed, outlier_ratio=ratio)
    good, _ = solve_aliasing(adata, method="gnc-tls", warm_start="odometry")
    bad, _ = solve_aliasing(adata, method="lm", warm_start="ls")
    return wall_segments(acfg), adata.true_poses, good, bad, 6.0


def interpolate(poses: Array, t: float) -> Array:
    """Pose at fractional index ``t`` (linear in x, y; shortest-arc in θ)."""
    k = min(int(np.floor(t)), len(poses) - 2)
    a, b, f = poses[k], poses[k + 1], t - k
    dth = float(np.arctan2(np.sin(b[2] - a[2]), np.cos(b[2] - a[2])))
    return np.array([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * dth])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", choices=["tunnel", "aliasing"], default="tunnel")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratio", type=float, default=0.3, help="false loop-closure share (aliasing scene)")
    ap.add_argument("--speed", type=float, default=4.0, help="poses per second")
    ap.add_argument("--loops", type=int, default=1, help="drives through the scene (0 = forever)")
    ap.add_argument("--no-estimate", action="store_true", help="hide the estimated trajectories")
    args = ap.parse_args()

    print(f"preparing the {args.scene} scene (simulation + back ends)...", flush=True)
    segs, truth, good, bad, max_range = prepare(args.scene, args.seed, args.ratio)
    scene = Scene(segs, robot_scale=1.6 if args.scene == "tunnel" else 2.2)
    angles = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    n = len(truth)

    with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
        viewer.cam.distance = 14.0 if args.scene == "tunnel" else 30.0
        viewer.cam.elevation = -60.0
        viewer.cam.azimuth = 90.0
        loop = 0
        t, t_last = 0.0, time.perf_counter()
        while viewer.is_running():
            now = time.perf_counter()
            t += (now - t_last) * args.speed
            t_last = now
            if t >= n - 1:
                loop += 1
                if args.loops and loop >= args.loops:
                    break
                t = 0.0
                scene._last_xy = None
            pose = interpolate(truth, t)
            scene.set_pose(pose)
            ranges = scene.lidar(angles, max_range)
            origin = scene.lidar_xy()
            k = int(t)

            scn = viewer.user_scn
            scn.ngeom = 0
            for a, r in zip(angles, ranges):
                if np.isfinite(r):
                    th = pose[2] + a
                    add_segment(scn, origin, origin + r * np.array([np.cos(th), np.sin(th)]), RAY, 0.015, 0.3)
            add_polyline(scn, truth[: k + 1, :2], GREY, 0.05, z=0.02)
            if not args.no_estimate:
                add_polyline(scn, bad[: k + 1, :2], RED, 0.06, z=0.05)
                add_polyline(scn, good[: k + 1, :2], GREEN, 0.08, z=0.08)
                add_pose_marker(scn, good[k], (0.10, 0.65, 0.25, 0.75), 0.45, z=0.5)
            viewer.cam.lookat[:] = [pose[0], pose[1], 0.0]
            viewer.sync()
            time.sleep(1.0 / 60.0)


if __name__ == "__main__":
    main()
