"""3D MuJoCo before-vs-after GIFs for the two edge cases.

    MUJOCO_GL=egl python scripts/make_mujoco_gifs.py aliasing   # media/mujoco_aliasing.gif
    MUJOCO_GL=egl python scripts/make_mujoco_gifs.py tunnel     # media/mujoco_tunnel.gif
    MUJOCO_GL=egl python scripts/make_mujoco_gifs.py tunnel-fix # media/mujoco_tunnel_lateral_fix.gif

(On macOS leave MUJOCO_GL unset.) The robot body is played back along the *true* trajectory;
coloured markers show what each back end *believes*: its trajectory, its current pose (ghost
arrow) and the lidar map projected through its poses.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from slam2d.aliasing import AliasConfig, simulate_aliasing, solve_aliasing, wall_segments
from slam2d.geometry import Array
from slam2d.lidar import raycast, scan_points
from slam2d.metrics import ate_rmse
from slam2d.mujoco_scene import Scene, add_points, add_polyline, add_pose_marker, add_segment
from slam2d.tunnel import TunnelConfig, run_tunnel, simulate_tunnel

ROOT = Path(__file__).resolve().parents[1]
W, H, HEADER = 560, 400, 58
RED = (0.88, 0.16, 0.14, 1.0)
GREEN = (0.10, 0.65, 0.25, 1.0)
ORANGE = (0.95, 0.50, 0.05, 1.0)
TRUTH = (0.25, 0.25, 0.25, 0.9)


def font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("DejaVuSans.ttf", "Arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_BIG, F_SMALL = font(17), font(13)


def panel(img: np.ndarray, title: str, lines: list[str], color: tuple[int, int, int]) -> Image.Image:
    out = Image.new("RGB", (W, H + HEADER), (250, 250, 250))
    out.paste(Image.fromarray(img), (0, HEADER))
    d = ImageDraw.Draw(out)
    d.rectangle([0, 0, W, 5], fill=color)
    d.text((10, 9), title, fill=color, font=F_BIG)
    for n, t in enumerate(lines):
        d.text((10, 31 + 13 * n), t, fill=(40, 40, 40), font=F_SMALL)
    return out


def to_world(pose: Array, pts: Array) -> Array:
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.asarray(pts @ np.array([[c, s], [-s, c]]) + pose[:2], dtype=np.float64)


def save_gif(frames: list[Image.Image], path: Path, ms: int, hold: int) -> None:
    frames = frames + [frames[-1]] * hold
    pal = [f.convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=ms, loop=0, optimize=True)
    print(f"wrote {path.relative_to(ROOT)} ({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------- aliasing
def aliasing_gif(seed: int, ratio: float, every: int) -> None:
    cfg = AliasConfig()
    data = simulate_aliasing(cfg, seed=seed, outlier_ratio=ratio)
    truth = data.true_poses
    n = len(truth)
    scene = Scene(wall_segments(cfg), robot_scale=2.2)
    renderer = mujoco.Renderer(scene.model, H, W, max_geom=15000)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [cfg.length / 2, cfg.corridor_y(cfg.n_corridors - 1) / 2 - 1.0, 0.0]
    cam.distance, cam.elevation, cam.azimuth = 50.0, -63.0, 90.0

    # MuJoCo lidar scans (mj_multiRay) at every 4th true pose
    angles = np.linspace(-np.pi, np.pi, 48, endpoint=False)
    scan_idx = np.arange(0, n, 4)
    scans: dict[int, Array] = {}
    for k in scan_idx:
        scene.set_pose(truth[k])
        scans[int(k)] = scan_points(scene.lidar(angles, 6.0), angles)
    n_lc_out = len(data.outliers)
    variants = [("Plain least squares (LM)", "lm", RED), ("GNC-TLS (robust)", "gnc-tls", GREEN)]
    frames: list[Image.Image] = []
    steps = list(range(every, n, every)) + [n - 1]
    for k in steps:
        panels = []
        scene.set_pose(truth[k])
        for title, method, rgba in variants:
            est, w = solve_aliasing(data, method=method, poses_upto=k)
            n_in_k = sum(1 for c in data.inliers if c[1] <= k)
            out_k = [c for c in data.outliers if c[1] <= k]
            w_out = w[n_in_k:]
            renderer.update_scene(scene.data, camera=cam)
            sc = renderer.scene
            add_polyline(sc, truth[: k + 1, :2], TRUTH, 0.06, z=0.02)
            # lidar map through the estimated poses
            pts = [to_world(est[j], scans[int(j)]) for j in scan_idx if j <= k]
            if pts:
                add_points(sc, np.vstack(pts)[::2], (rgba[0], rgba[1], rgba[2], 0.55), 0.09, z=0.6)
            add_polyline(sc, est[:, :2], rgba, 0.16, z=0.08)
            accepted = 0
            for (a, b, _), wk in zip(out_k, w_out):
                if wk >= 0.5:
                    accepted += 1
                    add_segment(sc, est[a, :2], est[b, :2], (1.0, 0.55, 0.0, 0.9), 0.12, z=0.3)
            add_pose_marker(sc, est[k], rgba, 0.9, z=0.9)
            img = renderer.render()
            ate = ate_rmse(est, truth[: k + 1])
            lines = [
                f"step {k}/{n - 1}  ·  {len(out_k)} false loop closures so far ({int(100 * ratio)} % of all)",
                f"false closures used: {accepted}/{len(out_k)}  ·  ATE {ate:.2f} m",
            ]
            col = (200, 40, 35) if method == "lm" else (25, 140, 60)
            panels.append(panel(img, title, lines, col))
        frame = Image.new("RGB", (2 * W + 6, H + HEADER), (255, 255, 255))
        frame.paste(panels[0], (0, 0))
        frame.paste(panels[1], (W + 6, 0))
        frames.append(frame)
        print(f"frame step {k}", flush=True)
    del n_lc_out
    save_gif(frames, ROOT / "media" / "mujoco_aliasing.gif", ms=110, hold=18)
    frames[-1].save(ROOT / "media" / "mujoco_aliasing_final.png")


# ---------------------------------------------------------------------------- tunnel
def tunnel_gif(seed: int, every: int, fix: bool = False) -> None:
    """Naive vs degeneracy-aware fusion, or (``fix=True``) round-1 vs round-2 degeneracy handling."""
    cfg = TunnelConfig()
    data = simulate_tunnel(cfg, seed)
    truth = data.true_poses
    n = len(truth)
    if fix:
        results = {"naive": run_tunnel(data, "aware", remap="eigen"), "aware": run_tunnel(data, "aware")}
        variants = [
            ("Round 1: eigenvector remap (mixed m/rad)", "naive", ORANGE),
            ("Round 2: axial-translation remap", "aware", GREEN),
        ]
        out_name = "mujoco_tunnel_lateral_fix"
    else:
        results = {m: run_tunnel(data, m) for m in ("naive", "aware")}
        variants = [("Naive ICP fusion", "naive", RED), ("Degeneracy-aware ICP fusion", "aware", GREEN)]
        out_name = "mujoco_tunnel"
    scene = Scene(data.segments, robot_scale=1.6)
    renderer = mujoco.Renderer(scene.model, H, W, max_geom=15000)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 12.0, -76.0, 90.0
    if fix:  # look straight down so the lateral offset inside the 3 m tunnel is visible
        cam.distance, cam.elevation = 9.0, -88.0
    ray_angles = np.linspace(-np.pi, np.pi, 72, endpoint=False)
    frames: list[Image.Image] = []
    for k in list(range(1, n, every)) + [n - 1]:
        scene.set_pose(truth[k])
        ranges = scene.lidar(ray_angles, cfg.max_range)  # MuJoCo mj_multiRay lidar
        origin = scene.lidar_xy()
        cam.lookat[:] = [truth[k, 0] + 1.5, 0.0, 0.0]
        panels = []
        for title, mode, rgba in variants:
            res = results[mode]
            est = res.poses[: k + 1]
            renderer.update_scene(scene.data, camera=cam)
            sc = renderer.scene
            for a, r in zip(ray_angles[::2], ranges[::2]):
                if np.isfinite(r):
                    th = truth[k, 2] + a
                    add_segment(
                        sc, origin, origin + r * np.array([np.cos(th), np.sin(th)]), (1.0, 0.8, 0.1, 0.5), 0.015, 0.3
                    )
            add_polyline(sc, truth[: k + 1, :2], TRUTH, 0.05, z=0.02)
            # lidar map through estimated poses (only the part near the camera)
            pts = [
                to_world(est[j], data.scans[j][::4]) for j in range(0, k + 1, 2) if abs(truth[j, 0] - truth[k, 0]) < 22
            ]
            if pts:
                add_points(sc, np.vstack(pts), (rgba[0], rgba[1], rgba[2], 0.6), 0.05, z=1.22)
            add_polyline(sc, est[:, :2], rgba, 0.09, z=0.06)
            add_pose_marker(sc, est[k], (rgba[0], rgba[1], rgba[2], 0.75), 0.45, z=0.5)
            img = renderer.render()
            icp = res.icp[k - 1]
            lam = icp.eigvals[0]
            deg = lam < cfg.degeneracy_threshold
            axial = est[k, 0] - truth[k, 0]
            if fix:
                lat = est[k, 1] - truth[k, 1]
                head = np.rad2deg(np.arctan2(np.sin(est[k, 2] - truth[k, 2]), np.cos(est[k, 2] - truth[k, 2])))
                lines = [
                    f"x = {truth[k, 0]:5.1f} m  ·  λmin(JᵀJ) = {lam:6.1f}  ·  {'degenerate' if deg else 'constrained'}",
                    f"lateral error {lat:+.2f} m  ·  heading error {head:+.2f}°  ·  axial {axial:+.2f} m",
                ]
                col = (215, 110, 0) if mode == "naive" else (25, 140, 60)
                panels.append(panel(img, title, lines, col))
                continue
            if mode == "naive":
                status = "ICP solved in all 3 directions"
            else:
                status = "DEGENERATE: axis from wheel odometry" if deg else "well constrained: full ICP"
            lines = [
                f"x = {truth[k, 0]:5.1f} m  ·  λmin(JᵀJ) = {lam:6.1f}  ·  {status}",
                f"along-tunnel error {axial:+.2f} m",
            ]
            col = (200, 40, 35) if mode == "naive" else (25, 140, 60)
            panels.append(panel(img, title, lines, col))
        frame = Image.new("RGB", (2 * W + 6, H + HEADER), (255, 255, 255))
        frame.paste(panels[0], (0, 0))
        frame.paste(panels[1], (W + 6, 0))
        frames.append(frame)
        print(f"frame step {k}", flush=True)
    save_gif(frames, ROOT / "media" / f"{out_name}.gif", ms=90, hold=15)
    frames[-1].save(ROOT / "media" / f"{out_name}_final.png")
    # sanity check: MuJoCo lidar and the 2D ray caster used by the estimator agree
    scene.set_pose(truth[n // 2])
    a = scene.lidar(cfg.angles, cfg.max_range)
    b = raycast(data.segments, truth[n // 2], cfg.angles, cfg.max_range)
    ok = np.isfinite(a) & np.isfinite(b)
    print(f"mj_multiRay vs 2D raycast: median |Δr| = {np.median(np.abs(a[ok] - b[ok])) * 100:.1f} cm")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["aliasing", "tunnel", "tunnel-fix"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ratio", type=float, default=0.3)
    ap.add_argument("--every", type=int, default=0, help="render every n-th step")
    args = ap.parse_args()
    if args.which == "aliasing":
        aliasing_gif(args.seed, args.ratio, args.every or 6)
    else:
        tunnel_gif(args.seed, args.every or 3, fix=args.which == "tunnel-fix")


if __name__ == "__main__":
    main()
