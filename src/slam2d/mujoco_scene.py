"""MuJoCo 3D scenes for the edge-case demos: walls from 2D segments, a wheeled robot, a lidar
built on ``mj_multiRay``, and overlay helpers that draw trajectories / maps as marker geoms.

MuJoCo is used for geometry, ray casting and rendering only; the robot is played back
kinematically along the simulated trajectory (no contacts, no gravity).
"""

from __future__ import annotations

import mujoco
import numpy as np

from .geometry import Array

RGBA = tuple[float, float, float, float]


def build_mjcf(
    segments: Array,
    wall_height: float = 1.2,
    wall_thickness: float = 0.12,
    robot_scale: float = 1.0,
    wall_rgba: RGBA = (0.72, 0.75, 0.82, 1.0),
) -> str:
    """MJCF of the walls (one box per segment) plus a differential-drive robot with a lidar site."""
    lo = segments.reshape(-1, 2).min(axis=0) - 40.0
    hi = segments.reshape(-1, 2).max(axis=0) + 40.0
    c, half = (lo + hi) / 2, (hi - lo) / 2
    walls = []
    for n, (x0, y0, x1, y1) in enumerate(segments):
        length = float(np.hypot(x1 - x0, y1 - y0))
        yaw = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
        walls.append(
            f'<geom name="wall{n}" type="box" pos="{(x0 + x1) / 2:.4f} {(y0 + y1) / 2:.4f} {wall_height / 2:.3f}" '
            f'size="{length / 2 + wall_thickness / 2:.4f} {wall_thickness / 2:.4f} {wall_height / 2:.3f}" '
            f'euler="0 0 {yaw:.4f}" material="wall"/>'
        )
    s = robot_scale
    wr = 0.1 * s
    wall_rgba_s = " ".join(f"{v:g}" for v in wall_rgba)
    return f"""
<mujoco model="slam_edge_cases">
  <compiler angle="degree"/>
  <option gravity="0 0 0"><flag contact="disable"/></option>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/>
  </visual>
  <default>
    <default class="robot"><geom group="1"/></default>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.93 0.93 0.91" rgb2="0.86 0.86 0.84"
             width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="{half[0]:.1f} {half[1]:.1f}" reflectance="0"/>
    <material name="wall" rgba="{wall_rgba_s}"/>
  </asset>
  <worldbody>
    <light pos="{c[0]:.2f} {c[1]:.2f} 40" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" type="plane" pos="{c[0]:.3f} {c[1]:.3f} 0" size="{half[0]:.2f} {half[1]:.2f} 0.1"
          material="floor"/>
    {chr(10).join(walls)}
    <body name="robot" pos="0 0 {wr:.3f}" childclass="robot">
      <freejoint name="robot_free"/>
      <geom type="box" size="{0.3 * s:.3f} {0.2 * s:.3f} {0.07 * s:.3f}" pos="0 0 {0.05 * s:.3f}"
            rgba="0.15 0.35 0.75 1"/>
      <geom type="sphere" size="{0.05 * s:.3f}" pos="{-0.22 * s:.3f} 0 {-0.05 * s:.3f}" rgba="0.2 0.2 0.2 1"/>
      <body name="lidar" pos="0 0 {0.17 * s:.3f}">
        <geom type="cylinder" size="{0.07 * s:.3f} {0.05 * s:.3f}" rgba="0.1 0.1 0.1 1"/>
        <site name="lidar" pos="0 0 0" size="0.01"/>
      </body>
      <body name="wheel_l" pos="0 {0.24 * s:.3f} 0">
        <joint name="wheel_l" type="hinge" axis="0 1 0"/>
        <geom type="cylinder" size="{wr:.3f} {0.03 * s:.3f}" euler="90 0 0" rgba="0.1 0.1 0.1 1"/>
        <geom type="box" size="{0.07 * s:.3f} {0.032 * s:.3f} {0.015 * s:.3f}" rgba="0.9 0.6 0.1 1"/>
      </body>
      <body name="wheel_r" pos="0 {-0.24 * s:.3f} 0">
        <joint name="wheel_r" type="hinge" axis="0 1 0"/>
        <geom type="cylinder" size="{wr:.3f} {0.03 * s:.3f}" euler="90 0 0" rgba="0.1 0.1 0.1 1"/>
        <geom type="box" size="{0.07 * s:.3f} {0.032 * s:.3f} {0.015 * s:.3f}" rgba="0.9 0.6 0.1 1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class Scene:
    """MuJoCo model/data for a wall world with a kinematically driven robot and a lidar."""

    def __init__(self, segments: Array, robot_scale: float = 1.0, wall_thickness: float = 0.12) -> None:
        self.robot_scale = robot_scale
        self.model = mujoco.MjModel.from_xml_string(
            build_mjcf(segments, robot_scale=robot_scale, wall_thickness=wall_thickness)
        )
        self.data = mujoco.MjData(self.model)
        self.robot_body = self.model.body("robot").id
        self.lidar_site = self.model.site("lidar").id
        self._wheel_angle = 0.0
        self._last_xy: Array | None = None

    def set_pose(self, pose: Array) -> None:
        x, y, th = (float(v) for v in pose)
        if self._last_xy is not None:
            self._wheel_angle += float(np.hypot(x - self._last_xy[0], y - self._last_xy[1])) / (0.1 * self.robot_scale)
        self._last_xy = np.array([x, y])
        q = self.data.qpos
        q[:3] = [x, y, 0.1 * self.robot_scale]
        q[3:7] = [np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)]
        q[7] = q[8] = self._wheel_angle
        mujoco.mj_forward(self.model, self.data)

    def lidar(self, angles: Array, max_range: float) -> Array:
        """Planar scan from the lidar site via ``mj_multiRay``; returns ranges (inf = no return)."""
        pnt = np.array(self.data.site_xpos[self.lidar_site], dtype=np.float64)
        R = self.data.site_xmat[self.lidar_site].reshape(3, 3)
        heading = float(np.arctan2(R[1, 0], R[0, 0]))
        th = heading + np.asarray(angles, dtype=np.float64)
        vec = np.c_[np.cos(th), np.sin(th), np.zeros_like(th)].ravel()
        n = len(th)
        geomid = np.zeros(n, dtype=np.int32)
        dist = np.zeros(n, dtype=np.float64)
        # robot geoms live in group 1; the lidar only sees group 0 (walls, floor)
        groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        args = (self.model, self.data, pnt, vec, groups, 1, self.robot_body, geomid, dist)
        try:  # MuJoCo >= 3.3 takes an optional normal output before nray
            mujoco.mj_multiRay(*args, None, n, max_range)
        except TypeError:  # older MuJoCo 3.x signature
            mujoco.mj_multiRay(*args, n, max_range)
        return np.asarray(np.where((dist >= 0) & (dist <= max_range), dist, np.inf), dtype=np.float64)

    def lidar_xy(self) -> Array:
        """World xy of the lidar site (the ray origin)."""
        return np.array(self.data.site_xpos[self.lidar_site][:2], dtype=np.float64)


# ---------------------------------------------------------------------- overlay helpers
def _add_geom(scene: mujoco.MjvScene) -> mujoco.MjvGeom | None:
    if scene.ngeom >= scene.maxgeom:
        return None
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    return g


def add_polyline(scene: mujoco.MjvScene, xy: Array, rgba: RGBA, width: float = 0.05, z: float = 0.03) -> None:
    """Capsule segments through ``xy`` (N, 2) at height ``z``."""
    rgba32 = np.array(rgba, dtype=np.float32)
    for a, b in zip(xy[:-1], xy[1:]):
        if np.hypot(*(b - a)) < 1e-6:
            continue
        add_segment(scene, a, b, rgba32, width, z)


def add_segment(
    scene: mujoco.MjvScene, a: Array, b: Array, rgba: RGBA | np.ndarray, width: float = 0.05, z: float = 0.03
) -> None:
    g = _add_geom(scene)
    if g is None:
        return
    rgba32 = np.asarray(rgba, dtype=np.float32)
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba32)
    mujoco.mjv_connector(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        width,
        np.array([a[0], a[1], z], dtype=np.float64),
        np.array([b[0], b[1], z], dtype=np.float64),
    )


def add_points(scene: mujoco.MjvScene, xy: Array, rgba: RGBA, size: float = 0.06, z: float = 0.05) -> None:
    rgba32 = np.array(rgba, dtype=np.float32)
    for p in xy:
        g = _add_geom(scene)
        if g is None:
            return
        mujoco.mjv_initGeom(
            g,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([size, size, size]),
            np.array([p[0], p[1], z], dtype=np.float64),
            np.eye(3).ravel(),
            rgba32,
        )


def add_pose_marker(
    scene: mujoco.MjvScene, pose: Array, rgba: RGBA, size: float = 0.35, z: float = 0.25, label: str = ""
) -> None:
    """A flat arrow-like box marking an estimated pose (ghost robot)."""
    g = _add_geom(scene)
    if g is None:
        return
    c, s = np.cos(pose[2]), np.sin(pose[2])
    mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).ravel()
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.array([size, 0.6 * size, 0.12 * size]),
        np.array([pose[0], pose[1], z], dtype=np.float64),
        mat,
        np.array(rgba, dtype=np.float32),
    )
    if label:
        g.label = label
    tip = np.array([pose[0] + c * 1.6 * size, pose[1] + s * 1.6 * size])
    add_segment(scene, pose[:2], tip, rgba, width=0.25 * size, z=z)
