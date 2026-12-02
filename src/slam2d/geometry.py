"""SE(2) geometry and the range-bearing sensor model, with analytic Jacobians.

Pose convention: ``(x, y, theta)``. ``compose(a, b)`` is ``a ⊕ b`` (``b`` expressed
in the frame of ``a``); ``between(a, b)`` is ``a⁻¹ ⊕ b``.
"""

from __future__ import annotations

from typing import overload

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@overload
def wrap_angle(a: float) -> float: ...
@overload
def wrap_angle(a: Array) -> Array: ...
def wrap_angle(a: Array | float) -> Array | float:
    """Wrap angle(s) to [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def rot(theta: float) -> Array:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def compose(a: Array, b: Array) -> Array:
    """Pose composition a ⊕ b."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap_angle(float(a[2] + b[2]))])


def compose_jacobians(a: Array, b: Array) -> tuple[Array, Array]:
    """Jacobians of ``compose(a, b)`` w.r.t. ``a`` and ``b``."""
    c, s = np.cos(a[2]), np.sin(a[2])
    ja = np.array(
        [
            [1.0, 0.0, -s * b[0] - c * b[1]],
            [0.0, 1.0, c * b[0] - s * b[1]],
            [0.0, 0.0, 1.0],
        ]
    )
    jb = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return ja, jb


def between(a: Array, b: Array) -> Array:
    """Relative pose a⁻¹ ⊕ b (pose b expressed in the frame of a)."""
    c, s = np.cos(a[2]), np.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap_angle(float(b[2] - a[2]))])


def range_bearing(pose: Array, lm: Array) -> Array:
    """Predicted measurement (range, bearing) of landmark ``lm`` from ``pose``."""
    dx, dy = lm[0] - pose[0], lm[1] - pose[1]
    return np.array([np.hypot(dx, dy), wrap_angle(float(np.arctan2(dy, dx) - pose[2]))])


def range_bearing_jacobians(pose: Array, lm: Array) -> tuple[Array, Array]:
    """Jacobians of :func:`range_bearing` w.r.t. the pose (2x3) and the landmark (2x2)."""
    dx, dy = lm[0] - pose[0], lm[1] - pose[1]
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    hl = np.array([[dx / r, dy / r], [-dy / q, dx / q]])
    hp = np.array([[-dx / r, -dy / r, 0.0], [dy / q, -dx / q, -1.0]])
    return hp, hl


def inverse_range_bearing(pose: Array, z: Array) -> tuple[Array, Array, Array]:
    """Landmark position from a measurement, plus Jacobians w.r.t. pose (2x3) and z (2x2)."""
    r, b = z
    a = pose[2] + b
    c, s = np.cos(a), np.sin(a)
    lm = np.array([pose[0] + r * c, pose[1] + r * s])
    gp = np.array([[1.0, 0.0, -r * s], [0.0, 1.0, r * c]])
    gz = np.array([[c, -r * s], [s, r * c]])
    return lm, gp, gz
