import numpy as np
import pytest

from slam2d.geometry import (
    between,
    compose,
    compose_jacobians,
    inverse_range_bearing,
    range_bearing,
    range_bearing_jacobians,
    wrap_angle,
)


def numerical_jacobian(f, x, eps=1e-6):
    fx = f(x)
    J = np.zeros((len(fx), len(x)))
    for i in range(len(x)):
        dx = np.zeros_like(x)
        dx[i] = eps
        d = f(x + dx) - f(x - dx)
        if len(fx) == 3:
            d[2] = wrap_angle(d[2])
        J[:, i] = d / (2 * eps)
    return J


def test_wrap_angle():
    assert wrap_angle(3 * np.pi) == pytest.approx(-np.pi)
    np.testing.assert_allclose(wrap_angle(np.array([0.1, 2 * np.pi + 0.1])), [0.1, 0.1])


def test_compose_between_inverse():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.normal(size=3)
        b = rng.normal(size=3)
        c = compose(a, b)
        np.testing.assert_allclose(between(a, c), np.r_[b[:2], wrap_angle(b[2])], atol=1e-12)


def test_compose_jacobians_match_numerical():
    a, b = np.array([1.0, -2.0, 0.7]), np.array([0.5, 0.2, -0.3])
    ja, jb = compose_jacobians(a, b)
    np.testing.assert_allclose(ja, numerical_jacobian(lambda x: compose(x, b), a), atol=1e-6)
    np.testing.assert_allclose(jb, numerical_jacobian(lambda x: compose(a, x), b), atol=1e-6)


def test_range_bearing_roundtrip_and_jacobians():
    pose, lm = np.array([1.0, 2.0, 0.4]), np.array([4.0, 6.0])
    z = range_bearing(pose, lm)
    assert z[0] == pytest.approx(5.0)
    lm2, gp, gz = inverse_range_bearing(pose, z)
    np.testing.assert_allclose(lm2, lm, atol=1e-12)
    hp, hl = range_bearing_jacobians(pose, lm)
    np.testing.assert_allclose(hp, numerical_jacobian(lambda x: range_bearing(x, lm), pose), atol=1e-6)
    np.testing.assert_allclose(hl, numerical_jacobian(lambda x: range_bearing(pose, x), lm), atol=1e-6)
    np.testing.assert_allclose(gp, numerical_jacobian(lambda x: inverse_range_bearing(x, z)[0], pose), atol=1e-6)
    np.testing.assert_allclose(gz, numerical_jacobian(lambda x: inverse_range_bearing(pose, x)[0], z), atol=1e-6)
