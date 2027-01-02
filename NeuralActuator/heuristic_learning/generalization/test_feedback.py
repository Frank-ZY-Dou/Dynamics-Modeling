"""Check command grouping, calibration, static force signs and missing-level support."""

from __future__ import annotations

import numpy as np
import pytest
from calibration import SCALE, fixed, invert, regress
from feedback import partition
from splits import FOLDS, retained, suite_of

# isort: split
from equations import Signals, gravity_coefficients, project
from observer import trace
from protocol import configuration, simulator


@pytest.mark.parametrize("fold", FOLDS)
def test_partition(fold: str) -> None:
    rows = retained(fold)
    result = partition(rows, suite_of(fold))
    for assigned in result.values():
        assert set(assigned) == {r.key for r in rows}
    assert result["groups"] != result["repetitions"]
    with pytest.raises(ValueError):
        partition(rows + rows[-1:], suite_of(fold))


def test_scalar_recovery_regularization() -> None:
    t = np.zeros((24, 4))
    t[:, 1:] = np.random.default_rng(42).normal(size=(24, 3))
    gain = regress(np.ones((len(t), 4, 1)), t, t * 0.7)
    np.testing.assert_allclose(gain[0], SCALE)
    np.testing.assert_allclose(gain[1:], (0.7 + 0.01 * SCALE) / 1.01)
    np.testing.assert_allclose(regress(np.ones_like(t[:, :, None]), t, t * SCALE), SCALE)
    with pytest.raises(ValueError):
        regress(np.ones((3, 3, 1)), t, t * 0.7)


def test_static_inverse_all_axes() -> None:
    rng = np.random.default_rng(73)
    m = trace(Signals(rng.normal(size=(36, 5)), np.zeros((36, 5))))
    gravity = gravity_coefficients(simulator(configuration("force_sensor")))
    f = np.repeat(np.r_[np.eye(3), -np.eye(3)], 6, axis=0) * 3
    tau = -np.einsum("tij,ti->tj", m.jac, f)
    phi = np.cumsum(m.q[:, 1:], axis=1)
    # Test the static inversion at a fixed set of inferred poses.
    m.amps[:] = SCALE * (tau + np.column_stack([np.sin(phi), np.cos(phi)]) @ gravity)
    expected = project(m.jac, tau, False)
    np.testing.assert_allclose(fixed(m, gravity, False), expected, atol=1e-11)
    assert np.all(np.sum(expected * f, axis=1) > 0)
    np.testing.assert_allclose(invert(m.jac, SCALE * tau, np.full_like(tau, SCALE), False), expected, atol=1e-11)
    np.testing.assert_array_equal(invert(m.jac, tau, np.zeros_like(tau), False), np.zeros_like(f))


def test_non_discrete_vertical() -> None:
    jac = np.zeros((3, 3, 4))
    jac[:, 2, 1:] = [-0.11, -0.15, -0.08]
    labels = np.array([0.0, -2.45, -5.39])
    tau = -jac[:, 2] * labels[:, None]
    got = invert(jac, tau * SCALE, np.full_like(tau, SCALE), True)
    power = 0.11**2 + 0.15**2 + 0.08**2
    np.testing.assert_allclose(got[:, 2], labels * power / (power + 0.01**2), atol=1e-12, rtol=0)
    assert -2.94 < got[1, 2] < -1.96 and got[2, 2] < -4.9
    np.testing.assert_array_equal(got[:, :2], np.zeros((3, 2)))
    np.testing.assert_array_equal(invert(jac, -tau * SCALE, np.full_like(tau, SCALE), True), np.zeros((3, 3)))
