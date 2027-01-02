"""Synthetic checks for the equations, simulator geometry and reduction protocol."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
from equations import DT, SPEED, Policy, Signals, gravity_coefficients, lag, mean_past, project, slew, tool_jacobian
from protocol import TASKS, classification, configuration, score, simulator, task_paths


@pytest.fixture(scope="module")
def world() -> mujoco.MjModel:
    return simulator(configuration("weight_all"))


def fake(seed: int, n: int = 200) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    return {
        "goal_positions": x / 5,
        "goal_aperture": x[:, 4],
        "currents": x * 200,
        "positions": x / 4,
        "aperture": x[:, 4] * 0.001,
        "forces": x[:, :3],
        "n_samples": n,
    }


def test_splits() -> None:
    for suite, count in TASKS.items():
        cfg = configuration(suite)
        assert len(cfg["datasets"]) == count * 8
        assert list(task_paths(cfg, "validation")) == list(task_paths(cfg, "test"))
        with pytest.raises(ValueError):
            task_paths(cfg, "train")
        assert set(task_paths(cfg, "validation").values()).isdisjoint(task_paths(cfg, "test").values())


def test_kinematics(world) -> None:
    """Check analytical lever arms and gravity against the shipped MJCF."""
    d = mujoco.MjData(world)
    g = gravity_coefficients(world)
    for q in np.random.default_rng(7).uniform(-1.0, 1.0, (32, 4)):
        d.qpos[:4] = q
        mujoco.mj_forward(world, d)
        jac = np.zeros((3, world.nv))
        mujoco.mj_jacBody(world, d, jac, None, world.body("end_effector_target").id)
        np.testing.assert_allclose(tool_jacobian(q[None])[0], jac[:, :4], atol=1e-9)
        phi = np.cumsum(q[1:])
        np.testing.assert_allclose(np.r_[np.sin(phi), np.cos(phi)] @ g, d.qfrc_bias[:4], atol=1e-8)


def test_projection_sign_and_shrinkage() -> None:
    j = np.eye(3, 4)[None]
    for v in np.concatenate((np.eye(3), -np.eye(3))):
        r = -(j[0].T @ v)[None]
        np.testing.assert_allclose(project(j, r, False), v[None] / 1.0001)
    np.testing.assert_allclose(project(j, np.array([[0.0, 0.0, 2.0, 0.0]]), True), [[0.0, 0.0, -2 / 1.0001]])


def test_history_and_limits() -> None:
    x = np.arange(5.0)[:, None]
    np.testing.assert_array_equal(lag(x)[:, 0], [0, 0, 1, 2, 3])
    np.testing.assert_allclose(mean_past(x, 3)[:, 0], [0, 0.5, 1, 2, 3])
    np.testing.assert_allclose(slew(x), x * DT * SPEED)


@pytest.mark.parametrize("method", ["servo", "current", "calibrated", "extended"])
@pytest.mark.parametrize("suite", ["motor_condition", "force_sensor", "weight_all"])
def test_causal_blind_readout(world, suite, method) -> None:
    policy = Policy.fit(suite, method, [("normal", fake(1)), ("degrade", fake(2))], world)
    record = fake(3)
    guide, f, score = policy.predict(Signals.from_record(record))
    for field in ("positions", "aperture", "forces"):
        record[field][:] = np.nan
    record["currents"][110:] += 300
    record["goal_positions"][110:] += 2
    record["goal_aperture"][110:] -= 10
    later = policy.predict(Signals.from_record(record))
    for first, second in zip((guide, f, score), later, strict=True):
        np.testing.assert_allclose(first[:110], second[:110], atol=1e-10)
    assert np.isfinite(guide).all() and np.isfinite(f).all() and np.isfinite(score).all()


def test_time_alignment_and_units() -> None:
    record = fake(4, 10)
    q = np.column_stack((record["positions"][1:, :4], record["aperture"][1:]))
    q[:, 0] += np.deg2rad(2.0)
    q[:, 4] += 0.001
    f = record["forces"][:-1].copy()
    f[:, 2] -= 3.0
    row = score(q, f, record)
    np.testing.assert_allclose(row["joints_deg"], [2, 0, 0, 0])
    np.testing.assert_allclose([row["grip_mm"], row["force_N"], row["z_N"]], [1, 1, 3])
    with pytest.raises(ValueError):
        score(q[:-1], f, record)
    f[4, 1] = np.nan
    with pytest.raises(ValueError):
        score(q, f, record)


def test_ties_and_class_polarity() -> None:
    labels = np.array([True, True, False, False])
    result = classification(np.array([0.1, 0.5, 0.5, 0.9]), labels)
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (1, 0, 1, 2)
    assert result["auc_roc"] == 0.875
