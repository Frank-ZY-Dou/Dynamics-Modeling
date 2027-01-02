"""Causal feedback and sensor equations for the released OpenManipulator-X model."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import mujoco
import numpy as np

DT = 0.017
SPEED = 0.48  # rad/s


def lag(x: np.ndarray, n: int = 1) -> np.ndarray:
    return x[np.maximum(np.arange(len(x)) - n, 0)]


def mean_past(x: np.ndarray, n: int) -> np.ndarray:
    """Trailing mean, normalized by the available prefix near the start."""
    end = np.arange(1, len(x) + 1)
    start = np.maximum(end - n, 0)
    total = np.cumsum(np.vstack((np.zeros_like(x[:1]), x)), axis=0, dtype=float)
    return (total[end] - total[start]) / (end - start)[:, None]


def slew(command: np.ndarray) -> np.ndarray:
    ref = np.copy(command)
    for i in range(1, len(ref)):
        ref[i] = ref[i - 1] + np.clip(ref[i] - ref[i - 1], -DT * SPEED, DT * SPEED)
    return ref


@dataclass(frozen=True)
class Signals:
    """No measured state, force, file identifier, timestamp or task label."""

    command: np.ndarray
    current: np.ndarray

    @classmethod
    def from_record(cls, record: dict) -> Signals:
        u = np.column_stack((record["goal_positions"][:-1, :4], record["goal_aperture"][:-1]))
        return cls(u, record["currents"][:-1].copy())

    @property
    def reference(self) -> np.ndarray:
        return np.column_stack((slew(self.command[:, :4]), self.command[:, 4]))

    def inverse_terms(self) -> np.ndarray:
        """Local design matrix at each joint. Current in A, arm in rad, slide in mm."""
        current = self.current / 1000
        ref = self.reference
        speed = np.clip((ref - lag(ref, 3)) / (3 * DT), -50, 50)
        return np.stack(
            (
                current,
                mean_past(current, 5),
                np.tanh(current * 10),
                speed,
                np.tanh(speed * 10),
                (self.command - ref),
                np.sin(ref),
            ),
            axis=-1,
        )


@dataclass(frozen=True)
class Affine:
    offset: np.ndarray
    coeff: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, penalty: float = 0.001) -> Affine:
        """Standardized ridge with an unpenalized intercept."""
        mx, my = x.mean(0), y.mean(0)
        scale = np.maximum(x.std(0), 1e-6)
        z = (x - mx) / scale
        weights = np.linalg.solve(z.T @ z + penalty * len(x) * np.eye(z.shape[1]), z.T @ (y - my))
        weights = weights / scale[:, None]
        return cls(my - mx @ weights, weights)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coeff + self.offset


def inverse_fit(training: list[tuple[str, dict]]) -> list[Affine]:
    x, y = [], []
    for _, record in training:
        s = Signals.from_record(record)
        x.append(s.inverse_terms())
        measured = np.column_stack((record["positions"][1:, :4], 1000 * record["aperture"][1:]))
        y.append(measured - s.reference)
    features = np.concatenate(x)
    delta = np.concatenate(y)
    return [Affine.fit(features[:, j], delta[:, j : j + 1]) for j in range(5)]


def gravity_coefficients(model: mujoco.MjModel) -> np.ndarray:
    """Project the MJCF gravity vector onto the planar chain's sine/cosine basis."""
    d = mujoco.MjData(model)
    angles = np.random.default_rng(0).uniform(-1, 1, (32, 3))
    values = []
    for q in angles:
        d.qpos[1:4] = q
        mujoco.mj_forward(model, d)
        values.append(d.qfrc_bias[:4].copy())
    sums = np.cumsum(angles, axis=1)
    basis = np.column_stack((np.sin(sums), np.cos(sums)))
    coeff = np.linalg.lstsq(basis, values, rcond=None)[0]
    np.testing.assert_allclose(basis @ coeff, values, atol=1e-7)
    return coeff


@dataclass
class Controller:
    """Drop-in torque law for the released MJX step. Sensor readouts are scored separately."""

    gravity: np.ndarray

    def apply(self, params, history, x, unused, *, ts: float, training: bool) -> tuple:
        hist = history.reshape((-1, 8, 36))

        def target(frame):
            return jnp.concatenate((frame[:, :4], frame[:, 30:31] * 1e-3), axis=1)

        r = target(x)
        old = hist[:, -3]
        dr = jnp.where(jnp.any(old != 0, axis=1, keepdims=True), (r - target(old)) / (3 * ts), 0.0)
        vmax = jnp.array([0.65] * 4 + [0.06])
        dr = jnp.clip(dr, -vmax, vmax)
        q = jnp.concatenate((x[:, 5:9], x[:, 9:10] * 1e-3), axis=1)
        v = x[:, 15:20]
        phi = jnp.cumsum(q[:, 1:4], axis=1)
        gravity = jnp.concatenate((jnp.sin(phi), jnp.cos(phi)), axis=1) @ self.gravity
        kp = jnp.array([160.0] * 4 + [320.0])
        kd = jnp.array([5.5] * 4 + [11.0])
        tau = kp * (r - q) + kd * (dr - v) + dr * jnp.array([1.0] * 4 + [2.0])
        tau = tau.at[:, :4].add(gravity)
        empty = jnp.zeros_like(x)
        return tau, empty[:, :3], empty[:, :3], empty[:, :1], empty[:, :5], None


def tool_jacobian(q: np.ndarray) -> np.ndarray:
    """World translation Jacobian of end_effector_target, shape (T, 3, 4)."""
    phi = np.cumsum(q[:, 1:4], axis=1)
    x = np.array([0.024, 0.124, 0.14])
    z = np.array([0.128, 0.0, 0.0])
    horizontal = x * np.cos(phi) + z * np.sin(phi)
    vertical = z * np.cos(phi) - x * np.sin(phi)
    radius = np.cumsum(horizontal[:, ::-1], axis=1)[:, ::-1]
    height = np.cumsum(vertical[:, ::-1], axis=1)[:, ::-1]
    c, s = np.cos(q[:, 0]), np.sin(q[:, 0])
    jac = np.empty((len(q), 3, 4))
    jac[:, :, 0] = np.column_stack((-s * radius[:, 0], c * radius[:, 0], np.zeros(len(q))))
    jac[:, 0, 1:] = c[:, None] * height
    jac[:, 1, 1:] = s[:, None] * height
    jac[:, 2, 1:] = -radius
    return jac


def sensor_terms(s: Signals, method: str) -> tuple[np.ndarray, np.ndarray]:
    u = s.reference[:, :4]
    i = s.current[:, :4] / 1000
    if method == "servo":
        return i, u
    speed = (u - lag(u, 4)) / (4 * DT)
    phi = np.cumsum(u[:, 1:], axis=1)
    terms = [i, np.sin(phi), np.cos(phi), speed, np.tanh(speed / 0.05)]
    if method == "extended":
        # In a vertical load task, each pitching joint provides a moment-arm-scaled cue.
        z = tool_jacobian(u)[:, 2, 1:]
        scale = z / (np.sum(z * z, axis=1, keepdims=True) + 0.01**2)
        terms.extend([scale * i[:, 1:], scale * np.tanh(speed[:, 1:] / 0.05)])
    if method in ("calibrated", "extended"):
        avg = mean_past(i, 8)
        terms.extend([avg, abs(avg), avg * np.tanh(speed / 0.05)])
    return np.column_stack(terms), u


def condition_terms(s: Signals, method: str) -> np.ndarray:
    i = s.current[:, 2:3] / 1000
    if method == "servo":
        return np.column_stack((i, abs(i)))
    q = s.reference[:, 1:4]
    v = (q - lag(q, 4)) / (4 * DT)
    terms = np.column_stack(
        (
            i,
            abs(i),
            abs(i - lag(i)),
            v,
            abs(v),
            np.sin(q),
            np.cos(q),
            i * np.tanh(v[:, 1:2] / 0.05),
            s.current[:, [1, 3, 4]] / 1000,
        )
    )
    if method == "extended":
        # Compare high-frequency current changes across joints at similar command speeds.
        amps = s.current[:, :4] / 1000
        di = amps - lag(amps)
        ripple = abs(di - lag(di))
        return mean_past(np.column_stack((terms, abs(di), ripple, ripple[:, 2:3] - ripple[:, [1, 3]])), 128)
    if method == "current":
        return mean_past(terms, 8)
    return mean_past(terms, 64)


def sensor_fit(suite: str, method: str, training: list[tuple[str, dict]]) -> Affine | None:
    if suite not in ("weight_all", "force_sensor", "motor_condition"):
        return None
    x, y = [], []
    for task, record in training:
        signals = Signals.from_record(record)
        if suite == "motor_condition":
            terms = condition_terms(signals, method)
            label = np.full((len(terms), 1), float("degrade" not in task))
        else:
            terms, u = sensor_terms(signals, method)
            f = record["forces"][:-1]
            if method == "extended":
                label = f[:, 2:3]
            elif method == "servo":
                label = f
            else:
                label = -np.einsum("tij,ti->tj", tool_jacobian(u), f)
        x.append(terms)
        y.append(label)
    return Affine.fit(np.concatenate(x), np.concatenate(y))


def project(jac: np.ndarray, reaction: np.ndarray, vertical: bool) -> np.ndarray:
    """Solve -J^T F = reaction with a 1 cm ridge length."""
    if vertical:
        arm = jac[:, 2]
        z = -(arm * reaction).sum(1) / ((arm**2).sum(1) + 0.01**2)
        return np.column_stack((np.zeros((len(z), 2)), np.minimum(z, 0)))
    gram = jac @ jac.transpose(0, 2, 1) + 0.01**2 * np.eye(3)
    return np.linalg.solve(gram, -jac @ reaction[:, :, None])[:, :, 0]


@dataclass
class Policy:
    suite: str
    method: str
    controller: Controller
    inverse: list[Affine]
    sensor: Affine | None

    @classmethod
    def fit(cls, suite: str, method: str, training: list[tuple[str, dict]], world: mujoco.MjModel) -> Policy:
        if method == "extended" and suite not in ("weight_all", "motor_condition"):
            method = "calibrated"
        if method not in {"servo", "current", "calibrated", "extended"}:
            raise ValueError(method)
        inverse = inverse_fit(training) if method in ("calibrated", "extended") else []
        return cls(suite, method, Controller(gravity_coefficients(world)), inverse, sensor_fit(suite, method, training))

    def predict(self, s: Signals) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        guide = s.reference
        if self.method == "current":
            guide[:, :4] -= np.deg2rad(s.current[:, :4] / 185.0)
        elif self.method in ("calibrated", "extended"):
            terms = s.inverse_terms()
            delta = np.column_stack([f(terms[:, j]) for j, f in enumerate(self.inverse)])
            limit = np.array([0.08] * 4 + [3.0])
            guide += np.clip(delta, -limit, limit)
        # The evaluator consumes T commands but takes T-1 steps.
        guide = np.vstack((guide, guide[-1]))
        n = len(s.command)
        f = np.zeros((n, 3))
        normal = np.ones(n)
        if self.suite == "motor_condition":
            normal = np.clip(self.sensor(condition_terms(s, self.method))[:, 0], 0, 1)
        elif self.suite in ("force_sensor", "weight_all"):
            terms, u = sensor_terms(s, self.method)
            out = self.sensor(terms)
            vertical = self.suite == "weight_all"
            if self.method == "servo":
                f = out
            elif self.method == "extended":
                f[:, 2] = np.clip(mean_past(out, 12)[:, 0], -6.0, 0.0)
            else:
                f = project(tool_jacobian(u), out, vertical)
                if self.method == "calibrated":
                    f = mean_past(f, 12 if vertical else 4)
            if self.method in ("calibrated", "extended"):
                if vertical:
                    grasp = mean_past(s.current[:, 4:5], 4)[:, 0] < -200.0
                    f[~grasp & (np.abs(f[:, 2]) < 1.5)] = 0.0
                else:
                    f[np.linalg.norm(f, axis=1) < 0.8] = 0.0
        return guide, f, normal
