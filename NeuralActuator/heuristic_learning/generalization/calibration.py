"""Static balance, empty-current calibration and two continuous response models."""

from __future__ import annotations

import numpy as np
from splits import suite_of  # imports the public code paths

# isort: split
from equations import Signals, gravity_coefficients, mean_past, project
from estimators import Reader, tree
from force_data import LOAD, PUSH, Trial
from memory_laws import play
from observer import Motion, noise_floor, trace, view
from protocol import configuration, simulator

SCALE = 0.561  # A per N m, nominal current scale of the existing current residual
PROGRAMS = ("static", "empty", "gain", "travel")


def regress(features: np.ndarray, reaction: np.ndarray, excess: np.ndarray) -> np.ndarray:
    """Fit each servo's current response, regularizing toward the nominal conversion."""
    if features.ndim != 3 or reaction.shape != excess.shape or reaction.shape != features.shape[:2]:
        raise ValueError("Expected time, joint, term")
    x = features * reaction[:, :, None]
    nominal = np.zeros(features.shape[-1])
    nominal[0] = SCALE
    result = np.tile(nominal, (x.shape[1], 1))
    for j in range(x.shape[1]):
        power = np.sum(reaction[:, j] ** 2)
        if power > 0:
            u = x[:, j]
            gram = u.T @ u + 0.01 * power * np.eye(u.shape[1])
            result[j] += np.linalg.solve(gram, u.T @ (excess[:, j] - u @ nominal))
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite gain")
    return result


def context(m: Motion) -> np.ndarray:
    return np.stack([np.ones_like(m.q), np.tanh(m.velocity / 0.05), play(m.q, 0.009), play(m.q, 0.035)], axis=2)


def invert(jac: np.ndarray, amps: np.ndarray, sensitivity: np.ndarray, vertical: bool) -> np.ndarray:
    """Scale the columns before solving to avoid dividing by a small estimated gain."""
    scaled = jac * (sensitivity / SCALE)[:, None, :]
    return project(scaled, amps / SCALE, vertical)


def fixed(m: Motion, gravity: np.ndarray, vertical: bool) -> np.ndarray:
    phi = np.cumsum(m.q[:, 1:], axis=1)
    bias = np.column_stack((np.sin(phi), np.cos(phi))) @ gravity
    return project(m.jac, m.amps / SCALE - bias, vertical)


def calibrate(rows: list[Trial], fold: str) -> Reader:
    suite = suite_of(fold)
    vertical = suite == LOAD
    gravity = gravity_coefficients(simulator(configuration(suite)))
    states = [trace(r.telemetry) for r in rows]
    zero = noise_floor(rows, states)
    field = np.vstack([r.target for r in rows])
    live = np.any(field != 0, axis=1)
    if live.all() or not live.any():
        raise ValueError("Need both contact and free motion")
    pairs = list(zip(states, rows, strict=True))
    signal = np.vstack([m.amps - zero(m.bias) for m in states])
    torque = np.vstack([-np.einsum("tij,ti->tj", m.jac, r.target) for m, r in pairs])
    phi = np.vstack([context(m) for m in states])[live]
    coefficients = {k: regress(phi[:, :, :k], torque[live], signal[live]) for k in (1, 4)}
    gate = tree(np.vstack([view(suite, m, zero).gate for m in states]), live[:, None].astype(float), 40)

    def estimate(s: Signals) -> dict[str, np.ndarray]:
        m = trace(s)
        u = m.amps - zero(m.bias)
        terms = context(m)
        values = {"static": fixed(m, gravity, vertical), "empty": project(m.jac, u / SCALE, vertical)}
        for key, k in (("gain", 1), ("travel", 4)):
            sensitivity = np.einsum("tjk,jk->tj", terms[:, :, :k], coefficients[k])
            values[key] = invert(m.jac, u, sensitivity, vertical)
        p = gate.predict(view(suite, m, zero).gate).reshape(-1, 1)
        active = mean_past(p, 4) > 0.5
        for key in PROGRAMS:
            values[key + "_gated"] = mean_past(values[key], 4 if suite == PUSH else 12) * active
        return values

    return estimate
