"""Directional motor calibration and force updates from torque intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from channels import FrameSeries
from scipy.optimize import lsq_linear

# isort: split
from equations import DT, lag, mean_past


def turning(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = (2 * q + lag(q) - lag(q, 3) - 2 * lag(q, 4)) / (10 * DT)
    direction = np.sign(v)
    travel = np.zeros_like(q)
    for t in range(1, len(q)):
        step = (q[t] - q[t - 1]) * direction[t]
        travel[t] = np.maximum(step + travel[t - 1] * (direction[t] == direction[t - 1]), 0)
    use = (np.abs(v) > np.deg2rad(3)) & (travel >= np.deg2rad(1))
    return v, use


def inverse(z: np.ndarray, k: np.ndarray, slope: np.ndarray, direction: np.ndarray) -> np.ndarray:
    return z / (k + direction * slope * np.sign(z))


def robust(x: np.ndarray, y: np.ndarray, reduced: bool) -> np.ndarray:
    # Columns are beta, lambda, Coulomb drag, viscosity and current bias.
    keep = [0, 2, 3, 4] if reduced else [0, 1, 2, 3, 4]
    if len(x) < 50:
        raise ValueError("Too few sliding rows")
    prior = np.array([1.0, 0, 0, 0, 0])
    scale = np.array([0.45, 0.30, 0.16, 0.50, 0.08])
    regularizer = np.diag(0.06 / scale) * np.sqrt(len(x) * 0.01)
    lo = np.array([0.2, 0, 0, 0, -np.inf])
    scale_row = np.ones(len(x))
    result = prior.copy()
    for _ in range(4):
        design = np.vstack([x * scale_row[:, None], regularizer])[:, keep]
        target = np.concatenate([y * scale_row, regularizer @ prior])
        sol = lsq_linear(design, target, bounds=(lo[keep], np.inf), method="bvls")
        if not sol.success or not np.isfinite(sol.x).all():
            raise ValueError("Calibration failed")
        result[keep] = sol.x
        scale_row = np.sqrt(0.06 / np.maximum(np.abs(y - x @ result), 0.06))
    return result


@dataclass
class IntervalLaw:
    coeff: np.ndarray
    widths: np.ndarray

    def branch(self, u: np.ndarray, v: np.ndarray, d: np.ndarray | int) -> np.ndarray:
        beta, lam, c, eta, bias = self.coeff
        return inverse(u - bias - eta * v - d * c, beta + lam, lam, d)

    def limits(self, u: np.ndarray, v: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = self.branch(u, v, np.where(turn, np.sign(v), 1))
        hi = self.branch(u, v, np.where(turn, np.sign(v), -1))
        return lo, hi


def identify(data: list[tuple[str, FrameSeries, np.ndarray]], reduced: bool = False) -> IntervalLaw:
    series, truth = [], []
    for _, m, y in data:
        vel, use = turning(m.values["Q"])
        series.append((m.values["I"] / 0.561, vel, use))
        truth.append(m.values["H"] + m.jt(y if m.push else -y[:, 2:]))
    u, v, turn = (np.vstack(x) for x in zip(*series, strict=True))
    t = np.vstack(truth)
    d = np.sign(v)
    x = np.stack([t, t + d * np.abs(t), d, v, np.ones_like(v)], axis=2)
    params = np.column_stack([robust(x[mask, j], u[mask, j], reduced) for j, mask in enumerate(turn.T)])
    law = IntervalLaw(params, np.zeros((2, 4)))
    lo, hi = law.limits(u, v, turn)
    dist = np.maximum(np.maximum(lo - t, t - hi), 0)
    for i in (0, 1):
        for j in range(4):
            law.widths[i, j] = max(np.quantile(dist[turn[:, j] == i, j], 0.90), 0.01)
    return law


def bands(m: FrameSeries, law: IntervalLaw, expand: bool = True) -> tuple[np.ndarray, ...]:
    v, move = turning(m.values["Q"])
    lo, hi = law.limits(m.values["I"] / 0.561, v, move)
    width = np.where(move, law.widths[1], law.widths[0]) * float(expand)
    a = -m.jac.transpose(0, 2, 1) if m.push else m.jac[:, 2, :, None]
    return a, lo - m.values["H"] - width, hi - m.values["H"] + width, move


def step(x: np.ndarray, a: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    predicted = np.sum(x * a, axis=1)
    gap = predicted - np.clip(predicted, low, high)
    n = np.sum(a * a, axis=1)
    damping = 0.02**2
    change = gap / (n + damping)
    return x - a * change[:, None], (n + 2 * damping) * change**2


def sweep(m: FrameSeries, f: np.ndarray, limits: tuple[np.ndarray, ...]) -> tuple[np.ndarray, list]:
    x = f.copy() if m.push else -f[:, 2:]
    live = np.any(f != 0, axis=1)
    a, lo, hi, move = limits
    log = []
    for j in range(4):
        adj, bound = step(x, a[:, j], lo[:, j], hi[:, j])
        after = np.where(live[:, None], adj, x)
        log.append((x, after, bound, live, a[:, j], lo[:, j], hi[:, j], move[:, j]))
        x = after
    out = x if m.push else np.column_stack([np.zeros((len(x), 2)), -np.maximum(x, 0)])
    return out, log


def held_weight(m: FrameSeries, law: IntervalLaw, memory: bool = True, equal: bool = False) -> np.ndarray:
    if m.push:
        raise ValueError("Requires piecewise constant payload")
    a, lo, hi, move = bands(m, law)
    y = 0.5 * (lo + hi)
    h = a[:, :, 0]
    width = np.sqrt(np.mean(law.widths[1] ** 2)) if equal else law.widths[1]
    w = move / width**2
    n = np.sum(w * h * y, axis=1)
    d = np.sum(w * h**2, axis=1)
    gate = mean_past(m.values["p"], 4)[:, 0] > 0.5
    base = mean_past(np.maximum(m.values["F"], 0), 12)[:, 0]
    out = np.zeros((len(h), 3))
    num, den = 0.0, 0.0
    discount = 0.995 if memory else 0.0
    for i, active in enumerate(gate):
        if active:
            num = discount * num + n[i]
            den = discount * den + d[i]
            out[i, 2] = -max(0, (base[i] + num) / (1 + den))
        else:
            num, den = 0.0, 0.0
    return out
