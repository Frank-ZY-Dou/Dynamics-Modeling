"""Force features in a local frame attached to the arm's yaw joint."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from force_data import PUSH, Signals, Trial

# isort: split
from equations import DT, Affine, lag, mean_past, project, tool_jacobian


def rms(x: np.ndarray, n: int) -> np.ndarray:
    return np.sqrt(np.maximum(mean_past(x * x, n), 0))


def residual_speed(x: np.ndarray, n: int) -> np.ndarray:
    return (x - lag(x, n)) / (n * DT)


def rotation(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    o = np.zeros_like(c)
    return np.stack([c, s, o, -s, c, o, o, o, o + 1], axis=1).reshape(-1, 3, 3)


def rotate(r: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.einsum("tij,tj->ti", r, x)


@dataclass
class Motion:
    q: np.ndarray
    amps: np.ndarray
    velocity: np.ndarray
    bias: np.ndarray
    grip: np.ndarray
    jac: np.ndarray
    rot: np.ndarray


def trace(s: Signals) -> Motion:
    r = s.reference
    i = s.current[:, :4] / 1000
    q = r[:, :4] - np.deg2rad(i * (1000 / 185))
    v = residual_speed(q, 4)
    vr = residual_speed(r[:, :4], 4)
    a = np.cumsum(q[:, 1:4], 1)
    bias = np.column_stack(
        [
            np.sin(a),
            np.cos(a),
            v,
            vr,
            np.tanh(v / 0.05),
            np.tanh(vr / 0.05),
            np.tanh(residual_speed(q, 16) / 0.05),
            np.tanh(residual_speed(q, 48) / 0.05),
        ]
    )
    g = s.current[:, 4:5] / 1000
    cmd = r[:, 4:5]
    grip = np.column_stack([cmd, mean_past(g, 4), residual_speed(cmd, 4), cmd - lag(cmd, 24)])
    return Motion(q, i, v, bias, grip, tool_jacobian(q), rotation(q[:, 0]))


def noise_floor(training: list[Trial], motions: list[Motion]) -> Affine:
    free = [m for r, m in zip(training, motions, strict=True) if not r.active]
    return Affine.fit(np.vstack([m.bias for m in free]), np.vstack([m.amps for m in free]), 0.01)


def as_world(suite: str, m: Motion, y: np.ndarray) -> np.ndarray:
    if suite == PUSH:
        return rotate(m.rot.transpose(0, 2, 1), y)
    return np.column_stack([np.zeros((len(y), 2)), np.minimum(y[:, 0], 0)])


@dataclass
class View:
    reaction: np.ndarray
    local: np.ndarray
    nonlinear: np.ndarray
    gate: np.ndarray
    raw: np.ndarray
    stats: np.ndarray


def view(suite: str, m: Motion, bias: Affine) -> View:
    u, i, v, j = m.q, m.amps, m.velocity, m.jac
    base = bias(m.bias)
    residual = (i - base) / 0.561
    projected = rotate(m.rot, project(j, residual, False))
    if suite != PUSH:
        b = -j[:, 2, 1:4]
        z = (b * residual[:, 1:]).sum(1, keepdims=True) / ((b * b).sum(1, keepdims=True) + 0.01**2)
        f = np.column_stack([z, residual[:, 1:] * b / (b * b + 0.04**2)])
    else:
        f = projected
    short = mean_past(i, 4)
    trend = mean_past(i, 16)
    d = mean_past(residual, 4)
    vshort = mean_past(v, 4)
    smooth = mean_past(f, 4)
    reaction = np.column_stack([i, short, trend, m.bias[:, :18], np.abs(short), short * np.tanh(v / 0.05), residual, d])
    slips = np.tanh(vshort / 0.08)
    local = np.column_stack(
        [
            reaction,
            f,
            smooth,
            mean_past(f, 16),
            np.abs(d),
            d * slips,
            d * np.abs(d),
            u[:, 1:],
            np.tanh(short / 0.08),
            mean_past(d, 24),
        ]
    )
    change = rms(i - lag(i), 12)
    nonlinear = np.column_stack([short, trend, u[:, 1:], vshort, mean_past(d, 24), smooth, mean_past(f, 24), change])
    gate = np.column_stack(
        [
            np.abs(d),
            rms(residual, 16),
            rms(residual, 64),
            np.abs(smooth),
            rms(f, 16),
            rms(f, 64),
            change,
            mean_past(change, 64),
            rms(vshort, 16),
        ]
    )
    if suite != PUSH:
        gr = m.grip
        gate = np.column_stack([gate, gr, mean_past(gr, 16)])
        nonlinear = np.column_stack([nonlinear, gr, mean_past(gr, 16)])
        local = np.column_stack([local, gr, mean_past(gr, 16)])
    stats = np.column_stack([mean_past(f, 64), mean_past(d, 64), mean_past(i, 64), mean_past(u[:, 1:], 64), rms(v, 64)])
    return View(reaction, local, nonlinear, gate, f, stats)
