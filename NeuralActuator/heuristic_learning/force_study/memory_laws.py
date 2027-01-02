"""Causal friction memory for changing forces and load-level decisions for vertical loads."""

from __future__ import annotations

import numpy as np
from equations import DT, Affine, lag, mean_past
from observer import Motion, View, rms
from scipy.ndimage import maximum_filter1d


def recent_max(a: np.ndarray, n: int) -> np.ndarray:
    return maximum_filter1d(a, n, axis=0, mode="nearest", origin=(n - 1) // 2)


def robust_fit(x: np.ndarray, y: np.ndarray, penalty: float) -> Affine:
    mx, my = x.mean(0), y.mean(0)
    scale = np.maximum(x.std(0), 1e-6)
    z = np.column_stack([(x - mx) / scale, np.ones(len(x))])
    eye = np.eye(z.shape[1]) * penalty * len(x)
    eye[-1, -1] = 0
    target = y - my
    w = np.ones((len(z), 1))
    for _ in range(4):
        wt = z.T * w.T
        theta = np.linalg.solve(wt @ z + eye, wt @ target)
        residual = z @ theta - target
        w = 0.65 / np.maximum(np.sqrt(np.mean(residual**2, 1, keepdims=True)), 0.65)
    coeff = theta[:-1] / scale[:, None]
    return Affine(my + theta[-1] - mx @ coeff, coeff)


def play(q: np.ndarray, width: float) -> np.ndarray:
    # A bounded spring follows shaft travel until the dry friction limit is reached.
    spring = np.zeros_like(q)
    delta = np.diff(q, axis=0)
    for t, dq in enumerate(delta, 1):
        spring[t] = np.minimum(width, np.maximum(-width, spring[t - 1] + dq))
    return spring / width


def memory_terms(m: Motion, a: View) -> np.ndarray:
    short = mean_past(m.amps, 3)
    medium = mean_past(m.amps, 18)
    history = mean_past(m.amps, 95)
    q = m.q
    v = m.velocity
    z = mean_past(a.raw, 4)
    friction = play(q, 0.009)
    return np.column_stack(
        [
            a.local,
            short - medium,
            medium - history,
            short * friction,
            friction,
            play(q, 0.035),
            np.tanh(v / 0.15) * np.abs(short),
            np.tanh(v / 0.12) * short,
            mean_past(np.tanh(v / 0.08), 24),
            mean_past(np.tanh(v / 0.08), 64),
            short * mean_past(np.tanh(v / 0.08), 24),
            np.abs(short - history),
            short * np.abs(short),
            short * q,
            mean_past(a.raw, 72),
            z * q[:, 1:],
            np.tanh(z * 0.6),
            z * np.abs(z),
            short - lag(short, 3),
        ]
    )


def level_terms(m: Motion, a: View) -> np.ndarray:
    z = a.raw
    i = m.amps[:, 1:]
    v = m.velocity[:, 1:]
    r = m.q[:, 1:]
    b = -m.jac[:, 2, 1:4]
    j = i * b / (b * b + 0.02**2)
    # Past stroke statistics distinguish a low current at a reversal from a sustained load.
    w = np.minimum(np.abs(mean_past(v, 6)), 0.3) * np.abs(b)
    weighted = mean_past(w * z[:, 1:], 120) / (0.001 + mean_past(w, 120))
    g = m.grip[:, 0:1]
    return np.column_stack(
        [
            a.nonlinear,
            a.stats,
            mean_past(j, 16),
            mean_past(j, 96),
            mean_past(z, 160),
            mean_past(i, 160),
            rms(i, 96),
            mean_past(r, 160),
            mean_past(i * np.tanh(v / 0.1), 64),
            weighted,
            recent_max(g, 160),
            recent_max(np.abs(j), 60),
            recent_max(-m.grip[:, 1:2], 96),
        ]
    )


def activity_terms(m: Motion, a: View) -> np.ndarray:
    cmd = m.grip[:, 0:1]
    return np.column_stack(
        [
            a.gate,
            m.grip,
            mean_past(m.grip, 24),
            mean_past(m.grip, 64),
            recent_max(cmd, 96) - cmd,
            recent_max(cmd, 240) - cmd,
            cmd + recent_max(-cmd, 96),
            m.q[:, 1:],
            mean_past(m.amps[:, 1:], 5),
            mean_past(m.velocity[:, 1:], 8),
        ]
    )


def decision(p: np.ndarray, levels: np.ndarray, mix: float = 1) -> np.ndarray:
    med = levels[np.argmax(p.cumsum(1) >= 0.5, axis=1)]
    return ((1 - mix) * (p @ levels) + mix * med)[:, None]


def projected_terms(m: Motion, ridge: float = 0.05) -> np.ndarray:
    """One independent linear current-to-torque law per joint, tied across XYZ."""
    i = m.amps
    v = m.velocity
    phi = np.cumsum(m.q[:, 1:], 1)
    spring = play(m.q, 0.009)
    long = play(m.q, 0.035)
    mq = mean_past(i, 5)
    slide = np.tanh(v / 0.06)
    terms = np.stack(
        [
            np.ones_like(i),
            i,
            np.abs(i),
            mq,
            mean_past(i, 24),
            mean_past(i, 96),
            v,
            slide,
            spring,
            long,
            mean_past(slide, 20),
            slide * np.abs(mq),
            spring * np.abs(mq),
            mq * np.abs(mq),
            np.tanh(i / 0.08),
            np.tanh(residual_velocity(m.q, 16) / 0.03),
            mean_past(v, 64),
        ],
        axis=2,
    )
    j = m.jac
    # Map each independent torque basis vector to its contribution at the tip.
    p = np.linalg.solve(j @ j.transpose(0, 2, 1) + ridge**2 * np.eye(3), -j)
    expanded = (p[:, :, :, None] * terms[:, None, :, :]).reshape(len(j), 3, -1)
    gravity = []
    for k in range(3):
        for link in range(k, 3):
            for basis in (np.sin, np.cos):
                gravity.append(p[:, :, k + 1] * basis(phi[:, link : link + 1]))
    return np.concatenate([expanded, np.stack(gravity, axis=2)], axis=2)


def residual_velocity(q: np.ndarray, n: int) -> np.ndarray:
    return (q - lag(q, n)) / (DT * n)


def fit_torque(terms: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    x = terms.reshape(-1, terms.shape[2])
    norm = np.sqrt(np.maximum((x * x).mean(0), 1e-9))
    z = x / norm
    w = np.ones(len(x))
    for _ in range(4):
        wt = z.T * w
        coef = np.linalg.solve(wt @ z + np.eye(len(norm)) * penalty * len(x), wt @ y.ravel())
        resid = (z @ coef - y.ravel()).reshape(-1, 3)
        w = np.repeat(0.6 / np.maximum(np.sqrt((resid**2).mean(1)), 0.6), 3)
    return coef / norm
