"""Contact decisions and force laws fitted separately to the two OMX suites."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from force_data import PUSH, Signals, Trial

# isort: split
from equations import Affine, mean_past, project
from memory_laws import (
    activity_terms,
    decision,
    fit_torque,
    level_terms,
    memory_terms,
    projected_terms,
    recent_max,
    robust_fit,
)
from observer import View, as_world, noise_floor, rotate, trace, view
from sklearn.ensemble import ExtraTreesRegressor


def tree(x: np.ndarray, y: np.ndarray, leaf: int = 80) -> ExtraTreesRegressor:
    reg = ExtraTreesRegressor(n_estimators=48, min_samples_leaf=leaf, max_features=0.4, random_state=718, n_jobs=1)
    return reg.fit(x, y.ravel() if y.shape[1] == 1 else y)


def combine(rows: list[View], name: str) -> np.ndarray:
    return np.vstack([getattr(row, name) for row in rows])


def as_matrix(y: np.ndarray) -> np.ndarray:
    return y.reshape(len(y), -1)


Reader = Callable[[Signals], dict[str, np.ndarray]]


def fit(rows: list[Trial], suite: str) -> Reader:
    """Fit the complete family on one fold. Returned estimators accept command and current only."""
    push = suite == PUSH
    states = [trace(r.telemetry) for r in rows]
    bias = noise_floor(rows, states)
    views = [view(suite, m, bias) for m in states]
    f = np.vstack([r.target for r in rows])
    y = np.vstack([rotate(m.rot, r.target) for m, r in zip(states, rows, strict=True)]) if push else f[:, 2:]
    mask = np.any(f != 0, 1)
    moment = np.vstack([-np.einsum("tij,ti->tj", m.jac, r.target) for m, r in zip(states, rows, strict=True)])
    joint = Affine.fit(combine(views, "reaction")[mask], moment[mask], 0.002)
    x = combine(views, "local")
    linear = Affine.fit(x[mask], y[mask], 0.01)
    allrows = Affine.fit(x, y, 0.005)
    indicator = tree(combine(views, "gate"), mask[:, None].astype(float), 40)
    z = np.column_stack([combine(views, "nonlinear"), combine(views, "stats")])
    forest = tree(z[mask], y[mask], 30)

    if push:
        history = np.vstack([memory_terms(m, a) for m, a in zip(states, views, strict=True)])
        physical = np.concatenate([projected_terms(m) for m in states])[mask]
        moment_fits = {a: fit_torque(physical, f[mask], a) for a in [0.001, 0.01, 0.05]}
        small = robust_fit(history[mask], y[mask], 0.003)
        strong = robust_fit(history[mask], y[mask], 0.04)
        spring = robust_fit(history[mask], y[mask], 0.012)
        gentle = robust_fit(x[mask], y[mask], 0.03)
    else:
        long = np.vstack([level_terms(m, a) for m, a in zip(states, views, strict=True)])
        activity = np.vstack([activity_terms(m, a) for m, a in zip(states, views, strict=True)])
        levels = np.unique(y[mask])
        labels = (y[mask] == levels[None, :]).astype(float)
        mass = tree(long[mask], labels, 20)
        active = tree(activity, mask[:, None].astype(float), 20)

    def read(s: Signals) -> dict[str, np.ndarray]:
        m = trace(s)
        a = view(suite, m, bias)
        p = indicator.predict(a.gate).reshape(-1, 1)
        n = 4 if push else 12
        flags = mean_past(p, 4) > 0.5
        torque = mean_past(project(m.jac, joint(a.reaction), not push), n)
        direct = mean_past(as_world(suite, m, linear(a.local)), n)
        ridge = mean_past(as_world(suite, m, allrows(a.local)), n)
        leaf = as_world(suite, m, as_matrix(forest.predict(np.column_stack([a.nonlinear, a.stats]))))
        nonlinear = mean_past(leaf, n)
        mix = (nonlinear + direct) / 2
        results = {
            "balance": torque * flags,
            "direct": direct * flags,
            "trees": nonlinear * flags,
            "mixture": mix * flags,
            "pooled": ridge * flags,
            "energy": direct * (np.linalg.norm(direct, axis=1, keepdims=True) > (0.95 if push else 1.4)),
        }
        if push:

            def cut(z: np.ndarray, th: float | np.ndarray) -> np.ndarray:
                return z * (np.linalg.norm(z, axis=1, keepdims=True) > th)

            baseline = as_world(suite, m, gentle(a.local))
            moving = memory_terms(m, a)
            elastic = as_world(suite, m, spring(moving))
            for n in [1, 3, 6]:
                a1 = mean_past(baseline, n)
                a2 = mean_past(elastic, n)
                for th in [1.0, 1.25, 1.5]:
                    results[f"short{n}_{th}"] = cut(a1, th)
                    results[f"play{n}_{th}"] = cut(a2, th)
            mag = np.linalg.norm(mean_past(elastic, 2), axis=1, keepdims=True)
            confirmed = recent_max(mag, 36) > 1.6
            results["latch"] = cut(mean_past(elastic, 2), np.where(confirmed, 0.82, 1.60))
            results["evidence"] = cut(mean_past(elastic, 2), np.where(p > 0.8, 0.80, 1.45))
            results["rawcut"] = cut(mean_past(direct, 2), 1.4)
            physical = projected_terms(m)
            for k, curve in {"low": small, "high": strong}.items():
                results[k] = cut(as_world(suite, m, curve(moving)), np.where(p > 0.80, 0.85, 1.45))
            for beta, coeff in moment_fits.items():
                estimate = physical @ coeff
                results["constrained" + str(beta)] = cut(estimate, 1.3)
            torque_hat = physical @ moment_fits[0.01]
            limit = np.where(p > 0.8, 0.82, 1.45)
            mixed = 0.5 * (torque_hat + elastic)
            results["hybrid"] = cut(mixed, limit)
            results["physics_gate"] = cut(
                elastic, np.where(np.linalg.norm(torque_hat, axis=1, keepdims=True) > 1.15, 0.65, 1.5)
            )
            results["paired_gate"] = cut(
                elastic, np.where((p > 0.8) | (np.linalg.norm(torque_hat, axis=1, keepdims=True) > 1.35), 0.7, 1.5)
            )
            results["conservative"] = cut(
                elastic, np.where((p > 0.75) & (np.linalg.norm(torque_hat, axis=1, keepdims=True) > 1.0), 0.7, 1.6)
            )
            results["consensus"] = cut(0.25 * torque_hat + 0.75 * elastic, limit)
        else:
            new = active.predict(activity_terms(m, a)).reshape(-1, 1)
            post = mass.predict(level_terms(m, a))
            for n in [4, 24, 90]:
                past = mean_past(post, n)
                for mix in [0, 0.6, 1.0]:
                    guess = as_world(suite, m, decision(past, levels, mix))
                    results[f"levels{n}_{mix}"] = guess * (new > 0.5)
                    if mix == 1:
                        results[f"local{n}"] = guess * flags
            results["levelreg"] = as_world(suite, m, mean_past(post @ levels[:, None], 48)) * (new > 0.5)
            results["event"] = nonlinear * (new > 0.5)
        return results

    return read
