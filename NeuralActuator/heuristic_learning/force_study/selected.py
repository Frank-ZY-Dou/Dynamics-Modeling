"""Fit just the two selected estimators. The prediction interface accepts no labels."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from force_data import LOAD, PUSH, Signals, Trial

# isort: split
from equations import mean_past
from memory_laws import activity_terms, decision, fit_torque, level_terms, memory_terms, projected_terms, robust_fit
from observer import as_world, noise_floor, rotate, trace, view
from sklearn.ensemble import ExtraTreesRegressor

SELECTION = {PUSH: "consensus", LOAD: "levels4_1.0"}
Predict = Callable[[Signals], np.ndarray]


def train(trials: list[Trial], suite: str, seed: int = 718) -> Predict:
    """Return one causal reader, resetting its history at each recording boundary."""
    if suite not in SELECTION:
        raise ValueError("Unknown force suite")
    states = [trace(t.telemetry) for t in trials]
    fit_free = noise_floor(trials, states)
    feats = [view(suite, m, fit_free) for m in states]
    pairs = list(zip(states, feats, strict=True))
    target = np.vstack([t.target for t in trials])
    live = np.any(target != 0, axis=1)

    def ensemble(leaf: int) -> ExtraTreesRegressor:
        return ExtraTreesRegressor(
            n_estimators=48, min_samples_leaf=leaf, max_features=0.4, random_state=seed, n_jobs=1
        )

    if suite == PUSH:
        # A common coefficient vector determines all three components after the Jacobian inverse.
        tensors = np.vstack([projected_terms(m) for m in states])[live]
        projected = fit_torque(tensors, target[live], 0.01)
        local = np.vstack([rotate(m.rot, t.target) for m, t in zip(states, trials, strict=True)])
        spring = robust_fit(np.vstack([memory_terms(m, a) for m, a in pairs])[live], local[live], 0.012)
        contact = ensemble(40).fit(np.vstack([a.gate for a in feats]), live.astype(float))

        def push(s: Signals) -> np.ndarray:
            m = trace(s)
            a = view(PUSH, m, fit_free)
            f1 = projected_terms(m) @ projected
            f2 = as_world(PUSH, m, spring(memory_terms(m, a)))
            f = (f1 + 3 * f2) / 4
            threshold = np.where(contact.predict(a.gate) > 0.8, 0.82, 1.45)
            return f * (np.linalg.norm(f, axis=1) > threshold)[:, None]

        return push

    # Support comes from the training targets alone, including in leave-mass-out fits.
    levels, index = np.unique(target[live, 2], return_inverse=True)
    mass = ensemble(20).fit(np.vstack([level_terms(m, a) for m, a in pairs])[live], np.eye(len(levels))[index])
    held = ensemble(20).fit(np.vstack([activity_terms(m, a) for m, a in pairs]), live.astype(float))

    def load(s: Signals) -> np.ndarray:
        m = trace(s)
        a = view(LOAD, m, fit_free)
        p = mass.predict(level_terms(m, a))
        z = decision(mean_past(p, 4), levels)
        return as_world(LOAD, m, z) * (held.predict(activity_terms(m, a))[:, None] > 0.5)

    return load
