"""Post hoc control. Refit using t−8 through t only, including all filters and contact decisions."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from force_data import PUSH, SUITES, Signals, primary_error, records

# isort: split
from equations import Affine
from estimators import tree
from memory_laws import activity_terms, decision, fit_torque, level_terms, memory_terms, projected_terms, robust_fit
from observer import rotate, trace, view


def prefix(s: Signals, t: int) -> Signals:
    k = slice(max(0, t - 8), t + 1)
    return Signals(s.command[k], s.current[k])


def free(s: Signals) -> np.ndarray:
    return np.vstack([trace(prefix(s, t)).bias[-1] for t in range(len(s.current))])


def features(s: Signals, bias: Affine, suite: str) -> tuple[np.ndarray, ...]:
    values = []
    for t in range(len(s.current)):
        m = trace(prefix(s, t))
        a = view(suite, m, bias)
        if suite == PUSH:
            values.append((projected_terms(m)[-1], memory_terms(m, a)[-1], a.gate[-1], m.rot[-1]))
        else:
            # All four votes have to fit inside this same nine-sample window.
            x = level_terms(m, a)
            last = x[np.maximum(np.arange(len(x) - 4, len(x)), 0)]
            valid = np.arange(4) >= max(0, 4 - len(x))
            values.append((last, valid, activity_terms(m, a)[-1]))
    return tuple(np.stack(v) for v in zip(*values, strict=True))


def score_window(suite: str, workers: int) -> pd.DataFrame:
    train = records(suite)
    empty = [r.telemetry for r in train if not r.active]
    tests = [(split, r) for split in ("validation", "test") for r in records(suite, split)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        bias = Affine.fit(
            np.vstack(list(pool.map(free, empty))), np.vstack([s.current[:, :4] for s in empty]) / 1000, 0.01
        )
        transform = partial(features, suite=suite, bias=bias)
        xx = list(pool.map(transform, [r.telemetry for r in train]))
        tr = [np.concatenate(t) for t in zip(*xx, strict=True)]
        q = list(pool.map(transform, [r.telemetry for _, r in tests]))
    y = np.vstack([r.target for r in train])
    live = np.any(y != 0, 1)
    out = []
    if suite == PUSH:
        projected = fit_torque(tr[0][live], y[live], 0.01)
        spring = robust_fit(tr[1][live], rotate(tr[3], y)[live], 0.012)
        contact = tree(tr[2], live.astype(float)[:, None], 40)
    else:
        levels = np.unique(y[live, 2])
        mass = tree(tr[0][live, -1], (y[live, 2:] == levels).astype(float), 20)
        held = tree(tr[2], live.astype(float)[:, None], 20)
    for (split, r), x in zip(tests, q, strict=True):
        if suite == PUSH:
            f = 0.25 * (x[0] @ projected) + 0.75 * rotate(x[3].transpose(0, 2, 1), spring(x[1]))
            f[np.linalg.norm(f, axis=1) <= np.where(contact.predict(x[2]) > 0.8, 0.82, 1.45)] = 0
        else:
            p = mass.predict(x[0].reshape(-1, x[0].shape[-1])).reshape(len(x[0]), 4, -1)
            p = (p * x[1][:, :, None]).sum(1) / x[1].sum(1, keepdims=True)
            f = np.zeros((len(p), 3))
            f[:, 2] = decision(p, levels)[:, 0] * (held.predict(x[2]) > 0.5)
        out.append((suite, split, r.task, r.active, primary_error(suite, f, r.target)))
    return pd.DataFrame(out, columns=["suite", "split", "task", "active", "mae_N"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("suite", choices=SUITES)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    result = score_window(args.suite, args.workers)
    result.to_csv(args.output / f"{args.suite}_short.csv", index=False, mode="x", float_format="%.12g")
