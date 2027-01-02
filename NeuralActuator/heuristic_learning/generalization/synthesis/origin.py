"""Mechanics-based initialization and its training-only feedback channels."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from channels import FrameSeries
from inner import cache
from intervals import IntervalLaw, bands, identify
from mechanics import observations

# isort: split
from equations import mean_past
from feedback import partition
from protocol import digest
from splits import FOLDS, retained, suite_of

Examples = list[tuple[str, FrameSeries, np.ndarray]]


def median(pairs: np.ndarray) -> float:
    order = np.argsort(pairs[:, 0])
    weights = np.cumsum(pairs[order, 1])
    return float(pairs[order[np.searchsorted(weights, 0.5 * weights[-1])], 0])


def isotonic(inputs: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Pool adjacent violating weighted medians under component L1 loss."""
    levels = np.concatenate([s.ravel() for s, _, _ in inputs])
    cut = np.unique(np.quantile(levels, np.arange(1, 20) / 20))
    trial_data = []
    for s, f, y in inputs:
        i = np.searchsorted(cut, s.ravel())
        use = np.abs(f) > 1e-10
        ix = np.broadcast_to(i[:, None], f.shape)[use]
        trial_data.append(np.column_stack([ix, y[use] / f[use], np.abs(f[use]) / len(y)]))
    data = np.vstack(trial_data)
    blocks = []
    for i in range(len(cut) + 1):
        b = data[data[:, 0] == i, 1:]
        if not len(b):
            continue
        while blocks and blocks[-1][2] > median(b):
            b = np.vstack([blocks.pop()[1], b])
        blocks.append((i, b, median(b)))
    if not blocks:
        raise ValueError("Zero signal everywhere")
    stop = [cut[i] for i, _, _ in blocks[:-1]]
    return np.asarray(stop), np.clip([m for _, _, m in blocks], 0, 1.5)


def virtual(m: FrameSeries, precision: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, obs = observations(m)
    left = a.transpose(0, 2, 1) * precision
    fisher = left @ a + 0.05**2 * precision.sum() / 4 * np.eye(3)
    rhs = left @ obs[:, :, None]
    d = np.linalg.solve(fisher, rhs)
    score = np.sqrt(np.maximum(np.sum(d * rhs, axis=1), 0))
    return d[:, :, 0], score


@dataclass
class Pressure:
    precision: np.ndarray
    thresholds: np.ndarray
    gains: np.ndarray
    by_norm: bool

    def apply(self, m: FrameSeries) -> dict[str, np.ndarray]:
        raw, score = virtual(m, self.precision)
        f = mean_past(raw, 4)
        s = np.linalg.norm(f, axis=1, keepdims=True) if self.by_norm else mean_past(score, 4)
        k = self.gains[np.searchsorted(self.thresholds, s)]
        return {"D": raw, "E": s, "K": k, "W": k * f}


def pressure(fit: Examples, uniform: bool = False, by_norm: bool = False) -> Pressure:
    empty = [observations(m)[1] for _, m, y in fit if not y.any()]
    var = np.mean([np.mean(x**2, axis=0) for x in empty], axis=0)
    precision = 1 / np.maximum(var, 0.03**2)
    if uniform:
        precision[:] = precision.mean()
    pairs = []
    for _, m, y in fit:
        raw, score = virtual(m, precision)
        f = mean_past(raw, 4)
        s = np.linalg.norm(f, axis=1, keepdims=True) if by_norm else mean_past(score, 4)
        pairs.append((s, f, y))
    return Pressure(precision, *isotonic(pairs), by_norm)


def weight(m: FrameSeries, law: IntervalLaw, drop_prior: bool = False, equal: bool = False) -> dict[str, np.ndarray]:
    a, lo, hi, move = bands(m, law)
    h = a[:, :, 0]
    width = np.sqrt(np.mean(law.widths[1] ** 2)) if equal else law.widths[1]
    inv = move / width**2
    info = np.sum(inv * h**2, axis=1)
    moment = np.sum(inv * h * (lo + hi) * 0.5, axis=1)
    start = mean_past(np.maximum(m.values["F"], 0), 12)[:, 0]
    single = (start + moment) / (1 + info)
    state = mean_past(m.values["p"], 4)[:, 0] > 0.5
    out = np.zeros(len(a))
    total = np.zeros(len(a))
    num, den = 0.0, 0.0
    for t in range(len(a)):
        if not state[t]:
            num, den = 0.0, 0.0
            continue
        den = 0.995 * den + info[t]
        num = 0.995 * num + moment[t]
        prior = 0.0 if drop_prior and den > 1e-8 else 1.0
        out[t] = max(0, (prior * start[t] + num) / (prior + den))
        total[t] = den
    return {"W": out[:, None], "D": single[:, None], "E": info[:, None], "K": total[:, None]}


def attach(m: FrameSeries, model: Pressure | IntervalLaw) -> FrameSeries:
    extra = model.apply(m) if isinstance(model, Pressure) else weight(m, model)
    return FrameSeries(m.jac, m.values | extra, m.push)


def train(fit: Examples) -> Pressure | IntervalLaw:
    return pressure(fit) if fit[0][1].push else identify(fit)


def add(source: Path, folder: Path, fold: str) -> None:
    """Compute all additional channels without observing labels in the inner query."""
    data = cache(source, fold)
    ids = partition(retained(fold), suite_of(fold))["groups"]
    dest = folder / fold
    dest.mkdir(exist_ok=False, parents=True)
    index = json.loads((source / fold / "index.json").read_text())
    for i in sorted(set(ids.values())):
        # Only I, H and R are used to fit pressure, but R must be predicted by this fit's empty model.
        fit = [t for t in data if ids[t[0]] != i]
        if fit[0][1].push:
            from observer import noise_floor, trace

            rows = [r for r in retained(fold) if ids[r.key] != i]
            ms = [trace(r.telemetry) for r in rows]
            bias = noise_floor(rows, ms)
            clean = []
            for (k, m, y), state, row in zip(fit, ms, rows, strict=True):
                if k != row.key:
                    raise ValueError("Unexpected fit order")
                r = (state.amps - bias(state.bias)) / 0.561
                clean.append((k, FrameSeries(m.jac, m.values | {"R": r}, True), y))
            fit = clean
        model = train(fit)
        for key, m, y in data:
            if ids[key] != i:
                continue
            dst = dest / index["files"][key][0]
            augmented = attach(m, model)
            with dst.open("xb") as f:
                np.savez(f, **augmented.values, jac=m.jac, truth=y)
            index["files"][key][1] = digest(dst)
    (dest / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    print(fold, "ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS)
    args = parser.parse_args()
    for name in args.folds:
        add(args.source, args.dest, name)
