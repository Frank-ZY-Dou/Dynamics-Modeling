"""Fit causal measurement channels on the retained files of one fold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "synthesis"))
from channels import FrameSeries, learn  # noqa:E402
from equations import mean_past  # noqa:E402
from feedback import partition  # noqa:E402
from force_data import PUSH, Trial  # noqa:E402
from intervals import IntervalLaw, bands  # noqa:E402
from observer import noise_floor, trace  # noqa:E402
from origin import attach, train  # noqa:E402
from protocol import digest  # noqa:E402
from splits import FOLDS, ROOT, hash_list, retained, suite_of, training  # noqa:E402


def guard(fold: str | None = None) -> None:
    """Fail on access to any public evaluation recording during design."""
    allowed = None if fold is None else {(ROOT / p).resolve() for p in training(fold)}

    def check(event: str, args: tuple) -> None:
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        p = Path(args[0].decode() if isinstance(args[0], bytes) else args[0])
        if p.suffix.lower() == ".csv":
            p = p.resolve()
            if {"test", "validation", "results"} & set(p.parts) or (allowed is not None and p not in allowed):
                raise PermissionError("Excluded file in training run")

    sys.addaudithook(check)


def null_model(rows: list[Trial]):
    """Whiten the 12-frame residual using cross-predicted empty trajectories."""
    free = [r for r in rows if not r.active]
    states = [trace(r.telemetry) for r in free]
    out = []
    for bit in (0, 1):
        idx = [i for i, r in enumerate(free) if r.repeat % 2 != bit]
        bias = noise_floor([free[i] for i in idx], [states[i] for i in idx])
        for r, st in zip(free, states, strict=True):
            if r.repeat % 2 == bit:
                out.append(mean_past((st.amps - bias(st.bias)) / 0.561, 12))
    x = np.vstack(out)
    mu = x.mean(0)
    cov = np.cov(x.T)
    prec = np.linalg.inv(0.95 * cov + (0.05 * np.trace(cov) / 4 + 1e-8) * np.eye(4))

    def dist(q):
        d = q - mu
        return np.sqrt(np.maximum(((d @ prec) * d).sum(1, keepdims=True), 0))

    reference = np.sort(dist(x).ravel())

    def percentile(res):
        d = dist(mean_past(res, 12))
        return d, np.searchsorted(reference, d, side="right") / len(reference)

    return percentile


def enrich(m: FrameSeries, law, null) -> FrameSeries:
    obj = attach(m, law)
    v = obj.values
    if m.push:
        v["L"] = mean_past(v["D"], 4)
        v["N"], v["U"] = null(v["R"])
    else:
        if not isinstance(law, IntervalLaw):
            raise TypeError
        a, lo, hi, move = bands(m, law)
        v["Y"] = (lo + hi) * 0.5
        h = a[:, :, 0]
        inv = move / law.widths[1] ** 2
        v["N"] = inv * h * v["Y"]
        v["J"] = inv * h**2
        v["L"] = np.divide(v["N"].sum(1, keepdims=True), v["E"], where=v["E"] > 0, out=np.zeros_like(v["E"]))
        v["P"] = mean_past(np.maximum(v["F"], 0), 12)
        v["G"] = (mean_past(v["p"], 4) > 0.5).astype(float)
    return obj


def calibrate(rows: list[Trial], suite: str):
    front = learn(rows, suite)
    fit = [(r.key, front(r.telemetry), r.target) for r in rows]
    law = train(fit)
    null = null_model(rows) if suite == PUSH else None

    def infer(signals):
        return enrich(front(signals), law, null)

    return infer, fit, law


def prepare(fold: str, dest: Path) -> None:
    guard(fold)
    rows, suite = retained(fold), suite_of(fold)
    ids = partition(rows, suite)["groups"]
    out = dest / fold
    out.mkdir(exist_ok=False, parents=True)
    info = {"fit": hash_list(training(fold)), "partition": ids, "files": {}}
    for k in sorted(set(ids.values())):
        fit = [r for r in rows if ids[r.key] != k]
        infer, _, _ = calibrate(fit, suite)
        for i, r in enumerate(rows):
            if ids[r.key] != k:
                continue
            a = infer(r.telemetry)
            path = out / f"{i:03d}.npz"
            with path.open("xb") as stream:
                np.savez(stream, **a.values, jac=a.jac, truth=r.target)
            info["files"][r.key] = [path.name, digest(path)]
    if set(info["files"]) != set(ids):
        raise ValueError("Incomplete predictions")
    (out / "index.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print(fold, len(rows), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("fold", choices=FOLDS)
    opt = parser.parse_args()
    prepare(opt.fold, opt.destination)
