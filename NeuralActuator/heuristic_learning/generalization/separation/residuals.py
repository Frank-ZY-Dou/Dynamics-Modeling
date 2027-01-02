"""Causal identification of torque response and separate support cues."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "identification"))
from observations import (  # noqa: E402
    FOLDS,
    FrameSeries,
    calibrate,
    digest,
    guard,
    hash_list,
    partition,
    retained,
    suite_of,
    training,
)

# isort: split
from equations import lag, mean_past  # noqa:E402
from estimators import tree  # noqa:E402
from intervals import turning  # noqa:E402
from memory_laws import play  # noqa:E402


def rolling(x: np.ndarray, n: int) -> np.ndarray:
    a = np.cumsum(x, axis=0)
    y = a.copy()
    y[n:] -= a[:-n]
    return y


def drift(a: np.ndarray, r: np.ndarray) -> dict:
    """Partial out one constant per joint, using only the observed window."""
    t = np.arange(1, len(r) + 1)
    tot = np.minimum(t, 24).astype(float)
    ar = np.einsum("tji,tj->ti", a, r)
    aa = a.transpose(0, 2, 1) @ a
    yr = rolling(r, 24)
    energy = rolling(np.sum(r * r, axis=1), 24) - (yr * yr).sum(1) / tot
    out = {}
    for n, tag in ((8, "step"), (24, "constant")):
        x = rolling(a, n)
        s = rolling(aa, n)
        gram = s - x.transpose(0, 2, 1) @ x / tot[:, None, None]
        rhs = rolling(ar, n) - np.einsum("tji,tj->ti", x, yr) / tot[:, None]
        e, u = np.linalg.eigh(gram)
        cutoff = 1e-9 * np.maximum(1, np.max(np.abs(s), axis=(1, 2)))[:, None]
        inv = (u * np.where(e > cutoff, 1 / np.maximum(e, 1e-16), 0)[:, None, :]) @ u.transpose(0, 2, 1)
        power = np.einsum("ti,tij,tj->t", rhs, inv, rhs)
        power = np.clip(power, 0, np.maximum(0, energy))
        out[tag] = np.sqrt(power / tot)[:, None]
        out[tag + "_ratio"] = np.sqrt(np.clip(gram[:, 2, 2] / np.maximum(s[:, 2, 2], 1e-12), 0, 1))[:, None]
        out[tag + "_unexplained"] = np.sqrt(np.maximum(0, energy - power) / tot)[:, None]
    return out


def evidence(m: FrameSeries, scale: np.ndarray) -> dict:
    """No vector estimates enter the detector, including in its training design."""
    v = m.values
    q = v["Q"]
    r = v["I"] / 0.561 - v["H"]
    h = r / scale
    a = -m.jac.transpose(0, 2, 1) / scale[:, None]
    parts = drift(a, h)
    out = {
        "raw": r,
        "diff": r - v["R"],
        "slow": mean_past(r, 8),
        "step": parts["step"],
        "drift": parts["constant"],
        "left": parts["step_unexplained"],
        "sens": parts["constant_ratio"],
        "step_sens": parts["step_ratio"],
        "travel": play(q, 0.025),
    }
    return out


def design(v: dict, push: bool, kind: str) -> np.ndarray:
    r = v["raw"]
    short = v["slow"]
    physical = [v[k] for k in ("step", "drift", "left", "sens", "step_sens")]
    physical.extend(
        [
            np.linalg.norm(x, axis=1)
            for x in (
                short,
                r - lag(r, 4),
                mean_past(r, 4) - mean_past(r, 24),
                v["V"],
                v["diff"],
                v["R"],
                mean_past(v["R"], 8),
            )
        ]
    )
    physical.extend([np.sum(short * v["R"], axis=1), np.sum(v["V"] * short, axis=1)])
    gripper = [v["ig"], mean_past(v["ig"], 4), mean_past(v["ig"], 16), v["grip"], v["grip"] - lag(v["grip"], 12)]
    if not push:
        physical.extend([r, short, v["V"], v["travel"], v["R"], mean_past(v["I"], 6), v["Z"]])
        if kind != "arm":
            physical.extend(gripper)
    if kind == "no_drift":
        physical = physical[5:]
    return np.column_stack(physical)


def terms(m: FrameSeries, variant: str) -> np.ndarray:
    v = m.values
    speed, _ = turning(v["Q"])
    angles = np.cumsum(v["Q"][:, 1:], axis=1)
    features = [v["H"]]
    features.extend([np.tile(a[:, None], (1, 4)) for a in np.column_stack([np.sin(angles), np.cos(angles)]).T])
    if variant != "posture":
        features.extend([speed, np.tanh(speed / 0.07)])
    if variant == "memory":
        features.extend([play(v["Q"], 0.01), play(v["Q"], 0.06)])
    return np.stack(features, axis=2)


@dataclass
class Response:
    variant: str
    coeff: np.ndarray
    offset: np.ndarray
    slope: np.ndarray
    sigma: np.ndarray
    leverage: np.ndarray

    def torque(self, m: FrameSeries) -> np.ndarray:
        u = m.values["I"] / 0.561 - m.values["H"]
        return (u - self.offset - np.einsum("tjk,jk->tj", terms(m, self.variant), self.coeff)) / self.slope


def response(data: list, variant: str) -> Response:
    """Fit r = offset + nuisance @ coeff + slope * load_torque with a unit slope prior."""
    raw = np.vstack([m.values["I"] / 0.561 - m.values["H"] for _, m, _ in data])
    tau = np.vstack([m.jt(y if m.push else -y[:, 2:]) for _, m, y in data])
    basis = np.vstack([terms(m, variant) for _, m, _ in data])
    mass = np.concatenate([np.full(len(y), 1 / len(y)) for _, _, y in data])
    mass = mass / mass.sum()
    mu = np.sum(basis * mass[:, None, None], axis=0)
    scale = np.maximum(np.sqrt(np.sum((basis - mu) ** 2 * mass[:, None, None], axis=0)), 1e-5)
    betas, intercepts, slopes, sigmas, information = [], [], [], [], []
    for j in range(4):
        x = np.column_stack([np.ones(len(mass)), (basis[:, j] - mu[j]) / scale[j]])
        c = tau[:, j]
        y = raw[:, j]
        w = mass.copy()
        for _ in range(3):
            gram = (x.T * w) @ x + 0.01 * np.diag(np.r_[0, np.ones(x.shape[1] - 1)])
            projection = np.linalg.solve(gram, x.T * w)
            cx = projection @ c
            i = max(0.0, float((w * c) @ (c - x @ cx)))
            # Residualization after regularization is one-sided.
            slope = np.clip((float((w * (c - x @ cx)) @ y) + 0.001) / (i + 0.001), 0.25, 2.5)
            nuisance = projection @ (y - slope * c)
            err = y - slope * c - x @ nuisance
            w = mass * np.minimum(1, 0.08 / np.maximum(np.abs(err), 1e-8))
        beta = nuisance[1:] / scale[j]
        betas.append(beta)
        intercepts.append(nuisance[0] - mu[j] @ beta)
        slopes.append(slope)
        information.append(i)
        sigmas.append(max(0.025, np.sqrt(mass @ (err**2)) / slope))
    return Response(variant, *[np.asarray(part) for part in (betas, intercepts, slopes, sigmas, information)])


def pool_force(m: FrameSeries, res: np.ndarray, sigma: np.ndarray, n: int) -> np.ndarray:
    """Finite-window virtual work. Do not reset or mask by a contact estimate."""
    a = -m.jac.transpose(0, 2, 1) if m.push else m.values["Z"][:, :, None]
    w = 1 / sigma**2
    at = a.transpose(0, 2, 1) * (w / w.mean())
    gram = rolling(at @ a, n)
    rhs = rolling(at @ res[:, :, None], n)
    duration = np.minimum(n, np.arange(1, len(res) + 1))
    penalty = (0.04 if m.push else 0.012) ** 2 * duration[:, None, None]
    return np.linalg.solve(gram + penalty * np.eye(a.shape[2]), rhs)[:, :, 0]


def conditional(m: FrameSeries, models: dict) -> dict:
    model = models["memory"]
    torque = model.torque(m)
    horizon = 4 if m.push else 12
    base = pool_force(m, torque, model.sigma, horizon)
    out = {
        "T": base,
        "inst": pool_force(m, torque, model.sigma, 1),
        "long": pool_force(m, torque, model.sigma, 32 if m.push else 90),
        "equal": pool_force(m, torque, np.ones(4), horizon),
        "torque": torque,
    }
    for variant in ("posture", "speed"):
        alt = models[variant]
        out[variant] = pool_force(m, alt.torque(m), alt.sigma, horizon)
    if not m.push:
        j = m.values["J"]
        n = m.values["N"]
        for limit, key in [(36, "short"), (118, "held")]:
            den = rolling(j.sum(1, keepdims=True), limit)
            num = rolling(n.sum(1, keepdims=True), limit)
            out[key] = (np.maximum(base, 0) + num) / (1 + den)
            out[key + "_info"] = den
    return out


def fit_model(fit: list):
    push = fit[0][1].push
    empty = [(m.values["I"] / 0.561 - m.values["H"]) ** 2 for _, m, y in fit if not y.any()]
    scale = np.sqrt(np.maximum(np.mean([x.mean(0) for x in empty], axis=0), 0.03**2))
    models = {name: response(fit, name) for name in ("memory", "speed", "posture")}
    targets = np.concatenate([np.linalg.norm(y, axis=1) > (1.0 if push else 0.0) for _, _, y in fit])
    features = [m.values | evidence(m, scale) for _, m, _ in fit]
    variants = ["main", "no_drift"] if push else ["main", "no_drift", "arm"]
    classifiers = {
        k: tree(np.vstack([design(v, push, k) for v in features]), targets[:, None].astype(float), 40) for k in variants
    }

    def transform(m: FrameSeries) -> FrameSeries:
        if m.push != push:
            raise ValueError("Family mismatch")
        v = m.values | evidence(m, scale)
        for key, model in classifiers.items():
            v["support_" + key] = model.predict(design(v, push, key))[:, None]
        v.update(conditional(m, models))
        return FrameSeries(m.jac, v, push)

    return transform, models


def prepare(dest: Path, fold: str) -> None:
    guard(fold)
    rows, suite = retained(fold), suite_of(fold)
    ids = partition(rows, suite)["groups"]
    out = dest / fold
    out.mkdir(exist_ok=False, parents=True)
    info = {"fit": hash_list(training(fold)), "partition": ids, "files": {}}
    for k in sorted(set(ids.values())):
        sample = [r for r in rows if ids[r.key] != k]
        base, fit, law = calibrate(sample, suite)
        transform, _ = fit_model(fit)
        for i, r in enumerate(rows):
            if ids[r.key] != k:
                continue
            m = transform(base(r.telemetry))
            f = out / f"{i:03d}.npz"
            with f.open("xb") as file:
                np.savez(file, **m.values, truth=r.target, jac=m.jac)
            info["files"][r.key] = [f.name, digest(f)]
    if set(info["files"]) != set(ids):
        raise ValueError
    (out / "index.json").write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    print(fold, "ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("fold", choices=FOLDS)
    opt = parser.parse_args()
    prepare(opt.dest, opt.fold)
