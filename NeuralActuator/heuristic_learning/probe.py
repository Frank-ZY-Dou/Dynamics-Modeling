"""Compare sensor equations with a fixed motion controller on the public OMX recordings."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from equations import DT, Affine, Policy, Signals, lag, mean_past, tool_jacobian
from protocol import ROOT, classification, configuration, simulator, task_paths
from scipy.spatial import cKDTree

PUSH, LOAD, FAULT = "force_sensor", "weight_all", "motor_condition"
VARIANTS = ("dense", "sparse", "phases", "memory", "commands")
METHODS = ("released", "extended", *VARIANTS)


def load_csv(path: Path) -> dict:
    df = pd.read_csv(path)
    r = {}
    for name, col in [
        ("positions", "pos"),
        ("goal_positions", "goal_pos"),
        ("currents", "current"),
    ]:
        r[name] = df[[f"{col}{i}" for i in range(1, 6)]].to_numpy(float)
    r["aperture"] = df.aperture.to_numpy(float) / 1000
    r["goal_aperture"] = df.goal_aperture.to_numpy(float)
    r["forces"] = df[["force_x", "force_y", "force_z"]].replace(-999, 0).to_numpy(float)
    if not all(np.isfinite(d).all() for d in r.values()):
        raise ValueError("Nonfinite telemetry")
    return r


def grams(name: str) -> int:
    m = re.search(r"_(\d+)g$", name)
    return int(m.group(1)) if m else 0


def hysteresis(x: np.ndarray, low: float, high: float) -> np.ndarray:
    """Turn on above high. Retain the preceding state between thresholds."""
    changes = np.where((x > high) | (x < low), np.arange(len(x)), 0)
    return (x[np.maximum.accumulate(changes)] > high).astype(int)


def design(s: Signals, suite: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct causal terms separately for each recording, without state across boundaries."""
    r = s.reference
    v = (r - lag(r, 4)) / (4 * DT)
    amp = s.current / 1000
    short = mean_past(amp, 8)
    ripple = mean_past(abs(amp - lag(amp)), 8)
    speed_sign = np.tanh(v[:, :4] / 0.05)
    angle = np.cumsum(r[:, 1:4], axis=1)
    jac = tool_jacobian(r[:, :4])
    power = jac * short[:, None, :4]
    features = np.column_stack(
        [
            r,
            v,
            speed_sign,
            np.sin(angle),
            np.cos(angle),
            amp,
            short,
            abs(short),
            short[:, :4] * speed_sign,
            ripple,
            mean_past(amp, 48),
            np.tanh(amp * 10),
            power.reshape(len(v), -1),
            power.sum(axis=2),
            (amp - lag(amp)) ** 2,
            abs(amp - 2 * lag(amp) + lag(amp, 2)),
        ]
    )
    memory = np.column_stack([r, v, short, ripple])
    phase = hysteresis(abs(v[:, :4]).max(1), 0.02, 0.08)
    if suite == LOAD:
        phase += 2 * hysteresis(-short[:, 4], 0.12, 0.20)
    if suite == FAULT:
        features = mean_past(features, 128)
        memory = mean_past(memory, 128)
    return features, memory, phase


def choose_terms(x: np.ndarray, y: np.ndarray, budget: int = 16) -> list[int]:
    """Greedily reduce the joint ridge objective by adding one basis function at a time."""
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    gram = z.T @ z / len(z) + 0.001 * np.eye(z.shape[1])
    rhs = z.T @ (y - y.mean(0)) / len(z)
    chosen = []
    for _ in range(min(budget, len(gram))):
        gain = (rhs * rhs).sum(1) / gram.diagonal()
        gain[chosen] = -1
        j = int(gain.argmax())
        chosen.append(j)
        scale = gram[:, j] / gram[j, j]
        rhs -= np.outer(scale, rhs[j])
        gram -= np.outer(scale, gram[j])
        gram[j, j] = 1
    return chosen


@dataclass
class Lookup:
    scale: np.ndarray
    tree: cKDTree
    values: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> Lookup:
        scale = np.maximum(x.std(0), 1e-6)
        # Collapse tied training keys to avoid an arbitrary nearest-neighbor tie on repeated commands.
        keys, ids = np.unique(x / scale, axis=0, return_inverse=True)
        ids = ids.reshape(-1)
        total = np.zeros((len(keys), y.shape[1]))
        np.add.at(total, ids, y)
        return cls(scale, cKDTree(keys), total / np.bincount(ids)[:, None])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        k = min(21, len(self.values))
        _, ids = self.tree.query(x / self.scale, k=k, workers=1)
        return self.values[ids.reshape(len(x), k)].mean(1)


def fit_readouts(
    training: list[tuple[str, dict]], suite: str
) -> tuple[Callable[[Signals], dict[str, np.ndarray]], list[int]]:
    batches, targets = [], []
    for name, rec in training:
        signals = Signals.from_record(rec)
        batches.append(design(signals, suite))
        if suite == FAULT:
            targets.append(np.full((len(signals.current), 1), float("degrade" not in name)))
        else:
            targets.append(rec["forces"][:-1, 2:] if suite == LOAD else rec["forces"][:-1])
    x, mem, phase = (np.concatenate(t) for t in zip(*batches, strict=True))
    y = np.concatenate(targets)
    if x.shape[1] != 79 or mem.shape[1] != 20:
        raise ValueError("Unexpected feature count")
    idx = choose_terms(x, y)
    overall = Affine.fit(x, y)
    sparse = Affine.fit(x[:, idx], y)
    local = {j: Affine.fit(x[phase == j], y[phase == j]) for j in np.unique(phase) if (phase == j).sum() >= 128}
    lookup = Lookup.fit(mem, y)
    base = Lookup.fit(mem[:, :10], y)

    def evaluate(s: Signals) -> dict[str, np.ndarray]:
        u, m, phase = design(s, suite)
        full = overall(u)
        piecewise = full.copy()
        for j, equation in local.items():
            piecewise[phase == j] = equation(u[phase == j])
        return dict(
            zip(
                VARIANTS,
                [full, sparse(u[:, idx]), piecewise, lookup(m), base(m[:, :10])],
                strict=True,
            )
        )

    return evaluate, idx


def filtered(y: np.ndarray, s: Signals, suite: str, method: str) -> np.ndarray:
    if suite == PUSH:
        f = mean_past(y, 4)
        f[np.linalg.norm(f, axis=1) < 0.8] = 0
        return f
    if suite == LOAD:
        z = np.clip(mean_past(y, 12), -6, 0)
        if method == "commands":
            return z  # Neither the retrieval key nor the output filter may use current.
        free = mean_past(s.current[:, 4:5], 4) >= -200
        z[free & (abs(z) < 1.5)] = 0
        return z
    return np.clip(y, 0, 1)


def study(suite: str, remove: int, split: str, out: Path, archive: Path) -> dict:
    cfg = configuration(suite)
    if remove not in (0, 200, 300, 400, 500):
        raise ValueError("Unknown load")
    if cfg.get("current_lowpass_alpha", 0) or (remove and suite != LOAD):
        raise ValueError("Unsupported configuration")
    train = [
        (Path(p).parents[1].name, load_csv(ROOT / p))
        for p in cfg["datasets"]
        if not remove or grams(Path(p).parents[1].name) != remove
    ]
    paths = {k: p for k, p in task_paths(cfg, split).items() if not remove or grams(k) == remove}
    if not paths or len(train) != len(cfg["datasets"]) - (len(paths) * 8 if remove else 0):
        raise ValueError("Unexpected training filter")
    if remove and any(grams(name) == remove for name, _ in train):
        raise ValueError("Target mass in training fold")
    selected = Policy.fit(suite, "extended", train, simulator(cfg))
    predict, idx = fit_readouts(train, suite)
    methods = METHODS[1:] if remove else METHODS
    table = {name: {} for name in methods}
    for k, p in paths.items():
        rec = load_csv(p)
        s = Signals.from_record(rec)
        estimates = {name: filtered(y, s, suite, name) for name, y in predict(s).items()}
        _, f, prob = selected.predict(s)
        estimates["extended"] = target_head(suite, f, prob)
        if not remove:
            for name in ["released", "extended"]:
                with np.load(archive / f"{split}_{name}" / suite / f"{k}_rollout.npz") as a:
                    match = target_head(suite, a["force"], a["normal"])
                    if name == "extended":
                        np.testing.assert_allclose(estimates[name], match, rtol=0, atol=1e-9)
                    else:
                        estimates[name] = match
        for name, val in estimates.items():
            if not np.isfinite(val).all() or len(val) != len(s.command):
                raise ValueError("Invalid readout")
            if suite == FAULT:
                table[name][k] = val[:, 0].tolist()
            else:
                truth = rec["forces"][:-1]
                target = truth if suite == PUSH else truth[:, 2:3]
                if target.shape != val.shape:
                    raise ValueError("Target alignment")
                table[name][k] = float(np.abs(target - val).mean())
    result = {"terms": idx, "n_train": len(train), "n_test": len(paths), "scores": table}
    if suite == FAULT:
        labels = np.concatenate([np.full(len(table["extended"][k]), "degrade" in k) for k in paths])
        result["classification"] = {
            name: classification(np.concatenate(list(v.values())), labels) for name, v in table.items()
        }
    with out.open("x") as h:
        json.dump(result, h, allow_nan=False)
    return result


def target_head(suite: str, f: np.ndarray, p: np.ndarray) -> np.ndarray:
    if suite == FAULT:
        return p[:, None]
    return f if suite == PUSH else f[:, 2:]
