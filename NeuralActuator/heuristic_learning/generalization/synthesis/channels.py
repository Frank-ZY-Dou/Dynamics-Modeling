"""Cross-fit the shared sensor channels. A program never receives a trial object."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from splits import FOLDS, hash_list, retained, suite_of, training  # noqa: E402

# isort: split
from equations import Affine, Signals, gravity_coefficients  # noqa: E402
from estimators import combine, tree  # noqa: E402
from feedback import partition  # noqa: E402
from force_data import PUSH, Trial  # noqa: E402
from memory_laws import fit_torque, projected_terms  # noqa: E402
from observer import noise_floor, trace, view  # noqa: E402
from protocol import configuration, digest, simulator  # noqa: E402


@dataclass
class FrameSeries:
    """All T rows available for vectorization. Time operators are causal."""

    jac: np.ndarray
    values: dict[str, np.ndarray]
    push: bool

    def solve(self, torque: np.ndarray, damping: float) -> np.ndarray:
        if torque.shape != self.values["I"].shape or not 0.005 <= damping <= 0.15:
            raise ValueError("solve needs four joint torques and a damping length")
        if self.push:
            mat = self.jac @ self.jac.transpose(0, 2, 1) + damping**2 * np.eye(3)
            return np.linalg.solve(mat, -self.jac @ torque[:, :, None])[:, :, 0]
        z = self.jac[:, 2]
        return ((z * torque).sum(1) / ((z * z).sum(1) + damping**2))[:, None]

    def jt(self, force: np.ndarray) -> np.ndarray:
        if force.shape != self.values["F"].shape:
            raise ValueError("jt needs output-shaped force")
        if self.push:
            return -np.einsum("tij,ti->tj", self.jac, force)
        return self.jac[:, 2] * force


def learn(rows: list[Trial], suite: str) -> Callable[[Signals], FrameSeries]:
    push = suite == PUSH
    gravity = gravity_coefficients(simulator(configuration(suite)))
    states = [trace(r.telemetry) for r in rows]
    bias = noise_floor(rows, states)
    views = [view(suite, m, bias) for m in states]
    y = np.vstack([r.target for r in rows])
    mask = np.any(y != 0, axis=1)
    gate = tree(combine(views, "gate"), mask[:, None].astype(float), 40)
    if push:
        bases = np.concatenate([projected_terms(m) for m in states])[mask]
        coeff = fit_torque(bases, y[mask], 0.001)
    else:
        model = Affine.fit(combine(views, "local"), y[:, 2:], 0.005)

    def infer(s: Signals) -> FrameSeries:
        m = trace(s)
        a = view(suite, m, bias)
        phi = np.cumsum(m.q[:, 1:], axis=1)
        values = {
            "I": m.amps,
            "Q": m.q,
            "V": m.velocity,
            "Z": m.jac[:, 2],
            "grip": m.grip[:, :1],
            "ig": s.current[:, 4:5] / 1000,
            "H": np.column_stack([np.sin(phi), np.cos(phi)]) @ gravity,
            "R": (m.amps - bias(m.bias)) / 0.561,
            "F": projected_terms(m) @ coeff if push else -model(a.local),
            "p": gate.predict(a.gate).reshape(-1, 1),
        }
        series = FrameSeries(m.jac, values, push)
        values["B"] = series.solve(m.amps / 0.561 - values["H"], 0.05)
        values["C"] = series.solve(values["R"], 0.05)
        return series

    return infer


def crossfit(fold: str, dest: Path) -> None:
    rows, suite = retained(fold), suite_of(fold)
    ids = partition(rows, suite)["groups"]
    out = dest / fold
    out.mkdir(exist_ok=False, parents=True)
    info = {"fit": hash_list(training(fold)), "partition": ids, "files": {}}
    for k in sorted(set(ids.values())):
        fit = [r for r in rows if ids[r.key] != k]
        infer = learn(fit, suite)
        for i, r in enumerate(rows):
            if ids[r.key] != k:
                continue
            a = infer(r.telemetry)
            path = out / f"{i:03d}.npz"
            with path.open("xb") as stream:
                np.savez(stream, **a.values, jac=a.jac, truth=r.target)
            info["files"][r.key] = [path.name, digest(path)]
    if set(info["files"]) != set(ids):
        raise ValueError("Missing inner prediction")
    (out / "index.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    print(fold, len(rows), "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS)
    opt = parser.parse_args()
    for fold in opt.folds:
        crossfit(fold, opt.destination)
