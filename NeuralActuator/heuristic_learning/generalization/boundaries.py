"""Post hoc checks of damping, the push threshold and the heaviest payload."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from calibration import SCALE
from measure import SPLITS, metrics
from splits import FOLDS, ROOT, query

# isort: split
from equations import gravity_coefficients
from force_data import PUSH, Signals, load_trial
from observer import trace
from protocol import configuration, simulator


def static_push(s: Signals, gravity: np.ndarray, damping: float) -> np.ndarray:
    """Apply the static model with the same geometry used by the fitted reaction."""
    m = trace(s)
    phi = np.cumsum(m.q[:, 1:], axis=1)
    residual = m.amps / SCALE - np.column_stack([np.sin(phi), np.cos(phi)]) @ gravity
    gram = m.jac @ m.jac.transpose(0, 2, 1)
    inverse = np.linalg.solve(gram + np.eye(3) * damping**2, -m.jac)
    return np.einsum("tij,tj->ti", inverse, residual)


def compare(source: Path, output: Path) -> None:
    gravity = gravity_coefficients(simulator(configuration(PUSH)))
    pushes = []
    loads = []
    for split in SPLITS:
        for fold in FOLDS[:3]:
            with np.load(source / f"{fold}_{split}.npz", allow_pickle=False) as saved:
                for task, path in query(fold, split).items():
                    trial = load_trial(task, ROOT / path)
                    options = {"fitted": saved[f"groups__{task}"]}
                    for mm in (10, 50):
                        raw = static_push(trial.telemetry, gravity, mm / 1000)
                        options[f"static_{mm}mm"] = raw
                        options[f"static_{mm}mm_cut"] = raw * (np.linalg.norm(raw, axis=1, keepdims=True) > 1.3)
                    np.testing.assert_allclose(options["static_10mm"], saved[f"static__{task}"], rtol=0, atol=1e-10)
                    for method, f in options.items():
                        row = metrics(PUSH, trial, f)
                        row["above_1N"] = np.mean(np.linalg.norm(f, axis=1) > 1)
                        pushes.append(dict(split=split, axis=fold, task=task, method=method, **row))
        task = "pick_place_500g"
        trial = load_trial(task, ROOT / query("500g", split)[task])
        on = trial.target[:, 2] < 0
        np.testing.assert_allclose(trial.target[on, 2], -4.9, atol=1e-7)
        with np.load(source / f"500g_{split}.npz", allow_pickle=False) as saved:
            for name in sorted(key for key in saved.files if key.endswith("__" + task)):
                down = -saved[name][on, 2]
                loads.append(
                    dict(
                        split=split,
                        task=task,
                        method=name.split("__")[0],
                        frames=on.sum(),
                        mean_N=down.mean(),
                        mae_N=np.mean(np.abs(down - 4.9)),
                        above_400g=np.sum(down > 3.920001),
                    )
                )
    output.mkdir(parents=True, exist_ok=False)
    df = pd.DataFrame(pushes)
    df.to_csv(output / "cutoff_trials.csv", index=False, float_format="%.12g")
    pd.DataFrame(loads).to_csv(output / "upper_endpoint.csv", index=False, float_format="%.12g")
    active = df[df.active].groupby(["split", "method"])[["mae_N", "magnitude_N", "strong_N"]].mean()
    controls = df[~df.active].groupby(["split", "method"])[["mae_N", "above_1N"]].mean()
    summary = active.join(controls.add_prefix("replay_"))
    summary.to_csv(output / "cutoff.csv", float_format="%.12g")
    print(summary.round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    compare(opt.source, opt.output)
