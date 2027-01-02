"""Post hoc check of joint displacement between matched push and replay commands."""

from __future__ import annotations

import csv
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from audit import require
from protocol import METHODS, configuration, task_paths


def match(push: pd.DataFrame, replay: pd.DataFrame) -> np.ndarray:
    """Return q_push - q_replay in radians, on the measured side of each step."""
    goals = [f"goal_pos{i}" for i in range(1, 6)] + ["goal_aperture"]
    arm = [f"pos{i}" for i in range(1, 5)]
    require(len(push) == len(replay) and len(push) >= 2, "Mismatched pair length")
    np.testing.assert_allclose(push[goals], replay[goals], rtol=0, atol=1e-12, equal_nan=False)
    return (push[arm].to_numpy() - replay[arm].to_numpy())[1:]


def compare_displacements(out: Path, split: str) -> list[dict]:
    suite = "force_sensor"
    paths = task_paths(configuration(suite), split)
    pairs = [k for k in paths if not k.endswith("_ref")]
    require(len(pairs) == 6 and all(k + "_ref" in paths for k in pairs), "Expected six matched pairs")
    rows = []
    for key in pairs:
        measured = match(pd.read_csv(paths[key]), pd.read_csv(paths[key + "_ref"]))
        row = {"split": split, "push": key, "steps": len(measured), "observed": np.abs(measured).mean()}
        for method in METHODS:
            folder = out / f"{split}_{method}" / suite
            with (
                np.load(folder / f"{key}_rollout.npz") as push,
                np.load(folder / f"{key}_ref_rollout.npz") as replay,
            ):
                delta = push["sim_q"][:, :4].astype(float) - replay["sim_q"][:, :4].astype(float)
            require(delta.shape == measured.shape, "Misaligned pair")
            row[method] = np.abs(delta - measured).mean()
        for field in ("observed", *METHODS):
            require(np.isfinite(row[field]), "Non-finite displacement")
            row[field] = float(np.rad2deg(row[field]))
        rows.append(row)
    return rows


def current_diagnostic(split: str) -> list[dict]:
    """Apply the proportional relation directly, with no fitting or simulation."""
    paths = task_paths(configuration("force_sensor"), split)
    pairs = [k for k in paths if not k.endswith("_ref")]
    require(len(pairs) == 6, "Expected six pairs")
    currents = [f"current{i}" for i in range(1, 5)]
    displacements = {}
    for key in pairs:
        a, b = (pd.read_csv(paths[k]) for k in (key, key + "_ref"))
        measured = np.rad2deg(match(a, b))
        di = (a[currents].to_numpy() - b[currents].to_numpy())[:-1]
        require(np.isfinite(di).all() and np.isfinite(measured).all(), "Non-finite telemetry")
        displacements[key] = measured, -di / 185.0

    identity = tuple(range(4))
    settings = [("zero", identity, 0), ("reversed", identity, -1)]
    settings.extend(("local" if perm == identity else "permuted", perm, 1) for perm in permutations(identity))
    rows = []
    for name, order, sign in settings:
        errors = {
            key: float(np.mean(np.abs(measured - sign * proxy[:, order])))
            for key, (measured, proxy) in displacements.items()
        }
        row = {"split": split, "rule": name, "channels": "".join(str(i + 1) for i in order)}
        rows.append({**row, **errors, "mean_deg": float(np.mean(list(errors.values())))})
    return rows


def save_pairs(out: Path, dest: Path) -> None:
    """Record the observed mean absolute displacement and each method's error in degrees."""
    with (dest / "deflection.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "push", "steps", "observed", *METHODS], lineterminator="\n")
        writer.writeheader()
        for split in ("validation", "test"):
            writer.writerows(compare_displacements(out, split))
    diagnostic = [r for split in ("validation", "test") for r in current_diagnostic(split)]
    with (dest / "current_check.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(diagnostic[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(diagnostic)
