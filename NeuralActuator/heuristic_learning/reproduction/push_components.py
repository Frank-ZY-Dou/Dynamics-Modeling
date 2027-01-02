"""Resolve the errors of two recorded force estimators along and across the measured push."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASKS = tuple(f"force_{axis}_{sign}" for axis in "xyz" for sign in ("plus", "minus"))
METHODS = {"released": "released", "selected": "consensus"}


def decompose(measured: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    """Average over frames within a push, retaining estimates of zero on strong frames."""
    f, p = (np.asarray(a, dtype=np.float64) for a in (measured, predicted))
    if f.ndim != 2 or f.shape[1] != 3 or p.shape != f.shape or not np.isfinite([f, p]).all():
        raise ValueError("Expected finite, aligned T by 3 force vectors")

    magnitude = np.linalg.norm(f, axis=1)
    strong = magnitude > 2.0
    if not strong.any() or strong.all():
        raise ValueError("Both force intervals must contain frames")
    error = p - f
    component = np.abs(error).mean(axis=1)
    length = abs(np.linalg.norm(p, axis=1) - magnitude)

    # Use the sensor direction at this instant, even on oblique pushes.
    unit = f[strong] / magnitude[strong, None]
    projection = (error[strong] * unit).sum(axis=1)
    transverse = np.linalg.norm(error[strong] - projection[:, None] * unit, axis=1)
    return {
        "frames": len(f),
        "strong_frames": int(strong.sum()),
        "component_N": component.mean(),
        "magnitude_N": length.mean(),
        "weak_component_N": component[~strong].mean(),
        "weak_magnitude_N": length[~strong].mean(),
        "strong_component_N": component[strong].mean(),
        "strong_magnitude_N": length[strong].mean(),
        "strong_parallel_N": abs(projection).mean(),
        "strong_transverse_N": transverse.mean(),
    }


def analyze(raw: Path) -> list[dict]:
    """Verify alignment with the published benchmark before reporting secondary metrics."""
    with (ROOT / "force_study/results/trials.csv").open(newline="") as file:
        refs = [
            row
            for row in csv.DictReader(file)
            if row["suite"] == "force_sensor" and row["task"] in TASKS and row["method"] in METHODS
        ]
    lookup = {(r["split"], r["task"], r["method"]): r for r in refs}
    if len(lookup) != len(refs) or len(lookup) != 2 * len(TASKS) * len(METHODS):
        raise ValueError("Expected one reference per split, trial and method")

    rows = []
    for split in ("validation", "test"):
        for task in TASKS:
            trial = ROOT.parent / "data" / "force_sensor" / task / split / "001.csv"
            with trial.open(newline="") as file:
                labels = np.array([[float(row[f"force_{k}"]) for k in "xyz"] for row in csv.DictReader(file)])
            target = np.where(labels[:-1] == -999, 0.0, labels[:-1])
            with np.load(raw / f"{split}_force_sensor_{task}.npz", allow_pickle=False) as archive:
                for method, key in METHODS.items():
                    reference = lookup[split, task, method]
                    result = decompose(target, archive[key])
                    if result["frames"] != int(reference["frames"]):
                        raise ValueError(f"Unexpected trial length for {task}")
                    np.testing.assert_allclose(
                        [result[k] for k in ("component_N", "magnitude_N", "strong_component_N")],
                        [float(reference[k]) for k in ("xyz_N", "norm_error_N", "over_2N")],
                        atol=1e-6,
                        rtol=0,
                        err_msg=f"{split}, {task}, {method}",
                    )
                    rows.append({"split": split, "task": task, "method": method, **result})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Raw prediction directory from force_study/evaluate.py")
    parser.add_argument("output", type=Path, help="New CSV file for the 24 trial and method rows")
    args = parser.parse_args()
    rows = analyze(args.raw)
    with args.output.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if k.endswith("_N") else v for k, v in row.items()})
    for split in ("validation", "test"):
        for method in METHODS:
            trials = [r for r in rows if r["split"] == split and r["method"] == method]
            print(split, method)
            for k in rows[0]:
                if k.endswith("_N"):
                    print(f"  {k} {np.mean([r[k] for r in trials]):.6f}")


if __name__ == "__main__":
    main()
