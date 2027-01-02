"""Descriptive controls for training coverage and the payload output alphabet."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from splits import FOLDS, ROOT, query, retained, suite_of, training

# isort: split
from estimators import fit
from force_data import LOAD, PUSH, Trial, load_trial, primary_error
from selected import SELECTION, train


def stratum(task: str) -> str:
    if task.startswith("force_"):
        return "replay" if task.endswith("_ref") else "push"
    return task if task.endswith("_no_force") else task.rsplit("_", 1)[0]


def balanced(rows: list[Trial], fold: str, offset: int) -> list[Trial]:
    """Rotate within-task repeats. Allocate any remainder by cycling across tasks."""
    wanted = Counter(map(stratum, training(fold).values()))
    keep = set()
    for category, quota in sorted(wanted.items()):
        tasks = sorted({r.task for r in rows if stratum(r.task) == category})
        base, extra = divmod(quota, len(tasks))
        for k, task in enumerate(tasks):
            count = base + int((k - offset) % len(tasks) < extra)
            keep.update((task, 1 + (offset + k + j) % 8) for j in range(count))
    subset = [r for r in rows if (r.task, r.repeat) in keep]
    if Counter(stratum(r.task) for r in subset) != wanted or {r.task for r in subset} != {r.task for r in rows}:
        raise ValueError("Training support or count mismatch")
    if suite_of(fold) == PUSH and any((r.task + "_ref", r.repeat) not in keep for r in subset if r.active):
        raise ValueError("Unpaired push")
    return subset


def floor(trial: Trial, levels: np.ndarray) -> float:
    """The scoring function alone uses the target to compute a bound."""
    return float(np.abs(trial.target[:, 2, None] - levels).min(axis=1).mean())


def compute(out: Path, rules: Path, suite: str) -> None:
    rows = retained("all_push" if suite == PUSH else "all_load")
    folds = [fold for fold in FOLDS if suite_of(fold) == suite]
    cases = {
        (fold, split, task): load_trial(task, ROOT / path)
        for fold in folds
        for split in ("validation", "test")
        for task, path in query(fold, split).items()
    }
    out.mkdir(parents=True, exist_ok=True)
    data = []
    for offset in range(8):
        fits = {}
        for (fold, split, task), trial in cases.items():
            budget = len(training(fold))
            if budget not in fits:
                fits[budget] = train(balanced(rows, fold, offset), suite)
            values = fits[budget](trial.telemetry)
            data.append((fold, split, task, trial.active, offset, budget, primary_error(suite, values, trial.target)))
        print(suite, offset, flush=True)
    columns = ["fold", "split", "task", "active", "offset", "count", "matched_N"]
    pd.DataFrame(data, columns=columns).to_csv(out / f"matched_{suite}.csv", index=False, float_format="%.10g")
    if suite == PUSH:
        return

    comparison = []
    for fold in folds:
        subset = retained(fold)
        model = fit(subset, LOAD)
        levels = np.unique(np.concatenate([r.target[:, 2] for r in subset]))
        for (group, split, task), trial in cases.items():
            if fold != group:
                continue
            result = model(trial.telemetry)
            median = result[SELECTION[LOAD]]
            with np.load(rules / fold / f"{split}.npz", allow_pickle=False) as original:
                np.testing.assert_allclose(median, original["fixed__" + task], atol=1e-10, rtol=0)
            if not np.isin(median[:, 2], levels).all():
                raise ValueError("Output outside the training levels")
            bound = floor(trial, levels)
            mae = primary_error(LOAD, median, trial.target)
            mean_mae = primary_error(LOAD, result["levels4_0"], trial.target)
            if bound > mae + 1e-12:
                raise ValueError("Inconsistent bound")
            comparison.append((fold, split, task, trial.active, bound, mae, mean_mae))
    columns = ["fold", "split", "task", "active", "bound_N", "median_N", "mean_N"]
    pd.DataFrame(comparison, columns=columns).to_csv(out / "levels.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("rules", type=Path)
    parser.add_argument("suite", choices=(PUSH, LOAD))
    args = parser.parse_args()
    compute(args.output, args.rules, args.suite)
