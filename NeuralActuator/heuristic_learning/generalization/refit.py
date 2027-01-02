"""Rerun the fixed estimator and the inner-fold selector after deleting an outer group."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from splits import FOLDS, ROOT, hash_list, query, retained, suite_of, training

# isort: split
from estimators import fit
from force_data import PUSH, Trial, folds, load_trial, primary_error
from protocol import digest
from select_rules import check_causal, reduce_folds
from selected import SELECTION, train


def rank(suite: str, rows: list[Trial]) -> pd.DataFrame:
    data = []
    reference = None
    for i, (train_rows, left) in enumerate(folds(rows)):
        model = fit(train_rows, suite)
        check_causal(model, left[0].telemetry)
        for row in left:
            out = model(row.telemetry)
            if reference is None:
                reference = set(out)
            if set(out) != reference or len(out) != (37 if suite == PUSH else 20):
                raise ValueError("Missing candidate")
            for method, f in out.items():
                data.append((i, row.key, row.active, method, primary_error(suite, f, row.target)))
    return reduce_folds(pd.DataFrame(data, columns=["fold", "trial", "active", "candidate", "mae"]), rows)


def refit(fold: str, destination: Path) -> None:
    suite, rows = suite_of(fold), retained(fold)
    dest = destination / fold
    dest.mkdir(parents=True, exist_ok=False)
    scores = rank(suite, rows)
    scores.to_csv(dest / "inner.csv", index=False)
    winner = scores.iloc[0].candidate
    fixed = SELECTION[suite]
    alternative = "play1_1.5" if suite == PUSH else "trees"
    record = dict(
        fold=fold,
        fixed=fixed,
        nested=winner,
        alternative=alternative,
        training=hash_list(training(fold)),
        inner_sha256=digest(dest / "inner.csv"),
    )
    (dest / "choices.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    full, separate = fit(rows, suite), train(rows, suite)
    check_causal(full, rows[0].telemetry)
    for split in ("validation", "test"):
        out = {}
        for task, path in query(fold, split).items():
            x = load_trial(task, ROOT / path).telemetry
            pred = full(x)
            np.testing.assert_allclose(pred[fixed], separate(x), atol=1e-10, rtol=0)
            for key in ("fixed", "nested", "alternative"):
                out[key + "__" + task] = pred[record[key]]
        np.savez_compressed(dest / (split + ".npz"), **out)
    print(fold, winner, "complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS)
    args = parser.parse_args()
    for case in args.folds:
        refit(case, args.destination)
