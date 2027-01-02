"""Recompute scores from the saved arrays and pair the two selection policies by trial."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from check_feedback import CHECKS, verify
from feedback import POLICIES
from splits import CONTROLS, FOLDS, ROOT, query, suite_of

# isort: split
from force_data import PUSH
from selected import SELECTION


def records(source: Path, ranking: Path) -> pd.DataFrame:
    chosen = verify(ranking)
    joined = []
    for fold in FOLDS + CONTROLS:
        suite = suite_of(fold)
        report = pd.read_csv(source / f"{fold}.csv")
        idx = ["split", "task", "method"]
        if report.duplicated(idx).any() or set(report.fold) != {fold}:
            raise ValueError("Repeated record or incorrect fold")
        table = report.set_index(idx)
        expected = set()
        methods = {key: key for key in CHECKS} | chosen.get(fold, {}) | {"original": SELECTION[suite]}
        for split in ("validation", "test"):
            paths = query(fold, split)
            with np.load(source / f"{fold}_{split}.npz", allow_pickle=False) as w:
                keys = {m + "__" + k for m in methods for k in paths}
                if set(w.files) != keys or len(w.files) != len(keys):
                    raise ValueError("Unexpected archive contents")
                for k, path in paths.items():
                    y = pd.read_csv(ROOT / path)[["force_x", "force_y", "force_z"]].to_numpy(float)[:-1]
                    y[y == -999] = 0
                    on = np.linalg.norm(y, axis=1) > (2 if suite == PUSH else 0)
                    seen = {}
                    for m, name in methods.items():
                        entry = (split, k, m)
                        expected.add(entry)
                        row = table.loc[entry]
                        f = w[m + "__" + k]
                        if (
                            row.program != name
                            or row.frames != len(y)
                            or bool(row.active) != bool(np.any(y))
                            or y.shape != f.shape
                            or not np.isfinite(f).all()
                        ):
                            raise ValueError(entry)
                        if name in seen:
                            np.testing.assert_array_equal(seen[name], f)
                        seen[name] = f
                        err = np.abs(f - y)
                        primary = err.mean(axis=1) if suite == PUSH else err[:, 2]
                        norm = np.abs(np.linalg.norm(f, axis=1) - np.linalg.norm(y, axis=1))
                        np.testing.assert_allclose(
                            [primary.mean(), norm.mean(), primary[on].mean() if on.any() else np.nan],
                            [row.mae_N, row.magnitude_N, row.strong_N],
                            rtol=1e-9,
                            atol=1e-10,
                            equal_nan=True,
                        )
                    # The all-zero predictor gives a scale for scores in the absence of task information.
                    zero = np.abs(y).mean() if suite == PUSH else np.abs(y[:, 2]).mean()
                    table.loc[(split, k, slice(None)), "zero_predictor_N"] = zero
        if expected != set(table.index):
            raise ValueError("Incomplete recording table")
        joined.append(table.reset_index().assign(suite=suite, training="full" if fold in CONTROLS else "omitted"))
    return pd.concat(joined, ignore_index=True)


def contrast(results: pd.DataFrame) -> pd.DataFrame:
    use = results[(results.training == "omitted") & results.method.isin(POLICIES)]
    pairs = []
    for (suite, split), group in use.groupby(["suite", "split"]):
        data = group.pivot(index=["fold", "task", "active"], columns="method", values="mae_N")
        if data.isna().any().any() or set(data) != set(POLICIES):
            raise ValueError("Unpaired trial")
        active, empty = (data.xs(k, level="active") for k in (True, False))
        if (len(active), len(empty)) != ((6, 6) if suite == PUSH else (7, 8)):
            raise ValueError("Wrong trial counts")
        delta = active.groups - active.repetitions
        by_fold = delta.groupby(level="fold").mean()
        zero_penalty = (empty.groups - empty.repetitions).mean()
        wins = int((delta < 0).sum())
        passed = bool(delta.mean() < 0 and by_fold.mean() < 0 and 2 * wins > len(delta) and zero_penalty <= 0.010)
        pairs.append(
            dict(
                suite=suite,
                split=split,
                repetitions_N=active.repetitions.mean(),
                groups_N=active.groups.mean(),
                difference_N=delta.mean(),
                equal_group_difference_N=by_fold.mean(),
                lower=wins,
                total=len(delta),
                repetitions_empty_N=empty.repetitions.mean(),
                groups_empty_N=empty.groups.mean(),
                empty_penalty_N=zero_penalty,
                meets_on_split=passed,
            )
        )
    return pd.DataFrame(pairs)


def write(ranking: Path, scores: Path, destination: Path) -> None:
    df = records(scores, ranking)
    pairs = contrast(df)
    active = ["mae_N", "magnitude_N", "strong_N", "zero_predictor_N"]
    destination.mkdir(exist_ok=False, parents=True)
    df.to_csv(destination / "trials.csv", index=False, float_format="%.12g")
    pairs.to_csv(destination / "paired.csv", index=False, float_format="%.12g")
    for level, index in (("aggregate", ["training"]), ("groups", ["fold", "program"])):
        keys = ["suite", "split", "method", *index]
        d = df[df.active].groupby(keys)[active].mean()
        d["empty_N"] = df[~df.active].groupby(keys).mae_N.mean()
        d["recordings"] = df[df.active].groupby(keys).size()
        if d.isna().any().any():
            raise ValueError("Missing measurements")
        d.to_csv(destination / f"{level}.csv", float_format="%.12g")
    print(pairs.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.ranking, args.scores, args.output)
