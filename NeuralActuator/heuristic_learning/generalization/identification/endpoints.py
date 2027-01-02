"""Recording-level aggregation. Preserve each attribution and search run."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from experiment import CONDITIONS, FOLDS, RUNS, SPLITS, digest, query

METRICS = [
    "mae_N",
    "strong_N",
    "magnitude_N",
    "carry_bias_N",
    "carry_prediction_N",
    "carry_target_N",
    "frac_above_1N",
    "loaded_error_contribution",
    "zero_error_contribution",
]


def pool(table: pd.DataFrame) -> pd.DataFrame:
    keys = ["fold", "split", "task", "active", "frames", "carrying", "method"]
    pooled = table.copy()
    is_run = pooled.method.str.startswith(("adaptive_", "blind_"))
    pooled.loc[is_run, "method"] = pooled.loc[is_run, "method"].str.slice(stop=-2)
    for task, grp in pooled.groupby(["fold", "split", "task"]):
        counts = grp.method.value_counts()
        if set(counts[counts > 1].index) != {
            f"{a}_{b}" for a, b in product(CONDITIONS, ("observation_only", "decision_only", "full", "last"))
        }:
            raise ValueError(task)
        if counts.max() != len(RUNS):
            raise ValueError("Inconsistent number of repetitions")
    pooled = pooled.groupby(keys, as_index=False)[METRICS].mean()
    return pooled


def consistent(a: pd.DataFrame, b: pd.DataFrame, empty_change: float) -> dict:
    diff = a.mae_N - b.mae_N
    group = float(diff.groupby(level=0).mean().mean())
    return dict(
        recording_delta=float(diff.mean()),
        group_delta=group,
        lower=int((diff < 0).sum()),
        leave_group_max_delta=max(
            float(diff.drop(index=g, level=0).mean())
            for g in diff.index.levels[0]
            if g in diff.index.get_level_values(0)
        ),
        passes=bool(diff.mean() < 0 and group < 0 and (diff < 0).sum() > len(diff) / 2 and empty_change <= 0.01),
    )


def endpoints(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    res, comparisons = [], []
    for push, split in product((True, False), SPLITS):
        grp = p[(p.split == split) & (p.fold.isin(FOLDS[:3]) == push)]

        def view(method: str, active: bool, group: pd.DataFrame = grp):
            return group[(group.method == method) & (group.active == active)].set_index(["fold", "task"]).sort_index()

        mech = view("mechanical", True)
        empty = view("mechanical", False)
        for method in sorted(grp.method.unique()):
            a = view(method, True)
            z = view(method, False)
            if len(a) != (6 if push else 7) or len(z) != (6 if push else 8):
                raise ValueError("Incomplete trial set")
            label = dict(suite="push" if push else "load", split=split, method=method)
            row = dict(
                **label,
                active_N=a.mae_N.mean(),
                strong_N=a.strong_N.mean(),
                empty_N=z.mae_N.mean(),
                macro_N=a.mae_N.groupby(level=0).mean().mean(),
                magnitude_N=a.magnitude_N.mean(),
                alarm_fraction=z.frac_above_1N.mean(),
                active_lower=int((a.mae_N < mech.mae_N).sum()),
                empty_lower=int((z.mae_N < empty.mae_N).sum()),
            )
            stable = bool((a.mae_N - mech.mae_N).mean() <= 0.01)
            if push:
                row["target_met"] = bool(
                    stable
                    and row["empty_lower"] >= 4
                    and (z.mae_N - empty.mae_N).mean() < 0
                    and (a.strong_N - mech.strong_N).mean() <= 0.01
                )
            else:
                heavy = a.loc["500g"].iloc[0]
                ref = mech.loc["500g"].iloc[0]
                row.update(
                    heavy_N=heavy.mae_N,
                    heavy_bias_N=heavy.carry_bias_N,
                    heavy_carry_N=heavy.strong_N,
                    heavy_read_N=heavy.carry_prediction_N,
                    heavy_better=bool(heavy.mae_N < ref.mae_N and abs(heavy.carry_bias_N) < abs(ref.carry_bias_N)),
                )
                row["target_met"] = bool(row["heavy_better"] and stable and (z.mae_N - empty.mae_N).mean() <= 0.01)
            res.append(row)
            for refname in ("mechanical", "anchor", "blind_full"):
                empty_delta = float((z.mae_N - view(refname, False).mae_N).mean())
                comparisons.append(
                    dict(
                        **label,
                        reference=refname,
                        empty_delta=empty_delta,
                        **consistent(a, view(refname, True), empty_delta),
                    )
                )
    return pd.DataFrame(res), pd.DataFrame(comparisons)


def compile_results(folder: Path, dest: Path) -> None:
    if (folder / "complete").read_text().strip() != digest(folder / "trials.csv"):
        raise ValueError("Scoring incomplete")
    rows = pd.read_csv(folder / "trials.csv")
    keys = {(f, s, t) for f, s in product(FOLDS, SPLITS) for t in query(f, s)}
    if set(zip(rows.fold, rows.split, rows.task, strict=True)) != keys:
        raise ValueError("Unexpected keys")
    if rows.duplicated(["fold", "split", "task", "method"]).any():
        raise ValueError("Duplicate")
    pooled = pool(rows)
    table, comparisons = endpoints(pooled)
    dest.mkdir(exist_ok=False, parents=True)
    for name, t in [("pooled", pooled), ("summary", table), ("comparisons", comparisons)]:
        t.to_csv(dest / (name + ".csv"), index=False, float_format="%.12g")
    for name in ("trials", "components", "phases"):
        (dest / (name + ".csv")).write_bytes((folder / (name + ".csv")).read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    compile_results(args.folder, args.dest)
