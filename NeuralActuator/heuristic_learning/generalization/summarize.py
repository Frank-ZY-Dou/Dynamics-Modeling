"""Check completeness, independently rescore saved trajectories and form paired contrasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from measure import CONTROLS, FOLDS, LOAD, PUSH, ROOT, RULES, SEEDS, SPLITS, query, suite_of, training

# isort: split
from protocol import digest


def read_scores(source: Path) -> tuple[pd.DataFrame, dict]:
    meta = json.loads((source / "receipts.json").read_text())
    scores = source / "trials.csv"
    if digest(scores) != meta["trials"]:
        raise ValueError("Scores have changed")
    t = pd.read_csv(scores)
    mode = meta["mode"]
    if mode == "telemetry" and meta["seeds"] == [0]:
        folds = FOLDS + CONTROLS
        methods = ("telemetry",)
    elif mode == "simulation" and tuple(meta["seeds"]) in ((0,), SEEDS):
        folds = FOLDS
        methods = ("deployment", "rollout")
    else:
        raise ValueError("Unknown training objective or incomplete round")
    index = ["split", "fold", "task", "method", "seed"]
    t = t.set_index(index, verify_integrity=True)
    expected = set()
    for fold in folds:
        suite = suite_of(fold)
        system = [(m, k) for m in methods for k in meta["seeds"]]
        if fold in FOLDS:
            system += [(r, 718) for r in RULES]
        for split in SPLITS:
            paths = query(fold, split)
            with np.load(source / f"{fold}_{split}.npz", allow_pickle=False) as data:
                keys = {f"{m}_{s}_{n}" for m, s in system for n in paths}
                if len(data.files) != len(keys) or set(data.files) != keys:
                    raise ValueError("Unexpected saved trajectory set")
                for n, p in paths.items():
                    truth = pd.read_csv(ROOT / p)[["force_x", "force_y", "force_z"]].values[:-1].astype(float)
                    truth[truth == -999] = 0.0
                    active = np.max(np.abs(truth)) > 0
                    any_force = np.linalg.norm(truth, axis=1) > (2 if suite == PUSH else 0)
                    for m, s in system:
                        key = (split, fold, n, m, s)
                        expected.add(key)
                        row = t.loc[key]
                        y = data[f"{m}_{s}_{n}"]
                        if (
                            y.shape != truth.shape
                            or not np.isfinite(y).all()
                            or row.frames != len(y)
                            or row.active != active
                            or row.suite != suite
                            or row.fit_records != len(training(fold))
                        ):
                            raise ValueError(key)
                        err = np.abs(y - truth).mean(1) if suite == PUSH else np.abs(y[:, 2] - truth[:, 2])
                        mag = np.abs(np.sqrt((y * y).sum(1)) - np.sqrt((truth * truth).sum(1)))
                        np.testing.assert_allclose(
                            [row.mae_N, row.strong_N, row.magnitude_N],
                            [np.mean(err), np.mean(err[any_force]) if active else np.nan, mag.mean()],
                            rtol=1e-9,
                            atol=1e-10,
                            equal_nan=True,
                        )
    if expected != set(t.index):
        raise ValueError("Incomplete or duplicate score table")
    return t.reset_index(), meta


def contrasts(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    kept = df[df.fold.isin(FOLDS)]
    baseline = ("telemetry",) if mode == "telemetry" else ("rollout", "deployment")
    metrics = ["mae_N", "magnitude_N", "strong_N"]
    task = kept.groupby(["suite", "split", "fold", "task", "active", "method"], as_index=False)[metrics].mean()
    keys = ["suite", "split", "fold", "method"]
    summary = task[task.active].groupby(keys)[metrics].mean()
    summary["no_force_N"] = task[~task.active].groupby(keys).mae_N.mean()
    summary["n_active"] = task[task.active].groupby(keys).size()
    summary["n_controls"] = task[~task.active].groupby(keys).size()
    if summary.isna().any().any():
        raise ValueError("Missing controls or active scores")
    records = []
    influence = []
    for suite in (PUSH, LOAD):
        for split in SPLITS:
            for seed in ["mean", *sorted(kept[kept.method == baseline[0]].seed.unique())]:
                u = kept[(kept.suite == suite) & (kept.split == split)]
                if seed != "mean":
                    u = u[u.method.isin(RULES) | (u.seed == seed)]
                b = u.pivot_table(values="mae_N", index=["fold", "task", "active"], columns="method", aggfunc="mean")
                if b.isna().any().any():
                    raise ValueError("Pairing failed")
                yes = b.xs(True, level="active")
                no = b.xs(False, level="active")
                if len(yes) != (6 if suite == PUSH else 7) or len(no) != (6 if suite == PUSH else 8):
                    raise ValueError("Incorrect count")
                for base in baseline:
                    for rule in RULES:
                        a = yes[rule] - yes[base]
                        diff = np.mean(a)
                        groups = a.groupby(level="fold").mean()
                        delta = (no[rule] - no[base]).mean()
                        wins = int((a < 0).sum())
                        criteria = bool(diff < 0 and groups.mean() < 0 and 2 * wins > len(a) and delta <= 0.010)
                        common = {"suite": suite, "split": split, "round": seed, "rule": rule, "reference": base}
                        records.append(
                            {
                                **common,
                                "rule_N": yes[rule].mean(),
                                "reference_N": yes[base].mean(),
                                "rule_group_N": yes[rule].groupby(level="fold").mean().mean(),
                                "reference_group_N": yes[base].groupby(level="fold").mean().mean(),
                                "lower": wins,
                                "active": len(a),
                                "delta_N": diff,
                                "group_delta_N": groups.mean(),
                                "rule_zero_N": no[rule].mean(),
                                "reference_zero_N": no[base].mean(),
                                "zero_delta_N": delta,
                                "meets_on_split": criteria,
                            }
                        )
                        for excluded in groups.index:
                            sub = a.drop(excluded, level=0)
                            influence.append(
                                {
                                    **common,
                                    "exclude": excluded,
                                    "delta_N": sub.mean(),
                                    "group_delta_N": groups.drop(excluded).mean(),
                                    "sign_reversal": bool(diff * sub.mean() < 0),
                                }
                            )
    return summary.reset_index(), pd.DataFrame(records), pd.DataFrame(influence)


def summarize(source: Path) -> None:
    df, meta = read_scores(source)
    mode = meta["mode"]
    summary, tests, influence = contrasts(df, mode)
    for name, table in [("groups", summary), ("paired", tests), ("influence", influence)]:
        table.to_csv(source / (name + ".csv"), index=False, float_format="%.10g")
    if mode == "telemetry":
        full = (
            df[df.fold.isin(CONTROLS)]
            .groupby(["suite", "split", "active"])[["mae_N", "magnitude_N", "strong_N"]]
            .mean()
        )
        full.to_csv(source / "coverage.csv", float_format="%.10g")
    print(tests[(tests["round"] == "mean") & (tests.rule != "alternative")].round(5).to_string(index=False))
    print("Differences are rule minus reference. Both splits must meet the criteria.")
    print("Rows are paired across training seeds, recordings, and methods, not independent trials.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    summarize(parser.parse_args().source)
