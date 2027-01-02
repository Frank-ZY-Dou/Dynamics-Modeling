"""Audit every retained force prediction and produce trial, ranking and sensitivity tables."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from force_data import LOAD, PUSH, SUITES

# isort: split
from evaluate import SPLITS, verify_selection
from protocol import configuration, task_paths
from selected import SELECTION


def truth(path: Path) -> np.ndarray:
    with path.open() as source:
        data = [[float(row[f"force_{c}"]) for c in "xyz"] for row in csv.DictReader(source)]
    raw = np.asarray(data[:-1])
    return np.where(raw == -999, 0.0, raw)


def check_archive(src: Path, suite: str, methods: list[str]) -> pd.DataFrame:
    data = pd.read_csv(src / f"{suite}_main.csv", float_precision="round_trip")
    if (
        set(data.suite) != {suite}
        or set(data.split) != set(SPLITS)
        or data.duplicated(["split", "task", "method"]).any()
    ):
        raise ValueError("Duplicated or misplaced task")
    refs = ["deployment", "released", "extended"]
    suffixes = ["cut"] if suite == PUSH else ["snap1", "snap4"]
    expected = set(methods + refs + ["delay_current"] + [f"{m}_{s}" for m in refs for s in suffixes])
    masks = {"no_arm", "no_current", "no_gripper"} if suite == LOAD else set()
    for split in SPLITS:
        paths = task_paths(configuration(suite), split)
        block = data[data.split == split]
        if set(block.task) != set(paths):
            raise ValueError("Missing task")
        for task, path in paths.items():
            tab = block[block.task == task].set_index("method")
            target = truth(path)
            if (
                set(tab.index) != expected | masks
                or not tab.active.eq(bool(np.any(target))).all()
                or not tab.frames.eq(len(target)).all()
                or not tab.fit_records.eq(8 * len(paths)).all()
            ):
                raise ValueError("Unexpected trial, method or frame count")
            with np.load(src / f"{split}_{suite}_{task}.npz", allow_pickle=False) as file:
                if set(file.files) != expected or len(file.files) != len(expected):
                    raise ValueError("Incomplete archive")
                for name in file.files:
                    estimate = file[name]
                    if estimate.shape != target.shape or not np.isfinite(estimate).all():
                        raise ValueError("Invalid force")
                    diff = estimate - target
                    err = np.abs(diff)
                    strength = np.sqrt((estimate * estimate).sum(1))
                    total = np.sqrt((target * target).sum(1))
                    xyz = err.sum() / (3 * len(err))
                    row = tab.loc[name]
                    expected_metrics = [
                        xyz if suite == PUSH else np.mean(err[:, 2]),
                        xyz,
                        *err.mean(0),
                        np.mean(diff[:, 2]),
                        np.mean(strength > 1),
                        np.mean(abs(strength - total)),
                    ]
                    found = [
                        row.primary_N,
                        row.xyz_N,
                        row.x_N,
                        row.y_N,
                        row.z_N,
                        row.z_bias_N,
                        row.above_1N,
                        row.norm_error_N,
                    ]
                    if suite == PUSH and row.active:
                        expected_metrics.extend([err[:, "xyz".index(task.split("_")[1])].mean(), err[total > 2].mean()])
                        found.extend([row.along_N, row.over_2N])
                    if suite == LOAD and row.active:
                        expected_metrics.append(err[total > 0, 2].mean())
                        found.append(row.supported_z_N)
                    np.testing.assert_allclose(expected_metrics, found, rtol=0, atol=1e-10, err_msg=task + name)
    return data


def paired(data: pd.DataFrame, choice: str, control: str) -> dict:
    """Keep both push signs together and both motions at a mass together in deletion checks."""
    a, b = [data[data.method == x].set_index("task").sort_index() for x in (choice, control)]
    if a.empty or not a.index.equals(b.index) or not a.active.equals(b.active):
        raise ValueError("Inconsistent comparison")
    y = a.primary_N
    ref = b.primary_N
    pos = a.active
    delta = (y - ref)[pos]
    groups = a.group[pos]
    left = [float(delta[groups != g].mean()) for g in sorted(set(groups))]
    extra = float((y - ref)[~pos].mean())
    wins = int((delta < 0).sum())
    meets = bool(delta.mean() < 0 and y.mean() < ref.mean() and wins > len(delta) / 2 and extra <= 0.01)
    return {
        "control": control,
        "active_ratio": y[pos].mean() / ref[pos].mean(),
        "active_difference_N": delta.mean(),
        "wins": wins,
        "count": len(delta),
        "zero_difference_N": extra,
        "all_difference_N": y.mean() - ref.mean(),
        "drop_min_N": min(left),
        "drop_max_N": max(left),
        "meets_on_split": meets,
    }


def summarize(data: pd.DataFrame, choice: str, split: str, suite: str) -> tuple[list[dict], list[dict]]:
    block = data[data.split == split]
    summary = []
    for name, part in block.groupby("method"):
        on = part[part.active]
        off = part[~part.active]
        summary.append(
            {
                "suite": suite,
                "split": split,
                "method": name,
                "active_N": on.primary_N.mean(),
                "zero_N": off.primary_N.mean(),
                "score_N": part.primary_N.mean(),
                "all_xyz_N": part.xyz_N.mean(),
                "magnitude_N": on.norm_error_N.mean(),
                "zero_above_1N": off.above_1N.mean(),
                "strong_N": on.over_2N.mean() if suite == PUSH else on.supported_z_N.mean(),
            }
        )
    pair = [dict(suite=suite, split=split, **paired(block, choice, name)) for name in ("released", "deployment")]
    return summary, pair


def held_out(src: Path, suite: str, main: pd.DataFrame, selected: str) -> pd.DataFrame:
    drop = pd.read_csv(src / f"{suite}_omit.csv")
    short = pd.read_csv(src / f"{suite}_short.csv")
    seeds = pd.concat([pd.read_csv(src / f"{suite}_seeds_{i}.csv") for i in range(2)])
    keys = ["split", "task", "active"]
    a = main[main.method == selected][keys + ["group", "primary_N"]].copy()
    expected = set(map(tuple, a[keys].values))

    def check(tab: pd.DataFrame, valid: set) -> None:
        if set(map(tuple, tab[keys].values)) != valid or len(tab) != len(valid):
            raise ValueError("Missing or repeated control")

    check(short, expected)
    if set(seeds.seed) != set(range(718, 728)):
        raise ValueError("Wrong seed list")
    for _, s in seeds.groupby("seed"):
        check(s, expected)
    if set(drop.method) != ({"omitted"} if suite == PUSH else {"omitted", "trees_omitted"}):
        raise ValueError("Wrong stress control")
    for _, s in drop.groupby("method"):
        check(s, expected if suite == PUSH else {k for k in expected if k[-1]})
        n = 64 if suite == PUSH else np.where(s.group == "500g", 64, 56)
        if not np.all(s.fit_records == n):
            raise ValueError("Incorrect leave-group-out budget")
    a = a.merge(short[keys + ["mae_N"]].rename(columns={"mae_N": "nine_frames_N"}), on=keys)
    a = a.merge(
        drop[drop.method == "omitted"][keys + ["fit_records", "primary_N"]].rename(columns={"primary_N": "omitted_N"}),
        on=keys,
        how="left",
    )
    a = a.merge(seeds.pivot(index=keys, columns="seed", values="mae_N").add_prefix("s").reset_index(), on=keys)
    np.testing.assert_allclose(a.primary_N, a.s718, atol=1e-10, rtol=0)
    a.insert(0, "suite", suite)
    return a


def build(lock: Path, src: Path, dest: Path) -> None:
    info = verify_selection(lock)
    summaries = []
    paired_rows = []
    trials = []
    checks = []
    for suite in SUITES:
        select = info[suite]["choice"]
        if select != SELECTION[suite]:
            raise ValueError("Unexpected winner")
        data = check_archive(src, suite, info[suite]["candidates"])
        checks.append(held_out(src, suite, data, select))
        compare = data[data.method.isin([select, "released", "extended", "deployment"])].copy()
        compare.loc[compare.method == select, "method"] = "selected"
        trials.append(compare)
        for split in SPLITS:
            summary, pairs = summarize(data, select, split, suite)
            summaries.extend(summary)
            paired_rows.extend(pairs)
    dest.mkdir(parents=True, exist_ok=False)
    frames = {
        "summary": pd.DataFrame(summaries),
        "paired": pd.DataFrame(paired_rows),
        "trials": pd.concat(trials),
        "sensitivity": pd.concat(checks),
        "selection": pd.read_csv(lock / "selection.csv"),
    }
    for name, frame in frames.items():
        frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.10g")
    print(frames["paired"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    opts = parser.parse_args()
    build(opts.lock, opts.archive, opts.dest)
