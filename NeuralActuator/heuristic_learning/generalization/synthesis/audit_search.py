"""Verify trial-level arrays, then compare only exact matches across methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from channels import HERE

# isort: split
from force_data import PUSH
from measure import SPLITS
from protocol import digest
from splits import FOLDS, ROOT, hash_list, query, suite_of, training

INDEX = ["fold", "suite", "split", "task", "active", "frames"]
METRICS = ["mae_N", "magnitude_N", "strong_N"]
CONTRASTS = [
    ("adapt", "blind"),
    ("adapt", "start"),
    ("adapt", "anchor"),
    ("adapt_last", "blind_last"),
    ("balance_joint", "balance_raw"),
    ("balance_diagonal", "balance_raw"),
    ("project", "anchor"),
    ("project_adapt", "adapt"),
    ("weight", "anchor"),
    ("weight", "weight_instant"),
    ("weight_equal", "weight"),
    ("weight", "no_starter"),
    ("guided", "mechanical"),
    ("guided", "adapt"),
    ("guided", "anchor"),
    ("mechanical", "anchor"),
]
LAYERS = {
    "scored": (
        {"anchor", "blind", "blind_last", "adapt", "adapt_last", "start"}
        | {"balance_" + k for k in ("static", "raw", "diagonal", "joint", "raw_short", "joint_short")}
    ),
    "bounded": {"project", "project_narrow", "project_reduced", "project_adapt"},
    "informed": {"mechanical", "guided", "guided_last"},
}


def expected(stage: str, push: bool) -> set[str]:
    methods = LAYERS[stage].copy()
    if stage == "bounded" and not push:
        methods |= {"weight", "weight_equal", "weight_instant"}
    if stage == "informed":
        methods |= {"unit_gain", "uniform", "norm_gain"} if push else {"no_starter", "no_asymmetry_equal"}
    return methods


def check_metrics(row: pd.Series, y: np.ndarray, p: np.ndarray, push: bool) -> None:
    if len(y) != row.frames or bool(np.any(y)) != row.active or y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Misaligned or invalid force samples")
    truth, size = (np.sqrt((x * x).sum(1)) for x in (y, p))
    error = np.abs(y - p).mean(1) if push else np.abs(y[:, 2] - p[:, 2])
    use = truth > (2 if push else 0)
    reference = [error.mean(), np.abs(truth - size).mean(), error[use].mean() if use.any() else np.nan]
    np.testing.assert_allclose(reference, row[METRICS].to_numpy(float), rtol=0, atol=2e-9, equal_nan=True)


def collect(work: Path, stage: str, fold: str) -> pd.DataFrame:
    d = work / stage / fold
    r = json.loads((d / "receipt.json").read_text())
    push = suite_of(fold) == PUSH
    files = {p.name: digest(p) for p in d.iterdir() if p.name != "receipt.json"}
    if r["fold"] != fold or r["files"] != files:
        raise ValueError("Receipt mismatch")
    if stage != "bounded":
        if r["programs"] != digest(HERE / ("programs.json" if stage == "scored" else "guided.json")):
            raise ValueError("Wrong program version")
    data = pd.read_csv(d / "trials.csv")
    idx = data.set_index(["split", "task", "method"], verify_integrity=True)
    methods = expected(stage, push)
    keys = set()
    for split in SPLITS:
        tasks = query(fold, split)
        with np.load(d / f"{split}.npz", allow_pickle=False) as z:
            if sorted(z.files) != sorted(m + "__" + k for k in tasks for m in methods):
                raise ValueError("Invalid force archive")
            for task, src in tasks.items():
                y = pd.read_csv(ROOT / src)[["force_x", "force_y", "force_z"]].to_numpy(float)[:-1]
                y[y == -999] = 0
                for m in methods:
                    key = (split, task, m)
                    keys.add(key)
                    check_metrics(idx.loc[key], y, z[m + "__" + task], push)
    if set(idx.index) != keys or set(data.suite) != {suite_of(fold)} or set(data.fold) != {fold}:
        raise ValueError("Invalid trial set")
    return data


def network(src: Path, simulation: bool) -> pd.DataFrame:
    receipt = json.loads((src / "receipts.json").read_text())
    mode = "simulation" if simulation else "telemetry"
    if receipt["trials"] != digest(src / "trials.csv") or receipt["mode"] != mode:
        raise ValueError("Unverified neural baseline")
    seeds = receipt["seeds"]
    if seeds not in [[0], [0, 1, 2]] or (not simulation and seeds != [0]):
        raise ValueError("Incomplete neural rounds")
    df = pd.read_csv(src / "trials.csv")
    methods = ["rollout", "deployment"] if simulation else ["telemetry"]
    df = df[df.fold.isin(FOLDS) & df.method.isin(methods)]
    expected_rows = set()
    checkpoints = receipt["checkpoints"]
    for fold in FOLDS:
        for seed in seeds:
            c = checkpoints[f"{fold}_{seed}" if simulation else fold]
            if (
                c["dataset"] != hash_list(training(fold))
                or c["seed"] != seed
                or c["mode"] != mode
                or c["steps"] != (10000 if simulation else 3000)
            ):
                raise ValueError("Wrong budget or fit manifest")
            for split in SPLITS:
                for task in query(fold, split):
                    expected_rows.update((fold, seed, split, task, m) for m in methods)
    ix = df.set_index(["fold", "seed", "split", "task", "method"], verify_integrity=True)
    if set(ix.index) != expected_rows:
        raise ValueError("Incomplete neural predictions")
    by = INDEX + ["method"]
    return df.groupby(by)[METRICS].mean().reset_index()


def paired(df: pd.DataFrame, suite: str, split: str, a: str, b: str) -> dict:
    pivot = df.pivot(index=["fold", "task", "active"], columns="method", values="mae_N")
    both = pivot[[a, b]]
    if both.isna().any().any():
        raise ValueError("Unpaired task")
    x, z = (both.xs(flag, level="active") for flag in (True, False))
    if (len(x), len(z)) != ((6, 6) if suite == PUSH else (7, 8)):
        raise ValueError("Wrong trial counts")
    diff = x[a] - x[b]
    groups = diff.groupby(level="fold").mean()
    increment = z[a].mean() - z[b].mean()
    lower = int((diff < 0).sum())
    meets = diff.mean() < 0 and groups.mean() < 0 and 2 * lower > len(x) and increment <= 0.010
    return dict(
        suite=suite,
        split=split,
        method=a,
        reference=b,
        mae_N=x[a].mean(),
        reference_N=x[b].mean(),
        delta_N=diff.mean(),
        delta_by_group_N=groups.mean(),
        lower=lower,
        trials=len(x),
        empty_delta_N=increment,
        max_drop_one_delta_N=max(diff[diff.index.get_level_values(0) != k].mean() for k in groups.index),
        meets_on_split=bool(meets),
    )


def run(work: Path, dest: Path, simulation: Path | None) -> None:
    dest.mkdir(exist_ok=False, parents=True)
    reference = HERE.parent / "results"
    prior = pd.read_csv(reference / "feedback/trials.csv")
    keep = prior[prior.fold.isin(FOLDS) & prior.method.isin(["original", "groups", "repetitions", "static"])]
    tables = [collect(work, stage, fold) for fold in FOLDS for stage in LAYERS]
    tables.extend([keep, network(reference / "measured_state", False)])
    if simulation:
        tables.append(network(simulation, True))
    df = pd.concat(tables, ignore_index=True)[INDEX + ["method", *METRICS]]
    file = df.set_index(INDEX + ["method"], verify_integrity=True)
    if not np.isfinite(df[["mae_N", "magnitude_N"]].values).all() or df[df.active].strong_N.isna().any():
        raise ValueError("Missing measurements")
    must = file.xs("anchor", level="method").sort_index()
    previous = file.xs("groups", level="method").sort_index()
    pd.testing.assert_frame_equal(previous, must, atol=2e-9, rtol=0)
    for method in df.method.unique():
        rows = file.xs(method, level="method")
        for suite in rows.index.unique("suite"):
            if set(rows.xs(suite, level="suite").index) != set(must.xs(suite, level="suite").index):
                raise ValueError("Unmatched frames")
    pairs = []
    for (suite, split), sub in df.groupby(["suite", "split"]):
        comparisons = CONTRASTS + [
            (a, b) for a in ("adapt", "mechanical", "guided", "anchor") for b in ("telemetry", "rollout", "deployment")
        ]
        for a, b in comparisons:
            if {a, b}.issubset(sub.method):
                pairs.append(paired(sub, suite, split, a, b))
    save(dest, "trials", df)
    save(dest, "paired", pd.DataFrame(pairs))
    for name, extra in [("overall", []), ("groups", ["fold"])]:
        by = ["suite", "split", "method", *extra]
        active = df[df.active].groupby(by)
        agg = active[METRICS].mean()
        agg["n"] = active.size()
        agg["empty_N"] = df[~df.active].groupby(by).mae_N.mean()
        save(dest, name, agg.reset_index())
    stats = pd.concat([pd.read_csv(work / "bounded" / f / "steps.csv") for f in FOLDS])
    sums = ["rows", "covered", "changes", "valid_changes", "worse", "gain_N2", "valid_gain_N2"]
    save(dest, "bounds", stats.groupby(["suite", "split", "turning"])[sums].sum().reset_index())
    mse = pd.concat([pd.read_csv(work / "scored" / f / "objective.csv") for f in FOLDS])
    save(dest, "objective", mse.groupby(["suite", "split", "method"]).mse_N2.mean().reset_index())
    choices = []
    for key in ["programs", "guided"]:
        spec = json.loads((HERE / f"{key}.json").read_text())
        for fold, c in spec.items():
            items = c["history"] if key == "programs" else {"guided": c["history"]}
            for k, seq in items.items():
                best = c["choice"][k] if key == "programs" else c["winner"]
                for n, r in enumerate(seq):
                    choices.append(dict(fold=fold, branch=k, revision=n, inner_N=r["score"], selected=n == best))
    save(dest, "history", pd.DataFrame(choices))


def save(path: Path, name: str, frame: pd.DataFrame) -> None:
    frame.to_csv(path / f"{name}.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--simulation", type=Path)
    opts = parser.parse_args()
    run(opts.work, opts.destination, opts.simulation)
