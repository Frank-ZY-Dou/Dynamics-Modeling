"""Select from the same force programs under two matched inner split policies."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from coverage_controls import stratum
from splits import FOLDS, HERE, group, hash_list, retained, suite_of, training

# isort: split
from estimators import fit
from force_data import PUSH, Trial, primary_error
from protocol import digest
from select_rules import check_causal

POLICIES = ("repetitions", "groups")


def partition(rows: list[Trial], suite: str) -> dict[str, dict[str, int]]:
    """Hold out the same number of examples of each type, once per inner split."""
    push = suite == PUSH
    labels = sorted({group(r.task) for r in rows if r.active})
    n = len(labels)
    if n != (2 if push else 3) or len({r.key for r in rows}) != len(rows):
        raise ValueError("Expected one outer exclusion")
    grouped = {r.key: labels.index(group(r.task)) if push or r.active else (r.repeat - 1) % n for r in rows}
    repeated = {r.key: (r.repeat - 1) % n for r in rows}
    if not push:
        # A block of eight interleaved trials has 4 + 4 or 3 + 3 + 2 examples.
        for motion in {stratum(r.task) for r in rows if r.active}:
            task_rows = sorted((r for r in rows if stratum(r.task) == motion), key=lambda x: (x.repeat, x.task))
            folds = sorted({grouped[r.key] for r in task_rows})
            if len(task_rows) != 8 * len(folds):
                raise ValueError("Expected eight repeats per payload")
            for i, r in enumerate(task_rows):
                repeated[r.key] = folds[i // 8]
    result = {"repetitions": repeated, "groups": grouped}
    for k in range(n):
        sets = []
        for policy, ids in result.items():
            left = [r for r in rows if ids[r.key] == k]
            right = [r for r in rows if ids[r.key] != k]
            sets.append(Counter(stratum(r.task) for r in left))
            keys = {r.telemetry.command[:, :4].tobytes() for r in right}
            if any(r.telemetry.command[:, :4].tobytes() in keys for r in left):
                raise ValueError("Repeated command across inner split")
            overlap = {group(r.task) for r in left if r.active} & {group(r.task) for r in right if r.active}
            if not left or not right or bool(overlap) != (policy == "repetitions"):
                raise ValueError("Invalid group support")
            if push:
                for r in left:
                    if not r.active and ids[f"{r.task.removesuffix('_ref')}/{r.repeat:03d}"] != k:
                        raise ValueError("A replay was separated from its push")
        if sets[0] != sets[1]:
            raise ValueError("Unmatched counts")
    return result


def fingerprint() -> dict[str, str]:
    paths = [HERE / k for k in ("SELECTION.md", "feedback.py", "coverage_controls.py", "splits.py")]
    paths += [HERE.parent / k for k in ("equations.py", "protocol.py")]
    paths += [
        HERE.parent / "force_study" / k
        for k in ("estimators.py", "force_data.py", "memory_laws.py", "observer.py", "select_rules.py")
    ]
    return {p.name: digest(p) for p in paths}


def rank(fold: str, directory: Path) -> None:
    rows, suite = retained(fold), suite_of(fold)
    ids = partition(rows, suite)
    out = directory / fold
    out.mkdir(parents=True, exist_ok=False)
    winners = {}
    records = []
    previous = None
    for policy, assignment in ids.items():
        data = []
        for k in sorted(set(assignment.values())):
            model = fit([r for r in rows if assignment[r.key] != k], suite)
            held = [r for r in rows if assignment[r.key] == k]
            check_causal(model, held[0].telemetry)
            for r in held:
                pred = model(r.telemetry)
                if previous is None:
                    previous = set(pred)
                if set(pred) != previous or len(pred) != (37 if suite == PUSH else 20):
                    raise ValueError("Inconsistent candidates")
                for method, values in pred.items():
                    data.append((method, r.key, r.active, primary_error(suite, values, r.target)))
            print(fold, policy, k, "scored", len(held), flush=True)
        scores = pd.DataFrame(data, columns=["candidate", "trial", "active", "mae"])
        if (
            scores.duplicated(["trial", "candidate"]).any()
            or set(scores.trial) != set(assignment)
            or not scores.groupby("candidate").size().eq(len(rows)).all()
            or not np.isfinite(scores.mae).all()
        ):
            raise ValueError("Incomplete inner scores")
        whole = scores.groupby("candidate").mae.mean()
        stats = scores.groupby(["candidate", "active"]).mae.mean().unstack()
        stats.columns = ["zero_N", "active_N"]
        stats["score_N"] = whole
        ordered = stats.reset_index().sort_values(["score_N", "candidate"])
        winners[policy] = ordered.iloc[0].candidate
        records.append(ordered.assign(policy=policy))
    scores_file = out / "ranks.csv"
    pd.concat(records).to_csv(scores_file, index=False)
    log = {
        "training": hash_list(training(fold)),
        "fold": fold,
        "code": fingerprint(),
        "assignments": ids,
        "selected": winners,
        "scores": digest(scores_file),
    }
    with (out / "choice.json").open("x") as f:
        json.dump(log, f, sort_keys=True, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS)
    args = parser.parse_args()
    for fold in args.folds:
        rank(fold, args.output)
