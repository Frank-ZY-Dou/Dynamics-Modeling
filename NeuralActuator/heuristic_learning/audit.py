"""Check saved rollouts against the CSVs independently of the evaluator's reducer."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from protocol import METHODS, ROOT, TASKS, configuration, digest, task_paths
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def csv_inventory() -> None:
    """Count repeated files and repeated observations separately from repeated commands."""
    fingerprints = [defaultdict(set) for _ in range(3)]
    cols = [f"goal_pos{i}" for i in range(1, 5)] + ["goal_aperture"] + [f"current{i}" for i in range(1, 6)]
    for suite in TASKS:
        cfg = configuration(suite)
        for name in cfg["datasets"] + cfg["val_datasets"] + list(cfg["test_datasets"].values()):
            path = ROOT / name
            x = pd.read_csv(path, usecols=cols)[cols].to_numpy(dtype="<f8")
            keys = (
                digest(path),
                hashlib.sha256(x.tobytes()).hexdigest(),
                hashlib.sha256(x[:, :4].tobytes()).hexdigest(),
            )
            for table, key in zip(fingerprints, keys, strict=True):
                table[key].add(path.parent.name)
    for name, table in zip(("files", "inputs", "arm commands"), fingerprints, strict=True):
        require(all(len(s) == 1 for s in table.values()), f"Duplicate {name} across splits")
        print(f"{len(table)} distinct {name}, none duplicated across splits")


def load_results(out: Path, split: str, method: str) -> dict:
    tag = f"{split}_{method}"
    result = json.loads((out / f"{tag}.json").read_text())
    require((result["split"], result["method"]) == (split, method), f"Wrong identity: {tag}")
    suites = result["suites"]
    require(set(suites) == set(TASKS), f"Wrong suites: {tag}")
    for suite, entry in suites.items():
        require(set(entry["tasks"]) == set(configuration(suite)["test_datasets"]), f"Wrong task set: {suite}")
    return suites


def check_suite(out: Path, split: str, suite: str, results: dict) -> int:
    paths = task_paths(configuration(suite), split)
    raw = {m: out / f"{split}_{m}" / suite for m in METHODS}
    labels = []
    predictions = defaultdict(list)
    for folder in raw.values():
        expected = {f"{k}_rollout.npz" for k in paths}
        require({p.name for p in folder.glob("*.npz")} == expected, "Wrong rollout set")
    n = 0
    for task, path in paths.items():
        csv = pd.read_csv(path)
        truth = csv[["pos1", "pos2", "pos3", "pos4", "aperture"]].to_numpy()[1:]
        force = csv[["force_x", "force_y", "force_z"]].replace(-999.0, 0.0).to_numpy()[:-1]
        steps = len(truth)
        n += steps
        restricted = path.parent.parent.name.endswith("_degrade")
        labels.extend([restricted] * steps)
        calibrated = None
        for method in METHODS:
            item = results[method][suite]["tasks"][task]
            ident = f"{split} {method} {task}"
            require(item["steps"] == steps, ident)
            with np.load(raw[method] / f"{task}_rollout.npz", allow_pickle=False) as trajectory:
                q = trajectory["sim_q"].astype(float)
                f = trajectory["force"].astype(float)
                normal = trajectory["normal"].astype(float)
            require(q.shape == truth.shape and f.shape == force.shape and normal.shape == (steps,), ident)
            require(np.isfinite(q).all() and np.isfinite(f).all() and np.isfinite(normal).all(), ident)
            if method == "calibrated":
                calibrated = q.copy()
            if method == "extended":
                np.testing.assert_array_equal(q, calibrated, err_msg=ident)
            q[:, 4] *= 1000.0
            errors = abs(q - truth)
            errors[:, :4] *= 180 / np.pi
            np.testing.assert_allclose(
                errors.mean(0), [*item["joints_deg"], item["grip_mm"]], rtol=0, atol=1e-8, err_msg=ident
            )
            if suite in ("force_sensor", "weight_all"):
                mae = abs(f - force).mean(0)
                np.testing.assert_allclose(
                    [mae.mean(), mae[-1]], [item["force_N"], item["z_N"]], rtol=0, atol=1e-8, err_msg=ident
                )
            if suite == "motor_condition":
                predictions[method].append(normal)
    for method, parts in predictions.items():
        normal = np.concatenate(parts)
        calls = normal < 0.5
        tn, fp, fn, tp = confusion_matrix(labels, calls, labels=[False, True]).ravel()
        row = results[method][suite]["J3"]
        independent = [
            tp,
            fp,
            fn,
            tn,
            np.mean(calls == np.asarray(labels)),
            precision_score(labels, calls, zero_division=0),
            recall_score(labels, calls),
            f1_score(labels, calls),
            roc_auc_score(labels, -normal),
        ]
        keys = ("tp", "fp", "fn", "tn", "accuracy", "precision", "recall", "f1", "auc_roc")
        np.testing.assert_allclose(independent, [row[k] for k in keys], rtol=0, atol=1e-10)
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Output directory from benchmark.py --keep-rollouts")
    args = parser.parse_args()
    csv_inventory()
    for split in ("validation", "test"):
        results = {m: load_results(args.out, split, m) for m in METHODS}
        n = sum(check_suite(args.out, split, s, results) for s in TASKS)
        print(f"{split}: {len(METHODS)} methods, {sum(TASKS.values())} tasks, {n} transitions per method")


if __name__ == "__main__":
    main()
