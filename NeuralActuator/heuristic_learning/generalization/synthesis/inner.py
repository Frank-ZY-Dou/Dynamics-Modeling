"""Training-only evaluation of proposed equations and residual summaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from algebra import interpret
from channels import FrameSeries

# isort: split
from feedback import partition
from force_data import PUSH, primary_error
from protocol import digest
from splits import hash_list, retained, suite_of, training


def cache(source: Path, fold: str) -> list[tuple[str, FrameSeries, np.ndarray]]:
    index = json.loads((source / fold / "index.json").read_text())
    rows, suite = retained(fold), suite_of(fold)
    if index["fit"] != hash_list(training(fold)) or index["partition"] != partition(rows, suite)["groups"]:
        raise ValueError("Incorrect training partition")
    if set(index["files"]) != set(index["partition"]):
        raise ValueError("Unexpected inner recording")
    result = []
    for i, r in enumerate(rows):
        name, checksum = index["files"][r.key]
        path = source / fold / name
        if name != f"{i:03d}.npz" or digest(path) != checksum:
            raise ValueError("Changed training file")
        with np.load(path, allow_pickle=False) as a:
            values = dict(a)
        np.testing.assert_array_equal(values.pop("truth"), r.target)
        result.append((r.key, FrameSeries(values.pop("jac"), values, suite == PUSH), r.target))
    return result


def summarize(code: str, examples: list[tuple[str, FrameSeries, np.ndarray]]) -> tuple[float, dict]:
    errors, empty, active, lifts, picks, false = [], [], [], [], [], []
    moments = {}
    for key, inputs, y in examples:
        a = interpret(code, inputs)
        push = inputs.push
        score = primary_error("force_sensor" if push else "weight_all", a, y)
        truth = np.linalg.norm(y, axis=1)
        size = np.linalg.norm(a, axis=1)
        errors.append(score)
        if np.any(truth):
            active.append(score)
            if not push:
                (lifts if "lift" in key else picks).append(score)
        else:
            empty.append(score)
            false.append((size > 1).mean())
        p = inputs.values["p"].ravel()
        fast = np.linalg.norm(inputs.values["V"], axis=1) > 0.22
        masks = {
            "zero": truth == 0,
            "weak": (truth > 0) & (truth < 2.5),
            "medium": (truth >= 2.5) & (truth < 4),
            "strong": truth >= 4,
            "moving_loaded": (truth > 0) & fast,
            "slow_loaded": (truth > 0) & ~fast,
            "low_p_loaded": (truth > 0) & (p < 0.5),
            "high_p_empty": (truth == 0) & (p >= 0.5),
        }
        along = (a * y).sum(1) / np.maximum(truth, 1e-9)
        across = np.sqrt(np.maximum(size**2 - along**2, 0))
        for name, mask in masks.items():
            if mask.any():
                moments.setdefault(name, []).append(
                    [
                        mask.sum(),
                        truth[mask].mean(),
                        size[mask].mean(),
                        along[mask].mean(),
                        across[mask].mean(),
                        p[mask].mean(),
                    ]
                )
    total = float(np.mean(errors))
    report = {
        "score": round(total, 6),
        "active_MAE": round(float(np.mean(active)), 4),
        "empty_MAE": round(float(np.mean(empty)), 4),
        "empty_fraction_over_1N": round(float(np.mean(false)), 4),
        "diagnostic_means": {},
    }
    if lifts and picks:
        report.update(lift_MAE=round(float(np.mean(lifts)), 4), pick_MAE=round(float(np.mean(picks)), 4))
    report["columns"] = ["frames", "target_norm", "output_norm", "along_target", "orthogonal_norm", "p"]
    for name, data in moments.items():
        a = np.array(data)
        stats = np.average(a[:, 1:], weights=a[:, 0], axis=0).round(4).tolist()
        report["diagnostic_means"][name] = [int(a[:, 0].sum()), *stats]
    if not np.isfinite(total) or len(errors) not in (56, 64):
        raise ValueError("Incomplete training queries")
    return total, report
