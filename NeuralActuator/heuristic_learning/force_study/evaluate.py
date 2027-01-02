"""Score the fixed choices and controls against both published force interfaces."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from force_data import LOAD, PUSH, SUITES, Signals, Trial, primary_error, records

# isort: split
from equations import lag, mean_past
from estimators import fit
from protocol import digest
from reference import cached, deploy
from select_rules import check_causal, signature

MODES = ("full", "no_gripper", "no_arm", "no_current")
SPLITS = ("validation", "test")


def mask_channels(s: Signals, mode: str) -> Signals:
    if mode not in MODES:
        raise ValueError(mode)
    u, i = s.command.copy(), s.current.copy()
    if mode == "no_gripper":
        u[:, 4] = 0
        i[:, 4] = 0
    if mode == "no_arm":
        u[:, :4] = 0
        i[:, :4] = 0
    if mode == "no_current":
        i[:] = 0
    return Signals(u, i)


def postprocess(force: np.ndarray, suite: str, levels: np.ndarray) -> dict[str, np.ndarray]:
    if suite == PUSH:
        return {"cut": force * (np.linalg.norm(force, axis=1, keepdims=True) > 1.25)}
    out = {}
    for n in (1, 4):
        pred = np.zeros_like(force)
        z = mean_past(force[:, 2:], n)
        pred[:, 2] = levels[np.argmin(np.abs(z - levels[None, :]), axis=1)]
        out[f"snap{n}"] = pred
    return out


def metrics(suite: str, r: Trial, y: np.ndarray) -> dict[str, float]:
    err = primary_error(suite, y, r.target)
    delta = np.abs(y - r.target)
    norm = np.linalg.norm(y, axis=1)
    actual = np.linalg.norm(r.target, axis=1)
    active = actual > 0
    data = {
        "primary_N": err,
        "xyz_N": delta.mean(),
        "x_N": delta[:, 0].mean(),
        "y_N": delta[:, 1].mean(),
        "z_N": delta[:, 2].mean(),
        "z_bias_N": (y[:, 2] - r.target[:, 2]).mean(),
        "above_1N": np.mean(norm > 1.0),
        "norm_error_N": np.mean(np.abs(norm - actual)),
    }
    if suite == PUSH and r.active:
        axis = "xyz".index(r.group)
        data["along_N"] = delta[:, axis].mean()
        strong = actual > 2
        if not strong.any():
            raise ValueError("Expected a push above 2 N")
        data["over_2N"] = delta[strong].mean()
    if suite == LOAD and r.active:
        data["supported_z_N"] = delta[active, 2].mean()
    return data


def evaluate(suite: str, mode: str, choice: dict, archive: Path, weights: Path, out: Path) -> None:
    train = records(suite)
    selection = choice["choice"]
    cases = MODES if suite == LOAD else ("full",)
    if mode == "omit":
        cases = tuple(sorted({r.group for r in train if r.active}))
    rows = []
    queries = {split: records(suite, split) for split in SPLITS}
    deployment = deploy(weights, suite, queries) if mode == "main" else {}
    for case in cases:
        if mode == "omit":
            rows_fit = [r for r in train if r.group != case]
            if len(rows_fit) >= len(train) or not rows_fit:
                raise ValueError("No change in the training set")
        else:
            rows_fit = [replace(r, telemetry=mask_channels(r.telemetry, case)) for r in train]
        levels = np.unique(np.concatenate([r.target[:, 2] for r in rows_fit]))
        model = fit(rows_fit, suite)
        check_causal(model, rows_fit[0].telemetry)
        for split, tests in queries.items():
            for r in tests:
                if mode == "omit" and r.group != case:
                    continue
                sig = r.telemetry if mode == "omit" else mask_channels(r.telemetry, case)
                predictions = model(sig)
                if sorted(predictions) != choice["candidates"]:
                    raise ValueError("Candidate list changed")
                if mode == "omit":
                    # Report the continuous alternative alongside the level estimator.
                    edits = {"omitted": predictions[selection]}
                    if suite == LOAD:
                        edits["trees_omitted"] = predictions["trees"]
                elif case != "full":
                    edits = {case: predictions[selection]}
                else:
                    ref = cached(archive, split, suite, r)
                    ref["deployment"] = deployment[split, r.task]
                    edits = {**predictions, **ref}
                    edits["delay_current"] = model(Signals(sig.command, lag(sig.current)))[selection]
                    for key, value in ref.items():
                        for name, val in postprocess(value, suite, levels).items():
                            edits[f"{key}_{name}"] = val
                if mode == "main" and case == "full":
                    dest = out / f"{split}_{suite}_{r.task}.npz"
                    with dest.open("xb") as file:
                        np.savez(file, **edits)
                for k, val in edits.items():
                    rows.append(
                        {
                            "suite": suite,
                            "split": split,
                            "task": r.task,
                            "group": r.group,
                            "active": r.active,
                            "method": k,
                            "frames": len(r.target),
                            "fit_records": len(rows_fit),
                            **metrics(suite, r, val),
                        }
                    )
    table = pd.DataFrame(rows)
    if table.duplicated(["method", "split", "task"]).any():
        raise ValueError("Repeated estimate")
    table.to_csv(out / f"{suite}_{mode}.csv", index=False, mode="x", float_format="%.15g")


def verify_selection(lock: Path) -> dict:
    spec = json.loads((lock / "selection.json").read_text())
    if spec["training_and_code"] != signature() or spec["score_table"] != digest(lock / "selection.csv"):
        raise ValueError("Selection files, training data or code changed")
    board = pd.read_csv(lock / "selection.csv")
    for suite in SUITES:
        s = board[board.suite == suite].sort_values(["score_N", "candidate"])
        if s.iloc[0].candidate != spec["selection"][suite]["choice"]:
            raise ValueError("Choice inconsistent with the ranking")
    return spec["selection"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("mode", choices=("main", "omit"))
    opt = parser.parse_args()
    chosen = verify_selection(opt.lock)
    opt.out.mkdir(parents=True, exist_ok=True)
    evaluate(opt.suite, opt.mode, chosen[opt.suite], opt.archive, opt.weights, opt.out)
