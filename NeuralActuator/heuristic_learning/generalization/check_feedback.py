"""Verify all inner choices before opening public evaluation files. Never select by outer error."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from calibration import PROGRAMS, calibrate
from feedback import POLICIES, fingerprint, partition
from measure import SPLITS, metrics
from splits import CONTROLS, FOLDS, ROOT, hash_list, query, retained, suite_of, training

# isort: split
from estimators import fit
from force_data import PUSH, load_trial
from protocol import digest
from select_rules import check_causal
from selected import SELECTION

CHECKS = (*PROGRAMS, *(p + "_gated" for p in PROGRAMS))


def verify(source: Path) -> dict[str, dict[str, str]]:
    all_choices = {}
    for fold in FOLDS:
        suite = suite_of(fold)
        p = source / fold
        meta = json.loads((p / "choice.json").read_text())
        summary = p / "ranks.csv"
        rows = retained(fold)
        ids = partition(rows, suite)
        if (
            meta["training"] != hash_list(training(fold))
            or meta["code"] != fingerprint()
            or meta["scores"] != digest(summary)
            or meta["fold"] != fold
            or meta["assignments"] != ids
        ):
            raise ValueError(f"Incorrect receipt for {fold}")
        scores = pd.read_csv(summary, float_precision="round_trip")
        required = 37 if suite == PUSH else 20
        if (
            scores.duplicated(["policy", "candidate"]).any()
            or scores.isna().any().any()
            or len(scores) != 2 * required
            or scores.candidate.nunique() != required
            or set(scores.policy) != set(POLICIES)
        ):
            raise ValueError("Invalid candidates")
        ma = scores[["active_N", "zero_N", "score_N"]].to_numpy()
        if not np.isfinite(ma).all() or ma.min() < 0:
            raise ValueError("Invalid inner scores")
        n = sum(r.active for r in rows)
        np.testing.assert_allclose((ma[:, 0] * n + ma[:, 1] * (len(rows) - n)) / len(rows), ma[:, 2], atol=1e-10)
        choice = {
            k: scores[scores.policy == k].sort_values(["score_N", "candidate"]).iloc[0].candidate for k in POLICIES
        }
        if choice != meta["selected"]:
            raise ValueError("Incorrect ranking")
        all_choices[fold] = choice
    return all_choices


def evaluate(fold: str, choices: dict[str, str], out: Path) -> None:
    rows, suite = retained(fold), suite_of(fold)
    models = fit(rows, suite)
    calibrated = calibrate(rows, fold)
    check_causal(calibrated, rows[0].telemetry)
    named = {**choices, "original": SELECTION[suite]}
    data = []
    for split in SPLITS:
        packed = {}
        for task, path in query(fold, split).items():
            trial = load_trial(task, ROOT / path)
            options = models(trial.telemetry)
            estimates = calibrated(trial.telemetry)
            if set(estimates) != set(CHECKS):
                raise ValueError("Missing ablation")
            for key, pred in (estimates | {k: options[v] for k, v in named.items()}).items():
                errors = metrics(suite, trial, pred)
                packed[key + "__" + task] = pred
                data.append(dict(fold=fold, split=split, task=task, method=key, program=named.get(key, key), **errors))
        with (out / f"{fold}_{split}.npz").open("xb") as f:
            np.savez_compressed(f, **packed)
    pd.DataFrame(data).to_csv(out / f"{fold}.csv", index=False, float_format="%.12g", mode="x")
    print(fold, "scored", len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS + CONTROLS)
    opt = parser.parse_args()
    choices = verify(opt.ranking)
    opt.scores.mkdir(parents=True, exist_ok=True)
    for fold in opt.folds:
        evaluate(fold, choices.get(fold, {}), opt.scores)
