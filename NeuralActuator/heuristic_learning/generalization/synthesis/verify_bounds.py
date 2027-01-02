"""Audit a conditional error bound against logged labels after computing predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from channels import FrameSeries, learn
from inner import cache
from intervals import IntervalLaw, bands, held_weight, identify, sweep
from score_programs import anchor

# isort: split
from force_data import load_trial
from measure import SPLITS, metrics
from protocol import digest
from splits import FOLDS, ROOT, query, retained, suite_of


def verify(log: list, truth: np.ndarray) -> list[dict]:
    rows = []
    for j, (before, after, lower, live, a, lo, hi, moving) in enumerate(log):
        should = np.sum(a * truth, axis=1)
        covered = (lo <= should) & (should <= hi)
        diff = np.sum((before - truth) ** 2 - (after - truth) ** 2, axis=1)
        applied = live & (np.linalg.norm(after - before, axis=1) > 1e-10)
        if np.any(diff[applied & covered] + 1e-8 < lower[applied & covered]):
            raise ValueError("Conditional bound violated")
        for turn in (False, True):
            scope = (moving == turn) & (np.linalg.norm(a, axis=1) > 1e-8)
            used = applied & scope
            rows.append(
                dict(
                    joint=j + 1,
                    turning=turn,
                    rows=int(scope.sum()),
                    covered=int((scope & covered).sum()),
                    changes=int(used.sum()),
                    valid_changes=int((used & covered).sum()),
                    worse=int((used & (diff < -1e-10)).sum()),
                    gain_N2=diff[used].sum(),
                    valid_gain_N2=diff[used & covered].sum(),
                )
            )
    return rows


def predictions(
    m: FrameSeries, first: np.ndarray, law: IntervalLaw, reduced: IntervalLaw
) -> tuple[dict[str, np.ndarray], list]:
    start = anchor(m)
    interval = bands(m, law)
    main, log = sweep(m, start, interval)
    variants = {
        "project": main,
        "project_adapt": sweep(m, first, interval)[0],
        "project_reduced": sweep(m, start, bands(m, reduced))[0],
        "project_narrow": sweep(m, start, bands(m, law, expand=False))[0],
    }
    if not m.push:
        variants["weight"] = held_weight(m, law)
        variants["weight_instant"] = held_weight(m, law, memory=False)
        variants["weight_equal"] = held_weight(m, law, equal=True)
    return variants, log


def audit(fold: str, source: Path, forecasts: Path, out: Path) -> None:
    suite = suite_of(fold)
    examples = cache(source, fold)
    law = identify(examples)
    reduced = identify(examples, reduced=True)
    infer = learn(retained(fold), suite)
    p = out / fold
    p.mkdir(parents=True, exist_ok=False)
    scores, stats = [], []
    archived = forecasts / fold
    receipt = json.loads((archived / "receipt.json").read_text())
    for split in SPLITS:
        f = archived / f"{split}.npz"
        if receipt["files"][f.name] != digest(f):
            raise ValueError("Score archive changed")
        saved = {}
        with np.load(f, allow_pickle=False) as ref:
            for task, path in query(fold, split).items():
                trial = load_trial(task, ROOT / path)
                m = infer(trial.telemetry)
                np.testing.assert_allclose(ref["anchor__" + task], anchor(m), atol=1e-9, rtol=0)
                models, log = predictions(m, ref["adapt__" + task], law, reduced)
                truth = trial.target if m.push else -trial.target[:, 2:]
                for row in verify(log, truth):
                    stats.append(dict(fold=fold, suite=suite, split=split, task=task, active=trial.active, **row))
                for key, pred in models.items():
                    saved[key + "__" + task] = pred
                    scores.append(
                        dict(fold=fold, suite=suite, split=split, task=task, method=key, **metrics(suite, trial, pred))
                    )
        np.savez_compressed(p / f"{split}.npz", **saved)
    for name, items in (("trials", scores), ("steps", stats)):
        pd.DataFrame(items).to_csv(p / f"{name}.csv", index=False, float_format="%.12g")
    np.savez(p / "law.npz", full=law.coeff, widths=law.widths, reduced=reduced.coeff, reduced_widths=reduced.widths)
    files = {f.name: digest(f) for f in sorted(p.iterdir())}
    (p / "receipt.json").write_text(json.dumps(dict(files=files, fold=fold), sort_keys=True, indent=2) + "\n")
    print(fold, len(scores), "checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channels", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS)
    args = parser.parse_args()
    for name in args.folds:
        audit(name, args.channels, args.scores, args.output)
