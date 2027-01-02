"""Freeze the follow-up trajectory across all exclusions, then run the locked programs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from algebra import interpret
from channels import HERE, FrameSeries, learn
from guidance import SEED, request
from inner import cache, summarize
from intervals import identify
from origin import attach, pressure, train, weight
from score_programs import check_prefix

# isort: split
from force_data import PUSH, load_trial
from measure import SPLITS, metrics
from protocol import digest
from splits import FOLDS, ROOT, hash_list, query, retained, suite_of, training


def choose(fold: str, history: list[dict]) -> dict:
    suite = "push" if suite_of(fold) == PUSH else "load"
    if len(history) != 4 or history[0]["program"] != {"code": "out = W", "hypothesis": SEED[suite]}:
        raise ValueError("Wrong origin")
    valid = []
    context = []
    for i, rec in enumerate(history):
        text = request(suite, context) if i else ""
        if rec["round"] != i or rec["prompt_sha256"] != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("Missing or inconsistent trajectory")
        context.append(dict(rec["program"], training=rec["feedback"]))
        if rec["score"] is not None:
            if not 0 <= rec["score"] < float("inf"):
                raise ValueError("Invalid inner metric")
            valid.append(i)
        elif len(rec["failures"]) != 2:
            raise ValueError("Unexplained invalid round")
    if 0 not in valid:
        raise ValueError("Missing initial score")
    win = min(valid, key=lambda j: history[j]["score"])
    return dict(data=hash_list(training(fold)), history=history, winner=win, last=valid[-1])


def freeze(folder: Path, file: Path) -> None:
    bundle = {}
    for fold in FOLDS:
        history = [json.loads((folder / "rounds" / fold / f"{i}.json").read_text()) for i in range(4)]
        bundle[fold] = choose(fold, history)
        data = cache(folder / "channels", fold)
        for rec in history:
            if rec["score"] is not None:
                score, report = summarize(rec["program"]["code"], data)
                if abs(score - rec["score"]) > 1e-9 or report != rec["feedback"]:
                    raise ValueError("Feedback mismatch")
        print(fold, bundle[fold]["winner"], flush=True)
    with file.open("x") as f:
        json.dump(bundle, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")
    print(digest(file))


def score(fold: str, dest: Path, file: Path, checks: Path) -> None:
    from mechanics import moment

    bundle = json.loads(file.read_text())
    if set(bundle) != set(FOLDS) or any(v != choose(k, v["history"]) for k, v in bundle.items()):
        raise ValueError("Invalid lock")
    case = bundle[fold]
    codes = {
        key: case["history"][i]["program"]["code"]
        for key, i in [("mechanical", 0), ("guided", case["winner"]), ("guided_last", case["last"])]
    }
    suite = suite_of(fold)
    rows = retained(fold)
    compute = learn(rows, suite)
    fit = [(r.key, compute(r.telemetry), r.target) for r in rows]
    initial = train(fit)
    s = moment(fit)  # Only for checking prefix invariance. Not part of the prediction.
    if suite == PUSH:
        norm = pressure(fit, by_norm=True)
        uniform = pressure(fit, uniform=True)
    else:
        simple = identify(fit, reduced=True)

    def infer(signals) -> FrameSeries:
        return attach(compute(signals), initial)

    result = []
    path = dest / fold
    path.mkdir(exist_ok=False, parents=True)
    for split in SPLITS:
        archive = {}
        for task, source in query(fold, split).items():
            r = load_trial(task, ROOT / source)
            m = infer(r.telemetry)
            check_prefix(infer, r.telemetry, m, set(codes.values()), s)
            pred = {name: interpret(code, m) for name, code in codes.items()}
            if suite == PUSH:
                pred["unit_gain"] = interpret("out = avg(D,4)", m)
                pred["norm_gain"] = norm.apply(m)["W"]
                pred["uniform"] = uniform.apply(m)["W"]
            else:
                with np.load(checks / fold / f"{split}.npz", allow_pickle=False) as prior:
                    np.testing.assert_allclose(pred["mechanical"], prior["weight__" + task], rtol=0, atol=1e-10)
                for key, estimate in [
                    ("no_starter", weight(m, initial, drop_prior=True)),
                    ("no_asymmetry_equal", weight(m, simple, equal=True)),
                ]:
                    pred[key] = np.column_stack([np.zeros((len(m.jac), 2)), -estimate["W"]])
            for key, value in pred.items():
                result.append(
                    dict(fold=fold, suite=suite, split=split, task=task, method=key, **metrics(suite, r, value))
                )
                archive[key + "__" + task] = value
        np.savez_compressed(path / f"{split}.npz", **archive)
    pd.DataFrame(result).to_csv(path / "trials.csv", index=False, float_format="%.12g")
    files = {p.name: digest(p) for p in path.iterdir()}
    (path / "receipt.json").write_text(
        json.dumps(dict(files=files, fold=fold, programs=digest(file)), sort_keys=True, indent=2) + "\n"
    )
    print(fold, len(result), "checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    a = subs.add_parser("freeze")
    a.add_argument("folder", type=Path)
    a.add_argument("output", type=Path)
    b = subs.add_parser("score")
    b.add_argument("checks", type=Path)
    b.add_argument("output", type=Path)
    b.add_argument("folds", nargs="+", choices=FOLDS)
    opts = parser.parse_args()
    if opts.mode == "freeze":
        freeze(opts.folder, opts.output)
    else:
        for fold in opts.folds:
            score(fold, opts.output, HERE / "guided.json", opts.checks)
