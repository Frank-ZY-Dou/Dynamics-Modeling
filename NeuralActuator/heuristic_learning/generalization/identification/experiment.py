"""Audit all training decisions, then score frozen equations on both public splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from counterfactuals import TERMS, attribute, deficit, load_controls, push_controls
from expressions import crosses, predict, start
from observations import FOLDS, HERE, PUSH, ROOT, calibrate, digest, guard, hash_list, retained, suite_of, training
from revision import parse_answer, pickup_age, prompt, score, selected

# isort: split
from force_data import load_trial
from inner import cache
from measure import SPLITS, metrics
from splits import query

CONDITIONS = ("adaptive", "blind")
RUNS = (0, 1)


def identifier(fold: str, arm: str, run: int) -> str:
    return f"{fold}_{arm}_{run}"


def verify_history(record: dict, rows: list, feedback: bool) -> None:
    history = record["rounds"]
    push = rows[0][1].push
    if len(history) != 4 or history[0]["program"] != start(push):
        raise ValueError("Incorrect initial estimator")
    for i, h in enumerate(history):
        if i:
            msg = prompt(push, history[:i], feedback)
            if not 1 <= len(h["attempts"]) <= 2:
                raise ValueError("Wrong proposal budget")
            valid = False
            for a in h["attempts"]:
                if valid or a["prompt_sha256"] != hashlib.sha256(msg.encode()).hexdigest():
                    raise ValueError("Inconsistent feedback")
                try:
                    program = parse_answer(a["raw"])
                    result = score(program, rows)
                except (
                    ValueError,
                    KeyError,
                    AttributeError,
                    TypeError,
                    SyntaxError,
                    FloatingPointError,
                    IndexError,
                ) as ex:
                    reason = type(ex).__name__ + ": " + str(ex)
                    if reason != a["error"]:
                        raise ValueError("Inconsistent rejection") from ex
                    msg += (
                        "\nYour reply was:\n" + a["raw"] + "\nCorrect the format or computation only. Error: " + reason
                    )
                else:
                    if "error" in a or program != h["program"]:
                        raise ValueError("Proposal modified")
                    valid = True
            if not valid:
                if len(h["attempts"]) != 2 or h.get("stats"):
                    raise ValueError("Rejection not justified")
                continue
        else:
            result = score(h["program"], rows, True)
        if set(result) != set(h["stats"]):
            raise ValueError("Diagnostics missing")
        for k, v in result.items():
            np.testing.assert_allclose(v, h["stats"][k], rtol=0, atol=1e-9)
    if record["chosen"] != selected(history):
        raise ValueError("Wrong inner decision")


def manifest(file: Path) -> dict:
    paths = [
        HERE / k
        for k in (
            "PLAN.md",
            "CONTROLS.md",
            "observations.py",
            "expressions.py",
            "revision.py",
            "experiment.py",
            "counterfactuals.py",
            "endpoints.py",
        )
    ]
    paths.extend((HERE.parent / "synthesis").glob("*.py"))
    paths.append(HERE.parent / "synthesis" / "interface.txt")
    for d in (HERE.parent, HERE.parents[1], HERE.parents[1] / "force_study"):
        paths.extend(d.glob("*.py"))
    return {
        "archive": digest(file),
        "files": {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))},
        "retained": {fold: hash_list(training(fold)) for fold in FOLDS},
    }


def programs(d: dict, fold: str) -> dict:
    push = suite_of(fold) == PUSH
    codes = {}
    for arm, run in product(CONDITIONS, RUNS):
        rec = d[identifier(fold, arm, run)]
        rounds = rec["rounds"]
        choice = rounds[rec["chosen"]]["program"]
        parts = crosses(choice, push)
        parts["last"] = next(a["program"] for a in reversed(rounds) if a.get("stats"))
        for part, c in parts.items():
            codes[f"{arm}_{part}_{run}"] = c
    return codes


def audit_training(archive: Path, source: Path, lock: Path) -> None:
    guard()
    d = json.loads(archive.read_text())
    if set(d) != {identifier(*a) for a in product(FOLDS, CONDITIONS, RUNS)}:
        raise ValueError("Expected two matched runs per condition and fold")
    for fold in FOLDS:
        rows = cache(source, fold)
        for arm, run in product(CONDITIONS, RUNS):
            verify_history(d[identifier(fold, arm, run)], rows, arm == "adaptive")
        codes = programs(d, fold)
        for _, m, _ in rows[::8]:
            for code in codes.values():
                pred = predict(code, m)
                n = len(m.jac) // 2
                short = type(m)(m.jac[:n], {k: a[:n] for k, a in m.values.items()}, m.push)
                np.testing.assert_allclose(predict(code, short), pred[:n], atol=1e-8, rtol=0)
        print(fold, "verified", flush=True)
    with lock.open("x") as fp:
        json.dump(manifest(archive), fp, indent=2, sort_keys=True)
        fp.write("\n")


def phase_rows(fold: str, split: str, task: str, m, y: np.ndarray, pred: dict) -> list:
    w = -y[:, 2]
    parts = deficit(m, w)
    active = w > 0
    early = pickup_age(active) < 0.5
    result = []
    for phase, mask in {
        "early": active & early,
        "later": active & ~early,
        "carrying": active,
        "unloaded": ~active,
    }.items():
        if not mask.any():
            continue
        row = dict(fold=fold, split=split, task=task, phase=phase, frames=int(mask.sum()), weight_N=w[mask].mean())
        t = parts[mask].mean(0)
        row.update(dict(zip(TERMS, t, strict=True)))
        row.update(
            deficit=t.sum(),
            starter_N=m.values["P"][mask].mean(),
            gate_fraction=m.values["G"][mask].mean(),
            information=m.values["K"][mask].mean(),
        )
        result.append(row)
    return result


def extra(y: np.ndarray, pred: np.ndarray, push: bool) -> dict:
    load = np.linalg.norm(y, axis=1) > 0
    q = np.linalg.norm(pred, axis=1)
    n = int(load.sum())
    err = np.abs(pred - y)
    out = {
        "carrying": n,
        "frac_above_1N": float(np.mean(q > 1)),
        "loaded_error_contribution": (err[load].mean(1) if push else err[load, 2]).sum() / len(y),
        "zero_error_contribution": (err[~load].mean(1) if push else err[~load, 2]).sum() / len(y),
    }
    if not push and n:
        out.update(
            carry_bias_N=float((y - pred)[load, 2].mean()),
            carry_prediction_N=-pred[load, 2].mean(),
            carry_target_N=-y[load, 2].mean(),
        )
    return out


def evaluate(archive: Path, lock: Path, dest: Path) -> None:
    if json.loads(lock.read_text()) != manifest(archive):
        raise ValueError("Source, training data or equations changed")
    dest.mkdir(exist_ok=False, parents=True)
    (dest / "started").write_text(digest(lock) + "\n")
    d = json.loads(archive.read_text())
    trials, components, phases = [], [], []
    for fold in FOLDS:
        codes = programs(d, fold)
        suite = suite_of(fold)
        rows = retained(fold)
        infer, fit, law = calibrate(rows, suite)
        controls = push_controls(rows, fit, law) if suite == PUSH else load_controls(fit, law)
        for split in SPLITS:
            for task, path in query(fold, split).items():
                r = load_trial(task, ROOT / path)
                m = infer(r.telemetry)
                pred = controls(m)
                pred.update({k: predict(c, m) for k, c in codes.items()})
                if suite != PUSH:
                    phases.extend(phase_rows(fold, split, task, m, r.target, pred))
                e = {}
                for k, p in pred.items():
                    stats = metrics(suite, r, p)
                    e[k] = stats["mae_N"]
                    other = extra(r.target, p, m.push)
                    if abs(other["loaded_error_contribution"] + other["zero_error_contribution"] - e[k]) > 1e-9:
                        raise ArithmeticError
                    trials.append(dict(fold=fold, split=split, task=task, method=k, **stats, **other))
                if m.push:
                    f = m.values["F"]
                    k = m.values["K"][:, 0]
                    old = np.linalg.norm(f, axis=1) > 1.3
                    components.append(
                        dict(
                            fold=fold,
                            split=split,
                            task=task,
                            active=r.active,
                            **attribute(e),
                            old_fraction=old.mean(),
                            new_fraction=(k > 0).mean(),
                            gain_mean=k.mean(),
                            new_on_old_off=(((~old)[:, None]) * np.abs(pred["mechanical"])).mean(),
                        )
                    )
                np.savez_compressed(
                    dest / f"{split}_{fold}_{task}.npz",
                    **pred,
                    truth=r.target,
                    **{"feature_" + key: v for key, v in m.values.items()},
                )
        print(fold, "scored", flush=True)
    for name, t in [("trials", trials), ("components", components), ("phases", phases)]:
        pd.DataFrame(t).to_csv(dest / (name + ".csv"), index=False, float_format="%.14g")
    (dest / "complete").write_text(digest(dest / "trials.csv") + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "score"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--archive", default=HERE / "archive.json", type=Path)
    parser.add_argument("--lock", default=HERE / "lock.json", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        audit_training(args.archive, args.directory, args.lock)
    else:
        evaluate(args.archive, args.lock, args.directory)
