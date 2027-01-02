"""Verify training-only choices, then evaluate paired, locked equations on the archived channels."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from attribution import fit_reference, load_response, load_vectors
from design import apply, parse_answer, prompt, score, selected, start
from operators import estimates, laws, metrics, oracle_controls
from residuals import (
    FOLDS,
    HERE,
    FrameSeries,
    calibrate,
    digest,
    fit_model,
    guard,
    hash_list,
    retained,
    suite_of,
    training,
)

# isort: split
from equations import tool_jacobian
from inner import cache
from observations import PUSH, ROOT
from splits import query

CONDITIONS = ("adaptive", "blind")
BRANCHES = ("gate", "vector")
RUNS = (0, 1)
SPLITS = ("validation", "test")
PRIOR = HERE.parent / "identification"
RECEIPT = "a74a81d67bd5ed256063316830423f2bc95c3e842bab9130f16ae31761fe6377"


def check_track(r: dict, rows: list, feedback: bool, branch: str) -> None:
    h = r["rounds"]
    if len(h) != 4 or h[0]["program"] != start(branch):
        raise ValueError("Wrong trajectory")
    for i, row in enumerate(h):
        if not i:
            stats = score(row["program"], rows, branch)
        else:
            msg = prompt(rows[0][1].push, h[:i], feedback, branch)
            if len(row["attempts"]) not in (1, 2):
                raise ValueError("Wrong budget")
            valid = False
            for a in row["attempts"]:
                if valid or a["prompt_sha256"] != hashlib.sha256(msg.encode()).hexdigest():
                    raise ValueError("Feedback mismatch")
                try:
                    code = parse_answer(a["raw"])
                    stats = score(code, rows, branch)
                except (
                    KeyError,
                    ValueError,
                    FloatingPointError,
                    TypeError,
                    IndexError,
                    AttributeError,
                    SyntaxError,
                ) as ex:
                    why = type(ex).__name__ + ": " + str(ex)
                    if a["error"] != why:
                        raise ValueError("Rejection mismatch") from ex
                    msg += "\nYour reply was:\n" + a["raw"] + "\nCorrect the format or computation only. Error: " + why
                else:
                    if "error" in a or row["program"] != code:
                        raise ValueError("Proposal mismatch")
                    valid = True
            if not valid:
                if len(row["attempts"]) != 2 or "stats" in row:
                    raise ValueError("Invalid rejection")
                continue
        if set(stats) != set(row["stats"]):
            raise ValueError("Feedback keys")
        for k, v in stats.items():
            np.testing.assert_allclose(v, row["stats"][k], rtol=0, atol=1e-9)
    if r["chosen"] != selected(h):
        raise ValueError("Different winner")


def manifest(file: Path) -> dict:
    hashes = {f: hash_list(training(f)) for f in FOLDS}
    if hashes != json.loads((PRIOR / "lock.json").read_text())["retained"]:
        raise ValueError("Training file mismatch against the prior study")
    paths = [
        HERE / "PLAN.md",
        HERE / "prior_files.txt",
        HERE / "CONTROLS.md",
        PRIOR / "lock.json",
        HERE.parent / "synthesis" / "interface.txt",
    ]
    for folder in (
        HERE,
        PRIOR,
        HERE.parent,
        HERE.parents[1],
        HERE.parents[1] / "force_study",
        HERE.parent / "synthesis",
    ):
        paths.extend(p for p in folder.glob("*.py") if not p.name.startswith("test_"))
    return dict(
        archive=digest(file),
        files={str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)},
        training=hashes,
    )


def audit(file: Path, source: Path, lock: Path) -> None:
    guard()
    d = json.loads(file.read_text())
    if set(d) != {f"{f}_{a}_{i}_{b}" for f, a, i, b in product(FOLDS, CONDITIONS, RUNS, BRANCHES)}:
        raise ValueError("Expected 56 trajectories")
    for f in FOLDS:
        rows = cache(source, f)
        for arm, i, branch in product(CONDITIONS, RUNS, BRANCHES):
            r = d[f"{f}_{arm}_{i}_{branch}"]
            check_track(r, rows, arm == "adaptive", branch)
            code = r["rounds"][r["chosen"]]["program"]
            for _, m, _ in rows[::8]:
                n = len(m.jac) // 2
                short = FrameSeries(m.jac[:n], {k: v[:n] for k, v in m.values.items()}, m.push)
                np.testing.assert_allclose(apply(code, short, branch), apply(code, m, branch)[:n], atol=1e-8, rtol=0)
        print(f, "decisions and prefixes verified", flush=True)
    with lock.open("x") as fp:
        json.dump(manifest(file), fp, indent=2, sort_keys=True)
        fp.write("\n")


def verify_source(path: Path, receipt: Path) -> None:
    if (path / "started").read_text().strip() != digest(PRIOR / "lock.json"):
        raise ValueError("Prior lock")
    if (path / "complete").read_text().strip() != digest(path / "trials.csv"):
        raise ValueError("Prior score receipt")
    expected = {f"{s}_{f}_{t}.npz" for f, s in product(FOLDS, SPLITS) for t in query(f, s)}
    if {x.name for x in path.glob("*.npz")} != expected:
        raise ValueError("Missing or extra recording")
    if digest(receipt) != RECEIPT:
        raise ValueError("Unexpected archive manifest")
    signatures = {Path(y).name: k for k, y in (r.split() for r in receipt.read_text().splitlines())}
    if not expected <= set(signatures) or any(digest(path / k) != v for k, v in signatures.items()):
        raise ValueError("Changed archive")


def expand(saved: dict, transform, push: bool) -> FrameSeries:
    v = {k.removeprefix("feature_"): x for k, x in saved.items() if k.startswith("feature_")}
    if not all(np.isfinite(x).all() for x in v.values()):
        raise ValueError("Bad input")
    return transform(FrameSeries(tool_jacobian(v["Q"]), v, push))


def read_trial(saved: dict, transform, push: bool, extra, programs: dict) -> tuple:
    m = expand(saved, transform, push)
    if push:
        alternatives, info, traces = extra(m)
    else:
        alternatives = load_vectors(m, extra)
        info, traces = {}, {}
    predictions, gates = estimates(m, programs, alternatives)
    for method in ("mechanical", "anchor") + (("crossed",) if push else ()):
        src = "new_vector_old_gain" if method == "crossed" else method
        np.testing.assert_allclose(predictions[method], saved[src], atol=1e-8, rtol=0)
    for i in RUNS:
        predictions[f"previous_{i}"] = saved[f"adaptive_full_{i}"]
    if push:
        predictions["predictive_gate"] = saved["predictive_gate"]
    y = saved["truth"]
    oracle_controls(m, y, alternatives, predictions, gates)
    stats = {k: metrics(y, value, gates.get(k), push) for k, value in predictions.items()}
    traces.update({"gate_" + k: g for k, g in gates.items()})
    traces.update(
        dict(
            torque=m.values["torque"],
            step=m.values["step"],
            drift=m.values["drift"],
            sens=m.values["sens"],
            support_score=m.values["support_main"],
        )
    )
    return stats, info, dict(**predictions, truth=y, **traces)


def evaluate(file: Path, source: Path, lock: Path, dest: Path, receipt: Path) -> None:
    if json.loads(lock.read_text()) != manifest(file):
        raise ValueError("Source change after lock")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "started").write_text(digest(lock) + "\n")
    verify_source(source, receipt)
    history = json.loads(file.read_text())
    trials, reference, calibration = [], [], []
    for f in FOLDS:
        suite = suite_of(f)
        push = suite == PUSH
        rows = retained(f)
        _, fit, law = calibrate(rows, suite)
        transform, models = fit_model(fit)
        extra = fit_reference(rows, fit, law) if push else load_response(fit, models["memory"])
        for tag, a in models.items():
            for j in range(4):
                info = dict(
                    fold=f,
                    response=tag,
                    joint=j + 1,
                    slope=a.slope[j],
                    precision_scale=a.sigma[j],
                    partial_information=a.leverage[j],
                    prior_fraction=0.001 / (a.leverage[j] + 0.001),
                )
                if not push and tag == "memory":
                    info.update(scalar=extra[0, 0], intercept=extra[1, 0], cosine=extra[1, 1])
                calibration.append(info)
        programs = {(a, i): laws(history, f, a, i) for a, i in product(CONDITIONS, RUNS)}
        for s in SPLITS:
            for task in query(f, s):
                path = source / f"{s}_{f}_{task}.npz"
                with np.load(path, allow_pickle=False) as z:
                    saved = dict(z)
                stats, info, traces = read_trial(saved, transform, push, extra, programs)
                header = dict(fold=f, split=s, task=task)
                trials.extend(header | dict(method=k) | v for k, v in stats.items())
                if push:
                    reference.append(header | dict(active=stats["anchor"]["active"]) | info)
                np.savez_compressed(dest / path.name, **traces)
        print(f, "complete", flush=True)
    for k, data in {"trials": trials, "reference": reference, "calibration": calibration}.items():
        pd.DataFrame(data).to_csv(dest / f"{k}.csv", index=False, float_format="%.14g")
    (dest / "complete").write_text(digest(dest / "trials.csv") + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("audit", "score"))
    p.add_argument("source", type=Path)
    p.add_argument("--archive", type=Path, default=HERE / "archive.json")
    p.add_argument("--lock", type=Path, default=HERE / "lock.json")
    p.add_argument("--out", type=Path)
    p.add_argument("--receipt", type=Path, default=HERE / "prior_files.txt")
    a = p.parse_args()
    if a.stage == "audit":
        audit(a.archive, a.source, a.lock)
    else:
        if a.out is None:
            p.error("--out is required")
        evaluate(a.archive, a.source, a.lock, a.out, a.receipt)
