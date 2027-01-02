"""Select once per suite. Only training recordings enter these functions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from force_data import SUITES, Trial, folds, primary_error, records

# isort: split
from equations import Signals
from estimators import Reader, fit
from protocol import ROOT, configuration, digest


def signature() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    sources = [
        base / x
        for x in ("PROTOCOL.md", "select_rules.py", "observer.py", "estimators.py", "memory_laws.py", "force_data.py")
    ]
    sources += [base.parent / x for x in ("protocol.py", "equations.py")]
    sources += [ROOT / "configs" / f"{s}.yaml" for s in SUITES]
    sources += [ROOT / p for s in SUITES for p in configuration(s)["datasets"]]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(sources)}


def check_causal(model: Reader, s: Signals) -> None:
    """A truncated prefix and the same prefix with a different suffix must agree."""
    baseline = model(s)
    k = len(s.command) // 2
    u, i = s.command.copy(), s.current.copy()
    u[k:] *= -1
    i[k:] += 300
    for new in (Signals(u, i), Signals(u[:k], i[:k])):
        given = model(new)
        if set(given) != set(baseline):
            raise ValueError("Method list changed")
        for name, data in given.items():
            np.testing.assert_allclose(data[:k], baseline[name][:k], rtol=0, atol=1e-8, err_msg=name)


def select(suite: str, index: int) -> pd.DataFrame:
    train, query = folds(records(suite))[index]
    model = fit(train, suite)
    check_causal(model, query[0].telemetry)
    rows = []
    for r in query:
        for k, v in model(r.telemetry).items():
            rows.append((suite, index, r.key, r.active, k, primary_error(suite, v, r.target)))
    return pd.DataFrame(rows, columns=["suite", "fold", "trial", "active", "candidate", "mae"])


def reduce_folds(frame: pd.DataFrame, rows: list[Trial]) -> pd.DataFrame:
    if frame.duplicated(["trial", "candidate"]).any():
        raise ValueError("Repeated fold scores")
    expected = {r.key for r in rows}
    if not set(frame.trial) == expected or frame.groupby("candidate").size().ne(len(expected)).any():
        raise ValueError("Incomplete cross-validation")
    if not np.isfinite(frame.mae).all() or (frame.mae < 0).any():
        raise ValueError("Invalid score")
    for r in rows:
        group = frame[frame.trial == r.key]
        if not group.fold.eq((r.repeat - 1) % 4).all() or not group.active.eq(r.active).all():
            raise ValueError("Incorrect group")
    out = frame.groupby(["candidate", "active"]).mae.mean().unstack()
    out.columns = ["zero_N", "active_N"]
    out["score_N"] = frame.groupby("candidate").mae.mean()
    return out.reset_index().sort_values(["score_N", "candidate"])


def choose(out: Path) -> None:
    columns = []
    selected = {}
    for suite in SUITES:
        df = pd.concat([pd.read_csv(out / f"{suite}_{i}.csv", float_precision="round_trip") for i in range(4)])
        if not df.suite.eq(suite).all():
            raise ValueError("Incorrect task suite")
        tab = reduce_folds(df, records(suite))
        candidates = tab.candidate.tolist()
        selected[suite] = {"choice": candidates[0], "candidates": sorted(candidates)}
        columns.append(tab.assign(suite=suite))
    path = out / "selection.csv"
    pd.concat(columns).to_csv(path, index=False, mode="x", float_format="%.12g")
    info = {"selection": selected, "training_and_code": signature(), "score_table": digest(path)}
    with (out / "selection.json").open("x") as f:
        json.dump(info, f, indent=2, sort_keys=True, allow_nan=False)
    print({k: v["choice"] for k, v in selected.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fold", type=int, choices=range(4))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.fold is None:
        choose(args.output)
    else:
        for suite in SUITES:
            result = select(suite, args.fold)
            result.to_csv(args.output / f"{suite}_{args.fold}.csv", index=False, mode="x")
