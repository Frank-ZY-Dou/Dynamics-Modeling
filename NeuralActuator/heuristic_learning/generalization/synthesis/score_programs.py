"""Evaluate frozen estimators on the released validation and test trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from algebra import interpret
from channels import HERE, FrameSeries, learn
from inner import cache
from lock import decision, programs
from mechanics import estimates, moment

# isort: split
from equations import Signals, mean_past
from force_data import PUSH, load_trial
from measure import SPLITS, metrics
from protocol import digest
from splits import FOLDS, ROOT, query, retained, suite_of


def anchor(series: FrameSeries) -> np.ndarray:
    x = series.values
    if series.push:
        return x["F"] * (np.linalg.norm(x["F"], axis=1, keepdims=True) > 1.3)
    active = mean_past(x["p"], 4) > 0.5
    pred = mean_past(np.maximum(0, x["F"]), 12) * active
    return np.column_stack([np.zeros((len(pred), 2)), -pred])


def check_prefix(infer, signals: Signals, data: FrameSeries, codes: set[str], s: np.ndarray) -> None:
    n = len(data.jac) // 2
    prefix = infer(Signals(signals.command[:n], signals.current[:n]))
    for name in data.values:
        np.testing.assert_allclose(prefix.values[name], data.values[name][:n], rtol=0, atol=1e-9)
    for code in codes:
        np.testing.assert_allclose(interpret(code, prefix), interpret(code, data)[:n], rtol=0, atol=1e-8)
    full = estimates(data, s)[0]
    for k, v in estimates(prefix, s)[0].items():
        np.testing.assert_allclose(v, full[k][:n], rtol=0, atol=1e-8)


def evaluate(fold: str, dest: Path, source: Path, file: Path) -> None:
    suite = suite_of(fold)
    all_specs = json.loads(file.read_text())
    if set(all_specs) != set(FOLDS) or any(v != decision(k, v["history"]) for k, v in all_specs.items()):
        raise ValueError("Invalid program archive")
    spec = all_specs[fold]
    chosen = programs(spec)
    s = moment(cache(source, fold))
    infer = learn(retained(fold), suite)
    path = dest / fold
    path.mkdir(exist_ok=False, parents=True)
    prior = pd.read_csv(HERE.parent / "results/feedback/trials.csv")
    ref = prior[(prior.method == "groups") & (prior.fold == fold)].set_index(["split", "task"])
    results, objectives = [], []
    for split in SPLITS:
        forecasts = {}
        for name, f in query(fold, split).items():
            r = load_trial(name, ROOT / f)
            data = infer(r.telemetry)
            check_prefix(infer, r.telemetry, data, set(chosen.values()), s)
            predictions = {k: interpret(v, data) for k, v in chosen.items()}
            controls, ungated = estimates(data, s)
            predictions.update({"balance_" + k: a for k, a in controls.items()})
            predictions["anchor"] = anchor(data)
            for method, pred in predictions.items():
                result = metrics(suite, r, pred)
                if method == "anchor":
                    previous = ref.loc[(split, name)]
                    if result["frames"] != previous.frames:
                        raise ValueError("Frame mismatch")
                    for k in ("mae_N", "magnitude_N"):
                        np.testing.assert_allclose(result[k], previous[k], rtol=0, atol=2e-9)
                forecasts[method + "__" + name] = pred
                results.append(dict(fold=fold, suite=suite, split=split, task=name, method=method, **result))
            if r.active:
                keep = np.linalg.norm(r.target, axis=1) > (2.0 if suite == PUSH else 0)
                truth = r.target if suite == PUSH else -r.target[:, 2:]
                for method, pred in ungated.items():
                    delta = (pred - truth)[keep]
                    objectives.append(
                        dict(
                            fold=fold,
                            suite=suite,
                            split=split,
                            task=name,
                            method=method,
                            n=int(keep.sum()),
                            mse_N2=np.mean(delta**2),
                        )
                    )
        np.savez_compressed(path / f"{split}.npz", **forecasts)
    for name, rows in (("trials", results), ("objective", objectives)):
        pd.DataFrame(rows).to_csv(path / f"{name}.csv", index=False, float_format="%.12g")
    files = {p.name: digest(p) for p in sorted(path.iterdir())}
    receipt = dict(files=files, inputs=spec["data"], programs=digest(file), fold=fold)
    (path / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(fold, len(results), "checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("folds", nargs="+", choices=FOLDS)
    opt = parser.parse_args()
    for f in opt.folds:
        evaluate(f, opt.output, opt.channels, HERE / "programs.json")
