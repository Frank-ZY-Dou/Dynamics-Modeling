"""Compare four sensing alternatives after the original benchmark. Run after audit.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from probe import FAULT, LOAD, METHODS, PUSH, grams, study
from protocol import configuration, task_paths
from sklearn.metrics import f1_score, roc_auc_score

SUITES = (PUSH, LOAD, FAULT)


def summarize(results: dict, split: str) -> tuple[pd.DataFrame, list[dict]]:
    records = []
    scores = {}
    for suite in SUITES:
        data = results[suite]["scores"]
        expected = set(task_paths(configuration(suite), split))
        if set(data) != set(METHODS) or any(set(tasks) != expected for tasks in data.values()):
            raise ValueError(f"Incomplete {split} results for {suite}")
    for method in METHODS:
        stats = {}
        for suite, names in [(PUSH, ("push", "replay")), (LOAD, ("loaded", "empty"))]:
            values = results[suite]["scores"][method]
            groups = {k: [] for k in names}
            for key, mae in values.items():
                null = key.endswith("_ref") if suite == PUSH else grams(key) == 0
                group = names[int(null)]
                if not np.isfinite(mae) or mae < 0:
                    raise ValueError(f"{method} has invalid MAE")
                groups[group].append(mae)
                records.append({"split": split, "method": method, "group": group, "task": key, "mae_N": mae})
            stats.update({f"{group}_N": np.mean(arr) for group, arr in groups.items()})
        stats["push_replay_N"] = (stats["push_N"] + stats["replay_N"]) / 2
        rows = results[FAULT]["scores"][method]
        pred = np.concatenate(list(rows.values()))
        truth = np.concatenate([np.full(len(a), task.endswith("_degrade")) for task, a in rows.items()])
        stats["f1"] = f1_score(truth, pred < 0.5)
        stats["auc_roc"] = roc_auc_score(truth, -pred)
        for key in ("f1", "auc_roc"):
            np.testing.assert_allclose(stats[key], results[FAULT]["classification"][method][key], rtol=0, atol=1e-12)
        scores[method] = stats
    return pd.DataFrame.from_dict(scores, orient="index"), records


def select(validation: pd.DataFrame) -> dict[str, str]:
    """Compare D and the four telemetry-based readouts. Exclude the command control and the network."""
    v = validation.loc[list(METHODS[1:-1])]
    if not np.isfinite(v.to_numpy()).all():
        raise ValueError("Non-finite validation scores")
    return {PUSH: v.push_replay_N.idxmin(), LOAD: v.loaded_N.idxmin(), FAULT: v.f1.idxmax()}


def main(archive: Path) -> None:
    directory = archive / "sensing"
    logs = directory / "logs"
    logs.mkdir(parents=True, exist_ok=False)
    reports, trials = {}, []
    for split in ("validation", "test"):
        runs = {suite: study(suite, 0, split, logs / f"{suite}_{split}.json", archive) for suite in SUITES}
        scores, records = summarize(runs, split)
        reports[split] = scores
        trials.extend(records)
        if split == "validation":
            choices = select(scores)
            (directory / "selection.json").write_text(json.dumps(choices, indent=2) + "\n")
            print("Validation selection", choices)
        print(split)
        print(scores.round(5))
    omitted = []
    for mass in (200, 300, 400, 500):
        run = study(LOAD, mass, "test", logs / f"without_{mass}.json", archive)
        for key in run["scores"]["extended"]:
            if grams(key) != mass:
                raise ValueError(f"Unexpected mass in {key}")
            omitted.append({"task": key, **{m: run["scores"][m][key] for m in METHODS[1:]}})
    held = pd.DataFrame(omitted).set_index("task")
    loaded = {v["task"] for v in trials if v["group"] == "loaded"}
    if not held.index.is_unique or set(held.index) != loaded or len(loaded) != 7:
        raise ValueError("Omission folds must cover the seven loaded tasks once each")
    print("MAE after removing each target mass")
    print(held.mean().round(5))
    held.to_csv(directory / "omitted.csv", float_format="%.9f")
    pd.concat(reports, names=["split", "method"]).to_csv(directory / "summary.csv", float_format="%.9f")
    pd.DataFrame(trials).to_csv(directory / "tasks.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Benchmark output directory with saved rollouts")
    main(parser.parse_args().archive)
