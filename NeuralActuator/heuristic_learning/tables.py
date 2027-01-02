"""Produce the tables and the task-level results from the full rollout metrics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from audit import load_results, require
from deflection import save_pairs
from protocol import METHODS, TASKS

NAMES = {
    "released": "NeuralActuator",
    "servo": "A",
    "current": "B",
    "calibrated": "C",
    "extended": "Heuristic (D)",
    "delayed": "C, lag 1",
}
FREE, GRIP, PUSH, LOAD, FAULT = TASKS
PAIR = ("released", "extended")


def reduce_tasks(entry: dict, suite: str) -> dict:
    tasks = entry["tasks"]
    means = np.asarray([r["joints_deg"] for r in tasks.values()]).mean(0)
    summary = {"angle": float(means.mean()), "grip": float(np.mean([r["grip_mm"] for r in tasks.values()]))}
    summary.update({f"J{i + 1}": float(x) for i, x in enumerate(means)})
    if suite == PUSH:
        for ref, key in [(False, "push"), (True, "ref")]:
            errors = [r["force_N"] for task, r in tasks.items() if task.endswith("_ref") == ref]
            require(len(errors) == 6, "Expected six pushes and six replays")
            summary[key] = float(np.mean(errors))
    if suite == LOAD:
        loaded = [r["z_N"] for task, r in tasks.items() if "no_force" not in task]
        empty = [r["z_N"] for task, r in tasks.items() if "no_force" in task]
        require((len(loaded), len(empty)) == (7, 2), "Wrong payload group")
        summary.update(
            F9=float(np.mean([r["force_N"] for r in tasks.values()])),
            Z7=float(np.mean(loaded)),
            Z2=float(np.mean(empty)),
        )
    if suite == FAULT:
        summary.update(entry["J3"])
    return summary


def paired(entries: dict, suite: str, key: str) -> tuple[int, int, float, float, float]:
    a, b = [entries[m][suite]["tasks"] for m in PAIR]
    names = list(a)
    if key == "push":
        names = [n for n in names if not n.endswith("_ref")]
    if key == "ref":
        names = [n for n in names if n.endswith("_ref")]
    if key == "Z7":
        names = [n for n in names if "no_force" not in n]
    field = {"angle": "joints_deg", "push": "force_N", "ref": "force_N", "Z7": "z_N"}[key]
    delta = np.array([np.mean(b[n][field]) - np.mean(a[n][field]) for n in names])
    loo = (delta.sum() - delta) / (len(delta) - 1)
    return int((delta < 0).sum()), len(delta), float(delta.mean()), float(loo.min()), float(loo.max())


def to_csv(data: dict, path: Path) -> None:
    with (path / "tasks.csv").open("w", newline="") as table, (path / "condition.csv").open("w", newline="") as cond:
        writer = csv.writer(table, lineterminator="\n")
        clf = csv.writer(cond, lineterminator="\n")
        writer.writerow(
            [
                "split",
                "method",
                "suite",
                "task",
                "steps",
                "J1_deg",
                "J2_deg",
                "J3_deg",
                "J4_deg",
                "grip_mm",
                "force_N",
                "z_N",
            ]
        )
        fields = ["tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "f1", "auc_roc"]
        clf.writerow(["split", "method", *fields])
        for split, methods in data.items():
            for m, entries in methods.items():
                for suite, entry in entries.items():
                    for task, r in entry["tasks"].items():
                        writer.writerow(
                            [
                                split,
                                m,
                                suite,
                                task,
                                r["steps"],
                                *r["joints_deg"],
                                r["grip_mm"],
                                r.get("force_N", ""),
                                r.get("z_N", ""),
                            ]
                        )
                clf.writerow([split, m, *[entries[FAULT]["J3"][k] for k in fields]])


def condition_trials(out: Path, dest: Path, data: dict) -> None:
    """Keep the four recording labels visible behind the pooled metrics."""
    fields = ["split", "method", "task", "steps", "restricted", "predicted_restricted", "errors"]
    with (dest / "condition_trials.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        for split, methods in data.items():
            for method, entries in methods.items():
                errors = 0
                for task, row in entries[FAULT]["tasks"].items():
                    path = out / f"{split}_{method}" / FAULT / f"{task}_rollout.npz"
                    with np.load(path) as rollout:
                        normal = rollout["normal"]
                    n = row["steps"]
                    require(normal.shape == (n,) and np.isfinite(normal).all(), "Invalid J3 scores")
                    positive = task.endswith("_degrade")
                    predicted = int(np.sum(normal < 0.5))
                    count = n - predicted if positive else predicted
                    writer.writerow([split, method, task, n, int(positive), predicted, count])
                    errors += count
                totals = entries[FAULT]["J3"]
                require(errors == totals["fp"] + totals["fn"], "Inconsistent J3 counts")


def markdown(data: dict) -> str:
    lines = [
        "# OpenManipulator-X results",
        "",
        "The comparison uses full test trajectories. D is the validation-selected equation system. "
        "Rows A–C and the delay check are [ablations](../README.md#equations). "
        "The [task scores](tasks.csv) and [condition scores](condition.csv) include the validation split.",
        "",
    ]
    agg = {
        s: {m: {k: reduce_tasks(v, k) for k, v in d.items()} for m, d in methods.items()} for s, methods in data.items()
    }

    def header(columns: str) -> None:
        labels = columns.split("|")
        lines.extend(["| " + " | ".join(labels) + " |", "| --- |" + " ---: |" * (len(labels) - 1)])

    def row(name: str, values: list) -> None:
        require(all(x is None or np.isfinite(x) for x in values), "Non-finite metric")
        cells = ["—" if x is None else str(x) if isinstance(x, int) else f"{x:.4f}" for x in values]
        lines.append("| " + " | ".join([name, *cells]) + " |")

    def values(m: str, k: str, keys: str, s: str = "test") -> list:
        return [agg[s][m][k][field] for field in keys.split()]

    lines.extend(["## 1. Free motion", "", "J1–J4 and their mean are in degrees. Grip measures one slide in mm.", ""])
    header("Task set and method|J1|J2|J3|J4|Mean|Grip")
    for k, name in [(FREE, "No gripper (8)"), (GRIP, "With gripper (2)")]:
        for m in PAIR:
            arm = values(m, k, "J1 J2 J3 J4 angle")
            finger = None if k == FREE else agg["test"][m][k]["grip"]
            row(f"{name}, {NAMES[m]}", [*arm, finger])
    lines.extend(
        [
            "",
            "## 2. External force",
            "",
            "Motion averages all 12 tasks. Force is the mean absolute component error in N over all "
            "frames of each of six pushes or six replays.",
            "",
        ]
    )
    header("Method|J1|J2|J3|J4|Mean|Grip|Push|Replay")
    for m in PAIR:
        row(NAMES[m], values(m, PUSH, "J1 J2 J3 J4 angle grip push ref"))
    lines.extend(
        [
            "",
            "## 3. Payload",
            "",
            "Motion and F (three components) average nine tasks. Z is the vertical MAE in N for the "
            "seven loaded tasks and the two empty tasks separately. The metric includes frames before "
            "pickup and after release.",
            "",
        ]
    )
    header("Method|J1|J2|J3|J4|Mean|Grip|F (9)|Z (7)|Z (2)")
    for m in PAIR:
        row(NAMES[m], values(m, LOAD, "J1 J2 J3 J4 angle grip F9 Z7 Z2"))
    lines.extend(
        [
            "",
            "## 4. Joint 3 restriction",
            "",
            "Restricted is positive. Counts and scores pool frames from four trials. Tied pairs receive "
            "half credit for AUROC. See the [per-trial counts](condition_trials.csv).",
            "",
        ]
    )
    header("Method|Accuracy|Precision|Recall|F1|AUROC|TP|FP|TN|FN")
    for m in PAIR:
        row(NAMES[m], values(m, FAULT, "accuracy precision recall f1 auc_roc tp fp tn fn"))
    lines.extend(
        [
            "",
            "## Paired differences",
            "",
            "Counts give tasks where D has lower error. Differences are D minus NeuralActuator. The "
            "last two columns give the extreme mean differences when omitting one task at a time. These "
            "are sensitivity ranges.",
            "",
        ]
    )
    header("Metric|Lower|Mean difference|Min|Max")
    for k, field, title in [
        (FREE, "angle", "Free (deg)"),
        (GRIP, "angle", "Gripper tasks (deg)"),
        (PUSH, "angle", "Push and replay (deg)"),
        (LOAD, "angle", "Payload (deg)"),
        (PUSH, "push", "Push (N)"),
        (PUSH, "ref", "Replay (N)"),
        (LOAD, "Z7", "Loaded Z (N)"),
    ]:
        lower, n, avg, lo, hi = paired(data["test"], k, field)
        lines.append(f"| {title} | {lower}/{n} | {avg:+.4f} | {lo:+.4f} | {hi:+.4f} |")
    for split in ("validation", "test"):
        lines.extend(
            [
                "",
                f"## {split.capitalize()} breakdown",
                "",
                "The first four columns give arm MAE in degrees. The next three give force MAE in N. The "
                "final column gives restriction F1.",
                "",
            ]
        )
        header("Method|Free|With gripper|Push and replay|Payload|Push|Replay|Loaded Z|F1")
        for m in METHODS:
            row(
                NAMES[m],
                [agg[split][m][k]["angle"] for k in (FREE, GRIP, PUSH, LOAD)]
                + values(m, PUSH, "push ref", split)
                + values(m, LOAD, "Z7", split)
                + values(m, FAULT, "f1", split),
            )
    lines.extend(
        [
            "",
            "## Matched push and replay",
            "",
            "This post hoc [displacement check](deflection.csv) subtracts the no-contact trajectory from each "
            "push under the same commands. The observed column is the mean absolute measured difference in degrees. "
            "Each method column gives the mean absolute error in predicting that difference, also in degrees. "
            "Each pair keeps its own measured initial states.",
            "",
            "The [current diagnostic](current_check.csv) bypasses the simulator. It uses the same pairs to "
            "check the sign and joint order of the proportional inversion. Channels 1234 give the actual "
            "ordering. For example, 1243 exchanges J3 and J4. All error columns are in degrees.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    data = {s: {m: load_results(args.out, s, m) for m in METHODS} for s in ("validation", "test")}
    args.dest.mkdir(parents=True, exist_ok=True)
    report = markdown(data)
    to_csv(data, args.dest)
    condition_trials(args.out, args.dest, data)
    save_pairs(args.out, args.dest)
    (args.dest / "README.md").write_text(report)


if __name__ == "__main__":
    main()
