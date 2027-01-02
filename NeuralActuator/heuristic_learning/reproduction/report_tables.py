"""Reconstruct Tables I–V from the per-trial scores using only the Python standard library."""

import argparse
import csv
import io
import math
import sys
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
MOTION = "results/tasks.csv"
CONDITION = "results/condition_trials.csv"
FORCE = "force_study/results/trials.csv"
SHORT = "force_study/results/sensitivity.csv"
OMITTED = "generalization/separation/results/pooled.csv"
Row = dict[str, str]


def trials(source: str, split: str, method: str = "") -> list[Row]:
    with (ROOT / source).open(encoding="utf-8", newline="") as file:
        return [r for r in csv.DictReader(file) if r["split"] == split and (not method or r["method"] == method)]


def mean(rows: list[Row], column: str) -> float:
    return fmean(float(r[column]) for r in rows)


def result(
    table: str, split: str, metric: str, unit: str, source: str, method: str, rows: list[Row], count: int, value: float
) -> Row:
    if len(rows) != count or len({r["task"] for r in rows}) != count:
        raise ValueError(f"Expected {count} distinct trials for {split}, {method}, {metric}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {metric} for {method}")
    decimals = 0 if unit == "frames" else 2 if table == "III" and unit == "mN" else 3
    printed = f"{value:.{decimals}f}"
    if 0 < value < 10 ** (-decimals) and table == "III":
        printed = "<0.01"
    return dict(
        table=table,
        split=split,
        metric=metric,
        unit=unit,
        method=method,
        trials=str(count),
        value=f"{value:.10g}",
        printed=printed,
        source=source,
    )


def main_comparisons() -> Iterable[Row]:
    suites = {"no_load_no_gripper": 8, "no_load_with_gripper": 2, "force_sensor": 12, "weight_all": 9}
    for name, motion, force in [("NeuralActuator", "released", "released"), ("Ours", "extended", "selected")]:
        joint = trials(MOTION, "test", motion)
        sensor = trials(FORCE, "test", force)

        def arm_error(rows: list[Row]) -> float:
            return fmean(mean(rows, f"J{j}_deg") for j in range(1, 5))

        for suite, count in suites.items():
            subset = [r for r in joint if r["suite"] == suite]
            yield result("I", "test", f"arm_{suite}", "deg", MOTION, name, subset, count, arm_error(subset))
            if suite != "no_load_no_gripper":
                table = "II" if suite == "weight_all" else "I"
                yield result(table, "test", f"grip_{suite}", "mm", MOTION, name, subset, count, mean(subset, "grip_mm"))

        push, replay, load, empty = force_groups(sensor)
        yield result("I", "test", "push", "N", FORCE, name, push, 6, mean(push, "primary_N"))
        yield result("I", "test", "load", "N", FORCE, name, load, 7, mean(load, "primary_N"))
        yield result("I", "test", "empty", "mN", FORCE, name, empty, 2, 1000 * mean(empty, "primary_N"))
        yield result("II", "test", "magnitude", "N", FORCE, name, push, 6, mean(push, "norm_error_N"))
        yield result("II", "test", "replay", "mN", FORCE, name, replay, 6, 1000 * mean(replay, "primary_N"))
        alarms = sum(round(float(r["above_1N"]) * int(r["frames"])) for r in replay)
        yield result("II", "test", "replay_above_1N", "frames", FORCE, name, replay, 6, alarms)

        # Pool confusion counts over the four condition trajectories before computing F1.
        condition = trials(CONDITION, "test", motion)
        positives = sum(int(r["steps"]) for r in condition if r["restricted"] == "1")
        predicted = sum(int(r["predicted_restricted"]) for r in condition)
        tp = sum(int(r["predicted_restricted"]) for r in condition if r["restricted"] == "1")
        yield result("II", "test", "restriction", "F1", CONDITION, name, condition, 4, 2 * tp / (positives + predicted))
        for task in ("circular_cw", "circular_ccw"):
            subset = [r for r in joint if r["task"] == task]
            yield result("II", "test", task, "deg", MOTION, name, subset, 1, arm_error(subset))
        for task in ("go_up_stay_300g", "pick_place_300g"):
            subset = [r for r in load if r["task"] == task]
            yield result("II", "test", task, "N", FORCE, name, subset, 1, mean(subset, "primary_N"))


def force_groups(rows: list[Row]) -> list[list[Row]]:
    return [
        [r for r in rows if r["suite"] == suite and r["active"] == active]
        for suite in ("force_sensor", "weight_all")
        for active in ("True", "False")
    ]


def coverage(split: str) -> Iterable[Row]:
    for method in ("released", "deployment", "extended", "nine_frames", "selected"):
        if method == "nine_frames":
            source, column, data = SHORT, "nine_frames_N", trials(SHORT, split)
        else:
            source, column, data = FORCE, "primary_N", trials(FORCE, split, method)
        metrics = [("push", 6, "N"), ("replay", 6, "mN"), ("load", 7, "N"), ("empty", 2, "mN")]
        for (metric, count, unit), rows in zip(metrics, force_groups(data), strict=True):
            value = mean(rows, column) * (1000 if unit == "mN" else 1)
            yield result("III", split, metric, unit, source, method, rows, count, value)


def exclusions(split: str) -> Iterable[Row]:
    methods = {
        "IV": ("anchor", "mechanical", "starter", "gate_only", "vector_only", "blind", "adaptive", "oracle"),
        "V": ("seed_prior", "seed_gravity", "seed_empty_fit", "seed_leverage"),
    }
    for table, group in methods.items():
        for method in group:
            rows = trials(OMITTED, split, method)
            pushes = [r for r in rows if r["fold"] in {"x", "y", "z"}]
            active = [r for r in pushes if r["active"] == "True"]
            replay = [r for r in pushes if r["active"] == "False"]
            metrics = [("push", active, 6, "mae_N"), ("replay", replay, 6, "mae_N")]
            if table == "V":
                metrics.insert(1, ("strong", active, 6, "strong_N"))
            else:
                loads = [r for r in rows if r["fold"].endswith("g") and r["active"] == "True"]
                heavy = [r for r in loads if r["fold"] == "500g"]
                metrics.extend([("load", loads, 7, "mae_N"), ("500g", heavy, 1, "mae_N")])
            for metric, subset, count, column in metrics:
                yield result(table, split, metric, "N", OMITTED, method, subset, count, mean(subset, column))


def render() -> str:
    rows = list(main_comparisons())
    for split in ("validation", "test"):
        rows.extend(coverage(split))
        rows.extend(exclusions(split))
    if len({(r["table"], r["split"], r["metric"], r["method"]) for r in rows}) != len(rows) or len(rows) != 164:
        raise ValueError("Expected 164 unique table entries")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(rows, key=lambda r: r["table"]))
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare against report/tables.csv instead of printing CSV"
    )
    args = parser.parse_args()
    data = render()
    if not args.check:
        sys.stdout.write(data)
    elif data == (ROOT / "report/tables.csv").read_text(encoding="utf-8"):
        print("Tables I–V match all 164 entries in report/tables.csv.")
    else:
        raise SystemExit("Table mismatch. Run without --check and compare with report/tables.csv.")


if __name__ == "__main__":
    main()
