"""Test a single motion calibration fitted on the ten free-motion tasks."""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from benchmark import official
from equations import Policy, Signals
from protocol import ROOT, configuration, score, simulator, task_paths

SOURCE = ("no_load_no_gripper", "no_load_with_gripper")
TARGET = ("force_sensor", "weight_all")
BASELINES = ("released", "current", "extended")


def training_paths() -> list[Path]:
    configs = {s: configuration(s) for s in SOURCE + TARGET}
    models = {cfg["mjcf_path"] for cfg in configs.values()}
    if len(models) != 1 or any(c.get("current_lowpass_alpha", 0) for c in configs.values()):
        raise ValueError("The four suites must share one model and raw current convention")
    sources = [ROOT / p for suite in SOURCE for p in configs[suite]["datasets"]]
    forbidden = {ROOT / p for suite in TARGET for p in configs[suite]["datasets"]}
    if len(sources) != 80 or len(set(sources)) != 80 or any(p.parent.name != "train" for p in sources):
        raise ValueError("Expected 80 free-motion training records")
    if forbidden.intersection(sources):
        raise ValueError("Target used in calibration")
    return sources


def fit_free() -> Policy:
    """Only positions, commands and currents from free motion enter the regression."""
    training = [(p.parents[1].name, official.load_csv_data(str(p), 0.0)) for p in training_paths()]
    # C and D share the motion equation. Supplying a free-motion suite disables sensor fitting.
    policy = Policy.fit(SOURCE[0], "calibrated", training, simulator(configuration(SOURCE[0])))
    if policy.sensor is not None or len(policy.inverse) != 5:
        raise ValueError("Unexpected calibration")
    return policy


def evaluate(policy: Policy, suite: str, split: str, archive: Path, destination: Path) -> list[dict]:
    if suite not in TARGET:
        raise ValueError(suite)
    cfg = configuration(suite)
    records = {k: official.load_csv_data(str(p), 0.0) for k, p in task_paths(cfg, split).items()}
    inputs = []
    for task, record in records.items():
        guide, _, _ = policy.predict(Signals.from_record(record))
        cmd = record["goal_positions"].copy()
        cmd[:, :4] = guide[:, :4]
        inputs.append((task, dict(record, goal_positions=cmd, goal_aperture=guide[:, 4])))
    official.clear_eval_cache()
    raw = destination / split / suite
    with contextlib.redirect_stdout(io.StringIO()):
        reference = official.evaluate_batch_mjx(
            policy.controller, {}, inputs, cfg, simulator(cfg), verbose=False, dump_dir=str(raw), norm_stats=None
        )
    if set(records) != {k for k in reference if not k.startswith("CLASSIFICATION")}:
        raise ValueError("Incomplete evaluation")
    rows = []
    for task, record in records.items():
        row = {"split": split, "suite": suite, "task": task}
        for name in (*BASELINES, "free"):
            folder = raw if name == "free" else archive / f"{split}_{name}" / suite
            with np.load(folder / f"{task}_rollout.npz") as log:
                q = log["sim_q"]
                if name == "free":
                    np.testing.assert_array_equal(log["gt_q"][:, :4], record["positions"][1:, :4])
            # Only motion is scored here. Use the same q[t+1] indices for every method.
            diff = score(q, np.zeros((len(q), 3)), record)
            if name == "free":
                paired = diff["joints_deg"] + [diff["grip_mm"]]
                np.testing.assert_allclose(paired, [reference[task][f"J{i}"] for i in range(1, 6)], atol=1e-6)
            row[f"{name}_deg"] = np.mean(diff["joints_deg"])
            row[f"{name}_mm"] = diff["grip_mm"]
        rows.append(row)
    return rows


def main(archive: Path) -> None:
    out = archive / "transfer"
    out.mkdir(exist_ok=False)
    fitted = fit_free()
    rows = []
    for split in ("validation", "test"):
        for suite in TARGET:
            print(split, suite, flush=True)
            rows.extend(evaluate(fitted, suite, split, archive, out))
    df = pd.DataFrame(rows)
    if len(df) != 42 or df.duplicated(["split", "suite", "task"]).any():
        raise ValueError("Incomplete table")
    df.to_csv(out / "motion.csv", index=False, float_format="%.9f")
    for (split, suite), table in df.groupby(["split", "suite"]):
        print(split, suite, len(table))
        print(table.mean(numeric_only=True).round(5))
        print("Lower arm error than NeuralActuator", int((table.free_deg < table.released_deg).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Benchmark output directory with saved rollouts")
    main(parser.parse_args().archive)
