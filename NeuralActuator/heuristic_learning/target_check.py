"""Compare D's corrected reference and its closed-loop rollout against the same encoder samples."""

from __future__ import annotations

import argparse
import contextlib
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from equations import Policy, Signals
from protocol import ROOT, TASKS, configuration, score, simulator, task_paths

sys.path.insert(0, str(ROOT))

# Some versions of Warp print import diagnostics to stdout. Keep CSV output machine-readable.
with contextlib.redirect_stdout(sys.stderr):
    from evaluate_actuator import load_csv_data

RESULTS = Path(__file__).resolve().parent / "results"
SUITES = ("no_load_no_gripper", "no_load_with_gripper", "force_sensor", "weight_all")
KEY = ["split", "suite", "task"]


def read_record(path: Path) -> dict:
    """Require the command and measurement channels before calling the benchmark loader."""
    with path.open(encoding="utf-8") as stream:
        columns = set(next(csv.reader(stream)))
    required = {"aperture", "goal_aperture"}
    for prefix in ("pos", "current", "goal_pos"):
        required.update(f"{prefix}{i}" for i in range(1, 6))
    if not columns.issuperset(required):
        raise ValueError(f"{path.name} lacks {sorted(required - columns)}")
    return load_csv_data(str(path), 0.0)


def target_error(guide: np.ndarray, record: dict) -> tuple[float, float]:
    """Score the unintegrated reference at t against the encoder at t+1."""
    if guide.shape != (record["n_samples"], 5):
        raise ValueError("Expected one five-coordinate command per sample including terminal padding")
    q = guide[:-1].copy()  # The evaluator never steps from the padded terminal command.
    q[:, 4] *= 1e-3  # The controller takes millimeters; protocol.score expects meters.
    metrics = score(q, np.zeros((len(q), 3)), record)
    return float(np.mean(metrics["joints_deg"])), metrics["grip_mm"]


def evaluate() -> pd.DataFrame:
    """Refit the unchanged suite-specific controller on train and join the frozen rollout scores."""
    rows = []
    for suite in SUITES:
        cfg = configuration(suite)
        if cfg.get("current_lowpass_alpha", 0):
            raise ValueError("The published comparison uses raw currents")
        train = [(Path(p).parents[1].name, read_record(ROOT / p)) for p in cfg["datasets"]]
        model = Policy.fit(suite, "extended", train, simulator(cfg))
        for split in ("validation", "test"):
            for task, path in task_paths(cfg, split).items():
                record = read_record(path)
                guide, _, _ = model.predict(Signals.from_record(record))
                arm, grip = target_error(guide, record)
                rows.append((split, suite, task, len(guide) - 1, arm, grip))

    targets = pd.DataFrame(rows, columns=KEY + ["steps", "target_deg", "target_mm"])
    scores = pd.read_csv(RESULTS / "tasks.csv")
    rollout = scores[(scores.method == "extended") & scores.suite.isin(SUITES)].copy()
    joints = [f"J{j}_deg" for j in range(1, 5)]
    rollout["rollout_deg"] = rollout[joints].mean(axis=1, skipna=False)
    rollout["rollout_mm"] = rollout.grip_mm
    ref = rollout[KEY + ["steps", "rollout_deg", "rollout_mm"]]
    result = targets.merge(ref, on=KEY + ["steps"], how="outer", validate="one_to_one")
    if len(result) != 2 * sum(TASKS[s] for s in SUITES) or not np.isfinite(result.iloc[:, 3:]).all().all():
        raise ValueError("Incomplete, misaligned or nonfinite trial scores")
    return result.sort_values(KEY).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Verify the published target scores instead of writing CSV"
    )
    args = parser.parse_args()
    result = evaluate()
    if args.check:
        saved = pd.read_csv(RESULTS / "target.csv")
        pd.testing.assert_frame_equal(result, saved, rtol=0, atol=1e-8)
        for split, group in result.groupby("split"):
            wins = (group.target_deg < group.rollout_deg).sum()
            print(f"{split}: lower arm MAE before integration on {wins}/{len(group)} trajectories")
    else:
        result.to_csv(sys.stdout, index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
