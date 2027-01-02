"""Export the measurements and estimator outputs plotted in the technical report."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parent
DT = 0.017


def recording(suite: str, task: str) -> pd.DataFrame:
    config = yaml.safe_load((ROOT / "configs" / f"{suite}.yaml").read_text(encoding="utf-8"))
    return pd.read_csv(ROOT / config["test_datasets"][task])


def export(rollouts: Path, forces: Path, scores: Path, output: Path) -> None:
    """Use three existing evaluation directories and a new output directory."""
    output.mkdir(parents=True, exist_ok=False)

    def save(name: str, **columns: np.ndarray) -> None:
        table = pd.DataFrame(columns)
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError(f"Nonfinite value in {name}")
        table.to_csv(output / f"{name}.csv", index=False, float_format="%.10g")

    def rollout(model: str, suite: str, task: str, key: str) -> np.ndarray:
        with np.load(rollouts / f"test_{model}" / suite / f"{task}_rollout.npz") as archive:
            return archive[key]

    suite, task = "no_load_no_gripper", "backward_forward"
    angle = recording(suite, task).pos2.to_numpy()[1:]
    save(
        "free_motion",
        time_s=(1 + np.arange(len(angle))) * DT,
        j2_deg=np.rad2deg(angle),
        na_error_deg=np.rad2deg(rollout("released", suite, task, "sim_q")[:, 1] - angle),
        d_error_deg=np.rad2deg(rollout("extended", suite, task, "sim_q")[:, 1] - angle),
    )

    suite, task = "force_sensor", "force_z_plus"
    push = recording(suite, task)
    replay = recording(suite, task + "_ref")
    position = rollout("extended", suite, task, "sim_q")[:, 1]
    reference = rollout("extended", suite, task + "_ref", "sim_q")[:, 1]
    sensor = push[["force_x", "force_y", "force_z"]].replace(-999, 0).to_numpy()[:-1]
    neural = rollout("released", suite, task, "force")
    with np.load(forces / f"test_{suite}_{task}.npz") as archive:
        selected = archive["consensus"]
    vectors = {
        f"{name}_{axis}_N": f[:, i]
        for name, f in [("sensor", sensor), ("na", neural), ("full", selected)]
        for i, axis in enumerate("xyz")
    }
    save(
        "push_z_plus",
        time_s=np.arange(len(sensor)) * DT,
        command_j2_deg=np.rad2deg(push.goal_pos2.to_numpy()[:-1]),
        current_j2_mA=push.current2.to_numpy()[:-1],
        next_deflection_deg=np.rad2deg((push.pos2 - replay.pos2).to_numpy()[1:]),
        d_next_deflection_deg=np.rad2deg(position - reference),
        d_z_N=rollout("extended", suite, task, "force")[:, 2],
        **vectors,
    )

    programs = (STUDY / "generalization/separation/archive.json").read_text(encoding="utf-8")
    archive = json.loads(programs)
    costs = [[r["stats"]["cost"] for r in archive[f"x_adaptive_{i}_vector"]["rounds"]] for i in range(2)]
    save("search_x", revision=np.arange(4), run_1_N=np.array(costs[0]), run_2_N=np.array(costs[1]))

    with np.load(scores / "test_x_force_x_plus_ref.npz") as trial:
        save(
            "replay_x_plus",
            time_s=np.arange(len(trial["truth"])) * DT,
            mechanical_z_N=trial["mechanical"][:, 2],
            gravity_term_z_N=trial["z_sensor"],
            leverage_z_N=trial["seed_leverage"][:, 2],
            leverage_gate=trial["gate_seed_leverage"][:, 0],
        )
    with np.load(scores / "test_500g_pick_place_500g.npz") as trial:
        fields = {}
        for i in range(2):
            fields[f"gate_{i + 1}"] = trial[f"gate_adaptive_{i}"][:, 0]
            fields[f"open_{i + 1}_N"] = -trial[f"open_{i}"][:, 2]
            fields[f"estimate_{i + 1}_N"] = -trial[f"adaptive_{i}"][:, 2]
        save("pick_500g", time_s=np.arange(len(trial["truth"])) * DT, label_N=-trial["truth"][:, 2], **fields)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("rollouts", "forces", "scores", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    export(args.rollouts, args.forces, args.scores, args.output)
