"""Evaluate one method on all four OMX tables. Run from the NeuralActuator directory."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import jax
import numpy as np
from protocol import METHODS, ROOT, TASKS, checkpoint, classification, configuration, score, simulator, task_paths

sys.path.insert(0, str(ROOT))
import evaluate_actuator as official  # noqa: E402


def compare_suite(suite: str, method: str, split: str, weights: Path | None, raw: Path) -> dict:
    cfg = configuration(suite)
    paths = task_paths(cfg, split)
    world = simulator(cfg)

    def load(path: Path) -> dict:
        return official.load_csv_data(str(path), float(cfg.get("current_lowpass_alpha", 0.0)))

    official.clear_eval_cache()
    tasks = {name: load(path) for name, path in paths.items()}
    for path in paths.values():
        with path.open() as stream:
            columns = set(stream.readline().strip().split(","))
        required = {
            f"{prefix}{j}" for prefix in ("pos", "goal_pos", "current", "temp", "volts", "vel") for j in range(1, 6)
        }
        required.update(("aperture", "goal_aperture", "force_x", "force_y", "force_z"))
        if not required.issubset(columns):
            raise ValueError(f"Missing columns in {path.name}: {sorted(required - columns)}")
    neural = method == "released"
    readouts = {}
    if neural:
        model, params, _, _, stats = official.load_model(str(checkpoint(weights, suite)), cfg)
        inputs = list(tasks.items())
    else:
        from equations import Policy, Signals, lag

        training = [(Path(path).parent.parent.name, load(ROOT / path)) for path in cfg["datasets"]]
        policy = Policy.fit(suite, "calibrated" if method == "delayed" else method, training, world)
        inputs = []
        for name, data in tasks.items():
            signals = Signals.from_record(data)
            if method == "delayed":
                signals = Signals(signals.command, lag(signals.current))
            guide, force, normal = policy.predict(signals)
            readouts[name] = force, normal
            # Only the reference sent to the feedback controller changes.
            commands = data["goal_positions"].copy()
            commands[:, :4] = guide[:, :4]
            inputs.append((name, dict(data, goal_positions=commands, goal_aperture=guide[:, 4])))
        model, params, stats = policy.controller, {}, None

    # The original simulator logs placeholder sensor heads for a pure torque controller.
    # Its joint scores still provide an independent check on our reducer.
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = official.evaluate_batch_mjx(
            model, params, inputs, cfg, world, verbose=False, dump_dir=str(raw), norm_stats=stats
        )
    if {k for k in metrics if not k.startswith("CLASSIFICATION")} != set(tasks):
        raise ValueError("Unexpected simulator output")
    rows = {}
    scores = []
    targets = []
    for name, record in tasks.items():
        path = raw / f"{name}_rollout.npz"
        with np.load(path) as dump:
            q = dump["sim_q"]
            if not np.array_equal(dump["gt_q"][:, :4], record["positions"][1:, :4]):
                raise ValueError("Misaligned trajectory")
            if not np.array_equal(dump["force_gt"], record["forces"][:-1].astype(np.float32)):
                raise ValueError("Misaligned force")
            if neural:
                f = dump["force_pred"]
                normal = dump["cond"][:, 2]
            else:
                f, normal = readouts[name]
        if normal.shape != (len(q),) or not np.isfinite(normal).all():
            raise ValueError("Invalid condition output")
        row = score(q, f, record)
        ref = metrics[name]
        np.testing.assert_allclose(row["joints_deg"] + [row["grip_mm"]], [ref[f"J{i}"] for i in range(1, 6)], atol=1e-6)
        if neural and suite in ("force_sensor", "weight_all"):
            np.testing.assert_allclose(row["force_N"], ref["Force"], atol=2e-6)
        scores.append(normal)
        targets.append(np.full(len(q), "degrade" in name))
        if suite not in ("force_sensor", "weight_all"):
            del row["force_N"], row["z_N"]
        rows[name] = row
        np.savez(path, sim_q=q, force=f, normal=normal)
    out = {"tasks": rows}
    if suite == "motor_condition":
        out["J3"] = classification(np.concatenate(scores), np.concatenate(targets))
        if neural:
            for key in ("tp", "tn", "fp", "fn"):
                if out["J3"][key] != metrics["CLASSIFICATION_J3"][key]:
                    raise ValueError("Classification mismatch")
            out["original_auc"] = metrics["CLASSIFICATION_J3"]["auc_roc"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--weights", type=Path, help="Directory with the five original OMX checkpoints")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--keep-rollouts", action="store_true")
    args = parser.parse_args()
    if args.method == "released" and args.weights is None:
        parser.error("Provide --weights for the released network")
    if args.method == "released":
        for suite in TASKS:
            checkpoint(args.weights, suite)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}_{args.method}"
    output = args.out / f"{tag}.json"
    if output.exists():
        parser.error(f"{output} already exists")
    print(f"{tag} ({jax.default_backend()})", flush=True)
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        dest = args.out / tag if args.keep_rollouts else Path(tmp)
        for name in TASKS:
            print(name, flush=True)
            results[name] = compare_suite(name, args.method, args.split, args.weights, dest / name)
    payload = {"method": args.method, "split": args.split, "suites": results}
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
