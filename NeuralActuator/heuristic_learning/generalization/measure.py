"""Score one complete set of fits. Keep the deployment diagnostic distinct from rollout training."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from splits import CONTROLS, FOLDS, HERE, ROOT, SEEDS, hash_list, query, recipe, suite_of, training

# isort: split
from force_data import LOAD, PUSH, Trial, load_trial, primary_error
from protocol import configuration, digest, simulator
from selected import SELECTION

SPLITS = ("validation", "test")
RULES = ("fixed", "nested", "alternative")


def verify(weights: Path, fold: str, seed: int, mode: str) -> Path:
    import hashlib

    import yaml

    base = weights / fold if mode == "telemetry" else weights / f"{fold}_{seed}" / "final"
    file = base.with_suffix(".pkl")
    entry = json.loads(base.with_suffix(".json").read_text())
    if mode == "telemetry":
        expected = {"seed": 0, "steps": 3000, "script": digest(HERE / "telemetry.py")}
    elif mode == "simulation":
        cfg = yaml.safe_dump(recipe(fold, seed), sort_keys=False)
        expected = {
            "seed": seed,
            "steps": 10000,
            "script": digest(ROOT / "train_actuator_diffsim.py"),
            "log": digest(file.with_name("train.log")),
            "recipe": hashlib.sha256(cfg.encode()).hexdigest(),
        }
    else:
        raise ValueError(mode)
    expected.update(mode=mode, fold=fold, dataset=hash_list(training(fold)), sha256=digest(file))
    if entry != expected or entry["seed"] != seed:
        raise ValueError(f"Unexpected checkpoint, data, trainer or fold: {file}")
    return file


def network(file: Path, suite: str, trials: dict[str, Trial], paths: dict[str, str], simulate: bool) -> dict:
    import evaluate_actuator as ev
    import infer_actuator as infer
    import jax.numpy as jnp
    from telemetry import inputs

    cfg = configuration(suite)
    cfg["use_ema_params"] = simulate
    model, params, h, d, norm = ev.load_model(str(file), cfg)
    if (h, d) != (8, 36) or norm is None or not np.isfinite(np.array(norm)).all() or np.min(norm[1]) <= 0:
        raise ValueError("Missing history or normalization statistics")
    length = max(len(r.target) for r in trials.values())
    scan, _ = infer._build_force_only(model, cfg, norm, "omx")
    data = {}
    ans = {}
    for name, r in trials.items():
        path = ROOT / paths[name]
        x, y = inputs(path)
        np.testing.assert_allclose(y, r.target, rtol=0, atol=1e-6)
        raw = data[name] = ev.load_csv_data(str(path))
        # Compare vectorized training features against the public deployment builder.
        official = np.stack(
            [
                ev.build_features(
                    raw["goal_positions"][j],
                    raw["positions"][j],
                    raw["aperture"][j] * 1000,
                    raw["currents"][j],
                    raw["velocities"][j],
                    raw["volts"][j],
                    raw["temps"][j],
                    raw["goal_aperture"][j],
                )
                for j in range(len(y))
            ]
        ).astype(np.float32)
        np.testing.assert_array_equal(x, official)
        padded = np.pad(x, ((0, length - len(y)), (0, 0)))
        _, pred, _, _ = scan(params, jnp.zeros((h, d), dtype=jnp.float32), jnp.array(padded))
        ans["deployment" if simulate else "telemetry", name] = np.asarray(pred[: len(y)], float)
    if simulate:
        ev.clear_eval_cache()
        with tempfile.TemporaryDirectory() as dest:
            ev.evaluate_batch_mjx(
                model, params, list(data.items()), cfg, simulator(cfg), verbose=False, dump_dir=dest, norm_stats=norm
            )
            for name, raw in data.items():
                with np.load(Path(dest) / f"{name}_rollout.npz", allow_pickle=False) as roll:
                    np.testing.assert_array_equal(roll["gt_q"][:, :4], raw["positions"][1:, :4])
                    np.testing.assert_array_equal(roll["force_gt"], raw["forces"][:-1].astype(np.float32))
                    ans["rollout", name] = roll["force_pred"].astype(float)
    return ans


def metrics(suite: str, trial: Trial, pred: np.ndarray) -> dict:
    y = trial.target
    value = primary_error(suite, pred, y)
    live = np.linalg.norm(y, axis=1) > (2.0 if suite == PUSH else 0.0)
    if trial.active and not live.any():
        raise ValueError(trial.task)
    size = np.abs(np.linalg.norm(pred, axis=1) - np.linalg.norm(y, axis=1))
    return {
        "active": trial.active,
        "frames": len(y),
        "mae_N": value,
        "magnitude_N": size.mean(),
        "strong_N": primary_error(suite, pred[live], y[live]) if live.any() else None,
    }


def heuristics(rules: Path, fold: str, split: str) -> tuple[dict, dict]:
    path = rules / fold
    sel = json.loads((path / "choices.json").read_text())
    inner = pd.read_csv(path / "inner.csv")
    if (
        digest(path / "inner.csv") != sel["inner_sha256"]
        or sel["training"] != hash_list(training(fold))
        or sel["fold"] != fold
        or sel["fixed"] != SELECTION[suite_of(fold)]
        or sel["nested"] != inner.iloc[0].candidate
        or sel["alternative"] != ("trees" if suite_of(fold) == LOAD else "play1_1.5")
    ):
        raise ValueError(f"Wrong selection in {path}")
    with np.load(path / f"{split}.npz", allow_pickle=False) as packed:
        expected = {f"{method}__{name}" for name in query(fold, split) for method in RULES}
        if expected != set(packed.files) or len(expected) != len(packed.files):
            raise ValueError("Incomplete rule predictions")
        pred = {tuple(k.split("__", 1)): packed[k] for k in expected}
    return sel, pred


def collect(
    fold: str,
    split: str,
    trial: dict[str, Trial],
    archive: dict,
    rows: list[dict],
    reference: pd.DataFrame,
    prediction: dict,
    seed: int,
    sel: dict,
) -> None:
    suite = suite_of(fold)
    n = len(training(fold))
    for (method, task), values in sorted(prediction.items()):
        x = metrics(suite, trial[task], values)
        if method == "fixed" and x["active"]:
            np.testing.assert_allclose(x["mae_N"], reference.loc[(split, task), "omitted_N"], atol=1e-8, rtol=0)
        key = f"{method}_{seed}_{task}"
        if key in archive:
            raise ValueError(key)
        archive[key] = values
        rows.append(
            dict(
                fold=fold,
                suite=suite,
                split=split,
                fit_records=n,
                task=task,
                method=method,
                variant=sel.get(method, method),
                seed=seed,
                **x,
            )
        )


def score(rules: Path, weights: Path, dest: Path, mode: str, seeds: tuple[int, ...]) -> None:
    if seeds not in ((0,), SEEDS) or (mode == "telemetry" and seeds != (0,)):
        raise ValueError("Supply seed zero or the full three-seed set")
    folds = FOLDS + CONTROLS if mode == "telemetry" else FOLDS
    files = {(fold, s): verify(weights, fold, s, mode) for fold in folds for s in seeds}
    if len({digest(p) for p in files.values()}) != len(files):
        raise ValueError("Duplicate weights")
    reference = pd.read_csv(HERE.parent / "force_study/results/sensitivity.csv").set_index(["split", "task"])
    dest.mkdir(exist_ok=False, parents=True)
    rows = []
    for fold in folds:
        suite = suite_of(fold)
        for split in SPLITS:
            paths = query(fold, split)
            trial = {k: load_trial(k, ROOT / p) for k, p in paths.items()}
            archive = {}

            if fold in FOLDS:
                choice, stored = heuristics(rules, fold, split)
                collect(fold, split, trial, archive, rows, reference, stored, 718, choice)
            for s in seeds:
                collect(
                    fold,
                    split,
                    trial,
                    archive,
                    rows,
                    reference,
                    network(files[fold, s], suite, trial, paths, mode == "simulation"),
                    s,
                    {},
                )
            np.savez_compressed(dest / f"{fold}_{split}.npz", **archive)
    pd.DataFrame(rows).to_csv(dest / "trials.csv", index=False, float_format="%.12g")
    receipt = {
        "mode": mode,
        "seeds": seeds,
        "checkpoints": {
            file.stem if mode == "telemetry" else file.parent.name: json.loads(file.with_suffix(".json").read_text())
            for file in files.values()
        },
        "trials": digest(dest / "trials.csv"),
    }
    (dest / "receipts.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["telemetry", "simulation"])
    parser.add_argument("rules", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    score(args.rules, args.weights, args.destination, args.mode, SEEDS if args.all_seeds else (0,))
