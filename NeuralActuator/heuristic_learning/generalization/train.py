"""Train one group-deletion fold with the public simulation loss, never the diagnostic loss."""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import yaml
from splits import FOLDS, ROOT, SEEDS, hash_list, recipe, training

# isort: split
from protocol import digest

TRAINER = ROOT / "train_actuator_diffsim.py"


def fit(fold: str, seed: int, configs: Path, destination: Path) -> None:
    src = (configs / f"{fold}_{seed}.yaml").resolve()
    if yaml.safe_load(src.read_text()) != recipe(fold, seed):
        raise ValueError("Configuration does not match the prespecified split and budget")
    run = (destination / f"{fold}_{seed}").resolve()
    run.mkdir(exist_ok=False, parents=True)
    out = run / "final.pkl"
    path = run / "train.log"
    args = [
        sys.executable,
        "-u",
        str(TRAINER),
        "--train_config",
        str(src),
        "--epochs",
        "10000",
        "--seed",
        str(seed),
        "--model_out",
        str(out),
        "--log_dir",
        str(run / "events"),
    ]
    meta = {
        "fold": fold,
        "seed": seed,
        "mode": "simulation",
        "dataset": hash_list(training(fold)),
        "recipe": digest(src),
        "script": digest(TRAINER),
    }
    (run / "start.json").write_text(json.dumps(meta, indent=2) + "\n")
    with path.open("x") as stream:
        subprocess.run(args, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT, check=True)
    # Only reopen the checkpoint written by the command above.
    with out.open("rb") as stream:
        payload = pickle.load(stream)
    if not {"ema_params", "feature_mean", "feature_std"}.issubset(payload):
        raise ValueError("No normalized final EMA")
    if (
        digest(src) != meta["recipe"]
        or hash_list(training(fold)) != meta["dataset"]
        or digest(TRAINER) != meta["script"]
    ):
        raise ValueError("Files changed during training")
    meta.update(steps=10000, sha256=digest(out), log=digest(path))
    with (run / "final.json").open("x") as receipt:
        json.dump(meta, receipt, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("fold", choices=FOLDS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    opt = parser.parse_args()
    fit(opt.fold, opt.seed, opt.configs, opt.destination)
