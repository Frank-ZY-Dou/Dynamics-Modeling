"""Generate training configurations and audit recording identity on the public OMX splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "force_study"), str(HERE.parent), str(ROOT)]
from force_data import LOAD, PUSH, Trial, load_trial  # noqa: E402
from protocol import configuration, digest  # noqa: E402

FOLDS = ("x", "y", "z", "200g", "300g", "400g", "500g")
CONTROLS = ("all_push", "all_load")
SEEDS = (0, 1, 2)


def suite_of(fold: str) -> str:
    if fold not in FOLDS + CONTROLS:
        raise ValueError(fold)
    return PUSH if fold in FOLDS[:3] + CONTROLS[:1] else LOAD


def group(task: str) -> str:
    return task.split("_")[1] if task.startswith("force_") else task.rsplit("_", 1)[-1]


def training(fold: str) -> dict[str, str]:
    cfg = configuration(suite_of(fold))
    keys = {Path(p).parents[1]: k for k, p in cfg["test_datasets"].items()}
    paths = {p: keys[Path(p).parents[1]] for p in cfg["datasets"]}
    kept = {p: k for p, k in paths.items() if group(k) != fold}
    n = {"all_push": 96, "all_load": 72}.get(fold, 56 if fold in FOLDS[3:6] else 64)
    if len(kept) != n or len(set(kept.values())) * 8 != n:
        raise ValueError("Unexpected fold size")
    for path, k in paths.items():
        if (fold in Path(path).parts[-3].split("_")) != (group(k) == fold):
            raise ValueError(path)
        if Path(path).parent.name != "train" or not 1 <= int(Path(path).stem) <= 8:
            raise ValueError("Unexpected recording")
    return kept


def query(fold: str, split: str) -> dict[str, str]:
    if split not in ("test", "validation"):
        raise ValueError(split)
    suite = suite_of(fold)
    tasks = configuration(suite)["test_datasets"]
    return {
        k: p.replace("/test/", f"/{split}/")
        for k, p in tasks.items()
        if fold in CONTROLS or group(k) == fold or (suite == LOAD and k.endswith("_no_force"))
    }


def retained(fold: str) -> list[Trial]:
    rows = [load_trial(k, ROOT / p) for p, k in training(fold).items()]
    if any(group(r.task) == fold for r in rows):
        raise ValueError("Omitted label in retained data")
    if suite_of(fold) == LOAD:
        seen = {round(abs(float(r.target[:, 2].min())) / 0.0098) for r in rows}
        expected = {0, 200, 300, 400, 500}
        if fold not in CONTROLS:
            expected.remove(int(fold[:-1]))
        if seen != expected:
            raise ValueError(f"Incorrect label support {seen}")
    return rows


def recipe(fold: str, seed: int) -> dict:
    if seed not in SEEDS or fold not in FOLDS:
        raise ValueError((fold, seed))
    cfg = configuration(suite_of(fold))
    if any(cfg.get(k) for k in ("resume_from", "pretrained_path", "pretrained_model")):
        raise ValueError("Fit must start from scratch")
    cfg.update(
        datasets=list(training(fold)),
        val_datasets=[
            p for p in cfg["val_datasets"] if Path(p).parents[1] in {Path(t).parents[1] for t in training(fold)}
        ],
        test_datasets={},
        train_eval_datasets={},
        eval_interval=0,
        epochs=10000,
        lr_decay_epochs=10000,
        seed=seed,
        log_dir=f"outputs/omit_{fold}_{seed}",
    )
    if len(cfg["val_datasets"]) * 8 != len(cfg["datasets"]):
        raise ValueError("Unexpected validation split")
    return cfg


def hash_list(paths: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps([(p, digest(ROOT / p)) for p in paths]).encode()).hexdigest()


def prepare(where: Path) -> None:
    where.mkdir(exist_ok=False, parents=True)
    full = {}
    for fold in FOLDS:
        train = training(fold)
        full[fold] = {
            "training": train,
            "fit_digest": hash_list(train),
            "test": query(fold, "test"),
            "validation": query(fold, "validation"),
        }
        samples = sum(len(r.target) for r in retained(fold))
        for seed in SEEDS:
            cfg = recipe(fold, seed)
            if cfg["datasets"] != list(train):
                raise ValueError(fold)
            (where / f"{fold}_{seed}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        print(fold, len(train), samples, full[fold]["fit_digest"][:16])
    for suite in [PUSH, LOAD]:
        cfg = configuration(suite)
        rows = [r for f, r in full.items() if suite_of(f) == suite]
        n = len(rows)
        for path in cfg["datasets"]:
            expected = n if "no_force" in path else n - 1
            if sum(path in r["training"] for r in rows) != expected:
                raise ValueError(path)
    (where / "manifest.json").write_text(json.dumps(full, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
