"""Public OMX trajectories, grouped by acquisition repeat for cross-validation."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equations import Signals  # noqa: E402
from protocol import ROOT, configuration, task_paths  # noqa: E402

PUSH = "force_sensor"
LOAD = "weight_all"
SUITES = (PUSH, LOAD)


@dataclass(frozen=True)
class Trial:
    task: str
    repeat: int
    telemetry: Signals
    target: np.ndarray

    @property
    def active(self) -> bool:
        return bool(np.any(self.target))

    @property
    def key(self) -> str:
        return f"{self.task}/{self.repeat:03d}"

    @property
    def group(self) -> str:
        if self.task.startswith("force_"):
            return self.task.split("_")[1]
        return self.task.split("_")[-1]


def load_trial(task: str, path: Path) -> Trial:
    inputs = [f"goal_pos{i}" for i in range(1, 5)] + ["goal_aperture"]
    currents = [f"current{i}" for i in range(1, 6)]
    labels = ["force_x", "force_y", "force_z"]
    df = pd.read_csv(path, usecols=inputs + currents + labels).iloc[:-1]
    if not len(df) or not np.isfinite(df.to_numpy()).all():
        raise ValueError("Invalid frame")
    truth = df[labels].replace(-999, 0).to_numpy(float, copy=True)
    signals = Signals(df[inputs].to_numpy(float, copy=True), df[currents].to_numpy(float, copy=True))
    return Trial(task, int(path.stem), signals, truth)


def records(suite: str, split: str = "train") -> list[Trial]:
    cfg = configuration(suite)
    if cfg.get("current_lowpass_alpha", 0):
        raise ValueError("Expected unfiltered currents")
    if split != "train":
        tasks = task_paths(cfg, split)
        files = list(tasks.items())
    else:
        keys = {p.parents[1]: k for k, p in task_paths(cfg, "validation").items()}
        files = [(keys[(ROOT / p).parents[1]], ROOT / p) for p in cfg["datasets"]]
    trials = [load_trial(key, p) for key, p in files]
    n = 8 if split == "train" else 1
    if len({r.key for r in trials}) != len(trials) or sum(r.active for r in trials) != n * (6 if suite == PUSH else 7):
        raise ValueError("Missing or duplicate recordings")
    if suite == LOAD and any(np.any(r.target[:, :2]) for r in trials):
        raise ValueError("Expected only vertical forces")
    if suite == PUSH:
        by_key = {(r.task, r.repeat): r for r in trials}
        for r in trials:
            if not r.active:
                push = by_key[r.task.removesuffix("_ref"), r.repeat]
                if not np.array_equal(r.telemetry.command[:, :4], push.telemetry.command[:, :4]):
                    raise ValueError("Unmatched arm commands")
    return trials


def folds(rows: list[Trial]) -> list[tuple[list[Trial], list[Trial]]]:
    result = []
    for fold in range(4):
        fit = [r for r in rows if (r.repeat - 1) % 4 != fold]
        query = [r for r in rows if (r.repeat - 1) % 4 == fold]
        arm = {r.telemetry.command[:, :4].tobytes() for r in fit}
        if any(r.telemetry.command[:, :4].tobytes() in arm for r in query):
            raise ValueError("Duplicate arm command across folds")
        result.append((fit, query))
    return result


def primary_error(suite: str, a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError("Expected a finite, synchronous force at every step")
    delta = np.abs(a - b)
    return float(delta.mean() if suite == PUSH else delta[:, 2].mean())
