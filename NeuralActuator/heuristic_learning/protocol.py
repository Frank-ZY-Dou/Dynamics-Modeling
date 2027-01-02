"""OpenManipulator-X splits and the full-trajectory NeuralActuator protocol."""

from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("released", "servo", "current", "calibrated", "extended", "delayed")
TASKS = {"no_load_no_gripper": 8, "no_load_with_gripper": 2, "force_sensor": 12, "weight_all": 9, "motor_condition": 4}
WEIGHTS = {
    "omx_force_sensor.pkl": "edceee654507303227c2247217bf643aa316103e0b8b32b6df45c32c603b3776",
    "omx_motor_condition.pkl": "1a4886b324fc51d0867dd5156599c03a373d6df03f02e2f089c285c64d67a291",
    "omx_no_load_no_gripper.pkl": "4c5426ea22c1d46c1aad12cd094e0614540934f2d6445940118519372e6c8848",
    "omx_no_load_with_gripper.pkl": "ad5a99e6373b1b341b649425134dde1f1dbb3e8d754a98054805842b021f2d62",
    "omx_weight_all_ema.pkl": "e77c3c0cd9df65038be0037719037a33e1715c37c5950a24bddb572f6db2c62b",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(directory: Path, suite: str) -> Path:
    filename = f"omx_{suite}{'_ema' if suite == 'weight_all' else ''}.pkl"
    path = directory / filename
    if digest(path) != WEIGHTS[filename]:
        raise ValueError(f"Expected the original release checkpoint: {filename}")
    return path


def configuration(suite: str) -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / f"{suite}.yaml").read_text())
    expected = TASKS[suite]
    tests = cfg["test_datasets"]
    if len(tests) != expected or len(set(tests.values())) != expected:
        raise ValueError(f"{suite}: incomplete or duplicated task list")
    directories = {Path(path).parents[1] for path in tests.values()}
    if len(directories) != expected or set(tests.values()) != {str(d / "test/001.csv") for d in directories}:
        raise ValueError("Expected one test file per task")
    for key, split, n in [("datasets", "train", 8), ("val_datasets", "validation", 1)]:
        paths = [str(d / split / f"{i:03d}.csv") for d in directories for i in range(1, n + 1)]
        if sorted(cfg[key]) != sorted(paths):
            raise ValueError(f"{suite}: unexpected {split} split")
    if (cfg["history_length"], cfg["data_dt"], cfg["sim_step_size"], cfg["use_residual_torque"]) != (
        8,
        0.017,
        4,
        False,
    ):
        raise ValueError("Expected the OMX direct-torque configuration")
    return cfg


def task_paths(cfg: dict, split: str) -> dict[str, Path]:
    if split not in {"validation", "test"}:
        raise ValueError(split)
    return {k: ROOT / Path(p).parents[1] / split / "001.csv" for k, p in cfg["test_datasets"].items()}


def simulator(cfg: dict) -> mujoco.MjModel:
    """Mirror evaluate_actuator.main, including its one-iteration Newton solver."""
    m = mujoco.MjModel.from_xml_path(str(ROOT / cfg["mjcf_path"]))
    m.opt.timestep = cfg["data_dt"] / cfg["sim_step_size"]
    m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m.opt.iterations = 1
    m.opt.ls_iterations = 0
    m.opt.tolerance = 0
    m.opt.ls_tolerance = 0
    m.opt.noslip_iterations = 0
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m


def classification(normal: np.ndarray, restricted: np.ndarray) -> dict:
    """The restricted class is positive. Half credit for tied score pairs."""
    if not np.isfinite(normal).all() or not np.all((normal >= 0) & (normal <= 1)):
        raise ValueError("Invalid J3 scores")
    if normal.shape != restricted.shape or normal.ndim != 1 or restricted.dtype != bool:
        raise ValueError("Expected one binary label per frame")
    pred = normal < 0.5
    tp = int((pred & restricted).sum())
    fp = int((pred & ~restricted).sum())
    fn = int((~pred & restricted).sum())
    tn = int((~pred & ~restricted).sum())
    n_pos, n_neg = tp + fn, fp + tn
    if not (n_pos and n_neg):
        raise ValueError("Both classes are required")
    auc = (rankdata(-normal)[restricted].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": (tp + tn) / len(pred),
        "precision": tp / max(1, tp + fp),
        "recall": tp / n_pos,
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "auc_roc": float(auc),
    }


def score(q: np.ndarray, force: np.ndarray, data: dict) -> dict:
    """Joint positions are judged one sample ahead. Forces are synchronous."""
    steps = data["n_samples"] - 1
    if steps <= 0 or q.shape != (steps, 5) or force.shape != (steps, 3):
        raise ValueError("Wrong number of predictions")
    joint = np.abs(np.rad2deg(q[:, :4].astype(float) - data["positions"][1:, :4]))
    grip = np.abs(q[:, 4].astype(float) - data["aperture"][1:]) * 1000
    df = np.abs(force.astype(float) - data["forces"][:-1])
    if not all(np.isfinite(a).all() for a in (joint, grip, df)):
        raise ValueError("Non-finite trajectory")
    return {
        "steps": steps,
        "joints_deg": joint.mean(0).tolist(),
        "grip_mm": float(grip.mean()),
        "force_N": float(df.mean()),
        "z_N": float(df[:, 2].mean()),
    }
