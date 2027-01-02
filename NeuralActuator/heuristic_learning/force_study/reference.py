"""Reference predictions from both public inference paths. Never fit a reference model."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from force_data import ROOT, Trial

# isort: split
from protocol import checkpoint, configuration, task_paths


def deploy(weights: Path, suite: str, queries: dict[str, list[Trial]]) -> dict[tuple[str, str], np.ndarray]:
    """Run the release's force-only scan. Padding follows the last scored step."""
    sys.path.insert(0, str(ROOT))
    import evaluate_actuator as ev
    import infer_actuator as infer
    import jax.numpy as jnp

    cfg = configuration(suite)
    cfg["use_ema_params"] = False  # the payload file itself is the released EMA
    model, params, h, d, norm = ev.load_model(str(checkpoint(weights, suite)), cfg)
    scan, _ = infer._build_force_only(model, cfg, norm, "omx")
    length = max(len(r.target) for group in queries.values() for r in group)
    results = {}
    for split, trials in queries.items():
        paths = task_paths(cfg, split)
        for r in trials:
            data = ev.load_csv_data(str(paths[r.task]), float(cfg.get("current_lowpass_alpha", 0.0)))
            n = data["n_samples"] - 1
            np.testing.assert_allclose(data["forces"][:n], r.target, rtol=0, atol=1e-6)
            x = np.zeros((length, d), np.float32)
            for i in range(n):
                x[i] = ev.build_features(
                    data["goal_positions"][i],
                    data["positions"][i],
                    data["aperture"][i] * 1000.0,
                    data["currents"][i],
                    data["velocities"][i],
                    data["volts"][i],
                    data["temps"][i],
                    data["goal_aperture"][i],
                )
            _, pred, _, _ = scan(params, jnp.zeros((h, d), dtype=jnp.float32), jnp.array(x))
            results[split, r.task] = np.asarray(pred[:n], dtype=float)
    return results


def cached(archive: Path, split: str, suite: str, trial: Trial) -> dict[str, np.ndarray]:
    """Read rollouts retained by benchmark.py and checked by audit.py."""
    result = {}
    for method in ("released", "extended"):
        path = archive / f"{split}_{method}" / suite / f"{trial.task}_rollout.npz"
        with np.load(path, allow_pickle=False) as f:
            out = f["force"].astype(float)
        if out.shape != trial.target.shape or not np.isfinite(out).all():
            raise ValueError(f"Invalid archived force in {path}")
        result[method] = out
    return result
