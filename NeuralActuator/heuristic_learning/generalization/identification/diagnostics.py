"""Post-lock accounting. No new candidate or score on raw evaluation recordings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from observations import FOLDS, guard, retained

# isort: split
from equations import gravity_coefficients, mean_past, tool_jacobian
from force_data import PUSH
from observer import noise_floor, trace
from protocol import configuration, simulator


def scales(fold: str) -> np.ndarray:
    """Recover only the diagonal nuisance precision from the training replays."""
    rows = [r for r in retained(fold) if not r.active]
    ms = [trace(r.telemetry) for r in rows]
    bias = noise_floor(rows, ms)
    gravity = gravity_coefficients(simulator(configuration(PUSH)))
    second = []
    for m in ms:
        a = np.cumsum(m.q[:, 1:], 1)
        h = np.column_stack([np.sin(a), np.cos(a)]) @ gravity
        obs = np.column_stack([m.amps / 0.561 - h, (m.amps - bias(m.bias)) / 0.561])
        second.append((obs**2).mean(0))
    return 1 / np.maximum(np.mean(second, 0), 0.03**2)


def pressure_parts(z, precision: np.ndarray) -> np.ndarray:
    a = np.tile(-tool_jacobian(z["feature_Q"]).transpose(0, 2, 1), (1, 2, 1))
    left = a.transpose(0, 2, 1) * precision
    observe = np.column_stack([z["feature_I"] / 0.561 - z["feature_H"], z["feature_R"]])
    inv = np.linalg.solve(left @ a + 0.05**2 * precision.mean() * 2 * np.eye(3), left)
    parts = inv[:, 2] * observe
    np.testing.assert_allclose(parts.sum(1), z["feature_D"][:, 2], atol=1e-9, rtol=0)
    fixed_gain = mean_past(parts, 4) * z["feature_K"]
    np.testing.assert_allclose(fixed_gain.sum(1), z["mechanical"][:, 2], atol=1e-9, rtol=0)
    return fixed_gain


def describe(predictions: Path, dest: Path) -> None:
    guard()
    prec = {k: scales(k) for k in FOLDS[:3]}
    replay, states, joints = [], [], []
    for file in sorted(predictions.glob("*.npz")):
        split, fold, task = file.stem.split("_", 2)
        key = dict(split=split, fold=fold, task=task)
        with np.load(file, allow_pickle=False) as z:
            live = -z["truth"][:, 2] > 0
            w = -z["mechanical"][:, 2]
            if fold in prec:
                parts = pressure_parts(z, prec[fold])
                means = z["mechanical"].mean(0)
                row = dict(
                    **key,
                    frames=len(w),
                    x_N=means[0],
                    y_N=means[1],
                    z_N=means[2],
                    median_gain=np.median(z["feature_K"]),
                    median_evidence=np.median(z["feature_E"]),
                    vertical_mae_N=np.abs(w).mean(),
                    total_mae_N=np.abs(z["mechanical"]).mean(),
                    frac_report=np.mean(z["feature_K"] > 0),
                )
                row.update(
                    {
                        f"{s}_j{j + 1}": parts[:, i * 4 + j].mean()
                        for i, s in enumerate(("gravity", "residual"))
                        for j in range(4)
                    }
                )
                replay.append(row)
            elif live.any():
                g = z["feature_G"].ravel() > 0.5
                k = z["feature_K"].ravel()
                info = z["feature_E"].ravel()
                y = -z["truth"][:, 2]
                for name, flag in (("gate_off", ~g), ("starter_only", g & (k == 0)), ("accumulated", g & (k > 0))):
                    ids = live & flag
                    states.append(
                        dict(
                            **key,
                            state=name,
                            frames=ids.sum(),
                            live=live.sum(),
                            read_N=w[ids].mean() if ids.any() else None,
                            deficit_N=(y - w)[ids].sum() / live.sum(),
                            current_information=int((ids & (info > 0)).sum()),
                        )
                    )
                j = z["feature_J"]
                n = z["feature_N"]
                v = z["feature_V"]
                for ix in (1, 2, 3):
                    mask = live & (j[:, ix] > 0)
                    for sign in (1, -1):
                        use = mask & (sign * v[:, ix] > 0)
                        if not use.any():
                            continue
                        joints.append(
                            dict(
                                **key,
                                joint=ix + 1,
                                speed_sign=sign,
                                frames=use.sum(),
                                target_N=y[use].mean(),
                                direct_N=n[use, ix].sum() / j[use, ix].sum(),
                                info=j[use, ix].sum(),
                            )
                        )
    if len(replay) != 24 or len(states) != 42:
        raise ValueError("Incomplete diagnostic")
    for name, values in [("projection", replay), ("states", states), ("joint_moments", joints)]:
        with (dest / (name + ".csv")).open("x") as stream:
            pd.DataFrame(values).to_csv(stream, index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    describe(args.predictions, args.dest)
