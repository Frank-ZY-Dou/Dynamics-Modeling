"""Reconcile a fitted reading with the moments implied by virtual work."""

from __future__ import annotations

import numpy as np
from channels import FrameSeries

# isort: split
from equations import mean_past

CHANNELS = ("raw", "diagonal", "joint", "static", "raw_short", "joint_short")


def observations(data: FrameSeries) -> tuple[np.ndarray, np.ndarray]:
    operator = -data.jac.transpose(0, 2, 1) if data.push else data.jac[:, 2, :, None]
    x = data.values
    return np.tile(operator, (1, 2, 1)), np.column_stack([x["I"] / 0.561 - x["H"], x["R"]])


def moment(examples: list[tuple[str, FrameSeries, np.ndarray]]) -> np.ndarray:
    """Pool errors from cross-fitted sensors only, equalizing recording contributions."""
    products = []
    for _, data, y in examples:
        mask = np.linalg.norm(y, axis=1) > (2.0 if data.push else 0.0)
        if not mask.any():
            if np.any(y):
                raise ValueError("Active recording with no eligible frames")
            continue
        target = y if data.push else -y[:, 2:]
        a, observed = observations(data)
        residual = observed - np.einsum("tij,tj->ti", a, target)
        e = np.column_stack([data.values["F"] - target, residual])[mask]
        products.append(e.T @ e / len(e))
    s = np.mean(products, axis=0)
    return 0.95 * s + 0.05 * np.diag(s.diagonal()) + 1e-8 * np.eye(len(s))


def correct(estimate: np.ndarray, observed: np.ndarray, a: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Update from the discrepancy between measured and implied joint reactions."""
    d = estimate.shape[1]
    at = a.transpose(0, 2, 1)
    cross = s[:d, d:] - s[:d, :d] @ at
    innovation = observed - (a @ estimate[:, :, None])[:, :, 0]
    vv = s[d:, d:] - s[d:, :d] @ at - a @ cross
    return estimate - (cross @ np.linalg.solve(vv, innovation[:, :, None]))[:, :, 0]


def carry(x: np.ndarray, live: np.ndarray, width: int = 96) -> np.ndarray:
    """Reset the constant-weight estimator on every detected release."""
    t = np.arange(len(x))
    start = np.maximum(t - width + 1, np.maximum.accumulate(np.where(live.ravel(), 0, t + 1)))
    count = t + 1 - start
    sums = np.cumsum(np.vstack([np.zeros_like(x[:1]), x]), axis=0)
    return (sums[1:] - sums[start]) / np.maximum(count[:, None], 1)


def estimates(data: FrameSeries, s: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    a, obs = observations(data)
    x = data.values
    raw = x["F"]
    ungated = {
        "raw": raw,
        "diagonal": correct(raw, obs, a, np.diag(s.diagonal())),
        "joint": correct(raw, obs, a, s),
        "static": x["B"],
    }
    live = mean_past(x["p"], 4) > 0.5
    out = {}
    for key, pred in ungated.items():
        short = mean_past(pred, 4 if data.push else 12)
        out[key] = (short if data.push else carry(pred, live)) * live
        if key in ("raw", "joint"):
            out[key + "_short"] = short * live
    if not data.push:
        out = {k: np.column_stack([np.zeros((len(v), 2)), -np.maximum(v, 0)]) for k, v in out.items()}
    return out, ungated
