"""Pair the two independently selected equations and cross them with fixed controls."""

from __future__ import annotations

import numpy as np

from design import apply, start
from residuals import FrameSeries

# isort: split
from revision import pickup_age
from score_programs import anchor


def laws(history: dict, fold: str, arm: str, run: int) -> tuple:
    def choice(part):
        h = history[f"{fold}_{arm}_{run}_{part}"]
        return h["rounds"][h["chosen"]]["program"]

    return choice("gate"), choice("vector")


def forces(m: FrameSeries, value: np.ndarray) -> np.ndarray:
    if m.push:
        return value
    return np.column_stack((np.zeros((len(value), 2)), -np.maximum(value, 0)))


def estimates(m: FrameSeries, programs: dict, alternatives: dict) -> tuple:
    """Only this function builds deployable rows. The support oracle is built separately."""
    v = m.values
    g0 = apply(start("gate"), m, "gate")
    f0 = apply(start("vector"), m, "vector")
    prior = v["L"] if m.push else np.where(v["G"] > 0, v["W"], v["P"])
    old_decision = (np.linalg.norm(v["F"], axis=1, keepdims=True) > 1.3) if m.push else v["G"]
    old_gain = v["K"] if m.push else v["G"]
    predictions = {}
    gates = {}

    def add(name, g, f):
        y = forces(m, f)
        if g.shape != (len(m.jac), 1) or y.shape != (len(m.jac), 3):
            raise ValueError(name)
        predictions[name] = g * y
        gates[name] = np.asarray(g, dtype=float)

    full = np.ones_like(g0)
    add("mechanical", old_gain, prior)
    add("anchor", old_decision, v["F"] if m.push else v["P"])
    np.testing.assert_allclose(predictions["anchor"], anchor(m), atol=1e-10, rtol=0)
    np.testing.assert_allclose(predictions["mechanical"], forces(m, v["W"]), atol=1e-10, rtol=0)
    add("starter", g0, f0)
    add("starter_open", full, f0)
    add("no_drift", v["support_no_drift"] > 0.5, f0)
    if not m.push:
        add("no_gripper", v["support_arm"] > 0.5, f0)
    if m.push:
        add("crossed", old_decision, prior)
    add("seed_prior", g0, prior)
    for k in ("posture", "speed", "equal", "inst", "long", "B", "C", "F") + (
        () if m.push else ("held", "short", "P", "D", "L")
    ):
        add("seed_" + k, g0, v[k])
    for k, y in alternatives.items():
        add("seed_" + k, g0, y)
        add("prior_" + k, old_gain, y)
    for (arm, run), code in programs.items():
        g = apply(code[0], m, "gate")
        f = apply(code[1], m, "vector")
        add(f"{arm}_{run}", g, f)
        if arm != "adaptive":
            continue
        for name, gate, vec in (
            ("gate_only", g, f0),
            ("vector_only", g0, f),
            ("open", full, f),
            ("gate_prior", g, prior),
            ("gain_vector", old_gain, f),
            ("old_decision", old_decision, f),
            ("gate_regression", g, v["F"] if m.push else v["P"]),
        ):
            add(f"{name}_{run}", gate, vec)
        for k, y in alternatives.items():
            add(f"adaptive_{k}_{run}", g, y)
    return predictions, gates


def oracle_controls(m: FrameSeries, y: np.ndarray, alternatives: dict, predictions: dict, gates: dict) -> None:
    """Diagnostic information only. Never send labels to the two estimator branches."""
    oracle = (np.linalg.norm(y, axis=1, keepdims=True) > (1.0 if m.push else 0.0)).astype(float)
    for run in (0, 1):
        name = f"oracle_{run}"
        predictions[name] = oracle * predictions[f"open_{run}"]
        gates[name] = oracle
    for name, vec in {
        "starter": predictions["starter_open"],
        **{k: forces(m, u) for k, u in alternatives.items()},
    }.items():
        predictions["oracle_" + name] = oracle * vec
        gates["oracle_" + name] = oracle


def metrics(y: np.ndarray, pred: np.ndarray, g: np.ndarray | None, push: bool) -> dict:
    if pred.shape != y.shape or not np.isfinite(pred).all():
        raise ValueError("Bad force")
    truth = np.linalg.norm(y, axis=1)
    size = np.linalg.norm(pred, axis=1)
    strong = truth > (2.0 if push else 0.0)
    err = np.abs(pred - y)
    e = err.mean(1) if push else err[:, 2]
    result = dict(
        active=bool(truth.any()),
        frames=len(y),
        mae_N=e.mean(),
        magnitude_N=np.abs(size - truth).mean(),
        above_1N=(size > 1).mean(),
        vertical_N=pred[:, 2].mean(),
        vertical_abs_N=np.abs(pred[:, 2]).mean(),
        true_N=truth.mean(),
        estimate_N=size.mean(),
        strong_frames=strong.sum(),
    )
    if g is not None:
        live = g[:, 0] > 0
        result["support"] = live.mean()
        if strong.any():
            result["strong_support"] = live[strong].mean()
    if strong.any():
        result["strong_N"] = e[strong].mean()
        result["strong_bias"] = (size - truth)[strong].mean()
        result["abs_strong_bias"] = abs(result["strong_bias"])
        if push:
            unit = y[strong] / truth[strong, None]
            along = (unit * pred[strong]).sum(1)
            result["along_bias"] = (along - truth[strong]).mean()
            result["across"] = np.linalg.norm(pred[strong] - unit * along[:, None], axis=1).mean()
        else:
            result["carry_N"] = size[strong].mean()
            result["carry_label_N"] = truth[strong].mean()
            result["off_contribution"] = e[~strong].sum() / len(y)
            result["on_contribution"] = e[strong].sum() / len(y)
            if g is not None:
                result["missing_N"] = truth[strong & ~live].sum() / strong.sum()
                result["open_deficit_N"] = (truth - size)[strong & live].sum() / strong.sum()
                np.testing.assert_allclose(
                    result["missing_N"] + result["open_deficit_N"], -result["strong_bias"], atol=1e-9
                )
            early = pickup_age(strong) < 0.5
            for side, mask in (("initial", early & strong), ("late", ~early & strong)):
                if mask.any():
                    result[side + "_N"] = e[mask].mean()
                    result[side + "_bias"] = (size - truth)[mask].mean()
                    if g is not None:
                        result[side + "_support"] = live[mask].mean()
    return result
