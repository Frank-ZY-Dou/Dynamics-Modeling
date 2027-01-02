"""Fixed physical controls, exact residual accounting and paired gate substitutions."""

from __future__ import annotations

import numpy as np

from expressions import fuse
from observations import FrameSeries
from revision import pickup_age

# isort: split
from equations import lag, mean_past
from intervals import bands, held_weight, identify, step, turning
from mechanics import observations
from observer import noise_floor, trace
from origin import pressure, virtual, weight
from score_programs import anchor


def vertical(w: np.ndarray) -> np.ndarray:
    return np.column_stack((np.zeros((len(w), 2)), -np.maximum(w, 0)))


def fit_response(fit: list, law) -> np.ndarray:
    """Forward response conditioned on torque direction, with a centered quadratic prior."""
    data = []
    for _, m, y in fit:
        a, lo, hi, sliding = bands(m, law)
        v, _ = turning(m.values["Q"])
        data.append((a[:, :, 0] * (-y[:, 2:]), (lo + hi) / 2, sliding * np.sign(v)))
    x, z, d = [np.vstack(cols) for cols in zip(*data, strict=True)]
    params = np.zeros((2, 4, 2))
    for i in range(4):
        for k, sign in enumerate((-1, 1)):
            keep = d[:, i] == sign
            w = law.widths[1, i]
            design = np.column_stack((np.ones(keep.sum()), x[keep, i]))
            g = design.T @ design / w**2 + np.diag([1 / 0.06**2, 1 / 0.3**2])
            b = design.T @ z[keep, i] / w**2 + np.array([0, 1 / 0.3**2])
            c = np.clip(np.linalg.solve(g, b)[1], 0.25, 4)
            params[k, i] = [(b[0] - g[0, 1] * c) / g[0, 0], c]
    return params


def support(v: dict, n: np.ndarray, j: np.ndarray, reset: bool) -> np.ndarray:
    """Keep a suffix of the grasp on which support is more likely than an empty hand."""
    num = den = odds = 0.0
    out = np.zeros(len(n))
    for t, (on, p) in enumerate(zip(v["G"].ravel(), v["P"].ravel(), strict=True)):
        if not on:
            num = den = odds = 0.0
            continue
        odds = 0.995 * odds + p * (n[t] - 0.5 * p * j[t])
        num = 0.995 * num + n[t]
        den = 0.995 * den + j[t]
        if reset and odds < 0:
            num = den = odds = 0.0
        out[t] = (p + num) / (1 + den)
    return vertical(out)


def load_controls(fit: list, law):
    simple = identify(fit, reduced=True)
    coeff = fit_response(fit, law)

    def estimates(m: FrameSeries) -> dict:
        v = m.values
        live = v["G"][:, 0] > 0.5
        out = {
            "anchor": anchor(m),
            "mechanical": vertical(v["W"]),
            "no_history": held_weight(m, law, memory=False),
            "no_starter": vertical(weight(m, law, drop_prior=True)["W"]),
            "equal_scale": vertical(weight(m, law, equal=True)["W"]),
            "single_gain": vertical(weight(m, simple)["W"]),
            "delay_evidence": vertical(
                fuse(v["P"], v["L"], v["E"] * (pickup_age(live)[:, None] >= 0.5), v["G"], 0.995)
            ),
        }
        n = v["N"].sum(1)
        j = v["J"].sum(1)
        out["support_reset"] = support(v, n, j, True)
        np.testing.assert_allclose(support(v, n, j, False), out["mechanical"], atol=1e-9, rtol=0)
        for i in (1, 2, 3):
            keep = np.arange(4) != i
            out[f"omit_j{i + 1}"] = support(v, v["N"][:, keep].sum(1), v["J"][:, keep].sum(1), False)
        a, lo, hi, move = bands(m, law)
        vel, _ = turning(v["Q"])
        pars = coeff[(vel > 0).astype(int), np.arange(4)]
        h = a[:, :, 0] * pars[:, :, 1]
        inv = move / law.widths[1] ** 2
        nn = (inv * h * (v["Y"] - pars[:, :, 0])).sum(1)
        jj = (inv * h * h).sum(1)
        out["forward"] = support(v, nn, jj, False)
        out["forward_reset"] = support(v, nn, jj, True)
        x = v["W"]
        for i in range(4):
            adj, _ = step(x, a[:, i], lo[:, i], hi[:, i])
            x = np.where((live & ~move[:, i])[:, None], adj, x)
        out["static_bounds"] = vertical(x)
        return out

    return estimates


TERMS = ["closed", "starter", "history_change", "j1", "j2", "j3", "j4", "positivity"]


def deficit(m: FrameSeries, w: np.ndarray) -> np.ndarray:
    """Signed true minus mechanical estimate. Labels are used only in this identity."""
    v = m.values
    terms = np.zeros((len(w), len(TERMS)))
    z = np.zeros(4)
    s = d = b = 0.0
    for t, (on, p) in enumerate(zip(v["G"].ravel(), v["P"].ravel(), strict=True)):
        if not on:
            terms[t, 0] = w[t]
            z[:] = 0
            s = d = b = 0.0
            continue
        z = 0.995 * z + v["J"][t] * w[t] - v["N"][t]
        e = v["E"][t, 0]
        s = 0.995 * s + v["N"][t].sum()
        d = 0.995 * d + e
        b = 0.995 * b + e * w[t]
        terms[t, 1] = (w[t] - p) / (1 + d)
        terms[t, 2] = (d * w[t] - b) / (1 + d)
        terms[t, 3:7] = z / (1 + d)
        terms[t, 7] = min((p + s) / (1 + d), 0.0)
    np.testing.assert_allclose(terms.sum(1), w - v["W"][:, 0], atol=1e-9, rtol=0)
    return terms


def log_ratio(m: FrameSeries, force: np.ndarray, precision: np.ndarray) -> np.ndarray:
    a, z = observations(m)
    # First four frames have no prediction from a disjoint earlier window.
    prev = lag(force, 4).copy()
    prev[:4] = 0
    mu = np.einsum("tij,tj->ti", a, prev)
    return mean_past(np.sum(precision * mu * (z - 0.5 * mu), axis=1, keepdims=True), 4)


def replay_cutoff(rows: list, fit: list, precision: np.ndarray) -> float:
    ms = [trace(r.telemetry) for r in rows]
    scores = []
    for bit in (0, 1):
        use = [i for i, r in enumerate(rows) if not r.active and r.repeat % 2 != bit]
        bias = noise_floor([rows[i] for i in use], [ms[i] for i in use])
        for r, st, (k, m, _) in zip(rows, ms, fit, strict=True):
            if k != r.key:
                raise ValueError("Order mismatch")
            if not r.active and r.repeat % 2 == bit:
                other = FrameSeries(m.jac, m.values | {"R": (st.amps - bias(st.bias)) / 0.561}, True)
                force = mean_past(virtual(other, precision)[0], 4)
                scores.append(log_ratio(other, force, precision))
    return float(np.quantile(np.vstack(scores), 0.95))


def push_controls(rows: list, fit: list, law):
    uniform = pressure(fit, uniform=True)
    cutoff = replay_cutoff(rows, fit, law.precision)

    def estimates(m: FrameSeries) -> dict:
        v = m.values
        f, force, k = v["F"], v["L"], v["K"]
        gate = np.linalg.norm(f, axis=1, keepdims=True) > 1.3
        tail = v["U"] > 0.99
        return {
            "anchor": anchor(m),
            "mechanical": force * k,
            "old_vector_new_gain": f * k,
            "new_vector_old_gain": force * gate,
            "new_vector_new_norm": force * (np.linalg.norm(force, axis=1, keepdims=True) > 1.3),
            "old_vector_only": f,
            "new_vector_only": force,
            "uniform": uniform.apply(m)["W"],
            "null_only": force * tail,
            "null_and_gain": force * k * tail,
            "predictive_gate": force * k * (log_ratio(m, force, law.precision) > cutoff),
            "classifier_gate": force * k * (v["p"] > 0.5),
        }

    return estimates


def attribute(row: dict) -> dict:
    a, b, c, d = [row[k] for k in ("anchor", "new_vector_old_gain", "old_vector_new_gain", "mechanical")]
    vector = 0.5 * ((b - a) + (d - c))
    gain = 0.5 * ((c - a) + (d - b))
    if abs(d - a - vector - gain) > 1e-10:
        raise ArithmeticError
    return {"delta": d - a, "vector": vector, "gain": gain, "interaction": d - b - c + a}
