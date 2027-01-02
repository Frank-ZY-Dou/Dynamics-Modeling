"""Exact frozen-gain accounts and response controls. All fits use retained training trials."""

from __future__ import annotations

import numpy as np

from residuals import FrameSeries, mean_past, pool_force

# isort: split
from observer import noise_floor, residual_speed, trace


def load_basis(m: FrameSeries) -> np.ndarray:
    return np.column_stack([np.ones(len(m.jac)), np.cos(m.values["Q"][:, 1:].sum(1))])


def load_response(fit: list, model) -> np.ndarray:
    gram = np.zeros((2, 2))
    rhs = np.zeros(2)
    n = 0
    for _, m, y in fit:
        w = -y[:, 2]
        keep = w > 0
        if not keep.any():
            continue
        x = pool_force(m, model.torque(m), model.sigma, 12)[:, 0]
        a = load_basis(m)[keep] * w[keep, None]
        gram += a.T @ a / len(a)
        rhs += a.T @ (x - w)[keep] / len(a)
        n += 1
    g = gram + 0.25 * n * np.eye(2)
    return np.array([[rhs[0] / g[0, 0], 0], np.linalg.solve(g, rhs)])


def load_vectors(m: FrameSeries, beta: np.ndarray) -> dict:
    gain = np.maximum(0.5, 1 + load_basis(m) @ beta.T)
    out = np.maximum(m.values["T"] / gain, 0)
    return dict(scalar=out[:, :1], pose=out[:, 1:], pose_avg=mean_past(out[:, 1:], 59))


def bias_features(v: dict) -> np.ndarray:
    q = v["Q"]
    a = np.cumsum(q[:, 1:], axis=1)
    vr = residual_speed(q + np.deg2rad(v["I"] * 1000 / 185), 4)
    return np.column_stack(
        [
            np.sin(a),
            np.cos(a),
            v["V"],
            vr,
            np.tanh(v["V"] / 0.05),
            np.tanh(vr / 0.05),
            np.tanh(residual_speed(q, 16) / 0.05),
            np.tanh(residual_speed(q, 48) / 0.05),
        ]
    )


def inverse(m: FrameSeries, prec: np.ndarray, factor: np.ndarray, gravity: float = 1.0) -> tuple:
    """Return maps multiplying the two references. Both use the same physical sensor."""
    a = -m.jac.transpose(0, 2, 1)
    wa = prec[:4] * gravity
    wb = prec[4:] * factor
    w = wa + wb
    mat = a.transpose(0, 2, 1)
    gram = mat @ (w[:, :, None] * a)
    gain = np.linalg.solve(gram + 0.05**2 * w.sum(1)[:, None, None] / 4 * np.eye(3), mat)
    return gain * wa, gain * wb[:, None, :]


def summed(force: np.ndarray) -> np.ndarray:
    return mean_past(force.sum(2), 4)


def fit_reference(train: list, fit: list, law):
    motions = [trace(r.telemetry) for r in train]
    bias = noise_floor(train, motions)
    x = np.vstack([m.bias for r, m in zip(train, motions, strict=True) if not r.active])
    g = np.vstack([m.values["H"] for _, m, y in fit if not y.any()])
    mu = x.mean(0)
    std = x.std(0).clip(1e-6)
    z = (x - mu) / std
    pre = np.linalg.inv(z.T @ z / len(z) + 0.01 * np.eye(z.shape[1]))

    def leverage(a):
        return ((a @ pre) * a).sum(1)

    h95 = np.quantile(leverage(z), 0.95)
    base = g.mean(0) - bias(mu) / 0.561

    def analyse(m: FrameSeries) -> tuple:
        v = m.values
        gain = v["K"]
        x = bias_features(v)
        np.testing.assert_allclose((v["I"] - bias(x)) / 0.561, v["R"], rtol=0, atol=1e-8)
        high = leverage((x - mu) / std) / h95
        one = np.ones_like(high[:, None])
        a, b = inverse(m, law.precision, one)
        ga, gb = inverse(m, law.precision, one * 0)
        ea, eb = inverse(m, law.precision, one, 0)
        ha, hb = inverse(m, law.precision, 1 / (1 + high[:, None]))

        def mix(i, j):
            return summed(i * v["raw"][:, None, :] + j * v["R"][:, None, :])

        f = mix(a, b)
        np.testing.assert_allclose(f, v["L"], atol=1e-8, rtol=0)
        controls = dict(gravity=mix(ga, gb), empty_fit=mix(ea, eb), leverage=mix(ha, hb))
        parts = {"base": base, "gravity": v["H"] - g.mean(0)}
        for key, i, j in (
            ("pose", 0, 6),
            ("velocity", 6, 10),
            ("command_speed", 10, 14),
            ("drag", 14, 18),
            ("command_drag", 18, 22),
            ("lag16", 22, 26),
            ("lag48", 26, 30),
        ):
            parts[key] = -((x - mu)[:, i:j] @ bias.coeff[i:j]) / 0.561
        np.testing.assert_allclose(sum(parts.values()), -v["diff"], rtol=0, atol=1e-8)

        def vertical(y):
            return mean_past(y, 4) * gain

        source = {k: vertical(b[:, 2] * u) for k, u in parts.items()}
        source["sensor"] = vertical((a[:, 2] + b[:, 2]) * v["raw"])
        by_joint = sum(source.values())
        np.testing.assert_allclose(by_joint.sum(1), v["W"][:, 2], atol=1e-8, rtol=0)
        operator = -m.jac.transpose(0, 2, 1)
        sv = np.linalg.svd(operator, compute_uv=False)
        avg = (a + b)[:, 2]
        net = v["W"][:, 2]
        metrics = dict(
            z=net.mean(),
            abs_z=np.abs(net).mean(),
            z_rms=np.sqrt(np.mean(net * net)),
            vertical_share=np.abs(net).sum() / max(1e-12, np.abs(v["W"]).sum()),
            above_h95=(high > 1).mean(),
            h_ratio=np.median(high),
            gain=gain.mean(),
            nonzero=(gain > 0).mean(),
            frames=len(net),
            median_min_sv=np.median(sv[:, -1]),
            condition=np.median(sv[:, 0] / sv[:, -1].clip(1e-14)),
            z_gain=np.median(np.linalg.norm(avg, axis=1)),
            p95_z_gain=np.quantile(np.linalg.norm(avg, axis=1), 0.95),
            gate_false=(np.linalg.norm(v["W"], axis=1) > 1).mean(),
        )
        for k in ("sens", "step_sens", "step", "drift", "left"):
            metrics[k] = np.median(v[k][23:])
        for k, u in source.items():
            metrics["from_" + k] = u.sum(1).mean()
        for j in range(4):
            metrics[f"j{j + 1}"] = by_joint[:, j].mean()
        for k, u in controls.items():
            metrics["z_" + k] = (gain * u[:, 2:]).mean()
        traces = dict(high=high, joints=by_joint, **{"z_" + k: u.sum(1) for k, u in source.items()})
        return controls, metrics, traces

    return analyse
