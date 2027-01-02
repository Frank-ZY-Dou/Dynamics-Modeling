"""Synthetic counterexamples, causal-prefix tests and accounting identities."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from attribution import inverse, summed  # noqa: E402
from design import GATE, LOAD, SHARED, VECTOR, apply, selected, start  # noqa: E402
from operators import metrics  # noqa: E402
from residuals import FrameSeries, drift, evidence, pool_force  # noqa: E402

# isort: split
from equations import tool_jacobian  # noqa: E402


def example(push: bool = True) -> FrameSeries:
    rng = np.random.default_rng(412)
    q = rng.normal(size=(84, 4)) * 0.55
    j = tool_jacobian(q)
    k = 3 if push else 1
    value = {name: rng.normal(size=(84, 1)) for name in f"{SHARED} {GATE} {VECTOR} {LOAD} support_arm".split()}
    for name in ("I", "H", "R", "V", "raw"):
        value[name] = rng.normal(size=(84, 4))
    value.update(T=rng.normal(size=(84, k)), F=rng.normal(size=(84, k)), Q=q, Z=j[:, 2])
    return FrameSeries(j, value, push)


def test_bias_counterexample_and_discontinuity():
    a = np.broadcast_to(np.vstack([np.eye(3), [0.0, 0.0, 1.0]]), (24, 4, 3))
    unused = np.array([0.2, 0.1, -0.5, 0])
    y = a @ np.array([0, 0, 3.0])
    constant = drift(a, unused + y)
    assert constant["constant_ratio"][-1] < 1e-6
    assert constant["constant"][-1] < 1e-6
    assert constant["step"][-1] < 1e-6
    result = drift(a, unused + np.r_[np.zeros(16), np.ones(8)][:, None] * y)
    assert result["step"][-1, 0] == pytest.approx(2)
    assert result["step_ratio"][-1, 0] == pytest.approx(np.sqrt(2 / 3))


def test_change_of_posture_does_not_break_unknown_weight_alias():
    m = example()
    x = -m.jac.transpose(0, 2, 1)
    gravity = m.values["Z"]
    f = np.array([0.2, 0.1, -1.7])
    r = x @ f + gravity * 0.45
    np.testing.assert_allclose(r, x @ (f + [0, 0, -0.45]))
    assert np.linalg.matrix_rank(np.dstack([x, gravity]).reshape(-1, 4)) == 3
    assert drift(x, r)["constant_ratio"][-1] > 0


def test_rolling_quotient_matches_explicit_stacked_least_squares():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(67, 4, 3))
    r = rng.normal(size=(67, 4))
    d = drift(a, r)
    for i in (7, 16, 24, 37, 61):
        sl = slice(max(0, i - 24), i)
        y = r[sl]
        e = np.sum((y - y.mean(0)) ** 2)
        for mode, n in (("step", 8), ("constant", 24)):
            x = a[sl].copy()
            x[:-n] = 0
            b = np.column_stack([np.tile(np.eye(4), (len(y), 1)), x.reshape(-1, 3)])
            resid = y.ravel() - b @ np.linalg.lstsq(b, y.ravel(), rcond=None)[0]
            np.testing.assert_allclose(d[mode][i - 1] ** 2, (e - resid @ resid) / len(y), atol=1e-9)


@pytest.mark.parametrize("push", [True, False])
def test_support_and_force_do_not_consume_each_other(push):
    m = example(push)
    g = apply(start("gate"), m, "gate")
    v = apply(start("vector"), m, "vector").copy()
    for name in VECTOR.split():
        m.values[name] *= 27
    np.testing.assert_array_equal(g, apply(start("gate"), m, "gate"))
    for name in GATE.split():
        m.values[name] *= 0
    np.testing.assert_array_equal(v * 27, apply(start("vector"), m, "vector"))
    for part, expression in (
        ("gate", "T"),
        ("gate", "solve(R,.01)"),
        ("gate", "K"),
        ("vector", "support_main"),
        ("vector", "G"),
        ("vector", "W"),
        ("gate", "p"),
        ("vector", "p"),
    ):
        with pytest.raises(ValueError):
            apply({"code": "out = " + expression}, m, part)


def test_no_future_information_in_contact_features():
    m = example()
    v = evidence(m, np.ones(4))
    for n in (11, 40, 79):
        short = FrameSeries(m.jac[:n], {k: t[:n] for k, t in m.values.items()}, True)
        sub = evidence(short, np.ones(4))
        for key in v:
            np.testing.assert_allclose(v[key][:n], sub[key], atol=1e-9)


@pytest.mark.parametrize("push", [True, False])
def test_pool_is_ridge_on_every_frame_in_the_window(push):
    m = example(push)
    res = m.values["I"]
    sigma = np.arange(1, 5)
    scale = 1 / sigma**2
    w = np.sqrt(scale / scale.mean())
    x = -m.jac.transpose(0, 2, 1) if push else m.values["Z"][:, :, None]
    out = pool_force(m, res, sigma, 12)
    for i in (1, 7, 12, 32, 78):
        sl = slice(max(0, i - 12), i)
        a = (x[sl] * w[:, None]).reshape(-1, x.shape[-1])
        b = (res[sl] * w).ravel()
        damp = (0.04 if push else 0.012) * np.sqrt(len(res[sl]))
        expected = np.linalg.lstsq(
            np.vstack([a, damp * np.eye(x.shape[-1])]), np.r_[b, np.zeros(x.shape[-1])], rcond=None
        )[0]
        np.testing.assert_allclose(out[i - 1], expected, atol=1e-9)


def test_two_observations_share_currents():
    m = example()
    p = np.linspace(2.0, 4.0, 8)
    a, b = inverse(m, p, np.ones((84, 1)))
    r, s = m.values["R"], m.values["raw"]
    x = -np.tile(m.jac.transpose(0, 2, 1), (1, 2, 1))
    z = np.hstack([r, s])
    term = x.transpose(0, 2, 1) * p
    f = np.linalg.solve(term @ x + 0.05**2 * p.sum() / 4 * np.eye(3), term @ z[:, :, None])[:, :, 0]
    direct = summed(a * r[:, None] + b * s[:, None])
    n = np.arange(len(f))
    np.testing.assert_allclose(direct, [f[max(i - 3, 0) : i + 1].mean(0) for i in n], atol=1e-9)
    np.testing.assert_allclose(direct, summed((a + b) * r[:, None] + b * (s - r)[:, None]), atol=1e-9)


def test_support_loss_and_open_bias_have_different_signs():
    y = np.array([[0.0, 0.0, -4], [0, 0, -4], [0, 0, 0]])
    pred = np.array([[0.0, 0.0, 0], [0, 0, -5], [0, 0, -1]])
    s = metrics(y, pred, np.array([[0], [1], [1]]), False)
    assert s["missing_N"] == 2
    assert s["open_deficit_N"] == -0.5
    assert s["strong_bias"] == -1.5
    assert s["mae_N"] == 2
    assert s["on_contribution"] + s["off_contribution"] == pytest.approx(2)


@pytest.mark.parametrize("a,b", [("strong", "whole"), ("carry", "heavy"), ("miss", "empty")])
def test_guard_and_tie(a, b):
    def trial(x, y, c):
        return dict(stats={a: x, b: y, "cost": c})

    h = [trial(0.1, 0.1, 0.4), trial(0.1201, 0, 0.12), trial(0.09, 0.11, 0.21), trial(0.09, 0.11, 0.21)]
    assert selected(h) == 2
    assert selected(h[:2]) == 0
