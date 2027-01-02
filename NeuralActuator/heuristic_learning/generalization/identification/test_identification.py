"""Synthetic invariants, independent of recordings and model training."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from counterfactuals import attribute, deficit, support  # noqa: E402
from expressions import block, crosses, fuse, predict, start  # noqa: E402
from observations import FrameSeries  # noqa: E402
from revision import pickup_age, prompt, selected  # noqa: E402


def example() -> FrameSeries:
    rng = np.random.default_rng(14)
    den = rng.uniform(0, 1, (111, 4))
    den[30:46] = 0
    p = rng.uniform(0, 5, (111, 1))
    g = np.ones_like(p)
    g[50:53] = 0
    j = den.sum(1, keepdims=True)
    n = den * rng.normal(0.0, 5.0, den.shape)
    value = n.sum(1, keepdims=True) / np.maximum(j, 1e-8)
    values = dict(P=p, G=g, E=j, L=value, J=den, N=n)
    values["W"] = np.maximum(fuse(p, value, j, g, 0.995), 0)
    return FrameSeries(np.zeros((len(value), 3, 4)), values, False)


def test_balance_with_slip_release_wrong_history_and_clipping():
    m = example()
    w = np.zeros(len(m.jac))
    w[6:49] = 4
    w[53:90] = 2
    parts = deficit(m, w)
    np.testing.assert_allclose(parts.sum(1), w + predict(start(False), m)[:, 2], atol=1e-12)
    assert np.min(parts[:, -1]) < 0 and np.any(parts[:, 2] > 0)
    m.values["W"][40] += 0.01
    with pytest.raises(AssertionError):
        deficit(m, w)


def test_prior_and_reset():
    n = 8
    p = np.ones((n, 1))
    g = p.copy()
    g[3] = 0
    w = fuse(p, 3, 1, g, 1).ravel()
    np.testing.assert_allclose(w[[0, 1, 3, 4, 5]], [2, 7 / 3, 0, 2, 7 / 3])
    assert not np.any(fuse(p, -5, 1, g, 1) > 1)
    np.testing.assert_array_equal(fuse(p, 900, 0, 1, 1), p)
    q = dict(P=p, G=g)
    np.testing.assert_allclose(support(q, np.full(n, -3), np.ones(n), True)[:, 2], -g[:, 0])
    np.testing.assert_allclose(pickup_age(g.ravel() > 0)[[0, 4, 5]], [0, 0, 0.017])


def test_paired_change():
    out = attribute(dict(anchor=2, new_vector_old_gain=1, old_vector_new_gain=4, mechanical=5))
    assert out == dict(vector=0, gain=3, delta=3, interaction=2)


@pytest.mark.parametrize(
    "expression",
    [
        "out = X",
        "out = W",
        "out = time",
        "out = __import__('os')",
        "out = L[-1]",
        "out = L.mean()",
        "out = delay(L,-1)",
        "out = L/0",
    ],
)
def test_program_boundaries(expression: str):
    with pytest.raises((ValueError, FloatingPointError)):
        block(expression, example())


def test_crosses_and_no_future():
    m = example()
    prog = dict(observation="out = avg(L, 3)", decision="out = fuse(X, E, G, 0.8)")
    for code in crosses(prog, False).values():
        a = predict(code, m)
        sub = FrameSeries(m.jac[:27], {k: v[:27] for k, v in m.values.items()}, False)
        np.testing.assert_allclose(predict(code, sub), a[:27], atol=1e-12)


def test_selection_and_information_boundary():
    history = [dict(program=start(False), stats=dict(A=0.5, Z=0.1, H=0.3, cost=0.65))]
    history.append(dict(program=start(False), stats=dict(A=0.4, Z=0.1037, H=0.32, cost=0.56)))
    assert selected(history) == 0
    assert "0.1037" not in prompt(False, history, False)
    assert "0.1037" in prompt(False, history, True)
    history.append(dict(program=start(False), stats=dict(A=0.4, Z=0.1037, H=0.3, cost=0.55)))
    history.append(history[-1])
    assert selected(history) == 2
