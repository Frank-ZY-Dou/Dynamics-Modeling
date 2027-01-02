"""Small synthetic checks. Never load a checkpoint or a benchmark recording."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from force_data import LOAD, PUSH, Signals, Trial, folds, primary_error

# isort: split
from equations import Affine
from estimators import fit
from evaluate import mask_channels, postprocess
from memory_laws import decision, play, projected_terms, recent_max
from observer import rotate, trace
from report import paired
from select_rules import check_causal, reduce_folds
from selected import SELECTION, train
from short_history import features


def signal(seed: int, n: int = 158) -> Signals:
    rng = np.random.default_rng(seed)
    u = rng.normal(0, 0.003, (n, 5)).cumsum(0) + np.array([0.0, 0.4, -0.5, 1.2, -6.0])
    i = rng.normal(0, 55, (n, 5))
    return Signals(u, i)


def example(index: int, suite: str, n: int = 158) -> Trial:
    s = signal(index, n)
    y = np.zeros((n, 3))
    if index % 4:
        y[:, 2] = -(index % 4 + 1) * 0.98
        if suite == PUSH:
            y[:, 0] = 3.0 * np.cos(np.arange(n) / 23)
        elif index % 2:
            y[:33] = 0
            y[-31:] = 0
    return Trial(f"task{index:02d}", index + 1, s, y)


@pytest.mark.parametrize("n", [1, 2, 11, 36, 96, 240])
def test_trailing_window(n: int) -> None:
    a = signal(26).current
    expected = [a[max(0, t + 1 - n) : t + 1].max(0) for t in range(len(a))]
    np.testing.assert_array_equal(recent_max(a, n), expected)


def test_friction_reversal() -> None:
    q = np.array([0, 0.015, 0.02, 0.011, 0.0])[:, None]
    np.testing.assert_allclose(play(q, 0.01).ravel(), [0.0, 1.0, 1.0, 0.1, -1.0])


def test_projected_basis() -> None:
    m = trace(signal(70))
    j = m.jac
    expected = np.linalg.solve(j @ j.transpose(0, 2, 1) + 0.05**2 * np.eye(3), -j)
    terms = projected_terms(m)
    np.testing.assert_allclose(terms[:, :, [0, 17, 34, 51]], expected)
    y = signal(99).current[:, :3]
    np.testing.assert_allclose(rotate(m.rot, rotate(m.rot.transpose(0, 2, 1), y)), y, atol=1e-10)


def test_weighted_median() -> None:
    y = decision(np.array([[0.49, 0.25, 0.26], [0.03, 0.07, 0.9]]), np.array([-3.0, -2.0, -1.0]))
    np.testing.assert_array_equal(y[:, 0], [-2.0, -1.0])


def test_control_removes_measurements() -> None:
    a = signal(1)
    for mode, k in [("no_arm", slice(0, 4)), ("no_gripper", slice(4, 5))]:
        z = mask_channels(a, mode)
        assert not z.command[:, k].any() and not z.current[:, k].any()
    x = mask_channels(a, "no_current")
    assert not x.current.any()
    np.testing.assert_array_equal(a.command, x.command)
    assert a.current.any()


def test_force_alignment_and_rounding() -> None:
    z = np.array([[0.0, 0.0, -1.8], [0.1, 0.0, -2.91]])
    alt = postprocess(z, LOAD, np.array([-2.94, -1.96, 0]))
    np.testing.assert_allclose(alt["snap1"][:, 2], [-1.96, -2.94])
    assert primary_error(LOAD, z, alt["snap1"]) == pytest.approx(0.095)
    assert primary_error(PUSH, z, alt["snap1"]) == pytest.approx(0.29 / 6)
    with pytest.raises(ValueError):
        primary_error(PUSH, z[:1], z)
    with pytest.raises(ValueError):
        primary_error(PUSH, z * np.nan, z)


def test_fold_guard() -> None:
    a, b = example(1, PUSH), example(2, PUSH)
    with pytest.raises(ValueError, match="Duplicate"):
        folds([a, Trial(b.task, b.repeat, a.telemetry, b.target)])
    frame = pd.DataFrame({"trial": [a.key, a.key], "candidate": ["x", "x"], "mae": [1.0, 2.0]})
    with pytest.raises(ValueError, match="Repeated"):
        reduce_folds(frame, [a, b])


@pytest.mark.parametrize("suite", [PUSH, LOAD])
def test_fit_and_prefix(suite: str) -> None:
    train_set = [example(i, suite) for i in range(8)]
    predict = fit(train_set, suite)
    s = signal(413, 244)
    check_causal(predict, s)
    single = train(train_set, suite)
    reference = predict(s)[SELECTION[suite]]
    np.testing.assert_allclose(single(s), reference, rtol=0, atol=1e-9)
    if suite == LOAD:
        assert set(single(s)[:, 2]) <= set(np.vstack([t.target for t in train_set])[:, 2])
    for t in [1, 33, 130]:
        np.testing.assert_allclose(single(Signals(s.command[:t], s.current[:t])), reference[:t], rtol=0, atol=1e-9)


@pytest.mark.parametrize("suite", [PUSH, LOAD])
def test_bounded_history(suite: str) -> None:
    s = signal(221, 16)
    prefix = Signals(s.command[-9:], s.current[-9:])
    m = trace(s)
    bias = Affine.fit(m.bias, m.amps)
    for full, short in zip(features(s, bias, suite), features(prefix, bias, suite), strict=True):
        np.testing.assert_array_equal(full[-1], short[-1])


def test_replay_penalty_blocks_pass() -> None:
    base = pd.DataFrame(
        {
            "task": list("abc"),
            "group": list("xyx"),
            "active": [True, True, False],
            "primary_N": [0.5, 0.5, 0.0],
            "method": "control",
        }
    )
    new = base.assign(method="law", primary_N=[0.1, 0.14, 0.02])
    verdict = paired(pd.concat([base, new]), "law", "control")
    assert verdict["wins"] == 2 and not verdict["meets_on_split"]
