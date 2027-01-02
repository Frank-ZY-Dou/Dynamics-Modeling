"""Tests of the equation histories, information boundaries and conditional guarantees."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from algebra import interpret  # noqa: E402
from breakdown import decompose  # noqa: E402
from channels import FrameSeries  # noqa: E402
from guided import choose  # noqa: E402
from intervals import IntervalLaw, held_weight, inverse, step  # noqa: E402
from lock import decision  # noqa: E402
from mechanics import correct  # noqa: E402
from origin import virtual, weight  # noqa: E402
from revise import transcript  # noqa: E402


def samples(push: bool) -> FrameSeries:
    rng = np.random.default_rng(731)
    n, k = 555, 3 if push else 1
    jac = rng.normal(size=(n, 3, 4)) * 0.1
    values = {name: rng.normal(size=(n, 4)) * 0.12 for name in ("I", "Q", "V", "H", "R")}
    values["Z"] = jac[:, 2]
    values.update({name: rng.normal(size=(n, k)) for name in ("F", "C", "B", "W", "D")})
    values.update({name: rng.random((n, 1)) for name in ("grip", "ig", "p", "E", "K")})
    return FrameSeries(jac, values, push)


@pytest.mark.parametrize(
    "code",
    [
        "out=__import__('os')",
        "out=F.shape",
        "out=F[1:]",
        "out=avg(F,-1)",
        "out=delay(F,0)",
        "out=delay(F,1+2)",
        "out=avg(F,257)",
        "out=avg(F)",
        "out=F/0",
        "p=0\nout=F",
        "out=1e500*F",
        "out=trial",
        "out=truth",
        "out=I",
        "out=solve(I,0)",
        "a=F",
        "out=abs(F,out=F)",
        "out=(a:=F)",
    ],
)
def test_reject(code: str) -> None:
    with pytest.raises((ValueError, FloatingPointError)):
        interpret(code, samples(False))


def test_stored_trajectories() -> None:
    main = json.loads((HERE / "programs.json").read_text())
    extra = json.loads((HERE / "guided.json").read_text())
    assert set(main) == set(extra) == {"x", "y", "z", "200g", "300g", "400g", "500g"}
    for fold, case in main.items():
        assert decision(fold, case["history"]) == case
        assert choose(fold, extra[fold]["history"]) == extra[fold]
    calls = transcript()
    assert len(calls) == 65
    # Different folds can have the exact same first, score-free revision prompt.
    assert len({key for _, key in calls}) == 60


def test_no_future_in_every_program() -> None:
    for (job, _), reply in transcript().items():
        case = samples(job.split("_")[0] in ("x", "y", "z", "push"))
        code = json.loads(reply)["code"]
        n = 301
        early = FrameSeries(case.jac[:n], {k: a[:n] for k, a in case.values.items()}, case.push)
        a, b = interpret(code, early), interpret(code, case)
        np.testing.assert_allclose(a, b[:n], atol=1e-9, rtol=0)
        assert a.shape == (n, 3)
        if not case.push:
            assert not a[:, :2].any() and (a[:, 2] <= 0).all()


def test_exact_virtual_work_and_damped_benefit() -> None:
    case = samples(True)
    d = case.values["V"]
    f = case.values["F"]
    displacement = np.einsum("tij,tj->ti", case.jac, d)
    np.testing.assert_allclose((case.jt(f) * d).sum(1), -(displacement * f).sum(1), atol=1e-13)
    # Positive downward weight is negative upward force.
    payload = samples(False)
    w = payload.values["F"]
    np.testing.assert_allclose(payload.jt(w), case.jt(np.hstack([w * 0, w * 0, -w])))
    precision = np.arange(1.0, 9)
    u, score = virtual(case, precision)
    y = np.column_stack([case.values["I"] / 0.561 - case.values["H"], case.values["R"]])
    diff = y - np.tile(case.jt(u), (1, 2))
    cost_gain = (y**2 - diff**2) @ precision - 0.05**2 * precision.sum() / 4 * (u**2).sum(1)
    np.testing.assert_allclose(score[:, 0] ** 2, cost_gain, atol=1e-12)


@pytest.mark.parametrize("direction", [-1, 1])
def test_two_branches(direction: int) -> None:
    torque = np.linspace(-1.5, 1.5, 301)
    z = 0.92 * torque + direction * 0.38 * np.abs(torque)
    np.testing.assert_allclose(inverse(z, 0.92, 0.38, direction), torque, atol=1e-14)


def test_interval_needs_coverage() -> None:
    rng = np.random.default_rng(17)
    f, start, a = rng.normal(size=(3, 1000, 3))
    truth = (a * f).sum(1)
    after, bound = step(start, a, truth - 0.2, truth + 0.2)
    benefit = ((start - f) ** 2 - (after - f) ** 2).sum(1)
    assert (benefit >= bound - 1e-10).all()
    assert (bound > 0).sum() > 600
    false, _ = step(f, a, truth + 1, truth + 2)
    assert (np.linalg.norm(false - f, axis=1) > 0).all()


@pytest.mark.parametrize("d", [1, 3])
def test_joint_moment_update_is_gls(d: int) -> None:
    r = np.random.default_rng(d)
    q = r.normal(size=(d + 8, d + 8))
    s = q.T @ q + 0.01 * np.eye(d + 8)
    x, y = r.normal(size=(12, d)), r.normal(size=(12, 8))
    a = r.normal(size=(12, 8, d))
    direct = []
    for xi, yi, ai in zip(x, y, a, strict=True):
        m = np.vstack([np.eye(d), ai])
        wt = np.linalg.solve(s, m).T
        direct.append(np.linalg.solve(wt @ m, wt @ np.r_[xi, yi]))
    np.testing.assert_allclose(correct(x, y, a, s), direct, rtol=1e-10, atol=1e-10)


def test_carry_resets_on_release() -> None:
    data = samples(False)
    d = data.values
    d["p"][:] = 1
    d["p"][200:260] = 0
    d["Q"][:] = np.arange(len(d["Q"]))[:, None] * 0.018
    law = IntervalLaw(np.vstack([np.ones(4), np.zeros((4, 4))]), np.full((2, 4), 0.12))
    before = weight(data, law)
    assert before["K"][195, 0] > 0
    assert np.all(before["K"][205:260] == 0)
    np.testing.assert_allclose(before["W"][:, 0], -held_weight(data, law)[:, 2])
    d["I"][:198] *= 4
    after = weight(data, law)
    assert np.max(np.abs(before["W"][:198] - after["W"][:198])) > 0.1
    np.testing.assert_array_equal(before["W"][205:], after["W"][205:])


def test_recording_weights_and_primary_comparison() -> None:
    rows = pd.read_csv(HERE / "results/trials.csv")
    assert not rows.duplicated(["fold", "split", "task", "method"]).any()
    trials = rows[rows.active].groupby(["suite", "split", "method"]).mae_N.mean()
    means = pd.read_csv(HERE / "results/overall.csv").set_index(["suite", "split", "method"])
    pd.testing.assert_series_equal(trials, means.mae_N, atol=1e-10)
    changes = pd.read_csv(HERE / "results/paired.csv")
    primary = changes[(changes.method == "adapt") & (changes.reference == "blind")]
    assert len(primary) == 4 and not primary.groupby("suite").meets_on_split.all().any()


def test_decomposition() -> None:
    case = decompose(np.array([0, 2, 2, 2]), np.array([1, 0, 1, 2]))
    assert case["positive_mean_N"] == 1.5
    assert case["zero_readings"] == 1
    assert case["unloaded_contribution_N"] == 0.25
    data = pd.read_csv(HERE / "payload.csv")
    np.testing.assert_allclose(data.filter(like="contribution_N").sum(1), data.mae_N)
    assert (
        data.loc[(data["method"] == "weight") & (data.fold == "500g") & (data.split == "test"), "zero_readings"].item()
        == 19
    )
