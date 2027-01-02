"""Check saved program choices, nominal current physics and single-seed diagnostic tables."""

from __future__ import annotations

import json

import mujoco
import numpy as np
import pandas as pd
import pytest
from check_feedback import verify
from pair_feedback import contrast
from splits import CONTROLS, FOLDS, HERE, ROOT, hash_list, query, suite_of, training

# isort: split
from force_data import LOAD
from protocol import configuration, digest, simulator

EVIDENCE = HERE / "results"
SELECTION = EVIDENCE / "feedback"
REFERENCE = EVIDENCE / "measured_state"


def test_two_searches() -> None:
    choice = verify(SELECTION)
    df = pd.read_csv(SELECTION / "trials.csv")
    assert len(df) == 972
    assert not df.duplicated(["fold", "split", "task", "method"]).any()
    for fold in FOLDS:
        for key in choice[fold]:
            rows = df[(df.fold == fold) & (df.method == key)]
            assert set(rows.program) == {choice[fold][key]}
    pairs = pd.read_csv(SELECTION / "paired.csv")
    pd.testing.assert_frame_equal(contrast(df), pairs, rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError):
        contrast(df.drop(df.index[df.method == "groups"][0]))
    idx = ["fold", "split", "task"]
    earlier = pd.read_csv(REFERENCE / "trials.csv")
    a = earlier[earlier.method == "fixed"].set_index(idx).sort_index()
    b = df[(df.training == "omitted") & (df.method == "original")].set_index(idx).sort_index()
    pd.testing.assert_frame_equal(a[["mae_N", "frames"]], b[["mae_N", "frames"]], rtol=1e-9, atol=1e-10)


def test_measured_state_only() -> None:
    receipt = json.loads((REFERENCE / "receipts.json").read_text())
    assert receipt["mode"] == "telemetry" and receipt["seeds"] == [0]
    assert receipt["trials"] == digest(REFERENCE / "trials.csv")
    forms = receipt["checkpoints"]
    assert set(forms) == set(FOLDS + CONTROLS)
    assert len({v["sha256"] for v in forms.values()}) == 9
    for fold in FOLDS + CONTROLS:
        m = forms[fold]
        assert (m["steps"], m["seed"], m["mode"], m["fold"]) == (3000, 0, "telemetry", fold)
        assert m["dataset"] == hash_list(training(fold))
        assert m["script"] == digest(HERE / "telemetry.py")


@pytest.mark.parametrize("fold", CONTROLS)
def test_mujoco_static_reference(fold: str) -> None:
    """Use MuJoCo at every sample and augmented least squares instead of the analytical implementation."""
    df = pd.read_csv(SELECTION / "trials.csv")
    table = df[(df.fold == fold) & (df.method == "static")].set_index(["split", "task"])
    suite = suite_of(fold)
    world = simulator(configuration(suite))
    state = mujoco.MjData(world)
    jac = np.empty((3, world.nv))
    tool = world.body("end_effector_target").id
    for split in ("test", "validation"):
        for task, path in query(fold, split).items():
            data = pd.read_csv(ROOT / path).iloc[:-1]
            r = data[[f"goal_pos{i}" for i in range(1, 5)]].to_numpy(float)
            raw = data[[f"current{i}" for i in range(1, 5)]].to_numpy(float)
            y = data[["force_x", "force_y", "force_z"]].replace(-999, 0).to_numpy(float)
            pred = np.zeros_like(y)
            ref = r[0].copy()
            for i, (desired, current) in enumerate(zip(r, raw, strict=True)):
                ref += np.clip(desired - ref, -0.00816, 0.00816)
                state.qpos[:4] = ref - np.deg2rad(current / 185)
                mujoco.mj_forward(world, state)
                mujoco.mj_jacBody(world, state, jac, None, tool)
                a = -jac[:, :4].T
                b = current / 561 - state.qfrc_bias[:4]
                if suite == LOAD:
                    pred[i, 2] = min(0, a[:, 2] @ b / (a[:, 2] @ a[:, 2] + 1e-4))
                else:
                    aug = np.vstack((a, 0.01 * np.eye(3)))
                    pred[i] = np.linalg.lstsq(aug, np.r_[b, 0, 0, 0], rcond=None)[0]
            delta = np.abs(pred - y)
            error = np.mean(delta[:, 2] if suite == LOAD else delta)
            assert error == pytest.approx(table.at[(split, task), "mae_N"], abs=1e-8)


def test_controls_against_selected_trials() -> None:
    df = pd.read_csv(SELECTION / "trials.csv")
    cutoff = pd.read_csv(EVIDENCE / "boundaries/cutoff_trials.csv")
    summary = pd.read_csv(EVIDENCE / "boundaries/cutoff.csv").set_index(["split", "method"])
    assert not cutoff.duplicated(["task", "split", "method"]).any()
    assert len(cutoff) == 120
    for (split, method), sample in cutoff.groupby(["split", "method"]):
        stats = summary.loc[(split, method)]
        on, off = sample[sample.active], sample[~sample.active]
        assert len(on) == len(off) == 6
        assert stats.mae_N == pytest.approx(on.mae_N.mean())
        assert stats.magnitude_N == pytest.approx(on.magnitude_N.mean())
        assert stats.replay_mae_N == pytest.approx(off.mae_N.mean())
        assert stats.replay_above_1N == pytest.approx(off.above_1N.mean())
        if method in {"static_10mm", "fitted"}:
            key = "static" if method == "static_10mm" else "groups"
            rows = df[(df.training == "omitted") & (df.method == key) & (df.split == split)]
            saved = rows[rows.suite == "force_sensor"].set_index("task").sort_index()
            actual = sample.set_index("task").sort_index()
            assert saved.index.equals(actual.index)
            np.testing.assert_allclose(saved.mae_N, actual.mae_N, atol=1e-9)
    upper = pd.read_csv(EVIDENCE / "boundaries/upper_endpoint.csv")
    for row in upper.itertuples():
        full = df[(df.split == row.split) & (df.fold == "500g") & (df.method == row.method) & df.active]
        assert row.mae_N == pytest.approx(full.strong_N.item(), abs=1e-7)
        assert 0 <= row.above_400g <= row.frames
        if row.method in {"repetitions", "original"}:
            assert not row.above_400g
