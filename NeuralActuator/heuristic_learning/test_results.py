"""Regression tests for task pairing, input integrity and aggregation."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from audit import load_results
from deflection import match
from protocol import checkpoint
from tables import FREE, LOAD, PUSH, paired, reduce_tasks


def row(error: float, steps: int = 10) -> dict:
    return {"joints_deg": [error] * 4, "grip_mm": error, "force_N": error, "z_N": error, "steps": steps}


def test_equal_task_weighting() -> None:
    entry = {"tasks": {"short": row(2, 10), "long": row(0, 90)}}
    summary = reduce_tasks(entry, FREE)
    assert summary["angle"] == summary["grip"] == 1.0


def test_matching_by_name_and_leave_one_out() -> None:
    trials = {
        "released": {FREE: {"tasks": {"a": row(3), "b": row(2), "c": row(1)}}},
        "extended": {FREE: {"tasks": {"c": row(4), "a": row(1), "b": row(1)}}},
    }
    assert paired(trials, FREE, "angle") == (2, 3, 0, -1.5, 1)


def test_separate_contact_and_replay() -> None:
    tasks = {str(k): row(2) for k in range(6)}
    tasks.update({f"{k}_ref": row(0) for k in range(6)})
    summary = reduce_tasks({"tasks": tasks}, PUSH)
    assert (summary["push"], summary["ref"]) == (2.0, 0.0)
    del tasks["1_ref"]
    with pytest.raises(ValueError, match="six pushes"):
        reduce_tasks({"tasks": tasks}, PUSH)


def test_separate_loaded_and_empty() -> None:
    tasks = {str(k): row(1) for k in range(7)}
    tasks.update({"hold_no_force": row(0), "pick_no_force": row(0)})
    summary = reduce_tasks({"tasks": tasks}, LOAD)
    assert (summary["Z7"], summary["Z2"], summary["F9"]) == (1, 0, 7 / 9)


def test_pair_requires_matching_commands() -> None:
    columns = [f"pos{i}" for i in range(1, 5)] + [f"goal_pos{i}" for i in range(1, 6)] + ["goal_aperture"]
    push = pd.DataFrame(np.zeros((3, len(columns))), columns=columns)
    ref = push.copy()
    push["pos2"] = [0.1, 0.2, 0.3]
    np.testing.assert_allclose(match(push, ref)[:, 1], [0.2, 0.3])
    with pytest.raises(ValueError, match="length"):
        match(push, ref.iloc[:-1])
    ref.loc[1, "goal_aperture"] = 0.1
    with pytest.raises(AssertionError):
        match(push, ref)


def test_reject_wrong_split_or_partial_results(tmp_path) -> None:
    path = tmp_path / "test_extended.json"
    for split, reason in [("validation", "identity"), ("test", "suites")]:
        path.write_text(json.dumps({"method": "extended", "split": split, "suites": {}}))
        with pytest.raises(ValueError, match=reason):
            load_results(tmp_path, "test", "extended")


def test_reject_wrong_weights(tmp_path) -> None:
    (tmp_path / "omx_weight_all_ema.pkl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="original release"):
        checkpoint(tmp_path, "weight_all")


def test_current_sign_and_order(monkeypatch) -> None:
    import deflection

    paths = {}
    commands = {f"goal_pos{j}": [0.0] * 3 for j in range(1, 6)}
    for k in range(6):
        for ref in (True, False):
            key = f"pair_{k}" + ("_ref" if ref else "")
            frame = pd.DataFrame({**commands, "goal_aperture": 0.0})
            for j in range(1, 5):
                frame[f"pos{j}"] = np.deg2rad([0, 0, 0] if ref else [0, j, -j])
                frame[f"current{j}"] = [0, 0, 0] if ref else [-185 * j, 185 * j, 0]
            paths[key] = frame
    monkeypatch.setattr(deflection, "configuration", lambda suite: {})
    monkeypatch.setattr(deflection, "task_paths", lambda cfg, split: paths)
    monkeypatch.setattr(deflection.pd, "read_csv", lambda frame: frame)
    rows = deflection.current_diagnostic("test")
    assert len(rows) == 26
    assert len({r["channels"] for r in rows if r["rule"] == "permuted"}) == 23
    np.testing.assert_allclose([r["mean_deg"] for r in rows[:3]], [2.5, 5, 0], atol=1e-12)
    assert min(r["mean_deg"] for r in rows[3:]) > 0
