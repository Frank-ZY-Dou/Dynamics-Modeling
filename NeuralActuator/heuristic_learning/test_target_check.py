"""Check the timing and evidence for the unintegrated servo target."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from target_check import KEY, RESULTS, SUITES, evaluate, read_record, target_error


def test_target_alignment_units_and_padding() -> None:
    record = {
        "n_samples": 3,
        "positions": np.array([[0.0] * 5, [0.1] * 5, [0.2] * 5]),
        "aperture": np.array([0, 0.003, 0.004]),
        "forces": np.zeros((3, 3)),
    }
    guide = np.array([[0.1] * 4 + [3.0], [0.2] * 4 + [6.0], [100.0] * 5])
    assert target_error(guide, record) == pytest.approx((0, 1))
    assert guide[0, 4] == 3.0
    with pytest.raises(ValueError, match="padding"):
        target_error(guide[:-1], record)


def test_require_commands(tmp_path: Path) -> None:
    trial = tmp_path / "trial.csv"
    trial.write_text("pos1,pos2,pos3,pos4,pos5,aperture\n", encoding="utf-8")
    with pytest.raises(ValueError, match="goal_pos1"):
        read_record(trial)


def test_target_and_rollout_pairs() -> None:
    rows = pd.read_csv(RESULTS / "target.csv")
    assert not rows.duplicated(KEY).any()
    assert set(rows.suite) == set(SUITES)
    assert set(rows.split) == {"validation", "test"}
    for _, split in rows.groupby("split"):
        assert len(split) == 31
        assert (split.target_deg < split.rollout_deg).sum() == 30
    pd.testing.assert_frame_equal(evaluate(), rows, rtol=0, atol=1e-8)
