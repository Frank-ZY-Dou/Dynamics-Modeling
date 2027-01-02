"""Checks for the secondary comparison on shared sensor-magnitude intervals."""

import csv
from pathlib import Path
from statistics import fmean

import numpy as np
import pytest
from push_components import TASKS, decompose


def test_strict_threshold_and_zero_estimate() -> None:
    f = np.array([[0, 2, 0], [3, 4, 0], [3, 4, 0]])
    p = np.array([[0, 1, 0], [0, 0, 0], [7, 1, 0]])
    row = decompose(f, p)
    assert row["strong_frames"] == 2
    assert row["weak_magnitude_N"] == 1
    assert row["strong_parallel_N"] == pytest.approx(2.5)
    assert row["strong_transverse_N"] == pytest.approx(2.5)
    assert row["strong_magnitude_N"] == pytest.approx(np.sqrt(50) / 2)


def test_world_direction_and_rotation() -> None:
    rng = np.random.default_rng(150)
    f = rng.normal(size=(64, 3)) * 2
    p = f + rng.normal(size=f.shape)
    f[0] = 0
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a, b = decompose(f, p), decompose(f @ rotation, p @ rotation)
    for term in ("strong_magnitude_N", "strong_parallel_N", "strong_transverse_N"):
        assert a[term] == pytest.approx(b[term])
    keep = np.linalg.norm(f, axis=1) > 2
    cross = np.linalg.norm(np.cross(f[keep], p[keep]), axis=1) / np.linalg.norm(f[keep], axis=1)
    assert a["strong_transverse_N"] == pytest.approx(cross.mean())


@pytest.mark.parametrize("bad", [np.zeros((2, 3)), np.ones((3, 1)), np.full((3, 3), np.nan)])
def test_reject_invalid_estimates(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        decompose(np.array([[1, 2, 3], [0, 0, 0], [3, 2, 1]]), bad)


@pytest.mark.parametrize("value", [0.0, 3.0])
def test_no_empty_band(value: float) -> None:
    f = np.full((3, 3), value)
    with pytest.raises(ValueError):
        decompose(f, f)


def test_figure_data() -> None:
    path = Path(__file__).resolve().parents[1] / "report/traces/push_components.csv"
    with path.open(newline="") as csvfile:
        rows = list(csv.DictReader(csvfile))
    scores = {(r["split"], r["task"], r["method"]): r for r in rows}
    assert len(scores) == len(rows) == 24
    for split in ("validation", "test"):
        for task in TASKS:
            a, b = [scores[split, task, name] for name in ("released", "selected")]
            assert (a["frames"], a["strong_frames"]) == (b["frames"], b["strong_frames"])
            ratio = int(a["strong_frames"]) / int(a["frames"])
            assert 0 < ratio < 1
            for row in (a, b):
                for key in ("component_N", "magnitude_N"):
                    x = ratio * float(row[f"strong_{key}"]) + (1 - ratio) * float(row[f"weak_{key}"])
                    assert x == pytest.approx(float(row[key]), abs=2e-10)

    def differences(key: str) -> list[float]:
        return [float(scores["test", t, "selected"][key]) - float(scores["test", t, "released"][key]) for t in TASKS]

    assert max(differences("strong_component_N")) < 0
    assert max(differences("weak_component_N")) < 0
    assert min(differences("weak_magnitude_N")) > 0
    assert sum(v < 0 for v in differences("strong_magnitude_N")) == 4
    assert fmean(differences("magnitude_N")) == pytest.approx(0.097009235, abs=1e-8)
