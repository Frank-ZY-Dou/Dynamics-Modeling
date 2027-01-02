"""Check the table export and the numerical examples in the report."""

import csv
from statistics import fmean

import pytest
from report_tables import ROOT, render, result


def trace(name: str) -> list[dict[str, float]]:
    with (ROOT / "report/traces" / f"{name}.csv").open(encoding="utf-8") as file:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(file)]


def test_report_tables() -> None:
    assert render() == (ROOT / "report/tables.csv").read_text(encoding="utf-8")


def test_duplicate_trial_is_not_a_pair() -> None:
    with pytest.raises(ValueError, match="distinct trials"):
        result("I", "test", "empty", "mN", "scores.csv", "Ours", [{"task": "lift"}] * 2, 2, 0.0)


def test_paired_push() -> None:
    rows = trace("push_z_plus")
    assert rows[528]["time_s"] == pytest.approx(8.976)
    interval = [r for r in rows if 6 <= r["time_s"] <= 11]
    assert fmean(r["sensor_z_N"] for r in interval) == pytest.approx(-4.415, abs=0.0005)
    assert fmean(r["d_z_N"] for r in interval) == pytest.approx(-2.902, abs=0.0005)
    for method, expected in [("na", 0.4938), ("full", 0.4382)]:
        with (ROOT / "force_study/results/trials.csv").open(encoding="utf-8") as file:
            key = "released" if method == "na" else "selected"
            trials = [
                r
                for r in csv.DictReader(file)
                if r["split"] == "test"
                and r["method"] == key
                and r["suite"] == "force_sensor"
                and r["active"] == "True"
            ]
        assert fmean(float(r["primary_N"]) for r in trials) == pytest.approx(expected, abs=0.00005)
        (score,) = (float(r["primary_N"]) for r in trials if r["task"] == "force_z_plus")
        error = fmean(abs(r[f"sensor_{axis}_N"] - r[f"{method}_{axis}_N"]) for r in rows for axis in "xyz")
        assert error == pytest.approx(score, abs=1e-8)


def test_unloaded_replay() -> None:
    rows = trace("replay_x_plus")
    assert fmean(r["mechanical_z_N"] for r in rows) == pytest.approx(-1.6385, abs=1e-4)
    assert fmean(r["leverage_gate"] for r in rows) == pytest.approx(0.898, abs=0.0005)


def test_weight_bound() -> None:
    rows = trace("pick_500g")
    assert sum(r["label_N"] > 0 for r in rows) == 262
    errors = []
    for i in (1, 2):
        for r in rows:
            value, label = r[f"open_{i}_N"], r["label_N"]
            assert value >= 0
            assert r[f"estimate_{i}_N"] == pytest.approx(r[f"gate_{i}"] * value)
            errors.append(max(label - value, 0))
    assert fmean(errors) == pytest.approx(0.499, abs=0.0005)
