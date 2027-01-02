"""Check omission boundaries, information available at inference and paired reductions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from measure import metrics, verify
from splits import FOLDS, ROOT, SEEDS, group, query, recipe, suite_of, training
from summarize import contrasts
from telemetry import inputs, sample

# isort: split
import evaluate_actuator as ev
from force_data import LOAD, PUSH, Signals, Trial
from protocol import configuration


@pytest.mark.parametrize("fold", FOLDS)
def test_lists_and_seeds(fold: str) -> None:
    kept = training(fold)
    assert set(kept) <= set(configuration(suite_of(fold))["datasets"])
    assert len(kept) == len(set(kept.values())) * 8
    assert not any(group(label) == fold for label in kept.values())
    for seed in SEEDS:
        c = recipe(fold, seed)
        assert (c["epochs"], c["lr_decay_epochs"], c["seed"]) == (10000, 10000, seed)
        assert not c["test_datasets"] and not c["train_eval_datasets"] and c["eval_interval"] == 0
        assert set(c["datasets"]) == set(kept)
        assert not (set(c["val_datasets"]) & {p for n, p in query(fold, "validation").items() if group(n) == fold})
    for split in ("validation", "test"):
        tasks = query(fold, split)
        assert {Path(p).parent.name for p in tasks.values()} == {split}
        assert len(tasks) == (3 if fold == "500g" else 4)
        if suite_of(fold) == PUSH:
            assert len({k.removesuffix("_ref") for k in tasks}) == 2
            assert {group(label) for label in tasks} == {fold}
        else:
            assert len([k for k in tasks if k.endswith("_no_force")]) == 2
            assert all((k in kept.values()) == k.endswith("_no_force") for k in tasks)


def test_training_history_no_wrap_or_future() -> None:
    first = np.array([0, 3, 7])
    sizes = np.array([3, 4, 19])
    rng = np.random.default_rng(0)
    checked = set()
    for _ in range(10):
        slots, t = sample(first, sizes, rng)
        for i, block in zip(t, slots, strict=True):
            checked.add(i)
            start = first[first <= i][-1]
            stop = np.arange(i - 8, i + 1)
            np.testing.assert_array_equal(block, np.where(stop < start, 0, stop + 1))
    assert checked == set(range(26))


def test_telemetry_does_not_consume_force_or_future(tmp_path: Path) -> None:
    path = ROOT / next(iter(training("x")))
    x, y = inputs(path)
    truth = pd.read_csv(path)
    truth[["force_x", "force_y", "force_z"]] = 42.0
    new = tmp_path / "changed.csv"
    truth.to_csv(new, index=False)
    z, other = inputs(new)
    np.testing.assert_array_equal(z, x)
    assert not np.array_equal(y, other)
    t = len(truth) // 2
    truth.loc[t + 1 :, "current1"] += 170
    truth.to_csv(new, index=False)
    z, _ = inputs(new)
    np.testing.assert_array_equal(x[: t + 1], z[: t + 1])
    assert np.any(z[t + 1 :] != x[t + 1 :])
    raw = ev.load_csv_data(str(path))
    official = ev.build_features(
        raw["goal_positions"][t],
        raw["positions"][t],
        raw["aperture"][t] * 1000,
        raw["currents"][t],
        raw["velocities"][t],
        raw["volts"][t],
        raw["temps"][t],
        raw["goal_aperture"][t],
    )
    np.testing.assert_array_equal(x[t], official.astype(np.float32))


def test_wrong_receipt_rejected_before_loading(tmp_path: Path) -> None:
    (tmp_path / "x.pkl").write_bytes(b"never unpickle this fixture")
    (tmp_path / "x.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        verify(tmp_path, "x", 0, "telemetry")


def test_timing_and_error_units() -> None:
    label = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    fake = Trial("fake", 1, Signals(np.zeros((2, 5)), np.zeros((2, 5))), label)
    pred = np.zeros_like(label)
    assert metrics(PUSH, fake, pred)["mae_N"] == 0.5
    assert metrics(LOAD, fake, pred)["mae_N"] == 1.5
    assert metrics(LOAD, fake, pred)["strong_N"] == 3.0
    assert metrics(PUSH, fake, pred)["magnitude_N"] == 1.5
    with pytest.raises(ValueError):
        metrics(LOAD, fake, pred[:-1])
    with pytest.raises(ValueError):
        metrics(PUSH, fake, pred + np.nan)


def test_500g_counts_once_and_empty_controls_are_separate() -> None:
    rows = []
    for split in ("validation", "test"):
        for fold in FOLDS:
            for task in query(fold, split):
                live = not task.endswith(("_ref", "no_force"))
                for m in ["fixed", "nested", "alternative", "telemetry"]:
                    error = 1.0 if m == "telemetry" else 3.0 * (fold == "500g")
                    if not live:
                        error = 0.02 if m == "nested" else 0.0
                    rows.append(
                        {
                            "suite": suite_of(fold),
                            "fold": fold,
                            "split": split,
                            "task": task,
                            "method": m,
                            "active": live,
                            "seed": 0 if m == "telemetry" else 718,
                            "mae_N": error,
                            "magnitude_N": error,
                            "strong_N": error if live else None,
                        }
                    )
    _, test, drop = contrasts(pd.DataFrame(rows), "telemetry")
    test = test[(test["round"] == "mean") & (test.split == "test") & (test.suite == LOAD)].set_index("rule")
    assert test.loc["fixed", "rule_N"] == pytest.approx(3 / 7)
    assert test.loc["fixed", "rule_group_N"] == pytest.approx(3 / 4)
    assert test.loc["fixed", "lower"] == 6
    assert test.loc["fixed", "meets_on_split"]
    assert not test.loc["nested", "meets_on_split"]
    assert np.all(drop[drop.exclude == "500g"].delta_N == -1.0)
