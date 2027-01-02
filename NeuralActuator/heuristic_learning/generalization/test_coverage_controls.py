"""Unit and recording-level checks on the post hoc training-count controls."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from coverage_controls import balanced, floor, stratum
from splits import FOLDS, ROOT, group, query, retained, suite_of, training

# isort: split
from force_data import LOAD, PUSH, load_trial


@pytest.fixture(scope="module")
def pools() -> dict:
    return {PUSH: retained("all_push"), LOAD: retained("all_load")}


@pytest.mark.parametrize("fold", FOLDS)
def test_training_budget(fold: str, pools: dict) -> None:
    rows = pools[suite_of(fold)]
    expected = training(fold)
    signatures = set()
    for offset in range(8):
        subset = balanced(rows, fold, offset)
        keys = {(r.task, r.repeat) for r in subset}
        assert len(keys) == len(expected) == len(subset)
        assert Counter(stratum(r.task) for r in subset) == Counter(map(stratum, expected.values()))
        assert {r.task for r in rows} == {r.task for r in subset}
        assert any(group(r.task) == fold for r in subset)
        if suite_of(fold) == PUSH:
            assert sum(r.active for r in subset) == 32
            assert all((r.task + "_ref", r.repeat) in keys for r in subset if r.active)
        else:
            assert sum(not r.active for r in subset) == 16
        signatures.add(frozenset(keys))
    assert len(signatures) == 8


@pytest.mark.parametrize("fold", FOLDS[3:])
def test_unseen_load_bound(fold: str) -> None:
    levels = np.array([-g * 0.0098 for g in (0, 200, 300, 400, 500) if f"{g}g" != fold])
    for split in ["test", "validation"]:
        for task, path in query(fold, split).items():
            r = load_trial(task, ROOT / path)
            fraction = np.mean(r.target[:, 2] != 0)
            assert floor(r, levels) == pytest.approx(0.98 * fraction, abs=1e-8)
