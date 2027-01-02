"""Verify the released tables without opening any experimental recordings."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from endpoints import CONDITIONS, FOLDS, RUNS, SPLITS, endpoints, pool  # noqa:E402
from observations import ROOT, digest  # noqa:E402
from revision import selected  # noqa:E402

D = HERE / "results"


def test_lock_and_budget():
    lock = json.loads((HERE / "lock.json").read_text())
    assert digest(HERE / "archive.json") == lock["archive"]
    for name, sha in lock["files"].items():
        assert digest(ROOT / name) == sha
    history = json.loads((HERE / "archive.json").read_text())
    assert set(history) == {f"{f}_{b}_{i}" for f, b, i in itertools.product(FOLDS, CONDITIONS, RUNS)}
    for rec in history.values():
        assert len(rec["rounds"]) == 4 and rec["chosen"] == selected(rec["rounds"])


def test_balanced_scores():
    trials = pd.read_csv(D / "trials.csv")
    assert len(trials) == 1572
    np.testing.assert_allclose(
        trials.mae_N, trials.loaded_error_contribution + trials.zero_error_contribution, atol=2e-11
    )
    prior = pd.read_csv(HERE.parent / "synthesis" / "results" / "trials.csv")
    keys = ["fold", "split", "task", "method"]
    match = trials[trials.method.isin(["anchor", "mechanical"])].merge(prior, on=keys, validate="1:1")
    assert len(match) == 108
    np.testing.assert_allclose(match.mae_N_x, match.mae_N_y, atol=1e-9, rtol=0)
    pooled = pool(trials)
    table, comparison = endpoints(pooled)
    for name, t in (("pooled", pooled), ("summary", table), ("comparisons", comparison)):
        pd.testing.assert_frame_equal(t, pd.read_csv(D / (name + ".csv")), check_dtype=False, rtol=1e-9, atol=1e-9)


def test_partitions_of_deficit():
    t = pd.read_csv(D / "phases.csv").query('phase=="carrying"')
    s = pd.read_csv(D / "states.csv")
    assert len(t) == 14 and len(s) == 42
    idx = ["fold", "split", "task"]
    summed = s.groupby(idx).sum(numeric_only=True)
    t = t.set_index(idx).sort_index()
    np.testing.assert_allclose(t.deficit, summed.deficit_N, atol=1e-9)
    np.testing.assert_array_equal(summed.frames, t.frames)
    np.testing.assert_allclose(
        t.deficit, t.closed + t.starter + t.history_change + t.j1 + t.j2 + t.j3 + t.j4 + t.positivity, atol=1e-9
    )
    assert set(s.split) == set(SPLITS)


def test_treatment_order_and_vertical_sum():
    c = pd.read_csv(D / "components.csv")
    z = pd.read_csv(D / "projection.csv")
    assert len(c) == len(z) == 24
    np.testing.assert_allclose(c.delta, c.vector + c.gain, atol=1e-10)
    np.testing.assert_allclose(z.z_N, z.filter(regex=r"_j[1-4]$").sum(axis=1), atol=1e-9)
