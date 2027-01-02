"""Account for all reported decisions without opening any trajectories."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reporting import pool  # noqa: E402

RESULT = HERE / "results"


def test_no_modified_decisions():
    lock = json.loads((HERE / "lock.json").read_text())
    assert lock["archive"] == hashlib.sha256((HERE / "archive.json").read_bytes()).hexdigest()
    a = json.loads((HERE / "archive.json").read_text())
    assert len(a) == 56
    for h in a.values():
        assert len(h["rounds"]) == 4
        assert "stats" in h["rounds"][h["chosen"]]
        for proposal in h["rounds"][1:]:
            assert 1 <= len(proposal["attempts"]) <= 2


def test_exact_counts_and_repeated_fits():
    raw = pd.concat([pd.read_csv(RESULT / f"{s}.csv") for s in ("push", "load")])
    assert len(raw) == 3036
    combined = pool(raw)
    assert len(combined.groupby(["fold", "split", "task"])) == 54
    with pytest.raises(ValueError):
        pool(raw.iloc[1:])
    with pytest.raises(ValueError):
        pool(pd.concat([raw, raw.iloc[:1]]))
    key = ["split", "fold", "task", "method"]
    ref = pd.read_csv(RESULT / "pooled.csv").set_index(key, verify_integrity=True).sort_index()
    x = combined.set_index(key, verify_integrity=True).sort_index()
    assert x.index.equals(ref.index)
    for col in ["mae_N", "strong_N", "vertical_N", "above_1N", "abs_strong_bias"]:
        np.testing.assert_allclose(x[col], ref[col], rtol=2e-9, atol=2e-9, equal_nan=True)


def test_joint_and_feature_decompositions():
    t = pd.read_csv(RESULT / "reference.csv")
    assert len(t) == 24 and (~t.active).sum() == 12
    for prefix in ("^from_", "^j[1-4]$"):
        np.testing.assert_allclose(t.filter(regex=prefix).sum(axis=1), t.z, atol=1e-9, rtol=0)
    e = pd.read_csv(RESULT / "effects.csv")
    assert len(e) == 108
    np.testing.assert_allclose(e.start + e.decision + e.estimation, e.end, atol=1e-8, rtol=0)


def test_decomposition_of_label_deficit():
    w = pd.read_csv(RESULT / "load.csv")
    w = w[w.active & w.missing_N.notna()]
    assert len(w) > 700
    np.testing.assert_allclose(w.missing_N + w.open_deficit_N, -w.strong_bias, atol=1e-8, rtol=0)
    np.testing.assert_allclose(w.off_contribution + w.on_contribution, w.mae_N, atol=1e-8, rtol=0)
    assert set(w[w.fold == "500g"].task) == {"pick_place_500g"}


def test_both_directions_and_trial_controls():
    t = pd.read_csv(RESULT / "paired.csv")
    assert set(t.reference) == {"mechanical", "anchor", "blind", "previous", "crossed"}
    assert (t.groupby(["suite", "split", "method"]).size() >= 4).all()
    a = pd.read_csv(RESULT / "summary.csv")
    for _, s in a.groupby(["suite", "split"]):
        q = s.set_index("method")
        for group in ("adaptive", "blind", "previous"):
            for metric in ("active_N", "strong_N", "empty_N"):
                avg = (q.at[f"{group}_0", metric] + q.at[f"{group}_1", metric]) / 2
                assert q.at[group, metric] == pytest.approx(avg, abs=1e-8)


def test_post_hoc_attenuation_limit():
    """Use the two terms of the absolute-value identity on fixed scores only."""
    load = pd.read_csv(RESULT / "load.csv")
    q = load[load.task.eq("pick_place_500g")]
    for split, expected in (("validation", 0.537194), ("test", 0.498843)):
        rows = q[q.split.eq(split)].set_index("method")
        old = rows.loc["mechanical", "mae_N"]
        oracle = rows.loc[["oracle_0", "oracle_1"]]
        bound = (oracle.strong_N - oracle.strong_bias) * oracle.strong_frames / (2 * oracle.frames)
        assert bound.mean() == pytest.approx(expected, abs=1e-6)
        if split == "validation":
            assert bound.min() > old * 0.9
