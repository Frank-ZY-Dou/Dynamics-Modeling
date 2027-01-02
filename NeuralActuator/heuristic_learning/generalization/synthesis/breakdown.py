"""Decompose the recorded payload MAE by label and prediction, after scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from channels import HERE

# isort: split
from measure import SPLITS
from splits import FOLDS, ROOT, query


def decompose(y: np.ndarray, estimate: np.ndarray) -> dict:
    if not (y.shape == estimate.shape and y.ndim == 1 and np.all(y >= 0) and np.all(estimate >= 0)):
        raise ValueError("Expected matched nonnegative payload traces")
    active = y > 0
    miss = active & (estimate == 0)
    positive = active & ~miss
    error = np.abs(y - estimate)
    return dict(
        loaded=int(active.sum()),
        zero_readings=int(miss.sum()),
        reference_N=y[active].mean(),
        estimate_N=estimate[active].mean(),
        positive_mean_N=estimate[positive].mean() if positive.any() else np.nan,
        zero_contribution_N=error[miss].sum() / len(y),
        positive_contribution_N=error[positive].sum() / len(y),
        unloaded_contribution_N=error[~active].sum() / len(y),
    )


def report(work: Path) -> pd.DataFrame:
    records = []
    df = pd.read_csv(work / "tables" / "trials.csv")
    df = df[(df.suite == "weight_all") & (df.active & df.method.isin(["weight", "anchor", "weight_instant"]))]
    for row in df.itertuples():
        if row.fold not in FOLDS or row.split not in SPLITS:
            raise ValueError("Unexpected fold")
        path = ROOT / query(row.fold, row.split)[row.task]
        y = -pd.read_csv(path)["force_z"].to_numpy(float)[:-1]
        y[y == 999] = 0
        stage = "scored" if row.method == "anchor" else "bounded"
        with np.load(work / stage / row.fold / f"{row.split}.npz", allow_pickle=False) as z:
            p = -z[row.method + "__" + row.task][:, 2]
        stats = decompose(y, p)
        np.testing.assert_allclose(
            sum(v for k, v in stats.items() if k.endswith("contribution_N")), row.mae_N, atol=1e-9, rtol=0
        )
        records.append(
            dict(
                split=row.split,
                fold=row.fold,
                task=row.task,
                method=row.method,
                frames=row.frames,
                mae_N=row.mae_N,
                **stats,
            )
        )
    result = pd.DataFrame(records)
    if len(result.set_index(["split", "task", "method"], verify_integrity=True)) != 42:
        raise ValueError("Missing trials")
    return result.sort_values(["split", "fold", "task", "method"]).reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    opt = parser.parse_args()
    output = report(opt.work)
    output.to_csv(opt.work / "payload.csv", index=False, float_format="%.12g")
    if (HERE / "payload.csv").is_file():
        pd.testing.assert_frame_equal(pd.read_csv(HERE / "payload.csv"), output, atol=1e-8, rtol=1e-9)
