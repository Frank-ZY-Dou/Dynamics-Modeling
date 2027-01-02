"""Post-selection seed check, keeping both laws and all fits fixed apart from the tree seed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from force_data import SUITES, primary_error, records
from selected import SELECTION, train


def replicate(suite: str, archive: Path, seeds: list[int]) -> pd.DataFrame:
    training = records(suite)
    tasks = [(part, r) for part in ("validation", "test") for r in records(suite, part)]
    result = []
    for s in seeds:
        reader = train(training, suite, s)
        for part, r in tasks:
            y = reader(r.telemetry)
            if s == 718:
                with np.load(archive / f"{part}_{suite}_{r.task}.npz") as f:
                    np.testing.assert_allclose(y, f[SELECTION[suite]], rtol=0, atol=1e-9)
            result.append((suite, part, r.task, r.active, s, primary_error(suite, y, r.target)))
    return pd.DataFrame(result, columns=["suite", "split", "task", "active", "seed", "mae_N"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("suite", choices=SUITES)
    ap.add_argument("parity", type=int, choices=(0, 1))
    args = ap.parse_args()
    seeds = list(range(718 + args.parity, 728, 2))
    df = replicate(args.suite, args.output, seeds)
    df.to_csv(args.output / f"{args.suite}_seeds_{args.parity}.csv", index=False, mode="x", float_format="%.12g")
