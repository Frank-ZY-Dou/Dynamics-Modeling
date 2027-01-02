"""Rebuild the two equation searches and verify the archived outcomes without an LLM."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import audit_search
import guided
import lock
import origin
import score_programs
import verify_bounds
from channels import HERE, crossfit
from inner import cache, summarize

# isort: split
from splits import FOLDS


def prepare(work: Path, fold: str) -> None:
    crossfit(fold, work / "channels")
    origin.add(work / "channels", work / "informed/channels", fold)


def recover(work: Path, fold: str) -> None:
    ordinary = json.loads((HERE / "programs.json").read_text())
    mechanical = json.loads((HERE / "guided.json").read_text())
    if set(ordinary) != set(FOLDS) or set(mechanical) != set(FOLDS):
        raise ValueError("Missing or extraneous fold")
    lock.check(work / "channels", fold, ordinary[fold])
    case = mechanical[fold]
    if guided.choose(fold, case["history"]) != case:
        raise ValueError("Guided choice differs")
    data = cache(work / "informed/channels", fold)
    for item in case["history"]:
        if item["score"] is None:
            raise ValueError("The archived trajectories have no invalid rounds")
        error, diagnostic = summarize(item["program"]["code"], data)
        if diagnostic != item["feedback"] or abs(error - item["score"]) > 1e-9:
            raise ValueError("Guided search feedback differs")
    print(fold, "inner feedback and selection reproduced", flush=True)


def evaluate(work: Path, fold: str) -> None:
    score_programs.evaluate(fold, work / "scored", work / "channels", HERE / "programs.json")
    verify_bounds.audit(fold, work / "channels", work / "scored", work / "bounded")
    guided.score(fold, work / "informed", HERE / "guided.json", work / "bounded")


def replay(work: Path, processes: int) -> None:
    import pandas as pd

    work.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=processes) as pool:
        # Keep the two inner searches separate from outer evaluation, even across folds.
        for phase in (prepare, recover, evaluate):
            list(pool.map(partial(phase, work), FOLDS))
    audit_search.run(work, work / "tables", None)
    expected = HERE / "results"
    found = work / "tables"
    if {p.name for p in found.iterdir()} != {p.name for p in expected.glob("*.csv")}:
        raise ValueError("Wrong set of tables")
    for src in sorted(expected.glob("*.csv")):
        rebuilt = pd.read_csv(found / src.name)
        pd.testing.assert_frame_equal(pd.read_csv(src), rebuilt, atol=1e-8, rtol=1e-9)
        print(src.name, len(rebuilt), "rows verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="A new directory for all intermediate products")
    parser.add_argument("--jobs", type=int, choices=range(1, len(FOLDS) + 1), default=1)
    args = parser.parse_args()
    replay(args.work, args.jobs)
