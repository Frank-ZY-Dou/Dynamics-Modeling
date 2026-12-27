#!/usr/bin/env python3
"""A snapshot whose policy is the mean of the policies of several snapshots, of one run or of runs from the same start.

    python training/average_snapshots.py OUT SNAPSHOT_DIR SNAPSHOT_DIR ...

The critic and the world model are those of the last one.  `svm train --runner.init-from OUT` goes on from it.
Runs in the environment of SVM's repository.
"""
import shutil
import sys
from pathlib import Path

import torch


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    out, snapshots = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    out.mkdir(parents=True, exist_ok=True)
    for file in snapshots[-1].iterdir():
        shutil.copy(file, out / file.name)
    actors = [torch.load(s / "actor.pt", map_location="cpu", weights_only=False) for s in snapshots]
    last = actors[-1]
    if any(a.keys() != last.keys() for a in actors):
        raise SystemExit("the snapshots are of different networks")
    mean = type(last)((k, torch.stack([a[k].double() for a in actors]).mean(0).to(v.dtype)
                       if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in last.items())
    torch.save(mean, out / "actor.pt")


if __name__ == "__main__":
    main()
