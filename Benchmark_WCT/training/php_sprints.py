#!/usr/bin/env python3
"""Straight runs, fast ones for a command of their own and plain ones, made with PHP's motion matching.

    cd WORK && PHP_MOTION_DATABASE_DIR=... <php python> training/php_sprints.py --out DATA/sprints --seed 228 [--jobs 16]
    cd WORK && PHP_MOTION_DATABASE_DIR=... <php python> training/php_sprints.py --plain --out DATA/plain --seed 318 [--jobs 16]

SVM's command to run is learned from runs of 2.2 m/s.  Here the motion matcher is asked for 3.2 to 4.2 m/s, and those frames get
command 14, which no policy trained here had before.  Every motion is: stand, sometimes a turn on the spot, a walk or a slower
run; the fast run; then a stop, a turn, a bend while running, a slower run or a walk.

    sprints, sprintl, sprintx      0.8 to 2 s, 2 to 5 s and 5 to 9 s of the fast run
    sprintsq, sprintlq, sprintxq   the same, played 1.08 times as fast

With --plain the run is SVM's own, at 2.2 m/s under its command, and nothing stands in the way:

    runplains, runplainl, runplainx   0.8 to 2 s, 2 to 5 s and 5 to 9 s of it

These are needed once many clips run over platforms.  If a run always leads to a platform, the policy learns to leap after some
steps even on empty floor.

The run is always straight: a bend that the command does not name is one that the policy cannot know of, and it learns to
drift.  Runs like php_moves.py, with the Python of PHP's motion-matching environment; `make_clips.py --sprints` turns the motions
into clips.
"""
import sys
from pathlib import Path

import numpy as np

import php_moves as moves
from php_moves import RUN, RUNNING, WALK, WALKING, leg, stand, turn

SPRINT = 14


def before(rng, plain=False):
    draw = rng.random()
    if draw < 0.45:
        return [stand(1.0)]
    if draw < 0.65:
        return [stand(1.0), turn(rng), stand(float(rng.uniform(0.1, 0.5)))]
    if draw < 0.85 and not plain:
        return [stand(1.0), leg(RUNNING, RUN, float(rng.uniform(0.5, 1.4)))]
    return [stand(1.0), leg(WALKING, WALK, float(rng.uniform(0.5, 1.2)))]


def bend(rng):
    """A run that turns at 45 or 90 degrees per second, under SVM's commands 7 to 10, and goes on straight."""
    left, sharp = rng.random() < 0.5, rng.random() < 0.5
    seconds = float(rng.uniform(0.7, 1.4))
    command = RUN + (2 if sharp else 1) + (0 if left else 2)
    angle = (90.0 if sharp else 45.0) * seconds * (1 if left else -1)
    return [leg(RUNNING, command, seconds, angle), leg(RUNNING, RUN, 0.6), stand(1.8)]


def after(rng):
    draw = rng.random()
    if draw < 0.35:
        return [stand(2.0)]
    if draw < 0.5:
        return [stand(0.6), turn(rng, (90.0, 135.0, 180.0)), stand(1.2)]
    if draw < 0.75:
        return bend(rng)
    if draw < 0.9:
        return [leg(RUNNING, RUN, float(rng.uniform(0.5, 1.2))), stand(1.8)]
    return [leg(WALKING, WALK, float(rng.uniform(0.6, 1.2))), stand(1.5)]


def sprint(least, most):
    def make(rng):
        first, seconds = before(rng), float(rng.uniform(least, most))
        return [*first, leg(float(rng.uniform(3.2, 4.2)), SPRINT, seconds), *after(rng)]
    return make


GROUPS = {"sprints": (sprint(0.8, 2.0), 140, 1.0), "sprintl": (sprint(2.0, 5.0), 100, 1.0), "sprintx": (sprint(5.0, 9.0), 70, 1.0),
          "sprintsq": (sprint(0.8, 2.0), 80, 1.08), "sprintlq": (sprint(2.0, 5.0), 70, 1.08), "sprintxq": (sprint(5.0, 9.0), 50, 1.08)}


def run(least, most):
    def make(rng):
        first, seconds = before(rng, plain=True), float(rng.uniform(least, most))
        return [*first, leg(RUNNING, RUN, seconds), *after(rng)]
    return make


PLAIN = {"runplains": (run(0.8, 2.0), 60, 1.0), "runplainl": (run(2.0, 5.0), 100, 1.0), "runplainx": (run(5.0, 9.0), 140, 1.0)}


def longest(on):
    """First and last frame of the longest stretch in which `on` holds."""
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    start, stop = max(zip(edges[::2], edges[1::2]), key=lambda pair: pair[1] - pair[0])
    return start, stop - 1


def report(folder):
    """How fast the motions are in their longest straight run, and how straight."""
    print(f"  {'group':<10}{'clips':>6}{'best half second':>18}{'from 1 s on':>13}   medians in m/s{'turned, 90 % of clips':>25}")
    for name in moves.GROUPS:
        best, later, turned = [], [], []
        for path in sorted(folder.glob(f"{name}__*.npz")):
            with np.load(path, allow_pickle=False) as clip:
                speed = np.linalg.norm(clip["root_lin_vel_w"][:, :2], axis=1)
                first, last = longest(clip["vel_cmd"][:, SPRINT if name in GROUPS else RUN] > 0.5)
                yaw = moves.heading(clip["root_quat_w"].astype(float))
            best.append(np.convolve(speed, np.ones(25) / 25, "valid").max())
            turned.append(abs(np.degrees(yaw[last] - yaw[first])))
            if last > first + 60:
                later.append(speed[first + 50:last - 4].mean())
        if best:
            print(f"  {name:<10}{len(best):>6}{np.median(best):>18.2f}{np.median(later) if later else float('nan'):>13.2f}"
                  f"{np.quantile(turned, 0.9):>36.0f} degrees")


if __name__ == "__main__":
    plain = "--plain" in sys.argv
    if plain:
        sys.argv.remove("--plain")
    moves.GROUPS, moves.report = PLAIN if plain else GROUPS, report
    sys.exit(moves.main())
