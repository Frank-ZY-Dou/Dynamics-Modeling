#!/usr/bin/env python3
"""What a controller can do with ground that goes up and down: ledges to climb and to drop off, stairs, ramps, gates, and low passages.

    python humanoid/ground.py --policy DIR [--data data/NAME] [--trials 24] [--workers 16]

One robot alone goes straight at a piece of ground 4 m wide, from 1.5 to 2.5 m before it, up to 0.2 m to a side and turned by up to 6 degrees, at the gait that the driver would use there
(navigate.py).  A trial is done if it stands 0.6 m beyond the foot of the far side within 16 s; a robot is down as in a game (referee.py), its hips counted from the lowest ground around.

    up      a ledge of 0.20 to 0.80 m, over a deck of 2 m, and off it again down a stair of 15 cm steps
    down    up a stair of 15 cm steps, over a deck of 2 m and off a ledge of 0.20 to 0.75 m
    low     a passage 1 m wide and 1.6 m long under a roof of 1.00 to 0.70 m, on hands and knees: only for controllers that know how to crawl (guests.py).  From standing, 0.95 m before it, as
            the driver begins it, until the robot stands on the other side
    stairs, ramps, gates    are told, too, and judge nothing: stairs and ramps are floor, over which the driver takes every robot

`ledges` of motion.json is the result: the highest ledge up and down that was done in at least 9 of 10 trials, all lower ones as well.  The driver takes a robot over no higher one.
`crawl` is the lowest and the highest roof under which it got through as often, and under all in between."""
import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

import navigate
import processes
import svm

UP, DOWN, LOW = (0.20, 0.30, 0.45, 0.60, 0.70, 0.80), (0.20, 0.30, 0.45, 0.60, 0.75), (1.00, 0.90, 0.80, 0.70)
DECK, WIDE, LIMIT, ENOUGH = 2.0, 4.0, 16.0, 0.9
RISER, TREAD = 0.15, 0.30


def stair(at, way, top):
    """Steps that begin at `at` and go up in the direction `way` to a deck of height `top`: [(from, to, height)], the deck's edge."""
    n = max(1, int(round(top / RISER)))
    return [(*sorted((at + way * k * TREAD, at + way * (k + 1) * TREAD)), top * (k + 1) / n) for k in range(n - 1)], at + way * (n - 1) * TREAD


def course(kind, value):
    """(blocks (from, to, height), other boxes, the length) of a piece of ground along x."""
    if kind == "up":
        steps, edge = stair(DECK + (max(1, int(round(value / RISER))) - 1) * TREAD, -1, value)
        return [(0.0, edge, value), *steps], [], DECK + (max(1, int(round(value / RISER))) - 1) * TREAD
    if kind == "down":
        steps, edge = stair(0.0, 1, value)
        return [*steps, (edge, edge + DECK, value)], [], edge + DECK
    if kind == "stairs":
        steps, edge = stair(0.0, 1, value)
        long = 2 * edge + DECK
        return [*steps, (edge, edge + DECK, value), *stair(long, -1, value)[0]], [], long
    if kind == "low":
        posts = [((0.8, s * 0.75, 0.75), (1, 0, 0, 0), (1.6, 0.50, 1.5)) for s in (1, -1)]
        return [], [*posts, ((0.8, 0, (value + 1.5) / 2), (1, 0, 0, 0), (1.6, 1.0, 1.5 - value))], 1.6
    if kind == "gate":
        half, long = 0.65, 0.7
        posts = [((long / 2, s * (half + 0.06), value / 2), (1, 0, 0, 0), (long, 0.12, value)) for s in (1, -1)]
        return [], [*posts, ((long / 2, 0, value + 0.06), (1, 0, 0, 0), (long, 2 * half + 0.24, 0.12))], long
    angle, top = math.radians(value), 0.6
    run, thick = top / math.tan(angle), 0.8
    long, boxes = 2 * run + DECK, []
    for x0, s in ((0.0, 1), (long, -1)):
        middle = x0 + s * (run / 2 + math.sin(angle) * thick / 2), 0, top / 2 - math.cos(angle) * thick / 2
        boxes.append((middle, (math.cos(-s * angle / 2), 0, math.sin(-s * angle / 2), 0), (top / math.sin(angle), WIDE, thick)))
    return [(run, run + DECK, top)], boxes, long


def trial(job):
    """"done", "fell" or "not there" for one trial, or what went wrong."""
    assets, policy, kind, value, gait, seed = job
    try:
        blocks, boxes, long = course(kind, value)
        boxes = [*boxes, *(((a + b) / 2, 0, h / 2, 1, 0, 0, 0, b - a, WIDE, h) for a, b, h in blocks)]
        boxes = np.array([b if len(b) == 10 else (*b[0], *b[1], *b[2]) for b in boxes], float).reshape(-1, 10)
        world, _ = svm.build(svm.Release(assets, policy), svm.boxes_spec(boxes), ("g1",))
        if kind == "ramp":
            run = 0.6 / math.tan(math.radians(value))
            ground = lambda x: float(np.clip(min(x, long - x) / run, 0.0, 1.0) * 0.6)                      # noqa: E731
        else:
            ground = lambda x: max([h for a, b, h in blocks if a <= x <= b], default=0.0)                  # noqa: E731
        rng = np.random.default_rng([seed, 78])
        low_one = kind == "low"
        world.place("g1", -navigate.BEFORE_LOW + rng.uniform(-0.08, 0.08) if low_one else -rng.uniform(1.5, 2.5), rng.uniform(-0.2, 0.2) * (0.4 if low_one else 1.0), math.radians(rng.uniform(-6, 6)), seed=seed)
        world.settle()
        wait, low = 30 + int(rng.integers(0, 12)), 0
        for step in range(wait + round(LIMIT / world.dt)):
            x, y, z, _, upright = world.pose("g1")
            world.step({"g1": svm.STAND if step < wait else svm.WALK if low_one and x > long + navigate.OUT_OF_IT else gait})
            x, y, z, _, upright = world.pose("g1")
            low = low + 1 if z - min(ground(x + d) for d in (-0.6, -0.3, 0.0, 0.3, 0.6)) < 0.45 else 0
            if low >= 25 and not (low_one and x < long + 1.3):
                return "fell"
            if x > long + 0.6 and upright > 0.8 and z > 0.55:
                return "done"
        return "not there"
    except Exception:                                        # noqa: BLE001 - told, not raised
        return traceback.format_exc()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of a policy (policy.onnx and meta.json), in place of the released one")
    parser.add_argument("--data", type=Path, help="its folder in data/: `ledges` is written into its motion.json")
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    # the gaits of the driver: it runs at stairs, ramps, gates and ledges below 55 cm, and walks at higher ones and off every ledge
    pieces = [("up", h, svm.RUN if h < 0.55 else svm.WALK) for h in UP] + [("down", h, svm.WALK) for h in DOWN] \
        + [("stairs", h, svm.RUN) for h in (0.45, 0.75)] + [("ramp", a, svm.RUN) for a in (10, 15, 20)] + [("gate", 1.35, svm.RUN)]
    crawls = args.policy and {"crawl", "parts"} & set(json.loads((Path(args.policy) / "meta.json").read_text()))
    pieces += [("low", h, svm.CRAWL) for h in LOW] if crawls else []
    jobs = [(args.assets, args.policy, *p, seed) for p in pieces for seed in range(args.trials)]
    with processes.pool(args.workers) as pool:
        found = list(pool.map(trial, jobs, chunksize=1))
    if broken := [f for f in found if f not in ("done", "fell", "not there")]:
        raise SystemExit(broken[0])
    told, ledges = {}, {}
    for k, (kind, value, gait) in enumerate(pieces):
        some = found[k * args.trials: (k + 1) * args.trials]
        told[kind, value] = some.count("done")
        print(f"{kind:7s}{value:6.2f}  {some.count('done'):3d} of {args.trials} done, {some.count('fell')} fell", flush=True)
    for way, heights in (("up", UP), ("down", DOWN)):
        ledges[way] = 0.0
        for h in heights:
            if told[way, h] < ENOUGH * args.trials:
                break
            ledges[way] = h
    under = []
    for h in sorted(LOW) if crawls else ():
        if told["low", h] >= ENOUGH * args.trials:
            under = [under[0] if under else h, h]
        elif under:
            break
    print(f"ledges: climbs {ledges['up']:.2f} m, drops off {ledges['down']:.2f} m" + (f"; crawls through under a roof of {under[0]:.2f} to {under[1]:.2f} m" if under else ""))
    if args.data:
        file = args.data / "motion.json"
        table = json.loads(file.read_text())
        table["ledges"] = {**ledges, "trials": args.trials, "done": {f"{kind} {value:g}": n for (kind, value), n in told.items()}}
        table.pop("crawl", None)
        if under:
            table["crawl"] = under
        file.write_text(json.dumps(table) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
