#!/usr/bin/env python3
"""Chases under World Chase Tag rules between two robots steered by fixed rules: the baseline of step 4.

    python humanoid/match.py --moves RESULTS/moves.json --out DIR [--chases 16] [--workers 16] [--doors all|none]
                             [--start plate|inside] [--seconds 30] [--radius 0.30] [--policy DIR] [--video]

Rules, as far as they carry over to robots (https://www.worldchasetag.com/the-rulebook):
  - the chaser starts on the Starter Plate (`--start inside`: on the floor north of the Frontline, a test, not a rule);
    the evader starts where it chooses, here one of a few roomy places at least 4 m from the chaser on foot, by the
    chase's number;
  - a chase lasts 30 s (`--seconds`; WCT has 20 s, for people three times as fast); the chaser wins it with a touch,
    the evader by not being touched.  WCT asks for a hand; this policy does not reach out, so any contact counts, and
    whether an arm made it is recorded;
  - a robot that falls loses the chase (people get up again; this policy does not).
Every chase is kept (states at 25 Hz), and for a fall the arena parts the robot touched in its last second.

Both robots run the same policy and plan on the same map: the floor, and the moves over platforms that moves.py
measured to work at least 3 times in 4 (navigate.py; `--doors none` leaves them out).  The chaser goes for the evader;
the evader makes for the place where its lead over the chaser is largest.  Neither the rules nor the strategies are
tuned: this is the floor that a language model has to beat.
"""
import argparse
import json
import math
import multiprocessing
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

import navigate
import render
import svm
import terrain
from chase import touching

HERE = Path(__file__).resolve().parent
ARENA = HERE.parent / "arena" / "wct_quad.xml"
CHASER, EVADER = "chaser", "evader"
THINK_EVERY, DOWN, APART = 10, 0.45, 4.0         # control steps between decisions; fallen below; metres on foot
# Where the evader may start: open floor with room around it, spread over the arena (version 3).
EVADER_STARTS = ((-2.65, 0.20), (0.00, -1.60), (2.75, -2.00), (-4.40, 1.70), (2.60, 2.60), (4.90, 1.00),
                 (-2.70, 2.70), (-0.10, 0.10), (1.80, -0.60), (-4.80, -0.80))
STARTS = {"plate": (0.08, -6.23, 90.0), "inside": (0.30, -2.60, 90.0)}


class Evader:
    """Make for the place where the lead over the chaser is greatest, and keep to it while it stays good."""

    def __init__(self, floor, rng):
        cells = floor.cells[(floor.cells % 3 == 0).all(axis=1)]
        self.cells = cells[floor.room[tuple(cells.T)] > 0.6]
        self.rng, self.goal, self.until = rng, None, -1

    def where(self, floor, step, me, other):
        """The goal, a point on the floor; thought about again at most every 0.4 s."""
        if self.goal is not None and step < self.until:
            return floor.point(self.goal)
        mine, theirs = floor.reach(*me), floor.reach(*other)
        i, j = self.cells.T
        own, his = mine[i, j], theirs[i, j]
        both = np.isfinite(own) & np.isfinite(his)
        own, his = np.where(both, own, 1e3), np.where(both, his, 0.0)
        score = np.where(both, np.minimum(his - own, 3.0) + 0.35 * np.minimum(his, 10.0) - 0.15 * np.minimum(own, 20.0),
                         -np.inf)
        best = int(np.argmax(score + self.rng.uniform(0, 0.05, len(score))))
        if self.goal is not None:
            here = np.flatnonzero((self.cells == self.goal).all(axis=1))
            stale = not len(here) or mine[self.goal] < 0.6 or theirs[self.goal] - mine[self.goal] < 0.5
            if not stale and score[best] < score[here[0]] + 0.8:
                self.until = step + 2 * THINK_EVERY
                return floor.point(self.goal)
        self.goal, self.until = tuple(int(v) for v in self.cells[best]), step + 2 * THINK_EVERY
        return floor.point(self.goal)


def touched(world, name, floor_geom):
    """Names of the arena parts that robot `name` touches now."""
    model, data, out = world.model, world.data, set()
    group = svm.FIRST_ROBOT_GROUP + list(world.pilots).index(name)
    for a, b in np.asarray(data.contact.geom[: data.ncon]).reshape(-1, 2).tolist():
        for mine, other in ((a, b), (b, a)):
            if model.geom_group[mine] == group and model.geom_group[other] == svm.TERRAIN_GROUP and other != floor_geom:
                out.add(model.geom(other).name)
    return out


def play(release, moves, seed, doors_wanted, start, radius, seconds):
    """One chase.  Returns (summary, world, the states at 25 Hz)."""
    world, _ = svm.build(release, ARENA, (CHASER, EVADER), "training")
    parts, pipes = terrain.arena(world.model, (CHASER, EVADER))
    doors = navigate.doors_from(moves, parts) if doors_wanted == "all" else []
    floor = navigate.ArenaMap(parts, doors, radius=radius, tubes=pipes)
    rng = np.random.default_rng(seed)
    cx, cy, cyaw = STARTS[start]
    apart = floor.reach(cx, cy)
    roomy = [p for p in EVADER_STARTS if floor.room[floor.index(*p)] > 0.5 and math.dist(floor.point(floor.index(*p)), p) < 0.1
             and APART <= apart[floor.index(*p)] < np.inf]
    if not roomy:
        raise ValueError("no place for the evader to start")
    ex, ey = roomy[seed % len(roomy)]
    world.place(CHASER, cx, cy, math.radians(cyaw), z=0.30 if start == "plate" else 0.0, seed=10 * seed)
    world.place(EVADER, ex, ey, rng.uniform(-math.pi, math.pi), seed=10 * seed + 1)
    world.settle()
    drivers = {CHASER: navigate.Driver(floor), EVADER: navigate.Driver(floor)}
    evader_mind = Evader(floor, rng)
    down, states, walked, bumps = dict.fromkeys(drivers, 0), [], dict.fromkeys(drivers, 0.0), 0
    outcome, gap, steps = None, math.inf, round(seconds / world.dt)
    floor_geom, recent = world.model.geom("floor").id, {name: [] for name in drivers}
    began = time.perf_counter()
    for step in range(steps):
        pose = {name: world.pose(name) for name in drivers}
        here = {name: (float(p[0]), float(p[1])) for name, p in pose.items()}
        speed = {name: world.speed(name) for name in drivers}
        goal = {CHASER: here[EVADER], EVADER: evader_mind.where(floor, step, here[EVADER], here[CHASER])}
        commands = {name: drivers[name].command(step, pose[name], speed[name], goal[name]) for name in drivers}
        world.step(commands)
        if step % 2 == 0:
            states.append(world.data.qpos.copy())
        gap = min(gap, math.dist(here[CHASER], here[EVADER]))
        for name in drivers:
            x, y, z = world.pose(name)[:3]
            walked[name] += math.dist(here[name], (x, y))
            down[name] = down[name] + 1 if z < DOWN else 0
            recent[name] = (recent[name] + [touched(world, name, floor_geom)])[-50:]
        arm = touching(world)
        if arm is not None:
            outcome = ("tag", round((step + 1) * world.dt, 2))
            bumps = int(not arm)
            break
        fallen = [name for name in drivers if down[name] > 25]
        if fallen:
            outcome = (f"{fallen[0]} fell", round((step + 1) * world.dt, 2))
            break
    simulated = (step + 1) * world.dt
    outcome = outcome or ("evaded", round(simulated, 2))
    used = {name: [e["where"] for e in d.log if e["what"] == "over"] for name, d in drivers.items()}
    ends = {name: [round(float(v), 2) for v in world.pose(name)[:3]] for name in drivers}
    summary = {"seed": seed, "start": start, "doors": len(floor.doors), "evader_start": [ex, ey],
               "outcome": outcome[0], "seconds": outcome[1], "closest_m": round(gap, 2), "ends": ends,
               "touched_last_second": {n: sorted(set().union(*recent[n])) for n in drivers},
               "room_at_end": {n: round(float(floor.room[floor.index(*ends[n][:2])]), 2) for n in drivers},
               "walked_m": {k: round(v, 1) for k, v in walked.items()}, "body_tag": bool(bumps), "doors_used": used,
               "stuck": {n: sum(e["what"] == "stuck" for e in d.log) for n, d in drivers.items()},
               "missed": {n: sum(e["what"] == "missed" for e in d.log) for n, d in drivers.items()},
               "real_time_factor": round(simulated / (time.perf_counter() - began), 2)}
    return summary, world, np.array(states)


def chase_job(job):
    assets, policy, moves, seed, doors, start, radius, seconds, out, label = job
    try:
        summary, world, states = play(svm.Release(assets, policy), moves, seed, doors, start, radius, seconds)
        stem = Path(out) / f"{label}_seed{seed}"
        if seed == 0:
            mujoco.mj_saveModel(world.model, str(Path(out) / f"{label}.mjb"))
        np.savez_compressed(f"{stem}.npz", qpos=states.astype(np.float32), fps=25)
        return summary
    except Exception:
        return {"seed": seed, "error": traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--moves", required=True, help="moves.json written by moves.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--chases", type=int, default=16)
    parser.add_argument("--doors", choices=("all", "none"), default="all")
    parser.add_argument("--start", choices=tuple(STARTS), default="plate")
    parser.add_argument("--seconds", type=float, default=30.0, help="WCT has 20 s; this robot runs at about a third of a "
                        "person's speed, and from the Starter Plate 30 s give an even game (job 2272891)")
    parser.add_argument("--radius", type=float, default=0.30, help="metres a robot keeps from obstacles on its way")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--video", action="store_true", help="film the chase of seed 0")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"match_{args.doors}_{args.start}_{args.seconds:g}s"
    jobs = [(args.assets, args.policy, args.moves, seed, args.doors, args.start, args.radius, args.seconds, str(out), stem)
            for seed in range(args.chases)]
    with multiprocessing.get_context("spawn").Pool(min(args.workers, args.chases)) as pool:
        rows = pool.map(chase_job, jobs, chunksize=1)
    label = f"doors {args.doors}, start {args.start}, {args.seconds:g} s, radius {args.radius}"
    (out / f"{stem}.json").write_text(json.dumps(rows, indent=1))
    good = [r for r in rows if "error" not in r]
    print(f"\n== match, {label}: {len(good)} of {len(rows)} ran")
    print(f"  {'seed':>4}{'evader at':>16}{'outcome':>16}{'s':>7}{'closest':>9}{'run c/e m':>12}"
          f"{'stuck c/e':>11}{'missed c/e':>12}   doors used by the chaser | the evader")
    for r in good:
        print(f"  {r['seed']:>4}{str(tuple(r['evader_start'])):>16}{r['outcome'] + (' body' if r['body_tag'] else ''):>16}"
              f"{r['seconds']:>7.1f}{r['closest_m']:>9.2f}{r['walked_m'][CHASER]:>6.1f}/{r['walked_m'][EVADER]:<5.1f}"
              f"{r['stuck'][CHASER]:>6}/{r['stuck'][EVADER]:<4}{r['missed'][CHASER]:>7}/{r['missed'][EVADER]:<4}"
              f"   {', '.join(r['doors_used'][CHASER]) or '-'} | {', '.join(r['doors_used'][EVADER]) or '-'}")
        if r["outcome"].endswith("fell"):
            who = r["outcome"].split()[0]
            print(f"  {'':>20}{who} fell at {tuple(r['ends'][who][:2])}, {r['room_at_end'][who]:.2f} m from the nearest "
                  f"part; touched in its last second: {', '.join(r['touched_last_second'][who]) or 'nothing'}")
    if good:
        tags = [r for r in good if r["outcome"] == "tag"]
        falls = [r for r in good if r["outcome"].endswith("fell")]
        print(f"  tags {len(tags)}/{len(good)}" + (f", median {np.median([r['seconds'] for r in tags]):.1f} s" if tags else "")
              + f"; falls {len(falls)}; doors crossed {sum(len(v) for r in good for v in r['doors_used'].values())}")
    for r in rows:
        if "error" in r:
            print(r["error"])
            break
    if args.video and good and good[0]["seed"] == 0:
        try:
            render.film(out / f"{stem}.mjb", np.load(out / f"{stem}_seed0.npz")["qpos"], out / f"{stem}_seed0",
                        workers=args.workers)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            print("== match: the film failed")
            return 1
    print(f"== match, {label}: {'PASS' if len(good) == len(rows) else 'ERROR'} (ran without errors: {len(good)}/{len(rows)}; "
          "outcomes are measured, not judged)")
    return 0 if len(good) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
