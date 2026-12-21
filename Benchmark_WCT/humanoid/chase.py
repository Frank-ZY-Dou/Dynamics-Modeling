#!/usr/bin/env python3
"""Two G1s in one arena, one chasing and one fleeing, steered by simple rules.

    python humanoid/chase.py --arena arena/wct_quad.xml --out DIR [--games 8] [--workers 8] [--video] [--policy DIR]

Both robots run the same policy and take only what a language model could send them later: stand, walk or run, and
turn by 45 or 90 degrees per second.  They stay on the floor and go round the obstacles, so both start in the largest
floor region of the WCT arena.  A robot that gets stuck runs a sharp turn away from what it stands at, which the
policy does from any distance (job 2272672).  This is a check that two robots live in one world, not a contest: the
rules below are not tuned.

A game ends with a tag, a fall, or after --seconds.  A tag here is any contact between the two robots; whether the
chaser touched with an arm (rulebook 2.1.1-2.1.2) is recorded with it.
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

import render
import svm
import terrain

HERE = Path(__file__).resolve().parent
CHASER, EVADER = "chaser", "evader"
# (x, y, yaw in degrees) on open floor, by arena; the chaser waits HEAD_START seconds.
STARTS = {
    "wct_quad": {CHASER: (0.3, -2.6, 180.0), EVADER: (-2.65, 0.2, 90.0)},
    "flat_12": {CHASER: (0.0, -4.5, 90.0), EVADER: (0.0, -1.5, 90.0)},
}
HEAD_START = 1.0
THINK_EVERY = 10                 # control steps between two decisions: 5 Hz
ARM = ("shoulder", "elbow", "wrist", "hand")
STUCK_AFTER, ESCAPE_FOR = 40, 75  # control steps


def steer(floor, position, yaw, goal):
    """The command that takes a robot at `position` towards `goal`, a point it can walk straight to."""
    distance = math.dist(position, goal)
    if distance < 0.25:
        return svm.STAND
    turn = math.atan2(goal[1] - position[1], goal[0] - position[0]) - yaw
    turn = math.atan2(math.sin(turn), math.cos(turn))
    # Running turns need about 1.5 m, so a robot runs only on a clear straight and walks round corners.
    ahead = (position[0] + 1.5 * math.cos(yaw), position[1] + 1.5 * math.sin(yaw))
    gait = svm.RUN if abs(turn) < 0.5 and distance > 1.2 and floor.sees(position, ahead) else svm.WALK
    if abs(turn) > 0.65:
        return gait + (svm.LEFT_90 if turn > 0 else svm.RIGHT_90)
    if abs(turn) > 0.14:
        return gait + (svm.LEFT_45 if turn > 0 else svm.RIGHT_45)
    return gait


def next_point(floor, route):
    """The farthest point of a route that can be reached in a straight line, at most 2.5 m away."""
    best = route[min(1, len(route) - 1)]
    for point in route[1:]:
        if math.dist(route[0], point) > 2.5 or not floor.sees(route[0], point):
            break
        best = point
    return best


def way_out(floor, x, y, yaw):
    """The command that takes a stuck robot away from what it stands at."""
    side = floor.side_of_obstacle(x, y, yaw)
    return svm.RUN + (svm.LEFT_90 if -2.4 < side < -0.9 else svm.RIGHT_90)


class Chase:
    """Walk the shortest way to the other robot."""

    def decide(self, floor, me, yaw, other):
        route = floor.route(floor.field(*other), *me)
        if len(route) < 3:
            return steer(floor, me, yaw, other)
        return steer(floor, me, yaw, next_point(floor, route))


class Flee:
    """Make for the place where the lead over the chaser is greatest, and keep to it while it stays good."""

    def __init__(self, floor, rng):
        roomy = floor.room[tuple(floor.cells.T)] > 0.6           # it would get stuck beside an obstacle
        cells = floor.cells[(floor.cells % 4 == 0).all(axis=1) & roomy]
        self.cells, self.rng, self.goal = cells, rng, None

    def decide(self, floor, me, yaw, other):
        mine, theirs = floor.field(*me), floor.field(*other)
        i, j = self.cells.T
        own, his = mine[i, j], theirs[i, j]
        both = np.isfinite(own) & np.isfinite(his)
        lead = np.where(both, np.where(both, his, 0.0) - np.where(both, own, 0.0), -np.inf)
        score = np.minimum(lead, 3.0) + 0.35 * np.where(np.isfinite(his), his, 0.0) - 0.15 * np.minimum(own, 20.0)
        if self.goal is not None:
            stale = mine[self.goal] < 0.6 or theirs[self.goal] - mine[self.goal] < 0.5
            here = np.flatnonzero((self.cells == self.goal).all(axis=1))
            if not stale and score.max() < score[here[0]] + 0.8:
                return self._go(floor, me, yaw)
        self.goal = tuple(int(v) for v in self.cells[int(np.argmax(score + self.rng.uniform(0, 0.05, len(score))))])
        return self._go(floor, me, yaw)

    def _go(self, floor, me, yaw):
        route = floor.route(floor.field(*floor.point(self.goal)), *me)
        return steer(floor, me, yaw, next_point(floor, route))


def touching(world):
    """None, or whether the chaser touches the evader with an arm."""
    model, data = world.model, world.data
    groups = {svm.FIRST_ROBOT_GROUP, svm.FIRST_ROBOT_GROUP + 1}
    arm = None
    for a, b in np.asarray(data.contact.geom).reshape(-1, 2).tolist():
        if a < 0 or b < 0 or {int(model.geom_group[a]), int(model.geom_group[b])} != groups:
            continue
        chaser = a if model.geom_group[a] == svm.FIRST_ROBOT_GROUP else b
        arm = bool(arm) or any(part in model.body(int(model.geom_bodyid[chaser])).name for part in ARM)
    return arm


def play(release, arena, seed, seconds, surface):
    """One game.  Returns (summary, world, the states at 25 Hz)."""
    world, _ = svm.build(release, arena, (CHASER, EVADER), surface)
    parts, pipes = terrain.arena(world.model, (CHASER, EVADER))
    floor = terrain.FloorMap(parts, tubes=pipes)
    rng = np.random.default_rng(seed)
    starts = STARTS.get(Path(arena).stem, STARTS["flat_12"])
    for k, (name, (x, y, yaw)) in enumerate(starts.items()):
        dx, dy, turn = rng.uniform(-1, 1, 3) * (0.1, 0.1, 0.35) * (seed > 0)
        x, y = x + dx, y + dy
        if math.dist(floor.point(floor.index(x, y)), (x, y)) > 0.1:
            raise ValueError(f"{name} would start too close to an obstacle, at ({x:.2f}, {y:.2f})")
        world.place(name, x, y, math.radians(yaw) + turn, seed=10 * seed + k)
    world.settle()
    if not np.isfinite(floor.field(*starts[CHASER][:2])[floor.index(*starts[EVADER][:2])]):
        raise ValueError("there is no way on foot from the chaser to the evader")
    minds = {CHASER: Chase(), EVADER: Flee(floor, rng)}
    commands = dict.fromkeys(minds, svm.STAND)
    walked, gap, down = dict.fromkeys(minds, 0.0), math.inf, dict.fromkeys(minds, 0)
    stuck, states, tag, fall, stop_at = dict.fromkeys(minds, 0), [], None, None, None
    still, escaping, escapes = dict.fromkeys(minds, 0), dict.fromkeys(minds, 0), dict.fromkeys(minds, 0)
    steps = round(seconds / world.dt)
    began = time.perf_counter()
    for step in range(steps):
        pose = {name: world.pose(name) for name in minds}
        here = {name: (float(p[0]), float(p[1])) for name, p in pose.items()}
        if step % THINK_EVERY == 0:
            for name, mind in minds.items():
                other = here[EVADER if name == CHASER else CHASER]
                waiting = step * world.dt < (HEAD_START if name == CHASER else 0.3)
                if waiting or stop_at is not None:
                    commands[name] = svm.STAND
                elif escaping[name] <= step:
                    commands[name] = mind.decide(floor, here[name], pose[name][3], other)
        world.step(commands)
        if step % 2 == 0:
            states.append(world.data.qpos.copy())
        gap = min(gap, math.dist(here[CHASER], here[EVADER]))
        for name in minds:
            x, y, z = world.pose(name)[:3]
            walked[name] += math.dist(here[name], (x, y))
            halted = commands[name] != svm.STAND and world.speed(name) < 0.15
            stuck[name] += int(halted)
            still[name] = still[name] + 1 if halted else 0
            if still[name] >= STUCK_AFTER and stop_at is None:
                commands[name] = way_out(floor, x, y, pose[name][3])
                escaping[name], still[name], escapes[name] = step + ESCAPE_FOR, 0, escapes[name] + 1
            down[name] = down[name] + 1 if z < 0.45 else 0
        if stop_at is None:
            arm = touching(world)
            if arm is not None:
                tag = {"time": round((step + 1) * world.dt, 2), "with_arm": arm}
            fallen = [name for name in minds if down[name] > 25]
            if fallen:
                fall = {"time": round((step + 1) * world.dt, 2), "who": fallen}
            if tag or fall:
                stop_at = step + round(1.5 / world.dt)
        elif step >= stop_at:
            break
    fallen_after = [name for name in minds if world.pose(name)[2] < 0.45]
    simulated = (step + 1) * world.dt
    summary = {"seed": seed, "tag": tag, "fall": fall, "down_at_the_end": fallen_after,
               "seconds": round(simulated, 2), "closest_m": round(gap, 2),
               "walked_m": {k: round(v, 1) for k, v in walked.items()},
               "stuck_s": {k: round(v * world.dt, 1) for k, v in stuck.items()}, "escapes": escapes,
               "real_time_factor": round(simulated / (time.perf_counter() - began), 2)}
    return summary, world, np.array(states)


def game(job):
    assets, policy, arena, seed, seconds, surface, out = job
    try:
        summary, world, states = play(svm.Release(assets, policy), arena, seed, seconds, surface)
        stem = Path(out) / f"{Path(arena).stem}_seed{seed}"
        np.savez_compressed(f"{stem}.npz", qpos=states.astype(np.float32), fps=25)
        if seed == 0:
            mujoco.mj_saveModel(world.model, str(Path(out) / f"{Path(arena).stem}.mjb"))
        return summary
    except Exception:
        return {"seed": seed, "error": traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--arena", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--surface", choices=("training", "arena"), default="training")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--video", action="store_true", help="film the game of seed 0")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.assets, args.policy, args.arena, seed, args.seconds, args.surface, str(out))
            for seed in range(args.games)]
    with multiprocessing.get_context("spawn").Pool(min(args.workers, args.games)) as pool:
        rows = pool.map(game, jobs, chunksize=1)
    stem = Path(args.arena).stem
    (out / f"{stem}.json").write_text(json.dumps(rows, indent=1))
    good = [r for r in rows if "error" not in r]
    print(f"\n== chase on {stem}, surface {args.surface}, up to {args.seconds:.0f} s, chaser waits {HEAD_START:.0f} s")
    print(f"  {'seed':>4}{'seconds':>9}{'tag':>16}{'fall':>18}{'closest':>9}{'chaser m':>10}{'evader m':>10}"
          f"{'stuck s c/e':>13}{'escapes c/e':>13}{'real time x':>13}")
    for r in good:
        tag = "-" if not r["tag"] else f"{r['tag']['time']:.1f} s{' arm' if r['tag']['with_arm'] else ' body'}"
        fall = "-" if not r["fall"] else f"{r['fall']['time']:.1f} s {'+'.join(r['fall']['who'])}"
        print(f"  {r['seed']:>4}{r['seconds']:>9.1f}{tag:>16}{fall:>18}{r['closest_m']:>9.2f}"
              f"{r['walked_m'][CHASER]:>10.1f}{r['walked_m'][EVADER]:>10.1f}"
              f"{r['stuck_s'][CHASER]:>7.1f}/{r['stuck_s'][EVADER]:<5.1f}"
              f"{r['escapes'][CHASER]:>7}/{r['escapes'][EVADER]:<5}{r['real_time_factor']:>13.2f}")
    for r in rows:
        if "error" in r:
            print(r["error"])
            break
    if args.video and good and good[0]["seed"] == 0:
        try:
            states = np.load(out / f"{stem}_seed0.npz")["qpos"]
            render.film(out / f"{stem}.mjb", states, out / f"{stem}_seed0", workers=args.workers)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            print("== chase: the film failed")
            return 1
    print(f"== chase on {stem}: {'PASS' if len(good) == len(rows) else 'ERROR'} (ran without errors: "
          f"{len(good)}/{len(rows)}; outcomes are measured, not judged)")
    return 0 if len(good) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
