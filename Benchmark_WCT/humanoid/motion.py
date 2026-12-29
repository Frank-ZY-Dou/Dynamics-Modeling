#!/usr/bin/env python3
"""How a robot moves under each command of its controller: measured once, so that the driver can look ahead (navigate.py).

    python humanoid/motion.py --out DIR [--policy DIR] [--spot-turns] [--runs 96] [--workers 16]

The robot stands on an empty floor and gets commands drawn at random, 40 s a run: in every other run each for 0.1 to 2 s, and in the others it is
drilled, over and over: it walks or runs for a while and is then told to stand, or to turn away, as before the line of an arena.  Ten times a
second its motion over the last tenth of a second is taken down: metres per second ahead and to the left, radians per second.  The motion of the
next tick is foretold from those of the last six and from the last four commands, for a command takes some tenths of a second to act; a few
products are among the terms, for a robot that turns at speed slides on in its old direction.  The function is fitted by least squares.

motion.json holds it, and how far it can be trusted when it matters, by the drills of the runs that were kept out of the fit, every fourth: 95 of
100 times a robot that saves itself goes no farther out than was foretold and `stops` more, metres and metres for every metre per second at which it
moves out, one pair for a robot that is told to stand and one for a robot that is told to turn away.  So much more room the driver keeps to the
line: a controller that does what it is told may go nearer to it.  How much room the driver keeps to structures (`room`) is tried in chases afterwards,
and written into the same file (course.py).
"""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import processes
import svm

NAME = "g1"
SPOT_LEFT, SPOT_RIGHT = 12, 13                                                              # as in navigate.py
COMMANDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, SPOT_LEFT, SPOT_RIGHT)                        # all but the roll
TICK, STEPS, SECONDS = 0.1, 5, 40.0          # seconds of a tick; control steps in it; seconds of a run
AHEAD = 16                                   # ticks that the driver looks ahead
LAGS, AGES = 6, 4                            # motions and commands that the next motion hangs on
RIDGE, SURE = 1e-2, 0.95                     # of the fit; the share of the drills that `stops` covers
SAVING = (svm.STAND, svm.WALK + svm.LEFT_90, svm.WALK + svm.RIGHT_90)      # with which a robot can save itself from the line: it stands, or turns away
STANDS, TURNS = "stand", "turn"               # the two kinds of them
WAYS = ((0.24, 0.15), (0.32, 0.15), (0.32, 0.30), (0.40, 0.30), (0.50, 0.30))      # what is tried for `room`, the least first: metres that hips keep to structures on the way that is foretold, and
                                              # seconds for which the robot may go on as it goes and still keep them
GOING = (svm.WALK, svm.WALK + svm.LEFT_45, svm.WALK + svm.RIGHT_45, svm.RUN, svm.RUN, svm.RUN + svm.LEFT_45, svm.RUN + svm.RIGHT_45)    # what a drill begins with
MOST = np.array([3.0, 1.5, 3.5])             # metres and radians a second that no robot here exceeds: what is foretold stays below, too


def moved(before, now):
    """(ahead, left, turning): metres and radians a second between two poses (x, y, heading) a tick apart, in the robot's own frame."""
    turn = math.atan2(math.sin(now[2] - before[2]), math.cos(now[2] - before[2]))
    middle, dx, dy = before[2] + 0.5 * turn, now[0] - before[0], now[1] - before[1]
    return ((dx * math.cos(middle) + dy * math.sin(middle)) / TICK, (dy * math.cos(middle) - dx * math.sin(middle)) / TICK, turn / TICK)


def products(motion):
    """The terms that are no plain motions, (robots, 2): in the frame of a robot that turns, its old motion turns the other way."""
    return motion[:, :2] * motion[:, 2:3]


class State:
    """Where some robots are, how they have moved and what they were told: x, y, heading (robots,); past (robots, 3 LAGS), the motions of the last
    ticks, the newest first; told (robots, AGES - 1), the numbers of the commands of those ticks."""

    def __init__(self, x, y, heading, past, told):
        self.x, self.y, self.heading, self.past, self.told = x, y, heading, past, told

    @classmethod
    def of(cls, place, past, told, robots=1):
        """The same state for each of some robots.  place: (x, y, heading); past: LAGS motions; told: AGES - 1 numbers."""
        same = lambda v: np.repeat(np.asarray(v).reshape(1, -1), robots, axis=0)
        x, y, heading = (np.full(robots, float(v)) for v in place)
        return cls(x, y, heading, same(np.asarray(past, float)), same(np.asarray(told, int)))

    def times(self, ways):
        """All robots once for each of some ways."""
        return State(np.tile(self.x, ways), np.tile(self.y, ways), np.tile(self.heading, ways), np.tile(self.past, (ways, 1)), np.tile(self.told, (ways, 1)))


class Motion:
    """The fitted function, and what the driver asks of it."""

    def __init__(self, table, place=None):
        self.past = np.array(table["past"]).reshape(3 * LAGS, 3)
        self.act = np.array(table["act"])                                   # (AGES, commands, 3)
        self.bent = np.array(table["bent"])                                 # (2, 3), of products()
        self.gate = np.array(table["gate"])                                 # (commands, 3, 3): what a command makes of the motion it finds
        self.stops = np.array([table["stops"][STANDS if c == svm.STAND else TURNS] for c in SAVING])      # (ways to save itself, 2): metres, and metres for a metre per second towards the line
        self.room, self.late = table.get("room", {}).get(place, WAYS[0])     # in the arena with this file (course.py); where it has not been tried, the least
        self.number = {c: k for k, c in enumerate(COMMANDS)}

    @classmethod
    def read(cls, given, place=None):
        """From motion.json, its path or what it holds, for the arena whose file has the name `place`."""
        return cls(given if isinstance(given, dict) else json.loads(Path(given).read_text()), place)

    def roll(self, state, commands, count):
        """(x, y, heading, the state after it): where robots go in `count` ticks, each [robot, tick].  commands: the number of the command that each
        gets from now on, (robots,), or of every tick, (robots, count)."""
        robots, x, y, heading, past, told = len(state.x), state.x, state.y, state.heading, state.past, state.told
        commands = np.broadcast_to(np.asarray(commands).reshape(robots, -1), (robots, count))
        a, b, h = np.empty((robots, count)), np.empty((robots, count)), np.empty((robots, count))
        for k in range(count):
            new = commands[:, k]
            now = past @ self.past + products(past[:, :3]) @ self.bent + (past[:, None, :3] @ self.gate[new])[:, 0] + self.act[0][new]
            for age in range(1, AGES):
                now = now + self.act[age][told[:, age - 1]]
            now = np.clip(now, -MOST, MOST)
            past, told = np.concatenate([now, past[:, :-3]], axis=1), np.concatenate([new[:, None], told[:, :-1]], axis=1)
            middle = heading + 0.5 * TICK * now[:, 2]
            cos, sin = np.cos(middle), np.sin(middle)
            x, y, heading = x + TICK * (now[:, 0] * cos - now[:, 1] * sin), y + TICK * (now[:, 0] * sin + now[:, 1] * cos), heading + TICK * now[:, 2]
            a[:, k], b[:, k], h[:, k] = x, y, heading
        return a, b, h, State(x, y, heading, past, told)


# ------------------------------------------------------------------------------------------- the measurement
def run(job):
    """One run: (poses at every tick, commands of every tick); it ends where the robot falls."""
    assets, policy, spot_turns, seed = job
    try:
        world, _ = svm.build(svm.Release(assets, policy), svm.boxes_spec([]), (NAME,), "training")
        world.place(NAME, 0.0, 0.0, 0.0, seed=seed)
        world.settle()
        rng = np.random.default_rng([seed, 7])
        options = [c for c in COMMANDS if spot_turns or c not in (SPOT_LEFT, SPOT_RIGHT)]
        draw = lambda some: some[int(rng.integers(len(some)))]
        poses, commands, left, command, going = [], [], 5, svm.STAND, False
        for tick in range(round(SECONDS / TICK)):
            if left == 0 and seed % 2:                                       # a drill: go, then save yourself
                going = not going
                command, left = (draw(GOING), int(rng.integers(6, 21))) if going else (draw(SAVING), AHEAD + 1)
            elif left == 0:
                command, left = draw(options), int(round(10 * 0.1 * 20 ** rng.uniform()))
            left -= 1
            x, y, z, yaw, upright = (float(v) for v in world.pose(NAME))
            if z < 0.55 or upright < 0.7:
                poses, commands = poses[:-10], commands[:-10]                # not what led to a fall
                break
            poses.append((x, y, yaw))
            commands.append(command)
            for _ in range(STEPS):
                world.step({NAME: command})
        return poses, commands
    except Exception:
        return traceback.format_exc()


def ticks_of(poses, commands):
    """(motions, numbers of the commands): motion k leads from tick k to k + 1, under command k."""
    number = {c: k for k, c in enumerate(COMMANDS)}
    return np.array([moved(a, b) for a, b in zip(poses, poses[1:])]), np.array([number[int(c)] for c in commands])


def terms(past, told, new):
    """What the function is linear in: (robots, terms)."""
    one = np.eye(len(COMMANDS))
    gate = (one[new][:, :, None] * past[:, None, :3]).reshape(len(new), -1)
    return np.concatenate([past, one[new], *(one[told[:, k]] for k in range(AGES - 1)), products(past[:, :3]), gate], axis=1)


def before(motions, numbers, k):
    """(past, told) as a State has them, at the ticks k."""
    return np.concatenate([motions[k - 1 - i] for i in range(LAGS)], axis=1), np.stack([numbers[k - 1 - i] for i in range(AGES - 1)], axis=1)


def fit(runs):
    given, wanted = [], []
    for poses, commands in runs:
        m, n = ticks_of(poses, commands)
        k = np.arange(LAGS, len(m))
        given.append(terms(*before(m, n, k), n[k]))
        wanted.append(m[k])
    given, wanted = np.concatenate(given), np.concatenate(wanted)
    ridge = math.sqrt(RIDGE * len(given) / 1000.0) * np.eye(given.shape[1])
    found = np.linalg.lstsq(np.concatenate([given, ridge]), np.concatenate([wanted, np.zeros((len(ridge), 3))]), rcond=None)[0].round(6)
    past, act, bent, gate = np.split(found, np.cumsum([3 * LAGS, AGES * len(COMMANDS), 2]))
    return {"commands": list(COMMANDS), "past": past.reshape(LAGS, 3, 3).tolist(), "act": act.reshape(AGES, len(COMMANDS), 3).tolist(),
            "bent": bent.tolist(), "gate": gate.reshape(len(COMMANDS), 3, 3).tolist()}


def trusted(table, runs):
    """(`stops`, how many drills it was measured by, {seconds ahead: (mean, 90th percentile) of the metres by which the function is off}), over runs
    that it was not fitted to."""
    model, off, farther, outward, turned = Motion({**table, "stops": {STANDS: (0.0, 0.0), TURNS: (0.0, 0.0)}}), [], [], [], []
    for poses, commands in runs:
        m, n = ticks_of(poses, commands)
        k = np.arange(LAGS, len(m) - AHEAD, 2)
        if not len(k):
            continue
        p = np.array(poses)
        go = lambda k: model.roll(State(p[k, 0], p[k, 1], p[k, 2], *before(m, n, k)), np.stack([n[k + i] for i in range(AHEAD)], axis=1), AHEAD)
        after = lambda k: np.stack([p[k + i + 1, :2] for i in range(AHEAD)], axis=1)
        a, b, *_ = go(k)
        off.append(np.hypot(a - after(k)[..., 0], b - after(k)[..., 1]))
        # the drills: where a robot that moved is told to save itself, and stays told so
        saving = [model.number[c] for c in SAVING]
        k = np.array([i for i in range(LAGS + 1, len(m) - AHEAD) if n[i] in saving and n[i - 1] not in saving and (n[i: i + AHEAD] == n[i]).all()], int)
        if not len(k):
            continue
        a, b, *_ = go(k)
        way, there, speed = np.arctan2(*(p[k, :2] - p[k - 1, :2]).T[::-1]), after(k), np.hypot(*m[k - 1, :2].T)
        for angle in np.radians(np.arange(-90, 91, 15)):                     # out: where the line may lie, ahead of the robot and to its sides
            x, y = np.cos(way + angle)[:, None], np.sin(way + angle)[:, None]
            farther.append((there[..., 0] * x + there[..., 1] * y).max(axis=1) - (a * x + b * y).max(axis=1))
            outward.append(speed * math.cos(angle))
            turned.append(n[k] != model.number[svm.STAND])
    off, farther, outward, turned = map(np.concatenate, (off, farther, outward, turned))
    stops = {STANDS: margin(farther[~turned], outward[~turned]), TURNS: margin(farther[turned], outward[turned])}
    return stops, len(farther) // 13, {f"{TICK * (k + 1):.1f}": [round(float(off[:, k].mean()), 3), round(float(np.percentile(off[:, k], 90)), 3)] for k in (4, 9, AHEAD - 1)}


def margin(farther, outward):
    """Of the pairs (metres, metres for a metre per second) that cover the wanted share, the one that covers most evenly the robots that move out
    slowly and fast."""
    best, parts = None, np.quantile(outward, (0.0, 0.33, 0.67, 1.0))
    for more in np.arange(0.0, 0.601, 0.01):
        rest = max(0.0, float(np.quantile(farther - more * outward, SURE)))
        held = [float((farther[q] <= rest + more * outward[q]).mean()) for a, b in zip(parts, parts[1:]) for q in [(outward >= a) & (outward <= b)]]
        if best is None or max(held) - min(held) < best[0] - 1e-9:
            best = max(held) - min(held), round(rest, 3), round(float(more), 3)
    return list(best[1:])


def settled(table):
    """({command: motion that a robot comes to}, {gait: metres that it goes on when it is told to stand})."""
    model, steady, stop = Motion({**table, "stops": {STANDS: (0.0, 0.0), TURNS: (0.0, 0.0)}}), {}, {}
    for c, k in model.number.items():
        steady[c] = model.roll(State.of((0.0, 0.0, 0.0), np.zeros(3 * LAGS), [k] * (AGES - 1)), np.array([k]), 60)[3]
    for name, c in (("walk", svm.WALK), ("run", svm.RUN)):
        s = steady[c]
        a, b, *_ = model.roll(State.of((0.0, 0.0, 0.0), s.past[0], s.told[0]), np.array([model.number[svm.STAND]]), 40)
        stop[name] = round(math.hypot(a[0, -1], b[0, -1]), 2)
    return {str(c): [round(float(v), 2) for v in s.past[0, :3]] for c, s in steady.items()}, stop


def measure(runs):
    """motion.json from the runs: every fourth of each kind is kept out of the fit, to see how far it can be trusted."""
    kept, fitted = [r for k, r in enumerate(runs) if k % 8 < 2], [r for k, r in enumerate(runs) if k % 8 >= 2]
    table = fit(fitted)
    table["stops"], table["drills"], table["off"] = trusted(table, kept)
    table["steady"], table["stands_after"] = settled(table)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--spot-turns", action="store_true", help="the policy turns on the spot (commands 12 and 13)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--runs", type=int, default=96)
    parser.add_argument("--first", type=int, default=0, help="the first seed")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    began = time.time()
    with processes.pool(args.workers) as pool:
        found = list(pool.map(run, [(args.assets, args.policy, args.spot_turns, seed) for seed in range(args.first, args.first + args.runs)]))
    broken = [r for r in found if isinstance(r, str)]
    if broken:
        print(broken[0])
        return 1
    table = measure([r for r in found if len(r[0]) > 40])
    table.update(policy=None if args.policy is None else Path(args.policy).name, runs=len(found), minutes=round(sum(len(r[0]) for r in found) * TICK / 60, 1),
                 falls=sum(len(r[0]) < SECONDS / TICK for r in found))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "motion.json").write_text(json.dumps(table) + "\n")
    say(table)
    print(f"== MOTION: PASS ({time.time() - began:.0f} s)")
    return 0


def say(table):
    print(f"{table['minutes']} minutes in {table['runs']} runs, {table['falls']} of which ended in a fall")
    print("off by, metres (mean, 90 of 100): " + ", ".join(f"{a} s ahead {v[0]:.2f}, {v[1]:.2f}" for a, v in table["off"].items())
          + "; when it saves itself, too far by less than " + ", ".join(f"{a:.2f} + {b:.2f} x speed out ({k})" for k, (a, b) in table["stops"].items())
          + f" in 95 of 100 ({table['drills']} drills)")
    print(f"told to stand it goes on for {table['stands_after']['walk']:.2f} m from a walk and {table['stands_after']['run']:.2f} m from a run")
    print("settles at (m/s ahead, m/s to the left, rad/s): " + "; ".join(f"{c}: {v[0]:.2f} {v[1]:+.2f} {v[2]:+.2f}" for c, v in table["steady"].items()))


if __name__ == "__main__":
    sys.exit(main())
