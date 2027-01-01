#!/usr/bin/env python3
"""Platforms crossed without stopping, from short run-ups, made with PHP's motion matching.

    cd WORK && PHP_MOTION_DATABASE_DIR=... <php python> training/php_crossings.py --set NAME --out DATA/NAME [--jobs 16]

Every motion is: stand, often a turn on the spot or a run, a run-up of 0.45 to 1.4 s with a bend, the crossing, and a run or a
walk to a stop, sometimes with a turn.  The sets and their groups:

    climbs      near58f200                       onto a platform of 0.58 m and down again, a short run on top
    deep        near58fdeep170, near58fdeep200   the same with 0.35 to 1.5 s of running on top
    vaults      nearvaultd, nearvaults           PHP's dash vault and speed vault
    vaults_2    nearvaultt, nearvaultc           its speed vault, and its cat vault
    high        near94r                          its fast climb of 0.94 m
    wall        nearhurdle                       its hurdle: a wall of 0.6 m, 0.1 m thick

PHP climbs 0.58 m at a walk.  The climbs of the first two sets are that motion played 1.7 or 2 times as fast, except while the
robot is in the air, where gravity sets the pace.  The first use writes the faster motions next to PHP's databases, as
database_g1_climb_58_x170.bin and ..._x200.bin.  Runs like php_moves.py, with the Python of PHP's motion-matching environment;
`make_clips.py --sprints` turns the motions into clips.  PHP_MOTION_DATABASE_DIR has to be a folder that can be written; delete the
two files if PHP's own database changes.
"""
import os
import struct
import sys
from pathlib import Path

import numpy as np

import php_moves as moves
from motion_matching.scenarios.skill_registry import SKILL_REGISTRY
from php_moves import RUN, RUNNING, WALK, WALKING, leg, skill, stand, turn

RATES = {"x170": 1.7, "x200": 2.0}
DATABASES = Path(os.environ["PHP_MOTION_DATABASE_DIR"])
CLIMB, FRAMES_PER_SECOND, FALLING = "climb_58", 60, -4.5           # metres per second squared below which the robot is in the air


# ------------------------------------------------------------------------------------------- the faster climbs
def read(path):
    """PHP's database: positions, velocities, rotations and turning rates (frames, bodies, 3 or 4), parents, the first and the
    last frame of every range, contacts (frames, feet)."""
    data, at, out = path.read_bytes(), 0, []

    def sizes(count):
        nonlocal at
        values = struct.unpack_from("I" * count, data, at)
        at += 4 * count
        return values

    def array(kind, *shape):
        nonlocal at
        values = np.frombuffer(data, kind, int(np.prod(shape)), at).reshape(shape)
        at += values.nbytes
        return values

    for width in (3, 3, 4, 3):
        frames, bodies = sizes(2)
        out.append(array(np.float32, frames, bodies, width))
    for _ in range(3):
        out.append(array(np.int32, *sizes(1)))
    out.append(array(np.uint8, *sizes(2)))
    assert at == len(data)
    return out


def write(path, positions, velocities, rotations, turning, parents, first, last, contacts):
    part = path.with_suffix(".tmp")
    with open(part, "wb") as file:
        for values in (positions, velocities, rotations, turning):
            file.write(struct.pack("II", *values.shape[:2]) + values.astype(np.float32).tobytes())
        for values in (parents, first, last):
            file.write(struct.pack("I", len(values)) + np.asarray(values, np.int32).tobytes())
        file.write(struct.pack("II", *contacts.shape) + contacts.astype(np.uint8).tobytes())
    part.replace(path)


def smooth(values):
    weights = np.exp(-0.5 * (np.arange(-9, 10) / 3) ** 2)
    return np.convolve(np.pad(values, 9, "edge"), weights / weights.sum(), "valid")


def clock(rate, positions):
    """For the frames of one range: their times in the faster motion, in frames, and the rate at each."""
    fall = np.gradient(np.gradient(smooth(positions[:, 1, 2].astype(float)))) * FRAMES_PER_SECOND ** 2
    flight = np.convolve((fall < FALLING).astype(float), np.ones(7), "same") > 0
    rates = smooth(np.where(flight, 1.0, rate))
    return np.concatenate([[0], np.cumsum(1 / rates[:-1])]), rates


def faster(rate):
    """The database of the climb, resampled to that clock."""
    positions, velocities, rotations, turning, parents, first, last, contacts = read(DATABASES / f"database_g1_{CLIMB}.bin")
    new, begins, ends, length = [[] for _ in range(5)], [], [], 0
    for lo, hi in zip(first, last):
        times, rates = clock(rate, positions[lo:hi])
        t = np.interp(np.arange(0, times[-1]), times, np.arange(hi - lo))
        i = np.minimum(t.astype(int), hi - lo - 2)
        w, r = (t - i)[:, None, None], np.interp(t, np.arange(hi - lo), rates)[:, None, None]

        def between(values):
            return (1 - w) * values[lo + i] + w * values[lo + i + 1]
        a, b = rotations[lo + i], rotations[lo + i + 1]
        turned = (1 - w) * a + w * np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)
        parts = (between(positions), between(velocities) * r, turned / np.linalg.norm(turned, axis=-1, keepdims=True),
                 between(turning) * r, contacts[lo + np.minimum(np.rint(t).astype(int), hi - lo - 1)])
        for values, part in zip(new, parts):
            values.append(part)
        begins.append(length)
        length += len(t)
        ends.append(length)
    *motion, touching = (np.concatenate(values) for values in new)
    return (*motion, parents, begins, ends, touching)


def register():
    """Name the faster climbs climb_58_up_x170 and so on.  Every worker imports this file, so every worker knows them."""
    positions, *_, first, last, _ = read(DATABASES / f"database_g1_{CLIMB}.bin")
    for name, rate in RATES.items():
        times = [clock(rate, positions[lo:hi])[0] for lo, hi in zip(first, last)]
        begins = np.concatenate([[0], np.cumsum([len(np.arange(0, t[-1])) for t in times])])

        def moved(frame):
            k = int(np.searchsorted(first, frame, side="right")) - 1
            if frame >= last[k]:
                return int(begins[k + 1])
            return int(begins[k] + min(round(times[k][frame - first[k]]), begins[k + 1] - begins[k] - 1))
        for way in ("up", "down"):
            old = SKILL_REGISTRY[f"{CLIMB}_{way}"]
            SKILL_REGISTRY[f"{CLIMB}_{way}_{name}"] = {**old, "family": f"{CLIMB}_{name}",
                                                       "search_ranges": [tuple(map(moved, r)) for r in old["search_ranges"]]}


register()


def prepare():
    """Write the faster databases that are missing, and their features, before the workers start."""
    from motion_matching.run import init_databases
    for name, rate in RATES.items():
        path = DATABASES / f"database_g1_{CLIMB}_{name}.bin"
        if not path.exists():
            (DATABASES / f"features_g1_{CLIMB}_{name}.pkl").unlink(missing_ok=True)
            write(path, *faster(rate))
    init_databases({f"{CLIMB}_{way}_{name}" for way in ("up", "down") for name in RATES})


# ------------------------------------------------------------------------------------------- the motions
def approach(rng):
    seconds = float(rng.uniform(0.45, 1.4))
    off, aside = float(rng.uniform(-12, 12)), float(rng.uniform(-10, 10))
    bends = [(seconds, off)] if rng.random() < 0.5 or seconds < 0.8 else [(seconds / 2, aside), (seconds / 2, -aside)]
    draw, first = rng.random(), []
    if draw < 0.5:
        first = [turn(rng, (30.0, 60.0, 90.0, 135.0, 180.0)), stand(float(rng.uniform(0.3, 0.8)))]
    elif draw < 0.7:
        first = [leg(RUNNING, RUN, float(rng.uniform(0.4, 1.0)))]
    return [stand(1.0), *first, *[leg(RUNNING, RUN, t, angle) for t, angle in bends]]


def ending(rng):
    draw, run = rng.random(), leg(RUNNING, RUN, float(rng.uniform(0.5, 1.2)))
    if draw < 0.5:
        return [run, stand(2.0)]
    if draw < 0.8:
        return [run, stand(0.5), turn(rng), stand(1.5)]
    return [leg(WALKING, WALK, float(rng.uniform(0.5, 1.0))), stand(2.0)]


def climb(up, down, least, most, speeds=(None, None)):
    """Up, a run on top of `least` to `most` seconds, and down.  speeds: metres per second asked for on the way up and down."""
    def on_top(rng):
        seconds = float(rng.uniform(least, most))
        return [leg(RUNNING, RUN, seconds)] if seconds > 0.08 else []

    def make(rng):
        if least > 0:                                              # the order of the draws is that of the clips we trained on
            first, on = approach(rng), on_top(rng)
        else:
            on, first = on_top(rng), approach(rng)
        ways = [skill(name, RUN) if speed is None else {**skill(name, RUN), "speed": speed} for name, speed in zip((up, down), speeds)]
        return [*first, ways[0], *on, ways[1], *ending(rng)]
    return make


def fast_climb(rate, least, most):
    return climb(f"{CLIMB}_up_{rate}", f"{CLIMB}_down_{rate}", least, most, (1.5, 2.0))


def vault(name):
    return lambda rng: [*approach(rng), {**skill(name, RUN), "speed": 2.0}, *ending(rng)]


SETS = {                                                           # the seed of each set, and its groups for php_moves.py
    "climbs": (229, {"near58f200": (fast_climb("x200", 0.0, 0.9), 240)}),
    "vaults": (230, {"nearvaultd": (vault("dash_vault"), 160), "nearvaults": (vault("speed_vault"), 100)}),
    "vaults_2": (231, {"nearvaultt": (vault("speed_vault"), 170), "nearvaultc": (vault("cat_vault"), 240)}),
    "deep": (233, {"near58fdeep170": (fast_climb("x170", 0.35, 1.5), 160), "near58fdeep200": (fast_climb("x200", 0.35, 1.5), 260)}),
    "high": (240, {"near94r": (climb("climb_94_high_speed_up", "climb_94_high_speed_down", 0.0, 0.9), 140)}),
    "wall": (250, {"nearhurdle": (vault("hurdle"), 160)}),
}


def main():
    if "--set" not in sys.argv[:-1] or sys.argv[sys.argv.index("--set") + 1] not in SETS:
        raise SystemExit(__doc__)
    at = sys.argv.index("--set")
    name = sys.argv[at + 1]
    del sys.argv[at:at + 2]
    seed, moves.GROUPS = SETS[name]
    if "--seed" not in sys.argv:
        sys.argv += ["--seed", str(seed)]
    if name in ("climbs", "deep"):
        prepare()
    return moves.main()


if __name__ == "__main__":
    sys.exit(main())
