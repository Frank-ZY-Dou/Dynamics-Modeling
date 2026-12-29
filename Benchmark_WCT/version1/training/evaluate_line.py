#!/usr/bin/env python3
"""How often does a robot step over the boundary line of the 12 m Quad?  Games between the fixed rules, both robots under one
cerebellum, in the arena with walls.  The line is not judged, so a game goes on after a step outside.

    python training/evaluate_line.py play --policy DIR --doors DOORS.json --out PRESENT.json [--first 7000 --count 128]
    python training/evaluate_line.py play --policy DIR --doors DOORS.json --out CHANGED.json --driver changed --starts PRESENT.json
    python training/evaluate_line.py report PRESENT.json [CHANGED.json ...]

  play     games of 30 s on seeds --first to --first + --count - 1.  DOORS.json holds the crossings that the driver may use
           (humanoid/doors.py).  Kept for every game: its end, the time each robot spent outside, and every step over the
           line with the distances to it, in metres, of the pelvis, of the point the driver steered to and of its goal
  report   one line per file: games in which a robot stepped outside after the first 3 s (before that an evader may still stand
           where it was placed), then the differences from the first file, game by game on the same starts

--driver changed is an experiment.  It changes nothing in humanoid/: the driver's map is altered in the memory of this script.
The present driver plans up to the line and gives it no distance.  The changed one treats the line as it treats equipment, as
an obstacle, moved 0.15 m inwards, and takes no goal within 0.3 m of the line.  A game draws the evader's start from the
driver's map, so the changed driver takes its starts from the result of the present one (--starts).

CPU only: 128 games take about two processor hours.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "humanoid"), str(ROOT / "benchmark")]

import agents  # noqa: E402
import game  # noqa: E402
import navigate  # noqa: E402
import svm  # noqa: E402
import terrain  # noqa: E402

ARENA = ROOT.parent / "arena" / "wct_quad_v4_walls.xml"
ROBOTS = (game.CHASER, game.EVADER)
INWARDS, NO_GOAL = 0.15, 0.30     # metres, the changed driver: how far inside the line the obstacle begins, and goals end
AFTER, NEAR = 3.0, 0.5            # report: seconds from which a step outside counts; metres that count as near the line


# ------------------------------------------------------------------------------------------- the changed driver
def to_line(floor):
    """Metres from every cell of a floor map to the line, 0 outside."""
    x, y = np.abs(floor.centre)[:, None], np.abs(floor.centre)[None, :]
    return np.minimum(floor.bounds[0] - x, floor.bounds[1] - y).clip(min=0.0)


def change_driver():
    """Make the line an obstacle of every floor map built from now on, and keep goals off it."""
    build, roomy, prepare = terrain.FloorMap.__init__, terrain.FloorMap.roomy, agents.RuleEvader.__init__

    def build_with_line(self, *args, radius=0.32, comfort=0.75, **options):
        build(self, *args, radius=radius, comfort=comfort, **options)
        self.room = np.minimum(self.room, (to_line(self) - INWARDS).clip(min=0.0))
        self.free &= self.room > radius                                 # from here on as FloorMap does it with equipment
        self.toll = 1.0 + 4.0 * ((comfort - self.room) / (comfort - radius)).clip(0.0, 1.0)
        self.toll = np.where(self.bar < radius, 8.0, self.toll)
        self.cells, self._roomy = np.argwhere(self.free), {}
        self.main = self._largest_part()

    def goals(floor):
        x, y = np.abs(floor.centre)[:, None], np.abs(floor.centre)[None, :]
        return (x <= floor.bounds[0] - NO_GOAL) & (y <= floor.bounds[1] - NO_GOAL)

    def roomy_inside(self, *args, **options):
        everywhere = self.main
        self.main = everywhere & goals(self)
        try:
            return roomy(self, *args, **options)
        finally:
            self.main = everywhere

    def prepare_inside(self, floor, rng):
        prepare(self, floor, rng)
        self.cells = self.cells[goals(floor)[tuple(self.cells.T)]]

    terrain.FloorMap.__init__, terrain.FloorMap.roomy = build_with_line, roomy_inside
    agents.RuleEvader.__init__ = prepare_inside


# ------------------------------------------------------------------------------------------- one game
class Record:
    """What is written down of the game that is being played."""

    def __init__(self, evader_start=None):
        self.evader_start = evader_start                                # where the evader has to start; None: as the game draws it
        self.drivers, self.aims = [], []                                # in the order of ROBOTS; an aim is (goal, target)
        self.asked = None                                               # number of the driver that is thinking
        self.step = 0
        self.outside = dict.fromkeys(ROBOTS, False)
        self.seconds_outside = dict.fromkeys(ROBOTS, 0.0)
        self.events = {name: [] for name in ROBOTS}

    def look(self, world):
        """After every control step: who touches the floor beyond the line?"""
        floor = world.model.geom("floor").id
        for k, name in enumerate(ROBOTS):
            outside = game.stepped_out(world, name, floor)
            self.seconds_outside[name] += outside * world.dt
            if outside and not self.outside[name]:
                goal, target = self.aims[k]
                self.events[name].append({"seconds": round(self.step * world.dt, 2), "pelvis": inside_by(world.pose(name)),
                                          "target": inside_by(target), "goal": inside_by(goal), "phase": self.drivers[k].phase})
            self.outside[name] = outside
        self.step += 1


def inside_by(point):
    """Metres from a point to the line, negative outside; None if there is no point."""
    return None if point is None else round(terrain.AREA - max(abs(float(point[0])), abs(float(point[1]))), 2)


record = None


def listen():
    """Have the game tell `record` where its drivers steer, and what every control step brings."""
    begin, command, steer = navigate.Driver.__init__, navigate.Driver.command, navigate.steer
    touching, place = game.touching, svm.World.place

    def begin_known(self, *args, **options):
        begin(self, *args, **options)
        record.drivers.append(self)
        record.aims.append((None, None))

    def command_known(self, step, pose, speed, goal, cost=None):
        record.asked = next(k for k, driver in enumerate(record.drivers) if driver is self)
        record.aims[record.asked] = (goal, record.aims[record.asked][1])
        return command(self, step, pose, speed, goal, cost)

    def steer_known(floor, position, yaw, goal, **options):
        record.aims[record.asked] = (record.aims[record.asked][0], goal)
        return steer(floor, position, yaw, goal, **options)

    def touching_known(world):
        record.look(world)
        return touching(world)

    def place_known(self, name, x, y, *args, **options):
        if name == game.EVADER and record.evader_start:
            x, y = record.evader_start
        return place(self, name, x, y, *args, **options)

    navigate.Driver.__init__, navigate.Driver.command, navigate.steer = begin_known, command_known, steer_known
    game.touching, svm.World.place = touching_known, place_known


def prepare(changed):
    """Once per process: a process plays all its games with the same driver."""
    if changed:
        change_driver()
    listen()


def chase(job):
    global record
    seed, policy, doors, evader_start = job
    record = Record(evader_start)
    summary = game.play(svm.Release(str(svm.ASSETS), policy), doors, seed, dict.fromkeys(ROBOTS, "rules"), "plate", 0.30, 30.0,
                        True, str(ARENA), False, doors)[0]
    return {"seed": seed, "outcome": summary["outcome"], "seconds": summary["seconds"],
            "evader_start": evader_start or summary["evader_start"],
            "seconds_outside": {name: round(t, 2) for name, t in record.seconds_outside.items()}, "steps_outside": record.events}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def play(args):
    policy, seeds, starts = str(Path(args.policy).resolve()), range(args.first, args.first + args.count), {}
    if args.starts:
        starts = {row["seed"]: row["evader_start"] for row in json.loads(Path(args.starts).read_text())["games"]}
        if not starts.keys() >= set(seeds):
            raise SystemExit("--starts does not hold all of these seeds")
    jobs = [(seed, policy, args.doors, starts.get(seed)) for seed in seeds]
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn"), prepare, (args.driver == "changed",)) as pool:
        games = list(pool.map(chase, jobs))
    head = {"policy_sha256": digest(Path(policy) / "policy.onnx"), "doors_sha256": digest(args.doors), "driver": args.driver}
    lines = ",\n".join("  " + json.dumps(row) for row in games)
    Path(args.out).write_text(json.dumps(head, indent=1)[:-2] + f',\n "games": [\n{lines}\n ]\n}}\n')
    report([args.out])


# ------------------------------------------------------------------------------------------- the table
def late(row, robots=ROBOTS):
    return [event for name in robots for event in row["steps_outside"][name] if event["seconds"] > AFTER]


def report(files):
    told = [json.loads(Path(file).read_text()) for file in files]
    print("| file | driver | games | a robot steps outside | chaser | evader | time outside per game | tags | falls | "
          f"steps outside with goal or target within {NEAR} m of the line |\n|" + "---|" * 10)
    for file, t in zip(files, told):
        rows = t["games"]
        share = [f"{100 * np.mean([bool(late(r, robots)) for r in rows]):.0f} %" for robots in (ROBOTS, ROBOTS[:1], ROBOTS[1:])]
        steps = [event for r in rows for event in late(r)]
        near = sum(any(e[key] is not None and e[key] < NEAR for key in ("goal", "target")) for e in steps)
        outside = np.mean([sum(r["seconds_outside"].values()) for r in rows])
        print(f"| {Path(file).stem} | {t['driver']} | {len(rows)} | {' | '.join(share)} | {outside:.2f} s | "
              f"{sum(r['outcome'] == 'tag' for r in rows)} | {sum(r['outcome'].endswith('fell') for r in rows)} | {near} of {len(steps)} |")
    first = {r["seed"]: r for r in told[0]["games"]}
    for file, t in zip(files[1:], told[1:]):
        rows = {r["seed"]: r for r in t["games"]}
        if rows.keys() != first.keys() or any(rows[s]["evader_start"] != first[s]["evader_start"] for s in rows):
            print(f"{Path(file).stem}: other starts than {Path(files[0]).stem}, no differences")
            continue
        for name, test in (("a robot steps outside", lambda r: bool(late(r))), ("tags", lambda r: r["outcome"] == "tag")):
            d = np.array([float(test(rows[s])) - float(test(first[s])) for s in rows])
            print(f"{Path(file).stem} minus {Path(files[0]).stem}, {name}: {100 * d.mean():+.1f} points "
                  f"(standard error {100 * d.std(ddof=1) / math.sqrt(len(d)):.1f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("play", "report"))
    parser.add_argument("files", nargs="*", help="for report")
    parser.add_argument("--policy", help="directory with policy.onnx and meta.json")
    parser.add_argument("--doors")
    parser.add_argument("--out")
    parser.add_argument("--driver", choices=("present", "changed"), default="present")
    parser.add_argument("--starts", help="result of the present driver, for --driver changed")
    parser.add_argument("--first", type=int, default=7000)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.what == "report":
        if not args.files:
            parser.error("report needs a file")
        report(args.files)
        return
    if not (args.policy and args.doors and args.out):
        parser.error("--policy, --doors and --out are needed")
    if (args.driver == "changed") != bool(args.starts):
        parser.error("--driver changed goes with --starts, the result of the present driver")
    play(args)


if __name__ == "__main__":
    main()
