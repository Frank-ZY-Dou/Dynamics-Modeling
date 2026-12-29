#!/usr/bin/env python3
"""How well the driver itself takes a robot over each platform: the doors that a chase may use.

    python humanoid/doors.py --moves RESULTS/moves.json --out DIR [--policy DIR] [--spot-turns] [--trials 24]

moves.py tries every move four times from a perfect start, lined up and standing still.  The best of some ten run-ups
with four trials each looks better than it is, and in a chase the robot comes from anywhere and lines up by itself: a
policy that had climbed the 1.1 m Frontline 4 times of 4 fell there again and again in job 2273958.  Here the driver of
navigate.py does all of it: the robot stands 0.3 to 1.5 m behind the run-up and up to 0.7 m aside, facing anywhere;
the driver lines it up, takes it over and away.  A policy that turns on the spot is lined up as moves.py starts it:
standing at the run-up point, square to the edge.

A trial is `over` when the robot was over the board, has come down beyond its far edge, as the driver of a game counts it, and is still up 1.5 s
later; `through` when it got to the other side but was never above the deck: the robot model has no collision shape at its neck, and a thin beam at
that height can slip between head and shoulders, which no real robot would survive; `fell` and `out` as the referee of a game judges it
(referee.py); `missed` when the driver gives the door up; else `late` after 20 s.  For every side the run-ups that did best in moves.py are tried,
the best at a walk and the best at a run among them: a third of --trials each, and the rest for those that can still be good enough after them.
Of those that are, the one is kept that takes the least time for a crossing that succeeds, for a crossing is worth taking only if it is quicker
than the way round; and it has to show that it is good enough again, in --trials new trials.  These are what doors.json says of it: what was chosen
because it went well is not proven by the trials that it was chosen for.

doors.json: for every door its gait and run-up, the trials and what became of them, and the median seconds of a crossing: from when the robot is
within half a metre of the run-up point, for the way there is counted with the other ways, until it is down on the other side.
navigate.proven_doors uses those that are over in at least PROVEN of the trials and fall in at most FALLS of them.
"""
import argparse
import json
import math
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

import navigate
import processes
import svm
import terrain
from referee import ARENA, Footing, hips_out

NAME = "chaser"
MOTION = Path(__file__).resolve().parent.parent / "data" / "wct_moves_robust_s2" / "motion.json"
LEAST = 0.5                      # least success in moves.py of a run-up that is tried
NEAR = 0.5                       # metres from the run-up point within which a crossing begins
CHOICES = 2                      # run-ups tried for every side, and one at the other gait if they are at the same


def candidates(path, parts):
    """The doors to try: for every side the best run-ups of moves.py."""
    sides = {}
    for r in json.loads(Path(path).read_text())["trials"]["over"]:
        way = r["way"]
        sides.setdefault((way["platform"], way["side"]), {}).setdefault((r["gait"], r["distance"]), []).append(r)
    out = []
    for (platform, side), options in sides.items():
        rated = sorted(options.items(), key=lambda kv: (-np.mean([r["success"] for r in kv[1]]), -min(kv[0][1], 2.1)))
        some = rated[:CHOICES]
        some += [option for option in rated if option[0][0] not in {gait for (gait, _), _ in some}][:1]
        for (gait, distance), rows in some:
            rate = float(np.mean([r["success"] for r in rows]))
            if rate < LEAST:
                continue
            way, (low, high) = rows[0]["way"], parts[platform]
            heading = way["heading"]
            beyond = abs((high - low)[0] * heading[0] + (high - low)[1] * heading[1]) + 0.6
            out.append({"platform": platform, "side": side, "gait": svm.RUN if gait == "run" else svm.WALK,
                        "run_up": float(distance), "edge": list(way["edge"]), "heading": list(heading),
                        "end": [way["edge"][k] + beyond * heading[k] for k in (0, 1)], "top": float(high[2]),
                        "in_moves": rate})
    return out


def along(door, x, y):
    """Metres beyond the edge of a door, along it."""
    return (x - door.edge[0]) * door.heading[0] + (y - door.edge[1]) * door.heading[1]


def trial(job):
    assets, policy, door, seed, spot_turns, arena, motion = job
    try:
        world, _ = svm.build(svm.Release(assets, policy), arena, (NAME,), "training")
        parts, pipes = terrain.arena(world.model, (NAME,))
        the = navigate.Door("over", door["platform"], door["side"], door["gait"], door["run_up"], tuple(door["edge"]),
                            tuple(door["heading"]), tuple(door["end"]), door["top"], 1.0)
        floor = navigate.ArenaMap(parts, [the], radius=0.30, tubes=pipes, bounds=terrain.extent(world.model))
        if not floor.doors:
            return {"result": "no room", "seconds": None}
        rng = np.random.default_rng([seed, zlib.crc32(f"{door['platform']} {door['side']}".encode())])
        near = floor.reach(*the.at(the.run_up), towards=True, shut=(0,))
        for _ in range(400):
            back, aside = rng.uniform(0.3, 1.5), rng.uniform(-0.7, 0.7)
            px, py = the.at(the.run_up + back)
            x, y = px - aside * the.heading[1], py + aside * the.heading[0]
            cell = floor.index(x, y)
            if floor.gear[floor._cell(x, y)] > 0.4 and floor.edge[floor._cell(x, y)] > 0.2 and near[cell] < 4.0:
                break
        else:
            x, y = the.at(the.run_up)
        world.place(NAME, x, y, rng.uniform(-math.pi, math.pi), z=0.0, seed=seed)
        world.settle()
        line, feet = tuple(half + terrain.LINE for half in floor.bounds), Footing()
        driver = navigate.Driver(floor, line, navigate.Motion.read(motion or MOTION), spot_turns=spot_turns)
        driver.phase, driver.door, driver.began, driver.insist = "line up", 0, 25, True
        goal, landed, above, began, board = the.end, None, False, None, parts[door["platform"]]
        mark, far = the.at(the.run_up), math.dist(the.edge, the.end) - 0.6                # where it begins; the depth of the board
        for step in range(round(20.0 / world.dt)):
            pose = world.pose(NAME)
            command = svm.STAND if step < 25 else driver.command(step, pose, world.velocity(NAME), goal)
            world.step({NAME: command})
            x, y, z = world.pose(NAME)[:3]
            above = above or navigate.over(board, x, y, z)
            if began is None and step >= 25 and (math.dist((x, y), mark) <= NEAR or driver.phase == "cross"):
                began = step
            events = [e["what"] for e in driver.log]
            ended = "fell" if feet.look(step, world.pose(NAME)) else "out" if hips_out(world.pose(NAME), line) else None
            if ended:
                return {"result": ended, "seconds": step * world.dt, "at": [round(float(v), 2) for v in world.pose(NAME)[:3]],
                        "phase": driver.phase if landed is None else "landed"}
            if landed is None and ("over" in events or "missed" in events and driver.phase == "floor" and along(the, x, y) > far):
                landed = step                                       # on the other side
            if landed is not None and step - landed > 75 and not feet.down:       # one that is down now gets up or has fallen
                return {"result": "over" if above and "over" in events else "missed" if above else "through", "seconds": (landed - began) * world.dt}
            if landed is None and ("missed" in events or "stuck" in events or driver.phase == "floor"):
                return {"result": "missed", "seconds": step * world.dt, "events": driver.log[-2:]}
        return {"result": "late", "seconds": None, "phase": driver.phase}
    except Exception:
        return {"result": "error", "seconds": None, "error": traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--moves", required=True, help="moves.json written by moves.py for that policy")
    parser.add_argument("--motion", help="motion.json written by motion.py for that policy (default: that of the reference controller)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--spot-turns", action="store_true")
    parser.add_argument("--arena", default=str(ARENA), help="the arena file the moves were measured in (without walls)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import mujoco
    parts = terrain.arena(mujoco.MjModel.from_xml_path(str(args.arena)))[0]
    doors, began = candidates(args.moves, parts), time.time()
    print(f"doors to try: {len(doors)}, {args.trials} trials each", flush=True)
    with processes.pool(args.workers) as pool:
        run = lambda some: list(pool.map(trial, [(args.assets, args.policy, door, seed, args.spot_turns, str(args.arena), args.motion) for door, seed in some], chunksize=2))
        told = certify(doors, args.trials, run)
    (out / "doors.json").write_text(json.dumps({"policy": args.policy, "moves": args.moves, **told}, indent=1) + "\n")
    say(told)
    errors = [r["error"] for d in (*told["tried"], *told["doors"]) for r in d["failures"] if r["result"] == "error"]
    if errors:
        print(errors[0])
    print(f"\n== DOORS: {'PASS' if not errors else 'ERROR'} ({sum(map(navigate.proven, told['doors']))} of {len(told['doors'])} doors proven, {time.time() - began:.0f} s)")
    return 1 if errors else 0


def tally(door, results):
    """What came of some trials of a door."""
    times = [r["seconds"] for r in results if r["result"] == "over"]
    return {**door, "trials": len(results), **{what: sum(r["result"] == what for r in results) for what in ("over", "fell", "out", "missed", "through", "late", "no room", "error")},
            "seconds": float(np.median(times)) if times else None, "failures": [r for r in results if r["result"] != "over"][:6]}


def hopeless(row, trials):
    """Whether a door cannot be good enough any more, however its other trials end."""
    return row["over"] + trials - row["trials"] < navigate.PROVEN * trials or row["fell"] + row["out"] > navigate.FALLS * trials


def certify(doors, trials, run):
    """{tried, doors}: every candidate with its first trials, and for every side the quickest that was good enough, with new trials, or else
    the one that came nearest to it.  run: a function from [(door, seed)] to what came of each."""
    first = math.ceil(trials / 3)
    found = run([(door, seed) for door in doors for seed in range(first)])
    found = [found[k * first: (k + 1) * first] for k in range(len(doors))]
    left = [k for k, door in enumerate(doors) if not hopeless(tally(door, found[k]), trials)]
    more = run([(doors[k], seed) for k in left for seed in range(first, trials)])
    for n, k in enumerate(left):
        found[k] = found[k] + more[n * (trials - first): (n + 1) * (trials - first)]
    tried = [tally(door, results) for door, results in zip(doors, found)]
    best, order = {}, lambda row: (navigate.proven(row), -row["seconds"] / row["over"] if navigate.proven(row) else (row["over"] - row["fell"] - row["out"]) / row["trials"])
    for row, door in zip(tried, doors):
        key = door["platform"], door["side"]
        if key not in best or order(row) > order(best[key][0]):
            best[key] = row, door
    again = [door for row, door in best.values() if navigate.proven(row)]
    found = run([(door, trials + seed) for door in again for seed in range(trials)])
    new = {(door["platform"], door["side"]): tally(door, found[k * trials: (k + 1) * trials]) for k, door in enumerate(again)}
    return {"tried": tried, "doors": [new.get(key, row) for key, (row, _) in best.items()]}


def say(told):
    print("\n| door | top m | gait | run-up m | moves.py | over | fell | out | missed | through | late | median s | used |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in sorted(told["doors"], key=lambda d: (d["platform"], d["side"])):
        print(f"| {d['platform']} from {d['side']} | {d['top']:.2f} | {'run' if d['gait'] >= svm.RUN else 'walk'} | {d['run_up']:.1f} | "
              f"{d['in_moves']:.2f} | {d['over']}/{d['trials']} | {d['fell']} | {d['out']} | {d['missed']} | {d['through']} | {d['late']} | "
              f"{'–' if d['seconds'] is None else format(d['seconds'], '.1f')} | {'yes' if navigate.proven(d) else 'no'} |")


if __name__ == "__main__":
    sys.exit(main())
