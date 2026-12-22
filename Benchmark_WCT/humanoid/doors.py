#!/usr/bin/env python3
"""How well the driver itself takes a robot over each platform: the doors that a chase may use.

    python humanoid/doors.py --moves RESULTS/moves.json --out DIR [--policy DIR] [--spot-turns] [--trials 24]

moves.py tries every move four times from a perfect start, lined up and standing still.  The best of some ten run-ups
with four trials each looks better than it is, and in a chase the robot comes from anywhere and lines up by itself: a
policy that had climbed the 1.1 m Frontline 4 times of 4 fell there again and again in job 2273958.  Here the driver of
navigate.py does all of it: the robot stands 0.3 to 1.5 m behind the run-up and up to 0.7 m aside, facing anywhere;
the driver lines it up, takes it over and away.  A policy that turns on the spot is lined up as moves.py starts it:
standing at the run-up point, square to the edge.

A trial is `over` when the driver has it over and it is still up 1.5 s later; `fell` when the pelvis stays under 0.45 m
for half a second; `missed` when the driver gives the door up; else `late` after 20 s.  For every side the two run-ups
that did best in moves.py are tried, and the better one is kept.

doors.json: for every door its gait and run-up, the trials and what became of them, the median seconds.
navigate.proven_doors uses those that are over in at least PROVEN of the trials and fall in at most FALLS of them.
"""
import argparse
import json
import math
import multiprocessing
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

import navigate
import svm
import terrain
from match import ARENA, DOWN

NAME = "chaser"
LEAST = 0.5                      # least success in moves.py of a run-up that is tried
CHOICES = 2                      # run-ups tried for every side


def candidates(path, parts):
    """The doors to try: for every side the best run-ups of moves.py."""
    sides = {}
    for r in json.loads(Path(path).read_text())["trials"]["over"]:
        way = r["way"]
        sides.setdefault((way["platform"], way["side"]), {}).setdefault((r["gait"], r["distance"]), []).append(r)
    out = []
    for (platform, side), options in sides.items():
        rated = sorted(options.items(), key=lambda kv: (-np.mean([r["success"] for r in kv[1]]), -min(kv[0][1], 2.1)))
        for (gait, distance), rows in rated[:CHOICES]:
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


def trial(job):
    assets, policy, door, seed, spot_turns, arena = job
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
            if floor.room_at(x, y) > 0.4 and max(abs(x), abs(y)) < 5.9 and near[cell] < 4.0:
                break
        else:
            x, y = the.at(the.run_up)
        world.place(NAME, x, y, rng.uniform(-math.pi, math.pi), z=0.0, seed=seed)
        world.settle()
        driver = navigate.Driver(floor, spot_turns=spot_turns)
        driver.phase, driver.door, driver.began = "line up", 0, 25
        goal, down, landed = the.end, 0, None
        for step in range(round(20.0 / world.dt)):
            pose = world.pose(NAME)
            command = svm.STAND if step < 25 else driver.command(step, pose, world.speed(NAME), goal)
            world.step({NAME: command})
            down = down + 1 if world.pose(NAME)[2] < DOWN else 0
            events = [e["what"] for e in driver.log]
            if down > 25:
                return {"result": "fell", "seconds": step * world.dt, "at": [round(float(v), 2) for v in world.pose(NAME)[:3]],
                        "phase": driver.phase if landed is None else "landed"}
            if landed is None and "over" in events:
                landed = step
            if landed is not None and step - landed > 75:
                return {"result": "over", "seconds": landed * world.dt}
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
    jobs = [(args.assets, args.policy, door, seed, args.spot_turns, str(args.arena)) for door in doors for seed in range(args.trials)]
    print(f"doors to try: {len(doors)}, {args.trials} trials each", flush=True)
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(trial, jobs, chunksize=2)
    kept, rows, errors = {}, [], 0
    for k, door in enumerate(doors):
        mine = results[k * args.trials: (k + 1) * args.trials]
        tally = {what: sum(r["result"] == what for r in mine) for what in ("over", "fell", "missed", "late", "no room", "error")}
        errors += tally["error"]
        times = [r["seconds"] for r in mine if r["result"] == "over"]
        row = {**door, "trials": len(mine), **tally, "seconds": float(np.median(times)) if times else None,
               "falls": [r for r in mine if r["result"] == "fell"][:4]}
        rows.append(row)
        key = (door["platform"], door["side"])
        if key not in kept or (row["over"], -row["fell"]) > (kept[key]["over"], -kept[key]["fell"]):
            kept[key] = row
    best = list(kept.values())
    good = [d for d in best if d["over"] / d["trials"] >= navigate.PROVEN and d["fell"] / d["trials"] <= navigate.FALLS]
    (out / "doors.json").write_text(json.dumps({"policy": args.policy, "moves": args.moves, "doors": best, "tried": rows,
                                                "trials": [{**r, "door": k // args.trials} for k, r in enumerate(results)]}, indent=1))
    print("\n| door | top m | gait | run-up m | moves.py | over | fell | missed | late | median s | used |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for d in sorted(rows, key=lambda d: (d["platform"], d["side"], -d["over"])):
        used = "yes" if any(d is g for g in good) else "no"
        print(f"| {d['platform']} from {d['side']} | {d['top']:.2f} | {'run' if d['gait'] >= svm.RUN else 'walk'} | {d['run_up']:.1f} | "
              f"{d['in_moves']:.2f} | {d['over']}/{d['trials']} | {d['fell']} | {d['missed']} | {d['late']} | "
              f"{'–' if d['seconds'] is None else format(d['seconds'], '.1f')} | {used} |")
    for r in results:
        if r["result"] == "error":
            print(r["error"])
            break
    print(f"\n== DOORS: {'PASS' if not errors else 'ERROR'} ({len(good)} of {len(best)} doors good enough, {time.time() - began:.0f} s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
