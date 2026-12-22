#!/usr/bin/env python3
"""Which moves a policy can make in the WCT arena: getting onto each platform, over it, and down from it.

    python humanoid/moves.py --out DIR [--workers 16] [--seeds 4] [--policy DIR] [--arena arena/wct_quad.xml]

Every trial starts standing and gives one constant command, as a language model would:
  up      run or walk straight at a side of the platform, stop once on top; done when it then stands there for 2 s
  over    the same without stopping; done when it stands on the floor 0.5 m beyond the far side within 12 s
  down    from the middle of the platform straight off a side; done when it stands on the floor 0.5 m beyond the edge

The table gives successes by side, and for `up` and `over` by the distance of the start from the platform.  moves.json
holds every trial; `routes` in it is the summary a planner needs: the best way to make each move and its success.
"""
import argparse
import json
import math
import multiprocessing
import sys
from pathlib import Path

import mujoco
import numpy as np

import check_svm
import svm
import terrain
from check_svm import STANDING, climb, world_in

DISTANCES = (0.9, 1.3, 1.7, 2.1, 2.6, 3.0)
GAITS = {"walk": svm.WALK, "run": svm.RUN}


def prepare(arena, way):
    world = world_in(arena, ("g1",), "training")
    parts = check_svm.cached(("parts", arena), lambda: terrain.solid_parts(world.model))
    return world, *parts[way["platform"]]


def up(arena, way, gait, distance, seed):
    world, low, high = prepare(arena, way)
    start = [way["edge"][k] - distance * way["heading"][k] for k in (0, 1)]
    return climb(world, low, high, start, way["heading"], distance, GAITS[gait], seed)


def drive(world, start, z, heading, gait, seconds, beyond):
    """Stand 0.6 s at `start`, then go straight; whether the robot gets `beyond` metres along and stands there."""
    (x0, y0), down, peak = start, 0, 0.0
    world.settle()
    for step in range(30 + round(seconds / world.dt)):
        world.step({"g1": svm.STAND if step < 30 else GAITS[gait]})
        x, y, height, _, upright = world.pose("g1")
        along = (x - x0) * heading[0] + (y - y0) * heading[1]
        peak, down = max(peak, height), down + 1 if height < 0.45 else 0
        if down > 50:
            return {"success": False, "result": "fell", "peak_z": float(peak), "along": float(along)}
        if along > beyond and height < 1.0 and upright > STANDING:
            return {"success": True, "result": "done", "peak_z": float(peak), "along": float(along),
                    "seconds": (step - 30) * world.dt}
    return {"success": False, "result": "stopped" if along < beyond else "not down", "peak_z": float(peak),
            "along": float(along)}


def over(arena, way, gait, distance, seed):
    world, low, high = prepare(arena, way)
    heading = way["heading"]
    start = [way["edge"][k] - distance * heading[k] for k in (0, 1)]
    world.place("g1", *start, math.atan2(heading[1], heading[0]), seed=seed)
    depth = abs((high - low)[0] * heading[0] + (high - low)[1] * heading[1])
    return drive(world, start, 0.0, heading, gait, 12.0, distance + depth + 0.5)


def down(arena, way, gait, seed):
    """Off the side that `way` comes from, so against its heading."""
    world, low, high = prepare(arena, way)
    heading = [-h for h in way["heading"]]
    middle = 0.5 * (low + high)
    start = [middle[k] if heading[k] else way["edge"][k] for k in (0, 1)]
    world.place("g1", *start, math.atan2(heading[1], heading[0]), z=float(high[2]), seed=seed)
    half = 0.5 * abs((high - low)[0] * heading[0] + (high - low)[1] * heading[1])
    return drive(world, start, float(high[2]), heading, gait, 8.0, half + 0.5)


check_svm.JOBS.update(up=up, over=over, down=down)


def ways_of(arena):
    """Every side of every platform with at least 0.8 m of free floor before it, its edge point included."""
    model = mujoco.MjModel.from_xml_path(arena)
    parts = terrain.solid_parts(model)
    out = []
    for name in terrain.platforms(model, parts, lowest=0.25, highest=1.2):
        for way in terrain.approaches(parts, name, bounds=terrain.extent(model)):
            if way["run_up"] >= 0.8:
                way["edge"] = [way["start"][k] + way["run_up"] * way["heading"][k] for k in (0, 1)]
                out.append(way)
    return out


def count(rows):
    return f"{sum(r['success'] for r in rows)}/{len(rows)}" if rows else "-"


def start(assets, policy):
    check_svm.start_worker(assets, policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--arena", default=str(check_svm.WCT))
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ways = ways_of(args.arena)
    with multiprocessing.get_context("spawn").Pool(args.workers, start, (args.assets, args.policy)) as pool:
        tables, broken = {}, 0
        for move in ("up", "over", "down"):
            jobs = [dict(arena=args.arena, way=w, gait=g, seed=s, **extra) for w in ways for g in GAITS
                    for extra in ([dict(distance=d) for d in DISTANCES if d <= w["run_up"] + 0.05]
                                  or [dict(distance=w["run_up"])] if move != "down" else [{}])
                    for s in range(args.seeds)]
            print(f"\n== {move}", flush=True)
            tables[move], errors = check_svm.run_jobs(pool, move, jobs)
            broken += errors
    routes = []
    for move in ("up", "over"):
        print(f"\n  {move}: {'platform':<11}{'side':>5}{'top':>6}{'front':>8}  "
              + "".join(f"{f'{g} {d:.1f}':>10}" for g in GAITS for d in DISTANCES))
        for w in ways:
            rows = [r for r in tables[move] if r["way"]["platform"] == w["platform"] and r["way"]["side"] == w["side"]]
            print(f"  {'':<{len(move) + 2}}{w['platform']:<11}{w['side']:>5}{w['top']:>6.2f}"
                  f"{'closed' if w['closed'] else 'open':>8}  "
                  + "".join(f"{count([r for r in rows if r['gait'] == g and abs(r['distance'] - d) < 0.06]):>10}"
                            for g in GAITS for d in DISTANCES))
            options = {}
            for r in rows:
                options.setdefault((r["gait"], r["distance"]), []).append(r["success"])
            (gait, distance), best = max(options.items(), key=lambda kv: (np.mean(kv[1]), kv[0][0] == "run"))
            routes.append({"move": move, "platform": w["platform"], "side": w["side"], "top": w["top"], "gait": gait,
                           "distance": distance, "success": float(np.mean(best)), "edge": w["edge"],
                           "heading": w["heading"]})
    print(f"\n  down: {'platform':<11}{'side':>5}{'top':>6}" + "".join(f"{g:>8}" for g in GAITS))
    for w in ways:
        rows = [r for r in tables["down"] if r["way"]["platform"] == w["platform"] and r["way"]["side"] == w["side"]]
        cells = {g: [r for r in rows if r["gait"] == g] for g in GAITS}
        print(f"        {w['platform']:<11}{w['side']:>5}{w['top']:>6.2f}" + "".join(f"{count(c):>8}" for c in cells.values()))
        gait = max(cells, key=lambda g: (np.mean([r["success"] for r in cells[g]] or [0.0]), g == "run"))
        routes.append({"move": "down", "platform": w["platform"], "side": w["side"], "top": w["top"], "gait": gait,
                       "success": float(np.mean([r["success"] for r in cells[gait]] or [0.0])), "edge": w["edge"],
                       "heading": [-h for h in w["heading"]]})
    for move in ("up", "over", "down"):
        good = [r for r in routes if r["move"] == move]
        sure = [f"{r['platform']} {r['side']}" for r in good if r["success"] >= 0.8]
        print(f"  {move}: {len(sure)} of {len(good)} sides have a way that works at least 4 times in 5: {', '.join(sure)}")
    (out / "moves.json").write_text(json.dumps({"routes": routes, "trials": tables}, indent=1, default=float))
    print(f"== MOVES: {'done' if not broken else 'ERRORS'}")
    return 0 if not broken else 1


if __name__ == "__main__":
    sys.exit(main())
