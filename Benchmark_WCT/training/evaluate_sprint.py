#!/usr/bin/env python3
"""How fast a cerebellum runs, and whether it stays on its feet when it is pushed again and again.

    python training/evaluate_sprint.py --policy DIR --out NAME.json [--fast 14] [--first 1000 --count 32] [--tests floor,mixed,pushes]
    python training/evaluate_sprint.py --report OLD.json NEW.json

  floor     one robot on an empty floor.  Six plans: the command to run (6) or --fast for 8 s and a stop; the same with a push of
            0.6 m/s in a random direction every 1.5 s, with the greatest height of the pelvis from the command until the
            stop: a policy that leaps from nothing shows there, above LEAP; --fast into a turn of 90 degrees per second; and 1.2 s of --fast
  mixed     for each of SVM's commands 0 to 13: three times --fast and that command by turns, each for a random time, then a stop.
            Every second seed gets the small pushes
  pushes    on free floor of the 12 m Quad with walls, standing or walking, up to six hard pushes in a row, as in
            version1/training/evaluate_getup.py: the first of 1.8 to 2.8 m/s, each later one 0.6 m/s harder.  Counted are those
            that the robot stands before it falls

A policy without a fast run of its own is asked to run: --fast 6.  Speeds are those of the pelvis over the floor.  Played with
the code of version 1 of the game; the robot and its physics are those of version 2.  CPU only: 32 seeds take about two minutes on 16 cores.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "version1" / "training"))

import evaluate_getup as getup  # noqa: E402
from evaluate_getup import svm  # noqa: E402

RATE, FALLEN, LEAP, NUDGE = 50, 0.45, 0.92, 0.6    # control steps per second; metres; metres; metres per second
STAND, RUN, RUN_LEFT = 0, 6, 8
ME = "runner"
MIXED = range(14)
floor = bench = None                               # the worlds of this process


def plans(fast):
    return {"run": [(1, STAND), (8, RUN), (3, STAND)], "fast": [(1, STAND), (8, fast), (3, STAND)],
            "run, pushed": [(1, STAND), (8, RUN), (3, STAND)], "fast, pushed": [(1, STAND), (8, fast), (3, STAND)],
            "fast, turn": [(1, STAND), (2.5, fast), (1, RUN_LEFT), (1.5, fast), (2.5, STAND)],
            "short": [(1, STAND), (1.2, fast), (3, STAND)]}


def go(plan, seed, rng, pushed, until=math.inf):
    """Play a plan on the empty floor.  Returns the poses, one per control step; the robot is down when it is below FALLEN."""
    floor.place(ME, 0, 0, 0, seed=seed)
    root, poses = floor.pilots[ME].at.root_dof, []
    for seconds, command in plan:
        for _ in range(int(seconds * RATE)):
            if pushed and (len(poses) + 1) % 75 == 0 and len(poses) + 1 < until:
                angle = rng.uniform(0, 2 * np.pi)
                floor.data.qvel[root:root + 2] += NUDGE * np.array([np.cos(angle), np.sin(angle)])
            floor.step({ME: command})
            poses.append([float(x) for x in floor.pose(ME)[:4]])
    return np.array(poses)


def on_floor(name, plan, seed):
    poses = go(plan, seed, np.random.default_rng([seed, 14]), "pushed" in name, 500)
    speed = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) * RATE
    yaw = np.degrees(np.unwrap(poses[:, 3]))
    row = {"plan": name, "seed": seed, "fell": bool(poses[:, 2].min() < FALLEN)}
    if name in ("run", "fast", "run, pushed", "fast, pushed"):
        row.update(speed=speed[150:450].mean(), best_second=np.convolve(speed, np.ones(RATE) / RATE, "valid").max(),
                   stop=speed[450:].sum() / RATE, turned=abs(yaw[449] - yaw[50]),
                   highest=poses[50:450, 2].max())
    elif name == "fast, turn":
        row.update(turned=yaw[224] - yaw[174])
    else:
        row.update(way=speed[50:110].sum() / RATE, stop=speed[110:].sum() / RATE)
    return {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}


def mixed(command, fast, seed):
    rng = np.random.default_rng([seed, command, 77])
    plan = [(1.0, STAND)]
    for _ in range(3):
        plan += [(rng.uniform(0.4, 3), fast), (rng.uniform(0.3, 2), command)]
    poses = go([*plan, (2.0, STAND)], seed, rng, seed % 2 == 1)
    return {"command": command, "seed": seed, "pushed": seed % 2 == 1, "fell": bool(poses[:, 2].min() < FALLEN)}


def pushes(seed):
    fell, walking, given = bench.push_over(np.random.default_rng([seed, 1]), seed)
    return {"seed": seed, "walking": walking, "stood": len(given) - fell, "fell": fell}


def one(job):
    global floor, bench
    test, policy, fast, seed, what = job
    if test == "pushes":
        bench = bench or getup.Bench(policy)
        return test, pushes(seed)
    if floor is None:
        spec = mujoco.MjSpec()
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[200, 200, 0.1], name="floor")
        floor = svm.build(svm.Release(policy=policy), spec, [ME], seed=0)[0]
    return test, (on_floor(what, plans(fast)[what], seed) if test == "floor" else mixed(what, fast, seed))


def play(args):
    policy, seeds = str(args.policy.resolve()), range(args.first, args.first + args.count)
    whats = {"floor": plans(args.fast), "mixed": MIXED, "pushes": [None]}
    jobs = [(test, policy, args.fast, s, what) for test in args.tests.split(",") for what in whats[test] for s in seeds]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(one, jobs, chunksize=4))
    result = {"policy": args.policy.name, "sha256": hashlib.sha256((args.policy / "policy.onnx").read_bytes()).hexdigest(),
              "fast": args.fast, "first": args.first, "count": args.count}
    result.update({test: [row for t, row in rows if t == test] for test in ("floor", "mixed", "pushes")})
    lines = [f' "{key}": ' + (json.dumps(value) if not isinstance(value, list) else "[\n" + ",\n".join("  " + json.dumps(row) for row in value) + "\n ]")
             for key, value in result.items() if value != []]
    args.out.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    report([args.out])


def report(files):
    for file in files:
        r = json.loads(file.read_text())
        print(f"{r['policy']}  {r['sha256'][:12]}  fast run: command {r['fast']}  seeds {r['first']} to {r['first'] + r['count'] - 1}")
        for name in dict.fromkeys(row["plan"] for row in r.get("floor", [])):
            rows = [row for row in r["floor"] if row["plan"] == name]
            up = [row for row in rows if not row["fell"]]
            cells = [f"{key} {np.mean([row[key] for row in up]):.2f}" for key in rows[0] if key not in ("plan", "seed", "fell")] if up else []
            slowest = f"  slowest {min(row['speed'] for row in up):.2f}" if up and "speed" in up[0] else ""
            leaps = f"  leapt from nothing {sum(row['highest'] > LEAP for row in rows)}" if "highest" in rows[0] else ""
            print(f"  {name:<13} fell {len(rows) - len(up)} of {len(rows)}  {'  '.join(cells)}{slowest}{leaps}")
        if "mixed" in r:
            print(f"  mixed         fell {sum(row['fell'] for row in r['mixed'])} of {len(r['mixed'])}")
        if "pushes" in r:
            stood = [row["stood"] for row in r["pushes"]]
            print(f"  pushes        stood {np.mean(stood):.2f} in a row, fell in the end {sum(row['fell'] for row in r['pushes'])} of {len(stood)}")
    results = [json.loads(file.read_text()).get("pushes") for file in files]
    if len(files) == 2 and all(results):
        old, new = ({row["seed"]: row["stood"] for row in rows} for rows in results)
        gain = np.array([new[s] - old[s] for s in old if s in new], float)
        print(f"  pushes stood, second less first: {gain.mean():+.2f}, standard error {gain.std(ddof=1) / math.sqrt(len(gain)):.2f}, the same {len(gain)} seeds")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fast", type=int, default=14, help="the command of the fast run")
    parser.add_argument("--first", type=int, default=1000)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--tests", default="floor,mixed,pushes")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--report", type=Path, nargs="+", help="print what these results say; two: also the difference")
    args = parser.parse_args()
    if args.report:
        return report(args.report)
    if not (args.policy and args.out):
        parser.error("--policy and --out, or --report")
    play(args)


if __name__ == "__main__":
    main()
