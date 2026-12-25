#!/usr/bin/env python3
"""What a controller makes of each of the fifteen commands: one robot alone on a flat floor.

    python humanoid/check_guest.py [--policy policies/holosoma_fastsac] [--seeds 3] [--commands 0,1,6]

For a controller of another maker (guests.py) this is the first look: whether it stands, walks, runs and turns as it is
told, and how fast.  Our own policies and the released one (no --policy) can be looked at in the same way.

Commands: stand 1 s, then 6 s of the command.  Measured over its last 5 s, in the frame of the robot's heading:
  ahead, left   mean speed of the pelvis along the commanded direction and across it, metres per second
  turn          degrees per second, + to the left
  top           the highest speed over half a second, for the running commands
  radius        ahead / turn, of a walking or running turn: the driver plans its arcs with it (navigate.py)
  drift         metres at the end: off the straight line, or, standing and turning on the spot, away from the place
Changes: 3 s of the first command, 3 s of the second.  `takes`: seconds until the robot stands (under 0.15 m/s, and no
longer turning), has turned by 90 degrees, or runs at 9/10 of its speed; `on` is how far it still gets along its old
heading meanwhile, and `turned` by how much it turns.

A robot fell when its pelvis was ever below 0.45 m.  Seeds differ in the delay of the camera image and in when the
command comes (each a little later in the step), so that a walk without eyes is not the same walk every time.
"""
import argparse
import math
import sys

import numpy as np

import svm

FALLEN, STILL, SETTLED = 0.45, 0.15, 50                       # metres; metres per second; control steps left out
STAND, WALK, RUN = svm.STAND, svm.WALK, svm.RUN
TURNS = [gait + side for gait in (WALK, RUN) for side in (svm.LEFT_45, svm.LEFT_90, svm.RIGHT_45, svm.RIGHT_90)]
PLACE = (STAND, 12, 13)                                       # commands that are meant to stay where they are
CHANGES = ((RUN, STAND), (RUN, WALK + svm.LEFT_90), (RUN, WALK + svm.RIGHT_90), (RUN, RUN + svm.LEFT_90),
           (RUN, RUN + svm.RIGHT_90), (WALK + svm.LEFT_90, RUN), (WALK + svm.RIGHT_90, RUN), (12, STAND), (13, STAND))


def follow(world, plan, seed):
    """The robot under `plan`, (command, control steps) one after the other: x, y, height, heading (unwrapped), speed
    ahead and speed to the left after every step."""
    world.clear()
    world.place("g1", 0.0, 0.0, 0.0, seed=seed)
    world.settle()
    at, rows = world.pilots["g1"].at, []
    for command, steps in plan:
        for _ in range(steps):
            world.step({"g1": command})
            x, y, z, yaw, _ = world.pose("g1")
            vx, vy = world.data.qvel[at.root_dof: at.root_dof + 2]
            rows.append((x, y, z, yaw, math.cos(yaw) * vx + math.sin(yaw) * vy, math.cos(yaw) * vy - math.sin(yaw) * vx))
    rows = np.array(rows)
    rows[:, 3] = np.unwrap(rows[:, 3])
    return rows


def smooth(values, width):
    return np.convolve(values, np.ones(width) / width, mode="valid")


def measure(world, command, seed):
    before = 50 + 7 * seed
    track = follow(world, [(STAND, before), (command, 300)], seed)
    fell, start, own = track[:, 2].min() < FALLEN, track[before - 1], track[before + SETTLED:]
    seconds = (len(own) - 1) * world.dt
    dx, dy = own[-1, 0] - start[0], own[-1, 1] - start[1]
    off = math.hypot(dx, dy) if command in PLACE else abs(math.cos(start[3]) * dy - math.sin(start[3]) * dx)
    return {"fell": fell, "ahead": own[:, 4].mean(), "left": own[:, 5].mean(), "drift": off,
            "turn": math.degrees(own[-1, 3] - own[0, 3]) / seconds,
            "top": smooth(np.hypot(own[:, 4], own[:, 5]), 25).max()}


def change(world, first, second, seed, steady):
    """From one command to another; `steady` is what was measured of each command alone."""
    before = 200 + 7 * seed
    track = follow(world, [(STAND, 50), (first, before - 50), (second, 150)], seed)
    old, after, speed = track[before - 1], track[before:], np.hypot(track[:, 4], track[:, 5])
    turned = np.degrees(after[:, 3] - old[3])
    if second == STAND:
        holds = (speed[before:] < STILL) & (np.abs(np.gradient(after[:, 3], world.dt)) < STILL)
    elif second == RUN:
        holds = smooth(after[:, 4], 10) > 0.9 * steady[RUN]["ahead"]
    else:
        holds = np.abs(turned) >= 90.0
    fell, taken = track[:, 2].min() < FALLEN, int(np.argmax(holds)) if holds.any() else None
    on = math.cos(old[3]) * (after[:, 0] - old[0]) + math.sin(old[3]) * (after[:, 1] - old[1])
    return {"fell": fell, "speed": speed[before - 25: before].mean(), "takes": None if taken is None else (taken + 1) * world.dt,
            "on": None if taken is None else on[: taken + 1].max(), "turned": None if taken is None else turned[taken]}


def mean(rows, key, digits=2):
    values = [r[key] for r in rows if r[key] is not None and not r["fell"]]
    return format(np.mean(values), f".{digits}f") if values else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of a policy (policy.onnx and meta.json), in place of the released one")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--commands", help="only these, comma separated, and the changes between them")
    args = parser.parse_args()
    release = svm.Release(args.assets, args.policy)
    world, _ = svm.build(release, svm.boxes_spec([]), ["g1"])
    names, falls, trials, steady = release.meta["commands"], 0, 0, {}
    chosen = [int(c) for c in args.commands.split(",")] if args.commands else range(len(names))
    print(f"{args.policy or 'released policy'}: {release.meta.get('family', 'super_visual_mimic')}, {args.seeds} of each\n")
    print("| command | ahead m/s | left m/s | turn deg/s | top m/s | radius m | drift m | fell |\n|---|---|---|---|---|---|---|---|")
    for command in chosen:
        rows = [measure(world, command, seed) for seed in range(args.seeds)]
        up = [r for r in rows if not r["fell"]] or rows
        steady[command] = {key: float(np.mean([r[key] for r in up])) for key in ("ahead", "turn")}
        falls, trials = falls + sum(r["fell"] for r in rows), trials + len(rows)
        radius = f"{abs(steady[command]['ahead'] / math.radians(steady[command]['turn'])):.2f}" if command in TURNS else ""
        print(f"| {command} {names[command]} | {mean(rows, 'ahead')} | {mean(rows, 'left')} | {mean(rows, 'turn', 0)} | "
              f"{mean(rows, 'top') if RUN <= command <= RUN + 4 else ''} | {radius} | "
              f"{'' if command in TURNS else mean(rows, 'drift')} | {sum(r['fell'] for r in rows)}/{len(rows)} |", flush=True)
    print("\n| change | m/s before | takes s | on m | turned deg | fell |\n|---|---|---|---|---|---|")
    for first, second in (pair for pair in CHANGES if set(pair) <= set(chosen)):
        rows = [change(world, first, second, seed, steady) for seed in range(args.seeds)]
        falls, trials = falls + sum(r["fell"] for r in rows), trials + len(rows)
        print(f"| {names[first]} -> {names[second]} | {mean(rows, 'speed')} | {mean(rows, 'takes')} | {mean(rows, 'on')} | "
              f"{mean(rows, 'turned', 0)} | {sum(r['fell'] for r in rows)}/{len(rows)} |", flush=True)
    print(f"\n{falls} falls in {trials} trials")
    return 0


if __name__ == "__main__":
    sys.exit(main())
