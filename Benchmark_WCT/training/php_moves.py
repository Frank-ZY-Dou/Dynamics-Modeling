#!/usr/bin/env python3
"""Motions that SVM's policy lacks and a chase needs, made with PHP's motion matching.

    cd WORK && PHP_MOTION_DATABASE_DIR=... <php python> training/php_moves.py --out DATA/moves [--jobs 16]

The policy only walks and runs forwards.  In front of a block it cannot turn round or step back, and gets stuck
(humanoid/diagnose.py, `escape`).  SVM's direction command has three unused entries; they become

    12 turn left on the spot      13 turn right on the spot      14 step back

The motions are written as steps for PHP's generator, like SVM's own courses (scripts/php_courses.py of its
repository, Apache License 2.0), in four groups:
  spot      stand, one or two turns of 45 to 180 degrees or steps back, stand
  go        walk or run, stop, turn or step back, go on in the new direction
  top       climb onto a platform of 0.58 or 0.76 m, stop there, turn round or not, and climb down
  block     `go` again with other numbers; make_clips.py puts blocks in front of the robot where it stops

Turning on the spot is asked for as walking at 0.05 m/s: below 0.01 m/s PHP's matcher holds a standing pose and only
swivels it.  Stepping back is a negative speed; the database holds backpedal clips.

Runs with the Python of PHP's motion-matching environment.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent.parent / "third_party" / "svm" / "source" / "src" / "supervisualmimic" / "scripts"
STAND, WALK, RUN, LEFT, RIGHT, BACK = 0, 1, 6, 12, 13, 14
WALKING, RUNNING, CREEP, BACKWARD = 0.8, 2.2, 0.05, -0.6
TURNS = (45.0, 90.0, 135.0, 180.0)


def leg(speed, command, seconds, angle=0.0):
    return {"type": "locomotion", "speed": speed, "angle": angle, "duration": seconds, "vel_cmd_idx": command}


def stand(seconds):
    return {"type": "segment", "speed": 0.0, "angle": 0.0, "duration": seconds, "vel_cmd_idx": STAND}


def skill(name, command):
    return {"type": "skill", "skill_name": name, "vel_cmd_idx": command}


def turn(rng, angles=TURNS):
    angle = float(rng.choice(angles)) * (1 if rng.random() < 0.5 else -1)
    return leg(CREEP, LEFT if angle > 0 else RIGHT, abs(angle) / float(rng.uniform(80.0, 120.0)), angle)


def back(rng):
    return leg(BACKWARD, BACK, float(rng.uniform(0.6, 1.8)))


def spot(rng):
    steps = [stand(1.0)]
    for _ in range(int(rng.integers(1, 3))):
        steps += [turn(rng) if rng.random() < 0.65 else back(rng), stand(float(rng.uniform(0.4, 1.0)))]
    return steps + [stand(1.5)]


def go(rng):
    steps = [stand(1.0)]
    for _ in range(2):
        speed, command = (RUNNING, RUN) if rng.random() < 0.5 else (WALKING, WALK)
        steps += [leg(speed, command, float(rng.uniform(1.0, 1.8))), stand(float(rng.uniform(0.3, 1.0)))]
        if rng.random() < 0.4:
            steps += [back(rng)] + ([stand(0.4)] if rng.random() < 0.5 else [])
        steps += [turn(rng, (90.0, 135.0, 180.0))] + ([stand(0.4)] if rng.random() < 0.4 else [])
    speed, command = (RUNNING, RUN) if rng.random() < 0.5 else (WALKING, WALK)
    return steps + [leg(speed, command, float(rng.uniform(1.0, 1.5))), stand(2.0)]


def top(rng):
    size = "58" if rng.random() < 0.6 else "76"
    steps = [stand(1.0), leg(WALKING, WALK, float(rng.uniform(0.8, 1.6)))]
    if size == "76":
        steps += [leg(0.0, WALK, 0.4)]
    steps += [skill(f"climb_{size}_up", WALK), leg(WALKING, WALK, float(rng.uniform(0.3, 0.8))),
              stand(float(rng.uniform(0.6, 1.5)))]
    if rng.random() < 0.7:
        steps += [turn(rng, (90.0, 180.0)), stand(float(rng.uniform(0.3, 0.8)))]
    return steps + [leg(WALKING, WALK, float(rng.uniform(0.5, 0.9))), skill(f"climb_{size}_down", WALK),
                    leg(WALKING, WALK, float(rng.uniform(0.8, 1.2))), stand(2.0)]


GROUPS = {"spot": (spot, 80), "go": (go, 120), "top": (top, 120), "block": (go, 160)}


def heading(quat):
    w, x, y, z = quat.T
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def report(folder):
    """What the robot really does under each of the new commands."""
    rows = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as clip:
            command, root = clip["vel_cmd"].argmax(axis=1), clip["root_pos_w"]
            yaw, fps = heading(clip["root_quat_w"].astype(float)), float(clip["fps"][0])
            boxes = clip["terrain_boxes"].shape[0]
        group = rows.setdefault(path.name.split("__")[0], {"clips": 0, "seconds": 0.0, "boxes": [], LEFT: [], RIGHT: [], BACK: []})
        group["clips"] += 1
        group["seconds"] += len(root) / fps
        group["boxes"].append(boxes)
        edges = np.flatnonzero(np.diff(command)) + 1
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(command)]):
            if command[a] in (LEFT, RIGHT, BACK) and b - a > 10:
                c, s = math.cos(yaw[a]), math.sin(yaw[a])
                d = root[b - 1, :2] - root[a, :2]
                group[int(command[a])].append((math.degrees(yaw[b - 1] - yaw[a]) / ((b - a) / fps),
                                               (c * d[0] + s * d[1]) / ((b - a) / fps), float(np.hypot(*d))))
    print(f"  {'group':<8}{'clips':>6}{'minutes':>9}{'boxes':>7}   command: pieces, degrees/s, m/s forwards, metres moved (medians)")
    for name, g in rows.items():
        cells = []
        for command, label in ((LEFT, "left"), (RIGHT, "right"), (BACK, "back")):
            if g[command]:
                m = np.median(np.array(g[command]), axis=0)
                cells.append(f"{label}: {len(g[command])}, {m[0]:+.0f}, {m[1]:+.2f}, {m[2]:.2f}")
        print(f"  {name:<8}{g['clips']:>6}{g['seconds'] / 60:>9.1f}{max(g['boxes']):>7}   " + "   ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    import motion_matching.scenarios as scenarios
    from motion_matching.run import run_generation
    sys.path.insert(0, str(SOURCE))
    import php_to_npz
    for k, (name, (make, count, *faster)) in enumerate(GROUPS.items()):          # faster: play the motions at this rate
        rng = np.random.default_rng([args.seed, k])
        configs = [{"name": f"{i:03d}", "steps": make(rng)} for i in range(count)]
        setattr(scenarios, name, lambda configs=configs, rate=faster[0] if faster else 1.0: (configs, rate))
        print(f"== {name}: {count} motions", flush=True)
        run_generation(argparse.Namespace(scenario=name, force=True, jobs=args.jobs))
        php_to_npz.convert(input=f"motion_matching_results/{name}", output_dir=str(args.out), prefix=name,
                           overwrite=True, max_sink=0.02, max_boxes=12)
    report(args.out)
    made = len(list(args.out.glob("*.npz")))
    wanted = sum(group[1] for group in GROUPS.values())
    print(f"== MOVES: {'PASS' if made >= 0.7 * wanted else 'FAIL'} ({made} of {wanted} motions became clips)")
    return 0 if made >= 0.7 * wanted else 1


if __name__ == "__main__":
    sys.exit(main())
