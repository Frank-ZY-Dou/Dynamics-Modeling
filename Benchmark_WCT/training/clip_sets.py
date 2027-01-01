#!/usr/bin/env python3
"""Small changes to a clip set that make_clips.py wrote.

    python training/clip_sets.py sinking SET --more 0.045               move the new clips that sink too deep to SET/sinks
    python training/clip_sets.py without SET OUT GROUP ... [--slow]     links to the clips of SET without some of them
    python training/clip_sets.py turns   SET OUT                        a copy with longer commands to turn

sinking   A motion that is played faster or copied to another height sinks into its own platform here and there.  This moves the
          clips of SET/report.json whose reference sinks more than that many metres into the first version of its terrain
without   Leaves out the clips whose name begins with one of GROUP and, with --slow, those that spend more than 1.5 s on a platform
          of 0.5 to 0.7 m under the command to run
turns     In the clips of the motion matcher the robot turns on by about 34 degrees after the command has changed from a turn on the
          spot to standing, and a policy learns that.  Here the command to turn lasts until 8 degrees are left, at most 0.7 s longer
"""
import argparse
import collections
import json
import multiprocessing
import os
from pathlib import Path

import numpy as np

STAND, RUN, TURNS = 0, 6, (12, 13)
LEFT, LONGEST = 8.0, 0.7                           # degrees that may be left of a turn; seconds that its command may last longer
SLOW = 1.5                                         # seconds on a platform
PARTS = ("train", "test")


def group_of(path):
    return path.name.split("__")[0]


def sinking(args):
    aside, moved = args.set / "sinks", collections.Counter()
    aside.mkdir(exist_ok=True)
    for row in json.loads((args.set / "report.json").read_text()):
        name, part = Path(row["set"]).parts            # a report may cover several sets
        file = args.set / part / f"{row['name']}.npz"
        if name == args.set.resolve().name and row["notes"][0]["sinks"] > args.more and file.exists():
            file.rename(aside / file.name)
            moved[group_of(file)] += 1
    print(f"moved to {aside}: {dict(moved)}")


def slow(path):
    """Whether a clip spends more than SLOW seconds on a platform of 0.5 to 0.7 m, most of them under the command to run."""
    with np.load(path) as clip:
        if "terrain_boxes" not in clip.files:
            return False
        boxes, command = clip["terrain_boxes"][:, 8], clip["vel_cmd"].argmax(1)
        root, rate = clip["root_pos_w"].astype(float), float(clip["fps"][0])
    for b in boxes[boxes[:, 2] > -100]:
        top = b[2] + b[9] / 2
        if not 0.5 < top < 0.7:
            continue
        yaw, d = 2 * np.arctan2(b[6], b[3]), root[:, :2] - b[:2]
        c, s = np.cos(yaw), np.sin(yaw)
        on = ((np.abs(c * d[:, 0] + s * d[:, 1]) < b[7] / 2) & (np.abs(-s * d[:, 0] + c * d[:, 1]) < b[8] / 2)
              & (root[:, 2] > top + 0.25))
        if on.sum() > SLOW * rate and np.bincount(command[on]).argmax() == RUN:
            return True
    return False


def without(args):
    left_out = collections.Counter()
    with multiprocessing.Pool(args.workers) as pool:
        for part in PARTS:
            folder = args.out / part
            folder.mkdir(parents=True)
            files = [f for f in sorted((args.set / part).glob("*.npz"))]
            named = [f.name.startswith(tuple(args.groups)) if args.groups else False for f in files]
            slows = pool.map(slow, files, chunksize=8) if args.slow else [False] * len(files)
            for file, out in zip(files, np.logical_or(named, slows)):
                if out:
                    left_out[group_of(file)] += 1
                else:
                    (folder / file.name).symlink_to(file.resolve())
    print(f"left out: {dict(left_out)}")


def turn_longer(job):
    """Write one clip with longer commands to turn, or link it if none changes.  Returns the seconds added to each turn."""
    source, target = job
    with np.load(source) as file:
        clip = {key: file[key] for key in file.files}
    if "vel_cmd" not in clip:
        target.symlink_to(source.resolve())
        return []
    command, rate = clip["vel_cmd"].argmax(1), float(clip["fps"][0])
    turned, new, added = np.degrees(np.cumsum(clip["root_ang_vel_w"][:, 2]) / rate), command.copy(), []
    for t in range(1, len(command)):
        if command[t] == STAND and command[t - 1] in TURNS:
            other = np.flatnonzero(command[t:] != STAND)
            end = t + int(other[0]) if len(other) else len(command)
            still, k = min(t + int(0.8 * rate), end - 1), t
            while k < min(t + int(LONGEST * rate), end - int(0.2 * rate)) and abs(turned[still] - turned[k - 1]) > LEFT:
                k += 1
            new[t:k] = command[t - 1]
            added.append((k - t) / rate)
    changed = np.flatnonzero(new != command)
    if not len(changed):
        target.symlink_to(source.resolve())
        return added
    clip["vel_cmd"][changed] = 0
    clip["vel_cmd"][changed, new[changed]] = 1
    np.savez_compressed(target, **clip)
    return added


def turns(args):
    jobs = []
    for part in PARTS:
        (args.out / part).mkdir(parents=True)
        jobs += [(file, args.out / part / file.name) for file in sorted((args.set / part).glob("*.npz"))]
    with multiprocessing.Pool(args.workers) as pool:
        added = [seconds for clip in pool.imap_unordered(turn_longer, jobs, chunksize=16) for seconds in clip]
    print(f"{len(jobs)} clips, {len(added)} turns that end in standing; their command lasts longer by {np.median(added):.2f} s (median)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    commands = parser.add_subparsers(dest="what", required=True)
    for work in (sinking, without, turns):
        command = commands.add_parser(work.__name__)
        command.set_defaults(work=work)
        command.add_argument("set", type=Path)
        if work is sinking:
            command.add_argument("--more", type=float, required=True, help="metres")
        else:
            command.add_argument("out", type=Path)
        if work is without:
            command.add_argument("groups", nargs="*", metavar="GROUP")
            command.add_argument("--slow", action="store_true")
    args = parser.parse_args()
    if args.what != "sinking" and args.out.exists():
        raise SystemExit(f"{args.out} exists")
    args.work(args)


if __name__ == "__main__":
    main()
