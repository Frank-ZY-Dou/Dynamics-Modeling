#!/usr/bin/env python3
"""Two cerebellums side by side: do they cross the platforms of the 12 m Quad, and do they fall on its floor?

    python training/evaluate_crossings.py choose    --policy DIR --out NAME.json      # every policy its own approaches
    python training/evaluate_crossings.py crossings --policy DIR --out NAME.json [--first 5000 --count 200]
    python training/evaluate_crossings.py chases    --policy DIR --doors DOORS.json --out CHASES.json [--first 5000 --count 540]
    python training/evaluate_crossings.py report    NEW.json REFERENCE.json

humanoid/doors.py gives a side 24 trials and keeps the better of two approaches, which is enough to say what a driver may use
and too little to compare two policies.  Here a trial is the same (`doors.trial`), the sides are those that the reference
policy was measured on (data/wct_moves_robust_s2/quad12/doors.json), and:

  choose      walking and running, seven run-ups from 0.6 to 3.0 m, seeds 100 to 107 each; the best three again on seeds 108
              to 131; the best on all 32 is kept.  A fall costs a quarter of a crossing, and a robot that got past the end of
              a low deck without having stood on it has not crossed; between equals the longer run-up is kept (2.1 m and more
              count alike), then running
  crossings   the approach that was kept, on seeds that nothing was chosen on
  chases      the fixed rules on both sides in the arena with walls, as humanoid/game.py plays them, from other starts
  report      both of them, with the standard error over new starts and over other sides; over is what doors.py calls over,
              also without having stood on a low deck

A policy trained elsewhere that does not turn on the spot is given --no-spot-turns.  CPU only; `chases` of 540 games takes
about 10 processor hours, the 4,600 trials of `crossings` about 15, `choose` as much.
"""
import argparse
import collections
import hashlib
import json
import math
import multiprocessing
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "humanoid"), str(ROOT / "benchmark")]

import doors  # noqa: E402
import game  # noqa: E402
import svm  # noqa: E402
import terrain  # noqa: E402

ARENA = ROOT / "arena" / "wct_quad_v4.xml"
SIDES = ROOT / "data" / "wct_moves_robust_s2" / "quad12" / "doors.json"
RUN_UPS = (0.6, 0.9, 1.3, 1.7, 2.1, 2.6, 3.0)
NO_ROOM = {("sp_top", "N"), ("lt_deck", "N"), ("rt_top", "S")}               # no free floor to land on, for any policy
# The sides compared, fixed before the test; the other seven are played and reported too.
MAIN = {("sp_top", "W"), ("sp_top", "E"), ("sl_deck", "N"), ("lzb_top", "N"), ("lzb_top", "S"), ("ltb_top", "N"), ("ltb_top", "E"),
        ("ltb_top", "S"), ("ltb_top", "W"), ("rtb_top", "W"), ("rt_top", "N"), ("rt_top", "E"), ("rt_top", "W"), ("tcn_plank", "N"),
        ("tcn_plank", "S"), ("lt_deck", "E")}
LOW, ON_IT = 0.40, 0.60                      # metres: over a deck lower than LOW, a robot that stood on it was ON_IT above it
LETTER = {"over": "o", "fell": "f", "missed": "m", "through": "t", "late": "l", "no room": "n"}


def sides():
    keep = ("platform", "side", "edge", "heading", "end", "top")
    return [{k: d[k] for k in keep} for d in json.loads(SIDES.read_text())["doors"] if (d["platform"], d["side"]) not in NO_ROOM]


def trial(job):
    """The letter of one trial of doors.py; `p` for one that is `over` although the robot never stood on a low deck."""
    door, build, highest = job[2], svm.build, [-math.inf]

    def watched(*args):
        world, others = build(*args)
        low, high = terrain.arena(world.model, (doors.NAME,))[0][door["platform"]]
        pose = world.pose

        def watching(name):
            x, y, z, *rest = pose(name)
            if low[0] <= x <= high[0] and low[1] <= y <= high[1]:
                highest[0] = max(highest[0], z - high[2])
            return (x, y, z, *rest)
        world.pose = watching
        return world, others

    svm.build = watched
    try:
        made = doors.trial(job)
    finally:
        svm.build = build
    if made["result"] == "error":
        return made["error"]
    return "p" if made["result"] == "over" and door["top"] < LOW and highest[0] <= ON_IT else LETTER[made["result"]]


def play_trials(jobs, args):
    """Results as letters, in the order of jobs: (side, gait, run-up, seed)."""
    told = [(str(svm.ASSETS), args.policy, {**d, "gait": gait, "run_up": run_up}, seed, not args.no_spot_turns, str(ARENA))
            for d, gait, run_up, seed in jobs]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        made = pool.map(trial, told, chunksize=2)
    for r in made:
        if len(r) > 1:
            raise RuntimeError(r)
    return "".join(made)


def worth(letters):
    return (letters.count("o") - 0.25 * letters.count("f")) / len(letters)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose(args):
    ways = [(gait, run_up) for gait in (svm.WALK, svm.RUN) for run_up in RUN_UPS]
    todo, seen = {(k, w) for k in range(len(sides())) for w in ways}, collections.defaultdict(str)
    for seeds in (range(100, 108), range(108, 132)):
        order = [(k, w, s) for k, w in sorted(todo) for s in seeds]
        for (k, w, _), letter in zip(order, play_trials([(sides()[k], *w, s) for k, w, s in order], args)):
            seen[k, w] += letter
        todo = {(k, w) for k in range(len(sides())) for w in
                sorted(ways, key=lambda w: (-worth(seen[k, w]), -min(w[1], 2.1), -w[0]))[:3]}
    rows = []
    for k, d in enumerate(sides()):
        best = min((w for w in ways if len(seen[k, w]) == 32), key=lambda w: (-worth(seen[k, w]), -min(w[1], 2.1), -w[0]))
        rows.append({"platform": d["platform"], "side": d["side"], "gait": best[0], "run_up": best[1], "chosen_on": seen[k, best]})
    save(args.out, {"policy_sha256": digest(Path(args.policy) / "policy.onnx"), "spot_turns": not args.no_spot_turns, "sides": rows})


def crossings(args):
    told = json.loads(Path(args.out).read_text())
    if told["policy_sha256"] != digest(Path(args.policy) / "policy.onnx"):
        raise SystemExit("the approaches in this file were chosen for another policy")
    where = {(d["platform"], d["side"]): d for d in sides()}
    letters = play_trials([(where[r["platform"], r["side"]], r["gait"], r["run_up"], seed) for r in told["sides"]
                           for seed in range(args.first, args.first + args.count)], args)
    for k, row in enumerate(told["sides"]):
        row["trials"] = letters[k * args.count: (k + 1) * args.count]
    save(args.out, {**told, "first_seed": args.first})


def chase(job):
    policy, proven, seed, spot_turns = job
    summary = game.play(svm.Release(str(svm.ASSETS), policy), proven, seed, {"chaser": "rules", "evader": "rules"}, "plate", 0.30, 30.0,
                        spot_turns, str(ARENA.with_name("wct_quad_v4_walls.xml")), False, proven)[0]
    return [seed, summary["outcome"], summary["seconds"], sum(map(len, summary["doors_used"].values()))]


def chases(args):
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        rows = pool.map(chase, [(args.policy, args.doors, seed, not args.no_spot_turns) for seed in range(args.first, args.first + args.count)], chunksize=1)
    save(args.out, {"policy_sha256": digest(Path(args.policy) / "policy.onnx"), "doors_sha256": digest(args.doors),
                    "columns": ["seed", "outcome", "seconds", "crossings"], "chases": rows})


def save(path, told):
    """One line for every side or chase."""
    head = {k: v for k, v in told.items() if k not in ("sides", "chases")}
    key = "sides" if "sides" in told else "chases"
    lines = ",\n".join("  " + json.dumps(row) for row in told[key])
    Path(path).write_text(json.dumps(head, indent=1)[:-2] + f',\n "{key}": [\n{lines}\n ]\n}}\n')


def upper_limit(only_new, only_old, n, z=1.959964):
    """Upper end of Tango's 95 % interval for the difference of two paired shares."""
    def score(d):
        b = -only_new - only_old + (2 * n - only_new + only_old) * d
        q = (math.sqrt(b * b + 8 * n * only_old * d * (1 - d)) - b) / (4 * n)
        return (only_new - only_old - n * d) / math.sqrt(n * (2 * q + d * (1 - d)))
    low, high = (only_new - only_old) / n, 0.999
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if score(middle) > -z else (low, middle)
    return high


def report(args):
    new, old = (json.loads(Path(p).read_text()) for p in args.files)
    if "chases" in new:
        fell = [{seed: outcome.endswith("fell") for seed, outcome, *_ in told["chases"]} for told in (new, old)]
        if fell[0].keys() != fell[1].keys():
            raise SystemExit("not the same starts")
        n = len(fell[0])
        only = [sum(a[s] and not b[s] for s in a) for a, b in (fell, fell[::-1])]
        print(f"chases that end with a fall: {sum(fell[0].values())} and {sum(fell[1].values())} of {n}; "
              f"difference {100 * (only[0] - only[1]) / n:+.1f} points, upper end of the 95 % interval {100 * upper_limit(*only, n):+.1f}")
        return
    key, name = lambda r: (r["platform"], r["side"]), {svm.WALK: "walk", svm.RUN: "run"}
    reference = {key(r): r for r in old["sides"]}
    print("| platform, side | reference: approach | over | fell | new: approach | over | fell |\n|---|---|---|---|---|---|---|")
    for r in sorted(new["sides"], key=lambda r: (key(r) not in MAIN, key(r))):
        cells = [f"{name[x['gait']]} {x['run_up']} m | {sum(map(x['trials'].count, 'op'))} | {x['trials'].count('f')}" for x in (reference[key(r)], r)]
        print(f"| `{r['platform']}` {r['side']}{'' if key(r) in MAIN else ' *'} | {' | '.join(cells)} |")
    for title, some in (("main sides", [r for r in new["sides"] if key(r) in MAIN]), ("all sides", new["sides"])):
        for word, letters in (("over", "op"), ("fell", "f")):
            a, b = (np.array([[c in letters for c in x["trials"]] for x in rows], float) for rows in (some, [reference[key(r)] for r in some]))
            d = a - b
            starts, across = math.sqrt((d.var(1, ddof=1) / d.shape[1]).sum()) / len(d), d.mean(1).std(ddof=1) / math.sqrt(len(d))
            print(f"{len(some)} {title}, {word}: {100 * a.mean():.1f} % against {100 * b.mean():.1f} %, {100 * d.mean():+.1f} "
                  f"(standard error {100 * starts:.1f} over starts, {100 * across:.1f} over sides)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("choose", "crossings", "chases", "report"))
    parser.add_argument("files", nargs="*", help="for report: the new policy's file and the reference's")
    parser.add_argument("--policy")
    parser.add_argument("--doors")
    parser.add_argument("--out")
    parser.add_argument("--first", type=int, default=5000)
    parser.add_argument("--count", type=int)
    parser.add_argument("--no-spot-turns", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.what == "report" and len(args.files) != 2:
        parser.error("report compares two files")
    if args.what != "report" and not (args.policy and args.out):
        parser.error("--policy and --out are needed")
    if args.what == "chases" and not args.doors:
        parser.error("--doors is needed")
    args.count = args.count or (540 if args.what == "chases" else 200)
    {"choose": choose, "crossings": crossings, "chases": chases, "report": report}[args.what](args)


if __name__ == "__main__":
    main()
