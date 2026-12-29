#!/usr/bin/env python3
"""How much room a robot needs beside structures: tried in chases, for every controller and in every arena of the league, with the same trials for all.

    python humanoid/course.py --policy DIR --spot-turns --data data/NAME [--arena quad12,wct2026] [--workers 16]

The driver looks ahead and takes no way that would bring the hips nearer to a structure than `room` metres, or that would do so if the robot went on for `late` seconds more as it goes (navigate.py); where the way on is
narrower than that, it takes what there is.  How much of it a controller needs differs, and an empty floor does not show it: one that was trained for parkour climbs onto a table that it passes too closely, and falls off it.
It differs from arena to arena too: in the 12 m Quad that controller gains by twice the room, in the 8 m one it loses by it.

So every controller plays the reference (policy/), the fixed rules steering both, in each arena with each of five pairs of these numbers (motion.py, WAYS), from 16 starts in both roles.  What counts is what counts in the
league: how much longer it stays free from the reference than the reference from it.  If another pair than the least does best there, by more than one standard error, start by start, and by more than two seconds, the two
play again from 64 starts that are new; it is kept if in these alone it leads by more than two seconds again, and by more than 2.5 standard errors.  Else the least room stays.  All starts are used for nothing else.

data/NAME holds what was measured before: motion.json, into which the result is written (`room` by the arena's file, and what was tried, `course`), and for each arena ARENA/moves.json and ARENA/doors.json.  So the driver
is suited to every controller, and to all in the same way."""
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import processes
import svm
from motion import WAYS

ROOT = Path(__file__).resolve().parent.parent
ARENAS = {told["file"]: name for name, told in json.loads((ROOT / "leaderboard.json").read_text())["arenas"].items() if told.get("league")}      # World Chase Tag's own: file, name
REFERENCE = ROOT / "data" / "wct_moves_robust_s2"
FIRST, AGAIN = range(3100, 3116), range(3200, 3264)       # starts anywhere on the floor (game.py FRESH), none of an exam or of the league
LEADS, CLEARLY = 1.0, 2.5        # standard errors by which a pair has to lead the least one: to play again, and to be kept
MATTERS = 2.0                    # and seconds: a smaller gain is not worth a special case


def chase(job):
    """How long the evader stays free in one chase, and how it ended."""
    assets, side, table, arena, way, role, seed = job
    try:
        import game
        me, other = (game.CHASER, game.EVADER) if role == "chaser" else (game.EVADER, game.CHASER)
        motion = {me: {**table, "room": {arena: list(way)}}, other: {**json.loads((REFERENCE / "motion.json").read_text()), "room": {}}}
        each = lambda mine, its: {me: mine, other: its}                                             # noqa: E731
        both = lambda name: each(str(Path(side["data"]) / ARENAS[arena] / name), str(REFERENCE / ARENAS[arena] / name))      # noqa: E731
        summary, *_ = game.play(each(svm.Release(assets, side["policy"]), svm.Release(assets, str(ROOT / "policy"))), both("moves.json"), seed, {me: "rules", other: "rules"}, "plate", 0.30, 30.0,
                                spot_turns=each(side["spot_turns"], True), arena=ROOT / "arena" / f"{arena}.xml", proven=both("doors.json"), motion=motion, sees=each(side["sees_robots"], False))
        how = summary["outcome"]
        return summary["seconds"] if how in ("tag", "evader fell", "evader out") else 30.0, how.startswith(me) and how.split()[1]
    except Exception:                                        # noqa: BLE001 - told, not raised: one broken chase says what is wrong
        return "error", traceback.format_exc()


def counted(way, evades, chases):
    """What came of one pair in one arena: (seconds free, how it lost if it did) by start, as evader and as chaser."""
    lost, mean = [r[1] for r in (*evades, *chases)], lambda some: round(sum(r[0] for r in some) / len(some), 2)
    return {"room": way[0], "late": way[1], "longer": [round(e[0] - c[0], 3) for e, c in zip(evades, chases)], "free": mean(evades), "chase": mean(chases), "fell": lost.count("fell"), "out": lost.count("out")}


def leads(one, other, errors):
    """Whether one pair does better than another, start by start: by so many standard errors, and by enough to matter."""
    gap = np.subtract(one["longer"], other["longer"])
    return bool(gap.mean() > MATTERS and gap.mean() > errors * gap.std(ddof=1) / math.sqrt(len(gap)))


def rival(first):
    """The number of the pair that plays again against the least one, or None."""
    best = max(range(len(first)), key=lambda k: np.mean(first[k]["longer"]))
    return best if best and leads(first[best], first[0], LEADS) else None


def chosen(tried):
    """The pair that is kept in an arena, from what was tried there."""
    least, *others = tried.get("again", [tried["first"][0]])
    keep = others[0] if others and leads(others[0], least, CLEARLY) else least
    return [keep["room"], keep["late"]]


def measure(assets, side, table, workers, arenas=tuple(ARENAS)):
    """{room, course} for motion.json, by the arenas' files.  side: policy, data, spot_turns and sees_robots of the controller."""
    def played(wanted, starts):
        """{(arena, pair): what came of it}"""
        jobs = [(str(assets), side, table, arena, way, role, seed) for arena, way in wanted for role in ("evader", "chaser") for seed in starts]
        with processes.pool(workers) as pool:
            found = list(pool.map(chase, jobs, chunksize=1))
        broken = [r[1] for r in found if r[0] == "error"]
        if broken:
            raise RuntimeError(broken[0])
        n = len(starts)
        return {key: counted(key[1], found[2 * k * n: (2 * k + 1) * n], found[(2 * k + 1) * n: (2 * k + 2) * n]) for k, key in enumerate(wanted)}
    first = played([(arena, way) for arena in arenas for way in WAYS], FIRST)
    course = {arena: {"first": [first[arena, way] for way in WAYS]} for arena in arenas}
    rivals = {arena: WAYS[k] for arena in arenas if (k := rival(course[arena]["first"])) is not None}
    again = played([(arena, way) for arena, other in rivals.items() for way in (WAYS[0], other)], AGAIN) if rivals else {}
    for arena, other in rivals.items():
        course[arena]["again"] = [again[arena, WAYS[0]], again[arena, other]]
    return {"room": {arena: chosen(tried) for arena, tried in course.items()}, "course": course}


def say(table, arenas=tuple(ARENAS)):
    mean = lambda t: f"{np.mean(t['longer']):+.1f}"          # noqa: E731
    for arena in arenas:
        tried = table["course"][arena]
        told = "; again " + " and ".join(f"{t['room']:.2f}/{t['late']:.2f} {mean(t)}" for t in tried["again"]) if "again" in tried else ""
        print(f"{ARENAS[arena]:12s} keeps {table['room'][arena][0]:.2f} m and {table['room'][arena][1]:.2f} s: free longer than the reference from it by " + ", ".join(f"{t['room']:.2f}/{t['late']:.2f} {mean(t)}" for t in tried["first"]) + told)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--spot-turns", action="store_true", help="the policy turns on the spot (commands 12 and 13)")
    parser.add_argument("--sees-robots", action="store_true", help="the other robot is in its depth image")
    parser.add_argument("--data", required=True, type=Path, help="what was measured of it: motion.json, and moves.json and doors.json of every arena; the result is written into motion.json")
    parser.add_argument("--arena", default=",".join(ARENAS.values()), help="only these, comma separated; what was tried in the others stays (default: all of the league)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    names = args.arena.split(",")
    if set(names) - set(ARENAS.values()):
        parser.error(f"--arena: {', '.join(sorted(set(names) - set(ARENAS.values())))} not in the league of leaderboard.json ({', '.join(ARENAS.values())})")
    arenas = [file for file, name in ARENAS.items() if name in names]
    lacking = [str(args.data / name / file) for name in names for file in ("moves.json", "doors.json") if not (args.data / name / file).exists()]
    if lacking:
        parser.error(f"not measured yet: {', '.join(lacking)}")
    began, file = time.time(), args.data / "motion.json"
    table = json.loads(file.read_text())
    side = {"policy": args.policy, "data": str(args.data.resolve()), "spot_turns": args.spot_turns, "sees_robots": args.sees_robots}
    found = measure(args.assets, side, table, args.workers, arenas)
    table.update({key: {**table.get(key, {}), **found[key]} for key in found})
    file.write_text(json.dumps(table) + "\n")
    say(table, arenas)
    print(f"== COURSE: PASS ({time.time() - began:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
