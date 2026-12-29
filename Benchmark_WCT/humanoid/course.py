#!/usr/bin/env python3
"""How much room a robot needs beside structures: tried in chases, once for every controller, with the same trials for all.

    python humanoid/course.py --policy DIR --spot-turns --moves data/NAME/quad12/moves.json --doors data/NAME/quad12/doors.json --motion data/NAME/motion.json [--workers 16]

The driver looks ahead and takes no way that would bring the hips nearer to a structure than `room` metres, or that would do so if the robot went on for `late` seconds more as it goes
(navigate.py).  How much of that a controller needs differs, and an empty floor does not show it: one that was trained for parkour climbs onto a table that it passes too closely, and falls off it.
So every controller plays the reference (policy/), the fixed rules steering both, in the 12 m arena with each of five pairs of these numbers (motion.py, WAYS): 48 starts in both roles, 480 chases, from starts that are
used for nothing else.  What counts is what counts in the league: how much longer it stays free from the reference than the reference from it.  The least room is kept, unless
another pair is clearly better, start by start.  It is written into motion.json (`room`), beside what was tried (`course`).  So the driver is suited to every controller, and to all in the same way."""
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
ARENA = ROOT / "arena" / "wct_quad_v4.xml"
REFERENCE = ROOT / "data" / "wct_moves_robust_s2"
STARTS = range(3000, 3048)       # anywhere on the floor (game.py FRESH), and no start of an exam or of the league
CLEARLY = 3.0                    # standard errors of a difference, start by start, from which on it is clear: four others are tried for every controller, so that among nine
                                 # of them chance alone would pass two standard errors about once


def chase(job):
    """How long the evader stays free in one chase, and how it ended."""
    assets, side, table, way, role, seed = job
    try:
        import game
        me, other = (game.CHASER, game.EVADER) if role == "chaser" else (game.EVADER, game.CHASER)
        known = json.loads((REFERENCE / "motion.json").read_text())
        motion = {me: {**table, "room": list(way)}, other: known}
        each = lambda mine, its: {me: mine, other: its}                                             # noqa: E731
        summary, *_ = game.play(each(svm.Release(assets, side["policy"]), svm.Release(assets, str(ROOT / "policy"))), each(side["moves"], str(REFERENCE / "quad12/moves.json")), seed,
                                {me: "rules", other: "rules"}, "plate", 0.30, 30.0, spot_turns=each(side["spot_turns"], True), arena=ARENA, proven=each(side["doors"], str(REFERENCE / "quad12/doors.json")),
                                motion=motion, sees=each(side["sees_robots"], False))
        how = summary["outcome"]
        return summary["seconds"] if how in ("tag", "evader fell", "evader out") else 30.0, how.startswith(me) and how.split()[1]
    except Exception:                                        # noqa: BLE001 - told, not raised: one broken chase says what is wrong
        return "error", traceback.format_exc()


def chosen(course):
    """The pair that is kept, from what was tried: [{room, late, longer: by start, ...}]."""
    longer = np.array([tried["longer"] for tried in course], float)
    best = int(longer.mean(axis=1).argmax())
    behind = longer[best] - longer[0]
    keep = 0 if behind.mean() <= CLEARLY * behind.std(ddof=1) / math.sqrt(len(behind)) else best
    return [course[keep]["room"], course[keep]["late"]]


def measure(assets, side, table, workers):
    """{room, course} for motion.json.  side: policy, moves, doors, spot_turns and sees_robots of the controller."""
    jobs = [(str(assets), side, table, way, role, seed) for way in WAYS for seed in STARTS for role in ("evader", "chaser")]
    with processes.pool(workers) as pool:
        found = list(pool.map(chase, jobs, chunksize=1))
    broken = [r[1] for r in found if r[0] == "error"]
    if broken:
        raise RuntimeError(broken[0])
    course, n = [], 2 * len(STARTS)
    for k, (room, late) in enumerate(WAYS):
        some = found[k * n: (k + 1) * n]
        free, caught = [r[0] for r in some[::2]], [r[0] for r in some[1::2]]                        # as evader, as chaser
        course.append({"room": room, "late": late, "longer": [round(a - b, 3) for a, b in zip(free, caught)], "free": round(sum(free) / len(free), 2), "chase": round(sum(caught) / len(caught), 2),
                       "fell": sum(r[1] == "fell" for r in some), "out": sum(r[1] == "out" for r in some)})
    return {"room": chosen(course), "course": course}


def say(table):
    for t in table["course"]:
        print(f"{'->' if [t['room'], t['late']] == list(table['room']) else '  '} {t['room']:.2f} m and {t['late']:.2f} s: free {np.mean(t['longer']):+.1f} s longer than the reference from it (stays free {t['free']:.1f}, catches after {t['chase']:.1f}); "
              f"in {2 * len(t['longer'])} chases it fell {t['fell']} times and ran off {t['out']} times")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--spot-turns", action="store_true", help="the policy turns on the spot (commands 12 and 13)")
    parser.add_argument("--sees-robots", action="store_true", help="the other robot is in its depth image")
    parser.add_argument("--moves", required=True, help="its moves.json in the 12 m arena")
    parser.add_argument("--doors", required=True, help="its doors.json in the 12 m arena")
    parser.add_argument("--motion", required=True, type=Path, help="its motion.json: the result is written into it")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    began, table = time.time(), json.loads(args.motion.read_text())
    side = {"policy": args.policy, "moves": args.moves, "doors": args.doors, "spot_turns": args.spot_turns, "sees_robots": args.sees_robots}
    table.update(measure(args.assets, side, table, args.workers))
    args.motion.write_text(json.dumps(table) + "\n")
    say(table)
    print(f"== COURSE: PASS ({time.time() - began:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
