"""How often does a chaser stop short of an evader that stands in a narrow place?

    python benchmark/hiding_places.py [--least 3]

A point that a brain names closer than 0.6 m to an obstacle moves out to the nearest place with that much room, and both
brains are told so.  A chaser that points at an evader in a narrow place is therefore led to the roomier place beside it,
and if that is out of reach of a touch, it stands there and waits.  This counts, over the recorded chases of the table of
who beats whom, for how long both robots stood while the chaser was pointing at the other one.  It reads the records only.
"""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REST = 0.15                        # m/s: slower than this a robot stands
AIMED = 0.5                        # metres between the point named and the evader
SHORT = (0.5, 1.7)                 # metres between the two: beyond a touch, and no farther than a point can move


def chases():
    """The folders of the table: every brain against the fixed rules, and the pairs that have met."""
    entered = json.loads((ROOT / "leaderboard.json").read_text())
    known = [r["records"] for r in entered["reference"] + entered["pairs"]
             if r["arena"] == "quad12" and r["track"] == "global"] + ["records/match3_qwen_quad12"]
    for folder in dict.fromkeys(known):
        yield from sorted((ROOT / folder).glob("g*.decisions.jsonl"))


def longest_wait(file):
    """Seconds of the longest stretch in which the chaser stood pointing at an evader that stood out of its reach."""
    run = best = 0
    for line in open(file):
        turn = json.loads(line)
        if turn["player"] != "chaser":
            continue
        me, other = turn["observation"]["me"], turn["observation"]["other"]
        point = turn["answer"].get("go") if isinstance(turn["answer"], dict) else None
        there = (other["x"], other["y"])
        waits = (isinstance(point, list) and len(point) == 2 and math.dist(point, there) < AIMED
                 and max(me["speed"], other["speed"]) < REST and SHORT[0] < math.dist((me["x"], me["y"]), there) < SHORT[1])
        run = run + 1 if waits else 0
        best = max(best, run)
    return best / 2                # a brain is asked every half second


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--least", type=float, default=3.0, help="seconds from which a wait is listed")
    least = parser.parse_args().least
    files = list(chases())
    waits = sorted(((longest_wait(f), f) for f in files), key=lambda q: -q[0])
    long = [(t, f) for t, f in waits if t >= least]
    print(f"{len(files)} chases; in {len(long)} the chaser stood for {least:g} s or more, pointing at an evader that stood out of its reach")
    for t, f in long:
        result = json.loads(Path(str(f).replace(".decisions.jsonl", ".result.json")).read_text())
        print(f"  {t:4.1f} s  {f.relative_to(ROOT)}: {result['summary']['outcome']} after {result['summary']['seconds']:.1f} s")


if __name__ == "__main__":
    main()
