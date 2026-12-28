"""Validate both WCT round robins and count direction and threshold replication.

Run with Python 3.10+ from any directory. No simulation or third-party packages.
An observation is a role-swapped pair at one seed in one arena. The exact
two-sided p-values below are unadjusted, and do not change board rankings.
"""
import json
from collections import Counter
from itertools import combinations, permutations
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _require(ok, detail):
    if not ok:
        raise ValueError(detail)


def _clock(outcome, seconds):
    _require(outcome in ("tag", "evaded", "chaser fell", "evader fell"), "unknown outcome")
    _require(type(seconds) in (int, float) and isfinite(seconds) and 0 <= seconds <= 30, "bad clock")
    _require(outcome != "evaded" or seconds == 30, "unfinished evasion")
    ticks = round(100 * seconds)
    _require(abs(ticks - 100 * seconds) < 1e-7, "not a centisecond clock")
    return ticks if outcome in ("tag", "evader fell") else 3000


def _exact(gaps):
    """Count all sign assignments with multiplicity, including ties and zeros."""
    freq = {0: 1}
    for gap in gaps:
        nxt = Counter()
        for delta, count in freq.items():
            nxt[delta + gap] += count
            nxt[delta - gap] += count
        freq = nxt
    boundary = abs(sum(gaps))
    return sum(n for d, n in freq.items() if abs(d) >= boundary) / (1 << len(gaps))


def index_games(rows, contestants, starts, fresh):
    times, positions = {}, {}
    for row in rows:
        if fresh:
            c, e, seed = (row[key] for key in ("chaser", "evader", "seed"))
            _require(all(n.startswith("rules-on-") for n in (c, e)), "changed brain")
            c, e = c.removeprefix("rules-on-"), e.removeprefix("rules-on-")
            pos = tuple(row["from"])
            _require(len(pos) == 2 and all(isfinite(v) for v in pos), "bad position")
            _require(positions.setdefault(seed, pos) == pos, f"inconsistent start {seed}")
            how, seconds = row["outcome"], row["seconds"]
        else:
            c, e, seed, how, seconds = row
        key = c, e, seed
        _require(type(seed) is int and seed in starts, f"wrong seed {seed}")
        _require(key not in times, f"duplicate game {key}")
        times[key] = _clock(how, seconds)
    expected = {(c, e, seed) for c, e in permutations(contestants, 2) for seed in starts}
    _require(set(times) == expected, "incomplete or unexpected pairings")
    return times


def compare(root=ROOT):
    root = Path(root)
    def read(file):
        return json.loads((root / file).read_text(encoding="utf-8"))

    entrants = read("leaderboard.json")
    board = read(entrants["league"]["records"])
    names = [v["play"] for v in entrants["cerebellums"].values() if any(v["play"] == row[0] for row in next(iter(board.values())))]      # who has played the league
    fresh = read(entrants["fresh_starts"]["records"])
    _require(len(names) == len(set(names)) > 2, "two cerebellums play under one name")
    _require(set(fresh) == {"fresh_" + a for a in board}, "arena mismatch")
    result = dict(board=0, fresh=0, comparisons=0, selected=0, kept=0, repeated=0, other_kept=0)
    for arena, rows in board.items():
        holdout = fresh["fresh_" + arena]
        result["board"] += len(rows)
        result["fresh"] += len(holdout)
        a = index_games(rows, names, range(8), False)
        b = index_games(holdout, names, range(1000, 1016), True)
        for x, y in combinations(names, 2):
            before = [a[y, x, k] - a[x, y, k] for k in range(8)]
            after = [b[y, x, k] - b[x, y, k] for k in range(1000, 1016)]
            same = sum(before) * sum(after) > 0
            result["comparisons"] += 1
            if _exact(before) <= .05:
                result["selected"] += 1
                result["kept"] += same
                result["repeated"] += same and _exact(after) <= .05
            else:
                result["other_kept"] += same
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the counts quoted in this release")
    args = parser.parse_args()
    counts = compare()
    print(json.dumps(counts, sort_keys=True))
    if args.check:
        _require(counts == dict(board=5184, fresh=10368, comparisons=324, selected=104, kept=104, repeated=85, other_kept=141), "recheck the claims in docs/SCORING.md")
