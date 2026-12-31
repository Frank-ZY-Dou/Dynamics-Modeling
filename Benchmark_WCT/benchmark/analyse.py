#!/usr/bin/env python3
"""What a match says, by the clock (scoring.py): every player in both roles, every pair from the same starts, and how the games ended.

    python benchmark/analyse.py FOLDER [FOLDER ...]

FOLDER: recorded games of play.py, which writes this beside them as match.md.  Standard library only."""
import argparse
import collections
import json
import statistics
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring                                                                              # noqa: E402

ENDS = ("tag", "evaded", "chaser fell", "chaser out", "evader fell", "evader out")


def answers(folder, record):
    """{role: [(tokens or None, seconds or None, whether it was valid) of every answer]} of a game."""
    out = collections.defaultdict(list)
    for line in open(Path(folder) / f"{record['label']}.decisions.jsonl"):
        row = json.loads(line)
        out[row["player"]].append((row.get("tokens"), row.get("seconds"), row["valid"]))
    return out


def middle(values, form="{:.0f}"):
    values = [v for v in values if v is not None]
    return form.format(statistics.median(values)) if values else "–"


def small(p):
    return "< 0.001" if p < 0.0005 else f"{p:.3f}"


def signed(v):
    return f"{v:+.1f}".replace("-", "−")


def report(folders):
    """The tables of some folders of games, as lines."""
    games, told = {}, collections.defaultdict(list)
    for folder in folders:
        for key, record in scoring.load(folder).items():
            if key in games:
                raise SystemExit(f"{key} is in more than one of these folders")
            games[key] = record
            for role, some in answers(folder, record).items():
                told[record[role]] += some
    ends = collections.Counter(scoring.outcome(g)[0] for g in games.values())
    lines = [f"{len(games)} games: " + ", ".join(f"{ends[e]} {e}" for e in ENDS if ends[e]), "",
             "| player | margin | caught, as chaser | average chase time | escaped, as evader | average time free | own falls | ran off | invalid answers | tokens an answer | seconds it computed |",
             "|---" * 11 + "|"]
    for name, p in scoring.profiles(games).items():
        some = told[name]
        margin = f"{signed(p['margin'])} s" if p["chases"] and p["runs"] else scoring.told(None)
        lines.append(f"| {name} | {margin} | {p['caught']} of {p['chases']} | {scoring.told(p['chase_time'])} | {p['escaped']} of {p['runs']} | {scoring.told(p['free_time'])} | {p['own_falls']} | {p['own_exits']} | "
                     f"{sum(not v for *_, v in some)} of {len(some)} | {middle(t for t, _, _ in some)} | {middle((s for _, s, _ in some), '{:.2f}')} |")
    lines += ["", "| pair, the better one first | starts | free longer by | 95 of 100 | p | escaped, the first | escaped, the other |", "|---" * 7 + "|"]
    for a, b in combinations(sorted({n for key in games for n in key[:2]}), 2):
        gaps = scoring.by_start(games, a, b)
        if not gaps:
            continue
        if sum(gaps.values()) < 0:
            a, b, gaps = b, a, {s: -g for s, g in gaps.items()}
        low, high, _ = scoring.spread({(a, b): gaps}, zero=b)[a]
        away = [sum(not scoring.caught(games[c, e, s]) for s in gaps) for c, e in ((b, a), (a, b))]
        lines.append(f"| {a}, {b} | {len(gaps)} | {signed(scoring.mean(gaps.values()))} s | {signed(low)} to {signed(high)} s | {small(scoring.chance(gaps.values()))} | {away[0]} of {len(gaps)} | {away[1]} of {len(gaps)} |")
    return lines + ["", "Margin: average time free less average chase time.  Free longer by: how much longer one stayed free from the other than the other from it, start by start; "
                    "p: how often as large a difference comes from chance alone; 95 of 100: its range if the starts were drawn again (docs/SCORING.md)."]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    print("\n".join(report(parser.parse_args().folders)))


if __name__ == "__main__":
    main()
