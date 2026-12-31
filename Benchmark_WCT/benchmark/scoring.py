#!/usr/bin/env python3
"""How a chase is scored: by the clock, as World Chase Tag keeps it for its athletes.

One number says how a chase went: how long the evader stayed free.  The chaser wants it short, the evader wants it long.

    a tag                                 the time of the tag
    no tag                                the whole time, LIMIT
    the evader falls, or leaves the arena the time of that: the game waits for no robot to get up or to come back, so it is caught there
    the chaser falls, or leaves the arena the whole time: it will tag no one any more

No game is left out, so nobody gains by falling, or by running off, when a game is being lost.

Every entrant plays both roles on the same starts and so has two abilities, each with a rate and a time, the four numbers
World Chase Tag gives for an athlete (worldchasetag.com/chasers): caught and average chase time as chaser, escaped and
average time free as evader.  A chase without a tag counts with its whole time in both averages, as it does there.

Entrants are ordered by their margin: average time free less average chase time, how much longer an entrant stays free
than it lets the others.  That is the official Sudden Death, which the longer total time free decides (rulebook 1.1.7),
played over many chases.  The count goes beside it: evasion difference, evasions made less evasions allowed, by which
World Chase Tag orders teams that are level in a group (8.3.1).

Two entrants meet in 16 chases, 8 starts in both roles: as many as an official match has.  Scored as one, an evasion is a
point, and at equal points the longer total time free wins.

Is a difference more than chance?  From every start both entrants of a pair ran once, so each start gives one number: how
much longer the one stayed free than the other.  If it made no difference who ran, every such number could as well have
the other sign.  Of all ways to set the signs, p is the share in which the mean lies at least as far from zero: counted, not
sampled, so that it is exact however few or many starts there are.

    python benchmark/scoring.py FOLDER...                  the abilities and the matches of recorded games, folder by folder
    python benchmark/scoring.py --save ROWS.json FOLDER... and write every game's result, one line each, to a small file

Standard library only."""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from itertools import combinations
from pathlib import Path

STEP = 0.5                                                  # seconds between two answers of a game
LIMIT = 30.0                                                # seconds; World Chase Tag's chases last 20, for people
CLOCK = 1000.0                                              # tokens that take a second of the game, on the thinking clock of the board
KNOWN, DRAWN = 8, 8                                         # starts of an exam: the board's, and those drawn after the entry was handed in
DRAWS = 100_000                                             # drawn seeds begin here; those from 1000 up to it start the evader anywhere, too, and are for trying


def drawn(draw, count):
    """The seeds of `count` different starts that nobody could know or choose, from ROUND:VALUE of the public lottery (draw.py)."""
    if not re.fullmatch(r"[1-9][0-9]*:[0-9a-f]{64}", draw):
        raise ValueError(f"{draw!r} is not ROUND:VALUE as benchmark/draw.py prints it")
    out, k = [], 0
    while len(out) < count:
        seed = DRAWS + int(hashlib.sha256(f"{draw} {k}".encode()).hexdigest()[:12], 16) % 900_000
        out, k = out + [seed] * (seed not in out), k + 1
    return out


def exam_seeds(draw):
    """The starts of an exam: the board's eight, and eight of this draw."""
    return [*range(KNOWN), *drawn(draw, DRAWN)]


def outcome(game):
    """(how it ended, after how many seconds) of a game's record, or of a row of a table of games."""
    game = game.get("summary", game)
    return game["outcome"], float(game["seconds"])


def caught(game):
    return outcome(game)[0] in ("tag", "evader fell", "evader out")


def free(game, limit=None):
    """How long the evader stayed free, in seconds.  limit: how long the chase lasts; by default what the record says of it, and LIMIT if it says nothing."""
    return outcome(game)[1] if caught(game) else limit or game.get("limit") or LIMIT


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def profile(chased, fled, limit=None):
    """An entrant's two abilities, from the games it played as chaser and as evader."""
    made, allowed = sum(not caught(g) for g in fled), sum(not caught(g) for g in chased)
    chase_time, free_time = mean(free(g, limit) for g in chased), mean(free(g, limit) for g in fled)
    return {"chases": len(chased), "caught": len(chased) - allowed, "chase_time": chase_time, "runs": len(fled), "escaped": made,
            "free_time": free_time, "margin": free_time - chase_time if chased and fled else 0.0, "difference": made - allowed,
            **{key: sum(outcome(g)[0] == f"chaser {what}" for g in chased) + sum(outcome(g)[0] == f"evader {what}" for g in fled)
               for key, what in (("own_falls", "fell"), ("own_exits", "out"))}}


def told(seconds):
    """A mean time, or a dash for a role that was not played."""
    return "–" if seconds is None else f"{seconds:.1f} s"


def profiles(games, limit=None):
    """entrant -> its profile, best first.  games: {(chaser, evader, start): record}."""
    names = sorted({n for key in games for n in key[:2]})
    made = {n: profile([g for k, g in games.items() if k[0] == n], [g for k, g in games.items() if k[1] == n], limit) for n in names}
    return dict(sorted(made.items(), key=lambda item: order(item[1])))


def card(p, seconds=None, turns=None, invalid=0, limit=LIMIT):
    """The scores on an entrant's card, 0 to 100, from its profile in the reference match, where everyone plays the same opponent.

    chase       the share of the clock it saves as chaser: 0 catches nobody
    run         the share of the clock it stays free as evader: 100 is never caught
    overall     the mean of the two, which is 50 and its margin as a share of the clock: the opponent itself has 50
    thinking    the speed of a live game that its median answer reaches: 100 answers within the STEP between two answers
    answers     turns with a valid answer
    footing     games in which its own robot kept its feet and stayed inside the line

    seconds: its median time for an answer, 0 for a program that needs none worth naming; None: not known."""
    chase, run = 100 * (1 - p["chase_time"] / limit), 100 * p["free_time"] / limit
    return {"overall": round((chase + run) / 2), "chase": round(chase), "run": round(run),
            "thinking": None if seconds is None else 100 if seconds <= STEP else max(1, round(100 * STEP / seconds)),
            "answers": round(100 * (1 - invalid / turns)) if turns else None,
            "footing": round(100 * (1 - (p["own_falls"] + p["own_exits"]) / (p["chases"] + p["runs"])))}


def order(p):
    """Sorts profiles best first."""
    return -round(p["margin"], 6), -p["difference"], -p["escaped"]


def matches(games, limit=None):
    """[(first, second, evasions of each, total time free of each, winner or None)]: every pair as a match, on the starts both
    played in both roles."""
    out = []
    for a, b in combinations(sorted({n for key in games for n in key[:2]}), 2):
        starts = sorted(k[2] for k in games if k[:2] == (a, b) and (b, a, k[2]) in games)
        if not starts:
            continue
        mine, theirs = [games[b, a, s] for s in starts], [games[a, b, s] for s in starts]      # a runs from b; b runs from a
        points = tuple(sum(not caught(g) for g in run) for run in (mine, theirs))
        clock = tuple(round(sum(free(g, limit) for g in run), 3) for run in (mine, theirs))              # to the millisecond, as it is measured
        first = points if points[0] != points[1] else clock
        out.append((a, b, points, clock, None if first[0] == first[1] else a if first[0] > first[1] else b))
    return out


def by_start(games, a, b, limit=None):
    """{start: how many seconds longer a stayed free than b} over the starts both ran from the other."""
    return {s: free(games[b, a, s], limit) - free(games[a, b, s], limit) for s in sorted({k[2] for k in games}) if (a, b, s) in games and (b, a, s) in games}


def longer(games, a, b, limit=None):
    """(starts, how many seconds longer a stayed free than b on average, p) over the starts both ran from the other."""
    gaps = list(by_start(games, a, b, limit).values())
    return len(gaps), mean(gaps) or 0.0, chance(gaps)


def chance(gaps):                                           # any iterable of seconds
    """Of all ways to set the signs of these differences, the share in which their sum lies at least as far from zero.

    Exact for any number of them: they are taken in milliseconds, and one long number counts, digit by digit, the ways that lead to each sum."""
    steps = [round(1000 * g) for g in gaps]
    unit = math.gcd(*steps) if steps else 0
    if not unit or not sum(steps):
        return 1.0
    moved, far = [abs(s) // unit for s in steps if s], abs(sum(steps)) // unit
    bits, ways = len(moved) + 1, 1                          # a digit has room for all 2 ** len(moved) ways
    for s in moved:                                         # digit k: how many of the ways give the plus sign to differences that add up to k
        ways += ways << s * bits
    first = (sum(moved) + far) // 2                         # from here on the sum is at least `far`; as many ways lead to one as low
    return min(1.0, 2 * ((ways >> first * bits) % ((1 << bits) - 1)) / 2 ** len(moved))


def solved(rows):
    """The unknowns of as many linear equations, each a list of its coefficients with the right side at the end."""
    size = len(rows)
    for k in range(size):
        best = max(range(k, size), key=lambda r: abs(rows[r][k]))
        rows[k], rows[best] = rows[best], rows[k]
        if abs(rows[k][k]) < 1e-9:
            raise ValueError("the equations have no single solution")
        for r in range(size):
            if r != k and rows[r][k]:
                share = rows[r][k] / rows[k][k]
                rows[r] = [x - share * y for x, y in zip(rows[r], rows[k])]
    return [rows[i][size] / rows[i][i] for i in range(size)]


def ratings(margins, zero=None):
    """entrant -> its rating in seconds, best first, from {(a, b): how much longer a stayed free than b}, one entry a pair.

    The ratings whose differences come closest to all margins at once (least squares), so an entrant is not favoured by the pairs
    that are still open.  `zero` stands at 0, so that a rating does not move when others enter; without it, or if it is not among them,
    the mean is 0.  Entrants that have not met, not even through others, cannot be rated together."""
    names = sorted({n for pair in margins for n in pair})
    met, line = {names[0]} if names else set(), names[:1]
    while line:
        n = line.pop()
        new = {b if a == n else a for a, b in margins if n in (a, b)} - met
        met |= new
        line += new
    if met != set(names):
        raise ValueError(f"no rating: {', '.join(sorted(set(names) - met))} has not met the others, not even through others")
    size, at = len(names), {n: i for i, n in enumerate(names)}
    rows = [[0.0] * size + [0.0] for _ in names]
    for (a, b), more in margins.items():
        for one, other, sign in ((at[a], at[b], 1), (at[b], at[a], -1)):
            rows[one][one] += 1
            rows[one][other] -= 1
            rows[one][size] += sign * more
    rows[-1] = [1.0] * size + [0.0]                         # the last equation follows from the others: the mean is 0 in its place
    made = dict(zip(names, solved(rows)))
    made = {n: r - made.get(zero, 0.0) for n, r in made.items()}
    return dict(sorted(made.items(), key=lambda item: -round(item[1], 6)))


def spread(gaps, share=0.95, zero=None, group=None):
    """entrant -> (low, high, first), from {(a, b): by_start() of the pair}: how far the ratings hang on the starts that were drawn.

    The starts are drawn again, as many as there are, with replacement and the same draw for every pair, because all pairs met from the same starts.
    low to high holds the middle 95 % of an entrant's ratings over the draws, first is the share of the draws in which it comes out on top.  A rating is linear
    in the margins, so the rating of a draw is the mean of the ratings from its single starts.  Up to 8 starts all draws there are are counted, each as
    often as it comes; beyond, 20,000 are drawn with a fixed seed.  group: a function from a start to the arena it lies in; the starts are then drawn
    again within each arena, as many as it has, so that every arena keeps its weight."""
    (starts,) = {tuple(g) for g in gaps.values()}                                      # every pair from the same starts
    each, n = [ratings({pair: g[s] for pair, g in gaps.items()}, zero) for s in starts], len(starts)
    if n <= 8 and not group:
        total, draws = n ** n, [(math.factorial(n) // math.prod(map(math.factorial, w)), w) for w in shares(n, n)]
    else:
        total, rng, draws, places = 20000, random.Random(0), [], {}
        for k, s in enumerate(starts):
            places.setdefault(group(s) if group else None, []).append(k)
        for _ in range(total):
            again = [place[rng.randrange(len(place))] for place in places.values() for _ in place]
            draws.append((1, [again.count(k) for k in range(n)]))
    made = [(p, {name: sum(k * r[name] for k, r in zip(w, each) if k) / n for name in each[0]}) for p, w in draws]
    first = [(p, [name for name, v in r.items() if v > max(r.values()) - 1e-9]) for p, r in made]      # who shares the first place shares the draw
    out, cut = {}, round(1000 * (1 - share) / 2)                                        # thousandths of the draws below and above; whole numbers, for no rounding may move an end
    for name in each[0]:
        mine, below, ends = sorted((r[name], p) for p, r in made), 0, []
        for value, p in mine:
            below += p
            while len(ends) < 2 and 1000 * below >= (cut, 1000 - cut)[len(ends)] * total:
                ends.append(value)
        out[name] = (*ends, sum(p / len(tops) for p, tops in first if name in tops) / total)
    return out


def shares(total, parts):
    """All ways to share `total` draws among `parts` starts."""
    if parts == 1:
        yield (total,)
        return
    for k in range(total + 1):
        for rest in shares(total - k, parts - 1):
            yield (k, *rest)


def abilities(times, zero=None):
    """(level, {entrant: (chase, run)}) from {(chaser, evader): seconds the evader stayed free on average}, every pair in both roles.

    The two parts of a rating, in seconds: chase, how much sooner an entrant catches than the average one, and run, how much longer it
    stays free, against the same opponents.  They are the parts for which level - chase of the chaser + run of the evader comes closest
    to all times at once (least squares), each with a mean of 0; with `zero` they are counted from that entrant's, and level is the time of its own chase of itself.  Because every pair has met in both roles, chase + run is the
    entrant's rating above: so a team's rating is split into its offense and its defense (Massey 1997, chapter 4)."""
    names = sorted({n for pair in times for n in pair})
    if {(e, c) for c, e in times} != set(times):
        raise ValueError("a pair has met in one role only")
    size, at = len(names), {n: i for i, n in enumerate(names)}
    rows = [[0.0] * (2 * size + 2) for _ in range(2 * size + 1)]                   # unknowns: everyone's chase, everyone's run, the level
    for (c, e), t in times.items():
        parts = {at[c]: -1.0, size + at[e]: 1.0, 2 * size: 1.0}
        for i, x in parts.items():
            for j, y in parts.items():
                rows[i][j] += x * y
            rows[i][-1] += x * t
    rows[size - 1] = [1.0] * size + [0.0] * (size + 2)                             # two equations follow from the others: the means are 0
    rows[2 * size - 1] = [0.0] * size + [1.0] * size + [0.0, 0.0]
    *made, level = solved(rows)
    chase, run = (made[at[zero]], made[size + at[zero]]) if zero in at else (0.0, 0.0)
    return level - chase + run, {n: (made[i] - chase, made[size + i] - run) for n, i in at.items()}


def load(folder):
    """{(chaser, evader, start): record} of a folder of recorded games."""
    out = {}
    for path in sorted(Path(folder).glob("g*.result.json")):
        record = json.loads(path.read_text())
        if "summary" in record:
            out[record["chaser"], record["evader"], int(record["seed"])] = record
    return out


def answered(path):
    """Whose answers a file of decisions holds."""
    return {json.loads(line).get("player") for line in path.read_text().splitlines()} if path.exists() else set()


def whole(folder, pairs=None, seeds=None, **setting):
    """load(), if the folder holds one whole match and nothing else; else ValueError says what is wrong with it.

    Every file of a result must be a game that ended without a fault, named as `play.py --replay` finds it, once, with the answers of both robots and the sum
    of its states beside it; every pair must have met in both roles from the same starts.  pairs: the pairs that must be there, and no others; seeds: the starts; setting: what every record must say of itself,
    for example game=2, track="global", arena="wct_quad_v4", limit=30.0, clock=None.  So what is counted is what a replay has checked."""
    folder, games, wrong = Path(folder), {}, []
    for path in sorted(folder.glob("*.result.json")):
        r = json.loads(path.read_text())
        label = f"g{int(r['index']):02d}_{r['chaser']}_vs_{r['evader']}_seed{r['seed']}"
        key = r["chaser"], r["evader"], int(r["seed"])
        if path.name != f"{label}.result.json" or r.get("label") != label:
            wrong.append(f"{path.name} is not the name of its game, {label}")
        elif "summary" not in r or "error" in r:
            wrong.append(f"{label} did not end as it should")
        elif key in games:
            wrong.append(f"{r['chaser']} chased {r['evader']} from start {r['seed']} twice")
        elif not r.get("states_sha256") or {"chaser", "evader"} - answered(path.with_name(f"{label}.decisions.jsonl")):
            wrong.append(f"{label} lacks its states or the answers of a robot")
        for name, value in setting.items():
            if r.get(name) != value:
                wrong.append(f"{label}: {name} is {r.get(name)!r} and not {value!r}")
        games[key] = r
    met = {frozenset(k[:2]) for k in games}
    if pairs is not None and met != {frozenset(p) for p in pairs}:
        wrong.append(f"the pairs {sorted(map(sorted, met))} and not {sorted(map(sorted, pairs))}")
    for pair in met:
        a, b = sorted(pair)
        there, back = ({k[2] for k in games if k[:2] == way} for way in ((a, b), (b, a)))
        if there != back or (seeds is not None and there != set(seeds)):
            wrong.append(f"{a} and {b} met from the starts {sorted(there)} and {sorted(back)}" + (f" and not {sorted(seeds)}" if seeds is not None else ""))
    if wrong or not games:
        raise ValueError(f"{folder}: " + ("; ".join(wrong[:5]) + (f"; and {len(wrong) - 5} more" if len(wrong) > 5 else "") if wrong else "no games"))
    return games


def rated(met, least=3, kin=None):
    """Who can be rated: every entrant that has met at least `least` others who can be rated themselves.  met: {entrant: those it has met}; kin: {entrant: its
    family}: variants of one model count as one opponent, and one's own not at all, so that nobody rises on relatives entered for it."""
    kin, left = kin or {}, set(met)
    family = lambda n: kin.get(n, n)
    while True:
        out = {n for n in left if len({family(b) for b in met[n] if b in left} - {family(n)}) < min(least, len({family(m) for m in met}) - 1)}
        if not out:
            return left
        left -= out


def without_one(margins, zero=None):
    """{entrant: (lowest, highest rating if any one pair had not met)}: how much hangs on the choice of a single opponent."""
    kept = {}
    for gone in margins:
        try:
            made = ratings({pair: more for pair, more in margins.items() if pair != gone}, zero)
        except ValueError:                                                       # without this pair somebody has met nobody
            continue
        for n, r in made.items():
            low, high = kept.get(n, (r, r))
            kept[n] = min(low, r), max(high, r)
    return kept


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folders", nargs="+")
    parser.add_argument("--save")
    args = parser.parse_args()
    saved = {}
    for folder in args.folders:
        games = load(folder)
        print(f"{folder}: {len(games)} games")
        print("| entrant | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls | ran off |\n" + "|---" * 9 + "|")
        for n, p in profiles(games).items():
            margin = f"{p['margin']:+.1f} s" if p["chases"] and p["runs"] else told(None)
            print(f"| {n} | {margin} | {p['caught']} of {p['chases']} | {told(p['chase_time'])} | {p['escaped']} of {p['runs']} | {told(p['free_time'])} | {p['difference']:+d} | {p['own_falls']} | {p['own_exits']} |")
        for a, b, points, clock, winner in matches(games):
            _, more, p = longer(games, a, b)
            print(f"{a} {points[0]} : {points[1]} {b} in evasions, total time free {clock[0]:.1f} s to {clock[1]:.1f} s: {winner or 'nobody'} wins; "
                  f"{a} free {more:+.1f} s a run against {b}, {'p < 0.001' if p < 0.0005 else f'p = {p:.3f}'}")
        saved[Path(folder).name] = [{"chaser": c, "evader": e, "seed": k, "from": r["summary"]["evader_start"], "outcome": r["summary"]["outcome"],
                                     "seconds": r["summary"]["seconds"]} for (c, e, k), r in games.items()]
    if args.save:
        Path(args.save).write_text("{\n" + ",\n".join(f" {json.dumps(name)}: [\n  " + ",\n  ".join(json.dumps(r) for r in rows) + "\n ]" for name, rows in saved.items()) + "\n}\n")
        print(f"wrote {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
