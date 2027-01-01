#!/usr/bin/env python3
"""The leaderboard of both layers, brains and cerebellums, counted from the records in this folder.

    python benchmark/leaderboard.py                      write the tables into LEADERBOARD.md, and the short ones into README.md
    python benchmark/leaderboard.py --check              exit 1 if they are not what the records give
    python benchmark/leaderboard.py --entry FOLDER       whether a folder of games is a whole exam, and what it says

A brain is the high-level controller: what decides, every 0.5 s, where a robot goes (a language model, an agent, any program).  A cerebellum is
the low-level controller: the learned policy that moves the body there, with the crossings its driver has proven.  Brains are compared
under one cerebellum, cerebellums under one brain.  leaderboard.json lists what is entered:

    arenas        name for `play.py --arena` -> {name, file, what, source, league}: the arena's file in arena/, what it is in the world and where its measures come from; league
                  (true): one of World Chase Tag's own, in which the cerebellums play their league
    tracks        short name -> {name, status, what}: what a brain is given
    brains        short name -> {name, settings, source, card, program}: who makes the model or the program and how it is called; card: {code, maker, colour};
                  program (optional, true): it is no language model
    cerebellums   short name -> {name, what, source, licence, weights, data, policy, spot_turns, sees_robots, play}: who trained the policy, with what; licence:
                  that of its weights; data: the folder with motion.json and, for every arena, moves.json and doors.json; policy: the folder with policy.onnx and
                  meta.json, or null for the policy that humanoid/fetch_svm.py fetches; spot_turns: whether it turns on the spot; sees_robots (optional, true): the
                  other robot is in its depth image; play: its name after @ in `play.py --match BRAIN@CEREBELLUM`
    draw          the round of the public lottery (draw.py) for the league and for the programs of this folder: named here before it was drawn
    exams         [{brain, records, track, clock, title, pull}]: `play.py --exam BRAIN --draw ROUND:VALUE`.  clock (optional): tokens a second; title (optional): for one that
                  is not the brain's plain setting, such as the same model with less thinking; pull: the pull request with which it was handed in, whose draw it has
    pairs         [{records, clock}]: `play.py --match A,B`, two brains against each other
    league        {records}: the folder that benchmark/league.py wrote
    towns         {records, arenas}: the same league in generated arenas whose ground goes up and down (arena/generate.py)

A match counts only if it is whole: every game there once and without a fault, both roles from the same starts, those that the exam asks for, version 2 of the game, and
both robots under the reference cerebellum exactly as it stands in this folder (scoring.whole, fair).  Every number in the tables is counted here from those files; none is
typed in.  Whether the games replay, and whether the draw is the right one, is checked when an entry is taken in (CONTRIBUTING.md).
What was played in version 1 of the game, until 28 December 2026, stands in version1/LEADERBOARD.md.  Standard library only."""
import argparse
import json
import statistics
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoring                                                                              # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->", "<!-- end of tables -->"
RULES, BODY = "rules", "moves-robust-s2"        # the opponent of every exam, and the cerebellum that both robots run on there
SEEING = ("rules", "search", "still", "wander", "hider", "edger", "percher")                          # programs of this folder that know where both robots are (play.py OWN)
PROVEN, FALLS, TRIALS = 0.90, 0.05, 24          # a crossing counts as proven as in humanoid/navigate.py
MINUS = "−"


def signed(v, unit=""):
    return "0" + unit if abs(v) < 0.05 else f"{v:+.1f}{unit}".replace("-", MINUS)


def chance(p):
    return "p < 0.001" if p < 0.0005 else f"p = {p:.3f}"


def of(k, n):
    return f"{k} of {n}" if n else "–"


def reference():
    """What a record must say of both robots' cerebellum in an exam: the reference, with the measurements of this folder, blind to the other robot."""
    c = next(c for c in json.loads((ROOT / "leaderboard.json").read_text())["cerebellums"].values() if c["play"] == BODY)
    return {"name": BODY, "policy": c["policy"] or "released", "moves": f"{c['data']}/quad12/moves.json", "doors": f"{c['data']}/quad12/doors.json", "motion": f"{c['data']}/motion.json",
            "spot_turns": c["spot_turns"], "sees_robots": c.get("sees_robots", False)}


def fair(games, track, clock):
    """ValueError unless both robots of every game ran under the reference as it stands here, each steered by the brain that the game names."""
    if clock not in (None, scoring.CLOCK) or (clock and track != "global"):
        raise ValueError(f"the board has one clock, {scoring.CLOCK:g} tokens a second, in the global track")
    body = reference()
    for g in games.values():
        if g["cerebellum"] != {"chaser": body, "evader": body} or g["brain"] != {"chaser": g["chaser"], "evader": g["evader"]}:
            raise ValueError(f"{g['label']}: not played by the brains that it names on {BODY} as it stands in this folder")
        if track == "rgb" and {g["chaser"], g["evader"]} & set(SEEING) != {RULES}:
            raise ValueError(f"{g['label']}: in the camera track the fixed rules alone may know where both robots are")


# ---- the exams
def exam(folder, brain=None, track="global", clock=None):
    """What an exam says: {brain, profile, low, high, p, answers...}; ValueError if it is not a whole one."""
    folder = ROOT / folder
    first = next(iter(sorted(folder.glob("*.result.json"))), None)
    if first is None:
        raise ValueError(f"{folder}: no games")
    told = json.loads(first.read_text())
    who = brain or next((n for n in (told["chaser"], told["evader"]) if n != RULES), RULES)
    if not told.get("draw"):
        raise ValueError(f"{folder}: the games do not say from which draw their starts are (play.py --exam)")
    seeds = scoring.exam_seeds(told["draw"])
    games = scoring.whole(folder, pairs=[(who, RULES)], seeds=seeds, game=2, track=track, arena="wct_quad_v4", limit=scoring.LIMIT, clock=clock, draw=told["draw"])
    fair(games, track, clock)
    gaps = scoring.by_start(games, who, RULES)
    low, high, _ = scoring.spread({(who, RULES): gaps}, zero=RULES)[who]
    turns, wrong, tokens, seconds = 0, 0, [], []
    for g in games.values():
        role = "chaser" if g["chaser"] == who else "evader"
        for line in open(folder / f"{g['label']}.decisions.jsonl"):
            row = json.loads(line)
            if row["player"] == role:
                turns, wrong = turns + 1, wrong + (not row["valid"])
                tokens += [row["tokens"]] if row.get("tokens") else []
                seconds += [row["seconds"]] if row.get("seconds") is not None else []
    return {"brain": who, "games": games, "gaps": gaps, "profile": scoring.profiles(games)[who], "low": low, "high": high, "p": scoring.chance(gaps.values()), "turns": turns, "wrong": wrong,
            "tokens": statistics.median(tokens) if tokens else None, "seconds": statistics.median(seconds) if seconds else None, "draw": told["draw"], "unknown": scoring.mean(gaps[s] for s in seeds[scoring.KNOWN:]),
            "cuts": sum(bool(g.get("cut")) for g in games.values())}


def exams(entered, clocked, track="global"):
    """The exams of one kind, best first: with the world waiting, or on the clock."""
    out = [dict(exam(e["records"], e["brain"], track, e.get("clock")), title=e.get("title") or entered["brains"][e["brain"]]["name"], records=e["records"], clock=e.get("clock"),
                program=entered["brains"][e["brain"]].get("program", False)) for e in entered.get("exams", []) if bool(e.get("clock")) == clocked and e.get("track", "global") == track]
    return sorted(out, key=lambda e: (*scoring.order(e["profile"]), e["title"]))


def exam_table(rows, clocked=False):
    lines = ["| | brain | margin | caught, as chaser | average chase time | escaped, as evader | average time free | falls, exits | valid answers | " + ("tokens an answer |" if clocked else "tokens an answer | records |"),
             "|---" * (9 if clocked else 10) + "|" + ("---|" if clocked else "")]
    for k, e in enumerate(rows, 1):
        p, name = e["profile"], f"*{e['title']}*" if e["program"] else f"**{e['title']}**"
        lines.append(f"| {k} | {name} | **{signed(p['margin'], ' s')}**<br><sub>{signed(e['low'])} to {signed(e['high'])}, {chance(e['p'])};<br>drawn starts alone {signed(e['unknown'])}</sub> | {of(p['caught'], p['chases'])} | {p['chase_time']:.1f} s | {of(p['escaped'], p['runs'])} | "
                     f"{p['free_time']:.1f} s | {p['own_falls']}, {p['own_exits']} | {of(e['turns'] - e['wrong'], e['turns'])} | {format(round(e['tokens']), ',') if e['tokens'] else '–'} |" + (f" [`{e['records']}`]({e['records']}) |" if not clocked else ""))
    return lines


# ---- pair by pair
def head_to_head(entered):
    """[(records, clock, better, other, starts, seconds longer free, p, their escapes)] of the brains that have met, whatever else they were."""
    out = []
    for entry in entered.get("pairs", []):
        clock = entry.get("clock")
        games = scoring.whole(ROOT / entry["records"], game=2, track="global", arena="wct_quad_v4", limit=scoring.LIMIT, clock=clock)
        fair(games, "global", clock)
        for a, b in combinations(sorted({n for key in games for n in key[:2]}), 2):
            gaps = scoring.by_start(games, a, b)
            if sum(gaps.values()) < 0:
                a, b, gaps = b, a, {s: -g for s, g in gaps.items()}
            away = [sum(not scoring.caught(games[c, e, s]) for s in gaps) for c, e in ((b, a), (a, b))]
            out.append((entry["records"], clock, a, b, len(gaps), scoring.mean(gaps.values()), scoring.chance(gaps.values()), away))
    return out


# ---- the league of the cerebellums
def league(entered, which="league"):
    """({arena: {(chaser, evader, seed): {outcome, seconds}}}, {cerebellum: how many of its chases are missing}).  Rated are those that have met one another in all
    arenas of the league from all starts: nobody is measured where it does well alone, and nobody's gaps take an arena from the others."""
    folder, draws, there, arenas = ROOT / entered[which]["records"], set(), {}, entered[which].get("arenas") or [a for a, told in entered["arenas"].items() if told.get("league")]
    for arena in arenas:
        path = folder / f"{arena}.json"
        there[arena] = {}
        if not path.exists():
            continue
        told = json.loads(path.read_text())
        if told["game"] != 2 or told["seeds"] != scoring.exam_seeds(told["draw"]):
            raise ValueError(f"{path}: not the starts of a draw of version 2")
        draws.add(told["draw"])
        for chaser, evader, seed, outcome, seconds, _ in told["games"]:
            if (chaser, evader, seed) in there[arena]:
                raise ValueError(f"{path}: {chaser} chased {evader} from start {seed} twice")
            there[arena][chaser, evader, seed] = {"outcome": outcome, "seconds": seconds}
    if len(draws) > 1:
        raise ValueError(f"{folder}: one league has one draw")
    seeds, left, waiting = scoring.exam_seeds(*draws) if draws else [None], [c["play"] for c in entered["cerebellums"].values()], {}
    while True:                                             # whoever lacks most goes, until those that are left have all met
        lacks = {n: sum((*way, s) not in there[arena] for arena in arenas for m in left if m != n for way in ((n, m), (m, n)) for s in seeds) for n in left}
        worst = max(left, key=lambda n: (lacks[n], left.index(n)), default=None)
        if worst is None or not lacks[worst]:
            break
        waiting[worst] = lacks[worst]
        left.remove(worst)
    return {arena: {key: g for key, g in there[arena].items() if {*key[:2]} <= set(left)} for arena in arenas} if len(left) > 1 else {}, waiting


def standings(by_arena, zero=BODY):
    """(overall, by arena, by role) of a league: {name: (rating, low, high)}, {arena: {name: rating}}, {name: (chase, run)}.  The rating of an arena: the numbers whose
    differences come closest to all margins between two there (scoring.ratings); the overall one: their mean over the arenas, so that each has the same weight."""
    gaps, times = {}, {}
    names = sorted({n for games in by_arena.values() for key in games for n in key[:2]})
    for a, b in combinations(names, 2):
        gaps[a, b] = {(arena, s): g for arena, games in by_arena.items() for s, g in scoring.by_start(games, a, b).items()}
    for a in names:
        for b in names:
            if a != b:
                times[a, b] = scoring.mean(scoring.mean(scoring.free(g) for key, g in games.items() if key[:2] == (a, b)) for games in by_arena.values())
    each = {arena: scoring.ratings({pair: scoring.mean(v for (where, _), v in g.items() if where == arena) for pair, g in gaps.items()}, zero) for arena in by_arena}
    mean = {n: scoring.mean(each[arena][n] for arena in each) for n in names}
    firm = scoring.spread(gaps, zero=zero, group=lambda start: start[0])
    _, parts = scoring.abilities(times, zero)
    return {n: (mean[n], *firm[n][:2]) for n in sorted(names, key=lambda n: -mean[n])}, each, parts


def crossings(folder):
    """(proven, sides measured) of a doors.json."""
    path = ROOT / folder / "doors.json"
    if not path.exists():
        return None
    doors = json.loads(path.read_text())["doors"]
    return sum(d["trials"] >= TRIALS and d["over"] / d["trials"] >= PROVEN and (d["fell"] + d.get("out", 0)) / d["trials"] <= FALLS for d in doors), len(doors)


def league_table(entered):
    by_arena, waiting = league(entered)
    if not by_arena:
        return ["*The league of version 2 is being played.*"]
    overall, each, parts = standings(by_arena)
    entry = {c["play"]: c for c in entered["cerebellums"].values()}
    lines = ["| | cerebellum | rating | as chaser | as evader | " + " | ".join(entered["arenas"][a]["name"] for a in by_arena) + " | falls, exits | crossings |",
             "|---" * (5 + len(by_arena)) + "|---|---|"]
    for k, (n, (rating, low, high)) in enumerate(overall.items(), 1):
        own = [(key, g) for games in by_arena.values() for key, g in games.items() if n in key[:2]]
        lost = [sum(g["outcome"] == f"{'chaser' if key[0] == n else 'evader'} {what}" for key, g in own) for what in ("fell", "out")]
        proven = [crossings(f"{entry[n]['data']}/{a}") for a in by_arena]
        lines.append(f"| {k} | **{entry[n]['name']}**{' (sees the other robot)' if entry[n].get('sees_robots') else ''} | " + ("**0**<br><sub>the zero</sub>" if n == BODY else f"**{signed(rating, ' s')}**<br><sub>{signed(low)} to {signed(high)}</sub>")
                     + f" | {signed(parts[n][0])} | {signed(parts[n][1])} | " + " | ".join(signed(each[a][n]) for a in by_arena) + f" | {100 * lost[0] / len(own):.1f}%, {100 * lost[1] / len(own):.1f}% | {sum(p[0] for p in proven if p)} |")
    count = sum(len(g) for g in by_arena.values())
    lines += ["", f"{count:,} chases: everyone against everyone in {len(by_arena)} arenas, the fixed rules steering both robots, from 16 starts in both roles. Rating: seconds a chase; the difference of two ratings is how much longer the one stays free "
              f"from the other than the other from it, as nearly as single numbers can say that of all pairs at once (least squares), counted from {entry[BODY]['name']}; under it the range if the starts were drawn again (95%). As chaser and as evader: the two "
              "parts of it. Then the rating in each arena alone. Crossings: sides of platforms in all these arenas over which its driver is proven (doors.py)."]
    if waiting:
        lines += ["", "Not rated yet: " + ", ".join(f"{entry[n]['name']} (lacks {k:,} chases)" for n, k in waiting.items()) + "."]
    return lines


def towns_table(entered):
    """The league again in arenas without a flat way: what stairs, ledges and gates change."""
    if "towns" not in entered:
        return []
    by_arena, waiting = league(entered, "towns")
    head = ["", "### In towns on a hillside", ""]
    if not by_arena:
        return [*head, "*This league is being played.*"]
    (overall, _, parts), flat = standings(by_arena), list(standings(league(entered)[0])[0])
    name = {c["play"]: c["name"] for c in entered["cerebellums"].values()}
    lines = [*head, "| | cerebellum | rating | as chaser | as evader | falls, exits | on flat floors |", "|---" * 7 + "|"]
    for k, (n, (rating, low, high)) in enumerate(overall.items(), 1):
        own = [(key, g) for games in by_arena.values() for key, g in games.items() if n in key[:2]]
        lost = [sum(g["outcome"] == f"{'chaser' if key[0] == n else 'evader'} {what}" for key, g in own) for what in ("fell", "out")]
        lines.append(f"| {k} | **{name[n]}** | " + ("**0**<br><sub>the zero</sub>" if n == BODY else f"**{signed(rating, ' s')}**<br><sub>{signed(low)} to {signed(high)}</sub>")
                     + f" | {signed(parts[n][0])} | {signed(parts[n][1])} | {100 * lost[0] / len(own):.0f}%, {100 * lost[1] / len(own):.0f}% | {flat.index(n) + 1 if n in flat else '–'} |")
    lines += ["", f"{sum(len(g) for g in by_arena.values()):,} chases in {len(by_arena)} generated arenas that have no flat way ([stairs, ledges and gates](docs/ARENAS.md#arenas-whose-ground-goes-up-and-down)), under the same rules and counted as above; "
                  "the last column: the place in the league above. Half of the starts were drawn by a lottery whose round was named beforehand."]
    if waiting:
        lines += ["", "Not rated yet: " + ", ".join(f"{name[n]} (lacks {k:,} chases)" for n, k in waiting.items()) + "."]
    return lines


# ---- the whole page
def tables(entered):
    brains, waits, clock = entered["brains"], exams(entered, False), exams(entered, True)
    lines = ["## Brains", ""]
    lines += (exam_table(waits) + ["", "The exam: 32 chases against the fixed rules in World Chase Tag's 12 m arena, 16 starts in both roles, eight of them drawn by a public lottery after the entry was handed in, so that nobody could "
                                   "prepare for them. The world waits while a brain thinks. Margin: average time free less average chase time, which is how the brains are ordered; under it the range if the starts were drawn again (95%), how often chance "
                                   "alone makes as large a difference (p), and the margin from the drawn starts alone. *Italics*: programs. [How a chase is scored](docs/SCORING.md)."] if waits else ["*The exams of version 2 are being played.*"])
    lines += ["", "### On the thinking clock", ""]
    lines += (exam_table(clock, True) + ["", f"The same exam in a world that does not wait: an answer of n tokens, thinking included, counts from n / {clock[0]['clock']:,.0f} seconds after its question on, for both robots alike; a program that writes no "
                                         "tokens pays the processor time that it takes. [How the clock works](docs/SCORING.md#the-thinking-clock)."] if clock else ["*No brain has taken it in version 2 yet.*"])
    camera = exams(entered, False, "rgb")
    if camera:
        lines += ["", "### From the robot's own camera", "", *exam_table(camera), "", "The same exam for a brain that is given one picture every half second, from its robot's own camera, and nothing else: no positions and no map. The fixed rules know where both robots are "
                  "([the track](benchmark/README.md#the-onboard-rgb-camera-track))."]
    met = head_to_head(entered)
    lines += ["", "### Head to head", ""] + ([] if met else ["*No two brains have met in version 2 yet.*"])
    if met:
        lines += ["| the better one first | starts | free longer by | p | escaped, the first | escaped, the other | records |", "|---" * 7 + "|"]
        lines += [f"| **{brains[a]['name']}** against {brains[b]['name']}{', on the clock' if c else ''} | {n} | {signed(more, ' s')} | {chance(p)[2:].removeprefix('= ')} | {of(away[0], n)} | {of(away[1], n)} | [`{r}`]({r}) |" for r, c, a, b, n, more, p, away in met]
    lines += ["", "## Cerebellums", "", *league_table(entered), *towns_table(entered), "", "## What was entered", "", "| brain | source | settings |", "|---|---|---|"]
    taken = {e["brain"] for e in entered.get("exams", [])} | {n for *_, a, b, _, _, _, _ in met for n in (a, b)} | {RULES}
    lines += [f"| **{b['name']}** | {b['source']} | {b['settings']} |" for n, b in brains.items() if n in taken]
    lines += ["", "| cerebellum | what | source | licence of the weights |", "|---|---|---|---|"]
    lines += [f"| **{c['name']}** | {c['what']} | {c['source']} | {c['licence']} |" for c in entered["cerebellums"].values()]
    return lines


def short(entered, some=5):
    """For README.md: the first brains and the first cerebellums."""
    waits, (by_arena, _) = exams(entered, False), league(entered)
    lines = []
    if waits:
        lines += ["| | brain | margin | catches, on average after | stays free |", "|---|---|---|---|---|"]
        lines += [f"| {k} | {'*' + e['title'] + '*' if e['program'] else '**' + e['title'] + '**'} | {signed(e['profile']['margin'], ' s')} | {e['profile']['chase_time']:.1f} s | {e['profile']['free_time']:.1f} s |" for k, e in enumerate(waits[:some], 1)]
    if by_arena:
        overall, _, parts = standings(by_arena)
        name = {c["play"]: c["name"] for c in entered["cerebellums"].values()}
        lines += ["", "| | cerebellum | rating | as chaser | as evader |", "|---|---|---|---|---|"]
        lines += [f"| {k} | **{name[n]}** | {signed(r[0], ' s')} | {signed(parts[n][0])} | {signed(parts[n][1])} |" for k, (n, r) in enumerate(list(overall.items())[:some], 1)]
    return lines or ["*Version 2 of the game is new: its board is being played.*"]


def put(path, lines):
    text = path.read_text()
    if text.count(START) != 1 or text.count(END) != 1:
        raise SystemExit(f"{path.name}: the marks of the tables are not there once each")
    return text[: text.index(START) + len(START)] + "\n\n" + "\n".join(lines) + "\n\n" + text[text.index(END):]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--entry", metavar="FOLDER")
    args = parser.parse_args()
    entered = json.loads((ROOT / "leaderboard.json").read_text())
    if args.entry:
        folder = Path(args.entry).resolve()
        told = json.loads(next(iter(sorted(folder.glob("*.result.json")))).read_text())
        e = exam(folder, track=told["track"], clock=told.get("clock"))
        print(f"{e['brain']}: a whole exam, draw {e['draw'][:20]}..., margin {signed(e['profile']['margin'], ' s')} ({signed(e['low'])} to {signed(e['high'])}), {chance(e['p'])}; {e['turns'] - e['wrong']} of {e['turns']} answers valid"
              + (f"; {e['cuts']} games were cut and went on" if e["cuts"] else ""))
        return 0
    made = {ROOT / "LEADERBOARD.md": tables(entered), ROOT / "README.md": short(entered)}
    stale = [path.name for path, lines in made.items() if path.read_text() != put(path, lines)]
    if args.check:
        print(f"out of date: {', '.join(stale)}; run python benchmark/leaderboard.py" if stale else "up to date")
        return 1 if stale else 0
    for path, lines in made.items():
        path.write_text(put(path, lines))
    print(f"wrote {', '.join(stale) or 'nothing new'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
