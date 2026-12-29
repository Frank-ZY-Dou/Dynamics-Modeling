#!/usr/bin/env python3
"""The leaderboard of both layers: brains and cerebellums, counted from the records in this folder.

    python benchmark/leaderboard.py            write the tables into LEADERBOARD.md, and who beats whom into README.md too
    python benchmark/leaderboard.py --check    exit 1 if they are not what the records give

A brain is the high-level controller: what decides, every 0.5 s, where a robot goes (a language model, an agent, any
program).  A cerebellum is the low-level controller: the learned policy that moves the body there, with the crossings
its driver has proven.  Brains are compared under one cerebellum, cerebellums under one brain.  leaderboard.json lists
what is entered:

    arenas        name for `play.py --arena` -> {name, file, what, source, superseded}: the arena's file in arena/ (with
                  its walls), what it is in the world and where its measures come from; the first one is the arena of
                  every match and measurement that names no other, and a cerebellum's measurements in it lie in <data>/
                  itself.  superseded (optional, true): an arena kept only so that its records replay; it is listed last,
                  and the first arena that is not superseded is the one a new game is played in
    tracks        short name -> {name, status, what}: what a brain is given
    brains        short name -> {name, settings, source}; source: who makes the model or the program and how it is called
    cerebellums   short name -> {name, what, source, licence, weights, data, policy, spot_turns, play}; source: who
                  trained the policy, with what; licence: that of its weights; data: the folder with moves.json,
                  doors.json and the games of the reference brain (the fixed rules on both sides), 64 without walls and
                  64 with them; policy: the folder with policy.onnx and meta.json, or null for the policy that
                  humanoid/fetch_svm.py fetches; spot_turns: whether it turns on the spot; play: its name after @ in
                  `play.py --match BRAIN@CEREBELLUM`
    matches       [{title, records, cerebellum, track, what, played, arena}]: recorded matches between brains, both
                  robots under one cerebellum
    duels         [{title, records, what, played, arena}]: recorded matches between cerebellums, both robots under one
                  brain.  A cerebellum's measurements in another arena than the first lie in <data>/<arena>/
    reference     [{brain, records, cerebellum, track}]: a brain's reference match, `--match BRAIN,rules --seeds 8`
    pairs         [{records, cerebellum, track, arena, played}]: two brains against each other, `--match A,B --seeds 8`.  With the
                  matches and the reference matches of the same arena they fill the table of who beats whom
    human_scale   {records, people, brains}: the folder benchmark/human_scale.py wrote, what its stand-ins at a walker's and
                  a jogger's pace are called: {name in the records: words}, and the folder of the brains it measured by
                  search, all in one arena on one cerebellum
    marks         [{brain, name, records}]: programs that know nothing of the game, and their reference match.  They stand beside the
                  brains in italics, without a rank, to show what a score is worth
    clocked       [{brain, records, cerebellum, arena, clock, title, waits}]: a brain's exam in a game that does not wait for it (`--clock`,
                  docs/SCORING.md).  clock: tokens a second; title: what the table calls it, for a brain that is not in `brains`, such as one
                  of them with less thinking; waits: the records of its exam in a world that waits, for the same case.  They stand in a
                  table of their own and count for no other
    fresh_starts  {records, human_scale, exam}: the round robin of the cerebellums on starts that the board does not use, one line a game
                  as `scoring.py --save` writes them, by arena; their human scale on such starts; and [{brain, records}]: the exam of
                  the brains that have taken it from such starts too

Every chase is scored by the clock (scoring.py, docs/SCORING.md).  records/strict.json (strict.py) says of every recorded game what
World Chase Tag's own line would have made of it.  Every number in the tables is counted here from those files; none is
typed in.  Standard library only.
"""
import argparse
import json
import re
import statistics
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import analyse  # noqa: E402
import scoring  # noqa: E402

SHARED = "arena|policy|policies|training|media|examples|render|CONTRIBUTING\\.md|docs/(?:REFERENCES|ARENAS|USAGE|MATERIALS)\\.md"


def relinked(text):
    """The same text one folder further down: links to what version 1 shares with the present version lead out of version1/."""
    return re.sub(r"(\]\(|src=\"|href=\")((?:" + SHARED + r")(?![\w-]))", r"\1../\2", text)


START, END = "<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->", "<!-- end of tables -->"
PROVEN, FALLS = 0.90, 0.05                     # a crossing counts as proven as in humanoid/navigate.py
GAMES = {"no walls": "game_rules_vs_rules_plate_30s.json", "walls": "game_rules_vs_rules_plate_30s_wct_quad_walls.json"}
REFERENCE_SEEDS = range(8)


def of(k, n):
    return f"{k} of {n}" if n else "–"


def rows_of(games):
    """For every brain of a match, best first: its two abilities (scoring.py), its invalid answers, and how long its model took
    for one."""
    rows = []
    for n, abilities in scoring.profiles(games).items():
        mine = [(r, role) for key, r in games.items() for role, who in zip(("chaser", "evader"), key) if who == n]
        took = [t for t in ((r.get("trials") or {}).get(role, {}).get("median_seconds") for r, role in mine) if t]
        rows.append({"brain": n, **abilities, "invalid": sum(r["summary"]["invalid"][role] for r, role in mine),
                     "seconds": statistics.median(took) if took else None})
    return rows


def cards(entered):
    """The brains' cards, best first: what each scores in the reference match with global information, in the arena of the
    present version, the reference brain against itself included.  A brain that has not played it has none."""
    arenas = entered.get("arenas", {})
    head = next((k for k in arenas if not arenas[k].get("superseded")), None)
    made = []
    for entry in entered["reference"]:
        brain = entered["brains"][entry["brain"]]
        if entry["track"] != "global" or entry.get("arena") != head or "card" not in brain:
            continue
        row = next(r for r in rows_of(analyse.load([str(ROOT / entry["records"])])) if r["brain"] == entry["brain"])
        turns = 0
        for path in sorted((ROOT / entry["records"]).glob("g*.decisions.jsonl")):
            chaser, evader = path.name.split(".")[0].split("_", 1)[1].rsplit("_seed", 1)[0].split("_vs_")
            side = "chaser" if chaser == entry["brain"] else "evader"
            turns += sum(json.loads(line)["player"] == side for line in path.open())
        made.append({"name": entry["brain"], **brain["card"], "title": brain["name"], **scoring.card(row, row["seconds"], turns, row["invalid"]),
                     "facts": {**row, "turns": turns}, "records": entry["records"]})
    rules = entered["brains"]["rules"]
    folder = f"{next(iter(entered['cerebellums'].values()))['data']}/{head}"
    base = baseline(folder, REFERENCE_SEEDS, arenas[head]["file"].removesuffix("_walls")).get("walls") if head else None
    if base and "card" in rules:
        made.append({"name": "rules", "reference": True, **rules["card"], "title": rules["name"], **scoring.card(base[3], 0.0, 1), "facts": {**base[3], "seconds": None}, "records": folder})
    return sorted(made, key=lambda c: scoring.order(c["facts"]))


def cards_of_cerebellums(entered):
    """The cerebellums' cards, best first: the same exam with the layers exchanged.  The fixed rules steer both robots, and every
    cerebellum meets the reference cerebellum, the first one entered, which therefore has 50 by construction.  Beside chase and run stand
    the chases of these 16 in which it kept its feet, the share of all its games of that match in which it never stepped over the line
    (strict.py), and its score on the human scale, over all arenas."""
    arenas, bodies, made = entered.get("arenas", {}), list(entered["cerebellums"].values()), []
    head = next((k for k in arenas if not arenas[k].get("superseded")), None)
    duel = next((d for d in entered.get("duels", []) if d.get("arena") == head), None)
    if duel is None:
        return made
    games, first, me = scoring.load(ROOT / duel["records"]), bodies[0], lambda c: f"rules-on-{c['play']}"
    line = json.loads((ROOT / "records/strict.json").read_text())
    whole = entered.get("league", {}).get("whole")          # the controllers that came later met the reference cerebellum in the league
    later = [d["records"] for d in entered.get("duels", []) if d.get("arena") == head and d is not duel] + ([whole] if whole else [])
    held = {duel["records"]: games, **{f: scoring.load(ROOT / f) for f in later}}
    strict = {label: g for f in held for label, g in line[Path(f).name].items()}
    games = {k: g for some in held.values() for k, g in some.items()}
    scale = {e["cerebellum"]: e["both"]["human"] for e in json.loads((ROOT / entered["human_scale"]["records"] / "human_scale.json").read_text())["entrants"] if e["brain"] == "rules"}
    for c in bodies:
        if c is first:
            records = f"{c['data']}/{head}"
            facts = baseline(records, REFERENCE_SEEDS, arenas[head]["file"].removesuffix("_walls"))["walls"][3]
        else:
            records = next(f for f, some in held.items() if any(set(k[:2]) == {me(c), me(first)} for k in some))
            facts = scoring.profile([g for k, g in games.items() if k[:2] == (me(c), me(first))], [g for k, g in games.items() if k[:2] == (me(first), me(c))])
        if "card" not in c or not facts["chases"] or c["play"] not in scale:
            continue
        mine = [strict[r["label"]]["out"][role] is None for k, r in games.items() for role, who in zip(("chaser", "evader"), k) if who == me(c)]
        score = {k: v for k, v in scoring.card(facts).items() if k in ("overall", "chase", "run", "footing")}
        made.append({"name": c["play"], "reference": c is first, **c["card"], **score, "line": round(100 * sum(mine) / len(mine)), "human": max(0, round(scale[c["play"]])),
                     "small": [["footing", "On its feet"], ["line", "Inside the line"], ["human", "Human scale"]], "mark": "the reference cerebellum, whom all meet",
                     "facts": {**facts, "inside": sum(mine), "games": len(mine), "human": scale[c["play"]]}, "records": records})
    return sorted(made, key=lambda c: scoring.order(c["facts"]))


def picture(made, file):
    said = "; ".join(f"{c['title'].split(' (')[0]} {c['overall']}" for c in made)
    return f'<p align="center"><img src="media/{file}" width="880" alt="{said}"></p>'


MEETS = 3                                                  # opponents that an entrant must have met before it is rated
ZERO = "rules"                                             # who stands at 0


def head_to_head(entered):
    """Everyone against everyone: the brains with global information in the arena of the present version, both robots under the first
    cerebellum.  The games are those of the matches, the reference matches and the pairs entered there.  A pair that has met only in a
    superseded arena, under the same cerebellum, is taken from there and marked `old`.  Who has met fewer than MEETS others is not rated yet: a
    rating from one pair would say how well a brain knows that one opponent, and an entrant may have been trained against it.

    -> (names, the rated ones first, best first; {(a, b): {more, p, starts, gaps, evasions, chase, old, records}}, every pair from both sides;
        {name: rating} of the rated ones).
    chase: what a did as chaser of b, {time: how long b stayed free on average, caught, chases}"""
    arenas, body = entered.get("arenas", {}), next(iter(entered["cerebellums"]))
    first, cells, margins = next(iter(arenas), None), {}, {}
    entries = [e for e in entered["matches"] + entered.get("pairs", []) + entered["reference"] if e["track"] == "global" and e["cerebellum"] == body]
    for old in (False, True):
        for entry in entries:
            if bool(arenas.get(entry.get("arena", first), {}).get("superseded")) != old:
                continue
            games = analyse.load([str(ROOT / entry["records"])])
            for a, b in combinations(sorted({n for key in games for n in key[:2]}), 2):
                pair = {k: r for k, r in games.items() if {a, b} == set(k[:2])}
                if not pair or (old and (a, b) in cells):
                    continue
                if (a, b) in cells:
                    raise SystemExit(f"{a} and {b} are entered twice: {cells[a, b]['records']} and {entry['records']}")
                starts, more, p = scoring.longer(pair, a, b)
                away = {n: sum(not scoring.caught(r) for k, r in pair.items() if k[1] == n) for n in (a, b)}
                fact = {"starts": starts, "p": p, "old": old, "records": entry["records"]}
                chase = {}
                for c, e in ((a, b), (b, a)):
                    mine = [r for k, r in pair.items() if k[:2] == (c, e)]
                    chase[c] = {"time": scoring.mean(map(scoring.free, mine)), "caught": sum(map(scoring.caught, mine)), "chases": len(mine)}
                gaps = scoring.by_start(pair, a, b)
                cells[a, b] = {"more": more, "gaps": gaps, "evasions": (away[a], away[b]), "chase": chase[a], **fact}
                cells[b, a] = {"more": -more, "gaps": {s: -g for s, g in gaps.items()}, "evasions": (away[b], away[a]), "chase": chase[b], **fact}
                margins[a, b] = more
    met = {n: [b for a, b in cells if a == n] for n in {a for a, _ in cells}}
    rated = {n for n in met if len(met[n]) >= min(MEETS, len(met) - 1)}
    rating = scoring.ratings({pair: more for pair, more in margins.items() if rated.issuperset(pair)}, ZERO)
    waiting = sorted(set(met) - rated, key=lambda n: -scoring.mean(cells[n, b]["more"] for b in met[n]))
    return list(rating) + waiting, cells, rating


def league(entered):
    """Cerebellum against cerebellum in World Chase Tag's own arenas, the fixed rules steering both robots: records/cerebellum_league.json, one line a game.

    Only those that have met all the others in every arena.  -> (names, best first; {(a, b): {more, p, gaps, time, chases}}, every pair from both sides, over all arenas at once;
    {name: rating}, counted from the reference cerebellum, the first one entered; {name: (low, high, share of the draws in which it leads)}; {name: (chase, run)}; {arena: {name: margin}}; those who wait)"""
    told, play = json.loads((ROOT / entered["league"]["records"]).read_text()), {c["play"]: n for n, c in entered["cerebellums"].items()}
    games = {(play[c], play[e], (arena, seed)): {"summary": {"outcome": how, "seconds": t}} for arena, some in told.items() for c, e, seed, how, t in some}
    count = {n: sum(n in k[:2] for k in games) for n in play.values()}
    names = [n for n in play.values() if count[n] == max(count.values())]
    games = {k: g for k, g in games.items() if k[0] in names and k[1] in names}
    zero, cells = next(iter(entered["cerebellums"])), {}
    for a, b in combinations(names, 2):
        _, more, p = scoring.longer(games, a, b)
        gaps = scoring.by_start(games, a, b)
        for x, y, sign in ((a, b, 1), (b, a, -1)):
            mine = [g for k, g in games.items() if k[:2] == (x, y)]
            cells[x, y] = {"more": sign * more, "p": p, "gaps": {s: sign * g for s, g in gaps.items()}, "time": scoring.mean(map(scoring.free, mine)), "chases": len(mine)}
    half = {q: c for q, c in cells.items() if names.index(q[0]) < names.index(q[1])}
    rating = scoring.ratings({q: c["more"] for q, c in half.items()}, zero)
    parts = scoring.abilities({q: c["time"] for q, c in cells.items()}, zero)[1]
    where = {arena: {n: q["margin"] for n, q in scoring.profiles({k: g for k, g in games.items() if k[2][0] == arena}).items()} for arena in told}
    return list(rating), cells, rating, scoring.spread({q: c["gaps"] for q, c in half.items()}, zero=zero, group=lambda s: s[0]), parts, where, [n for n in play.values() if n not in names]


def league_lines(entered):
    """The league as tables: who beats whom, and where."""
    names, cells, rating, firm, parts, where, waiting = league(entered)
    bodies, arenas, zero = entered["cerebellums"], entered["arenas"], next(iter(entered["cerebellums"]))
    title, code = lambda n: bodies[n]["card"]["title"], lambda n: bodies[n]["card"]["code"]
    lines = ["### Who beats whom: cerebellum against cerebellum", "",
             f"The fixed rules steer both robots and each runs under its own cerebellum, so only the bodies differ. Every pair meets from the board's 8 starts in {len(where)} arenas of World Chase Tag, both ways, "
             f"{2 * next(iter(cells.values()))['chases']} chases a pair.", "",
             "| | cerebellum | " + " | ".join(code(n) for n in names) + " | rating | as chaser | as evader |", "|---|---|" + ":---:|" * len(names) + "---|---|---|"]
    for a in names:
        row = []
        for b in names:
            c = cells.get((a, b))
            row.append("" if c is None else "⬜ 0.0" if abs(c["more"]) < 0.05 else f"{'🟩' if c['more'] > 0 else '🟥'} " + (f"**{signed(c['more'])}**" if c["p"] <= 0.05 else signed(c["more"])))
        lines.append(f"| {code(a)} | **{title(a)}** | " + " | ".join(row) + (" | 0 | 0 | 0 |" if a == zero else f" | **{signed(rating[a])} s**<br><sub>{signed(firm[a][0])} to {signed(firm[a][1])}</sub> | {signed(parts[a][0])} s | {signed(parts[a][1])} s |"))
    lead = sorted(names, key=lambda n: -firm[n][2])[:2]
    lines += ["", f"Row against column: how many seconds longer the row stayed free than it let the other. 🟩 the row won, 🟥 it lost; **bold**: p ≤ 0.05. Rating: seconds stronger than {title(zero)}, from all pairs at once "
              f"([Scoring](docs/SCORING.md#everyone-against-everyone)); under it the middle 95 % of what it would be if the {len(next(iter(cells.values()))['gaps'])} starts were drawn again, within each arena. Of such draws " + ", ".join(f"{title(n)} leads {100 * firm[n][2]:.0f} %" for n in lead) + "."]
    if waiting:
        lines += ["", f"Not in the table yet, because it has not met everyone everywhere: {', '.join(title(n) for n in waiting)}."]
    lines += ["", "By arena, how many seconds longer each stays free than it lets the others, on average over the others:", "",
              "| cerebellum | " + " | ".join(arenas[a]["name"] for a in where) + " |", "|---|" + "---|" * len(where)]
    for n in names:
        lines.append(f"| **{title(n)}** | " + " | ".join(("**%s s**" if round(where[a][n], 1) == round(max(where[a].values()), 1) else "%s s") % signed(where[a][n]) for a in where) + " |")
    e = entered["league"]
    return lines + ["", f"Played {e['played']}. Records: [`{e['records']}`]({e['records']}), one line a game, each of which can be played again; the games of the {arenas[next(iter(where))]['name']} whole, state by state: "
                    f"[`{e['whole']}`]({e['whole']}) and [`records/cerebellums_fixed_rules_quad12`](records/cerebellums_fixed_rules_quad12).", ""]


GRID = "<!-- who beats whom: written by benchmark/leaderboard.py; do not edit by hand -->", "<!-- end of who beats whom -->"


def signed(v):
    return f"{'+' if round(v, 1) >= 0 else '−'}{abs(v):.1f}"


def firmness(cells, rating):
    """scoring.spread() of the table of head_to_head(), for those that are rated."""
    return scoring.spread({pair: c["gaps"] for pair, c in cells.items() if pair[0] < pair[1] and rating.keys() >= set(pair)}, zero=ZERO)


def grid(entered):
    """Lines: who beats whom, the N x N table of head_to_head(), best first, and how to read it."""
    names, cells, rating = head_to_head(entered)
    firm = firmness(cells, rating)
    brains, arenas = entered["brains"], entered.get("arenas", {})
    plain, code = lambda n: brains[n]["name"].split(" (the ")[0], lambda n: brains[n].get("card", {}).get("code", n)
    head, first = next((k for k in arenas if not arenas[k].get("superseded")), None), next(iter(entered["cerebellums"].values()))
    lines = ["| | brain | " + " | ".join(code(n) for n in names) + " | won | rating |", "|---|---|" + ":---:|" * len(names) + "---|---|"]
    for a in names:
        row, met = [], [b for b in names if (a, b) in cells]
        for b in names:
            c = cells.get((a, b))
            if c is None:
                row.append("" if a == b else "·")
                continue
            text = f"**{signed(c['more'])}**" if c["p"] <= 0.05 else signed(c["more"])
            row.append(f"{'🟩' if c['more'] > 0 else '🟥' if c['more'] < 0 else '⬜'} {text}{'†' if c['old'] else ''}")
        lines.append(f"| {code(a)} | **{plain(a)}** | " + " | ".join(row) + f" | {sum(cells[a, b]['more'] > 0 for b in met)} of {len(met)} | " + (f"**{signed(rating[a])} s**<br><sub>{signed(firm[a][0])} to {signed(firm[a][1])}</sub> |" if a in rating and a != ZERO else "0 |" if a in rating else "not yet |"))
    pairs, every = len(cells) // 2, len(names) * (len(names) - 1) // 2
    marks = ["🟩 the row won, 🟥 it lost", "**bold**: p ≤ 0.05, which chance alone gives one pair in twenty"]
    marks += ["·: not played yet"] if pairs < every else []
    marks += [f"†: played in version 3 of the arena"] if any(c["old"] for c in cells.values()) else []
    marks += [f"not yet: rated once it has met {MEETS} others"] if len(rating) < len(names) else []
    return lines + ["", f"Row against column: how many seconds longer the brain of the row stayed free than it let the other, on average over 8 starts with the roles exchanged, 16 chases a pair. "
                    f"{'; '.join(marks)}. Both robots run on {first.get('card', {}).get('title', first['name'])}, in the arena {arenas[head]['name']}, so only the decisions differ. "
                    f"Rating: how many seconds stronger a brain is than the fixed rules, from all pairs at once ([Scoring](docs/SCORING.md#everyone-against-everyone)); under it the middle 95 % of what it would be if the 8 starts were drawn again. "
                    + "Of such draws " + ", ".join(f"{plain(n)} leads {100 * firm[n][2]:.0f} %" for n in sorted(rating, key=lambda n: -firm[n][2])[:3]) + f". {pairs} of {every} pairs played."]


def by_role(entered):
    """Chasing and evading, each for itself, from the games of head_to_head().

    -> (cells of head_to_head(); level, the average time of a chase; {"chase": {name: seconds}, "run": {name: seconds}}, best first, of the rated ones;
        the names of those that are not rated yet)"""
    names, cells, rating = head_to_head(entered)
    level, parts = scoring.abilities({pair: c["chase"]["time"] for pair, c in cells.items() if rating.keys() >= set(pair)}, ZERO)
    if any(abs(sum(parts[n]) - rating[n]) > 1e-6 for n in rating):
        raise SystemExit("chase and run do not add up to the rating")
    return cells, level, {role: dict(sorted(((n, parts[n][i]) for n in rating), key=lambda x: -round(x[1], 6))) for i, role in enumerate(("chase", "run"))}, names[len(rating):]


CLEAR = 1.0                                                # seconds from the average chase on which a cell of these tables is coloured


def roles(entered):
    """Lines: the two N x N tables of by_role(), a cell of the one being that of the other seen from the other side."""
    cells, level, parts, waiting = by_role(entered)
    brains = entered["brains"]
    plain, code = lambda n: brains[n]["name"].split(" (the ")[0], lambda n: brains[n].get("card", {}).get("code", n)
    lines = ["### Chasing and evading, apart", "",
             f"The same chases in two tables, one for each role, {next(iter(cells.values()))['chase']['chases']} chases a cell. A chase without a tag counts with its 30 s. 🟩 better for the row than the average chase, {level:.1f} s, by more than "
             f"{CLEAR:g} s, 🟥 worse by more than that, ⬜ in between. The last column is the part of the [rating](docs/SCORING.md#everyone-against-everyone) that comes from this role, counted from the fixed rules too: the two add up to it. "
             "Unlike the averages beside it, which are over whomever a brain has met, it allows for how strong they were.", ""]
    for role, what, total, mean_of in (("chase", "**Chasing.** How many seconds the brain of the row takes to catch that of the column, on average. Less is better.", "caught", "average chase time"),
                                       ("run", "**Evading.** How many seconds the brain of the row stays free from that of the column, on average. More is better.", "escaped", "average time free")):
        names = list(parts[role]) + waiting
        lines += [what, "", "| | brain | " + " | ".join(code(n) for n in names) + f" | {total} | {mean_of} | {role} |", "|---|---|" + ":---:|" * len(names) + "---|---|---|"]
        for a in names:
            row, mine = [], []
            for b in names:
                c = cells.get((a, b) if role == "chase" else (b, a))
                if c is None:
                    row.append("" if a == b else "·")
                    continue
                mine.append(c["chase"])
                good = (level - c["chase"]["time"]) * (1 if role == "chase" else -1)
                row.append(f"{'🟩' if good > CLEAR else '🟥' if good < -CLEAR else '⬜'} {c['chase']['time']:.1f}")
            chases, caught = sum(c["chases"] for c in mine), sum(c["caught"] for c in mine)
            lines.append(f"| {code(a)} | **{plain(a)}** | " + " | ".join(row) + f" | {caught if role == 'chase' else chases - caught} of {chases} | {scoring.mean(c['time'] for c in mine):.1f} s | " + (f"**{signed(parts[role][a])} s** |" if a in parts[role] else "not yet |"))
        lines.append("")
    return lines


def best_of_roles(entered, some=3):
    """A line for the front page: who is best in each role, and where the two tables stand."""
    _, _, parts, _ = by_role(entered)
    def said(role):
        ahead = [f"{entered['brains'][n]['name'].split(' (')[0]} ({signed(v)} s)" for n, v in parts[role].items() if n != ZERO and round(v, 1) > 0]
        return ", ".join(ahead[:some]) + (f" and {len(ahead) - some} more" if len(ahead) > some else "") if ahead else "nobody yet"
    return f"Ahead of the fixed rules at chasing: {said('chase')}. At evading: {said('run')}. [Each role in its own table](LEADERBOARD.md#chasing-and-evading-apart)."


def pair_by_pair(entered):
    """Lines: every pair of the N x N table with its numbers and its records, the winner first."""
    names, cells, _ = head_to_head(entered)
    label = lambda n: entered["brains"][n]["name"].split(" (the ")[0]
    lines = ["| pair, the winner first | free longer by | p | escaped, the first | escaped, the other | records |", "|---|---|---|---|---|---|"]
    for a, b in combinations(names, 2):
        if (a, b) in cells:
            a, b = (a, b) if cells[a, b]["more"] >= 0 else (b, a)
            c = cells[a, b]
            lines.append(f"| **{label(a)}** against {label(b)}{'†' if c['old'] else ''} | {signed(c['more'])} s | {c['p']:.2f} | {of(c['evasions'][0], c['starts'])} | {of(c['evasions'][1], c['starts'])} | [`{c['records']}`]({c['records']}) |")
    return lines


def duel_rows(games):
    """The same for every competitor of a match between low-level controllers."""
    rows = []
    for n, abilities in scoring.profiles(games).items():
        one, role = next((r, role) for key, r in games.items() for role, who in zip(("chaser", "evader"), key) if who == n)
        rows.append({"entry": n, "under": one["cerebellum"][role]["name"], "brain": one["brain"][role], **abilities})
    return rows


FOUR = "caught, as chaser | average chase time | escaped, as evader | average time free"


def four(p):
    """The cells of FOUR."""
    rate = lambda k, n: f"{of(k, n)} ({100 * k / n:.0f} %)" if n else "–"
    clock = lambda t: "–" if t is None else f"{t:.1f} s"
    return f"{rate(p['caught'], p['chases'])} | {clock(p['chase_time'])} | {rate(p['escaped'], p['runs'])} | {clock(p['free_time'])}"


def as_matches(games, label):
    """Lines: every pair as an official match of 16 chases, and whether the difference is more than chance."""
    lines = ["Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):", "", "| match | evasions | time free | winner | free longer by | p |", "|---|---|---|---|---|---|"]
    for a, b, points, clock, winner in scoring.matches(games):
        if winner == b:
            a, b, points, clock = b, a, points[::-1], clock[::-1]
        _, more, p = scoring.longer(games, a, b)
        lines.append(f"| {label(a)} against {label(b)} | {points[0]} : {points[1]} | {clock[0]:.0f} s : {clock[1]:.0f} s | {label(winner) if winner else 'nobody'} | {more:+.1f} s | {p:.2f} |")
    return lines


def met(entered, track):
    """The matches of a track in groups, [(match, games)]: two matches belong together when a brain has played in both, so
    that all brains of a group have met, if only through others."""
    groups = []                                              # (the brains of a group, its matches)
    for m in entered["matches"]:
        if m["track"] == track:
            games = analyse.load([str(ROOT / m["records"])])
            names = {n for key in games for n in key[:2]}
            joined = [g for g in groups if g[0] & names]
            groups = [g for g in groups if not g[0] & names] + [(names.union(*(g[0] for g in joined)), [x for g in joined for x in g[1]] + [(m, games)])]
    return [held for _, held in groups]


def across(entered, track):
    """Lines of the tables of every brain's wins under each cerebellum, from the matches of one track: a table for every group
    of brains that have met.  A group that has played under one cerebellum only has none: its match says it all."""
    lines = []
    for held in met(entered, track):
        if len({m["cerebellum"] for m, _ in held}) > 1:
            lines += across_one(entered, held)
    return lines


def across_one(entered, held):
    matches = [m for m, _ in held]
    brains, cerebellums, made = entered["brains"], entered["cerebellums"], {}
    for m, games in held:
        for r in rows_of(games):
            made.setdefault(r["brain"], {})[m["title"]] = r
    together = {(c, e, (m["title"], k)): r for m, games in held for (c, e, k), r in games.items()}
    lines = ["### Brains across cerebellums", "",
             "Every brain's margin under each cerebellum, and its two abilities over all of them. A brain whose rank holds "
             "from one column to the next owes it to its decisions, not to one body.", "",
             "| brain (high-level controller) | " + " | ".join(f"under {cerebellums[m['cerebellum']]['name']} ({m['title']})" for m in matches)
             + f" | all | {FOUR} |", "|---|" + "---|" * (len(matches) + 5)]
    for r in rows_of(together):
        cells = [f"{made[r['brain']][m['title']]['margin']:+.1f} s" if m["title"] in made[r["brain"]] else "–" for m in matches]
        lines.append(f"| **{brains.get(r['brain'], {}).get('name', r['brain'])}** | " + " | ".join(cells) + f" | **{r['margin']:+.1f} s** | {four(r)} |")
    return lines + [""]


def games_of(stem=None):
    """The files of a cerebellum's games under the reference brain, without and with walls: GAMES in the first arena;
    in another one, whose file is `stem`_walls.xml, both carry the arena's name."""
    if stem is None:
        return GAMES
    return {"no walls": f"game_rules_vs_rules_plate_30s_{stem}.json", "walls": f"game_rules_vs_rules_plate_30s_{stem}_walls.json"}


def baseline(folder, seeds=None, stem=None):
    """arena -> (games, tags, falls, abilities) of the reference brain on both sides."""
    out = {}
    for arena, name in games_of(stem).items():
        path = ROOT / folder / name
        if not path.exists():
            continue
        games = [g for g in json.loads(path.read_text()) if "error" not in g and (seeds is None or g["seed"] in seeds)]
        out[arena] = (len(games), sum(g["outcome"] == "tag" for g in games), sum(g["outcome"].endswith("fell") for g in games), scoring.profile(games, games))
    return out


def crossings(folder):
    path = ROOT / folder / "doors.json"
    if not path.exists():
        return "–"
    doors = json.loads(path.read_text())["doors"]
    good = sum(d["over"] >= PROVEN * d["trials"] and d["fell"] <= FALLS * d["trials"] for d in doors)
    return of(good, len(doors))


def human_scale(entered, arenas):
    """The entrants measured by people (benchmark/human_scale.py), and people on the same scale."""
    folder, people = entered["human_scale"]["records"], entered["human_scale"]["people"]
    made = json.loads((ROOT / folder / "human_scale.json").read_text())
    names = {c["play"]: c["name"] for c in entered["cerebellums"].values()}
    robots = [e for e in made["entrants"] if e["cerebellum"] in names]
    marks = [e for e in made["entrants"] if e["cerebellum"] in people]
    paces, top = robots[0]["paces"], made["athlete_pace"]
    where = [key for key in arenas if key in robots[0]["arenas"]]
    part = lambda e, key: f"{e[key]['human']:.1f} % ({e[key]['interval'][0]:.1f} to {e[key]['interval'][1]:.1f})"
    who = lambda e: f"**{names[e['cerebellum']]}** | {entered['brains'].get(e['brain'], {}).get('name', e['brain'])}"
    lines = ["## The human scale", "",
             "How good is a robot at tag, measured by people? A win rate between robots says who is better, not how good: two slow players "
             "share their wins as two fast ones do. So every entrant, a cerebellum under a brain, meets the same field of opponents in both "
             "roles: a stand-in for an athlete in slow motion ([`humanoid/person.py`](humanoid/person.py)), at "
             f"{len(paces)} speeds from standing still to full pace. At full pace it runs {top:g} m/s, an excellent time round obstacles, and "
             f"crosses the structures at half of that; it never falls. {len(where)} arenas, 8 starts: {robots[0]['games']:,} games an entrant.", "",
             "**0 %** is a stand-in that never moves, **100 %** the stand-in at full pace playing the same field; below 0 % an entrant does worse than "
             "somebody who stands still. The score is the mean of the two roles. In brackets 95 % intervals over the starting positions. The last two columns are the scale's raw material: the mean speed of the "
             "fastest athlete the entrant still beats.", "",
             "| rank | cerebellum (low-level controller) | brain | human scale | as chaser | as evader | own falls | catches an athlete at | escapes an athlete at |",
             "|---|---|---|---|---|---|---|---|---|"]
    for rank, e in enumerate(robots, 1):
        lines.append(f"| {rank} | {who(e)} | **{part(e, 'both')}** | {part(e, 'chaser')} | {part(e, 'evader')} | {sum(e['falls'].values())} of {e['games']:,} | "
                     f"{e['chaser']['beaten_pace']:.2f} m/s | {e['evader']['beaten_pace']:.2f} m/s |")
    for e in marks:
        lines.append(f"| – | *{people[e['cerebellum']]}* | the stand-in's | {part(e, 'both')} | {part(e, 'chaser')} | {part(e, 'evader')} | 0 of {e['games']:,} | "
                     f"{e['chaser']['beaten_pace']:.2f} m/s | {e['evader']['beaten_pace']:.2f} m/s |")
    lines += ["", "The same games in the four numbers World Chase Tag gives for an athlete. Everybody here has met the same opponents, so the "
              "numbers of a robot and of a person can be laid side by side; a chase without a tag counts with its 30 s:", "",
              f"| who | {FOUR} |", "|---|---|---|---|---|"]
    for e in robots + marks:
        rows = [g for key in where for g in json.loads((ROOT / folder / key / f"{e['brain']}_on_{e['cerebellum']}.json").read_text())["games"]]
        name = f"**{names[e['cerebellum']]}**" if e in robots else f"*{people[e['cerebellum']]}*"
        lines.append(f"| {name} | {four(scoring.profile([g for g in rows if g['role'] == 'chaser'], [g for g in rows if g['role'] == 'evader']))} |")
    lines += ["", "Arena by arena, both roles together:", "",
              "| cerebellum (low-level controller) | " + " | ".join(arenas[key]["name"] for key in where) + " |", "|---|" + "---|" * len(where)]
    for e in robots + marks:
        name = f"**{names[e['cerebellum']]}**" if e in robots else f"*{people[e['cerebellum']]}*"
        lines.append(f"| {name} | " + " | ".join(f"{e['by_arena'][key]['both']:.0f} %" for key in where) + " |")
    lines += ["", f"Method and limits: [`benchmark/README.md`](benchmark/README.md#the-human-scale). Records: [`{folder}`]({folder}).", ""]
    return lines + (human_scale_brains(entered, arenas, part) if entered["human_scale"].get("brains") else [])


def human_scale_brains(entered, arenas, part):
    """The brains on the human scale, all by the same search on one cerebellum, and the fixed rules among them."""
    folder = entered["human_scale"]["brains"]
    made = json.loads((ROOT / folder / "human_scale.json").read_text())
    brains = [e for e in made["entrants"] if e["brain"] in entered["brains"]]
    (under,), (arena,) = {e["cerebellum"] for e in brains}, {a for e in brains for a in e["arenas"]}
    tables = {e["brain"]: json.loads((ROOT / folder / arena / f"{e['brain']}_on_{under}.json").read_text()) for e in brains}
    (starts,), games = {len({g["seed"] for g in t["games"]}) for t in tables.values()}, brains[0]["games"]
    body = next(c["name"] for c in entered["cerebellums"].values() if c["play"] == under)
    beyond = [e for e in brains if "over_rules" in e and not e["over_rules"]["interval"][0] <= 0 <= e["over_rules"]["interval"][1]]
    lines = ["### Brains on the human scale", "",
             f"What does a language model add to the same robot? Every brain here steers {body} in the arena {arenas[arena]['name']}. A model answers up to "
             "60 times a game, so all of them, the fixed rules too, were measured by search (`human_scale.py --search`): "
             f"{starts} starting positions, {games} games a brain. A search finds about a point less than the full field: compare these scores with one another, not with those above.", "",
             "| brain (high-level controller) | human scale | as chaser | as evader | points over the fixed rules | own falls | invalid answers |", "|---|---|---|---|---|---|---|"]
    for e in brains:
        over = f"{e['over_rules']['points']:+.1f} ({e['over_rules']['interval'][0]:+.1f} to {e['over_rules']['interval'][1]:+.1f})" if "over_rules" in e else "–"
        lines.append(f"| **{entered['brains'][e['brain']]['name']}** | **{part(e, 'both')}** | {part(e, 'chaser')} | {part(e, 'evader')} | {over} | {sum(e['falls'].values())} | "
                     f"{sum(g['invalid'] for g in tables[e['brain']]['games'])} |")
    for m in entered.get("marks", []):
        for e in (e for e in made["entrants"] if e["brain"] == m["brain"]):
            over = f"{e['over_rules']['points']:+.1f} ({e['over_rules']['interval'][0]:+.1f} to {e['over_rules']['interval'][1]:+.1f})"
            lines.append(f"| *{m['name']}, knows nothing of the game* | {part(e, 'both')} | {part(e, 'chaser')} | {part(e, 'evader')} | {over} | {sum(e['falls'].values())} | – |")
    found = ("No interval of a lead over the fixed rules leaves out zero." if not beyond else
             "The interval of the lead leaves out zero only for " + ", ".join(f"{entered['brains'][e['brain']]['name']} ({'ahead of' if e['over_rules']['points'] > 0 else 'behind'} the fixed rules)" for e in beyond) + ".")
    return lines + ["", f"{found} {starts} starting positions are few, and the intervals are rough: the exact test that decides matches could not call any of these leads more than chance. Records, with every answer: [`{folder}`]({folder}).", ""]


def tables(entered):
    brains, cerebellums, lines = entered["brains"], entered["cerebellums"], []
    label = lambda n: brains.get(n, {}).get("name", n)
    settings = lambda n: brains.get(n, {}).get("settings", "")
    tracks, arenas = entered["tracks"], entered.get("arenas", {})
    first = next(iter(arenas), None)                         # the arena of everything that names no other
    shown = [k for k in arenas if not arenas[k].get("superseded")] + [k for k in arenas if arenas[k].get("superseded")]
    head = shown[0] if shown else None                       # the arena of a new game: the first that is not superseded
    order = {key: i for i, key in enumerate(shown)}          # matches are listed arena by arena, in the arenas' order
    by_arena = lambda entries: sorted(entries, key=lambda e: order.get(e.get("arena", first), len(order)))
    place = lambda entry: arenas[entry.get("arena", first)]["name"] if arenas else "the World Chase Tag arena"
    # a cerebellum's measurements in an arena: (folder, the arena's file without _walls; None for the first arena's names)
    held = lambda c, key: (c["data"], None) if key in (first, None) else (f"{c['data']}/{key}", arenas[key]["file"].removesuffix("_walls"))
    lines += ["## Who beats whom", "", *grid(entered), "", *roles(entered), "### Pair by pair", "", *pair_by_pair(entered), "",
              "## How a chase is scored", "",
              "By the clock: how long the evader stayed free. The chaser wants it short, the evader long. A chase without a tag counts with its "
              "30 s. A fall ends the chase: an evader that falls is caught there, a chaser that falls tags no one. So every "
              "entrant has two abilities, as [World Chase Tag's athletes](https://www.worldchasetag.com/chasers) have: how often and how fast it catches, "
              "how often it escapes and how long it stays free. The two make the margin that orders a match: average time free less average chase time, "
              "how much longer an entrant stays free than it lets the others. The whole method, where it is looser than World Chase Tag, and what it cannot say yet: "
              "[`docs/SCORING.md`](docs/SCORING.md).", ""]
    if entered.get("human_scale"):
        lines += human_scale(entered, arenas)
    if arenas:
        lines += ["## Arenas", "",
                  "Every arena is a real one, today's or a past event's: its measures are those of the real one as closely as its "
                  "source gives them, and the source is named. "
                  "Games are played in each with walls 1 m beyond its lines, which keep the robots in.", "",
                  "| arena | `--arena` | what it is in the world | where its measures come from |", "|---|---|---|---|"]
        lines += [f"| **{arenas[key]['name']}** | `{key}` | {arenas[key]['what']} | {arenas[key]['source']} |" for key in shown]
        lines.append("")
    lines += ["## Tracks", "", "A track is what a brain is given. Entries of different tracks are not compared.", "",
              "| track | what the brain is given | status |", "|---|---|---|"]
    lines += [f"| **{t['name']}** | {t['what']} | {t['status']} |" for t in tracks.values()]
    lines += ["", "## Entries and their sources", "",
              "Where every brain and every cerebellum on this page comes from.", "",
              "| brain (high-level controller) | source | settings |", "|---|---|---|"]
    lines += [f"| **{b['name']}** | {b['source']} | {b['settings']} |" for b in brains.values()]
    lines += ["", "| cerebellum (low-level controller) | name after `@` | source | weights | licence of the weights |", "|---|---|---|---|---|"]
    lines += [f"| **{c['name']}** | `{c['play']}` | {c['source']} | {c['weights']} | {c['licence']} |" for c in cerebellums.values()]
    lines += ["", "## Brains", "",
              "The high-level controllers. In a match between brains both robots run under one cerebellum, so that a difference "
              "is a difference in the decisions. Ranks hold within a match: the numbers depend on who played. Seconds an answer: the "
              "median time a model took; the simulation waits, so it does not count.", ""]
    lines += across(entered, "global")
    for match in by_arena(entered["matches"]):
        games = analyse.load([str(ROOT / match["records"])])
        lines += [f"### {match['title']}: track {tracks[match['track']]['name']}, cerebellum {cerebellums[match['cerebellum']]['name']}"
                  + (f", arena {place(match)}" if len(arenas) > 1 else ""), "",
                  f"{match['what'].capitalize()}; played {match['played']}; {len(games)} games. "
                  f"Records: [`{match['records']}`]({match['records']}).", "",
                  f"| rank | brain (high-level controller) | settings | margin | {FOUR} | evasion difference | own falls | invalid answers | seconds an answer |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rank, r in enumerate(rows_of(games), 1):
            lines.append(f"| {rank} | **{label(r['brain'])}** | {settings(r['brain'])} | **{r['margin']:+.1f} s** | {four(r)} | {r['difference']:+d} | {r['own_falls']} | {r['invalid']} | "
                         f"{'–' if r['seconds'] is None else format(r['seconds'], '.1f')} |")
        lines += ["", *as_matches(games, label), ""]
    for key, track in tracks.items():                        # the reference match of every track that has entries
        entries = [e for e in entered["reference"] if e.get("track", "global") == key]
        if key != "global" and not entries:
            continue
        flag = "" if key == "global" else f" --track {key}"
        known = "" if key == "global" else " The opponent knows where both robots are, as in the other track; the brain does not."
        lines += [f"### Reference match against the fixed rules: track {track['name']}", "",
                  "Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, "
                  f"30 s (`--match BRAIN,rules --seeds 8{flag}`, 16 games). The same opponent and the same seeds for everyone.{known}", "",
                  f"| brain (high-level controller) | cerebellum (low-level controller) | settings | {FOUR} | own falls | records |",
                  "|---|---|---|---|---|---|---|---|---|"]
        if key == "global":                                  # the reference brain against itself: the line to beat
            for c in cerebellums.values():
                folder, stem = held(c, head)
                base = baseline(folder, REFERENCE_SEEDS, stem).get("walls")
                if base:
                    lines.append(f"| {label('rules')} against itself | {c['name']} | {settings('rules')} | {four(base[3])} | {base[2]} | [`{folder}`]({folder}) |")
        for entry in entries:
            games = analyse.load([str(ROOT / entry["records"])])
            row = next(r for r in rows_of(games) if r["brain"] == entry["brain"])
            elsewhere = f", played in the arena {place(entry)}" if arenas and entry.get("arena", first) != head else ""
            lines.append(f"| **{label(entry['brain'])}** | {cerebellums[entry['cerebellum']]['name']} | {settings(entry['brain'])} | {four(row)} | "
                         f"{row['own_falls']} | [`{entry['records']}`]({entry['records']}){elsewhere} |")
        lines.append("")
        if key == "global" and cards(entered):
            cell = lambda v: "–" if v is None else str(v)
            lines += ["### The brains' cards", "", picture(cards(entered), "cards.webp"), "",
                      "The match above as scores of 100, one card a brain. Overall is the mean of chase and run: the fixed rules, whom "
                      "everyone plays, have 50 by construction. [What each score means](docs/SCORING.md#the-card).", "",
                      "| brain | overall | chase | run | thinking speed | valid answers | on its feet |", "|---|---|---|---|---|---|---|"]
            for c in cards(entered):
                lines.append(f"| **{c['title']}** | **{c['overall']}** | {c['chase']} | {c['run']} | {cell(c['thinking'])} | {cell(c['answers'])} | {c['footing']} |")
            for m in entered.get("marks", []):
                c = scoring.card(next(r for r in rows_of(analyse.load([str(ROOT / m["records"])])) if r["brain"] == m["brain"]))
                lines.append(f"| *{m['name']}* | {c['overall']} | {c['chase']} | {c['run']} | – | – | {c['footing']} |")
            if entered.get("marks"):
                lines += ["", "In italics what a score is worth: two programs that know nothing of the game took the same exam ("
                          + ", ".join(f"[`{m['records']}`]({m['records']})" for m in entered["marks"]) + "). Neither ever caught anybody."]
                assert all(not next(r for r in rows_of(analyse.load([str(ROOT / m["records"])])) if r["brain"] == m["brain"])["caught"] for m in entered["marks"])
            lines += exam_elsewhere(entered) + on_the_thinking_clock(entered)
            lines += exam_elsewhere(entered)
            lines.append("")
    lines.pop()
    lines += ["", "## Cerebellums", "",
              "The low-level controllers. A cerebellum is measured in two ways: alone, with the reference brain on both sides, and "
              "against another cerebellum, each robot under its own and one brain on both sides.", "",
              "### Each cerebellum under the reference brain", "",
              "The fixed rules on both sides, both robots under the same cerebellum, the chaser at the arena's start, 30 s, 64 games "
              "without the boundary walls and 64 with them. Tags and falls of 64: a cerebellum that falls decides games that the "
              "brains should decide. Crossings proven: the platform crossings its driver made from anywhere at least 9 times in 10, "
              "with at most 1 fall in 20."
              + (f" First in the arena **{arenas[head]['name']}** (`--arena {head}`):" if len(arenas) > 1 else ""), "",
              "| cerebellum (low-level controller) | name after `@` | what | no walls: tags / falls | with walls: tags / falls | crossings proven | weights |",
              "|---|---|---|---|---|---|---|"]
    made = cards_of_cerebellums(entered)
    if made:
        at = lines.index("### Each cerebellum under the reference brain")
        reference = next(c["title"] for c in made if c["reference"])
        lines[at:at] = ["### The cerebellums' cards", "", picture(made, "cards_cerebellums.webp"), "",
                        f"The brains' exam with the layers exchanged: the fixed rules steer both robots, and every cerebellum meets {reference}, 8 chases in each role in the arena "
                        f"{arenas[head]['name']}, so {reference} has 50 by construction. Inside the line: the share of its {made[0]['facts']['games']} games in that arena in which it never stepped over the "
                        "boundary. Moves-robust S2 and Walls-clean S4 were trained for this benchmark; the others run as their makers released them and were not trained for tag. "
                        "[What each score means](docs/SCORING.md#the-card).", "",
                        "| cerebellum | overall | chase | run | on its feet | inside the line | human scale |", "|---|---|---|---|---|---|---|"]
        if entered.get("league"):
            lines[at:at] = league_lines(entered)
            at += len(league_lines(entered))
        lines[at + 8:at + 8] = [f"| **{c['title']}** | **{c['overall']}** | {c['chase']} | {c['run']} | {c['footing']} | {c['line']} | {c['human']} |" for c in made] + [""]
    for name, c in cerebellums.items():
        folder, stem = held(c, head)
        base = baseline(folder, stem=stem)
        cell = lambda arena: f"{base[arena][1]} / {base[arena][2]} of {base[arena][0]}" if arena in base else "–"
        lines.append(f"| **{c['name']}** | `{c['play']}` | {c['what']} | {cell('no walls')} | {cell('walls')} | {crossings(folder)} | {c['weights']} |")
    for key in shown[1:]:                                    # the same in every further arena that has been measured
        a = arenas[key]
        measured = {name: baseline(held(c, key)[0], stem=held(c, key)[1]) for name, c in cerebellums.items()}
        if not any(measured.values()):
            continue
        lines += ["", f"The same in the arena **{a['name']}** (`--arena {key}`):", "",
                  "| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |", "|---|---|---|---|"]
        for name, c in cerebellums.items():
            base = measured[name]
            cell = lambda arena: f"{base[arena][1]} / {base[arena][2]} of {base[arena][0]}" if arena in base else "–"
            lines.append(f"| **{c['name']}** | {cell('no walls')} | {cell('walls')} | {crossings(held(c, key)[0])} |")
    shown = {c["play"]: c["name"] for c in cerebellums.values()}
    for duel in by_arena(entered.get("duels", [])):         # cerebellum against cerebellum, the brain held fixed
        games = analyse.load([str(ROOT / duel["records"])])
        rows = duel_rows(games)
        lines += ["", f"### {duel['title']}: cerebellum against cerebellum" + (f", arena {place(duel)}" if len(arenas) > 1 else ""), "",
                  f"{duel['what'].capitalize()}; played {duel['played']}; {len(games)} games. Each robot runs under its own cerebellum. "
                  f"Records: [`{duel['records']}`]({duel['records']}).", "",
                  f"| rank | cerebellum (low-level controller) | brain on both sides | margin | {FOUR} | evasion difference | own falls |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for rank, r in enumerate(rows, 1):
            lines.append(f"| {rank} | **{shown.get(r['under'], r['under'])}** | {label(r['brain'])} | **{r['margin']:+.1f} s** | {four(r)} | {r['difference']:+d} | {r['own_falls']} |")
        end = lambda r: r["summary"]["outcome"]
        body = {r["entry"]: shown.get(r["under"], r["under"]) for r in rows}
        lines += ["", *as_matches(games, body.get), "", "How the games of every pair ended:", "",
                  "| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |", "|---|---|---|---|---|---|---|---|"]
        for a in rows:
            for b in rows:
                pair = [r for (c, e, _), r in games.items() if (c, e) == (a["entry"], b["entry"])]
                if pair:
                    count = lambda what: sum(end(r) == what for r in pair)
                    lines.append(f"| {shown.get(a['under'], a['under'])} | {shown.get(b['under'], b['under'])} | {len(pair)} | {count('tag')} | "
                                 f"{count('evaded')} | {count('chaser fell')} | {count('evader fell')} | {scoring.mean(map(scoring.free, pair)):.1f} s |")
    return "\n".join(lines + other_starts(entered, arenas) + by_the_line(entered, place)) + "\n"


def exam_elsewhere(entered):
    """The exam from starts that the board does not use, for the brains that have taken it there too."""
    exams, board = entered.get("fresh_starts", {}).get("exam", []), {c["name"]: c for c in cards(entered)}
    if not exams:
        return []
    made = []
    for e in exams:
        fresh, old = scoring.load(ROOT / e["records"]), scoring.load(ROOT / board[e["brain"]]["records"])
        made.append((scoring.card(scoring.profiles(fresh)[e["brain"]]), board[e["brain"]], *scoring.longer(fresh, e["brain"], "rules"), scoring.longer(old, e["brain"], "rules")[1]))
    (starts,) = {m[2] for m in made}
    closed = [m[1]["title"] for m in made if "open weights" not in entered["brains"][m[1]["name"]]["source"] and "this repository" not in entered["brains"][m[1]["name"]]["source"]]
    tuned = " Planner's settings were chosen on 112 starts from seed 1000 on, so for it these starts are not unseen." if any(e["brain"] == "search" for e in exams) else ""
    lines = ["", "**From starts that the board does not use.** " + f"The same exam from {starts} starts that nobody can have prepared for (`--from-seed 1000`), {2 * starts} chases a brain, "
             "for the brains whose weights are open, which can be asked again at no one's cost" + (f", and for {', '.join(closed)}, asked again by whoever brought it" if closed else "") + "." + tuned, "",
             "| brain | overall there | chase | run | free longer than the rules by | p | overall in the exam | free longer than the rules by |", "|---|---|---|---|---|---|---|---|"]
    for c, b, _, more, p, before in sorted(made, key=lambda m: -m[3]):
        lines.append(f"| **{b['title']}** | **{c['overall']}** | {c['chase']} | {c['run']} | {signed(more)} s | {p:.{3 if p < 0.1 else 2}f} | {b['overall']} | {signed(before)} s |")
    return lines + ["", "Records: " + ", ".join(f"[`{e['records']}`]({e['records']})" for e in exams) + "."]


def exam_elsewhere(entered):
    """The exam from starts that the board does not use, for the brains that have taken it there too."""
    exams, board = entered.get("fresh_starts", {}).get("exam", []), {c["name"]: c for c in cards(entered)}
    if not exams:
        return []
    made = []
    for e in exams:
        fresh, old = scoring.load(ROOT / e["records"]), scoring.load(ROOT / board[e["brain"]]["records"])
        made.append((scoring.card(scoring.profiles(fresh)[e["brain"]]), board[e["brain"]], *scoring.longer(fresh, e["brain"], "rules"), scoring.longer(old, e["brain"], "rules")[1]))
    (starts,) = {m[2] for m in made}
    lines = ["", "**From starts that the board does not use.** " + f"The same exam from {starts} starts that nobody can have prepared for (`--from-seed 1000`), {2 * starts} chases a brain, "
             "for the brains whose weights are open: they can be asked again at no one's cost.", "",
             "| brain | overall there | chase | run | free longer than the rules by | p | overall in the exam | free longer than the rules by |", "|---|---|---|---|---|---|---|---|"]
    for c, b, _, more, p, before in sorted(made, key=lambda m: -m[3]):
        lines.append(f"| **{b['title']}** | **{c['overall']}** | {c['chase']} | {c['run']} | {signed(more)} s | {p:.2f} | {b['overall']} | {signed(before)} s |")
    return lines + ["", "Records: " + ", ".join(f"[`{e['records']}`]({e['records']})" for e in exams) + "."]


def other_starts(entered, arenas):
    """The cerebellums on starts that the board does not use: their round robin in every arena, and their human scale."""
    if not entered.get("fresh_starts"):
        return []
    told, names = json.loads((ROOT / entered["fresh_starts"]["records"]).read_text()), {f"rules-on-{c['play']}": c["name"] for c in entered["cerebellums"].values()}
    league_told = json.loads((ROOT / entered["league"]["records"]).read_text())
    board = {key: {(f"rules-on-{c}", f"rules-on-{e}", seed): {"outcome": how, "seconds": t} for c, e, seed, how, t in some} for key, some in league_told.items()}
    fresh = {key: {(g["chaser"], g["evader"], g["seed"]): g for g in told[f"fresh_{key}"]} for key in arenas if f"fresh_{key}" in told}
    starts, games = {len({k[2] for k in g}) for g in fresh.values()}, {len(g) for g in fresh.values()}
    (starts,), (games,) = starts, games
    names = {n: words for n, words in names.items() if all(any(n in k[:2] for k in g) for g in fresh.values())}          # those that have played there
    lines = ["", "### On starts that the board does not use", "",
             "The board's games start from the seeds 0 to 7, which everybody knows. From seed 1000 on the evader starts anywhere on the floor that has room and lies far enough from the "
             f"chaser, drawn by the seed (`--from-seed 1000`). The same round robin from {starts} such starts, {games} games an arena: every cerebellum's margin there, and in brackets on the "
             "board's 8 starts.", "", "| arena | " + " | ".join(names.values()) + " |", "|---|" + "---|" * len(names)]
    clear, unclear = [0, 0], [0, 0]                          # pairs beyond chance on the board, and the others: how many keep their winner, of how many
    for key, some in fresh.items():
        new, old = scoring.profiles(some), scoring.profiles(board[key])
        lines.append(f"| {arenas[key]['name']} | " + " | ".join(f"**{new[n]['margin']:+.1f} s** ({old[n]['margin']:+.1f})" for n in names) + " |")
        for a, b in combinations(names, 2):
            (_, before, p), (_, now, _) = scoring.longer(board[key], a, b), scoring.longer(some, a, b)
            kept = clear if p <= 0.05 else unclear
            kept[0], kept[1] = kept[0] + (before * now > 0), kept[1] + 1
    lines += ["", f"Of the {clear[1]} differences that the board's 8 starts call more than chance (p ≤ 0.05), {clear[0] if clear[0] < clear[1] else 'all'} are there again with the same winner; of the {unclear[1]} "
              f"others, {unclear[0]}.", ""]
    zero = f"rules-on-{next(iter(entered['cerebellums'].values()))['play']}"
    whole = [{(c, e, (key, seed)): g for key in fresh for (c, e, seed), g in some[key].items()} for some in (fresh, board)]
    now, then = (scoring.ratings({(a, b): scoring.longer(games, a, b)[1] for a, b in combinations(names, 2)}, zero) for games in whole)
    lines += [f"Over the {len(fresh)} arenas together, as ratings counted from {names[zero]}:", "", "| cerebellum | from these starts | on the board |", "|---|---|---|"]
    lines += [f"| {names[n]} | " + (f"**{signed(now[n])} s** | {signed(then[n])} s |" if n != zero else "0 | 0 |") for n in sorted(names, key=lambda n: -now[n])] + [""]
    now, then = (json.loads((ROOT / f / "human_scale.json").read_text())["entrants"] for f in (entered["fresh_starts"]["human_scale"], entered["human_scale"]["records"]))
    (key,), people = {a for e in now for a in e["arenas"]}, entered["human_scale"]["people"]
    before = {e["cerebellum"]: e["by_arena"][key]["both"] for e in then}
    lines += [f"The human scale in the arena {arenas[key]['name']}, 15 speeds in both roles from {len({g['seed'] for g in json.loads((ROOT / entered['fresh_starts']['human_scale'] / key / 'rules_on_moves-robust-s2.json').read_text())['games']})} "
              "fresh starts, and in the same arena from the board's:", "", "| who | fresh starts | the board's starts |", "|---|---|---|"]
    called = {**{c["play"]: f"**{c['name']}**" for c in entered["cerebellums"].values()}, **{k: f"*{v}*" for k, v in people.items()}}
    for e in now:
        if e["cerebellum"] in called:
            lines.append(f"| {called[e['cerebellum']]} | {e['both']['human']:.1f} % ({e['both']['interval'][0]:.1f} to {e['both']['interval'][1]:.1f}) | {before[e['cerebellum']]:.1f} % |")
    return lines + ["", f"Records, one line a game: [`{entered['fresh_starts']['records']}`]({entered['fresh_starts']['records']}), [`{entered['fresh_starts']['human_scale']}`]({entered['fresh_starts']['human_scale']})."]


def on_the_thinking_clock(entered):
    """The exam in a game that does not wait: a brain's thinking takes game time, by the tokens it wrote (play.py --clock)."""
    entries, board, made = entered.get("clocked", []), {c["name"]: c for c in cards(entered)}, []
    if not entries:
        return []
    for e in entries:
        folder, name, tokens, asked = ROOT / e["records"], e["brain"], [], []
        games = scoring.load(folder)
        _, more, p = scoring.longer(games, name, "rules")
        for f in sorted(folder.glob("g*.decisions.jsonl")):                         # gNN_<chaser>_vs_<evader>_seedS
            role = "chaser" if f.name.split("_", 1)[1].startswith(f"{name}_vs_") else "evader"
            wrote = [r["tokens"] for r in map(json.loads, open(f)) if r["player"] == role]
            tokens, asked = tokens + wrote, asked + [len(wrote)]
        free = e.get("waits") or (board[name]["records"] if name in board else None)
        made.append((e["clock"], more, p, e.get("title") or board[name]["title"], scoring.longer(scoring.load(ROOT / free), name, "rules")[1] if free else None,
                     scoring.card(scoring.profiles(games)[name]), statistics.median(tokens), statistics.mean(asked)))
    lines = ["", "### On the thinking clock", "",
             "In every other table the world waits while a brain thinks. Here it does not: both brains think at once, in the time of the game, and an answer of *n* tokens, thinking included, counts "
             "*n* / clock seconds after its question; until then the robot goes on to its last point ([the rule](docs/SCORING.md#the-thinking-clock)). It is the same exam, 16 chases against the "
             "fixed rules, which write nothing and so answer at once."]
    for clock in sorted({m[0] for m in made}, reverse=True):
        lines += ["", f"**{clock:,.0f} tokens a second**", "", "| brain | overall | free longer than the rules by | p | the same when the world waits | tokens an answer (median) | they take | answers a chase |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, more, p, title, free, card, tokens, asked in sorted((m for m in made if m[0] == clock), key=lambda m: -m[1]):
            lines.append(f"| **{title}** | **{card['overall']}** | {signed(more)} s | {p:.{3 if p < 0.1 else 2}f} | {'·' if free is None else signed(free) + ' s'} | {tokens:,.0f} | {tokens / clock:.1f} s | {asked:.0f} |")
    lines += ["", "·: not played. Records: " + ", ".join(f"[`{e['records']}`]({e['records']})" for e in entries) + "."]
    return lines + against_each_other_on_the_clock(entered)


def against_each_other_on_the_clock(entered):
    """Who beats whom when thinking takes time: the pairs that have met on the thinking clock, and those of the exam on it."""
    pairs, title = entered.get("clocked_pairs", []), {e["brain"]: e["title"] for e in entered.get("clocked", []) if "title" in e}
    if not pairs:
        return []
    brains, lines = entered["brains"], []
    plain = lambda n: title.get(n) or brains[n]["name"].split(" (the ")[0]
    code = lambda n: brains[n]["card"]["code"] if n in brains else f"{brains[n.rsplit('-', 1)[0]]['card']['code']} {n.rsplit('-', 1)[1]}"
    for clock in sorted({e["clock"] for e in pairs}, reverse=True):
        cells = {}
        for e in [e for e in entered.get("clocked", []) + pairs if e["clock"] == clock]:
            games = scoring.load(ROOT / e["records"])
            a, b = sorted({n for k in games for n in k[:2]})
            if (a, b) in cells:
                raise SystemExit(f"{a} and {b} are entered twice on the thinking clock")
            _, more, p = scoring.longer(games, a, b)
            gaps = scoring.by_start(games, a, b)
            cells[a, b], cells[b, a] = {"more": more, "p": p, "gaps": gaps}, {"more": -more, "p": p, "gaps": {s: -g for s, g in gaps.items()}}
        met = {n: [b for a, b in cells if a == n] for n in {a for a, _ in cells}}
        rated = {n for n in met if len(met[n]) >= MEETS}
        half = {q: c for q, c in cells.items() if q[0] < q[1] and rated.issuperset(q)}
        rating = scoring.ratings({q: c["more"] for q, c in half.items()}, ZERO) if len(rated) > MEETS and ZERO in rated else {}
        firm = scoring.spread({q: c["gaps"] for q, c in half.items()}, zero=ZERO) if rating else {}
        names = list(rating) + sorted(set(met) - set(rating), key=lambda n: -scoring.mean(cells[n, b]["more"] for b in met[n]))
        lines += ["", f"**Against each other, {clock:,.0f} tokens a second**", "", "| | brain | " + " | ".join(map(code, names)) + (" | rating |" if rating else " |"), "|---|---|" + ":---:|" * len(names) + ("---|" if rating else "")]
        for a in names:
            row = []
            for b in names:
                c = cells.get((a, b))
                row.append(("" if a == b else "·") if c is None else f"{'🟩' if c['more'] > 0 else '🟥' if c['more'] < 0 else '⬜'} " + (f"**{signed(c['more'])}**" if c["p"] <= 0.05 else signed(c["more"])))
            told = [] if not rating else ["not yet"] if a not in rating else ["0"] if a == ZERO else [f"**{signed(rating[a])} s**<br><sub>{signed(firm[a][0])} to {signed(firm[a][1])}</sub>"]
            lines.append(f"| {code(a)} | **{plain(a)}** | " + " | ".join(row + told) + " |")
        lines += ["", "Row against column, 16 chases a pair: how many seconds longer the brain of the row stayed free than it let the other, both paying for their tokens at the same rate. 🟩 the row won, 🟥 it lost; **bold**: p ≤ 0.05; ·: not played yet."
                  + (f" Rating: seconds stronger than the fixed rules, once a brain has met {MEETS} others." if rating else "") + " Records: " + ", ".join(f"[`{e['records']}`]({e['records']})" for e in pairs if e["clock"] == clock) + "."]
    return lines


def by_the_line(entered, place):
    """What World Chase Tag's line and its hand tag would have made of the recorded games (strict.py)."""
    path = ROOT / "records" / "strict.json"
    if not path.exists():
        return []
    strict = json.loads(path.read_text())
    entries = [(e, kind) for kind, some in (("brains", entered["matches"]), ("cerebellums", entered.get("duels", []))) for e in some]
    lines = ["", "## Under World Chase Tag's stricter rules", "",
             "There an athlete who touches the floor beyond the line loses the chase, and only a hand makes a tag. Here a robot may step over the line, up to "
             "the wall 1 m behind it, and any touch is a tag. In how many of the recorded games did a robot step over the line, how many would the "
             "line have decided otherwise, and how many tags were made with an arm ([`benchmark/strict.py`](benchmark/strict.py)):", "",
             "| match | arena | games | chaser out | evader out | the line would change | tags with an arm |", "|---|---|---|---|---|---|---|"]
    for e, kind in entries:
        games = list(strict[Path(e["records"]).name].values())
        arms = [g["arm"] for g in games if g["arm"] is not None]
        lines.append(f"| {e['title']} ({kind}) | {place(e)} | {len(games)} | {sum(g['out']['chaser'] is not None for g in games)} | "
                     f"{sum(g['out']['evader'] is not None for g in games)} | {sum(g['otherwise'] for g in games)} | {of(sum(arms), len(arms))} |")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--cards", metavar="CARDS.json", help="write what stands on the cards, for render/cards.py")
    parser.add_argument("--layer", choices=("brains", "cerebellums"), default="brains", help="with --cards: whose cards")
    args = parser.parse_args()
    if args.cards:
        whose = {"brains": cards, "cerebellums": cards_of_cerebellums}[args.layer]
        Path(args.cards).write_text(json.dumps(whose(json.loads((ROOT / "leaderboard.json").read_text())), indent=1, ensure_ascii=False) + "\n")
        print("wrote", args.cards)
        return 0
    page = ROOT / "LEADERBOARD.md"
    text = page.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"LEADERBOARD.md has no table markers: {START} ... {END}")
    entered = json.loads((ROOT / "leaderboard.json").read_text())
    made = text[: text.index(START) + len(START)] + "\n\n" + relinked(tables(entered)) + "\n" + text[text.index(END):]
    front = ROOT / "README.md"                               # version1/README.md shows the N x N table too
    said = front.read_text()
    if any(said.count(mark) != 1 for mark in GRID):
        raise SystemExit(f"README.md has no table markers: {GRID[0]} ... {GRID[1]}")
    face = said[: said.index(GRID[0]) + len(GRID[0])] + "\n\n" + relinked("\n".join(grid(entered)) + "\n\n" + best_of_roles(entered)) + "\n\n" + said[said.index(GRID[1]):]
    if args.check:
        stale = [name for name, now, then in (("LEADERBOARD.md", made, text), ("README.md", face, said)) if now != then]
        print(f"{' and '.join(stale)} not what the records give: run benchmark/leaderboard.py" if stale else "LEADERBOARD.md and the table of README.md are up to date")
        return 1 if stale else 0
    page.write_text(made)
    front.write_text(face)
    print("wrote LEADERBOARD.md and the table of README.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
