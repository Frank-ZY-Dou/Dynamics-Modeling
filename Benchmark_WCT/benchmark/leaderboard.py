#!/usr/bin/env python3
"""The leaderboard of both layers: brains and cerebellums, counted from the records in this folder.

    python benchmark/leaderboard.py            write the tables into LEADERBOARD.md
    python benchmark/leaderboard.py --check    exit 1 if LEADERBOARD.md is not what the records give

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
    human_scale   {records, people, brains}: the folder benchmark/human_scale.py wrote, what its stand-ins at a walker's and
                  a jogger's pace are called: {name in the records: words}, and the folder of the brains it measured by
                  search, all in one arena on one cerebellum

Every number in the tables is counted here from those files; none is typed in.  Standard library only.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import analyse  # noqa: E402

START, END = "<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->", "<!-- end of tables -->"
PROVEN, FALLS = 0.90, 0.05                     # a crossing counts as proven as in humanoid/navigate.py
GAMES = {"no walls": "game_rules_vs_rules_plate_30s.json", "walls": "game_rules_vs_rules_plate_30s_wct_quad_walls.json"}
REFERENCE_SEEDS = range(8)


def of(k, n):
    return f"{k} of {n}" if n else "–"


def rows_of(games, names):
    """For every player of a set of games: what it did in both roles.  A game that ended in a fall counts for neither
    side and is left out of both totals; falls are shown apart."""
    rows = []
    for n in names:
        chased = [r for (c, _, _), r in games.items() if c == n]
        fled = [r for (_, e, _), r in games.items() if e == n]
        c, e = [r for r in chased if not analyse.fell(r)], [r for r in fled if not analyse.fell(r)]
        tags, free = sum(map(analyse.tag, c)), sum(not analyse.tag(r) for r in e)
        falls = sum(r["summary"]["outcome"] == "chaser fell" for r in chased) + sum(r["summary"]["outcome"] == "evader fell" for r in fled)
        invalid = sum(r["summary"]["invalid"]["chaser"] for r in chased) + sum(r["summary"]["invalid"]["evader"] for r in fled)
        rows.append({"brain": n, "wins": tags + free, "scored": len(c) + len(e), "tags": (tags, len(c)), "free": (free, len(e)),
                     "falls": falls, "invalid": invalid, "games": len(chased) + len(fled)})
    return sorted(rows, key=lambda r: (-(r["wins"] / r["scored"] if r["scored"] else 0.0), r["brain"]))


def duel_rows(games):
    """For every competitor of a match between low-level controllers what it did in both roles.  Here a fall is the
    loss of the controller that fell, and the other's win."""
    rows, end = [], lambda r: r["summary"]["outcome"]
    for n in sorted({n for key in games for n in key[:2]}):
        chased = [r for (c, _, _), r in games.items() if c == n]
        fled = [r for (_, e, _), r in games.items() if e == n]
        one, role = (chased[0], "chaser") if chased else (fled[0], "evader")
        rows.append({"entry": n, "under": one["cerebellum"][role]["name"], "brain": one["brain"][role],
                     "games": len(chased) + len(fled),
                     "wins": sum(end(r) in ("tag", "evader fell") for r in chased) + sum(end(r) in ("evaded", "chaser fell") for r in fled),
                     "tags": (sum(end(r) == "tag" for r in chased), len(chased)),
                     "free": (sum(end(r) == "evaded" for r in fled), len(fled)),
                     "given": sum(end(r) == "evader fell" for r in chased) + sum(end(r) == "chaser fell" for r in fled),
                     "falls": sum(end(r) == "chaser fell" for r in chased) + sum(end(r) == "evader fell" for r in fled)})
    return sorted(rows, key=lambda r: (-r["wins"] / max(r["games"], 1), r["under"]))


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
    brains, cerebellums, won = entered["brains"], entered["cerebellums"], {}
    for m, games in held:
        for r in rows_of(games, sorted({n for key in games for n in key[:2]})):
            won.setdefault(r["brain"], {})[m["title"]] = (r["wins"], r["scored"])
    total = lambda n: tuple(map(sum, zip(*won[n].values())))
    order = sorted(won, key=lambda n: (-total(n)[0] / max(total(n)[1], 1), n))
    lines = ["### Brains across cerebellums", "",
             "Wins of every brain under each cerebellum: tags as chaser plus escapes as evader, of the games that did not end "
             "in a fall. A brain whose rank holds from one column to the next owes it to its decisions, not to one body.", "",
             "| brain (high-level controller) | " + " | ".join(f"under {cerebellums[m['cerebellum']]['name']} ({m['title']})" for m in matches)
             + " | all |", "|---|" + "---|" * (len(matches) + 1)]
    for n in order:
        cells = [of(*won[n][m["title"]]) if m["title"] in won[n] else "–" for m in matches]
        lines.append(f"| **{brains.get(n, {}).get('name', n)}** | " + " | ".join(cells) + f" | {of(*total(n))} |")
    return lines + [""]


def games_of(stem=None):
    """The files of a cerebellum's games under the reference brain, without and with walls: GAMES in the first arena;
    in another one, whose file is `stem`_walls.xml, both carry the arena's name."""
    if stem is None:
        return GAMES
    return {"no walls": f"game_rules_vs_rules_plate_30s_{stem}.json", "walls": f"game_rules_vs_rules_plate_30s_{stem}_walls.json"}


def baseline(folder, seeds=None, stem=None):
    """arena -> (games, tags, falls) of the reference brain on both sides."""
    out = {}
    for arena, name in games_of(stem).items():
        path = ROOT / folder / name
        if not path.exists():
            continue
        games = [g for g in json.loads(path.read_text()) if "error" not in g and (seeds is None or g["seed"] in seeds)]
        out[arena] = (len(games), sum(g["outcome"] == "tag" for g in games), sum(g["outcome"].endswith("fell") for g in games))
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
             f"crosses the structures at half of that; it never falls. {len(where)} arenas, 8 starting positions: {robots[0]['games']:,} games an entrant.", "",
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
    found = ("No brain is ahead of the fixed rules, or behind them, by more than chance." if not beyond else
             "Beyond chance only: " + ", ".join(f"{entered['brains'][e['brain']]['name']} ({'ahead of' if e['over_rules']['points'] > 0 else 'behind'} the fixed rules)" for e in beyond) + ".")
    return lines + ["", f"{found} {starts} starting positions are few, and the intervals are rough. Records, with every answer: [`{folder}`]({folder}).", ""]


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
              "is a difference in the decisions. Ranks hold within a match: the numbers depend on who played.", ""]
    lines += across(entered, "global")
    for match in by_arena(entered["matches"]):
        games = analyse.load([str(ROOT / match["records"])])
        names = sorted({n for key in games for n in key[:2]})
        lines += [f"### {match['title']}: track {tracks[match['track']]['name']}, cerebellum {cerebellums[match['cerebellum']]['name']}"
                  + (f", arena {place(match)}" if len(arenas) > 1 else ""), "",
                  f"{match['what'].capitalize()}; played {match['played']}; {len(games)} games. "
                  f"Records: [`{match['records']}`]({match['records']}).", "",
                  "| rank | brain (high-level controller) | settings | wins | tags as chaser | not tagged as evader | own falls | invalid answers |",
                  "|---|---|---|---|---|---|---|---|"]
        for rank, r in enumerate(rows_of(games, names), 1):
            lines.append(f"| {rank} | **{label(r['brain'])}** | {settings(r['brain'])} | {of(r['wins'], r['scored'])} | {of(*r['tags'])} | "
                         f"{of(*r['free'])} | {r['falls']} | {r['invalid']} |")
        lines.append("")
    for key, track in tracks.items():                        # the reference match of every track that has entries
        entries = [e for e in entered["reference"] if e.get("track", "global") == key]
        if key != "global" and not entries:
            continue
        flag = "" if key == "global" else f" --track {key}"
        known = "" if key == "global" else " The opponent knows where both robots are, as in the other track; the brain does not."
        lines += [f"### Reference match against the fixed rules: track {track['name']}", "",
                  "Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, "
                  f"30 s (`--match BRAIN,rules --seeds 8{flag}`, 16 games). The same opponent and the same seeds for everyone.{known}", "",
                  "| brain (high-level controller) | cerebellum (low-level controller) | settings | tags as chaser, of 8 | not tagged as evader, of 8 | own falls | records |",
                  "|---|---|---|---|---|---|---|"]
        if key == "global":                                  # the reference brain against itself: the line to beat
            for c in cerebellums.values():
                folder, stem = held(c, head)
                base = baseline(folder, REFERENCE_SEEDS, stem).get("walls")
                if base:
                    n, tags, falls = base
                    lines.append(f"| {label('rules')} against itself | {c['name']} | {settings('rules')} | {of(tags, n - falls)} | "
                                 f"{of(n - falls - tags, n - falls)} | {falls} | [`{folder}`]({folder}) |")
        for entry in entries:
            games = analyse.load([str(ROOT / entry["records"])])
            row = rows_of(games, [entry["brain"]])[0]
            elsewhere = f", played in the arena {place(entry)}" if arenas and entry.get("arena", first) != head else ""
            lines.append(f"| **{label(entry['brain'])}** | {cerebellums[entry['cerebellum']]['name']} | {settings(entry['brain'])} | {of(*row['tags'])} | "
                         f"{of(*row['free'])} | {row['falls']} | [`{entry['records']}`]({entry['records']}){elsewhere} |")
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
                  "A win is a tag as chaser, an escape as evader, or a fall of the other robot: here a fall is the loss of the "
                  f"cerebellum that fell. Records: [`{duel['records']}`]({duel['records']}).", "",
                  "| rank | cerebellum (low-level controller) | brain on both sides | wins | tags as chaser | escapes as evader | won by the other's fall | own falls |",
                  "|---|---|---|---|---|---|---|---|"]
        for rank, r in enumerate(rows, 1):
            lines.append(f"| {rank} | **{shown.get(r['under'], r['under'])}** | {label(r['brain'])} | {of(r['wins'], r['games'])} | "
                         f"{of(*r['tags'])} | {of(*r['free'])} | {r['given']} | {r['falls']} |")
        end = lambda r: r["summary"]["outcome"]
        lines += ["", "Pair by pair, the same games:", "",
                  "| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell |", "|---|---|---|---|---|---|---|"]
        for a in rows:
            for b in rows:
                pair = [r for (c, e, _), r in games.items() if (c, e) == (a["entry"], b["entry"])]
                if pair:
                    count = lambda what: sum(end(r) == what for r in pair)
                    lines.append(f"| {shown.get(a['under'], a['under'])} | {shown.get(b['under'], b['under'])} | {len(pair)} | {count('tag')} | "
                                 f"{count('evaded')} | {count('chaser fell')} | {count('evader fell')} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = ROOT / "LEADERBOARD.md"
    text = page.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"LEADERBOARD.md has no table markers: {START} ... {END}")
    made = text[: text.index(START) + len(START)] + "\n\n" + tables(json.loads((ROOT / "leaderboard.json").read_text())) + "\n" + text[text.index(END):]
    if args.check:
        print("LEADERBOARD.md is up to date" if made == text else "LEADERBOARD.md is not what the records give: run benchmark/leaderboard.py")
        return 0 if made == text else 1
    page.write_text(made)
    print("wrote LEADERBOARD.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
