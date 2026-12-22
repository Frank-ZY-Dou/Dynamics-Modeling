#!/usr/bin/env python3
"""The leaderboard: which brain on which cerebellum, counted from the records in this folder.

    python benchmark/leaderboard.py            write the tables into LEADERBOARD.md
    python benchmark/leaderboard.py --check    exit 1 if LEADERBOARD.md is not what the records give

A brain is the high-level controller: what decides, every 0.5 s, where a robot goes (a language model, an agent, any
program).  A cerebellum is the low-level controller: the learned policy that moves the body there, with the crossings
its driver has proven.  leaderboard.json lists what is entered:

    tracks        short name -> {name, status, what}: what a brain is given
    brains        short name -> {name, settings}
    cerebellums   short name -> {name, what, weights, data}; data holds moves.json, doors.json and the games of the
                  reference brain (the fixed rules on both sides), 64 without walls and 64 with them
    matches       [{title, records, cerebellum, track, what, played}]: recorded matches between brains
    reference     [{brain, records, cerebellum, track}]: a brain's reference match, `--match BRAIN,rules --seeds 8`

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


def baseline(folder, seeds=None):
    """arena -> (games, tags, falls) of the reference brain on both sides."""
    out = {}
    for arena, name in GAMES.items():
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


def tables(entered):
    brains, cerebellums, lines = entered["brains"], entered["cerebellums"], []
    label = lambda n: brains.get(n, {}).get("name", n)
    settings = lambda n: brains.get(n, {}).get("settings", "")
    tracks = entered["tracks"]
    lines += ["## Tracks", "", "A track is what a brain is given. Entries of different tracks are not compared.", "",
              "| track | what the brain is given | status |", "|---|---|---|"]
    lines += [f"| **{t['name']}** | {t['what']} | {t['status']} |" for t in tracks.values()]
    lines += ["", "## Brains", "", "Matches between brains on one cerebellum. Ranks hold within a match: the numbers depend on who played.", ""]
    for match in entered["matches"]:
        games = analyse.load([str(ROOT / match["records"])])
        names = sorted({n for key in games for n in key[:2]})
        lines += [f"### {match['title']}: track {tracks[match['track']]['name']}, cerebellum {cerebellums[match['cerebellum']]['name']}", "",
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
                base = baseline(c["data"], REFERENCE_SEEDS).get("walls")
                if base:
                    n, tags, falls = base
                    lines.append(f"| {label('rules')} against itself | {c['name']} | {settings('rules')} | {of(tags, n - falls)} | "
                                 f"{of(n - falls - tags, n - falls)} | {falls} | [`{c['data']}`]({c['data']}) |")
        for entry in entries:
            games = analyse.load([str(ROOT / entry["records"])])
            row = rows_of(games, [entry["brain"]])[0]
            lines.append(f"| **{label(entry['brain'])}** | {cerebellums[entry['cerebellum']]['name']} | {settings(entry['brain'])} | {of(*row['tags'])} | "
                         f"{of(*row['free'])} | {row['falls']} | [`{entry['records']}`]({entry['records']}) |")
        lines.append("")
    lines.pop()
    lines += ["", "## Cerebellums", "",
              "The reference brain on both sides, the chaser on the Starter Plate, 30 s, 64 games without the boundary walls and 64 with them. "
              "Tags and falls of 64: a cerebellum that falls decides games that the brains should decide.", "",
              "| cerebellum (low-level controller) | what | no walls: tags / falls | with walls: tags / falls | crossings proven | weights |",
              "|---|---|---|---|---|---|"]
    for name, c in cerebellums.items():
        base = baseline(c["data"])
        cell = lambda arena: f"{base[arena][1]} / {base[arena][2]} of {base[arena][0]}" if arena in base else "–"
        lines.append(f"| **{c['name']}** | {c['what']} | {cell('no walls')} | {cell('walls')} | {crossings(c['data'])} | {c['weights']} |")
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
