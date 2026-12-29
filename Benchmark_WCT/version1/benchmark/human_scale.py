#!/usr/bin/env python3
"""The human scale: how good is a robot at tag, measured by people?  A human-normalised score for a game of two.

    python benchmark/human_scale.py --cerebellum moves-robust-s2,walls-clean-s4 --arena quad12 --out runs/human
    python benchmark/human_scale.py --brain mine --player "mine=command:python examples/command_player.py" \\
                                    --cerebellum walls-clean-s4 --out runs/human [--search] [--keep]
    python benchmark/human_scale.py --table runs/human
    python benchmark/human_scale.py --check records/human_scale
    python benchmark/human_scale.py --replay records/human_scale --sample 60 --out runs/again

A win rate between robots says who is better, not how good: two bad players share their wins as two good ones do.  Here
every entrant, a brain on a cerebellum, meets the same field of opponents in both roles: a stand-in for an athlete
(humanoid/person.py) in slow motion, from standing still to full pace.  At full pace it runs at ATHLETE, the pace of an
excellent run round obstacles, and crosses the structures of the arena at half of that; it never falls.  A tag as chaser
wins, an escape as evader wins, a fall loses.

    beaten pace     for each role, the area under the share of games won over the opponent's pace: the mean pace of the
                    fastest person it still beats, in metres per second
    human scale     that pace between two entrants that play the same field: 0 % is a stand-in that never moves, 100 % a
                    stand-in at ATHLETE; the mean of the two roles is the score

--search is for a brain whose answers cost something, a language model.  From each starting position it looks for the
fastest person the entrant still beats by halving what is left of the paces: 4 games in place of 15.  It takes for granted
that whoever beats a person beats every slower one, so it misses the odd win against a fast one: compare a score found this
way with others found this way.

Every game is deterministic but for a brain that is not.  Writes OUT/<arena>/<brain>_on_<cerebellum>.json, one row a game,
and OUT/human_scale.json, and prints the tables; the two reference entrants are played as well, once.  --keep also keeps
every game's record as benchmark/play.py writes it, for its --replay, and a run that stopped goes on with the games it has.
The games of the leaderboard are in records/human_scale; --check FOLDER tells whether its human_scale.json is what its
games give, --replay FOLDER plays --sample of its games again and compares them.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play                                                                                 # noqa: E402
import processes                                                                            # noqa: E402

PACES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.4, 3.2, 4.0)      # metres per second over the floor
ATHLETE = PACES[-1]              # an excellent run round obstacles in a space as wide as the arena: the 60 m of the Illinois
                                 # agility course in 15 s (for men below 15.2 s is excellent; benchmark/README.md)
ROLES = ("chaser", "evader")
FLOOR = "moves-robust-s2"         # whose map of the floor people use among themselves
person = lambda pace: f"human-{round(100 * pace):03d}"                                     # its pace in centimetres a second
STILL, BEST = ("person", person(0.0)), ("person", person(ATHLETE))


def won(row):
    """Whether the entrant won a game: a tag as chaser, an escape as evader; its own fall loses."""
    return row["outcome"] == ("tag" if row["role"] == "chaser" else "evaded")


def one_game(job):
    """A game of an entrant against a stand-in; returns its row.  With `keep` a game that is there already counts."""
    entrant, role, pace, seed, keep, args = job
    before = Path(args[0], f"{args[1]}.result.json")
    result = json.loads(before.read_text()) if keep and before.is_file() else {}
    if "summary" not in result:
        result = play.game_job(args)
    row = {**entrant, "role": role, "pace": pace, "seed": seed}
    if "error" in result:
        return {**row, "error": result["error"]}
    summary = result["summary"]
    if not keep:
        for path in Path(args[0]).glob(f"{args[1]}.*"):
            path.unlink()
    return {**row, "outcome": summary["outcome"], "seconds": summary["seconds"], "invalid": summary["invalid"][role]}


def some_games(job):
    """The rows of a job.  Its games are one, or, to search, one entrant's from one starting position at every pace: of
    those the ones are played that halve what is left of the paces."""
    low, high, rows = 0, len(job), []
    while low < high:
        middle = (low + high) // 2
        rows.append(one_game(job[middle]))
        if "error" in rows[-1]:
            break
        low, high = (middle + 1, high) if won(rows[-1]) else (low, middle)
    return rows


def lost(job):
    """The row of a job whose process was killed: of its first game, for all of them."""
    entrant, role, pace, seed, *_ = job[0]
    return [{**entrant, "role": role, "pace": pace, "seed": seed, "error": processes.LOST}]


def job_for(entrant, role, pace, seed, index, folder, kinds, args):
    """One game as one_game takes it.  entrant: {brain, cerebellum, arena}; a brain "person" is a stand-in itself, and its
    cerebellum names its pace."""
    brain, under, arena = (entrant[key] for key in ("brain", "cerebellum", "arena"))
    registry, other = play.registered(arena), ROLES[role == "chaser"]
    side = {**registry[FLOOR], "name": under, "pace": int(under.removeprefix("human-")) / 100} if brain == "person" else registry[under]
    sides, names = {role: side, other: {**side, "name": person(pace), "pace": pace}}, {role: f"{brain}-on-{under}", other: person(pace)}
    settings = {"assets": args.assets, "track": "global", "keep_pictures": False,
                "arena": str(play.MAIN / "arena" / f"{play.ARENAS[arena]}.xml"), "seconds": args.seconds}
    entry = {"brain": {role: brain, other: "person"}, "cerebellum": {r: sides[r] for r in ROLES}}
    label = play.label_of(index, names["chaser"], names["evader"], seed)
    return entrant, role, pace, seed, args.keep, (str(folder), label, index, names["chaser"], names["evader"], seed, kinds, None, settings, entry)


def wins_of(rows):
    """wins[arena, role, pace, start] of one entrant, with its axes.  After a search the games it left out are filled in:
    won up to the fastest person beaten, lost above."""
    keys, searched = ("arena", "role", "pace", "seed"), rows[0].get("searched")
    axes = [sorted({r[key] for r in rows}) for key in keys]
    axes[2] = searched or axes[2]
    wins = np.full([len(a) for a in axes], np.nan)
    for r in rows:
        wins[tuple(a.index(r[key]) for a, key in zip(axes, keys))] = won(r)
    if searched:
        for a, r, s in np.ndindex(len(axes[0]), len(axes[1]), len(axes[3])):
            games = wins[a, r, :, s]
            beats = max(np.flatnonzero(games == 1), default=-1) + 1
            if min(np.flatnonzero(games == 0), default=len(games)) == beats:            # else the search is not at its end
                games[:beats], games[beats:] = 1, 0
    if np.isnan(wins).any():
        raise ValueError(f"{int(np.isnan(wins).sum())} games are missing: every arena, role, pace and start is needed")
    return wins, axes


def beaten(share, paces):
    """The area under a share of wins (..., pace), in metres per second."""
    share, steps = np.asarray(share, float), np.diff(paces)
    return ((share[..., 1:] + share[..., :-1]) / 2 * steps).sum(axis=-1)


def measure(rows, still, best, draws=4000, seed=0):
    """The human scale of one entrant, with 95 % intervals over the starting positions, and its score in every draw of them
    (the same draws for all that played the same arenas and starts).  still, best: the rows of the two reference
    entrants; only what they played in the entrant's arenas and against its paces counts."""
    wins, axes = wins_of(rows)
    arenas, roles, paces, starts = axes
    fits = lambda r: r["arena"] in arenas and r["pace"] in paces and r["seed"] in starts
    nought, full = (wins_of([r for r in other if fits(r)]) for other in (still, best))
    if nought[1] != axes or full[1] != axes:
        raise ValueError("the reference entrants have not played the same field")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(starts), (draws, len(arenas), len(starts)))
    pick = np.concatenate([np.arange(len(starts))[None, None].repeat(len(arenas), axis=1), pick])          # first: as played

    def by_role(w):                                               # draw, role: the beaten pace
        shares = np.stack([w[a][:, :, pick[:, a]].mean(axis=-1) for a in range(len(arenas))]).mean(axis=0)      # role, pace, draw
        return beaten(np.moveaxis(shares, 2, 0), paces)
    own, low, high = by_role(wins), by_role(nought[0]), by_role(full[0])
    scale = 100 * (own - low) / (high - low)
    scale = np.concatenate([scale, scale.mean(axis=1, keepdims=True)], axis=1)
    out = {"games": len(rows), **({"searched": True} if rows[0].get("searched") else {}), "arenas": arenas, "paces": paces}
    for k, name in enumerate((*roles, "both")):
        spread = np.percentile(scale[1:, k], (2.5, 97.5))
        out[name] = {"human": round(float(scale[0, k]), 1), "interval": [round(float(v), 1) for v in spread]}
        if name != "both":
            out[name].update(beaten_pace=round(float(own[0, k]), 3), share=[round(float(v), 4) for v in wins[:, k].mean(axis=(0, 2))])
    # one arena at a time, without intervals: eight starts are few
    each = {}
    for a, arena in enumerate(arenas):
        o, l, h = (beaten(w[a].mean(axis=-1), paces) for w in (wins, nought[0], full[0]))
        parts = 100 * (o - l) / (h - l)
        each[arena] = {**{role: round(float(v), 1) for role, v in zip(roles, parts)}, "both": round(float(parts.mean()), 1)}
    fell = lambda role: sum(r["outcome"] == f"{role} fell" for r in rows if r["role"] == role)
    return {**out, "by_arena": each, "falls": {role: fell(role) for role in roles}}, scale[:, -1]


def against_rules(entries, drawn):
    """How far every other brain is from the fixed rules on the same cerebellum, over the same field: in points, with a 95 %
    interval over the starting positions, drawn alike for both."""
    for (brain, under), e in entries.items():
        rules = entries.get(("rules", under))
        if brain in ("rules", "person") or not rules or any(e.get(key) != rules.get(key) for key in ("arenas", "paces", "searched")):
            continue
        a, b = drawn[brain, under], drawn["rules", under]
        if len(a) == len(b) and e["games"] == rules["games"]:
            spread = np.percentile(a[1:] - b[1:], (2.5, 97.5))
            e["over_rules"] = {"points": round(float(a[0] - b[0]), 1), "interval": [round(float(v), 1) for v in spread]}


WHOSE = ("arena", "brain", "cerebellum", "searched")          # searched: the paces a search went over, if it was one


def keep_table(path, games):
    """One entrant's games in one arena as a file: whose they are once, then a line a game."""
    head = ", ".join(f"{json.dumps(key)}: {json.dumps(games[0][key])}" for key in WHOSE if key in games[0])
    line = lambda r: json.dumps({key: r[key] for key in ("role", "pace", "seed", "outcome", "seconds", "invalid")})
    Path(path).write_text("{" + head + ', "games": [\n' + ",\n".join(map(line, games)) + "\n]}\n")


def read(folder):
    """{(brain, cerebellum): rows} of all tables below a folder."""
    found = {}
    for path in sorted(Path(folder).glob("*/*_on_*.json")):
        table = json.loads(path.read_text())
        whose = {key: table[key] for key in WHOSE if key in table}
        found.setdefault((whose["brain"], whose["cerebellum"]), []).extend({**whose, **row} for row in table["games"])
    return found


def report(folder, write=True):
    """Print the tables and write human_scale.json into the folder; with write=False only say whether it is there and right."""
    games = read(folder)
    if STILL not in games or BEST not in games:
        raise SystemExit(f"{folder} lacks the reference entrants")
    measured = {whose: measure(rows, games[STILL], games[BEST]) for whose, rows in games.items()}
    entries = {(brain, under): {"brain": brain, "cerebellum": under, **found} for (brain, under), (found, _) in measured.items()}
    against_rules(entries, {whose: drawn for whose, (_, drawn) in measured.items()})
    entries = sorted(entries.values(), key=lambda e: -e["both"]["human"])
    line = lambda e, key: f"{e[key]['human']:.1f} % ({e[key]['interval'][0]:.1f} to {e[key]['interval'][1]:.1f})"
    print("| brain | cerebellum | human scale | as chaser | as evader | beats a person at, as chaser | as evader | falls | games |\n|" + "---|" * 9)
    for e in entries:
        print(f"| {e['brain']} | {e['cerebellum']} | {line(e, 'both')} | {line(e, 'chaser')} | {line(e, 'evader')} "
              f"| {e['chaser']['beaten_pace']:.2f} m/s | {e['evader']['beaten_pace']:.2f} m/s | {sum(e['falls'].values())} "
              f"| {e['games']}{' (search)' if e.get('searched') else ''} |")
    print("\nshare of games won, by the opponent's pace in m/s")
    for e in entries:
        for role in ROLES:
            print(f"  {e['brain']} on {e['cerebellum']}, {role}: " + "  ".join(f"{p:g}: {100 * v:.0f}" for p, v in zip(e["paces"], e[role]["share"])))
        print("    by arena: " + ", ".join(f"{a} {v['both']:.0f} %" for a, v in e["by_arena"].items()))
    result = {"athlete_pace": ATHLETE, "references": [STILL[1], BEST[1]], "entrants": entries}
    page, text = Path(folder, "human_scale.json"), json.dumps(result, indent=1) + "\n"
    if not write:
        return page.is_file() and page.read_text() == text
    page.write_text(text)
    return True


def replay(args):
    """Play some recorded games again; returns how many do not come out as recorded."""
    rows = [r for games in read(args.replay).values() for r in games if r["brain"] in (*play.OWN, "person")]
    rng = np.random.default_rng(args.draw)
    chosen = [rows[k] for k in sorted(rng.choice(len(rows), min(args.sample, len(rows)), replace=False))]
    folder = Path(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [job_for({key: r[key] for key in ("brain", "cerebellum", "arena")}, r["role"], r["pace"], r["seed"], k, folder, {}, args) for k, r in enumerate(chosen)]
    differ = 0
    for old, new in zip(chosen, processes.each(one_game, jobs, args.workers, lambda job: {"error": processes.LOST})):
        if "error" in new or (old["outcome"], old["seconds"]) != (new["outcome"], new["seconds"]):
            differ += 1
            print(f"differs: {old} here {new.get('error') or (new['outcome'], new['seconds'])}")
    print(f"{len(chosen)} of {len(rows)} recorded games played again: {len(chosen) - differ} as recorded")
    return differ


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 2)[2],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="a folder; tables already there are kept, so a run can go on where it stopped")
    parser.add_argument("--table", help="a folder written by --out: only print its tables")
    parser.add_argument("--check", help="the same, and exit 1 if its human_scale.json is not what its games give")
    parser.add_argument("--replay", help="a folder of recorded games: play --sample of them again, into --out, and compare")
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--draw", type=int, default=0, help="which sample: the seed of the draw")
    parser.add_argument("--brain", default="rules", help=f"the brains of the entrants, comma separated: {', '.join(play.OWN)} (default rules); others with --player")
    parser.add_argument("--player", action="append", default=[], help="NAME=KIND, as for benchmark/play.py")
    parser.add_argument("--cerebellum", default="moves-robust-s2,walls-clean-s4,released", help="names of leaderboard.json, comma separated; "
                        "human-140 is a person who runs at 1.4 m/s, as a mark on the scale")
    parser.add_argument("--arena", default="quad12", help="arenas, comma separated")
    parser.add_argument("--paces", default=",".join(f"{p:g}" for p in PACES))
    parser.add_argument("--seeds", type=int, default=8, help="starts")
    parser.add_argument("--from-seed", type=int, default=0, help="the first seed, as for benchmark/play.py")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--assets", default=str(play.ASSETS))
    parser.add_argument("--workers", type=int, default=4, help="games at a time")
    parser.add_argument("--search", action="store_true", help="4 games in place of 15 for every role and starting position: halve the paces")
    parser.add_argument("--keep", action="store_true", help="keep every game's record, and go on from those that are there")
    args = parser.parse_args()
    if args.table or args.check:
        right = report(args.table or args.check, write=not args.check)
        print("human_scale.json is what the games give" if right else "human_scale.json is not what the games give: run --table on the folder")
        return 0 if right else 1
    if not args.out:
        parser.error("give --out, --table or --check")
    if args.replay:
        return 1 if replay(args) else 0
    paces, kinds = [float(p) for p in args.paces.split(",")], dict(spec.split("=", 1) for spec in args.player)
    brains, starts = args.brain.split(","), range(args.from_seed, args.from_seed + args.seeds)
    for brain in brains:
        if brain not in play.OWN and brain not in kinds:
            parser.error(f"say what kind of player {brain} is: --player {brain}=command:CMD")
    jobs, files, waiting = [], {}, {}
    wanted = [("person" if name.startswith("human-") else brain, name) for brain in brains for name in args.cerebellum.split(",")]
    for arena in args.arena.split(","):
        for brain, under in dict.fromkeys([STILL, BEST] + wanted):
            folder = Path(args.out) / arena / f"{brain}_on_{under}"
            target = Path(f"{folder}.json")
            if target.exists():
                print(f"{target} is there already: kept")
                continue
            if not args.keep:
                shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir(parents=True, exist_ok=True)
            search = args.search and brain != "person"
            entrant = {"brain": brain, "cerebellum": under, "arena": arena, **({"searched": paces} if search else {})}
            files[arena, brain, under] = (target, folder)
            games = [job_for(entrant, role, pace, seed, index, folder, kinds, args) for index, (seed, pace, role) in
                     enumerate((s, p, r) for s in starts for p in paces for r in ROLES)]
            mine = [[g for g in games if g[3] == s and g[1] == r] for s in starts for r in ROLES] if search else [[g] for g in games]
            waiting[arena, brain, under] = len(mine)
            jobs += mine
    rows, failed = {}, 0
    print(f"{len(jobs)} {'searches or games' if args.search else 'games'}, {args.workers} at a time", flush=True)
    for done, made in enumerate(processes.each(some_games, jobs, args.workers, lost, ordered=False), 1):
        key = made[0]["arena"], made[0]["brain"], made[0]["cerebellum"]
        rows.setdefault(key, []).extend(made)
        waiting[key] -= 1
        for row in made:
            if "error" in row:
                failed += 1
                print(row["error"], flush=True)
        if not waiting[key] and not any("error" in r for r in rows[key]):
            target, folder = files[key]
            games = sorted(rows[key], key=lambda r: (r["role"], r["pace"], r["seed"]))
            keep_table(target, games)
            if not args.keep:
                shutil.rmtree(folder, ignore_errors=True)
            print(f"{done}/{len(jobs)} {' '.join(key)}: wins {sum(map(won, games))} of {len(games)}", flush=True)
    if failed:
        print(f"{failed} games failed")
        return 1
    report(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
