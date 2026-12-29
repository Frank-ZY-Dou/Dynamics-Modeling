#!/usr/bin/env python3
"""The league of the cerebellums: everyone against everyone, the fixed rules steering both robots, in every arena of World Chase Tag.

    python benchmark/league.py --draw ROUND:VALUE --out records/league [--arena quad12,wct2026] [--cerebellum mine,sonic] [--workers 32]
    python benchmark/league.py --check records/league --sample 60          play a sample of its games again and compare them

Each pair meets from 16 starts in both roles, 32 chases an arena: the board's eight starts, the seeds 0 to 7, and eight of a public lottery's
draw that was named before it was drawn (leaderboard.json, draw; play.py --exam does the same for a brain).  A game between programs is the same whoever
plays it, so a line a game is enough: [chaser, evader, seed, outcome, seconds, the first 16 digits of the SHA-256 of its states].  A cerebellum is rated
when it has met all others in all of them.
OUT/<arena>.json holds them; games that are there are kept, so that a cerebellum that comes later plays only its own.
--cerebellum names some of the entrants of leaderboard.json: only pairs with one of them are played."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from itertools import permutations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play                                                                                 # noqa: E402
import processes                                                                            # noqa: E402

WCT = [a for a, told in json.loads(play.ENTRIES.read_text())["arenas"].items() if told.get("league")]          # World Chase Tag's own arenas


def one(job):
    """A game of a league: its row, or {"error": ...}."""
    arena, chaser, evader, seed, assets = job
    sides = play.registered(arena)
    with tempfile.TemporaryDirectory() as there:
        settings = {"assets": assets, "track": "global", "keep_pictures": False, "arena": str(play.ROOT / "arena" / f"{play.ARENAS[arena]}.xml"), "seconds": 30.0}
        entry = {"brain": {"chaser": "rules", "evader": "rules"}, "cerebellum": {"chaser": sides[chaser], "evader": sides[evader]}}
        r = play.game_job((there, "game", 0, f"rules-on-{chaser}", f"rules-on-{evader}", seed, {}, None, settings, entry))
    if "error" in r:
        return {"error": r["error"], "game": [arena, chaser, evader, seed]}
    s = r["summary"]
    return [chaser, evader, seed, s["outcome"], s["seconds"], r["states_sha256"][:16]]


def lost(job):
    return {"error": processes.LOST, "game": list(job[:4])}


def lacks(job):
    """What is not here of a cerebellum, or None: the networks of SONIC, for one, do not come with this folder."""
    import svm
    try:
        svm.Release(*job)
    except FileNotFoundError as error:
        return str(error)


def read(path):
    return json.loads(path.read_text()) if path.exists() else {"game": 2, "draw": None, "games": []}


def write(path, told):
    told["games"].sort(key=lambda g: (g[0], g[1], told["seeds"].index(g[2])))
    head = {k: v for k, v in told.items() if k != "games"}
    play.put(path, json.dumps(head)[:-1] + ', "games": [\n' + ",\n".join(json.dumps(g) for g in told["games"]) + "\n]}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 2)[2], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out")
    parser.add_argument("--draw", metavar="ROUND:VALUE", help="as benchmark/draw.py prints it")
    parser.add_argument("--arena", default=",".join(WCT))
    parser.add_argument("--cerebellum", help="names after @, comma separated (default: all of leaderboard.json)")
    parser.add_argument("--check", metavar="FOLDER")
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--which", type=int, default=0, help="which sample: a number from which it is drawn")
    parser.add_argument("--assets", default=str(play.ASSETS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.check:
        rows = [(p.stem, g) for p in sorted(Path(args.check).glob("*.json")) for g in json.loads(p.read_text())["games"]]
        sides = {name: side["policy"] for name, side in play.registered().items()}
        for name, why in zip(sides, processes.each(lacks, [(args.assets, policy) for policy in sides.values()], args.workers, lambda job: processes.LOST)):
            if why:
                rows = [row for row in rows if name not in row[1][:2]]
                print(f"the games of {name} are left out: {why}")
        chosen = [rows[k] for k in sorted(np.random.default_rng(args.which).choice(len(rows), min(args.sample, len(rows)), replace=False))]
        jobs = [(arena, *g[:3], args.assets) for arena, g in chosen]
        differ = 0
        for (arena, old), new in zip(chosen, processes.each(one, jobs, args.workers, lost)):
            if new != old:
                differ += 1
                print(f"differs in {arena}: {old} here {new}")
        print(f"{len(chosen)} of {len(rows)} games of the league played again: {len(chosen) - differ} as recorded")
        return 1 if differ else 0
    if not args.out or not args.draw:
        parser.error("give --out and --draw, or --check")
    try:
        out, seeds = Path(args.out), play.exam_seeds(args.draw)
    except ValueError as error:
        parser.error(f"--draw: {error}")
    out.mkdir(parents=True, exist_ok=True)
    everyone = list(play.registered())
    mine = args.cerebellum.split(",") if args.cerebellum else everyone
    if set(mine) - set(everyone):
        parser.error(f"--cerebellum: {', '.join(sorted(set(mine) - set(everyone)))} not in leaderboard.json ({', '.join(everyone)})")
    jobs, told = [], {}
    for arena in args.arena.split(","):
        told[arena] = read(out / f"{arena}.json")
        if told[arena]["draw"] not in (None, args.draw):
            parser.error(f"{out / arena}.json holds games of the draw {told[arena]['draw']}: one league has one draw")
        told[arena].update(draw=args.draw, seeds=seeds)
        there = {tuple(g[:3]) for g in told[arena]["games"]}
        jobs += [(arena, c, e, s, args.assets) for s in seeds for c, e in permutations(everyone, 2) if (c in mine or e in mine) and (c, e, s) not in there]
    print(f"{sum(len(t['games']) for t in told.values())} games are there, {len(jobs)} to play, {args.workers} at a time", flush=True)
    failed = 0
    for done, (job, row) in enumerate(zip(jobs, processes.each(one, jobs, args.workers, lost)), 1):
        if isinstance(row, dict):
            failed += 1
            print(f"{row['game']}: {row['error'].strip().splitlines()[-1]}", flush=True)
        else:
            told[job[0]]["games"].append(row)
        if done % 200 == 0 or done == len(jobs):
            for arena in {j[0] for j in jobs[max(0, done - 200): done]}:
                write(out / f"{arena}.json", told[arena])
            print(f"{done} of {len(jobs)}", flush=True)
    print(f"{failed} games failed" if failed else "every game was played")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
