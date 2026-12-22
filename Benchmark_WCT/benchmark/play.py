#!/usr/bin/env python3
"""Games of Benchmark_WCT: two Unitree G1 robots in the WCT arena, each steered by a player.

    python benchmark/play.py --match rules,echo --seeds 2 --out runs/first
    python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 8 --out runs/mine
    python benchmark/play.py --replay records/match1_wct_arena --out runs/replay [--games g34_sonnet_vs_opus_seed5]

A game is a game of match 1: the arena with its boundary walls (arena/wct_quad_walls.xml), the policy in policy/ at the
controls of both robots, the crossings its driver has proven (data/wct_moves_robust_s2/doors.json), the chaser on the
Starter Plate, 30 s, and an answer from each player every 0.5 s of simulated time.  The simulation waits for both
answers, so how long a player thinks changes nothing but what it decides.

Players (--match names them; a name of --player gives its kind, the names rules, echo and seeker need none):
  rules              the fixed rules of humanoid/agents.py; they know where both robots are, in either track
  echo               the same rules, but through the text a language model gets and the parsing of its reply
  seeker             --track rgb: looks for the other robot's colour in the picture (benchmark/seeker.py)
  NAME=command:CMD   a program of your own that gets what its track gives and answers (benchmark/players.py)

Tracks (--track): `global`, the default: a brain is told where both robots are and gets the map (brief.py).  `rgb`: a
brain gets only the picture from its robot's own camera and answers in its robot's own frame (rgb.py).

--replay plays the games of a recorded match again from the replies its players gave, with no model and no network,
and checks that the simulation shows every player exactly what it saw then, and gives the same outcome and the same
states.  On x86-64 Linux with the versions of requirements.txt the replay is exact; elsewhere floating point may
differ, and the first decision where it does is reported.

Into OUT, for every game: <label>.result.json, <label>.decisions.jsonl, and <label>.npz with the states at 25 a second;
then match.md, the tables of benchmark/analyse.py.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "humanoid"), str(HERE)]

ARENA = ROOT / "arena" / "wct_quad_walls.xml"
POLICY = ROOT / "policy"
DOORS = ROOT / "data" / "wct_moves_robust_s2" / "doors.json"
MOVES = ROOT / "data" / "wct_moves_robust_s2" / "moves.json"
RULES = ROOT / "data" / "wct_moves_robust_s2" / "game_rules_vs_rules_plate_30s_wct_quad_walls.json"
RELEASED = ROOT / "data" / "released_policy"                  # the same measurements for Super Visual Mimic's own policy
ASSETS = ROOT / "third_party" / "svm" / "assets"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,31}")         # player names become part of file names: no _ . / or spaces
FPS = 25


def label_of(index, chaser, evader, seed):
    return f"g{index:02d}_{chaser}_vs_{evader}_seed{seed}"


def round_robin(names, seeds):
    """Every pair, each way, on the same seeds: (chaser, evader, seed), in the order of match 1: seed by seed (so that a
    stopped match is still balanced), and within a seed pair by pair, each way.  Numbered from 0 by the caller."""
    games = [(a, b, seed) for i, one in enumerate(names) for two in names[i + 1:] for a, b in ((one, two), (two, one))
             for seed in range(seeds)]
    return sorted(games, key=lambda game: game[2])


def named(path):
    """How a file given on the command line is recorded: relative to this folder if it lies inside it."""
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def game_job(job):
    """Play one game and write what became of it; returns its result."""
    import brief
    import game
    import llm
    import players
    import rgb
    import seeker
    import svm
    out, label, index, chaser, evader, seed, kinds, recorded, settings = job
    out, rows, track = Path(out), {}, settings["track"]
    if recorded:
        track = json.loads((Path(recorded) / f"{label}.result.json").read_text()).get("track", "global")
        for line in open(Path(recorded) / f"{label}.decisions.jsonl"):
            row = json.loads(line)
            rows.setdefault(row["player"], []).append(row)
    programs, made = [], {}

    def register(role, name, lens):
        kind = kinds.get(name, name)
        pictures = out / "pictures" / label if settings["keep_pictures"] else None
        eyes = lambda reply, context: rgb.RgbPlayer(reply, role, context["seconds"], context["world"], lens, keep=pictures)
        if recorded and "shown" in rows[role][0]:           # it played from pictures
            make = lambda floor, rng, context: rgb.ReplayedRgb(rows[role], role, context["seconds"], context["world"], lens)
        elif recorded:
            make = lambda floor, rng, context: players.Replayed(rows[role], role, context["seconds"], context["arena"], floor)
        elif kind == "rules":
            return "rules"
        elif kind == "echo" and track == "global":
            make = lambda floor, rng, context: brief.BriefPlayer(llm.Echo(role, floor, rng), role, context["seconds"],
                                                                 context["arena"], floor)
        elif kind == "seeker" and track == "rgb":
            make = lambda floor, rng, context: eyes(seeker.Seeker(role), context)
        elif kind.startswith("command:"):
            def make(floor, rng, context):
                programs.append(players.Command(kind.removeprefix("command:"), role))
                if track == "rgb":
                    return eyes(programs[-1], context)
                return brief.BriefPlayer(programs[-1], role, context["seconds"], context["arena"], floor)
        else:
            raise ValueError(f"player {name}: no kind {kind!r} in the track {track}")

        def remembered(floor, rng, context):
            made[role] = make(floor, rng, context)
            return made[role]
        key = f"{label}:{role}"
        game.PLAYERS[key] = {role: remembered}
        return key

    result = {"label": label, "field": "wct", "track": track, "index": index, "chaser": chaser, "evader": evader, "seed": seed,
              "brief": 2 if track == "global" else None, "arena": Path(settings["arena"]).stem,
              "policy": named(settings["policy"]) or "released", "doors": named(settings["doors"]), "trials": {}}
    try:
        release = svm.Release(settings["assets"], settings["policy"])
        lens = release.meta["camera"]
        roles = {game.CHASER: register(game.CHASER, chaser, lens), game.EVADER: register(game.EVADER, evader, lens)}
        summary, world, states, decisions = game.play(release, settings["moves"], seed, roles, "plate", 0.30, settings["seconds"],
                                                      spot_turns=settings["spot_turns"], arena=settings["arena"],
                                                      proven=settings["doors"])
        for role, player in made.items():                   # what a brain of the camera track was given, turn by turn
            if hasattr(player, "shown"):
                for row, shown in zip([r for r in decisions if r["player"] == role], player.shown, strict=True):
                    row["shown"] = shown
        summary["players"] = {"chaser": chaser, "evader": evader}
        result["summary"] = summary
        np.savez_compressed(out / f"{label}.npz", qpos=states.astype(np.float32), fps=25)
        with open(out / f"{label}.decisions.jsonl", "w") as file:
            for row in decisions:
                file.write(json.dumps(row) + "\n")
        if recorded:
            result["replay"] = compare(Path(recorded), label, summary, states)
    except Exception as error:                            # noqa: BLE001 - a failed game is reported, the others go on
        result["error"] = f"{type(error).__name__}: {error}" if type(error).__name__ == "Diverged" else traceback.format_exc()
    finally:
        for program in programs:
            program.close()
    if recorded:
        result["trials"] = json.loads((Path(recorded) / f"{label}.result.json").read_text()).get("trials", {})
    (out / f"{label}.result.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def compare(recorded, label, summary, states):
    """What is the same as in the record: outcome, seconds, and every state."""
    record = json.loads((recorded / f"{label}.result.json").read_text())["summary"]
    same = {"outcome": summary["outcome"] == record["outcome"], "seconds": summary["seconds"] == record["seconds"]}
    saved = recorded / f"{label}.npz"
    if not saved.exists():
        same["states"] = "not in the record"                  # nothing to compare: not counted as exact
    else:
        with np.load(saved) as record_file:
            fps = int(record_file["fps"]) if "fps" in record_file.files else None
            before = record_file["qpos"] if "qpos" in record_file.files else None
        now = states.astype(np.float32)
        if before is None or fps != FPS:
            same["states"] = f"the record holds no states at {FPS} a second (qpos {before is not None}, fps {fps})"
        elif before.shape != now.shape:
            same["states"] = f"{now.shape} states here, {before.shape} in the record"
        elif not (np.isfinite(before).all() and np.isfinite(now).all()):
            same["states"] = "not finite: " + ("in the record" if not np.isfinite(before).all() else "here")
        elif not np.array_equal(before, now):
            differ = np.flatnonzero((before != now).any(axis=1))
            same["states"] = f"differ from state {differ[0]} on, by up to {np.abs(before - now).max():.3g}"
        else:
            same["states"] = "identical"
    same["exact"] = same["outcome"] and same["seconds"] and same["states"] == "identical"
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 2)[2],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--match", help="players of a round robin, comma separated: every pair, each way, on the same seeds")
    parser.add_argument("--player", action="append", default=[], help="NAME=KIND, for example mine=command:'python my.py'")
    parser.add_argument("--seeds", type=int, default=8, help="games of every pair and way")
    parser.add_argument("--replay", help="a folder of recorded games (records/match1_wct_arena): play them again")
    parser.add_argument("--games", default="", help="with --replay: only these labels, comma separated")
    parser.add_argument("--assets", default=str(ASSETS), help="the files of humanoid/fetch_svm.py (third_party/svm/assets)")
    parser.add_argument("--policy", default=str(POLICY), help="a policy directory (policy.onnx and meta.json) of a policy "
                        "that turns on the spot (commands 12 and 13), as policy/ does; --policy released for the policy of "
                        "Super Visual Mimic itself, which does not, with its moves and doors of data/released_policy")
    parser.add_argument("--doors", default=str(DOORS), help="doors.json measured for that policy (humanoid/doors.py)")
    parser.add_argument("--moves", default=str(MOVES), help="moves.json measured for that policy (humanoid/moves.py)")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--track", choices=("global", "rgb"), default="global", help="what a brain is given: where both robots "
                        "are and the map (global), or only the picture from its robot's own camera (rgb)")
    parser.add_argument("--keep-pictures", action="store_true", help="--track rgb: write every picture a brain got to OUT/pictures")
    parser.add_argument("--workers", type=int, default=4, help="games at a time")
    args = parser.parse_args()
    if not (Path(args.assets) / "model.mjb").is_file():
        parser.error(f"no Super Visual Mimic files in {args.assets}: run python humanoid/fetch_svm.py first")
    out = Path(args.out)
    if any(out.glob("g*.result.json")) or (out / "match.md").exists():
        parser.error(f"{out} already holds games; give a new folder, so that no games are mixed or overwritten")
    if args.replay:
        here, there = out.resolve(), Path(args.replay).resolve()
        if here == there or there in here.parents or here in there.parents:
            parser.error("--out must lie outside the recorded games of --replay, which it would overwrite")
    out.mkdir(parents=True, exist_ok=True)
    released = args.policy == "released"
    if released:                                          # its own measurements unless others are given
        args.doors = str(RELEASED / "doors.json") if args.doors == str(DOORS) else args.doors
        args.moves = str(RELEASED / "moves.json") if args.moves == str(MOVES) else args.moves
    settings = {"assets": args.assets, "policy": None if released else args.policy, "doors": args.doors, "moves": args.moves,
                "spot_turns": not released, "track": args.track, "keep_pictures": args.keep_pictures,
                "arena": str(ARENA), "seconds": args.seconds}
    kinds = dict(spec.split("=", 1) for spec in args.player)
    if args.replay:
        chosen = set(filter(None, args.games.split(",")))
        jobs = []
        for f in sorted(Path(args.replay).glob("g*_vs_*_seed*.result.json")):
            r = json.loads(f.read_text())
            if r.get("label") != f.name.removesuffix(".result.json") or \
                    r["label"] != label_of(int(r["index"]), r["chaser"], r["evader"], int(r["seed"])):
                parser.error(f"{f}: its label does not match its file name or its game")
            if chosen and r["label"] not in chosen:
                continue
            jobs.append((str(out), r["label"], int(r["index"]), r["chaser"], r["evader"], int(r["seed"]), {}, args.replay, settings))
        missing = chosen - {job[1] for job in jobs}
        if missing:
            parser.error(f"not in {args.replay}: {', '.join(sorted(missing))}")
        if not jobs:
            parser.error(f"no recorded games in {args.replay}")
    elif args.match:
        names = args.match.split(",")
        if len(names) < 2 or len(set(names)) != len(names) or not all(NAME.fullmatch(n) for n in names):
            parser.error("--match needs two or more different names of letters, digits and hyphens")
        if args.seeds < 1:
            parser.error("--seeds must be at least 1")
        given = ("rules", "echo") if args.track == "global" else ("rules", "seeker")
        unknown = [n for n in names if n not in given and n not in kinds]
        if unknown:
            parser.error(f"say what kind of player {', '.join(unknown)} is: --player NAME=command:CMD")
        jobs = [(str(out), label_of(i, c, e, s), i, c, e, s, kinds, None, settings)
                for i, (c, e, s) in enumerate(round_robin(names, args.seeds))]
    else:
        parser.error("give --match or --replay")
    with multiprocessing.get_context("spawn").Pool(max(1, min(args.workers, len(jobs)))) as pool:
        results = pool.map(game_job, jobs, chunksize=1)
    failed = [r for r in results if "error" in r]
    for r in results:
        s = r.get("summary", {})
        state = r["error"].splitlines()[-1] if "error" in r else f"{s['outcome']} at {s['seconds']:.2f} s"
        if "replay" in r:
            state += "  replay: " + ("exact" if r["replay"]["exact"] else json.dumps(r["replay"]))
        print(f"{r['label']:34s} {state}")
    analysed = True
    if len(failed) < len(results):
        default = (named(args.policy), named(args.doors)) == (named(POLICY), named(DOORS))
        rules = ["--rules", str(RULES)] if default and args.seconds == 30.0 else []      # the fixed rules of this policy
        tables = subprocess.run([sys.executable, str(HERE / "analyse.py"), str(out), *rules], capture_output=True, text=True)
        analysed = tables.returncode == 0
        (out / "match.md").write_text(tables.stdout)
        print(f"\n{tables.stdout}")
        if not analysed:
            print(f"analyse.py failed (exit {tables.returncode}):\n{tables.stderr}")
    if args.replay:
        exact = sum(r.get("replay", {}).get("exact", False) for r in results)
        print(f"replayed {len(results)} games: {exact} exactly as recorded")
        return 0 if exact == len(results) and analysed else 1
    return 1 if failed or not analysed else 0


if __name__ == "__main__":
    sys.exit(main())
