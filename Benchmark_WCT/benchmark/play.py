#!/usr/bin/env python3
"""Games of RobotWCT: two Unitree G1 robots in the WCT arena, each steered by a player.

    python benchmark/play.py --match rules,echo --seeds 2 --out runs/first
    python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 8 --out runs/mine
    python benchmark/play.py --match rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out runs/cerebellums
    python benchmark/play.py --replay records/match1_wct_arena --out runs/replay [--games g34_sonnet_vs_opus_seed5]

A game: the arena with its boundary walls (--arena; by default the 12 m WCT Quad in its present version,
arena/wct_quad_v4_walls.xml), the chaser at the arena's start, 30 s, and an answer from each brain every 0.5 s of
simulated time.  Matches 1 and 2 were played in version 3 of that arena (--arena quad), from the Starter Plate; a
replay plays every record in the arena it names.  The simulation waits for both answers, so
how long a brain thinks changes nothing but what it decides; with --clock N it does not wait: every N tokens that a
brain writes, thinking included, take one second of the game.  With --line-margin M the driver plans the ways and
goals of both robots off the boundary line, which it does not do by itself.  Unless told otherwise both robots run under the
low-level controller of match 1: the policy in policy/ with the crossings its driver has proven
(data/wct_moves_robust_s2/doors.json).

Players (--match names them; a name of --player gives its kind, the names below need none):
  rules              the fixed rules of humanoid/agents.py; they know where both robots are, in either track
  search             solves the chase on the map and follows the best line of play (humanoid/search.py); no model
  still, wander      know nothing of the game: one stands where it is, one goes from one random place to the next
  echo               the same rules, but through the text a language model gets and the parsing of its reply
  seeker             --track rgb: looks for the other robot's colour in the picture (benchmark/seeker.py)
  NAME=command:CMD   a program of your own that gets what its track gives and answers (benchmark/players.py)

Low-level controllers (cerebellums).  Every competitor of --match is BRAIN or BRAIN@CEREBELLUM.  With @ it runs under
the named low-level controller, so the two robots of a game can run under different ones: a match such as
`rules@moves-robust-s2,rules@walls-clean-s4` compares two of them under the same brain, and
`mine@moves-robust-s2,mine@walls-clean-s4` does it under yours.  Without @ a competitor runs under the default one
(--policy).  The names are those of leaderboard.json (`cerebellums`, the field `play`):
  moves-robust-s2    the policy in policy/, which played match 1 (the default)
  walls-clean-s4     the policy in policies/wct_walls_clean_s4/, which played match 2
  released           Super Visual Mimic's own policy, as its authors released it
`--cerebellum NAME=POLICY_DIR,MOVES.json,DOORS.json` adds one of your own for this run; it must turn on the spot.

Tracks (--track): `global`, the default: a brain is told where both robots are and gets the map (brief.py).  `rgb`: a
brain gets only the picture from its robot's own camera and answers in its robot's own frame (rgb.py).

--replay plays the games of a recorded match again from the replies its players gave, with no model and no network,
and checks that the simulation shows every player exactly what it saw then, and gives the same outcome and the same
states.  On x86-64 Linux with the versions of requirements.txt the replay is exact; elsewhere floating point may
differ, and the first decision where it does is reported.

Into OUT, for every game: <label>.result.json, <label>.decisions.jsonl, and <label>.npz with the states at 25 a second;
then match.md, the tables of benchmark/analyse.py, and wct.mjb, the model the games were played in (for film.py).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "humanoid"), str(HERE)]

# name -> its file in arena/, with the boundary walls
ARENAS = {"quad12": "wct_quad_v4_walls", "quad8": "wct_quad8_walls", "wct2021": "wct_2021_walls", "wct2017": "wct_2017_walls",
          "wct2016": "wct_2016_walls", "kabaddi": "kabaddi_court_walls", "khokho": "khokho_court_walls",
          "wct2026": "wct_2026_walls",
          "flight2018": "flight2018_walls",
          "meetup13": "wct_meetup13_walls",
          "wct2015": "wct_2015_walls",
          "parkour": "parkour_park_walls", "rmua2022": "rmua_2022_walls", "quad": "wct_quad_walls"}
CAMERA_TRACK = ("quad12", "quad")                             # where the onboard RGB camera track is played so far
ARENA = ROOT / "arena" / "wct_quad_walls.xml"                 # the arena of matches 1 and 2: quad
ENTRIES = ROOT / "leaderboard.json"                           # its `cerebellums`: the low-level controllers by name
DEFAULT = "moves-robust-s2"                                   # the one that played match 1: policy/
RULES = "game_rules_vs_rules_plate_30s_{arena}.json"          # beside a controller's doors.json: the fixed rules under it
ASSETS = ROOT / "third_party" / "svm" / "assets"


def cerebellum(name, policy, moves, doors, spot_turns):
    """A low-level controller as a game needs it: its policy (None: the released one), its measured moves and the
    crossings its driver has proven, and whether it turns on the spot."""
    return {"name": name, "policy": None if policy is None else str(policy), "moves": str(moves), "doors": str(doors),
            "spot_turns": bool(spot_turns)}


def registered(arena="quad"):
    """The low-level controllers of leaderboard.json, by the names they play under, with what was measured of each in
    one arena: in its data folder for the full arena, in a folder of the arena's name below it for another."""
    found = {}
    for entry in json.loads(ENTRIES.read_text())["cerebellums"].values():
        data = ROOT / entry["data"] if arena == "quad" else ROOT / entry["data"] / arena
        found[entry["play"]] = cerebellum(entry["play"], ROOT / entry["policy"] if entry["policy"] else None,
                                          data / "moves.json", data / "doors.json", entry["spot_turns"])
    return found


def recorded_under(told, given):
    """The low-level controller a recorded game names (`told`: what kept() wrote of it): the one given for its name with
    --cerebellum, else the files the record names, which lie in this folder unless they were the player's own."""
    if told["name"] in given:
        return given[told["name"]]
    here = lambda path: str(ROOT / path) if not Path(path).is_absolute() and (ROOT / path).exists() else path
    side = cerebellum(told["name"], None if told["policy"] == "released" else here(told["policy"]), here(told["moves"]),
                      here(told["doors"]), told["spot_turns"])
    if told.get("pace") is not None:                        # a stand-in for a person (humanoid/person.py)
        side["pace"] = told["pace"]
    lost = [path for path in (side["policy"], side["moves"], side["doors"]) if path is not None and not Path(path).exists()]
    if lost:
        raise FileNotFoundError(f"the low-level controller `{told['name']}` of the record is not here ({', '.join(lost)}): "
                                f"give --cerebellum {told['name']}=POLICY_DIR,MOVES.json,DOORS.json")
    return side


NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,31}")         # player names become part of file names: no _ . / or spaces
FPS = 25


def label_of(index, chaser, evader, seed):
    return f"g{index:02d}_{chaser}_vs_{evader}_seed{seed}"


OWN = ("rules", "search", "still", "wander")                          # brains of humanoid/game.py that see the state itself


def round_robin(names, seeds, first=0):
    """Every pair, each way, on the same seeds, `first` and on: (chaser, evader, seed), in the order of match 1: seed by seed (so that a
    stopped match is still balanced), and within a seed pair by pair, each way.  Numbered from 0 by the caller."""
    games = [(a, b, seed) for i, one in enumerate(names) for two in names[i + 1:] for a, b in ((one, two), (two, one))
             for seed in range(first, first + seeds)]
    return sorted(games, key=lambda game: game[2])


def named(path):
    """How a file given on the command line is recorded: relative to this folder if it lies inside it."""
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def pace_of(clock, brains):
    """The clock of one game: a number for both robots, or {robot: tokens a second} by the brains' names, None for one that has none
    (it writes no tokens).  A record already has it by robot."""
    if not isinstance(clock, dict) or set(clock) == {"chaser", "evader"}:
        return clock
    return {role: clock.get(name) for role, name in brains.items()}


def game_job(job):
    """Play one game and write what became of it; returns its result."""
    import brief
    import game
    import llm
    import players
    import rgb
    import seeker
    import svm
    out, label, index, chaser, evader, seed, kinds, recorded, settings, entry = job
    out, rows, track, sides = Path(out), {}, settings["track"], entry["cerebellum"]
    if recorded:
        track = json.loads((Path(recorded) / f"{label}.result.json").read_text()).get("track", "global")
        for line in open(Path(recorded) / f"{label}.decisions.jsonl"):
            row = json.loads(line)
            rows.setdefault(row["player"], []).append(row)
    programs, made = [], {}
    told = lambda context: {"arena": context["arena_name"], **{key: context[key] for key in ("same_controller", "person", "clock")}}   # for the rules' text

    def register(role, lens):
        name = entry["brain"][role]
        kind = kinds.get(name, name)
        pictures = out / "pictures" / label if settings["keep_pictures"] else None
        eyes = lambda reply, context: rgb.RgbPlayer(reply, role, context["seconds"], context["world"], lens, keep=pictures,
                                                    arena=context["arena_name"])
        if recorded and "shown" in rows[role][0]:           # it played from pictures
            make = lambda floor, rng, context: rgb.ReplayedRgb(rows[role], role, context["seconds"], context["world"], lens,
                                                               arena=context["arena_name"])
        elif recorded:
            make = lambda floor, rng, context: players.Replayed(rows[role], role, context["seconds"], context["arena"], floor,
                                                                **told(context))
        elif kind in OWN or kind == "person":                # a person decides for itself (humanoid/person.py)
            return kind
        elif kind == "echo" and track == "global":
            make = lambda floor, rng, context: brief.BriefPlayer(llm.Echo(role, floor, rng), role, context["seconds"],
                                                                 context["arena"], floor, **told(context))
        elif kind == "seeker" and track == "rgb":
            make = lambda floor, rng, context: eyes(seeker.Seeker(role), context)
        elif kind.startswith("command:"):
            def make(floor, rng, context):
                programs.append(players.Command(kind.removeprefix("command:"), role))
                if track == "rgb":
                    return eyes(programs[-1], context)
                return brief.BriefPlayer(programs[-1], role, context["seconds"], context["arena"], floor, **told(context))
        else:
            raise ValueError(f"player {name}: no kind {kind!r} in the track {track}")

        def remembered(floor, rng, context):
            made[role] = make(floor, rng, context)
            return made[role]
        key = f"{label}:{role}"
        game.PLAYERS[key] = {role: remembered}
        return key

    one = sides["chaser"] == sides["evader"]                 # both robots under the same low-level controller
    kept = lambda c: {"name": c["name"], "policy": named(c["policy"]) or "released", "moves": named(c["moves"]),
                      "doors": named(c["doors"]), "spot_turns": c["spot_turns"],
                      **({"pace": c["pace"]} if c.get("pace") is not None else {})}
    result = {"label": label, "field": "wct", "track": track, "index": index, "chaser": chaser, "evader": evader, "seed": seed,
              "brief": 2 if track == "global" else None, "arena": Path(settings["arena"]).stem,
              **({"clock": pace_of(settings["clock"], entry["brain"])} if settings.get("clock") else {}),
              **({"line_margin": settings["line_margin"]} if settings.get("line_margin") is not None else {}),
              "policy": kept(sides["chaser"])["policy"] if one else None, "doors": kept(sides["chaser"])["doors"] if one else None,
              "brain": entry["brain"], "cerebellum": {role: kept(side) for role, side in sides.items()}, "trials": {}}
    try:
        loaded = {}
        for side in sides.values():                          # one policy is loaded once, whoever runs under it
            if side["policy"] not in loaded:
                loaded[side["policy"]] = svm.Release(settings["assets"], side["policy"])
        each = lambda key: {role: sides[role][key] for role in (game.CHASER, game.EVADER)}
        release = {role: loaded[sides[role]["policy"]] for role in (game.CHASER, game.EVADER)}
        lens = release[game.CHASER].meta["camera"]
        roles = {game.CHASER: register(game.CHASER, lens), game.EVADER: register(game.EVADER, lens)}
        summary, world, states, decisions = game.play(release, each("moves"), seed, roles, "plate", 0.30, settings["seconds"],
                                                      spot_turns=each("spot_turns"), arena=settings["arena"],
                                                      proven=each("doors"),
                                                      pace={role: sides[role].get("pace") for role in sides},
                                                      clock=result.get("clock"), line_margin=result.get("line_margin"))
        for role, player in made.items():                   # what a brain of the camera track was given, turn by turn
            if hasattr(player, "shown"):
                for row, shown in zip([r for r in decisions if r["player"] == role], player.shown, strict=True):
                    row["shown"] = shown
        summary["players"] = {"chaser": chaser, "evader": evader}
        result["summary"], result["states_sha256"] = summary, digest(states)
        if not (out / "wct.mjb").exists():                  # the model the games were played in, the same for all: for film.py
            import mujoco
            part = out / f".wct.{os.getpid()}.mjb"
            mujoco.mj_saveModel(world.model, str(part))
            os.replace(part, out / "wct.mjb")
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


def game_apart(job):
    """game_job in a process of its own.  If that process is killed (out of memory, a limit of the machine) only its game is lost, and
    said to be; a multiprocessing.Pool would put a new process in its place and wait for the lost game for ever."""
    with concurrent.futures.ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        try:
            return pool.submit(game_job, job).result()
        except concurrent.futures.process.BrokenProcessPool:
            return {"label": job[1], "error": "not finished: the process of this game was killed or crashed (out of memory, or a limit "
                                              "of this machine on long or busy processes?)"}


def digest(states):
    """The SHA-256 of the states as the .npz holds them: a record without its .npz can still say whether a replay is exact."""
    return hashlib.sha256(states.astype("<f4").tobytes()).hexdigest()


def compare(recorded, label, summary, states):
    """What is the same as in the record: outcome, seconds, and every state."""
    whole = json.loads((recorded / f"{label}.result.json").read_text())
    record = whole["summary"]
    same = {"outcome": summary["outcome"] == record["outcome"], "seconds": summary["seconds"] == record["seconds"]}
    saved = recorded / f"{label}.npz"
    if not saved.exists() and whole.get("states_sha256"):     # a record that keeps the sum of its states and not the states
        same["states"] = "identical" if digest(states) == whole["states_sha256"] else "differ (the record holds only their SHA-256)"
    elif not saved.exists():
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
    parser.add_argument("--match", help="competitors of a round robin, comma separated: every pair, each way, on the same "
                        "seeds; each is BRAIN or BRAIN@CEREBELLUM")
    parser.add_argument("--cerebellum", action="append", default=[], help="NAME=POLICY_DIR,MOVES.json,DOORS.json: a low-level "
                        "controller of your own, to name after @ or for --policy (it must turn on the spot)")
    parser.add_argument("--player", action="append", default=[], help="NAME=KIND, for example mine=command:'python my.py'")
    parser.add_argument("--seeds", type=int, default=8, help="games of every pair and way")
    parser.add_argument("--from-seed", type=int, default=0, help="the first seed; from 1000 on the evader starts anywhere on the "
                        "floor, drawn by the seed, and not at one of the arena's own few places")
    parser.add_argument("--replay", help="a folder of recorded games (records/match1_wct_arena): play them again")
    parser.add_argument("--games", default="", help="with --replay: only these labels, comma separated")
    parser.add_argument("--assets", default=str(ASSETS), help="the files of humanoid/fetch_svm.py (third_party/svm/assets)")
    parser.add_argument("--policy", default=DEFAULT, help="the low-level controller of every competitor without @: a name "
                        f"(default {DEFAULT}; --policy released for the policy of Super Visual Mimic itself), or a policy "
                        "directory (policy.onnx and meta.json) of a policy that turns on the spot (commands 12 and 13), with "
                        "--moves and --doors")
    parser.add_argument("--doors", help="doors.json measured for the policy of --policy (humanoid/doors.py)")
    parser.add_argument("--moves", help="moves.json measured for the policy of --policy (humanoid/moves.py)")
    parser.add_argument("--arena", default="quad12", help=f"the arena: {', '.join(ARENAS)} (default quad12, World Chase Tag's "
                        "12 m arena, version 4; quad8 is its 8 m arena, wct2021 the garden arena of its Backyard Flight Club of "
                        "2021, wct2017 the arena of World Chase Tag 2 of 2017, wct2016 the arena of its first championship of "
                        "2016, "
                        "wct2026 the 12 m Quad as it stood at the championship of 2026, "
                        "flight2018 the Blacklist Flight Club of 2018, "
                        "meetup13 the same gym at Meetup 13 of 2016, "
                        "wct2015 the parkour gym of Ultimate Tag at The Chainstore of 2015, "
                        "kabaddi and khokho are the courts of those two tag sports, parkour a parkour park, rmua2022 the "
                        "RoboMaster 2022 University AI Challenge Battlefield; quad is "
                        "version 3 of the 12 m arena, superseded and kept for its records), each with its boundary walls")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--track", choices=("global", "rgb"), default="global", help="what a brain is given: where both robots "
                        "are and the map (global), or only the picture from its robot's own camera (rgb)")
    parser.add_argument("--clock", help="the game does not wait for the brains: this many tokens, thinking included, take a second of "
                        "it.  One number for all, or NAME=NUMBER,NAME=NUMBER for brains with a speed of their own, for example what "
                        "each writes in a second on the same computer (default: it waits)")
    parser.add_argument("--line-margin", type=float, help="metres: plan both robots' ways and goals off the boundary line, which "
                        "then counts as an obstacle that begins so far inside it, for example 0.15 (default: the line takes no room)")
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
    if args.arena not in ARENAS:
        parser.error(f"--arena: one of {', '.join(ARENAS)}")
    if args.track == "rgb" and args.arena not in CAMERA_TRACK and not args.replay:
        parser.error("--track rgb is played only in World Chase Tag's 12 m arena so far (--arena quad12)")
    clock = None
    if args.clock is not None:
        try:
            clock = {n: float(v) for n, v in (part.split("=") for part in args.clock.split(","))} if "=" in args.clock else float(args.clock)
        except ValueError:
            clock = -1.0
        if min(clock.values() if isinstance(clock, dict) else [clock]) <= 0 or args.track == "rgb" or args.replay:
            parser.error("--clock is a number of tokens a second, or NAME=NUMBER,..., for --match in the global track; a replay takes it "
                         "from its record")
    if args.line_margin is not None and (args.replay or not 0 <= args.line_margin < math.inf):
        parser.error("--line-margin is a number of metres, 0 or more, for --match; a replay takes it from its record")
    settings = {"assets": args.assets, "track": args.track, "keep_pictures": args.keep_pictures,
                "arena": str(ROOT / "arena" / f"{ARENAS[args.arena]}.xml"), "seconds": args.seconds, "clock": clock,
                "line_margin": args.line_margin}
    registry, given = registered(args.arena), {}
    for spec in args.cerebellum:
        name, _, files = spec.partition("=")
        if not NAME.fullmatch(name) or len(files.split(",")) != 3 or name in registry or name in given:
            parser.error(f"--cerebellum NAME=POLICY_DIR,MOVES.json,DOORS.json, with a name of its own (taken: {', '.join(registry)})")
        folder, moves, doors = files.split(",")
        lost = [path for path in (Path(folder) / "policy.onnx", Path(folder) / "meta.json", Path(moves), Path(doors)) if not path.is_file()]
        if lost:
            parser.error(f"--cerebellum {name}: no {', '.join(map(str, lost))}")
        given[name] = cerebellum(name, folder, moves, doors, True)
    registry.update(given)
    if args.policy in registry:                               # the default low-level controller: for those without @
        default = dict(registry[args.policy])                 # its own measurements unless others are given
        default.update({key: value for key, value in (("moves", args.moves), ("doors", args.doors)) if value})
    elif not (Path(args.policy) / "policy.onnx").is_file():
        parser.error(f"--policy {args.policy}: neither a low-level controller by name ({', '.join(registry)}) nor a "
                     "directory with policy.onnx")
    elif not (args.moves and args.doors):
        parser.error("--policy with a directory needs --moves and --doors, measured for that policy (humanoid/moves.py, "
                     "humanoid/doors.py)")
    else:
        default = cerebellum(Path(args.policy).resolve().name, args.policy, args.moves, args.doors, True)
    kinds = dict(spec.split("=", 1) for spec in args.player)

    def default_in(stem):
        """The default low-level controller for a record that names none, with what was measured of it in the arena the
        record names (`stem`: that arena's file): a record is replayed where it was played, whatever --arena says."""
        key = next((k for k, file in ARENAS.items() if file == stem), args.arena)
        if key == args.arena or args.moves or args.doors or args.policy not in registered(key):
            return default
        return dict(registered(key)[args.policy])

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
            told = r.get("cerebellum") or {}                # the low-level controllers the record names; else the default
            try:
                entry = {"brain": r.get("brain") or {"chaser": r["chaser"], "evader": r["evader"]},
                         "cerebellum": {role: recorded_under(told[role], given) if role in told
                                        else default_in(r.get("arena", ARENA.stem)) for role in ("chaser", "evader")}}
            except FileNotFoundError as error:
                parser.error(f"{f.name}: {error}")
            field = ROOT / "arena" / f"{r.get('arena', ARENA.stem)}.xml"     # the arena the record names
            if not field.is_file():
                parser.error(f"{f.name}: no arena {field.name} in arena/")
            jobs.append((str(out), r["label"], int(r["index"]), r["chaser"], r["evader"], int(r["seed"]), {}, args.replay,
                         dict(settings, arena=str(field), clock=r.get("clock"), line_margin=r.get("line_margin")), entry))
        missing = chosen - {job[1] for job in jobs}
        if missing:
            parser.error(f"not in {args.replay}: {', '.join(sorted(missing))}")
        if not jobs:
            parser.error(f"no recorded games in {args.replay}")
    elif args.match:
        entered = {}                                        # name in the records -> its brain and its low-level controller
        for spec in args.match.split(","):
            brain, at, under = spec.partition("@")
            if not NAME.fullmatch(brain) or (at and under not in registry):
                parser.error(f"--match {spec}: BRAIN or BRAIN@CEREBELLUM, names of letters, digits and hyphens; "
                             f"low-level controllers: {', '.join(registry)}")
            entered[f"{brain}-on-{under}" if at else brain] = {"brain": brain, "cerebellum": registry[under] if at else default}
        for side in {e["cerebellum"]["name"]: e["cerebellum"] for e in entered.values()}.values():
            lost = [path for path in (side["moves"], side["doors"]) if not Path(path).is_file()]
            if lost:
                parser.error(f"the low-level controller `{side['name']}` has no measurements for the arena {args.arena} "
                             f"({', '.join(lost)}): measure it there with humanoid/moves.py and humanoid/doors.py")
        names = list(entered)
        if len(names) < 2 or len(names) != len(args.match.split(",")):
            parser.error("--match needs two or more different competitors")
        if args.seeds < 1 or args.from_seed < 0:
            parser.error("--seeds must be at least 1, and --from-seed not negative")
        given = OWN + (("echo",) if args.track == "global" else ("seeker",))
        unknown = sorted({e["brain"] for e in entered.values() if e["brain"] not in given and e["brain"] not in kinds})
        if unknown:
            parser.error(f"say what kind of player {', '.join(unknown)} is: --player NAME=command:CMD")
        if isinstance(clock, dict):                          # everybody who may write tokens needs a speed, and nobody else has one
            brains = {e["brain"] for e in entered.values()}
            wrong = sorted((set(clock) - brains) | {b for b in brains - set(clock) if kinds.get(b, "").startswith("command:")})
            if wrong:
                parser.error(f"--clock: a speed for every program of --player in the match and for nobody else (see {', '.join(wrong)})")
        jobs = [(str(out), label_of(i, c, e, s), i, c, e, s, kinds, None, settings,
                 {"brain": {"chaser": entered[c]["brain"], "evader": entered[e]["brain"]},
                  "cerebellum": {"chaser": entered[c]["cerebellum"], "evader": entered[e]["cerebellum"]}})
                for i, (c, e, s) in enumerate(round_robin(names, args.seeds, args.from_seed))]
    else:
        parser.error("give --match or --replay")
    with concurrent.futures.ThreadPoolExecutor(max(1, min(args.workers, len(jobs)))) as pool:
        results = list(pool.map(game_apart, jobs))
    failed = [r for r in results if "error" in r]
    for r in results:
        s = r.get("summary", {})
        state = r["error"].splitlines()[-1] if "error" in r else f"{s['outcome']} at {s['seconds']:.2f} s"
        if "replay" in r:
            state += "  replay: " + ("exact" if r["replay"]["exact"] else json.dumps(r["replay"]))
        print(f"{r['label']:34s} {state}")
    analysed = True
    if len(failed) < len(results):
        doors = {side["doors"] for job in jobs for side in job[9]["cerebellum"].values()}
        fields = {Path(job[8]["arena"]).stem for job in jobs}
        beside = Path(next(iter(doors))).parent / RULES.format(arena=next(iter(fields)))      # one controller and one arena for
        alike = args.seconds == 30.0 and all(job[8]["line_margin"] is None for job in jobs)                       # all, and played
        rules = ["--rules", str(beside)] if len(doors) == len(fields) == 1 and beside.is_file() and alike else []    # as those games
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
