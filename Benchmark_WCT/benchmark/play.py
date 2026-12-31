#!/usr/bin/env python3
"""Games of RobotWCT: two Unitree G1 robots in the WCT arena, each steered by a player.

    python benchmark/play.py --match rules,echo --seeds 2 --out runs/first
    python benchmark/play.py --exam mine --draw ROUND:VALUE --player "mine=command:python my_brain.py" --out records/exam/mine
    python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 8 --out runs/mine
    python benchmark/play.py --match rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out runs/cerebellums
    python benchmark/play.py --replay records/exam/search --out runs/replay [--games LABEL,LABEL]

A game: version 2 of the rules (humanoid/game.py), an arena (--arena; by default the 12 m WCT Quad in its present version,
arena/wct_quad_v4.xml), the chaser at the arena's start, 30 s, and an answer from each brain every 0.5 s of
simulated time.  The simulation waits for both answers, so how long a brain thinks changes nothing but what it decides; with --clock N
it does not wait: every N tokens that a brain writes, thinking included, take one second of the game, and a program that writes none
pays the processor time it takes.  Unless told otherwise both robots run under the low-level controller `moves-robust-s2`: the policy in
policy/ with the crossings its driver has proven (data/wct_moves_robust_s2/quad12/doors.json).

Players (--match names them; a name of --player gives its kind, the names below need none):
  rules              the fixed rules of humanoid/agents.py; they know where both robots are, in either track
  search             solves the chase on the map and follows the best line of play (humanoid/search.py); no model
  still, wander      know nothing of the game: one stands where it is, one goes from one random place to the next
  hider, edger, percher   play the holes that the rules had and not the game (humanoid/exploits.py): a test of the rules
  echo               the same rules, but through the text a language model gets and the parsing of its reply
  seeker             --track rgb: looks for the other robot's colour in the picture (benchmark/seeker.py)
  NAME=command:CMD   a program of your own that gets what its track gives and answers (benchmark/players.py)

Low-level controllers (cerebellums).  Every competitor of --match is BRAIN or BRAIN@CEREBELLUM.  With @ it runs under
the named low-level controller, so the two robots of a game can run under different ones: a match such as
`rules@moves-robust-s2,rules@walls-clean-s4` compares two of them under the same brain, and
`mine@moves-robust-s2,mine@walls-clean-s4` does it under yours.  Without @ a competitor runs under the default one
(--policy).  The names are those of leaderboard.json (`cerebellums`, the field `play`):
  moves-robust-s2    the policy in policy/ (the default), on which brains are examined
  released           Super Visual Mimic's own policy, as its authors released it
  walls-clean-s4, platforms, platforms-getup, groot-decoupled, sonic, holosoma-fastsac, php-student   those in policies/
`--cerebellum NAME=POLICY_DIR,MOVES.json,DOORS.json,MOTION.json` adds one of your own for this run; it must turn on the spot.

Tracks (--track): `global`, the default: a brain is told where both robots are and gets the map (brief.py).  `rgb`: a
brain gets only the picture from its robot's own camera and answers in its robot's own frame (rgb.py).

--exam NAME is what a brain is ranked by: NAME against the fixed rules, both roles, from 16 starts: the board's eight, the seeds 0 to 7, and
eight that nobody could know or choose, drawn by a public lottery after the entry was handed in (--draw, which benchmark/draw.py prints).  32
chases, everything else the same for everybody; with --clock 1000 on the thinking clock.

A match that was cut, by a limit or by a crash, goes on with the same command and --resume: games that ended are kept, and one that was
cut is played again from the replies it got, which are written down as they come, and goes on after the last of them.  Nothing is
played twice, so nobody chooses among several courses of a game; the record says after how many replies it was cut.

--replay plays the games of a recorded match again from the replies its players gave, with no model and no network,
and checks that the simulation shows every player exactly what it saw then, and gives the same outcome, the same
summary and the same states.  The benchmark's own players (the fixed rules, the planner ...) are not believed but asked
again.  On x86-64 Linux with the versions of requirements.txt the replay is exact; elsewhere floating point may
differ, and the first decision where it does is reported.  A record of version 1 of the game, in which everything up to
28 December 2026 was played, is handed to the code of that version (version1/).

Into OUT, for every game: <label>.result.json, <label>.decisions.jsonl, and <label>.npz with the states at 25 a second;
then match.md, the tables of benchmark/analyse.py, and wct.mjb, the model the games were played in (for film.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
import analyse                                                                              # noqa: E402
import processes                                                                            # noqa: E402
from scoring import CLOCK, drawn, exam_seeds                                                # noqa: E402

# name -> its file in arena/
ARENAS = {"quad12": "wct_quad_v4", "quad8": "wct_quad8", "wct2021": "wct_2021", "wct2017": "wct_2017", "wct2016": "wct_2016", "wct2026": "wct_2026",
          "wct2015": "wct_2015", "flight2018": "flight2018", "meetup13": "wct_meetup13", "kabaddi": "kabaddi_court", "khokho": "khokho_court",
          "parkour": "parkour_park", "rmua2022": "rmua_2022"}
CAMERA_TRACK = ("quad12",)                                    # where the onboard RGB camera track is played so far
ARENA = ROOT / "arena" / "wct_quad_v4.xml"                    # the default: quad12
VERSION1 = ROOT / "version1" / "benchmark" / "play.py"        # what plays the records of version 1 again
RESERVED = ("chaser", "evader", "person")                      # no competitor may have these names: records use them for the roles
ENTRIES = ROOT / "leaderboard.json"                           # its `cerebellums`: the low-level controllers by name
DEFAULT = "moves-robust-s2"                                   # the one that played match 1: policy/
ASSETS = ROOT / "third_party" / "svm" / "assets"


def cerebellum(name, policy, moves, doors, motion, spot_turns, sees_robots=False):
    """A low-level controller as a game needs it: its policy (None: the released one), its measured moves, the crossings its driver has
    proven, how it answers its commands, whether it turns on the spot, and whether the other robot is in its depth image."""
    return {"name": name, "policy": None if policy is None else str(policy), "moves": str(moves), "doors": str(doors), "motion": str(motion),
            "spot_turns": bool(spot_turns), "sees_robots": bool(sees_robots)}


GENERATED = sorted(p.stem for p in (ROOT / "arena/generated").glob("map_*.xml"))      # arena/generate.py
ARENAS.update({"levels": "levels", **{name: f"generated/{name}" for name in GENERATED}})


def registered(arena="quad12"):
    """The low-level controllers of leaderboard.json, by the names they play under, with what was measured of each in one arena: in the
    folder of the arena's name in its data folder."""
    found = {}
    for entry in json.loads(ENTRIES.read_text())["cerebellums"].values():
        data = ROOT / entry["data"] / arena
        moves, doors = (data / "moves.json", data / "doors.json") if arena not in (*GENERATED, "levels") else (ROOT / "data/no_crossings.json",) * 2      # ground that goes up and down: its ledges are found on the map
        found[entry["play"]] = cerebellum(entry["play"], ROOT / entry["policy"] if entry["policy"] else None,
                                          moves, doors, ROOT / entry["data"] / "motion.json", entry["spot_turns"],
                                          entry.get("sees_robots", False))
    return found


def recorded_under(told, given):
    """The low-level controller a recorded game names (`told`: what kept() wrote of it): the one given for its name with
    --cerebellum, else the files the record names, which lie in this folder unless they were the player's own."""
    if told["name"] in given:
        return given[told["name"]]
    here = lambda path: str(ROOT / path) if not Path(path).is_absolute() and (ROOT / path).exists() else path
    side = cerebellum(told["name"], None if told["policy"] == "released" else here(told["policy"]), here(told["moves"]),
                      here(told["doors"]), here(told["motion"]), told["spot_turns"], told["sees_robots"])
    if told.get("pace") is not None:                        # a stand-in for a person (humanoid/person.py)
        side["pace"] = told["pace"]
    lost = [path for path in (side["policy"], side["moves"], side["doors"], side["motion"]) if path is not None and not Path(path).exists()]
    if lost:
        raise FileNotFoundError(f"the low-level controller `{told['name']}` of the record is not here ({', '.join(lost)}): "
                                f"give --cerebellum {told['name']}=POLICY_DIR,MOVES.json,DOORS.json,MOTION.json")
    return side


NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,31}")         # player names become part of file names: no _ . / or spaces
FPS = 25


def label_of(index, chaser, evader, seed):
    return f"g{index:02d}_{chaser}_vs_{evader}_seed{seed}"


OWN = ("rules", "search", "still", "wander", "hider", "edger", "percher")      # brains of humanoid/game.py that see the state itself


def round_robin(names, seeds, first=0):
    """Every pair, each way, on the same seeds, a number of them from `first` on, or those of a list: (chaser, evader, seed), in the order of
    match 1: seed by seed (so that a stopped match is still balanced), and within a seed pair by pair, each way.  Numbered from 0 by the
    caller."""
    seeds = list(range(first, first + seeds)) if isinstance(seeds, int) else list(seeds)
    return [(a, b, seed) for seed in seeds for i, one in enumerate(names) for two in names[i + 1:] for a, b in ((one, two), (two, one))]


def named(path):
    """How a file given on the command line is recorded: relative to this folder if it lies inside it."""
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


HEAD = ("game", "label", "field", "track", "index", "chaser", "evader", "seed", "draw", "limit", "arena", "clock", "policy", "doors", "brain", "cerebellum")      # what head_of() can say


def pace_of(clock, brains):
    """The clock of one game: a number for both robots, or {robot: tokens a second} by the brains' names, None for one that has none
    (it writes no tokens).  A record already has it by robot."""
    if not isinstance(clock, dict) or set(clock) == {"chaser", "evader"}:
        return clock
    return {role: clock.get(name) for role, name in brains.items()}


def head_of(index, chaser, evader, seed, track, settings, entry):
    """What the record of a game says before it is played: who, where, and under which settings."""
    import game
    sides = entry["cerebellum"]
    one = sides["chaser"] == sides["evader"]                 # both robots under the same low-level controller
    kept = lambda c: {"name": c["name"], "policy": named(c["policy"]) or "released", "moves": named(c["moves"]),
                      "doors": named(c["doors"]), "motion": named(c["motion"]), "spot_turns": c["spot_turns"], "sees_robots": c["sees_robots"],
                      **({"pace": c["pace"]} if c.get("pace") is not None else {})}
    return {"game": game.VERSION, "label": label_of(index, chaser, evader, seed), "field": "wct", "track": track, "index": index, "chaser": chaser,
            "evader": evader, "seed": seed, **({"draw": settings["draw"]} if settings.get("draw") else {}),
            "limit": settings["seconds"], "arena": Path(settings["arena"]).stem,
            **({"clock": pace_of(settings["clock"], entry["brain"])} if settings.get("clock") else {}),
            "policy": kept(sides["chaser"])["policy"] if one else None, "doors": kept(sides["chaser"])["doors"] if one else None,
            "brain": entry["brain"], "cerebellum": {role: kept(side) for role, side in sides.items()}}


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
        if recorded and name in OWN:                        # a player of ours: what the record says of it is not believed but tried
            own = game.PLAYERS[name][role]
            make = lambda floor, rng, context: players.Again(rows[role], own(floor, rng, context))
        elif recorded and track == "rgb":                   # it played from pictures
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
                programs.append(players.Ledger(players.Command(kind.removeprefix("command:"), role), out / "replies" / f"{label}.{role}.jsonl"))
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

    result = {**head_of(index, chaser, evader, seed, track, settings, entry), "trials": {}}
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
                                                      proven=each("doors"), motion=each("motion"), sees=each("sees_robots"),
                                                      pace={role: sides[role].get("pace") for role in sides},
                                                      clock=result.get("clock"))
        if recorded and any(len(rows.get(role, ())) != sum(r["player"] == role for r in decisions) for role in roles):
            raise players.Diverged("the record holds more decisions than the game has")
        for role, player in made.items():                   # what a brain of the camera track was given, turn by turn
            if hasattr(player, "shown"):
                for row, shown in zip([r for r in decisions if r["player"] == role], player.shown, strict=True):
                    row["shown"] = shown
        summary["players"] = {"chaser": chaser, "evader": evader}
        if not (out / "wct.mjb").exists():                  # the model the games were played in, the same for all: for film.py
            import mujoco
            part = out / f".wct.{os.getpid()}.mjb"
            mujoco.mj_saveModel(world.model, str(part))
            os.replace(part, out / "wct.mjb")
        np.savez_compressed(out / f".{label}.part.npz", qpos=states.astype(np.float32), fps=25)
        os.replace(out / f".{label}.part.npz", out / f"{label}.npz")
        put(out / f"{label}.decisions.jsonl", "".join(json.dumps(row) + "\n" for row in decisions))
        if recorded:
            result["replay"] = compare(Path(recorded), label, summary, states, decisions)
        cut = {program.program.role: program.kept for program in programs if program.kept}
        if cut:                                             # it went on after a cut: who had answered how often by then
            result["cut"] = cut
        result["summary"], result["states_sha256"] = summary, digest(states)      # last: a record with a summary is a whole one
    except Exception as error:                            # noqa: BLE001 - a failed game is reported, the others go on
        result["error"] = f"{type(error).__name__}: {error}" if type(error).__name__ == "Diverged" else traceback.format_exc()
    finally:
        for program in programs:
            program.close()
    if recorded:
        result["trials"] = json.loads((Path(recorded) / f"{label}.result.json").read_text()).get("trials", {})
    put(out / f"{label}.result.json", json.dumps(result, indent=1) + "\n")
    for program in programs if "error" not in result else ():      # its replies are among the decisions now, and those are written
        program.path.unlink(missing_ok=True)
    return result


def put(path, text):
    """Write a file whole or not at all."""
    part = path.with_name(f".{path.name}.part")
    part.write_text(text)
    os.replace(part, path)


def digest(states):
    """The SHA-256 of the states as the .npz holds them: a record without its .npz can still say whether a replay is exact."""
    return hashlib.sha256(states.astype("<f4").tobytes()).hexdigest()


TIMED = ("thinking_s", "real_time_factor")                   # of a summary: what a computer took, which no replay can repeat


def compare(recorded, label, summary, states, decisions):
    """What is the same as in the record: outcome, seconds, everything else that the summary says, every decision and every state."""
    whole = json.loads((recorded / f"{label}.result.json").read_text())
    record = whole["summary"]
    same = {"outcome": summary["outcome"] == record["outcome"], "seconds": summary["seconds"] == record["seconds"]}
    now = json.loads(json.dumps({key: value for key, value in summary.items() if key not in TIMED}))
    other = sorted(key for key in set(now) | set(record) - set(TIMED) if now.get(key) != record.get(key))
    same["summary"] = "identical" if not other else f"differs in {', '.join(other)}"
    before = [json.loads(line) for line in open(recorded / f"{label}.decisions.jsonl")]
    after = [json.loads(json.dumps(row)) for row in decisions]
    told = lambda row: {key: value for key, value in row.items() if key != "shown"}
    same["decisions"] = "identical" if list(map(told, before)) == list(map(told, after)) else "differ"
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
    same["exact"] = same["outcome"] and same["seconds"] and same["summary"] == same["decisions"] == same["states"] == "identical"
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 2)[2],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--match", help="competitors of a round robin, comma separated: every pair, each way, on the same "
                        "seeds; each is BRAIN or BRAIN@CEREBELLUM")
    parser.add_argument("--sees-robots", default="", metavar="NAMES", help="those of --cerebellum that shall have the other robot in their depth image, "
                        "comma separated: for a controller that was trained with another robot before it.  One that knows terrain alone takes it for an "
                        "obstacle and dodges it, so by default it is blanked out")
    parser.add_argument("--resume", action="store_true", help="go on with the match in --out that was cut: the same command again, with this")
    parser.add_argument("--exam", metavar="NAME", help="the exam of a brain: NAME against the fixed rules from the board's 8 starts and from the 8 of "
                        "--draw, 32 chases in the 12 m Quad on the reference cerebellum")
    parser.add_argument("--cerebellum", action="append", default=[], help="NAME=POLICY_DIR,MOVES.json,DOORS.json,MOTION.json: a low-level "
                        "controller of your own, to name after @ or for --policy (it must turn on the spot)")
    parser.add_argument("--player", action="append", default=[], help="NAME=KIND, for example mine=command:'python my.py'")
    parser.add_argument("--seeds", type=int, default=8, help="games of every pair and way")
    parser.add_argument("--from-seed", type=int, default=0, help="the first seed; from 1000 on the evader starts anywhere on the "
                        "floor, drawn by the seed, and not at one of the arena's own few places")
    parser.add_argument("--draw", metavar="ROUND:VALUE", help="make the --seeds starts from a round of a public lottery, as benchmark/draw.py prints it: starts "
                        "that nobody could know when the entry was handed in, and that nobody has chosen")
    parser.add_argument("--replay", help="a folder of recorded games (records/exam/search, version1/records/match1_wct_arena): play them again")
    parser.add_argument("--games", default="", help="with --replay: only these labels, comma separated")
    parser.add_argument("--assets", default=str(ASSETS), help="the files of humanoid/fetch_svm.py (third_party/svm/assets)")
    parser.add_argument("--policy", default=DEFAULT, help="the low-level controller of every competitor without @: a name "
                        f"(default {DEFAULT}; --policy released for the policy of Super Visual Mimic itself), or a policy "
                        "directory (policy.onnx and meta.json) of a policy that turns on the spot (commands 12 and 13), with "
                        "--moves, --doors and --motion")
    parser.add_argument("--doors", help="doors.json measured for the policy of --policy (humanoid/doors.py)")
    parser.add_argument("--moves", help="moves.json measured for the policy of --policy (humanoid/moves.py)")
    parser.add_argument("--motion", help="motion.json measured for the policy of --policy (humanoid/motion.py)")
    parser.add_argument("--arena", default="quad12", help=f"the arena: {', '.join(a for a in ARENAS if a not in GENERATED)}, or one of arena/generated, such as map_117 (default quad12, World Chase Tag's "
                        "12 m arena, version 4; quad8 is its 8 m arena, wct2021 the garden arena of its Backyard Flight Club of "
                        "2021, wct2017 the arena of World Chase Tag 2 of 2017, wct2016 the arena of its first championship of "
                        "2016, "
                        "wct2026 the 12 m Quad as it stood at the championship of 2026, "
                        "flight2018 the Blacklist Flight Club of 2018, "
                        "meetup13 the same gym at Meetup 13 of 2016, "
                        "wct2015 the parkour gym of Ultimate Tag at The Chainstore of 2015, "
                        "kabaddi and khokho are the courts of those two tag sports, parkour a parkour park, rmua2022 the "
                        "RoboMaster 2022 University AI Challenge Battlefield)")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--track", choices=("global", "rgb"), default="global", help="what a brain is given: where both robots "
                        "are and the map (global), or only the picture from its robot's own camera (rgb)")
    parser.add_argument("--clock", help="the game does not wait for the brains: this many tokens, thinking included, take a second of "
                        "it.  One number for all, or NAME=NUMBER,NAME=NUMBER for brains with a speed of their own, for example what "
                        "each writes in a second on the same computer (default: it waits)")
    parser.add_argument("--keep-pictures", action="store_true", help="--track rgb: write every picture a brain got to OUT/pictures")
    parser.add_argument("--workers", type=int, default=4, help="games at a time")
    args = parser.parse_args()
    if args.replay:
        versions = {json.loads(f.read_text()).get("game", 1) for f in Path(args.replay).glob("g*.result.json")}
        if versions == {1}:
            print("a record of version 1 of the game: its own code plays it (version1/)", flush=True)
            return subprocess.run([sys.executable, *(["-B"] if sys.dont_write_bytecode else []), str(VERSION1), *sys.argv[1:]]).returncode
        if len(versions) > 1:
            parser.error(f"{args.replay} holds games of versions {sorted(versions)}: keep them apart")
    if not (Path(args.assets) / "model.mjb").is_file():
        parser.error(f"no Super Visual Mimic files in {args.assets}: run python humanoid/fetch_svm.py first")
    if args.exam:
        other = args.match or args.replay or args.seeds != 8 or args.from_seed or args.seconds != 30.0 or args.arena != "quad12" or args.policy != DEFAULT or args.moves or args.doors or args.motion \
            or args.cerebellum or args.sees_robots or "@" in args.exam
        if other or not args.draw:
            parser.error("--exam NAME goes with --draw ROUND:VALUE, --player, --track, --clock and --out alone: everything else is the same for everybody")
        if args.clock is not None and args.clock != f"{CLOCK:g}":
            parser.error(f"--exam: the clock of the board is --clock {CLOCK:g}")
        args.match = f"{args.exam},rules"
    out = Path(args.out)
    if args.resume and args.replay:
        parser.error("--resume is for a match, not for a --replay, which costs nothing to begin again")
    if not args.resume and (any(out.glob("g*.result.json")) or (out / "match.md").exists() or (out / "replies").exists()):
        parser.error(f"{out} already holds games; give a new folder, so that no games are mixed or overwritten, or --resume if this match was cut")
    if args.replay:
        here, there = out.resolve(), Path(args.replay).resolve()
        if here == there or there in here.parents or here in there.parents:
            parser.error("--out must lie outside the recorded games of --replay, which it would overwrite")
    out.mkdir(parents=True, exist_ok=True)
    if args.arena not in ARENAS:
        parser.error(f"--arena: one of {', '.join(a for a in ARENAS if a not in GENERATED)}, or of arena/generated ({len(GENERATED)} there, such as map_117)")
    if args.track == "rgb" and args.arena not in CAMERA_TRACK and not args.replay:
        parser.error("--track rgb is played only in World Chase Tag's 12 m arena so far (--arena quad12)")
    clock = None
    if args.clock is not None:
        try:
            clock = {n: float(v) for n, v in (part.split("=") for part in args.clock.split(","))} if "=" in args.clock else float(args.clock)
        except ValueError:
            clock = -1.0
        if not all(0 < rate < math.inf for rate in (clock.values() if isinstance(clock, dict) else [clock])) or args.track == "rgb" or args.replay:
            parser.error("--clock is a number of tokens a second, or NAME=NUMBER,..., for --match in the global track; a replay takes it "
                         "from its record")
    settings = {"assets": args.assets, "track": args.track, "keep_pictures": args.keep_pictures,
                "arena": str(ROOT / "arena" / f"{ARENAS[args.arena]}.xml"), "seconds": args.seconds, "clock": clock,
                "draw": args.draw}
    registry, given = registered(args.arena), {}
    for spec in args.cerebellum:
        name, _, files = spec.partition("=")
        if not NAME.fullmatch(name) or len(files.split(",")) != 4 or name in registry or name in given:
            parser.error(f"--cerebellum NAME=POLICY_DIR,MOVES.json,DOORS.json,MOTION.json, with a name of its own (taken: {', '.join(registry)})")
        folder, moves, doors, motion = files.split(",")
        lost = [path for path in (Path(folder) / "policy.onnx", Path(folder) / "meta.json", Path(moves), Path(doors), Path(motion)) if not path.is_file()]
        if lost:
            parser.error(f"--cerebellum {name}: no {', '.join(map(str, lost))}")
        given[name] = cerebellum(name, folder, moves, doors, motion, True, name in args.sees_robots.split(","))
    registry.update(given)
    if args.policy in registry:                               # the default low-level controller: for those without @
        default = dict(registry[args.policy])                 # its own measurements unless others are given
        default.update({key: value for key, value in (("moves", args.moves), ("doors", args.doors), ("motion", args.motion)) if value})
    elif not (Path(args.policy) / "policy.onnx").is_file():
        parser.error(f"--policy {args.policy}: neither a low-level controller by name ({', '.join(registry)}) nor a "
                     "directory with policy.onnx")
    elif not (args.moves and args.doors and args.motion):
        parser.error("--policy with a directory needs --moves, --doors and --motion, measured for that policy (humanoid/moves.py, "
                     "humanoid/doors.py, humanoid/motion.py)")
    else:
        default = cerebellum(Path(args.policy).resolve().name, args.policy, args.moves, args.doors, args.motion, True)
    kinds = dict(spec.split("=", 1) for spec in args.player)

    def default_in(stem):
        """The default low-level controller for a record that names none, with what was measured of it in the arena the
        record names (`stem`: that arena's file): a record is replayed where it was played, whatever --arena says."""
        key = next((k for k, file in ARENAS.items() if Path(file).name == stem), args.arena)
        if key == args.arena or args.moves or args.doors or args.policy not in registered(key):
            return default
        return dict(registered(key)[args.policy])

    if args.replay:
        chosen = set(filter(None, args.games.split(",")))
        jobs = []
        for f in sorted(Path(args.replay).glob("*.result.json")):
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
            field = r.get("arena", ARENA.stem)                               # the arena the record names
            field = ROOT / "arena" / (f"generated/{field}.xml" if field in GENERATED else f"{field}.xml")
            if not field.is_file():
                parser.error(f"{f.name}: no arena {field.name} in arena/")
            jobs.append((str(out), r["label"], int(r["index"]), r["chaser"], r["evader"], int(r["seed"]), {}, args.replay,
                         dict(settings, arena=str(field), clock=r.get("clock"), seconds=r["limit"], draw=r.get("draw")), entry))
        missing = chosen - {job[1] for job in jobs}
        if missing:
            parser.error(f"not in {args.replay}: {', '.join(sorted(missing))}")
        if not jobs:
            parser.error(f"no recorded games in {args.replay}")
    elif args.match:
        entered = {}                                        # name in the records -> its brain and its low-level controller
        for spec in args.match.split(","):
            brain, at, under = spec.partition("@")
            if not NAME.fullmatch(brain) or brain in RESERVED or (at and under not in registry):
                parser.error(f"--match {spec}: BRAIN or BRAIN@CEREBELLUM, names of letters, digits and hyphens; "
                             f"low-level controllers: {', '.join(registry)}")
            entered[f"{brain}-on-{under}" if at else brain] = {"brain": brain, "cerebellum": registry[under] if at else default}
        for side in {e["cerebellum"]["name"]: e["cerebellum"] for e in entered.values()}.values():
            lost = [path for path in (side["moves"], side["doors"], side["motion"]) if not Path(path).is_file()]
            if lost:
                parser.error(f"the low-level controller `{side['name']}` has no measurements for the arena {args.arena} "
                             f"({', '.join(lost)}): make them with humanoid/moves.py, humanoid/doors.py and humanoid/motion.py")
        names = list(entered)
        if len(names) < 2 or len(names) != len(args.match.split(",")):
            parser.error("--match needs two or more different competitors")
        if args.seeds < 1 or args.from_seed < 0 or (args.draw and args.from_seed):
            parser.error("--seeds must be at least 1, --from-seed not negative, and --draw goes without --from-seed")
        try:
            seeds = exam_seeds(args.draw) if args.exam else drawn(args.draw, args.seeds) if args.draw else args.seeds
        except ValueError as error:
            parser.error(f"--draw: {error}")
        given = (*OWN, "echo") if args.track == "global" else ("rules", "seeker")
        unknown = sorted({e["brain"] for e in entered.values() if e["brain"] not in given and e["brain"] not in kinds})
        if unknown:
            parser.error(f"say what kind of player {', '.join(unknown)} is: --player NAME=command:CMD" + (" (a program of ours that knows where both robots are has no place in the camera "
                         "track, but for the fixed rules, the opponent)" if args.track == "rgb" and set(unknown) & set(OWN) else ""))
        taken = sorted(set(kinds) & {*OWN, "echo", "seeker"} | {n for n, kind in kinds.items() if not kind.startswith("command:")})
        if taken:
            parser.error(f"--player {', '.join(taken)}: NAME=command:CMD, with a name that no player of ours has")
        if isinstance(clock, dict):                          # everybody who may write tokens needs a speed, and nobody else has one
            brains = {e["brain"] for e in entered.values()}
            wrong = sorted((set(clock) - brains) | {b for b in brains - set(clock) if kinds.get(b, "").startswith("command:")})
            if wrong:
                parser.error(f"--clock: a speed for every program of --player in the match and for nobody else (see {', '.join(wrong)})")
        jobs = [(str(out), label_of(i, c, e, s), i, c, e, s, kinds, None, settings,
                 {"brain": {"chaser": entered[c]["brain"], "evader": entered[e]["brain"]},
                  "cerebellum": {"chaser": entered[c]["cerebellum"], "evader": entered[e]["cerebellum"]}})
                for i, (c, e, s) in enumerate(round_robin(names, seeds, args.from_seed))]
    else:
        parser.error("give --match or --replay")
    ended = {}
    for job in jobs if args.resume else ():                  # what has ended is kept, if it is a game of this match
        path = out / f"{job[1]}.result.json"
        r = json.loads(path.read_text()) if path.exists() else {}
        if "summary" in r and "error" not in r:
            head = json.loads(json.dumps(head_of(*job[2:6], args.track, settings, job[9])))
            other = sorted(key for key in HEAD if r.get(key) != head.get(key))
            if other:
                parser.error(f"--resume: {path.name} was played with another {', '.join(other)}; give the command with which the match began")
            ended[job[1]] = r
    strange = {p.name.removesuffix(".result.json") for p in out.glob("g*.result.json")} - {job[1] for job in jobs}
    if strange and args.resume:
        parser.error(f"--resume: {out} holds games that are not of this match: {', '.join(sorted(strange)[:3])}")
    if ended:
        print(f"{len(ended)} of {len(jobs)} games have ended and are kept", flush=True)
    played = processes.each(game_job, [job for job in jobs if job[1] not in ended], args.workers, lambda job: {"label": job[1], "error": processes.LOST})
    results = [ended[job[1]] if job[1] in ended else next(played) for job in jobs]
    failed = [r for r in results if "error" in r]
    if (out / "replies").is_dir() and not any((out / "replies").iterdir()):
        (out / "replies").rmdir()                            # nothing was cut
    for r in results:
        s = r.get("summary", {})
        state = r["error"].splitlines()[-1] if "error" in r else f"{s['outcome']} at {s['seconds']:.2f} s"
        if "replay" in r:
            state += "  replay: " + ("exact" if r["replay"]["exact"] else json.dumps(r["replay"]))
        print(f"{r['label']:34s} {state}")
    if len(failed) < len(results):
        tables = "\n".join(analyse.report([out])) + "\n"
        (out / "match.md").write_text(tables)
        print(f"\n{tables}")
    if args.replay:
        exact = sum(r.get("replay", {}).get("exact", False) for r in results)
        print(f"replayed {len(results)} games: {exact} exactly as recorded")
        return 0 if exact == len(results) else 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
