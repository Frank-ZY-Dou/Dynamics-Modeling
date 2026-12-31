#!/usr/bin/env python3
"""Seconds gained: what the decisions and the motion of each robot were worth in a recorded chase, found by playing it again and changing them.

    python benchmark/gained.py records/exam/search --out runs/search_gained.json [--workers 16] [--games LABEL,LABEL] [--window 4]
    python benchmark/gained.py --table runs/search_gained.json [MORE.json ...]

A lost chase says that somebody was slower, not whether it was the brain that chose the wrong way or the body that could not take it.  Because a game replays exactly,
one can ask: what if, from this moment on, the fixed rules had decided for this robot, or the reference cerebellum had moved it?

The chase is cut into windows of --window seconds.  At the beginning of each the game is split, with everything that is in it, down to the memory of the controllers.  In
one branch the REFERENCES take over all that is not theirs already: the fixed rules decide, `moves-robust-s2` moves, and they play to the end.  When that end comes is the
WORTH of the moment, in seconds of freedom for the evader.  What was really played in a window leads to the next moment, so

    worth of the next moment - worth of this one = what was done in this window instead of what the references would have done.

If only one thing differed from the references, a brain in its exam, that is its account.  If more did, a brain and a body, or two bodies, the window is played again for
every combination of them, the references taking over where the window ends, and each gets its Shapley value: what it adds, on average over all orders in which they can
be put in (Shapley, 1953).  Nothing is fitted, and nothing is left over: window by window, what the evader's side gained less what the chaser's side gained is by how much
longer the evader really stayed free than the start was worth.

Chance is the same in every branch: a body that takes over goes on with the draws of the one that it replaces, and with its memory if that is of the same make; else it has
watched for half a second and remembers that.  The rules draw as they do in a game of their own.  So a copy of a reference under another name gains 0.0 in every chase,
and the worth of a start is the outcome of the game that the references play from it.

A brain of this folder is asked anew in every branch; of any other brain the recorded answers are taken, each at its time, an answer that sent the robot to the other
one sends it there still, and when they are at an end the fixed rules answer for it.  Nothing changes hands while a robot is on a structure: a window begins, and a
branch gives way, when both are on the floor.

Accounts are in seconds in favour of the robot that they are of: a chaser's is positive if it caught sooner for it.  The file holds every window: when it began (`at`), how
many metres of way lay between the robots then (`apart`), what the moment was worth, and the accounts.  Games in a world that waits, version 2.  One chase is one draw: a table over
many says how firm its means are.  Needs a system with fork (Linux)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import traceback
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import play                                                                                 # noqa: E402
import processes                                                                            # noqa: E402
import scoring                                                                              # noqa: E402

ROLES = ("chaser", "evader")
KINDS = ("decisions", "motion")
WATCH = 25                       # control steps for which a body that is to take over is shown what happens
REFERENCE = "rules", play.DEFAULT


class Recalled:
    """The answers of a brain that is not here, from the record: each at its time.  exact: as long as the game is the recorded one, it checks that."""

    def __init__(self, rows, role):
        import players
        self.rows, self.role, self.turn, self.exact, self.seen = rows, role, 0, True, players.Recorded(rows)

    def act(self, observation):
        import agents
        if self.exact:
            self.seen.turn = self.turn
            self.seen.check(observation)
        if self.turn >= len(self.rows):                      # the record is shorter than this branch: its brain has said no more
            return None
        row = self.rows[self.turn]
        self.turn += 1
        answer, then, now = row["answer"], row["observation"]["other"], observation["other"]
        go = answer.get("go") if isinstance(answer, dict) else None
        if not self.exact and row["valid"] and go and then["on"] == "floor" and math.dist(go, (then["x"], then["y"])) <= agents.AT_IT:
            return {**answer, "go": [now["x"], now["y"]]}    # it went for the other robot: wherever that is now
        return answer


class Seat:
    """What steers one robot: its brain and its body, and the references beside them."""

    def __init__(self, judge, role, floor, rng, context):
        import game
        self.judge, self.role, self.context, self.now = judge, role, context, {"decisions": True, "motion": True}      # True: its own; False: the reference
        name = judge.brains[role]
        self.own = game.PLAYERS[name][role](floor, rng, context) if name in play.OWN else Recalled(judge.rows[role], role)
        self.rules = game.PLAYERS["rules"][role](floor, np.random.default_rng([judge.seed, ROLES.index(role)]), context) if name != "rules" else None      # draws as in a game of its own
        self.shadow = None

    def act(self, observation):
        if self.role == "chaser":                            # it is asked first
            self.judge.moment(observation)
        own = self.own.act(observation)
        if self.rules is None:
            return own
        ref = self.rules.act(observation)
        return own if self.now["decisions"] and own is not None else ref

    # ---- the body
    def watch(self, data, command):
        """Show the reference body what happens, without letting it act."""
        world, at = self.judge.world, self.judge.world.pilots[self.role]
        if self.shadow is None:
            kept = world.model.actuator_gainprm.copy(), world.model.actuator_biasprm.copy()
            self.shadow = self.judge.body.pilot(world.model, at.at, self.eyes(), self.judge.seed)      # sets the gains of its motors, which are not wanted yet
            world.model.actuator_gainprm[:], world.model.actuator_biasprm[:] = kept
        self.shadow.think(data, command)

    def eyes(self):
        """What the reference body has in its depth image: the arena and its own limbs, as in any game, whatever the body before it saw."""
        import svm
        return svm.GeomTerrain(self.judge.world.model, [svm.TERRAIN_GROUP, svm.LIMB_GROUPS[ROLES.index(self.role)]], shows_limbs=True)

    @staticmethod
    def same_make(one, other):
        """Whether one body's memory is another's: the same numbers in the same order."""
        return type(one) is type(other) and one.frames == other.frames and np.array_equal(one.default, other.default) and np.array_equal(one.scale, other.scale)

    def give_way(self):
        """The reference body takes over the robot, with its map and what is known of its motion, and goes on with the draws of the body before it."""
        world, shadow, driver = self.judge.world, self.shadow, self.context["driver"]
        before = world.pilots[self.role]
        world.hand_over(self.role, self.judge.body)          # for the gains of its motors
        if shadow is not None:                               # None: at the very beginning there was nothing to watch
            world.pilots[self.role] = shadow
        else:
            world.pilots[self.role].terrain = self.eyes()
        after = world.pilots[self.role]
        after.rng = copy.deepcopy(before.rng)
        if before.history is not None and self.same_make(before, after):
            after.history, after.last_action = before.history.copy(), before.last_action.copy()
        driver.floor, driver.motion, driver.spot_turns = self.judge.floor, self.judge.motion, True
        driver.banned = {}                                   # of the doors of the other map
        for brain in (self.own, self.rules):
            if hasattr(brain, "floor"):
                brain.floor = self.judge.floor
        self.now["motion"] = False


class Judge:
    """Splits a game at the beginning of every window and learns what became of each branch."""

    def __init__(self, brains, bodies, rows, seed, window, limit):
        self.brains, self.rows, self.seed, self.window, self.limit = brains, rows, seed, round(window / 0.02), limit
        self.factors = [(role, "decisions") for role in ROLES if brains[role] != REFERENCE[0]] + [(role, "motion") for role in ROLES if bodies[role]["name"] != REFERENCE[1]]
        self.seats, self.step, self.begins, self.branches, self.pipe, self.over = {}, 0, 0, [], None, None

    def ready(self, world, body, floor, motion):
        self.world, self.body, self.floor, self.motion = world, body, floor, motion
        plain = world.step

        def step(commands, judge=None):
            at = self.over if self.pipe is not None else self.begins      # the next moment at which a body may change
            if at is not None and at - WATCH <= self.step:
                for role, seat in self.seats.items():
                    if (role, "motion") in self.factors and seat.now["motion"]:
                        seat.watch(world.data, commands[role])
            self.step += 1
            return plain(commands, judge)
        world.step = step

    def free_to_change(self):
        """Not while a robot is on a structure, or about to climb one."""
        drivers = {role: seat.context["driver"] for role, seat in self.seats.items()}
        return all(d.phase in ("floor", "get away") and not d.on_top(*(float(v) for v in np.asarray(self.world.pose(role))[[2, 4]])) for role, d in drivers.items())

    def put(self, own):
        """From now on the factors in `own` are the robots' own, and all others the references'."""
        for role, kind in self.factors:
            seat = self.seats[role]
            if (role, kind) in own or not seat.now[kind]:
                continue
            if kind == "motion":
                seat.give_way()
            else:
                seat.now[kind] = False

    def moment(self, observation):
        """Called before both robots are asked."""
        if self.pipe is not None:                            # in a branch: where its window ends the references take over
            if self.over is not None and self.step >= self.over and self.free_to_change():
                self.put(())
                self.over = None
            return
        if self.step < self.begins or not self.free_to_change():
            return
        found = {}
        for size in range(len(self.factors)):                # all of them together is what was played: the next moment tells it
            for own in combinations(self.factors, size):
                found[own] = self.branch(own)
                if self.pipe is not None:
                    return
        self.branches.append({"at": round(self.step * 0.02, 2), "apart": observation["apart"], "worth": found.pop(()), "with": found})
        self.begins = self.step + self.window
        for seat in self.seats.values():
            seat.shadow = None

    def branch(self, own):
        """The end of the chase, in seconds, if in this window only `own` are the robots' own.  Returns twice: here with that, and in the branch with None."""
        out, into = os.pipe()
        child = os.fork()
        if child == 0:
            os.close(out)
            self.pipe = into
            for seat in self.seats.values():
                if isinstance(seat.own, Recalled):
                    seat.own.exact = False
            self.put(own)
            self.over = self.step + self.window if own else None
            for seat in self.seats.values():
                seat.shadow = None                           # it watches again before the next change
            return None
        os.close(into)
        with os.fdopen(out) as file:
            said = file.read()
        os.waitpid(child, 0)
        told = json.loads(said) if said else {"error": "the branch ended without a word"}
        if "error" in told:
            raise RuntimeError(f"a branch at {self.step * 0.02:.1f} s: {told['error']}")
        return told["free"]


def account(branches, end, factors):
    """[(at, {factor: seconds of freedom that it added})] of every window, by the Shapley value; `end`: how long the evader really stayed free."""
    out, n = [], len(factors)
    for k, b in enumerate(branches):
        worth = {(): b["worth"], tuple(factors): branches[k + 1]["worth"] if k + 1 < len(branches) else end, **b["with"]}
        value = lambda some: worth[tuple(f for f in factors if f in some)]
        shares = {}
        for f in factors:
            rest = [g for g in factors if g != f]
            shares[f] = sum(math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n) * (value({*some, f}) - value(some))
                            for size in range(n) for some in combinations(rest, size))
        out.append((b["at"], shares))
    return out


def judged(job):
    """One recorded game: its accounts, or {"label", "error"}."""
    folder, label, window, assets, given = job
    try:
        import game
        import navigate
        import svm
        import terrain
        r = json.loads((Path(folder) / f"{label}.result.json").read_text())
        if r["game"] != game.VERSION or r.get("clock") or r["track"] != "global":
            raise ValueError("only games of version 2, in a world that waits, in the global track")
        rows = {role: [] for role in ROLES}
        for line in open(Path(folder) / f"{label}.decisions.jsonl"):
            row = json.loads(line)
            rows[row["player"]].append(row)
        sides = {role: play.recorded_under(r["cerebellum"][role], given) for role in ROLES}
        key = next(k for k, file in play.ARENAS.items() if Path(file).name == r["arena"])
        reference = play.registered(key)[REFERENCE[1]]
        releases = {p: svm.Release(assets, p) for p in {sides["chaser"]["policy"], sides["evader"]["policy"], reference["policy"]}}
        judge = Judge(r["brain"], sides, rows, int(r["seed"]), window, r["limit"])
        if not judge.factors:
            raise ValueError("nothing in this game differs from the references")

        def seated(role):
            def make(floor, rng, context):
                judge.seats[role] = Seat(judge, role, floor, rng, context)
                if len(judge.seats) == 2:
                    parts, tubes = terrain.arena(context["world"].model, ROLES)
                    levels = terrain.Levels(context["world"].model)       # ground that goes up and down: the reference has its own ledges
                    if terrain.burrows(context["world"].model):
                        raise ValueError("not in an arena with low passages: the reference cannot crawl, and would be shut in where it takes over")
                    hills = {"levels": levels, "climb": json.loads(Path(reference["motion"]).read_text()).get("ledges", {})} if len(levels) else {}
                    known = navigate.ArenaMap(parts, navigate.proven_doors(reference["doors"], parts), radius=0.30, tubes=tubes, bounds=terrain.extent(context["world"].model), **hills)
                    judge.ready(context["world"], releases[reference["policy"]], known, navigate.Motion.read(reference["motion"], r["arena"]))
                return judge.seats[role]
            return make
        kinds = {}
        for role in ROLES:
            kinds[role] = f"{label}:{role}:gained"
            game.PLAYERS[kinds[role]] = {role: seated(role)}
        each = lambda k: {role: sides[role][k] for role in ROLES}
        summary, _, states, _ = game.play({role: releases[sides[role]["policy"]] for role in ROLES}, each("moves"), int(r["seed"]), kinds, "plate", 0.30, r["limit"],
                                spot_turns=each("spot_turns"), arena=str(play.ROOT / "arena" / f"{play.ARENAS[key]}.xml"), proven=each("doors"), motion=each("motion"), sees=each("sees_robots"))
        free = scoring.free({"summary": summary}, r["limit"])
        if judge.pipe is not None:                           # a branch: it says how it ended, and is over
            os.write(judge.pipe, json.dumps({"free": free, "outcome": summary["outcome"]}).encode())
            os._exit(0)
        if (summary["outcome"], summary["seconds"]) != (r["summary"]["outcome"], r["summary"]["seconds"]):
            raise RuntimeError(f"the game came out as {summary['outcome']} at {summary['seconds']} s, the record says {r['summary']['outcome']} at {r['summary']['seconds']} s")
        if play.digest(states) != r["states_sha256"]:
            raise RuntimeError("the game went another way than the recorded one")
        parts = account(judge.branches, free, judge.factors)
        sign = {"chaser": -1.0, "evader": 1.0}
        return {"label": label, "seed": int(r["seed"]), "arena": key, "brain": r["brain"], "cerebellum": {role: sides[role]["name"] for role in ROLES}, "outcome": summary["outcome"], "free": free,
                "start": judge.branches[0]["worth"],
                "windows": [{"at": at, "apart": b["apart"], "worth": b["worth"], **{f"{role} {kind}": round(sign[role] * v, 3) + 0.0 for (role, kind), v in shares.items()}} for (at, shares), b in zip(parts, judge.branches)],
                "accounts": {f"{role} {kind}": round(sign[role] * sum(s[role, kind] for _, s in parts), 3) + 0.0 for role, kind in judge.factors}}      # + 0.0: no minus nothing
    except Exception:                                        # noqa: BLE001 - a game that cannot be judged is reported, the others go on
        said = traceback.format_exc()
        pipe = getattr(locals().get("judge"), "pipe", None)
        if pipe is not None:
            os.write(pipe, json.dumps({"error": said[-600:]}).encode())
            os._exit(1)
        return {"label": label, "error": said}


def firm(values, draws=4000):
    """(mean, low, high): the middle 95 % of the means if the chases were drawn again."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(0).integers(len(v), size=(draws, len(v)))].mean(axis=1)
    return float(v.mean()), *(float(x) for x in np.percentile(means, (2.5, 97.5)))


def table(rows):
    """What every brain and every body gained over the references a chase, by role."""
    found = {}
    for r in rows:
        for what, v in r["accounts"].items():
            role, kind = what.split(" ")
            found.setdefault((kind, r["brain"][role] if kind == "decisions" else r["cerebellum"][role]), {}).setdefault(role, []).append(v)
    lines = ["| of | whose | seconds gained a chase, as chaser | 95 of 100 | chases | seconds gained a chase, as evader | 95 of 100 | chases |", "|---" * 8 + "|"]
    for (kind, who), by in sorted(found.items()):
        cells = []
        for role in ROLES:
            if role in by:
                mean, low, high = firm(by[role])
                cells += [f"{mean:+.1f}", f"{low:+.1f} to {high:+.1f}", str(len(by[role]))]
            else:
                cells += ["–"] * 3
        lines.append(f"| {kind} | {who} | " + " | ".join(cells) + " |")
    gap = [r["free"] - r["start"] - sum(v * (1 if k.startswith("evader") else -1) for k, v in r["accounts"].items()) for r in rows]
    lines += ["", f"{len(rows)} chases. The evader's accounts less the chaser's add up to the time free less the worth of the start: off by {max(map(abs, gap)):.3f} s at most. The fixed rules on {REFERENCE[1]} gain nothing by definition."]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n", 2)[2], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", help="recorded games of play.py")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--games", default="", help="only these labels, comma separated")
    parser.add_argument("--window", type=float, default=4.0)
    parser.add_argument("--table", nargs="+", metavar="FILE")
    parser.add_argument("--assets", default=str(play.ASSETS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.table:
        print(table([r for f in args.table for r in json.loads(Path(f).read_text())["games"]]))
        return 0
    if not args.folder or not args.out:
        parser.error("give a folder and --out, or --table")
    labels = sorted(p.name.removesuffix(".result.json") for p in Path(args.folder).glob("g*.result.json"))
    labels = [n for n in labels if not args.games or n in args.games.split(",")]
    rows, failed = [], 0
    for done, row in enumerate(processes.each(judged, [(args.folder, n, args.window, args.assets, {}) for n in labels], args.workers, lambda job: {"label": job[1], "error": processes.LOST}), 1):
        if "error" in row:
            failed += 1
            print(f"{row['label']}: {row['error'].strip().splitlines()[-1]}", flush=True)
        else:
            rows.append(row)
            print(f"{row['label']}: free {row['free']:.1f} s, the start was worth {row['start']:.1f}; " + ", ".join(f"{k} {v:+.1f}" for k, v in row["accounts"].items()), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"window": args.window, "games": rows}, indent=1) + "\n")
    if rows:
        print("\n" + table(rows))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
