#!/usr/bin/env python3
"""Chases under World Chase Tag rules between two players that answer observations (agents.py): version 2 of the game.

    python humanoid/game.py --moves RESULTS/moves.json --out DIR [--chases 16] [--workers 16] [--chaser rules]
                            [--evader rules] [--start plate|inside] [--seconds 30] [--policy DIR] [--video]

The chaser starts where the arena says, the evader on open floor at least 4 m away on foot.  Every 0.5 s of simulated time each
player gets an observation and answers where to go; the driver of navigate.py takes its robot there.  A chase ends with

    a tag             any touch between the two robots, looked for after every step of the physics, as long as the chaser is on its feet at that
                      moment: one that falls into the other has not caught it
    a robot out       its hips are beyond the line round the arena: a chaser out has lost the chase, an evader out is caught
    a fall            its hips stay low for half a second, or its trunk lies for five, on a structure too, which is longer than any robot here
                      needs to climb one; it counts from the moment it began.  A chaser that fell has lost the chase, an evader that fell is caught
    30 s              the evader has got away

What came first counts.  A robot that is down as the chase ends, because the time is up or the other one is out, has fallen: from the moment it
went down, and so before that.  If both have lost at the same moment, the chaser has, for it was the one that had something to do; a
touch in the same control step, 1/50 s, comes before both.  Every observation and answer is written to
<label>_seed<N>.jsonl, so that a chase can be read back decision by decision, whoever played it.

There are no walls: a chase ends at the line.  Version 1, in which everything up to 28 December 2026 was played, is in version1/: there the
line was not judged and walls stood 1 m behind it, a point in a narrow place was moved out although the other robot stood there, and more
(docs/SCORING.md says what was mended and why).

Players: see PLAYERS below.  Language models and programs of your own come in through benchmark/play.py.
"""
import argparse
import concurrent.futures
import json
import math
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

import agents
import exploits
import llm
import navigate
import person
import processes
import render
import search
import svm
import terrain
from referee import ARENA, CHASER, EVADER, STARTS, Footing, hips_out, is_down, over_line, touched, touching, verdict

VERSION = 2
MOTION = Path(__file__).resolve().parent.parent / "data" / "wct_moves_robust_s2" / "motion.json"      # of the reference controller
BOARD = 8                         # places from which the evader starts under the seeds below FRESH, one after the other
FRESH = 1000                      # seeds from here on start it anywhere on the floor, drawn by the seed: places that no one can have prepared for
NEAREST, FARTHEST = 4.0, 16.5     # metres of way on foot from the chaser to such a place: from farther off nobody is caught in time
ROOM, APART = 0.5, 1.0            # metres from it to every structure, and between two places of the board
BEAT = navigate.Driver.every      # control steps: the driver looks ten times a second, and an answer is taken up when it looks.  Being late costs a chaser some 0.6 s a chase for
                                  # every tenth of a second; an answer 0.16 s late, between two looks, cost it half a second more than one 0.20 s late, on the beat (320 starts)

# kind -> role -> make(floor, rng, context); floor: the map of that robot's controller; context: seconds, arena
# (agents.describe of that map), the world, arena_name (the arena file's name), same_controller (both robots under one) and
# person (whether the other robot is a stand-in for a person: person.py).
PLAYERS = {
    "rules": {CHASER: lambda floor, rng, context: agents.RuleChaser(),
              EVADER: lambda floor, rng, context: agents.RuleEvader(floor, rng)},
    # Two that know nothing of the game, to see what its scores are worth.
    "still": {CHASER: lambda floor, rng, context: agents.Still(), EVADER: lambda floor, rng, context: agents.Still()},
    "wander": {CHASER: lambda floor, rng, context: agents.Wanderer(floor, rng),
               EVADER: lambda floor, rng, context: agents.Wanderer(floor, rng)},
    # Three that play the holes of the rules (exploits.py), to see that they are closed.
    **{name: {CHASER: lambda floor, rng, context: agents.RuleChaser(), EVADER: lambda floor, rng, context, kind=kind: kind(floor, rng)}
       for name, kind in exploits.PLAYERS.items()},
    # Plans on the map, without a model (search.py).
    "search": {CHASER: lambda floor, rng, context: search.Searcher(CHASER, floor), EVADER: lambda floor, rng, context: search.Searcher(EVADER, floor)},
    # The rules again, but through the text a language model gets and the parsing of its reply (llm.py): a free test
    # of the whole way from observation to answer.
    "echo": {CHASER: lambda floor, rng, context: llm.TextPlayer(llm.Echo(CHASER), CHASER, context["seconds"],
                                                               context["arena"]),
             EVADER: lambda floor, rng, context: llm.TextPlayer(llm.Echo(EVADER, floor, rng), EVADER,
                                                               context["seconds"], context["arena"])},
}


# ------------------------------------------------------------------------------------------- one chase
def outcome_of(driver, before, goal, here):
    """What became of a player's last answer, from its driver's log since the answer."""
    events = [e["what"] for e in driver.log[before:]]
    for what, word in (("over", "crossed"), ("missed", "missed"), ("stuck", "stuck")):
        if what in events:
            return word
    if driver.phase in ("line up", "cross"):
        return "crossing"
    if goal is None:
        return "standing"
    return "arrived" if math.dist(here, goal) < 0.35 else "going"


def ask_all(players, observations):
    """name -> (answer, seconds).  Players that ask a language model think at the same time; the state they see is the
    same either way, and the simulation waits for both."""
    def ask(name):
        clock = time.perf_counter()
        answer = players[name].act(observations[name])
        return answer, time.perf_counter() - clock
    if len(observations) > 1 and all(hasattr(player, "reply") for player in players.values()):
        with concurrent.futures.ThreadPoolExecutor(len(players)) as pool:
            return dict(zip(observations, pool.map(ask, observations)))
    return {name: ask(name) for name in observations}


def both(value):
    """A setting for each robot: given as one value for both, or as {robot: its own}."""
    return value if isinstance(value, dict) and set(value) == {CHASER, EVADER} else {CHASER: value, EVADER: value}


def thinking_steps(name, player, rate, dt):
    """(tokens, seconds, control steps) that an answer took under a clock of `rate` tokens a second: whole beats of the driver, tenths of a second, rounded
    up.  The fixed rules, and those that know nothing of the game, take no time: they are the yardstick."""
    if not hasattr(player, "reply") and not getattr(player, "takes_time", False):
        return 0, 0.0, 0
    tokens, computed = getattr(player, "tokens", None), getattr(player, "computed", None)
    if tokens is None or isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        raise ValueError(f"the {name}'s program does not say how many tokens it wrote: under a clock its line needs \"tokens\" beside "
                         f"\"reply\", a whole number, 0 for a program that writes none (it said {tokens!r})")
    if tokens == 0 and computed is None:
        raise ValueError(f"the {name}'s program writes no tokens and does not say how long it computed: under a clock its line needs "
                         "\"seconds\", the processor time of this reply")
    if computed is not None and not (isinstance(computed, (int, float)) and not isinstance(computed, bool) and 0 <= computed < math.inf):
        raise ValueError(f"the {name}'s program says that it computed for {computed!r} seconds")
    computed = float(computed or 0.0)
    return tokens, computed, BEAT * math.ceil(round((tokens / rate + computed) / (BEAT * dt), 6))


def evader_place(floor, world, seed, start):
    """Where the evader starts: under a seed below FRESH at one of the BOARD places of the arena, else anywhere.  By the arena alone, whoever plays:
    ways are on foot, without anybody's crossings."""
    passages = terrain.burrows(world.model)
    metres = floor.metres_through(*start, passages) if passages else floor.metres(*start)
    main = floor.free & np.isfinite(metres) if passages else floor.main
    level = floor.relief <= terrain.RELIEF if floor.levels else True          # nobody starts in the middle of a stair
    cells = np.argwhere(main & floor.fit(ROOM) & (metres >= NEAREST) & (metres <= FARTHEST) & level)
    if not len(cells):
        raise ValueError("no place for the evader to start")

    def drawn(*numbers):
        cell = cells[np.random.default_rng(numbers).integers(len(cells))]
        return tuple(round(float(v), 3) for v in floor.point(tuple(int(v) for v in cell)))
    if seed >= FRESH:
        return drawn(seed, FRESH)
    # the arena's own places, as its file names them (sites evader_start), that are neither too near nor too far; as many more are drawn as are missing
    good = lambda p: main[floor._cell(*p)] and floor.gear[floor._cell(*p)] > ROOM and NEAREST <= metres[floor._cell(*p)] <= FARTHEST      # noqa: E731
    places = [p[:2] for p in terrain.sites(world.model, "evader_start") if good(p[:2])][:BOARD]
    for k in range(1000):
        if len(places) == BOARD:
            break
        place = drawn(k, BOARD)
        if all(math.dist(place, p) >= APART for p in places):
            places.append(place)
    return places[seed % len(places)]


def play(release, moves, seed, kinds, start, radius, seconds, spot_turns=False, arena=ARENA, proven=None, pace=None, clock=None, motion=None,
         sees=False, spot=None):
    """One chase.  proven: doors.json of doors.py; the moves over platforms are then those the driver itself has proven,
    in place of the best of `moves`.  motion: motion.json of motion.py, how the robot answers its commands (None: as the reference
    controller does).  sees: whether the controller has the other robot in its depth image; most were trained on terrain alone, take the other
    robot for an obstacle and dodge it, so that by default it is blanked out.  release, moves, spot_turns, proven, motion and sees
    describe one low-level controller for both robots, or as {robot: its own} one for each: then each robot runs under its own policy and
    uses its own crossings.
    pace: {robot: metres per second or None}: a robot with a pace is a stand-in for a person who runs at it, crosses the
    structures and never falls (person.py); it decides for itself, whatever `kinds` says of it.
    clock: None, and the world waits while a brain thinks; or tokens per second (one number for both, or {robot: its own}),
    and it does not: an answer of n tokens, thinking included, counts from n / clock seconds after its question on, that of a program
    that writes none as many seconds later as it computed, both rounded up to the next tenth of a second (BEAT).  Until then the robot goes on to its last point (before the first answer it
    stands), and its brain is asked again as soon as its answer counts, but not before half a second has gone by.  Both brains think at
    the same time in the time of the game: neither waits for the other, and how long a network or a queue takes changes nothing.
    spot: (x, y) at which the evader starts in place of what the seed says, for experiments.
    Returns (summary, world, the states at 25 Hz, the decisions)."""
    release, moves, spot_turns, proven, clock, motion, sees = map(both, (release, moves, spot_turns, proven, clock, motion, sees))
    world, _ = svm.build(release[CHASER], arena, (CHASER, EVADER), "training", sees=[name for name in (CHASER, EVADER) if sees[name]],
                         hands=[name for name in (CHASER, EVADER) if release[name].meta.get("hands")])
    for name in (CHASER, EVADER):                 # the same robot and camera for every policy (svm.Release checks it)
        world.hand_over(name, release[name])
    parts, pipes = terrain.arena(world.model, (CHASER, EVADER))
    levels = terrain.Levels(world.model)          # ground that goes up and down, if the arena has any
    passages = terrain.burrows(world.model)       # and passages that are too low to walk through
    bounds = terrain.extent(world.model)          # half the area's length and width: 6 m and 6 m in the World Chase Tag arena
    line = bounds[0] + terrain.LINE, bounds[1] + terrain.LINE
    floors = {}
    def ledges(name):
        """How high a ledge the robot may climb onto and drop off, and under how low a roof it gets through on hands and knees, as measured of its controller
        (motion.json, `ledges` and `crawl`)."""
        table = motion[name] or MOTION
        table = table if isinstance(table, dict) else json.loads(Path(table).read_text())
        return {**(table.get("ledges", {}) if len(levels) else {}), **({"under": table["crawl"]} if passages and table.get("crawl") else {})}
    for name in (CHASER, EVADER):                 # one map for both robots when they share their crossings
        shared = [floors[n] for n in floors if (proven[n], moves[n], ledges(n)) == (proven[name], moves[name], ledges(name)) and (not passages or "under" in ledges(name))]
        crossings = None if shared else navigate.proven_doors(proven[name], parts) if proven[name] else navigate.doors_from(moves[name], parts)
        floors[name] = shared[0] if shared else navigate.ArenaMap(parts, crossings, radius=radius, tubes=pipes, bounds=bounds, **({"levels": levels} if len(levels) else {}), **({"climb": ledges(name)} if len(levels) or passages else {}),
                                                                  **({"passages": passages} if passages else {}))
    if len(levels):
        world.lift, world.below = levels.footing, levels.below
    if passages:
        world.crouch = terrain.crouching(passages)
    paces = pace if isinstance(pace, dict) else {CHASER: None, EVADER: None}
    people = {}
    if any(p is not None for p in paces.values()):
        ground = person.Ground(floors[CHASER], parts, pipes)
        people = {name: person.embody(world, name, CHASER, ground, paces) for name in (CHASER, EVADER) if paces[name] is not None}
    floor = floors[CHASER]                        # the chaser's: how far apart the two are
    cx, cy, cyaw = STARTS[start]
    cz = 0.30 if start == "plate" else 0.0
    if start == "plate" and Path(arena).stem != ARENA.stem:
        # another arena says itself where its chaser starts, facing north: its site spawn_chaser, of which the place on the floor counts and not the
        # height (in version 1 a chaser fell from 0.8 m into three of the arenas, whose files have the site at the height of a chest)
        (cx, cy, _), cyaw, cz = terrain.sites(world.model, "spawn_chaser")[0], 90.0, 0.0
    ex, ey = spot or evader_place(floor, world, seed, (cx, cy))
    if passages:                                  # who cannot crawl has the half in which it stands
        floors[CHASER].stand_in(cx, cy)
        floors[EVADER].stand_in(ex, ey)
    draws = {name: np.random.default_rng([seed, k]) for k, name in enumerate((CHASER, EVADER, "heading"))}      # nobody's draws touch another's
    world.place(CHASER, cx, cy, math.radians(cyaw), z=cz + floor.lift(cx, cy), seed=10 * seed)
    world.place(EVADER, ex, ey, draws["heading"].uniform(-math.pi, math.pi), z=floor.lift(ex, ey), seed=10 * seed + 1)
    world.settle()
    maps = {id(f): agents.describe(f, parts, world.model) for f in floors.values()}
    alike = floors[CHASER] is floors[EVADER] and release[CHASER].policy is release[EVADER].policy
    contexts = {name: {"seconds": seconds, "arena": maps[id(floors[name])], "world": world, "arena_name": Path(arena).stem,
                       "same_controller": alike, "person": any(other in people for other in floors if other != name),
                       "clock": clock[name]}
                for name in (CHASER, EVADER)}
    players = {name: people.get(name) or PLAYERS[kinds[name]][name](floors[name], draws[name], contexts[name]) for name in (CHASER, EVADER)}
    drivers = {name: people.get(name) or navigate.Driver(floors[name], line, navigate.Motion.read(motion[name] or MOTION, Path(arena).stem), spot_turns=spot_turns[name])
               for name in players}
    for name in players:
        contexts[name]["driver"] = drivers[name]             # for benchmark/gained.py, which changes who steers a robot in the middle of a game
    goals, last, marks, news = dict.fromkeys(players), dict.fromkeys(players, "start"), dict.fromkeys(players, 0), dict.fromkeys(players, False)
    invalid, thinking, decisions = dict.fromkeys(players, 0), dict.fromkeys(players, 0.0), []
    feet, states, ended, steps = {name: Footing() for name in players if name not in people}, [], None, round(seconds / world.dt)
    floor_geom, recent = world.model.geom("floor").id, {name: [] for name in players}
    crossed_line = dict.fromkeys(players)                   # robot -> seconds after which it first touched the floor beyond the line
    due, coming = dict.fromkeys(players, 0), {}             # robot -> the step in which its brain is asked next; the answer it is still at
    began = time.perf_counter()

    def caught(world):
        """None, or whether the chaser, on its feet at this moment, touches the evader with an arm."""
        return None if CHASER in feet and is_down(world.hips(CHASER)) else touching(world)

    def take(name, goal, gait, after):
        goals[name], news[name] = goal, True
        drivers[name].gait, drivers[name].after = gait, after
    for step in range(steps):
        pose = {name: world.pose(name) for name in players}
        here = {name: (float(p[0]), float(p[1])) for name, p in pose.items()}
        for name in [n for n in coming if step >= coming[n][0]]:
            _, answer, row = coming.pop(name)
            take(name, *answer)
            row["counts_from"] = step
        asked = [(name, other) for name, other in ((CHASER, EVADER), (EVADER, CHASER)) if step >= due[name]]
        if asked:
            gap, seen = float(floor.reach(*here[CHASER])[floor.index(*here[EVADER])]), {}
            for name, other in asked:
                if step:                                         # what has happened since it was asked last
                    last[name] = outcome_of(drivers[name], marks[name], goals[name], here[name])
                marks[name] = len(drivers[name].log)
                seen[name] = agents.observe(world, floors[name], parts, name, other, step, steps, last[name], gap)
            for name, (answer, seconds_taken) in ask_all({n: players[n] for n in seen}, seen).items():
                thinking[name] += seconds_taken
                goal, gait, valid, after = agents.read(answer, floors[name], seen[name], free=name in people)
                invalid[name] += not valid
                row = {"step": step, "player": name, "observation": seen[name], "answer": answer, "valid": valid}
                decisions.append(row)
                if getattr(players[name], "replies", None):
                    row["reply"] = players[name].replies[-1]
                if getattr(getattr(players[name], "reply", None), "asked", None):
                    row["asked"] = players[name].reply.asked     # the SHA-256 of the question as its program got it, 16 digits
                wait = 0
                if clock[name]:
                    tokens, computed, wait = thinking_steps(name, players[name], clock[name], world.dt)
                    pays = hasattr(players[name], "reply") or getattr(players[name], "takes_time", False)
                    row.update(tokens=tokens, counts_from=None if wait else step, **({"seconds": computed} if pays and (computed or not tokens) else {}))
                due[name] = step + max(agents.DECIDE_EVERY, wait)
                if wait:
                    coming[name] = step + wait, (goal, gait, after), row
                else:
                    take(name, goal, gait, after)
        commands = {name: drivers[name].command(step, pose[name], world.velocity(name), goals[name], news[name]) for name in players}
        news = dict.fromkeys(players, False)
        touches = world.step(commands, caught)               # between two control steps the physics takes several of its own
        if step % 2 == 0:
            states.append(world.data.qpos.copy())
        now = caught(world)
        touches += [(world.dt, now)] if now is not None else []
        for name in players:
            recent[name] = (recent[name] + [touched(world, name, floor_geom)])[-50:]
            if crossed_line[name] is None and name not in people and over_line(world, name, floor_geom, line):
                crossed_line[name] = round((step + 1) * world.dt, 2)
        pose = {name: world.hips(name) for name in feet}
        fallen = [name for name in feet if feet[name].look(step, pose[name])]
        out = {name: step for name in feet if hips_out(pose[name], line)}
        if touches or fallen or out or step == steps - 1:
            ended = verdict(touches, out, {name: f.since for name, f in feet.items() if f.fallen or f.down})
            break
    if step % 2:
        states.append(world.data.qpos.copy())                # the last moment is always among the states
    simulated = (step + 1) * world.dt
    what, when = ended or ("evaded", None)
    at = step * world.dt + touches[0][0] if what == "tag" else simulated if when is None else (when + 1) * world.dt
    ends = {name: [round(float(v), 2) for v in world.pose(name)[:3]] for name in players}
    summary = {"seed": seed, "players": kinds, "start": start, "evader_start": [ex, ey], "outcome": what,
               "seconds": round(at, 3), "body_tag": what == "tag" and not touches[0][1], "invalid": invalid, "ends": ends,
               "over_line": crossed_line,
               "touched_last_second": {n: sorted(set().union(*recent[n])) for n in players},
               "room_at_end": {n: round(floor.room_at(*ends[n][:2]), 2) for n in players},
               "held_steps": {n: dict(d.held) for n, d in drivers.items()},
               **({"hands": {n: [round(k * world.dt, 2) for k in pair.steps] for n, pair in world.hands.items()}} if world.hands else {}),      # seconds for which each hand held
               "thinking_s": {k: round(v, 2) for k, v in thinking.items()},
               "doors_used": {n: [e["where"] for e in d.log if e["what"] == "over"] for n, d in drivers.items()},
               "stuck": {n: sum(e["what"] == "stuck" for e in d.log) for n, d in drivers.items()},
               "at_end": {n: {"phase": d.phase, "events": d.log[-3:]} for n, d in drivers.items()},
               "real_time_factor": round(simulated / (time.perf_counter() - began), 2)}
    return summary, world, np.array(states), decisions


# ------------------------------------------------------------------------------------------- many chases, from the command line
def game_job(job):
    assets, policy, moves, seed, kinds, start, radius, seconds, out, label, spot_turns, arena, proven, motion = job
    try:
        summary, world, states, decisions = play(svm.Release(assets, policy), moves, seed, kinds, start, radius, seconds,
                                                 spot_turns, arena, proven, motion=motion)
        stem = Path(out) / f"{label}_seed{seed}"
        if seed == 0:
            mujoco.mj_saveModel(world.model, str(Path(out) / f"{label}.mjb"))
        np.savez_compressed(f"{stem}.npz", qpos=states.astype(np.float32), fps=25)
        with open(f"{stem}.jsonl", "w") as file:
            for row in decisions:
                file.write(json.dumps(row) + "\n")
        return summary
    except Exception:
        return {"seed": seed, "error": traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--moves", required=True, help="moves.json written by moves.py")
    parser.add_argument("--doors", help="doors.json written by doors.py: use the moves that the driver itself has proven")
    parser.add_argument("--motion", help="motion.json written by motion.py: how the robot answers its commands (default: as the reference controller)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--chases", type=int, default=16)
    parser.add_argument("--first", type=int, default=0, help="the first seed (default 0; from 1000 on the evader starts anywhere)")
    parser.add_argument("--chaser", choices=tuple(PLAYERS), default="rules")
    parser.add_argument("--evader", choices=tuple(PLAYERS), default="rules")
    parser.add_argument("--start", choices=tuple(STARTS), default="plate")
    parser.add_argument("--seconds", type=float, default=30.0, help="WCT has 20 s; this robot runs at about a third of a "
                        "person's speed, and from the Starter Plate 30 s give an even game (job 2272891)")
    parser.add_argument("--radius", type=float, default=0.30)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--video", action="store_true", help="film the chase of seed 0")
    parser.add_argument("--spot-turns", action="store_true", help="the policy turns on the spot (commands 12 and 13), "
                        "as our own policies do; the released one does not")
    parser.add_argument("--arena", default=str(ARENA), help="arena file (those with _walls have walls 1 m beyond the line, which version 1 needed)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = {CHASER: args.chaser, EVADER: args.evader}
    label = f"game{VERSION}_{args.chaser}_vs_{args.evader}_{args.start}_{args.seconds:g}s_{Path(args.arena).stem}"
    jobs = [(args.assets, args.policy, args.moves, seed, kinds, args.start, args.radius, args.seconds, str(out), label,
             args.spot_turns, args.arena, args.doors, args.motion) for seed in range(args.first, args.first + args.chases)]
    rows = list(processes.each(game_job, jobs, args.workers, lambda job: {"seed": job[3], "error": processes.LOST}))
    (out / f"{label}.json").write_text(json.dumps(rows, indent=1))
    good = [r for r in rows if "error" not in r]
    print(f"\n== game {label}, version {VERSION}: {len(good)} of {len(rows)} ran")
    for r in good:
        print(f"  {r['seed']:>4}{str(tuple(r['evader_start'])):>16}{r['outcome'] + (' body' if r['body_tag'] else ''):>16}"
              f"{r['seconds']:>7.1f}   invalid c/e {r['invalid'][CHASER]}/{r['invalid'][EVADER]}"
              f"   thinking c/e {r['thinking_s'][CHASER]:.1f}/{r['thinking_s'][EVADER]:.1f} s"
              f"   stuck c/e {r['stuck'][CHASER]}/{r['stuck'][EVADER]}"
              f"   held c/e {sum(r['held_steps'][CHASER].values())}/{sum(r['held_steps'][EVADER].values())}")
        if r["outcome"].endswith("fell"):
            who = r["outcome"].split()[0]
            print(f"  {'':>20}{who} fell at {tuple(r['ends'][who][:2])}, {r['room_at_end'][who]:.2f} m from the nearest "
                  f"part; touched in its last second: {', '.join(r['touched_last_second'][who]) or 'nothing'}; "
                  f"{r['at_end'][who]['phase']}, last events {[(e['what'], e['where']) for e in r['at_end'][who]['events']]}")
    if good:
        tags = [r for r in good if r["outcome"] == "tag"]
        print(f"  tags {len(tags)}/{len(good)}" + (f", median {np.median([r['seconds'] for r in tags]):.1f} s" if tags else "")
              + f"; falls {sum(r['outcome'].endswith('fell') for r in good)}"
              + f"; out: chaser {sum(r['outcome'] == CHASER + ' out' for r in good)}, evader {sum(r['outcome'] == EVADER + ' out' for r in good)}")
        for r in good:
            if r["outcome"].endswith(" out"):
                who = r["outcome"].split()[0]
                print(f"  {'':>4}seed {r['seed']}: {who} out at {tuple(r['ends'][who][:2])} after {r['seconds']:.1f} s, "
                      f"touched {', '.join(r['touched_last_second'][who]) or 'nothing'}")
        held = {why: sum(r["held_steps"][n].get(why, 0) for r in good for n in (CHASER, EVADER)) for why in ("stay", "brake", "slow", "line")}
        print("  control steps held standing: " + ", ".join(f"{why} {n}" for why, n in held.items()))
    for r in rows:
        if "error" in r:
            print(r["error"])
            break
    if args.video and good and good[0]["seed"] == 0:
        try:
            render.film(out / f"{label}.mjb", np.load(out / f"{label}_seed0.npz")["qpos"], out / f"{label}_seed0",
                        workers=args.workers)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            print("== game: the film failed")
            return 1
    print(f"== game {label}: {'PASS' if len(good) == len(rows) else 'ERROR'} (ran without errors: {len(good)}/{len(rows)})")
    return 0 if len(good) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
