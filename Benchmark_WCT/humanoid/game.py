#!/usr/bin/env python3
"""Chases under World Chase Tag rules between two players that answer observations (agents.py).

    python humanoid/game.py --moves RESULTS/moves.json --out DIR [--chases 16] [--workers 16] [--chaser rules]
                            [--evader rules] [--start plate|inside] [--seconds 30] [--policy DIR] [--video]

The rules are those of match.py: the chaser starts on the Starter Plate, the evader on open floor at least 4 m away on
foot; a touch ends the chase as a tag, 30 s without one as an escape, a fall as a loss for the one who fell.  Unlike
match.py, players do not steer: every 0.5 s of simulated time each gets an observation and answers where to go
(agents.py), and the simulation waits for both.  Every observation and answer is written to <label>_seed<N>.jsonl, so
that a chase can be read back decision by decision, whoever played it.

Players: `rules` (agents.RuleChaser, agents.RuleEvader).  Language models will be further players.
"""
import argparse
import concurrent.futures
import json
import math
import multiprocessing
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

import agents
import llm
import navigate
import person
import render
import search
import svm
import terrain
from chase import touching
from match import ARENA, CHASER, DOWN, EVADER, EVADER_STARTS, STARTS, APART, touched

LINE = 6.05                       # metres: the official boundary (12.1 m equipment envelope).  With --judge-line, a robot
                                  # touching the floor beyond it is out of bounds (rulebook 1.6.2, 1.6.4).  Off by default:
                                  # this robot cannot leave the Starter Plate's pocket with its feet inside the line (the
                                  # passages beside the frontline brace feet are 0.65 m wide; job 2273461: 53 of 64 chasers
                                  # stepped out there), and judging wall contact instead punished its arm swing (job
                                  # 2273458: 31 of 40).  So by default the walls, 1.0 m beyond the line, just hold robots in.

FRESH = 1000                      # seeds from here on start the evader anywhere on the floor that has room and lies far enough
                                  # from the chaser, drawn by the seed: places that no one can have prepared for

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
    # Plans on the map, without a model (search.py).
    "search": {CHASER: lambda floor, rng, context: search.Searcher(CHASER, floor), EVADER: lambda floor, rng, context: search.Searcher(EVADER, floor)},
    # The rules again, but through the text a language model gets and the parsing of its reply (llm.py): a free test
    # of the whole way from observation to answer.
    "echo": {CHASER: lambda floor, rng, context: llm.TextPlayer(llm.Echo(CHASER), CHASER, context["seconds"],
                                                               context["arena"]),
             EVADER: lambda floor, rng, context: llm.TextPlayer(llm.Echo(EVADER, floor, rng), EVADER,
                                                               context["seconds"], context["arena"])},
}


def stepped_out(world, name, floor_geom, line=LINE):
    """Whether robot `name` touches the floor beyond the official line.  The Starter Plate is equipment, not floor.
    line: metres from the middle to the line, one number or (east-west, south-north)."""
    line_x, line_y = line if isinstance(line, tuple) else (line, line)
    model, data = world.model, world.data
    group = svm.FIRST_ROBOT_GROUP + list(world.pilots).index(name)
    pairs = np.asarray(data.contact.geom[: data.ncon]).reshape(-1, 2)
    for k, (a, b) in enumerate(pairs.tolist()):
        if floor_geom in (a, b) and model.geom_group[b if a == floor_geom else a] == group:
            x, y = data.contact.pos[k][:2]
            if abs(x) > line_x or abs(y) > line_y:
                return True
    return False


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
    if all(hasattr(player, "reply") for player in players.values()):
        with concurrent.futures.ThreadPoolExecutor(len(players)) as pool:
            return dict(zip(observations, pool.map(ask, observations)))
    return {name: ask(name) for name in observations}


def both(value):
    """A setting for each robot: given as one value for both, or as {robot: its own}."""
    return value if isinstance(value, dict) and set(value) == {CHASER, EVADER} else {CHASER: value, EVADER: value}


def play(release, moves, seed, kinds, start, radius, seconds, spot_turns=False, arena=ARENA, judge_line=False, proven=None,
         pace=None, clock=None, line_margin=None):
    """One chase.  proven: doors.json of doors.py; the moves over platforms are then those the driver itself has proven,
    in place of the best of `moves`.  release, moves, spot_turns and proven describe one low-level controller for both
    robots, or as {robot: its own} one for each: then each robot runs under its own policy and uses its own crossings.
    pace: {robot: metres per second or None}: a robot with a pace is a stand-in for a person who runs at it, crosses the
    structures and never falls (person.py); it decides for itself, whatever `kinds` says of it.
    clock: None, and the world waits while a brain thinks; or tokens per second (one number for both, or {robot: its own}),
    and it does not: an answer of n tokens, thinking included, counts from n / clock seconds after its question on.  Until
    then the robot goes on to its last point (before the first answer it stands), and its brain is asked again at the first
    half second after that.  Both brains think at the same time in the time of the game: neither waits for the other, and
    how long a computer really takes changes nothing.  A brain that writes no tokens (the fixed rules) answers at once.
    line_margin: None, and the map gives the boundary line no room; or metres: the line then counts as an obstacle that begins
    so far inside it (terrain.FloorMap), for both robots and for what a brain is told of the floor.  The evader starts where it
    would without it, so that the same seed can be played with and without.
    Returns (summary, world, the states at 25 Hz, the decisions)."""
    release, moves, spot_turns, proven = both(release), both(moves), both(spot_turns), both(proven)
    world, _ = svm.build(release[CHASER], arena, (CHASER, EVADER), "training")
    for name in (CHASER, EVADER):                 # the same robot and camera for every policy (svm.Release checks it)
        world.hand_over(name, release[name])
    parts, pipes = terrain.arena(world.model, (CHASER, EVADER))
    walled = any(name.startswith(agents.WALL) for name in parts)
    bounds = terrain.extent(world.model)          # half the area's length and width: 6 m and 6 m in the World Chase Tag arena
    line = LINE if bounds == (terrain.AREA, terrain.AREA) else (bounds[0] + 0.05, bounds[1] + 0.05)
    # The map ends at the competition area, walls or not: walls 1 m beyond it only catch a robot that strays, and a
    # map reaching them would let the planner and the evader's choices use the floor outside the line.
    floors, crossings = {}, {}
    for name in (CHASER, EVADER):                 # one map for both robots when they share their crossings
        shared = [floors[n] for n in floors if (proven[n], moves[n]) == (proven[name], moves[name])]
        if shared:
            floors[name] = shared[0]
        else:
            crossings[name] = navigate.proven_doors(proven[name], parts) if proven[name] else navigate.doors_from(moves[name], parts)
            floors[name] = navigate.ArenaMap(parts, crossings[name], radius=radius, tubes=pipes, bounds=bounds,
                                             line_margin=line_margin)
    paces = pace if isinstance(pace, dict) else {CHASER: None, EVADER: None}
    people = {}
    if any(p is not None for p in paces.values()):
        ground = person.Ground(floors[CHASER], parts, pipes)
        people = {name: person.embody(world, name, CHASER, ground, paces) for name in (CHASER, EVADER) if paces[name] is not None}
    floor = floors[CHASER]                        # the chaser's: where the evader may start, how far apart the two are
    if line_margin is not None and not any(((f.room > agents.GOAL_ROOM) & (f.chest >= agents.GOAL_CHEST)).any() for f in floors.values()):
        raise ValueError(f"with a line margin of {line_margin:g} m no place in this arena has the room of a goal")
    plain = floor if line_margin is None else navigate.ArenaMap(parts, crossings[CHASER], radius=radius, tubes=pipes, bounds=bounds)
    rng = np.random.default_rng(seed)
    cx, cy, cyaw = STARTS[start]
    cz = 0.30 if start == "plate" else 0.0
    if start == "plate" and Path(arena).stem.removesuffix("_walls") != ARENA.stem:
        # another arena says itself where its chaser starts, facing north: its site spawn_chaser (in the World Chase Tag
        # arena that site is the Starter Plate, the very numbers above)
        (cx, cy, cz), cyaw = terrain.sites(world.model, "spawn_chaser")[0], 90.0
    apart = plain.reach(cx, cy)
    spots = [p[:2] for p in terrain.sites(world.model, "evader_start")] or EVADER_STARTS    # an arena's own, or the Quad's ten
    roomy = [p for p in spots if plain.room[plain.index(*p)] > 0.5 and math.dist(plain.point(plain.index(*p)), p) < 0.1
             and APART <= apart[plain.index(*p)] < np.inf]
    if not roomy:
        raise ValueError("no place for the evader to start")
    ex, ey = roomy[seed % len(roomy)]
    if seed >= FRESH:                             # by the arena alone, not by a controller's crossings: the same place whoever plays
        on_foot = plain.field(cx, cy)
        cells = np.argwhere((plain.room > 0.5) & np.isfinite(on_foot) & (on_foot >= APART))
        ex, ey = (round(float(v), 3) for v in plain.point(tuple(int(v) for v in cells[np.random.default_rng([seed, FRESH]).integers(len(cells))])))
    world.place(CHASER, cx, cy, math.radians(cyaw), z=cz, seed=10 * seed)
    world.place(EVADER, ex, ey, rng.uniform(-math.pi, math.pi), seed=10 * seed + 1)
    world.settle()
    maps = {id(f): agents.describe(f, parts, world.model, judge_line=judge_line) for f in floors.values()}
    alike = floors[CHASER] is floors[EVADER] and release[CHASER].policy is release[EVADER].policy
    contexts = {name: {"seconds": seconds, "arena": maps[id(floors[name])], "world": world, "arena_name": Path(arena).stem,
                       "same_controller": alike, "person": any(other in people for other in floors if other != name),
                       "clock": both(clock)[name]}
                for name in (CHASER, EVADER)}
    players = {name: people.get(name) or PLAYERS[kinds[name]][name](floors[name], rng, contexts[name]) for name in (CHASER, EVADER)}
    drivers = {name: people.get(name) or navigate.Driver(floors[name], spot_turns=spot_turns[name]) for name in players}
    goals, gaits, last, marks = dict.fromkeys(players), dict.fromkeys(players), dict.fromkeys(players, "start"), dict.fromkeys(players, 0)
    invalid, thinking, decisions = dict.fromkeys(players, 0), dict.fromkeys(players, 0.0), []
    down, states, outcome, steps = dict.fromkeys(players, 0), [], None, round(seconds / world.dt)
    floor_geom, recent = world.model.geom("floor").id, {name: [] for name in players}
    began, coming = time.perf_counter(), {}                 # coming, under a clock: robot -> the answer its brain is still at

    def take(name, goal, gait):
        goals[name], gaits[name], marks[name] = goal, gait, len(drivers[name].log)
    for step in range(steps):
        pose = {name: world.pose(name) for name in players}
        here = {name: (float(p[0]), float(p[1])) for name, p in pose.items()}
        for name in [n for n in coming if step >= coming[n][0]]:
            _, goal, gait, row = coming.pop(name)
            take(name, goal, gait)
            row["counts_from"] = step
        if step % agents.DECIDE_EVERY == 0 and len(coming) < len(players):
            gap, seen = float(floor.reach(*here[CHASER])[floor.index(*here[EVADER])]), {}
            for name, other in ((CHASER, EVADER), (EVADER, CHASER)):
                if name in coming:                          # it is still thinking
                    continue
                if step:
                    last[name] = outcome_of(drivers[name], marks[name], goals[name], here[name])
                seen[name] = agents.observe(world, floors[name], parts, name, other, step, steps, last[name], gap)
            for name, (answer, seconds_taken) in ask_all({n: players[n] for n in seen}, seen).items():
                thinking[name] += seconds_taken
                goal, gait, valid = agents.read(answer, floors[name], *((0.0, 0.0) if name in people else ()))
                invalid[name] += not valid
                decisions.append({"step": step, "player": name, "observation": seen[name], "answer": answer, "valid": valid})
                if getattr(players[name], "replies", None):
                    decisions[-1]["reply"] = players[name].replies[-1]
                wait, rate = 0, both(clock)[name]
                if rate:
                    tokens = getattr(players[name], "tokens", None) if hasattr(players[name], "reply") else 0
                    if tokens is None:
                        raise ValueError(f"the {name}'s program does not say how many tokens it wrote: under a clock its "
                                         "line needs \"tokens\" beside \"reply\" (0 for a program that writes none)")
                    wait = math.ceil(round(tokens / rate / world.dt, 6))
                    decisions[-1].update(tokens=tokens, counts_from=step if not wait else None)
                if wait:
                    coming[name] = step + wait, goal, gait, decisions[-1]
                else:
                    take(name, goal, gait)
        for name in players:
            drivers[name].gait = gaits[name]
            if goals[name] is None:
                drivers[name].last = svm.STAND               # so that the next goal is looked at at once
        commands = {name: svm.STAND if goals[name] is None else
                    drivers[name].command(step, pose[name], world.speed(name), goals[name])
                    for name in players}
        world.step(commands)
        if step % 2 == 0:
            states.append(world.data.qpos.copy())
        for name in players:
            down[name] = down[name] + 1 if world.pose(name)[2] < DOWN else 0
            recent[name] = (recent[name] + [touched(world, name, floor_geom)])[-50:]
        arm = touching(world)
        if arm is not None:                       # a tag made before a robot leaves still counts (rulebook 1.6.5)
            outcome = ("tag", round((step + 1) * world.dt, 2), not arm)
            break
        outside = [name for name in players if stepped_out(world, name, floor_geom, line)] if walled and judge_line else []
        if outside:                               # a foot (or anything) on the floor beyond the line: out (1.6, 2.2.2)
            outcome = (f"{outside[0]} out", round((step + 1) * world.dt, 2), False)
            break
        fallen = [name for name in players if down[name] > 25]
        if fallen:
            outcome = (f"{fallen[0]} fell", round((step + 1) * world.dt, 2), False)
            break
    simulated = (step + 1) * world.dt
    outcome = outcome or ("evaded", round(simulated, 2), False)
    ends = {name: [round(float(v), 2) for v in world.pose(name)[:3]] for name in players}
    summary = {"seed": seed, "players": kinds, "start": start, "evader_start": [ex, ey], "outcome": outcome[0],
               "seconds": outcome[1], "body_tag": outcome[2], "invalid": invalid, "ends": ends,
               "touched_last_second": {n: sorted(set().union(*recent[n])) for n in players},
               "room_at_end": {n: round(floor.room_at(*ends[n][:2]), 2) for n in players},
               "held_steps": {n: dict(d.held) for n, d in drivers.items()},
               "thinking_s": {k: round(v, 2) for k, v in thinking.items()},
               "doors_used": {n: [e["where"] for e in d.log if e["what"] == "over"] for n, d in drivers.items()},
               "stuck": {n: sum(e["what"] == "stuck" for e in d.log) for n, d in drivers.items()},
               "at_end": {n: {"phase": d.phase, "events": d.log[-3:]} for n, d in drivers.items()},
               "real_time_factor": round(simulated / (time.perf_counter() - began), 2)}
    return summary, world, np.array(states), decisions


def game_job(job):
    assets, policy, moves, seed, kinds, start, radius, seconds, out, label, spot_turns, arena, judge_line, proven, line_margin = job
    try:
        summary, world, states, decisions = play(svm.Release(assets, policy), moves, seed, kinds, start, radius, seconds,
                                                 spot_turns, arena, judge_line, proven, line_margin=line_margin)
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
    parser.add_argument("--out", required=True)
    parser.add_argument("--chases", type=int, default=16)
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
    parser.add_argument("--arena", default=str(ARENA), help="arena file; arena/wct_quad_walls.xml adds walls 1.0 m "
                        "beyond the official line that hold robots in (touching them is no fault)")
    parser.add_argument("--judge-line", action="store_true", help="with walls: a robot touching the floor beyond the "
                        "official line (6.05 m) is out of bounds; a chaser out loses, an evader out counts as a tag")
    parser.add_argument("--line-margin", type=float, help="metres: plan the robots' ways and goals off the boundary line, which "
                        "then counts as an obstacle that begins so far inside it, for example 0.15 (default: the line takes no room)")
    args = parser.parse_args()
    if args.line_margin is not None and not 0 <= args.line_margin < math.inf:
        parser.error("--line-margin is a number of metres, 0 or more")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kinds = {CHASER: args.chaser, EVADER: args.evader}
    walled = Path(args.arena).resolve() != Path(ARENA).resolve()
    label = (f"game_{args.chaser}_vs_{args.evader}_{args.start}_{args.seconds:g}s" + (f"_{Path(args.arena).stem}" if walled else "")
             + ("_line" if args.judge_line else "") + (f"_margin{args.line_margin:g}" if args.line_margin is not None else ""))
    jobs = [(args.assets, args.policy, args.moves, seed, kinds, args.start, args.radius, args.seconds, str(out), label,
             args.spot_turns, args.arena, args.judge_line, args.doors, args.line_margin) for seed in range(args.chases)]
    with multiprocessing.get_context("spawn").Pool(min(args.workers, args.chases)) as pool:
        rows = pool.map(game_job, jobs, chunksize=1)
    (out / f"{label}.json").write_text(json.dumps(rows, indent=1))
    good = [r for r in rows if "error" not in r]
    print(f"\n== game {label}: {len(good)} of {len(rows)} ran")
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
              + f"; out of bounds: chaser {sum(r['outcome'] == CHASER + ' out' for r in good)}, "
                f"evader {sum(r['outcome'] == EVADER + ' out' for r in good)} (counts as a tag)")
        for r in good:
            if r["outcome"].endswith(" out"):
                who = r["outcome"].split()[0]
                print(f"  {'':>4}seed {r['seed']}: {who} out at {tuple(r['ends'][who][:2])} after {r['seconds']:.1f} s, "
                      f"touched {', '.join(r['touched_last_second'][who])}")
        held = {why: sum(r["held_steps"][n][why] for r in good for n in (CHASER, EVADER)) for why in ("stay", "brake", "slow")}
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
