"""What a player of a chase sees and what it may answer: the interface between the simulation and whoever decides.

A player is anything with `act(observation) -> action`: the fixed rules below now, a language model later.  Every
DECIDE_EVERY control steps (0.5 s of simulated time) both players get an observation and answer; the simulation waits
for both, so how long a player takes to think does not change the chase, only what it decides.  The driver of
navigate.py carries an answer out until the next one: it plans the way, lines up and crosses platforms.

Observation (a dict that json.dumps can write):
    role, time, time_left
    me, other: {x, y, z, heading (degrees, 0 = east, 90 = north), speed, on ("floor" or a platform), down (its hips are low)}
    apart: metres on foot between the two, the moves over platforms included
    last: what has happened since the last question ("stuck", "crossed", "missed"), else how things stand: "going", "arrived", "standing", "crossing"
Map (once, at the start): the 12 x 12 m area, every solid part with its plan and height, the moves over platforms that
were measured to work (`describe`).

Answers:
    {"go": [x, y]}                go to a point on the floor (the driver chooses the way and the gait)
    {"go": [x, y], "gait": "walk"}   the same without running; "run", the same as no gait, is taken too
    {"stand": true}               stand where it is
Coordinates are numbers.  Anything else, and an answer that asks for both, counts as standing, and is counted.
"""
from __future__ import annotations

import math

import numpy as np

import referee
import svm
import terrain

DECIDE_EVERY = 25                 # control steps between two answers: 0.5 s
GOAL_ROOM = 0.6                   # metres: a goal nearer to an obstacle moves out to the nearest place this far from
                                  # all of them (job 2272929: robots that stopped by the 1.1 m frontline board fell)
GOAL_CHEST = 1.1                  # metres it keeps from anything at chest height: a robot that faces such a board from
                                  # nearer than 1 m walks into it and climbs, even when told to stand (jobs 2272929, 2272962)
AT_IT = 0.5                       # metres: a point this near to the other robot means the robot, and where that one stands, this one may go
FARTHEST = 1000.0                 # metres: a number beyond this is no place


def describe(floor, parts, model=None):
    """The map a player gets at the start: the arena's structures, a floor plan, and the measured moves.

    floor_map: one string per 0.5 m from north (y = 6) to south, one character per 0.5 m from west (x = -6): '.' where
    the middle of a robot can stand on the floor, '#' where it cannot.  In an arena of another size the map runs from
    its north line to its south line and from its west line to its east line (floor.bounds)."""
    half_x, half_y = getattr(floor, "bounds", (6.0, 6.0))
    structures = {}
    for name, (low, high) in parts.items():
        if high[2] < 0.10:
            continue
        group = model.body(int(model.geom_bodyid[model.geom(name).id])).name if model is not None else name
        s = structures.setdefault(group, {"name": group, "low": np.array(low, float), "high": np.array(high, float),
                                          "decks": set()})
        s["low"], s["high"] = np.minimum(s["low"], low), np.maximum(s["high"], high)
        if high[2] - low[2] < 0.03 and min(high[:2] - low[:2]) > 0.3:          # a board one can stand on
            s["decks"].add(round(float(high[2]), 2))
    plan = [{"name": s["name"], "x": [round(float(s["low"][0]), 1), round(float(s["high"][0]), 1)],
             "y": [round(float(s["low"][1]), 1), round(float(s["high"][1]), 1)], "top": round(float(s["high"][2]), 2),
             "decks": sorted(s["decks"])} for s in structures.values()]
    rows = []
    for y in np.arange(half_y - 0.25, -half_y, -0.5):
        row = ""
        for x in np.arange(-half_x + 0.25, half_x, 0.5):
            i0, j0 = floor.index(x - 0.2, y - 0.2), floor.index(x + 0.2, y + 0.2)
            cells = [(i, j) for i in range(min(i0[0], j0[0]), max(i0[0], j0[0]) + 1)
                     for j in range(min(i0[1], j0[1]), max(i0[1], j0[1]) + 1)]
            near = [floor.free[i, j] and abs(floor.point((i, j))[0] - x) < 0.3 and abs(floor.point((i, j))[1] - y) < 0.3
                    for i, j in cells]
            row += "." if sum(near) >= 0.5 * max(len(near), 1) else "#"
        rows.append(row)
    moves = [{"id": k, "through" if d.gait == svm.CRAWL else "over": d.platform, "from_side": d.side, "start": [round(v, 2) for v in d.at(d.run_up)],
              "end": [round(v, 2) for v in d.end], "seconds": round(d.cost / 2.0 if d.seconds is None else d.seconds, 1)} for k, d in enumerate(floor.doors)]
    out = {"area": {"x": [-half_x, half_x], "y": [-half_y, half_y]}, "robot": {"height": 1.32, "run": "about 2 m/s", "walk": "0.9 m/s"},
           "structures": plan, "floor_map": rows, "moves_over_platforms": moves}
    if getattr(floor, "levels", None):                                              # ground that goes up and down
        out["ground"] = ground(floor)
    line_x, line_y = half_x + terrain.LINE, half_y + terrain.LINE
    out["line"] = (f"x = {-line_x:g} and {line_x:g}, y = {-line_y:g} and {line_y:g}: a robot whose hips are beyond it is out; a chaser out has "
                   "lost the chase, an evader out counts as touched")
    return out


def ground(floor):
    """What a player is told of ground that goes up and down: its parts, and its height every half metre.

    parts: by name, the ground they cover and their lowest and highest upper edge.  height_map: like floor_map, one character per 0.5 m: the height of
    the ground there in steps of 0.15 m, 0 to 9."""
    parts = {}
    for name, top, turn, half in zip(floor.levels.names, floor.levels.top, floor.levels.turn, floor.levels.half):
        words = name.removeprefix(terrain.GROUND).split("_")
        label = " ".join(w for w in words if not w.isdigit() and w not in ("up", "down"))          # all steps of one stair together
        corners = np.array([top + a * half[0] * turn[:, 0] + b * half[1] * turn[:, 1] for a in (-1, 1) for b in (-1, 1)])
        p = parts.setdefault(label, [corners.min(axis=0), corners.max(axis=0)])
        p[0], p[1] = np.minimum(p[0], corners.min(axis=0)), np.maximum(p[1], corners.max(axis=0))
    half_x, half_y = floor.bounds
    rows = ["".join(str(min(9, int(round(float(floor.levels.under(x, y)) / 0.15)))) for x in np.arange(-half_x + 0.25, half_x, 0.5)) for y in np.arange(half_y - 0.25, -half_y, -0.5)]
    return {"parts": [{"name": k, "x": [round(float(a[0]), 1), round(float(b[0]), 1)], "y": [round(float(a[1]), 1), round(float(b[1]), 1)],
                       "height": [round(max(0.0, float(a[2])), 2), round(float(b[2]), 2)]} for k, (a, b) in parts.items()], "height_map": rows}


def body(world, name, parts):
    x, y, z, yaw, upright = (float(v) for v in world.pose(name))
    on = "floor"
    for part, (low, high) in parts.items():
        if low[0] <= x <= high[0] and low[1] <= y <= high[1] and 0.25 <= high[2] < z - 0.4:
            on = part
            break
    return {"x": round(x, 2), "y": round(y, 2), "z": round(z, 2), "heading": round(math.degrees(yaw)),
            "speed": round(world.speed(name), 2), "on": on, "down": referee.is_down(world.hips(name)),
            **({} if world.lift is None else {"ground": round(world.ground(x, y, float(world.data.qpos[world.pilots[name].at.root_qpos + 2])), 2)})}      # the height of what it is on


def observe(world, floor, parts, me, other, step, steps, last, apart):
    return {"role": me, "time": round(step * world.dt, 2), "time_left": round((steps - step) * world.dt, 2),
            "me": body(world, me, parts), "other": body(world, other, parts),
            "apart": None if not np.isfinite(apart) else round(float(apart), 1), "last": last}


def number(value):
    """Whether a value of an answer is a number that can be a coordinate."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= FARTHEST          # false for nan, too


def read(answer, floor, observation, free=False):
    """(goal point or None for standing, gait or None, whether the answer was valid, (x, y) of the other robot if the answer goes for it).

    A point moves out to the nearest place with the room of a goal.  Only a point at the other robot, as the observation shows it on the
    floor, needs no more room than that robot has: where it stands, this one may go.  free: for a stand-in for a person, which needs none."""
    nothing = None, None, False, None
    if not isinstance(answer, dict):
        return nothing
    stand, go, gait = answer.get("stand"), answer.get("go"), answer.get("gait")
    if stand is True and "go" not in answer:
        return None, None, True, None
    if stand not in (None, False) or not isinstance(go, (list, tuple)) or len(go) != 2 or not all(map(number, go)) or gait not in (None, "walk", "run"):
        return nothing
    (x, y), gait = map(float, go), svm.WALK if gait == "walk" else None
    room, chest, edge, after = GOAL_ROOM, GOAL_CHEST, terrain.GOAL_LINE, None
    other = observation["other"]
    if free:
        room, chest, edge = 0.0, 0.0, -math.inf
    elif other["on"] == "floor" and math.dist((x, y), (other["x"], other["y"])) <= AT_IT:
        after, cell = (other["x"], other["y"]), floor._cell(other["x"], other["y"])
        room, chest, edge = min(room, float(floor.gear[cell])), min(chest, float(floor.chest[cell])), min(edge, float(floor.edge[cell]))
    return floor.roomy(x, y, room, chest, edge), gait, True, after


class RuleChaser:
    """Go for the other robot."""

    def act(self, obs):
        return {"go": [obs["other"]["x"], obs["other"]["y"]]}


class Still:
    """Stand still, whatever happens: what a brain is worth that does nothing."""

    def act(self, obs):
        return {"stand": True}


class Wanderer:
    """Go from one random place to the next and take no notice of the other robot: what moving about is worth without a
    thought."""

    def __init__(self, floor, rng):
        cells = floor.cells[(floor.cells % 3 == 0).all(axis=1)]
        keep = floor.goals(GOAL_ROOM, GOAL_CHEST)[tuple(cells.T)]
        self.floor, self.cells, self.rng, self.goal, self.since = floor, cells[keep], rng, None, 0.0

    def act(self, obs):
        if self.goal is None or math.dist((obs["me"]["x"], obs["me"]["y"]), self.goal) < 0.6 or obs["time"] - self.since >= 10.0:
            cell = self.cells[int(self.rng.integers(len(self.cells)))]
            self.goal, self.since = [round(v, 2) for v in self.floor.point(tuple(int(v) for v in cell))], obs["time"]
        return {"go": list(self.goal)}


class RuleEvader:
    """Make for the place where the lead over the chaser is greatest; keep it while it stays good."""

    def __init__(self, floor, rng):
        cells = floor.cells[(floor.cells % 3 == 0).all(axis=1)]
        keep = floor.goals(GOAL_ROOM, GOAL_CHEST)[tuple(cells.T)]
        self.floor, self.cells, self.rng, self.goal = floor, cells[keep], rng, None

    def act(self, obs):
        floor, me, other = self.floor, (obs["me"]["x"], obs["me"]["y"]), (obs["other"]["x"], obs["other"]["y"])
        mine, theirs = floor.reach(*me), floor.reach(*other)
        i, j = self.cells.T
        own, his = mine[i, j], theirs[i, j]
        both = np.isfinite(own) & np.isfinite(his)
        own, his = np.where(both, own, 1e3), np.where(both, his, 0.0)
        score = np.where(both, np.minimum(his - own, 3.0) + 0.35 * np.minimum(his, 10.0) - 0.15 * np.minimum(own, 20.0),
                         -np.inf)
        best = int(np.argmax(score + self.rng.uniform(0, 0.05, len(score))))
        if self.goal is not None:
            here = np.flatnonzero((self.cells == self.goal).all(axis=1))
            stale = not len(here) or mine[self.goal] < 0.6 or float(theirs[self.goal]) - float(mine[self.goal]) < 0.5
            if not stale and score[best] < score[here[0]] + 0.8:
                return {"go": [round(v, 2) for v in floor.point(self.goal)]}
        self.goal = tuple(int(v) for v in self.cells[best])
        return {"go": [round(v, 2) for v in floor.point(self.goal)]}
