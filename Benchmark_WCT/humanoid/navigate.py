"""Ways through an arena on the floor and over its platforms, and a driver that takes a robot along them.

The policy only knows "walk", "run", "turn while doing so" and "stand".  What it can do with them at each platform was
measured by moves.py.  Here every move that works becomes a door: a place and a heading to start from, a place where it
ends, and what it costs.  `ArenaMap` finds the quickest way with doors in it; `Driver` follows it and answers with one
command at a time, the same interface a language model will use one level up: say where to go, not how.

On the floor the driver looks ahead: ten times a second it works out where each command would take the robot in the next 1.6 s, and takes
the one that brings it farthest on its way among those after which it can still stop, or turn away, before the line.  How a robot answers a
command is measured once for every controller (motion.py): told to stand, one that runs goes on for a metre.  (Version 1 reckoned with less
and saw corners too late: in nine chases of ten a robot left the arena.)
"""
from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field as data_field
from pathlib import Path

import numpy as np

import svm
from motion import AGES, AHEAD, COMMANDS, LAGS, SAVING, STEPS, TICK, WAYS, Motion, State, moved
from terrain import ASKEW, RELIEF, STEP, FloorMap

PACE = 2.0                       # metres per second that turn seconds into metres of running
SURE = 0.75                      # least measured success of a move that is used
PROVEN, FALLS, TRIALS = 0.90, 0.05, 24     # of the driver's own trials of a door (doors.py): least success, most falls, and how many it takes
LOOK_AHEAD = 0.9                 # metres on a lane
ALIGNED, OFF_LANE = 0.26, 0.30   # radians and metres within which a move may start
# Seven falls of nine in job 2272929 came from a robot that slid past a goal near the 1.1 m frontline board and then turned round on a wide
# arc into it: near a wall the driver brakes early and does not turn round for a goal just behind the robot.
BRAKE = 0.40                     # seconds of its speed that a robot slides after it is told to stand, at a walk
ARRIVE, STAY = 0.30, 0.55        # metres: a robot stops this near its goal; near a wall it does not turn round for
                                 # a goal behind it within STAY
NEAR_WALL = 0.9                  # metres: a goal with less room than this is near a wall
CLOSE = 1.5                      # metres: from here on a robot goes straight for the other one, if nothing stands between them
SPOT_LEFT, SPOT_RIGHT = 12, 13   # turns on the spot: only in our own policies (training/make_clips.py --moves)
# A policy that turns on the spot turns on the Starter Plate too, and then went off its corner on a slant, close to the
# Frontline: nine chasers of 64 stumbled into it there (job 2273958).  Straight off the west or east edge it walks down
# every time (24 of 24, job 2273957), so it turns first and then goes straight, until it is DOWN metres past the edge.
# Over a platform the same robot goes as moves.py tried it: from the run-up point, standing, square to the edge.  A
# robot that lined up while it walked used up its run-up before it was square, or met the edge on a slant: of 768 trials
# with the released policy 238 were given up and 157 fell, though the same moves had worked 4 times of 4 from a
# standing, squared start (job 2274095).
AT_MARK, OFF_MARK = 0.08, 0.38   # metres from the run-up point: near enough to stop; too far to start from
TRUE = 0.10                      # radians off the heading at which the run-up may start
SETTLE = 12                      # control steps of standing, square, before it
LINE_UP, CROSS = 400, 300        # control steps after which a door is given up: before the robot has set out, and before it is over the board; from there on it has as
                                 # long again to come down on the other side, for on foot there is no other way off a board
HOLD = 2.0                       # seconds by which a crossing must be quicker than the way round to be begun: in the middle of it a robot cannot follow what the other one
                                 # does.  Without it, chasers that crossed (7 chases of 96) needed 6 s longer than the same ones on foot
STANDS, ABOVE = 0.78, 0.4        # metres: the pelvis of a robot that stands, above what it stands on; that it must have been above a board it crossed
DOWN, SQUARE = 0.35, 0.20        # metres past the edge; radians off the heading within which it may walk off


# ---- looking ahead
MOVING = tuple(c for c in COMMANDS if c != svm.STAND)
SOON = 3                         # ticks for which a command is held to be given when it is asked whether the robot can still save itself afterwards: it
                                 # looks again after one, but a robot that has begun to walk out is not stopped by the next command
KEEP, CARE = 0.10, 1.0           # metres that hips keep to the line wherever a command takes them; and how much of what a robot that saves itself
                                 # may go too far (Motion.stops, measured for every controller) is kept besides
STAY_WITH = 0.04                 # metres by which another way to save itself must be better: a robot that changes its mind does neither
AT_REST, SLIP = 0.2, 0.02        # metres per second: one that stands nearer to the line than it should may do what takes it no nearer than this many metres
TURN_COST = 1.3                  # metres of way that a radian off the way at the end of the look ahead counts for
SWITCH = 0.12                    # metres of way for which another command is not worth it
ON_STAIRS, ACROSS = 1.5, 1.0     # metres of way that a radian of turning on a stair counts for, and heading across it for the time of the look ahead
AT_ONCE = 6                      # ticks: what a command does on uneven ground in this time counts
SWERVE, SHARP, UNEVEN = 2.0, 1.0, 1.5     # metres of way that a turn at a run costs on a stair, a sharp turn there or on other uneven ground, and a turn at a run on the latter
HIGH, FALL_OFF = 0.35, 1.5       # metres that a robot which runs on raised ground keeps from the edge besides terrain.BRINK; what coming nearer costs
FAR_STOP = 2.0                   # metres from its goal at which a robot may have to be told to stand


@dataclass(frozen=True)
class Door:
    """A move over (`over`) or onto (`up`) a platform: run straight at `edge` along `heading` from `run_up` metres."""
    move: str
    platform: str
    side: str
    gait: int
    run_up: float
    edge: tuple
    heading: tuple
    end: tuple
    top: float
    cost: float                      # metres of way for which it counts
    seconds: float | None = None     # what it takes, as it was measured

    def at(self, distance):
        """The point of the lane `distance` metres before the edge."""
        return self.edge[0] - distance * self.heading[0], self.edge[1] - distance * self.heading[1]

    def lane(self, x, y):
        """(metres still to go to the edge, metres to the left of the lane)."""
        dx, dy = x - self.edge[0], y - self.edge[1]
        return -(dx * self.heading[0] + dy * self.heading[1]), dy * self.heading[0] - dx * self.heading[1]


def over(part, x, y, z):
    """Whether hips at (x, y, z) are over a board, (low corner, high corner), as those of a robot that crosses it, and not beside it."""
    low, high = part
    return low[0] <= x <= high[0] and low[1] <= y <= high[1] and z > high[2] + ABOVE


def proven(d):
    """Whether a door of doors.json was taken well enough: often enough, and with hardly a fall or a robot that ran off."""
    return d["trials"] >= TRIALS and d["over"] / d["trials"] >= PROVEN and (d["fell"] + d.get("out", 0)) / d["trials"] <= FALLS


def proven_doors(path, parts):
    """The doors that the driver itself took well enough in doors.py."""
    out = []
    for d in json.loads(Path(path).read_text())["doors"]:
        if proven(d):
            out.append(Door("over", d["platform"], d["side"], d["gait"], d["run_up"], tuple(d["edge"]), tuple(d["heading"]),
                            tuple(d["end"]), d["top"], PACE * (d["seconds"] * d["trials"] / d["over"] + HOLD), d["seconds"]))
    return out


def doors_from(path, parts, sure=SURE):
    """The doors that moves.py found to work, for each side the gait and run-up that work best."""
    trials, out = json.loads(Path(path).read_text())["trials"], []
    for move in ("up", "over"):
        sides = {}
        for r in trials[move]:
            way = r["way"]
            sides.setdefault((way["platform"], way["side"]), []).append(r)
        for (platform, side), rows in sides.items():
            options = {}
            for r in rows:
                options.setdefault((r["gait"], r["distance"]), []).append(r)
            rated = {k: float(np.mean([r["success"] for r in v])) for k, v in options.items()}
            # A longer run-up leaves room to line up, and neighbouring distances should work too.
            (gait, distance), best = max(rated.items(), key=lambda kv: (round(kv[1], 2), min(kv[0][1], 2.1)))
            if best < sure:
                continue
            way, (low, high) = rows[0]["way"], parts[platform]
            heading, depth = way["heading"], 0.0
            depth = abs((high - low)[0] * heading[0] + (high - low)[1] * heading[1])
            beyond = depth + 0.6 if move == "over" else 0.5 * depth
            seconds = float(np.median([r["seconds"] for r in options[gait, distance] if r["success"]]))
            out.append(Door(move, platform, side, svm.RUN if gait == "run" else svm.WALK, float(distance),
                            tuple(way["edge"]), tuple(heading),
                            (way["edge"][0] + beyond * heading[0], way["edge"][1] + beyond * heading[1]),
                            float(high[2]), seconds * PACE / best))
    return out


# ---- ledges of ground that goes up and down (terrain.Levels): climbed up and dropped off, straight, from a place before them
CLIMB = {"up": 0.0, "down": 0.0}                                 # metres that a controller has not shown (motion.json, `ledges`): it stays off them; stairs and ramps are floor for all
TAKES = {"up": ((0.45, 1.6), (0.60, 3.0), (0.80, 4.0)), "down": ((0.45, 0.8), (0.80, 1.4))}      # (height, seconds more than on the flat), measured by levels/caps.py
LANE, SIDE, BEFORE_LEDGE, BEYOND_LEDGE, HESITATE = 0.5, 0.45, {"up": 0.9, "down": 0.6}, {"up": 0.6, "down": 0.7}, 0.5      # metres between two lanes over a ledge, from a lane to the ledge's end, from the start of a lane to the edge
                                                                 # and from there to its end; seconds by which a ledge must be quicker than the way round
IN_STRIDE = (0.22, 0.28)                                         # radians off the lane and metres beside it with which a robot goes over a ledge without stopping before it


def ledge_doors(floor, climb=None):
    """The doors over the ledges of a floor map: up and down, a lane every half metre, where there is level ground enough on both sides."""
    out, climb = [], {**CLIMB, **(climb or {})}
    for k, (axis, at, first, last, low, high, up) in enumerate(floor.ledges):
        height = high - low
        lanes = [0.5 * (first + last)] if last - first < 2 * SIDE + LANE else list(np.arange(first + SIDE, last - SIDE + 1e-9, (last - first - 2 * SIDE) / max(1, int((last - first - 2 * SIDE) / LANE))))
        if last - first < 2 * SIDE - 0.05:
            continue
        for way in ("up", "down"):
            if height > climb[way] + 0.01:
                continue
            sign = 1.0 if (way == "up") == up else -1.0
            seconds = float(np.interp(height, *zip(*TAKES[way])))
            for lane in lanes:
                point = lambda off: (at + off * sign, lane) if axis == 0 else (lane, at + off * sign)                 # noqa: E731
                before, beyond = (low, high) if way == "up" else (high, low)
                level = all(abs(float(floor.levels.under(*point(o))) - h) < 0.03 for o, h in ((-BEFORE_LEDGE[way], before), (-0.4, before), (-0.2, before), (0.2, beyond), (0.4, beyond), (BEYOND_LEDGE[way], beyond)))
                if level and floor.free[floor._cell(*point(-BEFORE_LEDGE[way]))] and floor.free[floor._cell(*point(BEYOND_LEDGE[way]))]:
                    heading = (sign, 0.0) if axis == 0 else (0.0, sign)
                    out.append(Door("over", f"ledge {k}", way, svm.RUN if way == "up" and height < 0.55 else svm.WALK, BEFORE_LEDGE[way], point(0.0), heading, point(BEYOND_LEDGE[way]), high, PACE * (seconds + 0.8 + HESITATE), seconds + 0.8))
    return out


# ---- low passages (terrain.burrows): through them on hands and knees, for a controller that can (motion.json, `crawl`: the lowest and the highest roof under which it has shown it)
BEFORE_LOW, OUT_OF_IT, UP_AGAIN = 0.95, 0.55, 0.2                # metres from the hips to the mouth when it goes down; from the far mouth to them when its feet are out; and to the end
FROM_FAR = 2.4                                                   # metres from the place before the mouth at which it begins to line up
WALKS_IN = (0.22, 0.16, 0.45)                                    # radians off the lane, metres beside it and metres before the place where it would stop, with which it goes down as it walks
CRAWLS, GOES_DOWN, GETS_UP = 0.48, 2.2, 1.3                      # metres a second on hands and knees; seconds to stop square before the mouth and go down; to stand again


def burrow_doors(floor, passages, roofs):
    """The doors through low passages, both ways, whose roof is neither lower nor higher above the ground than those of `roofs`, (lowest, highest)."""
    out = []
    for name, axis, low, high in passages:
        if not roofs[0] - 0.005 <= high[2] - low[2] <= roofs[1] + 0.005:
            continue
        lane, long = 0.5 * (low[1 - axis] + high[1 - axis]), float(high[axis] - low[axis])
        for side, sign, face in (("on", 1.0, float(low[axis])), ("back", -1.0, float(high[axis]))):
            point = lambda off: (face + off * sign, float(lane)) if axis == 0 else (float(lane), face + off * sign)      # noqa: E731
            level = all(abs((floor.levels.under(*point(o)) if floor.levels else 0.0) - low[2]) < 0.03 for o in (-BEFORE_LOW, -0.5, -0.1, long + 0.1, long + 0.5, long + OUT_OF_IT + UP_AGAIN))
            seconds = GOES_DOWN + (BEFORE_LOW + long + OUT_OF_IT) / CRAWLS + GETS_UP
            if level:
                out.append(Door("over", name, side, svm.CRAWL, BEFORE_LOW, point(0.0), (sign, 0.0) if axis == 0 else (0.0, sign), point(long + OUT_OF_IT + UP_AGAIN), float(high[2]), PACE * (seconds + HESITATE), seconds))
    return out


class ArenaMap(FloorMap):
    """A floor map with doors.  Distances are metres of running; a door costs as much as running in its time."""

    def __init__(self, parts, doors=(), **options):
        climb, passages = options.pop("climb", None), options.pop("passages", ())
        super().__init__(parts, **options)
        self.parts = parts
        if self.levels:
            doors = [*doors, *ledge_doors(self, climb)]
        if passages and climb and climb.get("under"):
            doors = [*doors, *burrow_doors(self, passages, climb["under"])]
        self.steps_down = [(low, high) for low, high in parts.values() if 0.2 < high[2] < 0.45 and high[2] - low[2] < 0.03
                           and min(high[:2] - low[:2]) > 0.6]                                  # the Starter Plate
        self.doors = [d for d in doors if d.move == "over" and self._usable(d)]
        self.ups = [d for d in doors if d.move == "up" and self._usable(d, lands=False)]
        self.starts = [self.index(*d.at(d.run_up)) for d in self.doors]
        self.ends = [self.index(*d.end) for d in self.doors]
        self._ways, self._fields = None, {}                             # the steps from every cell; the last fields of `reach`
        self.passages = tuple(passages)
        if passages:                                                    # halves that only a low passage joins are one floor for whoever gets through
            self.stand_in(*self.point(tuple(int(v) for v in np.argwhere(self.main)[0])))

    def stand_in(self, x, y):
        """From now on the floor is what can be reached from a place and left for it again: for a robot that cannot crawl, the half of a walled arena in which it stands."""
        self.main, self._roomy = self.free & np.isfinite(self.reach(x, y)) & np.isfinite(self.reach(x, y, towards=True)), {}

    def _usable(self, door, lands=True):
        """Both ends of a door must lie on free floor."""
        points = [door.at(door.run_up)] + ([door.end] if lands else [])
        return all(math.dist(self.point(self.index(*p)), p) < 0.25 for p in points)

    def deck_under(self, x, y, z):
        """The low deck that a robot with its pelvis at (x, y, z) stands on, or None."""
        for low, high in self.steps_down:
            if low[0] - 0.05 <= x <= high[0] + 0.05 and low[1] - 0.05 <= y <= high[1] + 0.05 and z > high[2] + STANDS - 0.12:
                return low, high
        return None

    def way_down(self, deck, x, y, yaw, cost):
        """(heading, edge) of the best straight way off a low deck: a side with room to walk on for 1.5 m beyond it, by
        the turn it takes and the way to go from there; None if no side has that room."""
        low, high = deck
        best = None
        for heading, edge in ((0.0, high[0]), (math.pi, low[0]), (math.pi / 2, high[1]), (-math.pi / 2, low[1])):
            hx, hy = math.cos(heading), math.sin(heading)
            off = (edge - x) * hx if abs(hx) > 0.5 else (edge - y) * hy            # metres from the robot to the edge
            ahead = [(x + (off + t) * hx, y + (off + t) * hy) for t in (0.6, 1.0, 1.5, 2.0)]
            if any(abs(px) > self.bounds[0] + 0.4 or abs(py) > self.bounds[1] + 0.4 or self.room_at(px, py) < 0.45 for px, py in ahead):
                continue
            turn = abs(math.atan2(math.sin(heading - yaw), math.cos(heading - yaw)))
            price = cost[self.index(*ahead[0])] + PACE * (turn / 1.5 + off + 0.6)
            if best is None or price < best[0]:
                best = (price, heading, edge)
        return None if best is None else best[1:]

    def reach(self, x, y, towards=False, shut=()):
        """Cost of the quickest way from (x, y) to every free cell, or with `towards` from every cell to (x, y): to be read, not
        written, for the last fields are kept.  shut: indices of doors that may not be used."""
        start, shut = self.index(x, y), frozenset(shut)
        key = start, towards, shut
        if key not in self._fields:
            if len(self._fields) >= 48:
                self._fields.pop(next(iter(self._fields)))
            self._fields[key] = self._search(start, towards, shut)
        return self._fields[key]

    def _steps(self):
        """For every cell, numbered row by row, its free neighbours and what the step to each costs."""
        free, toll, size, out = self.free, self.toll.tolist(), self.size, [()] * self.size ** 2
        open_, steps = free.tolist(), self.steps
        for i, j in np.argwhere(free).tolist():
            ways = []
            for di, dj, length in steps:
                a, b = i + di, j + dj
                if 0 <= a < size and 0 <= b < size and open_[a][b] and not (di and dj and not (open_[a][j] and open_[i][b])):
                    ways.append((a * size + b, length * 0.5 * (toll[i][j] + toll[a][b]) * (self.askew(i, j, di, dj) if self.levels else 1.0)))
            out[i * size + j] = tuple(ways)
        return out

    def askew(self, i, j, di, dj):
        """How much more a step costs on a stair that it does not go straight up or down."""
        if not self.steep[i, j]:
            return 1.0
        along = abs(di * float(self.slope[0, i, j]) + dj * float(self.slope[1, i, j])) / (math.sqrt(2.0) if di and dj else 1.0)
        return 1.0 + ASKEW * (1.0 - min(along, 1.0))

    def _search(self, start, towards, shut):
        """Dijkstra's search over the steps and the doors."""
        if self._ways is None:
            self._ways = self._steps()
        size, ways, far, push, pop = self.size, self._ways, math.inf, heapq.heappush, heapq.heappop
        cost, jumps = [far] * size ** 2, {}
        for k, door in enumerate(self.doors):
            if k not in shut:
                (a, b), (c, d) = (self.ends[k], self.starts[k]) if towards else (self.starts[k], self.ends[k])
                jumps.setdefault(a * size + b, []).append((c * size + d, door.cost))
        begin = start[0] * size + start[1]
        cost[begin], queue = 0.0, [(0.0, begin)]
        while queue:
            here, cell = pop(queue)
            if here > cost[cell]:
                continue
            for other, price in (*jumps[cell], *ways[cell]) if cell in jumps else ways[cell]:
                there = here + price
                if there < cost[other] - 1e-9:
                    cost[other] = there
                    push(queue, (there, other))
        out = np.array(cost).reshape(size, size)
        out.setflags(write=False)
        return out

    def way(self, cost, x, y, longest=4.0, shut=()):
        """(points, door) down a field made with `towards`: the points to the goal or to the first door, if any."""
        if self._ways is None:
            self._ways = self._steps()
        cell, points, travelled, size = self.index(x, y), [], 0.0, self.size
        points.append(self.point(cell))
        while cost[cell] > 0.0 and np.isfinite(cost[cell]) and travelled < longest:
            for k, door in enumerate(self.doors):
                if k not in shut and self.starts[k] == cell and cost[self.ends[k]] + door.cost <= cost[cell] + 1e-6:
                    return points, k
            # the step that the search took: the one after which the cost of the step and what is left come to the least
            value, other = min((float(cost[divmod(n, size)]) + price, n) for n, price in self._ways[cell[0] * size + cell[1]])
            following = divmod(other, size)
            if not cost[following] < cost[cell]:
                break
            travelled += self.cell * math.dist(cell, following)
            cell = following
            points.append(self.point(cell))
        return points, None

    def reachable(self, cost, x, y):
        """The point nearest to (x, y) from which a field made with `towards` leads to its goal."""
        cells = np.argwhere(np.isfinite(cost))
        i, j = (x + self.half) / self.cell, (y + self.half) / self.cell
        return self.point(tuple(int(v) for v in cells[int(np.argmin((cells[:, 0] - i) ** 2 + (cells[:, 1] - j) ** 2))]))


def bearing(position, yaw, goal):
    turn = math.atan2(goal[1] - position[1], goal[0] - position[0]) - yaw
    return math.atan2(math.sin(turn), math.cos(turn))


def steer(floor, position, yaw, goal, gait=None, slack=0.14, side=None):
    """The command that takes a robot towards `goal`, a point it can walk straight to.  It walks over bars on the floor.
    `side` (+1 left, -1 right) fixes which way a big turn goes."""
    distance = math.dist(position, goal)
    turn = bearing(position, yaw, goal)
    if side is not None and abs(turn) > 0.65:
        turn = math.copysign(abs(turn), side)
    ahead = (position[0] + 1.5 * math.cos(yaw), position[1] + 1.5 * math.sin(yaw))
    if floor.crosses_bar(position, ahead):
        gait = svm.WALK
    if gait is None:
        # Running turns need about 1.5 m, so a robot runs only on a clear straight and walks round corners.
        gait = svm.RUN if abs(turn) < 0.5 and distance > 1.2 and floor.sees(position, ahead) else svm.WALK
    if abs(turn) > 0.65:
        return gait + (svm.LEFT_90 if turn > 0 else svm.RIGHT_90)
    if abs(turn) > slack:
        return gait + (svm.LEFT_45 if turn > 0 else svm.RIGHT_45)
    return gait


def way_out(floor, x, y, yaw):
    """The command that takes a stuck robot away from what it stands at (measured in job 2272672)."""
    side = floor.side_of_obstacle(x, y, yaw)
    return svm.RUN + (svm.LEFT_90 if -2.4 < side < -0.9 else svm.RIGHT_90)


@dataclass
class Driver:
    """Takes one robot to a goal.  Call `command` at every control step; it thinks again when it has to."""
    floor: ArenaMap
    line: tuple                                       # (east-west, south-north): metres from the middle to the line
    motion: Motion                                    # how this robot answers its commands (motion.py)
    every: int = 5                                    # control steps between two looks ahead: 10 Hz
    door: int | None = None
    phase: str = "floor"                              # floor, get down, line up, cross, get away
    until: int = 0
    last: int = svm.STAND
    still: int = 0
    banned: dict = data_field(default_factory=dict)   # door index -> step from which it may be used again
    gait: int | None = None                           # svm.WALK to never run on the floor; None lets the driver choose
    after: tuple | None = None                        # (x, y) of the other robot if it goes for that one: then it does not brake near a wall,
                                                      # and with nothing between them it goes straight for it
    log: list = data_field(default_factory=list)
    spot_turns: bool = False                          # the policy turns on the spot (SPOT_LEFT, SPOT_RIGHT)
    held: dict = data_field(default_factory=lambda: {"stay": 0, "brake": 0, "slow": 0, "line": 0})  # looks at which it was told to stand, and why
    off: tuple | None = None                          # (heading, edge) of the way down from a low deck
    marked: bool = False                              # at the run-up point of the door: stopping, squaring, settling
    ready: int = 0                                    # control steps it has stood square there
    began: int = 0                                    # step at which the lining up began
    above: bool = False                               # it has been over the board that it crosses, and not beside it
    stuck_at: tuple = (0.0, 0.0)
    insist: bool = False                              # it does not give up a door because the way has changed: for measuring one (doors.py)
    trail: list = data_field(default_factory=list)    # (x, y, heading) of the last control steps, as many as the motion model looks back, and one more
    given: list = data_field(default_factory=list)    # the commands of the same steps

    def command(self, step, pose, velocity, goal, news=False):
        """The command for this control step.  velocity: over the floor, (east, north) metres per second.  goal: a point of the floor, or None
        to stand.  news: whether the goal, or the wish to stand, is new since the last step."""
        x, y, z, yaw, upright = (float(v) for v in pose)
        speed = float(svm.hypot(*velocity))
        self.trail = [*self.trail[-LAGS * STEPS:], (x, y, yaw)]
        self.last = self._command(step, x, y, z, yaw, upright, speed, goal, news)
        self.given = [*self.given[-LAGS * STEPS:], svm.WALK if self.last == svm.CRAWL else self.last]
        return self.last

    def _command(self, step, x, y, z, yaw, upright, speed, goal, news):
        if goal is None:
            if not self.on_top(z, upright):
                self.still = 0
                return svm.STAND if self.phase != "floor" or speed < 0.3 else self._stand()
            goal = self.floor.point(self.floor.index(x, y))                  # nobody rests on a structure: on over it, or down to the floor
        moving = self.last not in (svm.STAND, SPOT_LEFT, SPOT_RIGHT)       # a turn on the spot is meant to stay put
        self.still = self.still + 1 if moving and speed < 0.15 else 0
        if self.phase == "get away":
            if step < self.until and math.dist((x, y), self.stuck_at) < 0.6 and self._safe(self.last):
                return self.last
            self.phase = "floor"
        if self.still >= 40 and self.phase != "cross" or self.still >= (100 if self.last != svm.CRAWL else 200):
            if self.door is not None:
                self.banned[self.door] = step + 500
            self._note(step, "stuck", (x, y))
            self.phase, self.door, self.above, self.still, self.until, self.stuck_at = "get away", None, False, 0, step + 75, (x, y)
            away = way_out(self.floor, x, y, yaw)
            if self._safe(away):
                return away
            self.phase = "floor"
        if self.phase == "cross":
            return self._cross(step, x, y, z, upright)
        if self.phase == "get down":
            return self._get_down(step, x, y, z, yaw, speed)
        if self.phase == "line up" and not self.insist and (news or step % 10 == 0) and not self._wanted(step, (x, y), goal):
            self.phase, self.door, self.marked = "floor", None, False                 # the way does not lead over it any more
        if self.phase == "line up" and self.spot_turns:
            return self._take_mark(step, (x, y), yaw, speed)
        if self.spot_turns and self.phase == "floor" and self.floor.deck_under(x, y, z) is not None \
                and math.dist((x, y), goal) > ARRIVE:
            cost = self.floor.reach(*goal, towards=True)
            self.off = self.floor.way_down(self.floor.deck_under(x, y, z), x, y, yaw, cost)
            if self.off is not None:
                self.phase, self.until = "get down", step + 400
                self._note(step, "down", round(math.degrees(self.off[0])))
                return self._get_down(step, x, y, z, yaw, speed)
        if news or step % self.every == 0:
            return self._think(step, (x, y), yaw, goal, speed)
        return self.last

    def on_top(self, z, upright):
        """Whether the robot is on a structure: in the middle of a crossing, or standing on something."""
        return self.phase in ("cross", "get down") or z > STANDS + 0.2 and upright > 0.5

    def _now(self, robots=1):
        """What the motion model needs to know of this moment, once for each of some robots that set out from here."""
        while len(self.trail) < LAGS * STEPS + 1:                    # before the first tick it stood
            self.trail.insert(0, self.trail[0])
        given = [svm.STAND] * (LAGS * STEPS + 1 - len(self.given)) + self.given
        past = [moved(self.trail[-1 - (k + 1) * STEPS], self.trail[-1 - k * STEPS]) for k in range(LAGS)]
        return State.of(self.trail[-1], past, [self.motion.number[given[-1 - k * STEPS]] for k in range(AGES - 1)], robots)

    # ---- on the floor
    def _think(self, step, here, yaw, goal, speed):
        shut = {k for k, when in self.banned.items() if when > step}
        if self.phase == "line up":
            return self._line_up(step, here, yaw)
        floor = self.floor
        if self.after is not None and math.dist(here, self.after) < CLOSE and floor.open_to(here, self.after):
            return self._ahead(here, yaw, speed, target=self.after)          # it has the other one before it
        distance = math.dist(here, goal)
        if distance < ARRIVE:
            return self._stand()
        if self.after is None:
            if self.last == svm.STAND and distance < STAY and abs(bearing(here, yaw, goal)) > 0.65 and floor.room_at(*goal) < NEAR_WALL:
                self.held["stay"] += 1               # turning round near a wall for so little is what makes it fall
                return svm.STAND
            if distance < FAR_STOP and math.dist(self._stops_at(), goal) < ARRIVE:
                self.held["brake"] += 1              # told to stand now, it comes to rest at its goal
                return self._stand()
        cost = floor.reach(*goal, towards=True, shut=shut)
        if not math.isfinite(cost[floor.index(*here)]):                       # no way there: as near as there is one
            goal = floor.reachable(floor.reach(*here, shut=shut), *goal)
            cost = floor.reach(*goal, towards=True, shut=shut)
            if math.dist(here, goal) < ARRIVE:
                return self._stand()
        points, door = floor.way(cost, *here, shut=shut)
        if door is not None and math.dist(here, points[-1]) < (1.2 if floor.doors[door].gait != svm.CRAWL else FROM_FAR):
            d = floor.doors[door]
            if d.platform not in floor.parts:                                # a ledge: without a stop, if the robot comes at it straight
                (to_go, aside), off = d.lane(*here), math.atan2(d.heading[1], d.heading[0]) - yaw
                if abs(math.atan2(math.sin(off), math.cos(off))) < IN_STRIDE[0] and abs(aside) < IN_STRIDE[1] and 0.35 < to_go < d.run_up + 0.5:
                    self._note(step, "door", d.platform + " " + d.side)
                    self.phase, self.door, self.until, self.marked, self.last = "cross", door, step + CROSS, False, d.gait
                    return self.last
            self.phase, self.door, self.marked, self.ready, self.began = "line up", door, False, 0, step
            self._note(step, "door", floor.doors[door].platform + " " + floor.doors[door].side)
            return self._take_mark(step, here, yaw, speed) if self.spot_turns else self._line_up(step, here, yaw)
        return self._ahead(here, yaw, speed, cost=cost, points=points, goal=goal)

    def _inside(self, x, y):
        """Metres by which places are inside the line, less what hips keep to it."""
        return np.minimum(self.line[0] - np.abs(x), self.line[1] - np.abs(y)) - KEEP

    def _saved(self, state):
        """By how many metres each of some robots stays inside the line if from now on it saves itself as well as it can: stands, or turns away."""
        n, ways = len(state.x), len(SAVING)
        rest, more = np.repeat(self.motion.stops, n, axis=0).T
        a, b, *_ = self.motion.roll(state.times(ways), np.repeat([self.motion.number[c] for c in SAVING], n), AHEAD)
        middle = state.heading - 0.5 * TICK * state.past[:, 2]                 # the heading halfway through the last tick, in which its way is given
        cos, sin, ahead, left = np.cos(middle), np.sin(middle), state.past[:, 0], state.past[:, 1]
        east, north = np.tile(ahead * cos - left * sin, ways), np.tile(ahead * sin + left * cos, ways)
        # each side of the arena with the margin of the speed at which the robot moves towards it
        sides = ((a, self.line[0], east), (-a, self.line[0], -east), (b, self.line[1], north), (-b, self.line[1], -north))
        kept = [line - at.max(axis=1) - KEEP - CARE * (rest + more * np.maximum(out, 0.0)) for at, line, out in sides]
        return np.minimum.reduce(kept).reshape(ways, n).max(axis=0)

    def _safety(self, commands):
        """Metres by which a robot stays inside the line if it gets each of some commands now, and saves itself as soon as another one can act."""
        x, y, _ = self.trail[-1]
        if min(self.line[0] - abs(x), self.line[1] - abs(y)) > 4.0:
            return np.full(len(commands), 4.0)
        now = self._now(len(commands))
        a, b, _, then = self.motion.roll(now, np.array([self.motion.number[c] for c in commands]), SOON)
        return np.minimum(self._inside(a, b).min(axis=1), self._saved(then))

    def _safe(self, command):
        return float(self._safety([command])[0]) >= 0.0

    def _stand(self):
        """To stand, unless that is not how the robot is best kept inside the line."""
        safe = self._safety(SAVING)
        if safe[0] >= 0.0:
            return SAVING[0]
        self.held["line"] += 1
        worth = safe + STAY_WITH * np.array([c == self.last for c in SAVING])
        return SAVING[int(np.argmax(np.where((safe >= 0.0) | (safe.max() < 0.0), worth, -np.inf)))]      # if one keeps it inside, one of those that do

    def _stops_at(self):
        """Where the robot comes to rest if it is told to stand now."""
        a, b, *_ = self.motion.roll(self._now(), np.array([self.motion.number[svm.STAND]]), AHEAD)
        return float(a[0, -1]), float(b[0, -1])

    def _ahead(self, here, yaw, speed, cost=None, points=None, goal=None, target=None):
        """The command that takes the robot farthest on its way: to `target`, a point it can go straight to, or down the field `cost`."""
        floor, number = self.floor, self.motion.number
        moving = [c for c in MOVING if self.spot_turns or c not in (SPOT_LEFT, SPOT_RIGHT)]
        if self.gait == svm.WALK or floor.crosses_bar(here, (here[0] + 1.5 * math.cos(yaw), here[1] + 1.5 * math.sin(yaw))):
            moving = [c for c in moving if not svm.RUN <= c < svm.ROLL]
        now, row = self._now(len(moving)), np.arange(len(moving))
        x, y, heading, _ = self.motion.roll(now, np.array([number[c] for c in moving]), AHEAD)
        cells = lambda x, y: (np.clip(np.rint((x + floor.half) / floor.cell).astype(int), 0, floor.size - 1), np.clip(np.rint((y + floor.half) / floor.cell).astype(int), 0, floor.size - 1))
        i, j = cells(x, y)
        go = lambda at, start: np.diff(at, axis=1, prepend=start) / TICK             # metres a second over the last tick
        # the room that hips keep to structures, or what the robot has, if less, also if it goes on for a while as it goes: one that turns at a run turns
        # later than foretold, and what it brushes at two metres a second makes it fall.  How much, the driver has tried with this controller (course.py);
        # where the way on is narrower than that, what it leaves, for a robot that keeps more room than there is stays outside
        tight = floor.least(here, target, floor.gear) if target is not None else min(float(floor.gear[floor._cell(*p)]) for p in points)
        late = floor.gear[cells(x + self.motion.late * go(x, here[0]), y + self.motion.late * go(y, here[1]))]
        least = min(self.motion.room, max(WAYS[0][0], float(tight) - 0.03), float(floor.gear[floor._cell(*here)]) - 0.03)
        if target is not None:
            least = min(least, float(floor.gear[floor._cell(*target)]) - 0.10)
        # how long each command does no harm, and what the robot has gained by then
        fine = np.logical_and.accumulate((self._inside(x, y) >= 0.0) & (np.minimum(floor.gear[i, j], late) >= least), axis=1)
        good = np.maximum(fine.sum(axis=1) - 1, 0)
        a, b, h = x[row, good], y[row, good], heading[row, good]
        if target is not None:
            # at every tick, for it will not run past, nor turn on: the best moment counts, of those in which the command has begun to act
            ticks, left = np.arange(AHEAD), np.hypot(x - target[0], y - target[1])
            turn = np.arctan2(target[1] - y, target[0] - x) - heading
            off = np.where(left < 0.5, 0.0, np.abs(np.arctan2(np.sin(turn), np.cos(turn))))
            price = left + 0.5 * TURN_COST * off + 0.4 * TICK * ticks
            price = np.where((ticks <= good[:, None]) & (ticks >= np.minimum(good, SOON - 1)[:, None]), price, np.inf).min(axis=1)
        else:
            price = cost[i[row, good], j[row, good]].copy()
            for k in np.flatnonzero(~np.isfinite(price)):                    # off the map of the free floor: from the nearest free cell on
                cell = floor.index(a[k], b[k])
                price[k] = cost[cell] + 5.0 * math.dist(floor.point(cell), (a[k], b[k])) if math.isfinite(cost[cell]) else 1e6
            price += TURN_COST * np.array([self._astray(cost, a[k], b[k], h[k], goal) for k in row])
            price += TICK * (AHEAD - 1 - good)                                   # time that it will need for another command; what stands behind a target does not matter
        price += np.where(good < 3, 3.0, 0.0)                                    # harm at once
        if floor.levels:                                                         # a stair is taken straight, without turning on it
            steep = floor.steep[i, j] & (np.arange(AHEAD) <= np.maximum(good, SOON)[:, None])
            turning = np.abs(np.diff(heading, axis=1, prepend=yaw))
            across = np.abs(np.cos(heading) * floor.slope[1][i, j] - np.sin(heading) * floor.slope[0][i, j])
            price += ON_STAIRS * (turning * steep).sum(axis=1) + ACROSS * (across * steep).mean(axis=1)
            turns, runs = np.array([c not in (svm.WALK, svm.RUN) for c in moving]), np.array([svm.RUN <= c < svm.ROLL for c in moving])
            sharp = np.array([c in (svm.WALK + svm.LEFT_90, svm.WALK + svm.RIGHT_90, svm.RUN + svm.LEFT_90, svm.RUN + svm.RIGHT_90, SPOT_LEFT, SPOT_RIGHT) for c in moving])
            soon, rough = steep[:, :AT_ONCE].any(axis=1), (floor.relief[i, j][:, :AT_ONCE] > RELIEF).any(axis=1)
            price += SWERVE * (turns & runs & soon) + UNEVEN * (turns & runs & rough) + (SHARP * (sharp & (soon | rough)) if speed > 0.3 else 0.0)
            brink = (floor.ground[i, j] > STEP) & (floor.gear[i, j] < HIGH) & (np.arange(AHEAD) <= np.maximum(good, SOON)[:, None])
            price += FALL_OFF * (runs & brink.any(axis=1))
        if self.last in moving:
            price[moving.index(self.last)] -= SWITCH
        safe = self._safety(moving) >= min(0.0, self._safety([svm.STAND])[0] - SLIP if speed < AT_REST else 0.0)
        if safe.any():
            return moving[int(np.argmin(np.where(safe, np.round(price, 9), np.inf)))]      # rounded: two that are alike are alike on every machine
        return self._stand()

    def _astray(self, cost, x, y, heading, goal):
        """Radians between a heading at a place and the way on from there."""
        points, _ = self.floor.way(cost, x, y, longest=0.6)
        ahead = points[-1] if len(points) > 1 else goal
        if math.dist((x, y), ahead) < 0.25:
            return 0.0
        return abs(bearing((x, y), heading, ahead))

    # ---- over a structure
    def _wanted(self, step, here, goal):
        """Whether the way to the goal still leads over the door that the robot is lining up for."""
        shut = {k for k, when in self.banned.items() if when > step}
        cost, start = self.floor.reach(*goal, towards=True, shut=shut), self.floor.starts[self.door]
        over = float(cost[self.floor.ends[self.door]]) + self.floor.doors[self.door].cost - PACE * HOLD           # it has begun: that it is quicker is enough
        there = self.floor.reach(*here, shut=shut)[start]
        return over + float(there) <= float(cost[self.floor.index(*here)]) + 0.5

    def _get_down(self, step, x, y, z, yaw, speed):
        """Turn on the deck until square to its edge, then walk straight off it."""
        heading, edge = self.off
        along = (x - edge) * math.cos(heading) if abs(math.cos(heading)) > 0.5 else (y - edge) * math.sin(heading)
        if along > DOWN and z < STANDS + 0.12 or step > self.until:
            self.phase, self.off = "floor", None
            self.last = svm.WALK
            return self.last
        turn = math.atan2(math.sin(heading - yaw), math.cos(heading - yaw))
        if self.last in (SPOT_LEFT, SPOT_RIGHT) and abs(turn) > SQUARE:
            self.last = SPOT_LEFT if turn > 0 else SPOT_RIGHT
        elif along < -0.15 and speed < 0.3 and abs(turn) > SQUARE:
            self.last = SPOT_LEFT if turn > 0 else SPOT_RIGHT
        elif abs(turn) > SQUARE:
            self.last = svm.WALK + (svm.LEFT_45 if turn > 0 else svm.RIGHT_45)
        else:
            self.last = svm.WALK
        return self.last

    def _line_up(self, step, here, yaw):
        door = self.floor.doors[self.door]
        to_go, aside = door.lane(*here)
        ahead = math.atan2(door.heading[1], door.heading[0]) - yaw
        ahead = math.atan2(math.sin(ahead), math.cos(ahead))
        if door.run_up - 0.5 < to_go <= door.run_up + 0.15 and abs(ahead) < ALIGNED and abs(aside) < OFF_LANE:
            self.phase, self.until = "cross", step + CROSS
            self.last = door.gait
            return self.last
        if to_go < 0.8 or abs(aside) > 1.5 or to_go > door.run_up + 2.5 or step - self.began > LINE_UP:    # too close to turn, lost, or late
            self._note(step, "missed", (round(to_go, 2), round(aside, 2), round(ahead, 2)))
            self.banned[self.door] = step + 150
            self.phase, self.door = "floor", None
            return way_out(self.floor, *here, yaw)
        target = door.at(max(to_go - LOOK_AHEAD, 0.0))
        return steer(self.floor, here, yaw, target, gait=svm.WALK, slack=0.10)

    def _take_mark(self, step, here, yaw, speed):
        """Walk to the run-up point, stop, turn square to the edge on the spot, stand a moment, then go."""
        door = self.floor.doors[self.door]
        mark = door.at(door.run_up)
        away, (to_go, aside) = math.dist(here, mark), door.lane(*here)
        square = math.atan2(door.heading[1], door.heading[0]) - yaw
        square = math.atan2(math.sin(square), math.cos(square))
        if step - self.began > LINE_UP:
            self._note(step, "missed", (round(to_go, 2), round(aside, 2), round(square, 2)))
            self.banned[self.door] = step + 150
            self.phase, self.door, self.marked = "floor", None, False
            self.last = svm.STAND
            return self.last
        low = door.gait == svm.CRAWL
        if low and not self.marked and door.run_up - 0.05 < to_go < door.run_up + WALKS_IN[2] and abs(square) < WALKS_IN[0] and abs(aside) < WALKS_IN[1] and self.last == svm.WALK:
            self.phase, self.until = "cross", step + CROSS                        # it comes straight at the mouth: down without a stop
            self.last = door.gait
            return self.last
        if self.marked and away > OFF_MARK:
            self.marked = False
        if not self.marked and away < AT_MARK + BRAKE * speed:
            self.marked, self.ready = True, 0
        if self.marked:
            if speed > 0.25 and self.last not in (SPOT_LEFT, SPOT_RIGHT):
                self.last = svm.STAND
            elif abs(square) > (TRUE if self.last in (SPOT_LEFT, SPOT_RIGHT) else 1.5 * TRUE):
                self.last, self.ready = SPOT_LEFT if square > 0 else SPOT_RIGHT, 0
            else:
                self.last, self.ready = svm.STAND, self.ready + 1
                if self.ready > SETTLE and speed < 0.15:
                    self.phase, self.until, self.marked = "cross", step + CROSS, False
                    self.last = door.gait
            return self.last
        if step % 10 == 0 or self.last == svm.STAND:
            aim = door.at(max(to_go - LOOK_AHEAD, door.run_up - 0.6)) if low and to_go > door.run_up + 0.4 else mark      # onto the lane first, so that it comes straight at the mouth
            turn = bearing(here, yaw, aim)
            if abs(turn) > (0.25 if self.last in (SPOT_LEFT, SPOT_RIGHT) else 0.65):
                self.last = SPOT_LEFT if turn > 0 else SPOT_RIGHT
            else:
                self.last = steer(self.floor, here, yaw, aim, gait=svm.WALK, slack=0.10)
        return self.last

    def _cross(self, step, x, y, z, upright):
        door = self.floor.doors[self.door]
        along = (x - door.edge[0]) * door.heading[0] + (y - door.edge[1]) * door.heading[1]
        length = math.dist(door.edge, door.end) - 0.2
        self.above = self.above or (over(self.floor.parts[door.platform], x, y, z) if door.platform in self.floor.parts else along > 0.1)
        if door.gait == svm.CRAWL and along > length:
            self.last = svm.WALK                                     # out on the other side: up again
        if along > length and z < 1.0 and upright > 0.75:
            self._note(step, *(("over", door.platform + " " + door.side) if self.above else ("missed", (round(x, 2), round(y, 2)))))
            self.phase, self.door, self.above = "floor", None, False
            self.last = svm.WALK
        elif step > self.until + CROSS * self.above:
            self._note(step, "missed", (round(x, 2), round(y, 2)))
            self.banned[self.door] = step + 500
            self.phase, self.door, self.above = "floor", None, False
        return self.last

    def _note(self, step, what, where):
        self.log.append({"step": step, "what": what, "where": where})
