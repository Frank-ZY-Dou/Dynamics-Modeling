"""Ways through an arena on the floor and over its platforms, and a driver that takes a robot along them.

The policy only knows "walk", "run", "turn while doing so" and "stand".  What it can do with them at each platform was
measured by moves.py.  Here every move that works becomes a door: a place and a heading to start from, a place where it
ends, and what it costs.  `ArenaMap` finds the quickest way with doors in it; `Driver` follows it and answers with one
command at a time, the same interface a language model will use one level up: say where to go, not how.
"""
from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass, field as data_field
from pathlib import Path

import numpy as np

import svm
from terrain import FloorMap

PACE = 2.0                       # metres per second that turn seconds into metres of running
SURE = 0.75                      # least measured success of a move that is used
PROVEN, FALLS = 0.90, 0.05       # of the driver's own trials of a door (doors.py): least success, most falls
LOOK_AHEAD = 0.9                 # metres on a lane
ALIGNED, OFF_LANE = 0.26, 0.30   # radians and metres within which a move may start
# How the released policy moves, measured on the 38,000 upright frames of job 2272929: a walking turn turns at about
# 0.95 rad/s at any pace, so its radius grows with the pace (0.1 m standing, 0.7 m at 0.7 m/s, 1 m at 0.9 m/s), and a
# robot told to stand slides on for about 0.4 s of its speed.  Seven falls of nine in that job came from a robot that
# slid past a goal near the 1.1 m frontline board and then turned round on a wide arc into it.
TURN_RATE = 0.95                 # radians per second of a walking turn
WALK_PACE = 0.8                  # metres per second that a walking robot settles at, in about half a second
BRAKE = 0.40                     # seconds of its speed that a robot slides after it is told to stand
ARRIVE, STAY = 0.30, 0.55        # metres: a robot stops this near its goal; near a wall it does not turn round for
                                 # a goal behind it within STAY
NEAR_WALL = 0.9                  # metres: a goal with less room than this is near a wall
CLEAR = 0.35                     # metres of room that the arc of a turn keeps, or what the robot has, if less
TURNING = (svm.WALK + svm.LEFT_90, svm.WALK + svm.RIGHT_90)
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
LINE_UP = 500                    # control steps after which a door is given up
STANDS = 0.78                    # metres: the pelvis of a robot that stands, above what it stands on
DOWN, SQUARE = 0.35, 0.20        # metres past the edge; radians off the heading within which it may walk off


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
    cost: float

    def at(self, distance):
        """The point of the lane `distance` metres before the edge."""
        return self.edge[0] - distance * self.heading[0], self.edge[1] - distance * self.heading[1]

    def lane(self, x, y):
        """(metres still to go to the edge, metres to the left of the lane)."""
        dx, dy = x - self.edge[0], y - self.edge[1]
        return -(dx * self.heading[0] + dy * self.heading[1]), dy * self.heading[0] - dx * self.heading[1]


def proven_doors(path, parts):
    """The doors that the driver itself took well enough in doors.py."""
    out = []
    for d in json.loads(Path(path).read_text())["doors"]:
        if d["over"] / d["trials"] >= PROVEN and d["fell"] / d["trials"] <= FALLS:
            out.append(Door("over", d["platform"], d["side"], d["gait"], d["run_up"], tuple(d["edge"]), tuple(d["heading"]),
                            tuple(d["end"]), d["top"], d["seconds"] * PACE * d["trials"] / d["over"]))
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


class ArenaMap(FloorMap):
    """A floor map with doors.  Distances are metres of running; a door costs as much as running in its time."""

    def __init__(self, parts, doors=(), **options):
        super().__init__(parts, **options)
        self.steps_down = [(low, high) for low, high in parts.values() if 0.2 < high[2] < 0.45 and high[2] - low[2] < 0.03
                           and min(high[:2] - low[:2]) > 0.6]                                  # the Starter Plate
        self.doors = [d for d in doors if d.move == "over" and self._usable(d)]
        self.ups = [d for d in doors if d.move == "up" and self._usable(d, lands=False)]
        self.starts = [self.index(*d.at(d.run_up)) for d in self.doors]
        self.ends = [self.index(*d.end) for d in self.doors]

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
        """Cost of the quickest way from (x, y) to every free cell, or with `towards` from every cell to (x, y).

        shut: indices of doors that may not be used."""
        cost = np.full((self.size, self.size), np.inf)
        start = self.index(x, y)
        cost[start] = 0.0
        jumps = {}
        for k, door in enumerate(self.doors):
            if k not in shut:
                here, there = (self.ends[k], self.starts[k]) if towards else (self.starts[k], self.ends[k])
                jumps.setdefault(here, []).append((there, door.cost))
        queue = [(0.0, start)]
        free, toll, size = self.free, self.toll, self.size
        while queue:
            here, (i, j) = heapq.heappop(queue)
            if here > cost[i, j]:
                continue
            for (a, b), price in jumps.get((i, j), ()):
                if here + price < cost[a, b] - 1e-9:
                    cost[a, b] = here + price
                    heapq.heappush(queue, (cost[a, b], (a, b)))
            for di, dj, length in self.steps:
                a, b = i + di, j + dj
                if not (0 <= a < size and 0 <= b < size and free[a, b]):
                    continue
                there = here + length * 0.5 * (toll[i, j] + toll[a, b])
                if there < cost[a, b] - 1e-9:
                    if di and dj and not (free[a, j] and free[i, b]):
                        continue
                    cost[a, b] = there
                    heapq.heappush(queue, (there, (a, b)))
        return cost

    def way(self, cost, x, y, longest=4.0, shut=()):
        """(points, door) down a field made with `towards`: the points to the goal or to the first door, if any."""
        cell, points, travelled = self.index(x, y), [], 0.0
        points.append(self.point(cell))
        while cost[cell] > 0.0 and np.isfinite(cost[cell]) and travelled < longest:
            for k, door in enumerate(self.doors):
                if k not in shut and self.starts[k] == cell and cost[self.ends[k]] + door.cost <= cost[cell] + 1e-6:
                    return points, k
            options = [(cost[cell[0] + di, cell[1] + dj], (cell[0] + di, cell[1] + dj), length)
                       for di, dj, length in self.steps
                       if 0 <= cell[0] + di < self.size and 0 <= cell[1] + dj < self.size]
            value, following, length = min(options, key=lambda option: option[0])
            if value >= cost[cell]:
                break
            cell, travelled = following, travelled + length
            points.append(self.point(cell))
        return points, None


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


def arc_room(floor, position, yaw, turn, speed, dt=0.1):
    """Least room on the way of a walking turn through `turn` radians (sign: + left) by a robot now at `speed`."""
    (x, y), heading, v, turned, least = position, yaw, speed, 0.0, math.inf
    while turned < abs(turn):
        v += (WALK_PACE - v) * min(1.0, dt / 0.5)
        heading += math.copysign(TURN_RATE * dt, turn)
        turned += TURN_RATE * dt
        x, y = x + v * dt * math.cos(heading), y + v * dt * math.sin(heading)
        least = min(least, floor.room_at(x, y))
    return least


def safer_side(floor, position, yaw, turn, speed):
    """(side, clear): which way to make a big turn, +1 left or -1 right, and whether that way keeps clear of
    obstacles.  The shorter way unless only the longer one keeps clear; when neither does, the one with more room."""
    need = min(CLEAR, floor.room_at(*position) - 0.02)
    other = turn - math.copysign(2 * math.pi, turn)
    near, far = arc_room(floor, position, yaw, turn, speed), arc_room(floor, position, yaw, other, speed)
    short, long_way = (1 if turn > 0 else -1), (1 if other > 0 else -1)
    if near >= need:
        return short, True
    if far >= need:
        return long_way, True
    return (short if near >= far else long_way), False


def slides_clear(floor, position, yaw, speed):
    """Whether a robot told to stand now slides to a stop clear of obstacles and of bars on the floor (job 2272962:
    four robots told to stand at walking pace slid onto the foot of the west frontline brace and fell there)."""
    reach = BRAKE * speed
    for share in (0.5, 1.0):
        x, y = position[0] + share * reach * math.cos(yaw), position[1] + share * reach * math.sin(yaw)
        if floor.room_at(x, y) < CLEAR or floor.bar_at(x, y) < CLEAR:
            return False
    return True


def way_out(floor, x, y, yaw):
    """The command that takes a stuck robot away from what it stands at (measured in job 2272672)."""
    side = floor.side_of_obstacle(x, y, yaw)
    return svm.RUN + (svm.LEFT_90 if -2.4 < side < -0.9 else svm.RIGHT_90)


@dataclass
class Driver:
    """Takes one robot to a goal.  Call `command` at every control step; it thinks again when it has to."""
    floor: ArenaMap
    every: int = 10                                   # control steps between two looks at the way: 5 Hz
    door: int | None = None
    phase: str = "floor"                              # floor, get down, line up, cross, get away
    until: int = 0
    last: int = svm.STAND
    still: int = 0
    banned: dict = data_field(default_factory=dict)   # door index -> step from which it may be used again
    gait: int | None = None                           # svm.WALK to never run on the floor; None lets steer choose
    log: list = data_field(default_factory=list)
    side: int | None = None                           # the way a big turn under way goes: +1 left, -1 right
    spot_turns: bool = False                          # the policy turns on the spot (SPOT_LEFT, SPOT_RIGHT)
    held: dict = data_field(default_factory=lambda: {"stay": 0, "brake": 0, "slow": 0})  # control steps held standing
    off: tuple | None = None                          # (heading, edge) of the way down from a low deck
    marked: bool = False                              # at the run-up point of the door: stopping, squaring, settling
    ready: int = 0                                    # control steps it has stood square there
    began: int = 0                                    # step at which the lining up began

    def command(self, step, pose, speed, goal, cost=None):
        """The command for this control step.  `cost` is a field towards the goal, if the caller has one."""
        x, y, z, yaw, upright = (float(v) for v in pose)
        moving = self.last not in (svm.STAND, SPOT_LEFT, SPOT_RIGHT)       # a turn on the spot is meant to stay put
        self.still = self.still + 1 if moving and speed < 0.15 else 0
        if self.phase == "get away":
            if step < self.until:
                return self.last
            self.phase = "floor"
        if self.still >= 40 and self.phase != "cross" or self.still >= 100:
            if self.door is not None:
                self.banned[self.door] = step + 500
            self._note(step, "stuck", (x, y))
            self.phase, self.door, self.still, self.until = "get away", None, 0, step + 75
            self.last = way_out(self.floor, x, y, yaw)
            return self.last
        if self.phase == "cross":
            return self._cross(step, x, y, z, upright)
        if self.phase == "get down":
            return self._get_down(step, x, y, z, yaw, speed)
        if self.phase == "line up" and self.spot_turns:
            return self._take_mark(step, (x, y), yaw, speed)
        if self.spot_turns and self.phase == "floor" and self.floor.deck_under(x, y, z) is not None \
                and math.dist((x, y), goal) > ARRIVE:
            cost = cost if cost is not None else self.floor.reach(*goal, towards=True)
            self.off = self.floor.way_down(self.floor.deck_under(x, y, z), x, y, yaw, cost)
            if self.off is not None:
                self.phase, self.until, self.side = "get down", step + 400, None
                self._note(step, "down", round(math.degrees(self.off[0])))
                return self._get_down(step, x, y, z, yaw, speed)
        if step % self.every == 0 or self.last == svm.STAND:
            self.last = self._think(step, (x, y), yaw, goal, cost, speed)
        return self.last

    def _think(self, step, here, yaw, goal, cost, speed=0.0):
        shut = {k for k, when in self.banned.items() if when > step}
        if self.phase == "line up":
            return self._line_up(step, here, yaw)
        distance = math.dist(here, goal)
        if distance < ARRIVE:
            self.side = None
            return svm.STAND
        near_wall = self.floor.room_at(*goal) < NEAR_WALL
        if near_wall and self.last == svm.STAND and distance < STAY and abs(bearing(here, yaw, goal)) > 0.65:
            self.held["stay"] += 1                   # turning round near a wall for so little is what makes it fall
            return svm.STAND
        if near_wall and distance < ARRIVE + BRAKE * speed:
            self.held["brake"] += 1                  # it would slide past the goal, towards the wall
            return svm.STAND
        if cost is None:
            cost = self.floor.reach(*goal, towards=True, shut=shut)
        points, door = self.floor.way(cost, *here, shut=shut)
        if door is not None and math.dist(here, points[-1]) < 1.2:
            self.phase, self.door, self.marked, self.ready, self.began = "line up", door, False, 0, step
            self._note(step, "door", self.floor.doors[door].platform + " " + self.floor.doors[door].side)
            return self._take_mark(step, here, yaw, speed) if self.spot_turns else self._line_up(step, here, yaw)
        best = goal
        if len(points) >= 3 or door is not None:
            best = points[min(1, len(points) - 1)]
            for point in points[1:]:
                if math.dist(points[0], point) > 2.5 or not self.floor.sees(points[0], point):
                    break
                best = point
        turn = bearing(here, yaw, best)
        if abs(turn) <= 0.65:
            self.side = None
        elif self.last in (SPOT_LEFT, SPOT_RIGHT):
            return self.last                         # a turn on the spot goes on until the way lies ahead
        elif self.side is None or self.last not in TURNING:
            side, clear = safer_side(self.floor, here, yaw, turn, speed)
            if not clear and speed > 0.3 and slides_clear(self.floor, here, yaw, speed):
                self.held["slow"] += 1               # neither way round keeps clear at this pace: stand, then turn
                return svm.STAND
            if not clear and self.spot_turns and speed <= 0.3:
                self.side = None
                return SPOT_LEFT if turn > 0 else SPOT_RIGHT
            self.side = side
        return steer(self.floor, here, yaw, best, gait=self.gait, side=self.side)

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
        if to_go <= door.run_up + 0.15 and abs(ahead) < ALIGNED and abs(aside) < OFF_LANE:
            self.phase, self.until = "cross", step + 600
            self.last = door.gait
            return self.last
        if to_go < 0.8 or abs(aside) > 1.5 or to_go > door.run_up + 2.5:         # too close to turn, or lost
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
                    self.phase, self.until, self.marked = "cross", step + 600, False
                    self.last = door.gait
            return self.last
        if step % self.every == 0 or self.last == svm.STAND:
            turn = bearing(here, yaw, mark)
            if abs(turn) > (0.25 if self.last in (SPOT_LEFT, SPOT_RIGHT) else 0.65):
                self.last = SPOT_LEFT if turn > 0 else SPOT_RIGHT
            else:
                self.last = steer(self.floor, here, yaw, mark, gait=svm.WALK, slack=0.10)
        return self.last

    def _cross(self, step, x, y, z, upright):
        door = self.floor.doors[self.door]
        along = (x - door.edge[0]) * door.heading[0] + (y - door.edge[1]) * door.heading[1]
        length = math.dist(door.edge, door.end) - 0.2
        if along > length and z < 1.0 and upright > 0.75:
            self._note(step, "over", door.platform + " " + door.side)
            self.phase, self.door = "floor", None
            self.last = svm.WALK
        elif step > self.until:
            self.banned[self.door] = step + 500
            self.phase, self.door = "floor", None
        return self.last

    def _note(self, step, what, where):
        self.log.append({"step": step, "what": what, "where": where})
