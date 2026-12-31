"""A brain that solves the chase on the map: no model, only planning.

The floor is cut into places SPACING metres apart.  A situation is a pair of places, one for each robot, and one step is STEP seconds, in
which a robot reaches every place that its driver's way brings it to in that time.  Worked out backwards from the situations in which
the two touch, by value iteration, this gives for every situation how many steps the evader has left if both run as well as they can: the chaser
takes the move after which it is least, the evader the one after which it is most, each knowing that the other answers.  Both robots run
equally fast in it, as they do in the arena.

At every turn the situation is looked up, both robots carried on for LAG seconds as they run now, and the best line of play is followed for a few steps: the
goal is the place where it leads, so that the robot runs through and does not brake for the next corner.  A move against the way a robot
is running costs it time, for it cannot turn on the spot at speed.

The settings below were chosen on 112 starts from seed 1000 on (`--from-seed`), against the fixed rules; the board's starts were not used for it.

It sees what the fixed rules see (agents.py), both robots and the floor map.  Numpy only; a table takes a few seconds and is kept."""
import heapq
import math
import time

import numpy as np

SPACING, STEP = 0.4, 1.0
PACE = {"chaser": 1.2, "evader": 1.2}               # metres a second of running in the open; near obstacles a metre counts for more (FloorMap.toll)
LAG = {"chaser": 0.35, "evader": 0.6}               # seconds
TOUCH = 0.62                                        # metres between two places at which the robots touch
LONGEST, NEVER = 60, 90.0                           # steps that are worked out; the value of what lasts longer
TURN = {"chaser": 0.55, "evader": 0.55}             # steps that running straight back costs
AHEAD = {"chaser": 3.4, "evader": 2.4}              # metres: how far ahead the goal lies
CLOSE, BEYOND = 1.6, 0.7                            # metres: from where the chaser goes for the body, and how far past it
TABLES = {}


class Table:
    """steps[c, e]: how long the evader at place e has left from the chaser at c, the chaser to move."""

    def __init__(self, floor, pace):
        every = max(1, round(SPACING / floor.cell))
        cells = np.argwhere(floor.main & (floor.room > 0.36))
        cells = cells[(cells % every == 0).all(axis=1)]
        self.floor, self.cells = floor, cells
        self.points = np.stack([floor.centre[cells[:, 0]], floor.centre[cells[:, 1]]], axis=1)
        self.number = np.full((floor.size, floor.size), -1)
        self.number[tuple(cells.T)] = np.arange(len(cells))
        toll = 1.0 + 0.35 * (np.minimum(floor.toll, 5.0) - 1.0)
        reach = {role: STEP * pace[role] for role in pace}
        self.moves, self.length = {}, {}
        ways = [self._around(k, toll, max(reach.values())) for k in range(len(cells))]
        for role in pace:
            some = [[(j, d) for j, d in w if d <= reach[role]] for w in ways]
            most = max(map(len, some))
            self.moves[role] = np.array([[j for j, _ in s] + [k] * (most - len(s)) for k, s in enumerate(some)])
            self.length[role] = np.array([[d for _, d in s] + [0.0] * (most - len(s)) for s in some])
        self._solve()

    def _around(self, k, toll, longest):
        """[(place, metres of running)] within `longest` of place k, itself first."""
        floor, start = self.floor, tuple(self.cells[k])
        cost, queue, out = {start: 0.0}, [(0.0, start)], []
        while queue:
            here, (i, j) = heapq.heappop(queue)
            if here > cost[i, j]:
                continue
            if self.number[i, j] >= 0:
                out.append((int(self.number[i, j]), here))
            for di, dj, length in floor.steps:
                a, b = i + di, j + dj
                if not (0 <= a < floor.size and 0 <= b < floor.size and floor.free[a, b]) or (di and dj and not (floor.free[a, j] and floor.free[i, b])):
                    continue
                there = here + length * 0.5 * (toll[i, j] + toll[a, b]) * (floor.askew(i, j, di, dj) if floor.levels else 1.0)
                if there <= longest and there < cost.get((a, b), np.inf) - 1e-9:
                    cost[a, b] = there
                    heapq.heappush(queue, (there, (a, b)))
        return out

    def _solve(self):
        p, n = self.points, len(self.points)
        near = lambda a, b: ((a[..., None, :] - b) ** 2).sum(axis=-1) <= TOUCH ** 2                       # noqa: E731
        touch = near(p, p)                                                                              # [place, place]
        half = {role: near(0.5 * (p[:, None, :] + p[self.moves[role]]), p) for role in self.moves}          # [place, move, other's place]: it passes by
        steps = np.where(touch, 0.0, NEVER).astype(np.float32)
        after = np.empty_like(steps)                                                                   # the evader to move, [c, e]
        for _ in range(LONGEST):
            # the evader's turn: it takes the move with the most steps left, but none that leads through the chaser
            told = steps[:, self.moves["evader"]]                                                       # [c, e, move]
            told = np.where(np.moveaxis(half["evader"], 2, 0), 0.0, told)
            after = np.where(touch, 0.0, 1.0 + told.max(axis=2))
            # the chaser's turn: the move with the fewest, and one that passes the evader touches it
            told = after[self.moves["chaser"]]                                                          # [c, move, e]
            told = np.where(half["chaser"], 0.0, told)
            new = np.where(touch, 0.0, np.minimum(told.min(axis=1), NEVER)).astype(np.float32)
            still = np.array_equal(new, steps)
            steps = new
            if still:
                break
        self.steps, self.after, self.half, self.touch, self.rounds = steps, after.astype(np.float32), half, touch, _ + 1

    def place(self, x, y):
        """The place nearest to a point, as the robot walks."""
        i, j = self.floor.index(x, y)
        far = ((self.cells - (i, j)) ** 2).sum(axis=1)
        return int(np.argmin(far))


def table(floor, pace):
    key = floor.free.tobytes(), floor.room.tobytes(), tuple(sorted(pace.items())), SPACING, STEP, TOUCH, floor.ground.tobytes() if floor.levels else b""
    if key not in TABLES:
        TABLES[key] = Table(floor, pace)
    return TABLES[key]


def carried(robot, floor, lag):
    """Where a robot will be in `lag` seconds if it runs on, as far as the floor allows."""
    x, y = robot["x"], robot["y"]
    way = math.radians(robot["heading"])
    for part in (1.0, 0.6, 0.3):
        a, b = x + part * lag * robot["speed"] * math.cos(way), y + part * lag * robot["speed"] * math.sin(way)
        if floor.free[floor._cell(a, b)]:
            return a, b
    return x, y


class Searcher:
    """The brain `search`, in either role.  Under a clock it pays for its processor time (game.thinking_steps): takes_time, computed."""

    takes_time, tokens, computed = True, 0, 0.0

    def __init__(self, role, floor, **pace):
        self.role, self.floor, self.table = role, floor, table(floor, {**PACE, **pace})

    def turning(self, robot, at, moves):
        """What every move costs a robot for turning: TURN steps for running straight back at a run, less when it is slow."""
        way, step = math.radians(robot["heading"]), self.table.points[moves] - self.table.points[at]
        far = np.hypot(step[:, 0], step[:, 1])
        along = np.where(far > 0, (step[:, 0] * math.cos(way) + step[:, 1] * math.sin(way)) / np.maximum(far, 1e-9), 0.6)
        return TURN[self.role] * min(1.0, robot["speed"] / 1.2) * (1.0 - along) / 2.0

    def act(self, obs):
        began = time.thread_time()
        answer = self.answer(obs)
        self.computed = round(time.thread_time() - began, 3)
        return answer

    def answer(self, obs):
        t, floor, me, other = self.table, self.floor, obs["me"], obs["other"]
        lag = LAG[self.role]
        mine, theirs = t.place(*carried(me, floor, lag)), t.place(*carried(other, floor, lag))
        gap = math.dist((me["x"], me["y"]), (other["x"], other["y"]))
        if self.role == "chaser" and gap < CLOSE and floor.sees((me["x"], me["y"]), (other["x"], other["y"]), 0.3):
            return self.through(me, other, gap)                                 # nothing to plan any more: into it, and not braking before it
        if self.role == "chaser" and floor.levels and t.steps[mine, theirs] >= NEVER:
            return {"go": [round(float(v), 2) for v in carried(other, floor, lag)]}      # whoever keeps running gets away: after it all the same, over the ledges too
        path, at, foe = [], mine, theirs
        for k in range(6):
            moves = t.moves[self.role][at]
            if self.role == "chaser":
                left = np.where(t.half["chaser"][at][:, foe], 0.0, t.after[moves, foe]) + (self.turning(me, at, moves) if k == 0 else 0.0)
                at = int(moves[int(np.argmin(left + 1e-3 * np.hypot(*(t.points[moves] - t.points[foe]).T)))])
                answers = t.moves["evader"][foe]
                foe = int(answers[int(np.argmax(np.where(t.half["evader"][foe][:, at], 0.0, t.steps[at, answers])))])
            else:
                left = np.where(t.half["evader"][at][:, foe], 0.0, t.steps[foe, moves]) - (self.turning(me, at, moves) if k == 0 else 0.0)
                far = np.minimum(floor.reach(*t.points[foe])[tuple(t.cells[moves].T)], 99.0) if floor.levels else np.hypot(*(t.points[moves] - t.points[foe]).T)
                at = int(moves[int(np.argmax(left + 1e-3 * far))])
                answers = t.moves["chaser"][foe]
                foe = int(answers[int(np.argmin(np.where(t.half["chaser"][foe][:, at], 0.0, t.after[answers, at])))])
            path.append(at)
        # the farthest place of the line that the driver's own way leads to along the line, and not round the other side of a block
        cost, walked, goal, here = floor.reach(me["x"], me["y"]), 0.0, path[0], mine
        on_stair = lambda place: bool(floor.levels) and bool(floor.steep[tuple(t.cells[place])])          # noqa: E731 - no goal: the line goes on past it
        for place in path:
            walked += float(np.hypot(*(t.points[place] - t.points[here])))
            here = place
            direct = float(cost[tuple(t.cells[place])])
            if walked > AHEAD[self.role] + 0.4 and not on_stair(goal) or direct < 0.72 * walked - 0.3:
                break
            goal = place
        if on_stair(goal):
            goal = next((place for place in reversed(path[: path.index(goal)]) if not on_stair(place)), goal)
        return {"go": [round(float(v), 2) for v in t.points[goal]]}

    def through(self, me, other, gap):
        x, y = carried(other, self.floor, min(0.5, gap / 2.0))
        dx, dy = x - me["x"], y - me["y"]
        far = math.hypot(dx, dy) or 1.0
        for beyond in (BEYOND, 0.4, 0.2):
            a, b = x + beyond * dx / far, y + beyond * dy / far
            if self.floor.free[self.floor._cell(a, b)] and self.floor.room[self.floor._cell(a, b)] > 0.5:
                return {"go": [round(a, 2), round(b, 2)]}
        return {"go": [round(x, 2), round(y, 2)]}
