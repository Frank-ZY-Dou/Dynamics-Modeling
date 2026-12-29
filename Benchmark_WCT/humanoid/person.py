"""A stand-in for a person: an opponent that plays tag as an athlete does, at any speed from standing still to full pace.

How good is a robot at tag, measured by people?  Win rates between robots cannot say: two bad players also share their
wins.  So a robot plays against a stand-in for an athlete in slow motion, and the speed of the motion is the scale
(benchmark/human_scale.py).  What the stand-in is:

  body     the robot's own, carried along kinematically: a touch is a touch between the same two shapes; it never falls
  pace     metres per second over the floor, turning at once; over a structure half of that.  Unlike the robots it is
           not bound to the floor: it crosses every platform, board and frame of the arena, as athletes do.  It does not
           stop on them, nor on floor that no robot can reach: whoever chases it can get to where it stands
  mind     as chaser it takes the quickest way to the other and, within REACH, goes straight for it; as evader it stays
           where it is while the chaser is more than CALM seconds away (the longer, the slower it is itself), then goes
           to the nearest place that is so again.  If there is none it goes where it is safe the longest: of all places
           it can reach by a way on which it is everywhere before the chaser, the one the chaser takes longest to get to,
           rather in the open than in a corner

`embody` puts it in the place of one robot of a world; game.play does so for every robot that is given a pace.
"""
from __future__ import annotations

import heapq
import math

import mujoco
import numpy as np

import svm
from terrain import hypot

SLOWER = 2.0                     # over a structure a metre takes twice as long as on the floor
REACH = 1.5                      # metres within which a chaser goes straight for the other, looking at every control step
CALM, SPARE = 6.0, 0.25          # seconds of lead at which an evader rests; least lead on its way
ARM = 0.6                        # metres between two pelvises at which one touches the other
ROBOT_PACE = 1.5                 # metres per second that an evader expects of a chasing robot
STEP_UP = 0.35                   # metres before and behind a board over which the body rises and comes down
OPEN, AROUND_IT = 2.0, 2.5       # seconds that open ground on all sides is worth to an evader; metres that it looks around
OVER = 1.25                      # metres: boards up to this height are crossed on top, higher ones underneath
TOUCH = 1 << 6                   # the contact bit of a stand-in: it meets the other robot, and nothing else
AROUND = tuple((i, j, math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)


class Ground:
    """The arena as a person sees it: floor, structures to be crossed, and how high they are.  Cells are numbered row by
    row; ways are searched over lists, which plain Python walks through several times as fast as arrays."""

    def __init__(self, floor, parts, tubes):
        self.floor, self.size, self.cell, self.half = floor, floor.size, floor.cell, floor.half
        x, y = floor.centre[:, None], floor.centre[None, :]
        self.inside = (np.abs(x) <= floor.bounds[0] + 1e-9) & (np.abs(y) <= floor.bounds[1] + 1e-9)
        self.slow = np.where(floor.free, 1.0, SLOWER)
        self.stand = (floor.main & self.inside).ravel().tolist()    # where it may stop: floor that a robot can reach
        reach = int(round(AROUND_IT / self.cell))                   # how open the ground is: 1 floor on all sides, 0 none
        total = np.pad(np.where(self.inside, 1.0 / self.slow, 0.0), reach).cumsum(axis=0).cumsum(axis=1)
        total, wide = np.pad(total, ((1, 0), (1, 0))), 2 * reach + 1
        self.open = ((total[wide:, wide:] - total[:-wide, wide:] - total[wide:, :-wide] + total[:-wide, :-wide]) / wide ** 2).ravel().tolist()
        self.top = np.zeros((self.size, self.size))
        for name, (low, high) in parts.items():
            if name in tubes or not 0.10 < high[2] <= OVER:
                continue
            gap = hypot(np.maximum(np.maximum(low[0] - x, x - high[0]), 0.0), np.maximum(np.maximum(low[1] - y, y - high[1]), 0.0))
            self.top = np.maximum(self.top, high[2] * (1.0 - gap / STEP_UP).clip(min=0.0))
        self.over = self._neighbours(self.inside, self.slow)        # for a person: metres of floor that a step is worth
        self.on_foot = self._neighbours(floor.free, np.ones_like(self.slow), corners=False)       # for a robot: metres

    def _neighbours(self, allowed, slow, corners=True):
        """For every cell its allowed neighbours and what the step to each costs.  corners: may a step cut a corner?"""
        size, out = self.size, [()] * self.size ** 2
        for i, j in np.argwhere(allowed).tolist():
            steps = []
            for di, dj, length in AROUND:
                a, b = i + di, j + dj
                if 0 <= a < size and 0 <= b < size and allowed[a, b] and (corners or not (di and dj) or allowed[a, j] and allowed[i, b]):
                    steps.append((a * size + b, float(length * self.cell * 0.5 * (slow[i, j] + slow[a, b]))))
            out[i * size + j] = tuple(steps)
        return out

    def index(self, x, y):
        return (min(max(int(round((x + self.half) / self.cell)), 0), self.size - 1),
                min(max(int(round((y + self.half) / self.cell)), 0), self.size - 1))

    def number(self, x, y):
        i, j = self.index(x, y)
        return i * self.size + j

    def point(self, number):
        return self.floor.point(divmod(number, self.size))

    def seconds(self, a, b, pace):
        """How long it takes to go straight from a to b."""
        far = math.dist(a, b)
        count = max(2, int(far / (0.5 * self.cell)) + 1)
        i = np.clip(np.rint((np.linspace(a[0], b[0], count) + self.half) / self.cell).astype(int), 0, self.size - 1)
        j = np.clip(np.rint((np.linspace(a[1], b[1], count) + self.half) / self.cell).astype(int), 0, self.size - 1)
        return far * float(self.slow[i, j].mean()) / pace if self.inside[i, j].all() else math.inf

    def search(self, start, pace, stop, allowed=None):
        """Quickest ways of a person from `start`: Dijkstra's search until stop(cell, seconds) is true.  allowed: the
        latest time at which each cell may be entered.  Returns (the cell it stopped at or None, seconds, came from)."""
        begin, far = self.number(*start), math.inf
        seconds, came, done = [far] * self.size ** 2, [-1] * self.size ** 2, bytearray(self.size ** 2)
        seconds[begin], queue, over, rate, push, pop = 0.0, [(0.0, begin)], self.over, 1.0 / pace, heapq.heappush, heapq.heappop
        while queue:
            here, cell = pop(queue)
            if done[cell]:
                continue
            done[cell] = 1
            if stop(cell, here):
                return cell, seconds, came
            for other, metres in over[cell]:
                there = here + metres * rate
                if there < seconds[other] - 1e-9 and (allowed is None or there < allowed[other]):
                    seconds[other], came[other] = there, cell
                    push(queue, (there, other))
        return None, seconds, came

    def way(self, came, cell):
        out = [cell]
        while came[out[-1]] >= 0:
            out.append(came[out[-1]])
        return [self.point(c) for c in reversed(out)]

    def robot_metres(self, x, y):
        """Metres on foot for a robot from (x, y) to every cell, and to the parts of a structure within its reach."""
        floor, size, cell = self.floor, self.size, self.cell
        i, j = floor.index(x, y)
        far, begin, on_foot, push, pop = [math.inf] * size ** 2, i * size + j, self.on_foot, heapq.heappush, heapq.heappop
        far[begin] = math.dist(floor.point((i, j)), (x, y))
        queue = [(far[begin], begin)]
        while queue:
            here, at = pop(queue)
            if here > far[at]:
                continue
            for other, metres in on_foot[at]:
                there = here + metres
                if there < far[other] - 1e-9:
                    far[other] = there
                    push(queue, (there, other))
        far = np.array(far).reshape(size, size)
        for _ in range(int(0.5 / cell)):
            wide = np.pad(far, 1, constant_values=np.inf)
            near = np.min([wide[1 + di: 1 + di + size, 1 + dj: 1 + dj + size] + length * cell for di, dj, length in AROUND], axis=0)
            far = np.where(floor.free, far, np.minimum(far, near))
        return far


class Person:
    """The body, the driver and the mind of one robot in one: it stands in for svm.Pilot, navigate.Driver and a player."""

    spot_turns, gait, after, moves_itself = True, None, None, True

    def __init__(self, world, name, other, chasing, ground, pace, other_pace=None):
        """other_pace: metres per second if the other is a person too, None for a robot."""
        self.world, self.name, self.other, self.chasing, self.ground = world, name, other, chasing, ground
        self.pace, self.other_pace, self.at = float(pace), other_pace, world.pilots[name].at
        self.log, self.held, self.phase, self.last = [], {"stay": 0, "brake": 0, "slow": 0}, "floor", svm.STAND
        self.place, self.yaw, self.velocity, self.route, self.up, self.ticks = None, 0.0, (0.0, 0.0), [], False, 0

    # ---- what the world asks of a pilot
    def reset(self, seed=0):
        self.place = None

    def think(self, data, command):
        """Joint targets: it keeps the standing pose.  A command to stand stops it."""
        self._find()
        if command == svm.STAND:
            self.velocity = (0.0, 0.0)
        self._write()
        return self.world.stance_joints

    def carry(self):
        """The end of a control step: the body is where its pace has taken it, whatever it touched on the way."""
        dt = self.world.dt
        self.place = (self.place[0] + self.velocity[0] * dt, self.place[1] + self.velocity[1] * dt)
        self._write()

    # ---- what the game asks of a player
    def act(self, observation):
        """Look at the game and choose a way; the answer names its end, as a brain's answer does."""
        self._find()
        them = tuple(float(v) for v in self.world.pose(self.other)[:2])
        self.route = [] if self.pace <= 0 else self._after(them) if self.chasing else self._away(them)
        if not self.route:
            return {"stand": True}
        return {"go": [round(v, 2) for v in self.route[-1]]}

    def _after(self, them):
        half_x, half_y = self.ground.floor.bounds
        goal = self.ground.number(min(max(them[0], -half_x), half_x), min(max(them[1], -half_y), half_y))
        cell, _, came = self.ground.search(self.place, self.pace, lambda c, _: c == goal)
        return [] if cell is None else self.ground.way(came, cell)[1:] + [them]

    def _away(self, them):
        ground = self.ground
        if self.other_pace is None:                                    # when the chaser could touch it at each cell
            late = (np.maximum(ground.robot_metres(*them) - ARM, 0.0) / ROBOT_PACE).ravel().tolist()
        else:                                                          # a chaser that stands touches only what is beside it
            pace, longest = self.other_pace, 4 * CALM
            _, metres, _ = ground.search(them, 1.0, lambda cell, m: m > longest * pace + ARM)
            late = [0.0 if m <= ARM else longest if m - ARM >= longest * pace else (m - ARM) / pace for m in metres]
        chased_at = ROBOT_PACE if self.other_pace is None else self.other_pace
        best, enough = [-math.inf, None], CALM * max(1.0, chased_at / self.pace)

        def look(cell, t):
            if ground.stand[cell]:
                if late[cell] - t >= enough:
                    best[:] = [math.inf, cell]
                    return True
                worth = min(late[cell], 1e3) + OPEN * ground.open[cell]
                if worth > best[0]:
                    best[:] = [worth, cell]
            return False
        _, _, came = ground.search(self.place, self.pace, look, allowed=[t - SPARE for t in late])
        if best[1] is None or late[best[1]] < 1.0:                     # it is as good as caught: away from the chaser
            best[:] = [-math.inf, None]
            _, _, came = ground.search(self.place, self.pace, lambda cell, t: look(cell, t) or t > 1.0)
        return [] if best[1] is None else ground.way(came, best[1])[1:]

    # ---- what the game asks of a driver
    def command(self, step, pose, velocity, goal, news=False):
        self._find()
        if self.chasing:
            them = tuple(float(v) for v in self.world.pose(self.other)[:2])
            if math.dist(self.place, them) < REACH:
                self.route = [them]
        self._go()
        self.last = svm.WALK
        return self.last

    # ---- its own
    def _find(self):
        if self.place is None:
            x, y, _, self.yaw, _ = (float(v) for v in self.world.pose(self.name))
            self.place = (x, y)

    def _go(self):
        """Along the route for one control step: straight to its farthest point that is not quicker to reach along it."""
        while self.route and math.dist(self.place, self.route[0]) < 1e-6:
            self.route.pop(0)
        if not self.route or self.pace <= 0:
            self.velocity = (0.0, 0.0)
            return
        ground, best, along, before = self.ground, 0, 0.0, self.place
        if self.ticks % 5 == 0:
            for k, point in enumerate(self.route[:30]):
                along += ground.seconds(before, point, self.pace)
                before = point
                if ground.seconds(self.place, point, self.pace) <= along + 1e-6:
                    best = k
            del self.route[:best]
        self.ticks += 1
        dx, dy = self.route[0][0] - self.place[0], self.route[0][1] - self.place[1]
        far, dt = math.hypot(dx, dy), self.world.dt
        pace = min(self.pace / float(ground.slow[ground.index(*self.place)]), far / dt)
        self.velocity, self.yaw = (pace * dx / far, pace * dy / far), math.atan2(dy, dx)

    def _write(self):
        world, at, data = self.world, self.at, self.world.data
        lift = float(self.ground.top[self.ground.index(*self.place)])
        if (lift > 0.1) != self.up:
            self.up = lift > 0.1
            if not self.up:
                self.log.append({"step": 0, "what": "over", "where": f"a structure at ({self.place[0]:.1f}, {self.place[1]:.1f})"})
        quat, half = np.empty(4), (self.yaw - world.stance_yaw) / 2
        mujoco.mju_mulQuat(quat, np.array([math.cos(half), 0.0, 0.0, math.sin(half)]), world.stance[3:7])
        data.qpos[at.root_qpos: at.root_qpos + 7] = [*self.place, world.stance[2] + lift, *quat]
        data.qpos[at.qpos] = world.stance_joints
        data.qvel[at.root_dof: at.root_dof + 6] = [*self.velocity, 0.0, 0.0, 0.0, 0.0]
        data.qvel[at.dof] = 0.0


def meet_only_robots(model, name, robots):
    """The body of robot `name` touches the other robot only: it crosses structures, and nothing may push it."""
    for g in range(model.ngeom):
        owner = model.geom(g).name.partition("/")[0]
        if owner not in robots or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        if owner == name:
            model.geom_contype[g] = model.geom_conaffinity[g] = TOUCH
        else:
            model.geom_conaffinity[g] |= TOUCH
    for b in range(model.nbody):                                       # MuJoCo looks at a body's bits first
        geoms = slice(model.body_geomadr[b], model.body_geomadr[b] + model.body_geomnum[b]) if model.body_geomnum[b] else slice(0)
        model.body_contype[b] = np.bitwise_or.reduce(model.geom_contype[geoms], initial=0)
        model.body_conaffinity[b] = np.bitwise_or.reduce(model.geom_conaffinity[geoms], initial=0)


def embody(world, name, chaser, ground, paces):
    """Put a person in the place of robot `name`; returns it, to be used as that robot's driver and player as well."""
    other = next(n for n in world.pilots if n != name)
    meet_only_robots(world.model, name, tuple(world.pilots))
    person = Person(world, name, other, name == chaser, ground, paces[name], paces[other])
    person.policy = world.pilots[name].policy
    world.pilots[name] = person
    step = world.step

    def carried(commands, judge=None):
        said = step(commands, judge)
        person.carry()
        mujoco.mj_forward(world.model, world.data)
        return said
    world.step = carried
    return person
