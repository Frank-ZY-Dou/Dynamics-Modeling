"""What an arena offers a robot: where it can walk, and which platforms it can run up to.

Works on the compiled model, so any arena file will do.  Solid parts are treated as boxes along the world axes,
which makes tilted boards and tubes a little larger than they are.
"""
from __future__ import annotations

import heapq
import math

import mujoco
import numpy as np

ROBOT_HEIGHT = 1.40          # metres kept free above the floor for a 1.32 m robot
CHEST = 0.75                 # metres: what is wholly higher meets a robot's chest and arms, not its feet
CHEST_ROOM = 0.10            # more room kept from such things (job 2272929: seven falls of nine began at the 1.1 m
                             # frontline board, which a robot's chest hits before the policy sees it)
AREA = 6.0                   # half width of the competition area
LINE = 0.025                 # metres from the middle of the painted line to its outer edge: hips beyond it are out (game.py)
BESIDE_LINE = 0.10           # metres less than from a structure that ways and turns keep from the line: a foot may be put on it
GOAL_LINE = 0.35             # metres that goals keep to the outer edge of the line
GROUND = "up_"               # a solid box whose name begins so is ground and no obstacle: a robot may run on it (arena/make_levels.py)
STEP = 0.17                  # metres: what a robot takes in its stride; where the ground rises or falls by more, ways keep off the edge as off a structure
RELIEF, UPHILL = 0.02, 0.35  # metres between the highest and the lowest ground around a place that is level; what a metre costs more where it is not
LOW_ROOF = 1.30              # metres: in an arena with ground of this kind a robot runs through under a roof this high (levels/caps.py: every controller, 1.30 m)
BRINK = 0.20                 # metres more that a robot on raised ground keeps from an edge: it can fall off, and one that turns at a run slides
STEEP, BEFORE = 0.12, 5      # metres of relief from which ground is a stair, to be taken straight; cells before and behind it that count as part of it
ASKEW = 4.0                  # what a metre across a stair costs more than one straight up or down it
LOW = "low_"                 # a site, a box, whose name begins with `low_x_` or `low_y_` is the inside of a low passage along x or y: through it on hands and knees
MOUTH, ASIDE = 1.3, 0.3      # metres before, behind and beside a low passage within which a robot that is low, or lies, has not fallen: it goes down there and gets up again


def solid_parts(model):
    """{geom name: (low corner, high corner)} of every solid geom except planes, in world axes."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out = {}
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        turn = data.geom_xmat[g].reshape(3, 3)
        middle = data.geom_xpos[g] + turn @ model.geom_aabb[g][:3]
        reach = np.abs(turn) @ model.geom_aabb[g][3:]
        out[model.geom(g).name or f"geom{g}"] = (middle - reach, middle + reach)
    return out


def extent(model):
    """(half the length east to west, half the width south to north) of an arena's competition area: where its lines
    lie, the geoms line_east and line_north.  An arena without them is taken for the 12 m square."""
    def at(name, axis):
        try:
            return round(abs(float(model.geom(name).pos[axis])), 3)
        except KeyError:
            return AREA
    return at("line_east", 0), at("line_north", 1)


def sites(model, prefix):
    """The positions of the sites whose names begin with `prefix`, in the order of their names."""
    names = sorted(model.site(k).name for k in range(model.nsite) if model.site(k).name.startswith(prefix))
    return [tuple(float(v) for v in model.site(name).pos) for name in names]


def burrows(model):
    """[(name, axis along which it leads, low corner, high corner)] of the low passages of an arena: the boxes of its sites `low_x_...` and `low_y_...`."""
    out = []
    for k in range(model.nsite):
        name = model.site(k).name
        if name.startswith(LOW):
            at, half = np.array(model.site_pos[k], float), np.array(model.site_size[k], float)
            out.append((name, "xy".index(name[len(LOW)]), at - half, at + half))
    return sorted(out, key=lambda b: b[0])


def crouching(passages):
    """(x, y) -> whether a robot with its hips there may be on its hands and knees: in a low passage, or near its mouths."""
    boxes = []
    for _, axis, low, high in passages:
        more = np.array([MOUTH, ASIDE] if axis == 0 else [ASIDE, MOUTH])
        boxes.append((*(low[:2] - more), *(high[:2] + more)))
    return lambda x, y: any(a <= x <= c and b <= y <= d for a, b, c, d in boxes)


def arena(model, robots=()):
    """(parts, tubes) of a model, without the robots named."""
    mine = tuple(f"{name}/" for name in robots)
    return ({n: b for n, b in solid_parts(model).items() if not n.startswith((*mine, GROUND))},
            {n: s for n, s in tubes(model).items() if not n.startswith(mine)})


def tubes(model):
    """{geom name: (start, end, radius)} of every solid capsule, in world coordinates: the arena's tubes and posts."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out = {}
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        axis = data.geom_xmat[g].reshape(3, 3)[:, 2] * model.geom_size[g][1]
        out[model.geom(g).name or f"geom{g}"] = (data.geom_xpos[g] - axis, data.geom_xpos[g] + axis, float(model.geom_size[g][0]))
    return out


def _interval(z0, z1, low, high):
    """The share [t0, t1] of a segment from height z0 to z1 that lies between low and high, or None."""
    if abs(z1 - z0) < 1e-9:
        return (0.0, 1.0) if low <= z0 <= high else None
    t0, t1 = sorted(((low - z0) / (z1 - z0), (high - z0) / (z1 - z0)))
    t0, t1 = max(t0, 0.0), min(t1, 1.0)
    return (t0, t1) if t1 >= t0 else None


def hypot(x, y):
    """np.hypot to the last bit, but the same on every machine.

    np.hypot asks the C library, and libraries differ in the last bit.  Where two cells are equally near, that bit decides which one a
    robot is sent to (an answer of x = -4.35 lies exactly between two), so a game recorded on one machine need not replay on another.
    This is the way of glibc 2.35, with which the first records were made, in basic operations, which are the same everywhere."""
    x, y = np.abs(x), np.abs(y)
    a, b = np.maximum(x, y), np.minimum(x, y)
    h = np.sqrt(a * a + b * b)
    p, q, near = h - b, h - a, h <= 2.0 * b
    one = np.where(near, a * (2.0 * p - a), 2.0 * q * (a - 2.0 * b))
    two = np.where(near, (p - 2.0 * (a - b)) * p, (4.0 * q - b) * b + q * q)
    return np.where(b <= a * 2.0 ** -54, a + b, h - (one + two) / np.where(h > 0.0, 2.0 * h, 1.0))


def _to_segment(cx, cy, a, b):
    """Distances (len(cx), len(cy)) from grid points to the plan of the segment a-b."""
    d = np.asarray(b[:2], float) - np.asarray(a[:2], float)
    span = float(d @ d)
    px, py = cx[:, None] - a[0], cy[None, :] - a[1]
    t = np.clip((px * d[0] + py * d[1]) / span, 0.0, 1.0) if span > 1e-12 else np.zeros_like(px * py)
    return hypot(px - t * d[0], py - t * d[1])


def platforms(model, parts, lowest=0.3, highest=1.1, narrowest=0.34):
    """Names of the horizontal boards a robot might stand on."""
    out = []
    for name, (low, high) in parts.items():
        g = model.geom(name).id
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        width, depth, thickness = high - low
        if thickness < 0.03 and lowest <= high[2] <= highest and min(width, depth) >= narrowest:
            out.append(name)
    return out


def approaches(parts, name, half_width=0.35, longest=3.0, bounds=(AREA, AREA)):
    """The best straight run-up to each side of a platform.

    Returns dicts: side the robot comes from, unit heading, start (x, y), run-up [m], whether the side it meets is
    closed by a panel, and the headroom over the landing zone."""
    low, high = parts[name]
    top = high[2]
    others = {n: box for n, box in parts.items() if n != name}
    out = []
    for side, axis, sign in (("W", 0, 1), ("E", 0, -1), ("S", 1, 1), ("N", 1, -1)):
        across = 1 - axis
        edge = low[axis] if sign > 0 else high[axis]
        span = (low[across] + 0.3, high[across] - 0.3)
        middle = 0.5 * (low[across] + high[across])
        lanes = np.linspace(*span, 9) if span[1] > span[0] else [middle]
        best = None
        for lane in lanes:
            # Distance outwards from the edge to the first thing in a robot's way, or to the edge of the area.
            free = bounds[axis] + sign * edge
            for box_low, box_high in others.values():
                if box_high[2] < 0.05 or box_low[2] > ROBOT_HEIGHT:
                    continue
                if box_high[across] < lane - half_width or box_low[across] > lane + half_width:
                    continue
                near = sign * (edge - (box_high[axis] if sign > 0 else box_low[axis]))
                far = sign * (edge - (box_low[axis] if sign > 0 else box_high[axis]))
                if far > 0.08:                       # reaches outside the platform's own footprint
                    free = min(free, max(near, 0.0))
            score = (min(free, longest + 0.3), -abs(lane - middle))
            if best is None or score > best[0]:
                best = (score, float(lane), free)
        _, lane, free = best
        run_up = min(free - 0.3, longest)
        inside = sorted((edge, edge + sign * min(0.8, high[axis] - low[axis])))
        headroom, closed = math.inf, False
        for box_low, box_high in others.values():
            if box_high[across] < lane - 0.3 or box_low[across] > lane + 0.3:
                continue
            if box_low[2] > top + 0.02 and box_high[axis] > inside[0] and box_low[axis] < inside[1]:
                headroom = min(headroom, box_low[2] - top)
            face = box_low[axis] if sign > 0 else box_high[axis]
            if (abs(face - edge) < 0.05 and box_low[2] < 0.05 and box_high[2] > top - 0.06
                    and box_low[across] < lane - 0.15 and box_high[across] > lane + 0.15):
                closed = True
        heading, start = [0.0, 0.0], [0.0, 0.0]
        heading[axis], start[axis], start[across] = float(sign), float(edge - sign * run_up), lane
        out.append({"platform": name, "side": side, "top": round(float(top), 3), "heading": heading, "start": start,
                    "run_up": round(float(run_up), 2), "closed": closed,
                    "headroom": None if headroom == math.inf else round(float(headroom), 2)})
    return out


class Levels:
    """The ground of an arena that goes up and down: the upper faces of the solid boxes whose names begin with GROUND, stairs and ramps and decks.  One height
    at every place: there is no way under a deck."""

    def __init__(self, model):
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        own = [g for g in range(model.ngeom) if model.geom(g).name.startswith(GROUND)]
        self.names = [model.geom(g).name for g in own]
        self.turn = data.geom_xmat[own].reshape(-1, 3, 3)
        self.half = model.geom_size[own]
        if len(own) and (self.turn[:, 2, 2] < 0.7).any():
            raise ValueError("ground must not be steeper than 45 degrees")
        self.top = data.geom_xpos[own] + self.turn[:, :, 2] * self.half[:, 2:3]        # the middle of each upper face
        if len(own):                                                                   # tables, for a game asks at every step
            self.reach = 0.5 + float((np.abs(data.geom_xpos[own][:, :2]) + model.geom_rbound[own][:, None]).max())
            self.fine = 2 * int(math.ceil(self.reach / self.GRAIN)) + 1
            axis = self.GRAIN * (np.arange(self.fine) - self.fine // 2)
            x, y = np.meshgrid(axis, axis, indexing="ij")
            self.table = self.height(x, y)
            near = [self.height(x + 0.3 * a, y + 0.3 * b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (0.7, -0.7), (-0.7, 0.7), (-0.7, -0.7))]
            self.stand = np.minimum.reduce([np.where(n >= self.table - 2 * STEP, n, self.table) for n in near] + [self.table])
            wide = [self.height(x + 0.6 * a, y + 0.6 * b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (0.7, -0.7), (-0.7, 0.7), (-0.7, -0.7))]
            self.low = np.minimum.reduce([*near, *wide, self.table])

    GRAIN = 0.04

    def _at(self, table, x, y):
        i, j = (min(max(int(round(v / self.GRAIN)) + self.fine // 2, 0), self.fine - 1) for v in (float(x), float(y)))
        return float(table[i, j])

    def under(self, x, y):
        """Metres of the ground above the floor under a point, from the table."""
        return self._at(self.table, x, y)

    def below(self, x, y):
        """The lowest ground around a point: for the referee.  Who climbs onto a deck lies on it for a moment, which is no fall, as on a platform."""
        return self._at(self.low, x, y)

    def footing(self, x, y):
        """The height of the ground that a robot with its hips over a point may be standing on: on a stair its feet are a step or two lower than what is under its hips."""
        return self._at(self.stand, x, y)

    def __len__(self):
        return len(self.names)

    def height(self, x, y):
        """Metres of the ground above the floor at places (x, y), numbers or arrays of one shape; 0 on the floor itself."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        out = np.zeros(x.shape)
        for top, turn, half in zip(self.top, self.turn, self.half):
            dx, dy = x - top[0], y - top[1]
            dz = -(turn[0, 2] * dx + turn[1, 2] * dy) / turn[2, 2]
            on = (np.abs(turn[0, 0] * dx + turn[1, 0] * dy + turn[2, 0] * dz) <= half[0]) & (np.abs(turn[0, 1] * dx + turn[1, 1] * dy + turn[2, 1] * dz) <= half[1])
            out = np.where(on, np.maximum(out, top[2] + dz), out)
        return out


def _runs(marks):
    """[(line, first, last)] of the unbroken runs of True along the second axis."""
    out = []
    for i in np.flatnonzero(marks.any(axis=1)):
        edge = np.flatnonzero(np.diff(np.concatenate([[0], marks[i].astype(int), [0]])))
        out += [(int(i), int(a), int(b) - 1) for a, b in zip(edge[::2], edge[1::2])]
    return out


class FloorMap:
    """Where the middle of a robot may be on the floor, and how far apart places are on foot.

    Within `comfort` metres of an obstacle a step counts for up to five: the policy tries to climb what it stands in
    front of, and it can neither step back nor turn on the spot, so it gets stuck there.  Bars lying on the floor (the
    feet of frames, lower than 10 cm) are no obstacle, but a step near one counts for eight, so that a way crosses them
    straight and only where it must: the policy trips over them (job 2272891, two falls of three).

    The map covers the competition area, `half` = 6 m; for an area that is not that square, `bounds` gives half its length and half
    its width (extent): the grid stays square, as wide as the longer side.  The line round it counts nearly as a structure does: ways and
    turns keep off it, only BESIDE_LINE closer, and goals keep GOAL_LINE metres to it.  (In version 1 of the game the map ended there and
    the line cost nothing: ways ran along it, and in nine chases of ten a robot left the arena.)

    room    metres to the nearest structure, or to the line plus BESIDE_LINE, if that is less
    gear    metres to the nearest structure alone;      edge    metres to the outer edge of the line, negative beyond it"""

    def __init__(self, parts, radius=0.32, cell=0.1, half=AREA, comfort=0.75, tubes=None, bounds=None, levels=None):
        self.bounds = tuple(bounds) if bounds else (half, half)
        half = max(self.bounds)
        self.cell, self.half = cell, half
        self.size = int(round(2 * half / cell)) + 1
        centre = -half + cell * np.arange(self.size)
        self.centre = centre
        self.room = np.full((self.size, self.size), np.inf)            # [ix, iy], metres to the nearest obstacle
        self.bar = np.full((self.size, self.size), np.inf)             # [ix, iy], metres to the nearest bar on the floor
        self.chest = np.full((self.size, self.size), np.inf)           # [ix, iy], metres to the nearest thing at chest height
        tubes = tubes or {}
        for name, (a, b, r) in tubes.items():                         # a tube blocks only where it really is
            blocks = _interval(a[2], b[2], 0.10 - r, ROBOT_HEIGHT + r)
            if blocks:
                p, q = a + blocks[0] * (b - a), a + blocks[1] * (b - a)
                far = (_to_segment(centre, centre, p, q) - r).clip(min=0.0)
                if min(p[2], q[2]) - r >= CHEST:
                    self.chest = np.minimum(self.chest, far)
                    far = (far - CHEST_ROOM).clip(min=0.0)
                self.room = np.minimum(self.room, far)
            low_part = _interval(a[2], b[2], -1.0, 0.10 - r)
            if low_part and low_part[1] > low_part[0]:
                p, q = a + low_part[0] * (b - a), a + low_part[1] * (b - a)
                self.bar = np.minimum(self.bar, (_to_segment(centre, centre, p, q) - r).clip(min=0.0))
        tall = LOW_ROOF if levels is not None and len(levels) else ROBOT_HEIGHT
        for name, (low, high) in parts.items():
            if name in tubes:
                continue
            if 0.02 < high[2] < 0.10 and low[2] < 0.01:
                gap_x = np.maximum(np.maximum(low[0] - centre, centre - high[0]), 0.0)[:, None]
                gap_y = np.maximum(np.maximum(low[1] - centre, centre - high[1]), 0.0)[None, :]
                self.bar = np.minimum(self.bar, hypot(gap_x, gap_y))
                continue
            roof = tall - 1e-6 * (tall < ROBOT_HEIGHT)
            if tall < ROBOT_HEIGHT:                                    # above the ground there, which may be a terrace
                roof += levels.under(0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]))
            if high[2] < 0.10 or low[2] > roof:
                continue
            gap_x = np.maximum(np.maximum(low[0] - centre, centre - high[0]), 0.0)[:, None]
            gap_y = np.maximum(np.maximum(low[1] - centre, centre - high[1]), 0.0)[None, :]
            far = hypot(gap_x, gap_y)
            if low[2] >= CHEST:
                self.chest = np.minimum(self.chest, far)
                far = (far - CHEST_ROOM).clip(min=0.0)
            self.room = np.minimum(self.room, far)
        self.levels = levels if levels is not None and len(levels) else None
        self.ground = self.relief = None
        if self.levels:
            self._raise(centre)
        self.gear, line = self.room, (self.bounds[0] + LINE, self.bounds[1] + LINE)
        self.edge = np.minimum((line[0] - np.abs(centre))[:, None], (line[1] - np.abs(centre))[None, :])
        self.room = np.minimum(self.gear, (self.edge + BESIDE_LINE).clip(min=0.0))
        self.free = self.room > radius
        self.toll = 1.0 + 4.0 * ((comfort - self.room) / (comfort - radius)).clip(0.0, 1.0)
        self.toll = np.where(self.bar < radius, 8.0, self.toll)
        if self.levels:
            self.toll = self.toll * np.where(self.relief > RELIEF, 1.0 + UPHILL, 1.0)
        self.steps = [(i, j, cell * math.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
        self.cells = np.argwhere(self.free)
        self.main = self._largest_part()
        self._roomy = {}

    def _raise(self, centre):
        """Ground that goes up and down: its height at every cell, how uneven it is around it, and the edges at which it breaks off as structures."""
        self.ground = self.levels.height(*np.meshgrid(centre, centre, indexing="ij"))
        wide = np.pad(self.ground, 2, mode="edge")
        around = [wide[2 + a: 2 + a + self.size, 2 + b: 2 + b + self.size] for a in range(-2, 3) for b in range(-2, 3)]
        self.relief = np.maximum.reduce(around) - np.minimum.reduce(around)
        self.steep, self.slope = self._stairs()
        self.ledges = self._ledges(centre)
        raised, c, before = np.where(self.ground > STEP, BRINK, 0.0), self.cell, self.room
        self.room = np.full_like(before, np.inf)
        for i, a, b in _runs(np.abs(np.diff(self.ground, axis=0)) > STEP):               # breaks between two columns, along y
            self.room = np.minimum(self.room, _to_segment(centre, centre, (centre[i] + c / 2, centre[a] - c / 2), (centre[i] + c / 2, centre[b] + c / 2)))
        for j, a, b in _runs((np.abs(np.diff(self.ground, axis=1)) > STEP).T):           # and between two rows, along x
            self.room = np.minimum(self.room, _to_segment(centre, centre, (centre[a] - c / 2, centre[j] + c / 2), (centre[b] + c / 2, centre[j] + c / 2)))
        self.room = np.minimum(before, (self.room - raised).clip(min=0.0))

    def _ledges(self, centre):
        """[(axis across the edge, its place on that axis, from, to along the other, height below, height above, whether the high side is the greater one)] of every edge
        that breaks off by one height all along."""
        out, g, c = [], self.ground, self.cell
        for axis, h in ((0, g), (1, g.T)):
            step = np.diff(h, axis=0)
            for i in np.flatnonzero((np.abs(step) > STEP).any(axis=1)):
                low, high, up = np.minimum(h[i], h[i + 1]), np.maximum(h[i], h[i + 1]), step[i] > 0
                j = 0
                while j < len(low):
                    if abs(step[i, j]) <= STEP:
                        j += 1
                        continue
                    k = j
                    while k + 1 < len(low) and abs(step[i, k + 1]) > STEP and abs(low[k + 1] - low[j]) < 0.01 and abs(high[k + 1] - high[j]) < 0.01 and up[k + 1] == up[j]:
                        k += 1
                    out.append((axis, float(centre[i] + c / 2), float(centre[j] - c / 2), float(centre[k] + c / 2), float(low[j]), float(high[j]), bool(up[j])))
                    j = k + 1
        return out

    def _stairs(self):
        """Where ground is a stair or just before one, and the unit vector straight up it: ways take it straight (navigate.py)."""
        n, g = BEFORE, self.ground
        wide = np.pad(g, n, mode="edge")
        at = lambda a, b: wide[n + a: n + a + self.size, n + b: n + b + self.size]                      # noqa: E731
        jump = np.zeros_like(g)                                                                       # the highest single riser within reach
        jump[:-1] = np.maximum(jump[:-1], np.abs(np.diff(g, axis=0)))
        jump[:, :-1] = np.maximum(jump[:, :-1], np.abs(np.diff(g, axis=1)))
        jump = np.where(jump > STEP, 0.0, jump)                                                        # an edge is no stair
        pad = np.pad(jump, n, mode="edge")
        steep = np.maximum.reduce([pad[n + a: n + a + self.size, n + b: n + b + self.size] for a in range(-n, n + 1) for b in range(-n, n + 1) if a * a + b * b <= n * n]) >= STEEP
        # straight up: over the risers that are near, not over the edges beside them
        rise = np.zeros((2, *g.shape))
        for axis in (0, 1):
            step = np.diff(g, axis=axis, append=g.take([-1], axis=axis))
            step = np.where(np.abs(step) > STEP, 0.0, step)
            wide = np.pad(step, n, mode="edge")
            rise[axis] = sum(wide[n + a: n + a + self.size, n + b: n + b + self.size] for a in range(-n, n + 1) for b in range(-n, n + 1) if a * a + b * b <= n * n)
        length = np.sqrt(rise[0] * rise[0] + rise[1] * rise[1])
        return steep & (length > 0.05), rise / np.maximum(length, 1e-9)

    def lift(self, x, y):
        """Metres of the ground above the floor at a point."""
        return self.levels.under(x, y) if self.levels else 0.0

    def _largest_part(self):
        """Mask of the largest stretch of free floor in which every cell reaches every other."""
        label, sizes = np.zeros(self.free.shape, int), [0]
        for start in map(tuple, self.cells):
            if label[start]:
                continue
            sizes.append(0)
            label[start], stack = len(sizes) - 1, [start]
            while stack:
                i, j = stack.pop()
                sizes[-1] += 1
                for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if 0 <= a < self.size and 0 <= b < self.size and self.free[a, b] and not label[a, b]:
                        label[a, b] = label[start]
                        stack.append((a, b))
        return label == int(np.argmax(sizes)) if len(sizes) > 1 else self.free.copy()

    def fit(self, room, chest=0.0, edge=GOAL_LINE):
        """Mask of the cells with the room of a goal: `room` metres to every structure, `chest` metres to everything at chest
        height and `edge` metres to the line."""
        fits = (self.gear >= room - 1e-9) & (self.chest >= chest - 1e-9) & (self.edge >= edge - 1e-9)
        return fits & ~self.steep if self.levels else fits                    # nobody stops on a stair

    def goals(self, room, chest):
        """Mask of the places that a brain of ours chooses goals from: those with the room of a goal.  In an arena so full of things at chest height that
        hardly any is left, that distance is waived."""
        full, wide = self.main & self.fit(room, chest), self.main & self.fit(room)
        return full if 10 * int(full.sum()) >= int(wide.sum()) else wide

    def _cell(self, x, y):
        return (min(max(int(round((x + self.half) / self.cell)), 0), self.size - 1),
                min(max(int(round((y + self.half) / self.cell)), 0), self.size - 1))

    def room_at(self, x, y):
        """Metres of room at the point (x, y) itself, 0 inside a structure.  Unlike `index`, it does not move to the nearest free
        cell first."""
        return float(self.room[self._cell(x, y)])

    def bar_at(self, x, y):
        """Metres from the point (x, y) itself to the nearest bar on the floor."""
        return float(self.bar[self._cell(x, y)])

    def roomy(self, x, y, room, chest=0.0, edge=GOAL_LINE, within=1.5):
        """The point of the main floor nearest to (x, y) that keeps `room` metres to every structure, `chest` metres to everything at
        chest height and `edge` metres to the line, if one lies within `within` metres; else the nearest that keeps `room` and `edge`
        metres, however far it is: no point, wherever it lies, leads to a narrow place.  Of points equally near the first counts, from
        west to east and from south to north."""
        for need, most in (((room, chest, edge), within), ((room, 0.0, edge), math.inf), ((0.0, 0.0, -math.inf), math.inf)):
            cells = self._roomy.get(need)
            if cells is None:
                cells = self._roomy[need] = np.argwhere(self.main & self.fit(*need))
            if len(cells):
                far = hypot(cells[:, 0] - (x + self.half) / self.cell, cells[:, 1] - (y + self.half) / self.cell)
                k = int(np.argmin(far))
                if far[k] * self.cell <= most:
                    return self.point(cells[k])
        raise ValueError("this arena has no floor")

    def index(self, x, y):
        """The free cell nearest to a point."""
        i = min(max(int(round((x + self.half) / self.cell)), 0), self.size - 1)
        j = min(max(int(round((y + self.half) / self.cell)), 0), self.size - 1)
        if self.free[i, j]:
            return i, j
        nearest = np.argmin(((self.cells - [i, j]) ** 2).sum(axis=1))
        return tuple(int(v) for v in self.cells[nearest])

    def side_of_obstacle(self, x, y, yaw):
        """Direction of the nearest obstacle as seen by a robot: radians, 0 ahead, positive to its left."""
        around = np.arange(16) * (math.pi / 8)
        room = []
        for angle in around:
            i = min(max(int(round((x + 0.3 * math.cos(yaw + angle) + self.half) / self.cell)), 0), self.size - 1)
            j = min(max(int(round((y + 0.3 * math.sin(yaw + angle) + self.half) / self.cell)), 0), self.size - 1)
            room.append(self.room[i, j])
        room = np.minimum(room, 2.0)
        pull = ((room.max() - room) * np.exp(1j * around)).sum()
        return float(np.angle(pull)) if abs(pull) > 1e-6 else 0.0

    def point(self, cell):
        return float(self.centre[cell[0]]), float(self.centre[cell[1]])

    def metres(self, x, y):
        """Metres on foot from every free cell to a point, as they are, without tolls; inf where there is no way."""
        return self.field(x, y, tolls=False)

    def metres_through(self, x, y, passages):
        """The same with the low passages of the arena, whoever may be able to crawl."""
        far, todo = self.metres(x, y), list(passages)
        for _ in range(len(todo)):                                     # a passage may lead to the next one
            for _, axis, low, high in todo:
                lane, ends = 0.5 * (low[1 - axis] + high[1 - axis]), (float(low[axis]) - 0.9, float(high[axis]) + 0.9)
                a, b = [(e, lane) if axis == 0 else (lane, e) for e in ends]
                for one, other in ((a, b), (b, a)):
                    there = float(far[self.index(*one)])
                    if there < math.inf and not math.isfinite(far[self.index(*other)]):
                        far = np.minimum(far, there + math.dist(a, b) + self.metres(*other))
        return far

    def field(self, x, y, tolls=True):
        """Walking distance, with the tolls, from every free cell to a point; inf where there is no way."""
        distance = np.full((self.size, self.size), np.inf)
        start = self.index(x, y)
        distance[start] = 0.0
        queue = [(0.0, start)]
        free, toll, size = self.free, self.toll if tolls else np.ones_like(self.toll), self.size
        while queue:
            here, (i, j) = heapq.heappop(queue)
            if here > distance[i, j]:
                continue
            for di, dj, length in self.steps:
                a, b = i + di, j + dj
                if not (0 <= a < size and 0 <= b < size and free[a, b]):
                    continue
                there = here + length * 0.5 * (toll[i, j] + toll[a, b])
                if there < distance[a, b] - 1e-9:
                    if di and dj and not (free[a, j] and free[i, b]):
                        continue                     # no squeezing past a corner
                    distance[a, b] = there
                    heapq.heappush(queue, (there, (a, b)))
        return distance

    def route(self, field, x, y, longest=4.0):
        """Points from (x, y) down the `field`, towards the place it was measured from."""
        cell = self.index(x, y)
        points, travelled = [self.point(cell)], 0.0
        while field[cell] > 0.0 and np.isfinite(field[cell]) and travelled < longest:
            options = [(field[cell[0] + di, cell[1] + dj], (cell[0] + di, cell[1] + dj), length)
                       for di, dj, length in self.steps
                       if 0 <= cell[0] + di < self.size and 0 <= cell[1] + dj < self.size]
            value, following, length = min(options, key=lambda option: option[0])
            if value >= field[cell]:
                break
            cell, travelled = following, travelled + length
            points.append(self.point(cell))
        return points

    def sees(self, a, b, room=0.55):
        """Whether a robot can go straight from a to b and keep `room` metres to the obstacles, or as much as it has
        at the tighter end."""
        count = max(2, int(math.dist(a, b) / (0.5 * self.cell)) + 1)
        x = np.rint((np.linspace(a[0], b[0], count) + self.half) / self.cell).astype(int)
        y = np.rint((np.linspace(a[1], b[1], count) + self.half) / self.cell).astype(int)
        if x.min() < 0 or y.min() < 0 or x.max() >= self.size or y.max() >= self.size:
            return False
        room = min(room, self.room[x[0], y[0]], self.room[x[-1], y[-1]])
        return bool(self.free[x, y].all() and (self.room[x, y] >= room).all())

    def least(self, a, b, what):
        """The least value of a map (gear, edge, room) on the straight way from a to b."""
        count = max(2, int(math.dist(a, b) / (0.5 * self.cell)) + 1)
        i = np.clip(np.rint((np.linspace(a[0], b[0], count) + self.half) / self.cell).astype(int), 0, self.size - 1)
        j = np.clip(np.rint((np.linspace(a[1], b[1], count) + self.half) / self.cell).astype(int), 0, self.size - 1)
        return float(what[i, j].min())

    def open_to(self, a, b, room=0.20):
        """Whether nothing stands between a robot at a and another at b: the straight way keeps `room` metres to every structure, or
        as many as the robot at b has itself, if that is less."""
        there = float(self.gear[self._cell(*b)])
        if there <= 0.0:                                               # it is within the outline of a structure: under a ramp, say
            return math.dist(a, b) < 0.8
        least = self.least(a, b, self.gear)
        return least > 0.0 and least >= min(room, there - self.cell)

    def crosses_bar(self, a, b, radius=0.35):
        """Whether going straight from a to b passes over a bar on the floor."""
        count = max(2, int(math.dist(a, b) / (0.5 * self.cell)) + 1)
        x = np.clip(np.rint((np.linspace(a[0], b[0], count) + self.half) / self.cell).astype(int), 0, self.size - 1)
        y = np.clip(np.rint((np.linspace(a[1], b[1], count) + self.half) / self.cell).astype(int), 0, self.size - 1)
        return bool((self.bar[x, y] < radius).any())
