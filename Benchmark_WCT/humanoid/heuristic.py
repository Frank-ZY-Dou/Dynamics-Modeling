"""A cerebellum that is a program: rules that one can read, tables of numbers, and no neural network.

Every 20 ms it gets what every controller here gets (gravity, gyroscope, joints, its own last answer, a late depth image, the order), and does this:

    Grip      does the ground feel slippery?  Then it walks where it is told to run
    Course    what has it turned too little, how far is it beside its line?  Then it asks for that much more turn
    Law       what it feels, put into words that mean the same for either leg: where my foot is, how I lean, who carries, where I am in my stride
    Map       the depth image as points in space, in a map of heights that stays with the ground; the ground ahead of either foot is read from it
    Pace      how fast am I going?  Nothing on board tells it: a table makes it out of the last speed and of what the legs feel
    Law       joint targets = the sum, over conditions ("i am lifted", "the other pushes", a part of the stride), of condition x (signals @ table)

Both legs use the same tables: the right half of the robot is seen in a mirror, so that each leg is a left leg to itself ("own view").  There are nine tables, one for
each kind of order (`MODES`).  How the numbers in them were found stands in the MODEL_CARD.md beside them (policies/heuristic_program).

Shapes: a leading axis of one robot; (1, 2, ...) is a quantity of both legs, each in its own view.  The order of the operations is part of the program: games replay to the last bit.
"""
from __future__ import annotations

import math

import numpy as np

import svm

DT = 0.02                                                     # seconds of a control step
ORDERS = 15
WALKS, STRAIGHT_ON = (1, 2, 3, 4, 5), (1, 6)                  # numbers of orders
MOVES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14)           # all but to stand and to roll


# ------------------------------------------------------------------------------------------- geometry of the robot
LEG_SIGN = np.array((1.0, -1.0, -1.0, 1.0, 1.0, -1.0))        # hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll: what the mirror turns round
ARM_SIGN = np.array((1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0))  # shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw
WAIST_SIGN = np.array((-1.0, -1.0, 1.0))                      # yaw, roll, pitch
POLAR, AXIAL = np.array((1.0, -1.0, 1.0)), np.array((-1.0, 1.0, -1.0))      # what the mirror does to arrows (speeds, places) and to turning rates
THIGH = 0.17490                                               # rad: the fixed tilt of the thigh, which the knee takes back
HIP, ROLL, YAW, KNEE, ANKLE, FOOT = (np.array(v) for v in ((0.0, 0.06445, -0.1027), (0.0, 0.052, -0.03046), (0.025, 0.0, -0.12412), (-0.07827, 0.00215, -0.17734),
                                                           (0.0, -0.00009, -0.30001), (0.0, 0.0, -0.01756)))      # metres from each joint of the leg to the next
SOLE, HALF_SOLE = np.array((0.04, 0.0, -0.035)), 0.094        # the middle of the sole in the frame of the foot, and how far it reaches ahead and behind
WAIST = np.array((-0.00396, 0.0, 0.044))


def turn(axis, a):
    """Rotation matrices (..., 3, 3) about the axis 0, 1 or 2 by the angles a (...)."""
    c, s, o, l = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    rows = {0: (l, o, o, o, c, -s, o, s, c), 1: (c, o, s, o, l, o, -s, o, c), 2: (c, -s, o, s, c, o, o, o, l)}[axis]
    return np.stack(rows, -1).reshape(a.shape + (3, 3))


def cross(a, b):
    return np.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), -1)


def times(matrices, vectors):
    return (matrices @ vectors[..., None])[..., 0]


def leg(q):
    """Of legs in their own view, q (..., 6): (middle of the sole (..., 3), its Jacobian (..., 3, 6), rotation of the foot (..., 3, 3)) in the frame of the pelvis."""
    at = lambda R, v: (R @ v[:, None])[..., 0]                                                           # noqa: E731
    R1 = turn(1, q[..., 0])
    hip = HIP + np.zeros_like(q[..., :3])
    roll = hip + at(R1, ROLL)
    thigh = R1 @ turn(1, np.zeros_like(q[..., 0]) - THIGH)
    R2 = thigh @ turn(0, q[..., 1])
    yaw = roll + at(R2, YAW)
    R3 = R2 @ turn(2, q[..., 2])
    knee = yaw + at(R3, KNEE)
    R4 = R3 @ turn(1, q[..., 3] + THIGH)
    ankle = knee + at(R4, ANKLE)
    R5 = R4 @ turn(1, q[..., 4])
    foot = ankle + at(R5, FOOT)
    R6 = R5 @ turn(0, q[..., 5])
    sole = foot + at(R6, SOLE)
    axes = (R1[..., :, 1], thigh[..., :, 0], R2[..., :, 2], R3[..., :, 1], R4[..., :, 1], R5[..., :, 0])
    return sole, np.stack([cross(a, sole - p) for a, p in zip(axes, (hip, roll, yaw, knee, ankle, foot))], -1), R6


def level(up):
    """Rows (..., 3, 3) that turn vectors of the pelvis into a frame that has its heading and stands upright; `up` (..., 3) is the upward direction in the frame of the pelvis."""
    ahead = np.stack((1 - up[..., 0] * up[..., 0], -up[..., 0] * up[..., 1], -up[..., 0] * up[..., 2]), -1)
    ahead = ahead / np.sqrt((ahead * ahead).sum(-1))[..., None].clip(1e-3)
    return np.stack((ahead, cross(up, ahead), up), -2)


def torso(w):
    """Rotation (..., 3, 3) and place (..., 3) of the torso in the frame of the pelvis for the angles w (..., 3) of the waist (yaw, roll, pitch)."""
    Rz = turn(2, w[..., 0])
    return Rz @ turn(0, w[..., 1]) @ turn(1, w[..., 2]), (Rz @ WAIST[:, None])[..., 0]


def halves(x):
    """A quantity of the 29 joints (1, 29) as (legs (1, 2, 6), arms (1, 2, 7), waist (1, 2, 3)), each half in its own view."""
    return (np.stack((x[:, 0:6], x[:, 6:12] * LEG_SIGN), 1), np.stack((x[:, 15:22], x[:, 22:29] * ARM_SIGN), 1),
            np.stack((x[:, 12:15], x[:, 12:15] * WAIST_SIGN), 1))


def whole(legs, arms, waist):
    """The way back; the two views of the waist are averaged."""
    return np.concatenate((legs[:, 0], legs[:, 1] * LEG_SIGN, 0.5 * (waist[:, 0] + waist[:, 1] * WAIST_SIGN), arms[:, 0], arms[:, 1] * ARM_SIGN), -1)


def both(v, sign):
    """A vector of the whole robot (1, 3) in both views (1, 2, 3)."""
    return np.stack((v, v * sign), 1)


def other(x):
    """What the other leg has."""
    return np.flip(x, (1,))


def turning(senses):
    """Its turning rate about the vertical, rad/s (1,)."""
    return (level(-senses[:, :3]) @ senses[:, 3:6, None])[:, 2, 0]


# ------------------------------------------------------------------------------------------- what it feels, and the law
MODES = ("stand", "walk", "walk round", "run", "run round", "spin", "back", "set off", "set off round")
MODE = np.array((0, 1, 1, 2, 1, 2, 3, 3, 4, 3, 4, 0, 5, 5, 6))      # of the fifteen orders: a sharp turn is another gait than going ahead
SET_OFF = 0.7                                                 # seconds that a run has tables of its own for getting up to speed: the falls on level ground were nearly all there
ROWS = np.array((-0.2, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0))      # metres ahead of the hips where the ground is asked for, on the lane of either foot
LANE = 0.12                                                   # metres from the middle to that lane
BEAT = np.array((8.0,) * 6 + (9.5,) * 5 + (8.0,) * 4)         # rad/s of a stride, to set speeds against places (only the shape of the phase hangs on it)
PHASES, NARROW = 8, 5.0                                       # parts of the stride, which fade into each other, and how narrow each is
CONDITIONS = ("i am lifted", "i am ahead", "i swing ahead", "i push", "the other pushes")
SIGNALS = ("lean", "spin", "want", "my leg", "my leg's speed", "my leg's strain", "other leg", "other leg's speed", "other leg's strain", "my foot", "my foot's pace", "other foot",
           "other foot's pace", "waist", "waist's speed", "my arm", "my arm's speed", "waist's strain", "my arm's strain", "ground", "one", "footing")
CORE = (("lean", 8.0), ("spin", 2.5), ("want", 0.7), ("my leg", 2.5), ("my leg's speed", 2.5), ("my leg's strain", 2.5), ("other leg", 2.5), ("other leg's speed", 2.5),
        ("other leg's strain", 2.5), ("my foot", 2.5), ("my foot's pace", 2.0), ("other foot", 2.5), ("other foot's pace", 2.0), ("footing", 3.0),
        ("waist", 4.0))                                       # the signals that are multiplied with each other, and the size that brings each to about one


class Law:
    def __init__(self, default, scale, velocity):
        self.default, self.scale, self.velocity = np.array(default, float), np.array(scale, float), velocity      # velocity: (m/s ahead, rad/s) that each order means to it
        self.pairs = None

    def signals(self, senses, order, steer):
        """What it feels: (signals by name, conditions by name, feet), before the ground is known.  `steer` (1,): more turn than the order means, rad/s."""
        up, spin, q, dq, last = -senses[:, :3], senses[:, 3:6], senses[:, 6:35], senses[:, 35:64], senses[:, 64:93]
        (legs, arms, waist), (dlegs, darms, dwaist) = halves(q), halves(dq)
        stand, _, _ = halves(self.default[None])
        strain, arm_strain, waist_strain = halves(last * self.scale - q)
        up2, spin2 = both(up, POLAR), both(spin, AXIAL)
        sole, J, R = leg(legs + stand)
        L = level(up2)
        foot, pace = times(L, sole), -times(L, times(J, dlegs) + cross(spin2, sole))                     # from the hips; and the speed of the hips if this foot stands still
        along = HALF_SOLE * (L @ R)[..., 0]
        ends = np.stack((foot - along, foot + along), 2)                                                 # heel and toe (1, 2, 2, 3)
        want = self.velocity[order]
        v, w = want[:, 0], want[:, 1] + steer
        want2 = np.stack((np.stack((v, w), -1), np.stack((v, -w), -1)), 1)
        s = {"lean": up2[..., :2], "spin": 0.25 * spin2, "want": want2,
             "my leg": legs, "my leg's speed": 0.1 * dlegs, "my leg's strain": strain,
             "other leg": other(legs), "other leg's speed": 0.1 * other(dlegs), "other leg's strain": other(strain),
             "my foot": foot, "my foot's pace": 0.3 * pace, "other foot": other(foot), "other foot's pace": 0.3 * other(pace),
             "waist": waist, "waist's speed": 0.1 * dwaist, "waist's strain": waist_strain, "my arm": arms, "my arm's speed": 0.1 * darms, "my arm's strain": arm_strain,
             "one": np.ones_like(foot[..., :1])}
        high, apart, closing = foot[..., 2] - other(foot)[..., 2], foot[..., 0] - other(foot)[..., 0], pace[..., 0] - other(pace)[..., 0]
        g = {"i am lifted": np.tanh(12 * high), "i am ahead": np.tanh(4 * apart), "i swing ahead": np.tanh(-0.4 * closing),
             "i push": np.tanh(5 * strain[..., 3]), "the other pushes": np.tanh(5 * other(strain)[..., 3]),
             "phase": np.arctan2(closing / BEAT[order][:, None], apart)}                                 # 0 when my leg is furthest ahead, a quarter when it goes back fastest, a half when it is furthest behind
        return s, g, (foot, along, pace, v, ends)

    def footing(self, feet, ground):
        """What the ground means to it, for `ground` (1, 2, 2, rows): metres of the hips above the ground, [view, own lane or the other]."""
        foot, along, pace, v, _ = feet
        heights = -ground[:, :, 0]                                                                       # of my lane, from the hips

        def at(x):                                            # the height at x metres ahead, between the rows
            x, out, total = x.clip(ROWS[0], ROWS[-1]), 0.0, 0.0
            for k in range(len(ROWS)):
                left, right, away = ROWS[k] - ROWS[max(k - 1, 0)] or 1.0, ROWS[min(k + 1, len(ROWS) - 1)] - ROWS[k] or 1.0, x - ROWS[k]
                w = (1 - np.where(away < 0, -away / left, away / right)).clip(0.0, 1.0)
                out, total = out + w * heights[..., k], total + w
            return out / total
        carries = foot[..., 2] < other(foot)[..., 2]
        speed = np.where(carries, pace[..., 0], other(pace)[..., 0])
        speed = 0.5 * speed + 0.5 * v[:, None]                                                           # half as it goes, half as it should
        land = (0.06 + 0.24 * speed).clip(-0.15, 0.85)                                                   # where this foot comes down, metres ahead of the hips
        toe, low = foot[..., 0] + along[..., 0], foot[..., 2] - np.abs(along[..., 2])
        between = np.where((ROWS > toe[..., None] - 0.05) & (ROWS < land[..., None] + 0.1), heights, heights * 0 - 2.0)
        hurdle = np.maximum(between.max(-1), at(toe))                                                    # the highest on the way there
        there, own = at(land), at(foot[..., 0])
        step = np.stack(((low - own).clip(-0.1, 0.3), (hurdle - low).clip(-0.3, 0.3), (there - other(own)).clip(-0.3, 0.3), (at(land + 0.1) - there).clip(-0.2, 0.2),
                         (there - at(land - 0.1)).clip(-0.2, 0.2), land - foot[..., 0]), -1) * 3.0       # is it clear, what is in the way, how far up or down, the edge ahead, the edge behind, how far to go
        return {"ground": ((ground - 0.76).clip(-1, 1)).reshape(ground.shape[:2] + (-1,)), "footing": step}

    def plain(self, s, g, names):
        """The signals, and again under each of the five conditions; then every product of two of those that matter most."""
        x = np.concatenate([s[n] for n in names], -1)
        core = np.concatenate([s[n] * size for n, size in CORE], -1)
        if self.pairs is None:
            self.pairs = np.triu_indices(core.shape[-1])
        i, j = self.pairs
        return x, core, [x] + [x * g[c][..., None] for c in CONDITIONS] + [(core[..., i] * core[..., j]).clip(-9, 9)]

    def regressors(self, s, g):
        """All that the tables are applied to (1, 2, n)."""
        x, core, out = self.plain(s, g, SIGNALS + ("my speed",))
        out += [(core - bend).clip(0.0, 9.0) for bend in (-0.7, 0.0, 0.7)]                               # the same signals, as far as they are above three levels
        parts = [np.exp(NARROW * (np.cos(g["phase"] - 2 * np.pi * k / PHASES) - 1)) for k in range(PHASES)]
        total = sum(parts)
        out += [x * (part / total)[..., None] for part in parts]
        v = s["my speed"]
        out.append(np.concatenate([v[..., k:k + 1] * s[n] * size for k in range(3) for n, size in CORE], -1).clip(-9, 9))
        return np.concatenate(out, -1)

    def act(self, x, table):
        """The joint targets (1, 29) from the table (1, n, 16) of the order: both legs, arms and the waist, each seen from its side."""
        out = np.stack([(x[:, side, None] @ table)[:, 0] for side in range(2)], 1)
        return whole(out[..., :6], out[..., 6:13], out[..., 13:16])


class Gait:
    """Which table answers: that of the order, and for the first moments of a run that of setting off."""

    def __init__(self):
        self.since, self.ran = np.full(1, 1000), np.zeros(1, bool)

    def mode(self, order):
        m = MODE[order]
        runs = (m == 3) | (m == 4)
        self.since, self.ran = np.where(runs & ~self.ran, 0, self.since + 1), runs
        return np.where(runs & (self.since * DT < SET_OFF), m + 4, m)


# ------------------------------------------------------------------------------------------- its own speed
class Pace:
    """Its speed (ahead, to the left, up), m/s: a table applied to what the left leg feels, to the last speed, and to that under each condition and times each signal."""

    def __init__(self, law, table):
        self.law, self.table, self.now = law, table, np.zeros((1, 3))

    def step(self, s, g, senses):
        da = turning(senses) * DT
        c, k, v = np.cos(da), np.sin(da), self.now
        old = np.stack((c * v[:, 0] + k * v[:, 1], c * v[:, 1] - k * v[:, 0], v[:, 2]), -1)              # the last speed, in the heading of now
        s, g = {n: s[n][:, :1] for n in SIGNALS}, {n: g[n][:, :1] for n in CONDITIONS}
        _, _, out = self.law.plain(s, g, SIGNALS)
        by = np.concatenate([np.stack([s["one"][:, 0, 0]] + [g[n][:, 0] for n in CONDITIONS], -1)] + [s[n][:, 0] * size for n, size in CORE], -1)
        f = np.concatenate((np.concatenate(out, -1)[:, 0], (old[:, :, None] * by[:, None]).reshape(1, -1)), -1).clip(-20, 20)
        self.now = (f @ self.table).clip(-4, 4)


# ------------------------------------------------------------------------------------------- the ground, from the depth image
CELL, CELLS = 0.05, 64                                        # the map: 64 x 64 cells of 5 cm that repeat; each remembers which place it was written for
LOAD = np.array((31.1, 211.2, 90.2, -371.3, 120.0, 56.9, 70.5, -169.3, -41.0, 246.9, -40.8, -27.8))      # newtons under a foot for the strain (rad) and speed (0.1 rad/s) of its six motors
LOAD_0 = 45.7                                                 # newtons, to be added (a fit: right in 94 % about which foot carries)
FIRM = 60.0                                                   # newtons from which a foot is taken to stand
NEAR, SNAP = 0.25, 0.3                                        # a foot nearer to the map than this, metres, stands on it: this share of what is between them is put right in a step
LIFT = 0.1                                                    # metres by which one image may set the height of the hips right
EVERY = 2                                                     # of the pixels, in both directions
REACH, HIGHEST = 2.2, 0.55                                    # metres: points further off, or higher above the ground than this (hands, walls, people), are left out


class Map:
    """Heights of the ground.  Where the robot is on its map it knows from its own speed, and how high from the foot that carries and from what it sees again."""

    def __init__(self, camera):
        (fx, fy), (cx, cy) = camera["focal"], camera["center"]
        self.near, self.far = camera["near"], camera["far"]
        v, u = np.meshgrid(np.arange(camera["height"]) + 0.5, np.arange(camera["width"]) + 0.5, indexing="ij")
        pick = np.zeros(v.shape, bool)
        pick[EVERY // 2::EVERY, EVERY // 2::EVERY] = True
        c, s = math.cos(camera["pitch"]), math.sin(camera["pitch"])
        self.rays = np.stack([np.ones_like(u), -(u - cx) / fx, -(v - cy) / fy], -1)[pick] @ np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]).T      # one metre along its axis
        self.pick, self.eye = np.nonzero(pick.reshape(-1))[0], np.array(camera["pos"], float)
        self.at = np.zeros((1, 4))                                                                       # x, y, heading, height of the hips on the map
        self.height, self.tag = np.zeros((1, CELLS * CELLS)), np.zeros((1, CELLS * CELLS)) - 1.0
        self.past = None                                                                                 # how it stood in the last five steps: an image is 60 or 80 ms old

    def cells(self, x, y):
        """(number of the cell, which place it stands for)"""
        i, j = np.floor(x / CELL), np.floor(y / CELL)
        return ((i % CELLS) * CELLS + (j % CELLS)).astype(np.int64), np.floor(i / CELLS) * 1024 + np.floor(j / CELLS) + 524800.0

    def write(self, x, y, z, ok):
        """The highest of the points in a cell counts; what was there before goes."""
        cell, tag = self.cells(x, y)
        nothing, rows = -1.0e3, np.arange(len(cell))[:, None]
        top, place = np.full_like(self.height, nothing), np.full_like(self.tag, nothing)
        np.maximum.at(top, (rows, cell), np.where(ok, z, nothing))
        np.maximum.at(place, (rows, cell), np.where(ok, tag, nothing))
        new = top > nothing / 2
        self.height, self.tag = np.where(new, top, self.height), np.where(new, place, self.tag)

    def read(self, x, y):
        """(height, known) at places (1, K) of the map."""
        cell, tag = self.cells(x, y)
        return np.take_along_axis(self.height, cell, 1), np.take_along_axis(self.tag, cell, 1) == tag

    def step(self, senses, s, ends, waist, image, pace):
        """A control step: `ends` are heels and toes in own views, `waist` the default angles of the waist, `image` (1, pixels) is late, `pace` its speed in the last step."""
        up, spin = -senses[:, :3], senses[:, 3:6]
        L = level(up)
        ends = np.stack((ends[:, 0], ends[:, 1] * POLAR), 1).reshape(-1, 4, 3)                           # left heel and toe, right heel and toe
        load = (np.concatenate((s["my leg's strain"], s["my leg's speed"]), -1) @ LOAD[:, None])[..., 0] + LOAD_0
        height = ends[..., 2].reshape(-1, 2, 2)
        low = np.minimum(height[..., 0], height[..., 1])
        lies = np.exp(-(height - low[..., None]) / 0.012)
        lies = lies / lies.sum(-1)[..., None]                                                            # heel or toe: what is lower bears
        bears = ((load - FIRM).clip(0.0, 300.0)[..., None] * lies).reshape(-1, 4)
        yaw = self.at[:, 2]
        c, k = np.cos(yaw), np.sin(yaw)
        move = np.stack((c * pace[:, 0] - k * pace[:, 1], k * pace[:, 0] + c * pace[:, 1], pace[:, 2]), -1) * DT if self.past else np.zeros((1, 3))
        x, y, z = self.at[:, 0] + move[:, 0], self.at[:, 1] + move[:, 1], self.at[:, 3] + move[:, 2]
        yaw = yaw + (L @ spin[..., None])[:, 2, 0] * DT
        c, k = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        # what carries stands on the map: that sets the height of the hips right.  Where nothing is known yet, the ground is known from now on
        fx, fy, fz = x[:, None] + (c * ends[..., 0] - k * ends[..., 1]), y[:, None] + (k * ends[..., 0] + c * ends[..., 1]), ends[..., 2]
        there, known = self.read(fx, fy)
        off = there - (z[:, None] + fz)
        firm = np.where(known & (np.abs(off) < NEAR), bears, 0.0)
        z = z + SNAP * (off * firm).sum(-1) / (firm.sum(-1) + 30.0)
        self.write(fx, fy, z[:, None] + fz, (bears > 60.0) & ~known)
        self.at = np.stack((x, y, yaw, z), -1)
        now = (self.at, L, *torso(senses[:, 18:21] + waist))
        self.past = [now] + self.past[:4] if self.past else [now] * 5
        self.look(image, self.past[3], self.past[4], z + np.minimum(low[:, 0], low[:, 1]))

    def look(self, image, pose, earlier, floor):
        """Writes the points of an image that was taken between two poses; `floor`: height of the lower foot."""
        depth = (image[:, self.pick] + 0.5) * (self.far - self.near) + self.near
        at, L, R, p = pose
        at, M = 0.5 * (at + earlier[0]), L @ R
        point = ((M @ (self.eye[:, None] + np.zeros_like(M[..., :1])) + (L @ p[..., None])).swapaxes(-1, -2)
                 + (self.rays[None] * depth[..., None]) @ M.swapaxes(-1, -2))
        c, s = np.cos(at[:, 2])[:, None], np.sin(at[:, 2])[:, None]
        x, y, z = at[:, 0:1] + c * point[..., 0] - s * point[..., 1], at[:, 1:2] + s * point[..., 0] + c * point[..., 1], at[:, 3:4] + point[..., 2]
        ok = ((depth < self.far - 0.02) & (depth > self.near + 0.02) & (z < floor[:, None] + HIGHEST)
              & (point[..., 0] ** 2 + point[..., 1] ** 2 < REACH ** 2))
        # most of what is seen was seen before: the new points lie on the map, which sets the height of the hips right, then and now
        there, known = self.read(x, y)
        agree = ok & known
        lift = np.array([np.median((there - z)[agree]) if agree.sum() >= 60 else 0.0]).clip(-LIFT, LIFT)
        up = np.stack((lift * 0, lift * 0, lift * 0, lift), -1)
        self.at, self.past = self.at + up, [(q[0] + up, *q[1:]) for q in self.past]
        self.write(x, y, z + lift[:, None], ok)

    def lanes(self, feet_low):
        """Metres of the hips above the ground (1, 2, 2, rows), as Law.footing wants them; where nothing is known, the ground is as under the lower foot: `feet_low` (1,) metres."""
        x, y, yaw, z = (self.at[:, k:k + 1] for k in range(4))
        c, s, r, out = np.cos(yaw), np.sin(yaw), ROWS[None], []
        for side in (LANE, -LANE):
            h, known = self.read(x + c * r - s * side, y + s * r + c * side)
            out.append(np.where(known, z - h, feet_low[:, None]))
        left, right = out
        return np.stack((np.stack((left, right), 1), np.stack((right, left), 1)), 1)


# ------------------------------------------------------------------------------------------- where it goes
class Course:
    """The heading, kept account of with the gyroscope.  An order means a turning rate, taken up with one short lag, and the robot should have turned by what that adds up to: what it has turned
    too little it is asked to turn besides.  Told to go straight on, it also goes back to the line on which it was told so: beside that line, at a narrow gate, a wrist meets the post."""

    LAG = 0.15                                                # seconds in which a turning rate is taken up, as the driver's model of a robot has it
    TURN = (3.0, 10.0, 0.5)                                   # rad/s for each radian off; seconds in which an old error is forgotten; rad/s at most
    LINE = (10.0, 5.0, 0.4)                                   # the same for each metre beside the line

    def __init__(self, turns):
        self.turns, self.off, self.ref, self.side = turns, np.zeros(1), np.zeros(1), np.zeros(1)
        self.moves, self.ahead = (np.array([float(k in some) for k in range(ORDERS)]) for some in (MOVES, STRAIGHT_ON))

    def steer(self, senses, order, pace):
        """rad/s to be added to the turn that the order means; `pace`: its own speed in the last step."""
        (gain, leak, most), (pull, fade, limit) = self.TURN, self.LINE
        rate = turning(senses)
        self.ref = self.ref + (DT / self.LAG) * (self.turns[order] - self.ref)
        self.off = (self.off + (self.ref - rate) * DT) * (1 - DT / leak) * self.moves[order]
        self.side = (self.side + DT * (pace[:, 1] * np.cos(self.off) - pace[:, 0] * np.sin(self.off))) * (1 - DT / fade) * self.ahead[order]      # metres to the left of the line
        return (gain * self.off).clip(-most, most) + -(pull * self.side).clip(-limit, limit)


class Grip:
    """Is the ground slippery?  Nothing on board tells it, but a foot that slides shows: the lower foot goes sideways against what the robot takes for its own speed, the ankles and the trunk work
    harder.  Fourteen such signals, each less its usual value under the order, are smoothed and weighted into one sum.  Above the bar the ground counts as slippery, and for HOLD seconds more;
    then the robot walks where it is told to run, because most falls on such ground come when a run is stopped."""

    HOLD = 10.0
    WALK = {6: 1, 7: 2, 8: 3, 9: 4, 10: 5}                    # run, and the walk that goes the same way

    def __init__(self, law, kept):
        self.law, self.usual, self.weights, self.middle, self.bar, self.tau = law, *(kept[k] for k in ("usual", "weights", "middle")), float(kept["bar"]), float(kept["tau"])
        self.mean, self.left = np.zeros(len(self.weights)), 0.0

    def order(self, order):
        """What is done for this order."""
        return self.WALK.get(order, order) if self.left > 0 else order

    def step(self, z, order, s, pace):
        """After the speed has been estimated: senses (1, 93), the order that was carried out, signals, its own speed (3,)."""
        foot, feet = s["my foot"][0], s["my foot's pace"][0] / 0.3
        low, clear = int(foot[:, 2].argmin()), abs(foot[0, 2] - foot[1, 2]) > 0.03
        ahead, aside = feet[low, 0], feet[low, 1] * (1 - 2 * low)
        (v, w), spin = self.law.velocity[order], z[0, 3:6]
        speed = lambda j: abs(z[0, 35 + j]) + abs(z[0, 41 + j])                                          # noqa: E731 - of a joint of both legs
        x = np.array([np.hypot(ahead - pace[0], aside - pace[1]) * clear, abs(aside - pace[1]) * clear, max(v - pace[0], 0.0), abs(v - pace[0]), abs(w - spin[2]), abs(spin[0]),
                      abs(spin[1]), np.hypot(z[0, 0], z[0, 1]), abs(pace[2]), speed(5), speed(1), speed(2), np.abs(s["my leg's strain"]).sum(), abs(spin[2])])
        self.mean = self.mean + DT / self.tau * (x - self.usual[order] - self.mean)
        self.left = self.HOLD if float((self.mean - self.middle) @ self.weights) > self.bar else self.left - DT


# ------------------------------------------------------------------------------------------- at the controls
class Program:
    """(history, depth, command) -> action, for one robot: it remembers its map, its speed, its course and its grip."""

    def __init__(self, tables):
        law, kept, grip, camera = self.tables = tables
        self.law, self.gains = law, kept["gains"]
        self.map, self.pace, self.course, self.gait, self.grip = Map(camera), Pace(law, kept["speed"]), Course(law.velocity[:, 1]), Gait(), Grip(law, grip)

    def anew(self):
        """The same program with nothing in its memory."""
        return Program(self.tables)

    def __call__(self, history, depth, command):
        command = self.grip.order(command)
        z, order = history[-1:].astype(np.float64), np.array([command])
        s, g, feet = self.law.signals(z, order, self.course.steer(z, order, self.pace.now))
        ends = feet[-1]
        self.map.step(z, s, ends, self.law.default[12:15], np.asarray(depth, np.float64).reshape(1, -1), self.pace.now)
        s.update(self.law.footing(feet, self.map.lanes(-ends[..., 2].reshape(1, -1).min(1))))
        self.pace.step(s, g, z)
        s["my speed"] = 2 * both(self.pace.now, POLAR)
        self.grip.step(z, command, s, self.pace.now[0])
        x = np.nan_to_num(self.law.regressors(s, g), nan=0.0, posinf=20, neginf=-20).clip(-20, 20)
        return self.law.act(x, self.gains[self.gait.mode(order)])[0].clip(-12, 12)


def load(directory, meta):
    """The program with the numbers of a policy directory: tables.npz (`gains` (modes, signals, 16) and `speed`), grip.npz, and in meta.json what each order means to it."""
    kept, grip = (dict(np.load(directory / name)) for name in ("tables.npz", "grip.npz"))
    kept = {k: v.astype(np.float64) for k, v in kept.items()}
    velocity = np.array(meta["command_velocity"], float)[:, [0, 2]]                                      # ahead and round; it never goes sideways
    return Program((Law(meta["default_joint_pos"], meta["action_scale"], velocity), kept, grip, meta["camera"]))


class Pilot(svm.Pilot):
    """The policy may be shared by two robots; what it remembers is each one's own."""

    def reset(self, seed=0):
        super().reset(seed)
        self.policy = self.policy.anew()
