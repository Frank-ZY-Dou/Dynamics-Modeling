#!/usr/bin/env python3
"""Measure an arena from pixels read one by one in several pictures of it, when no drawing exists.

    python arena/measure/views.py READINGS.py            # fit, print the numbers, write READINGS.fit.json
    python arena/measure/views.py --selftest             # a made-up scene, to check the method itself

`heights.py` beside this file fitted one camera and one height per part to a plan that a drawing gave.  Here nothing
is given but the pictures, so the plan is fitted too.  Everything unknown is a named number:

  - a camera is seven names (x, y, z, yaw, pitch, roll, focal); pictures taken by one camera that only turned and
    zoomed share the three names of its place;
  - a point of the arena is three names (x, y, z); points share names where the thing is built that way: the four
    corners of a board lying along the axes share two x, two y and one z, the foot of a post shares x and y with the
    corner above it and has z = 0.

A reading is (picture, x name, y name, z name, u, v).  A name may carry an offset in metres: "lt.w+0.03" is the
place 0.03 m beyond lt.w (a leg that stands 3 cm inside a board's corner needs no name of its own).  The world's frame
and its scale are set by the names given a value in FIXED (an origin, and one length known from elsewhere); the scale
is therefore only as good as that length.

Things that do not stand along the axes are boards: five names (x, y, turn, long, wide), its middle, the angle of its
long side from +x (anticlockwise) and its two sides.  A reading on a board is (picture, board, a, b, z name, u, v): a
goes from -1 to 1 along the long side, b from -1 to 1 along the wide one (to the left of the long side's direction), so
("p1", "bench", 1, -1, "bench.top", u, v) is a corner and the same with "0" the foot below it.  Instead of a number a
or b may be "?": the pixel lies somewhere along that edge, as when its corner is hidden; it then holds the edge only
across its direction.

The height of a board that slopes may run: "p.zs~p.zn" goes from p.zs at a = -1 to p.zn at a = 1, "p.zs~~p.zn" the same with b;
so a pixel can be read anywhere on the edge of a sloping board.

A tube is six names, its two ends (x1, y1, z1, x2, y2, z2).  A reading on a tube is (picture, tube, t, u, v): t goes from
0 at the first end to 1 at the second, and "?" says that the pixel lies on the tube at a place that is not known.  Two
pictures from different sides then place a tube whose ends nobody sees; two of its six names may be FIXED, since a line
does not say where it ends.
All names are fitted together by least squares on the pixels, with points far off the fit counted for less.

READINGS.py defines:
    SIZE     {picture: (width, height)}
    CAMERAS  {picture: (x, y, z, yaw, pitch, roll, focal) as names}; an eighth name is the lens's bend: a point at the
             angle r from the picture's middle (as a tangent) is seen at r (1 + bend r^2).  Two names more in place of the
             bend are a fisheye lens (an action camera): a point at the angle t (radians) from the axis is seen
             focal t (1 + k1 t^2 + k2 t^4) from the middle; a tenth and an eleventh name move that middle, in pixels
             to the right and down
    READINGS [(picture, xname, yname, zname, u, v), ...]         # the name "0" is the number 0
    BOARDS   {board: (x, y, turn, long, wide) as names}  (optional)
    TUBES    {tube: (x1, y1, z1, x2, y2, z2) as names}  (optional)
    RINGS    {ring: (x, y, z, turn, radius) as names}  (optional): an upright circle (the rim of a tyre, a round window), its
             middle, the angle of its level diameter from +x, its radius.  A reading on a ring is (picture, ring, t, u, v)
             like one on a tube: t goes once round from 0 to 1, from the end of the level diameter upwards; "?" as there
    FIXED    {name: value}
    START    {name: first guess}                                  # metres, radians; focal in pixels
    PIXEL    standard error of a reading in pixels (optional, 2.0)
    GRAIN    how far a thing is from its drawing, metres (optional, 0): rounded corners, legs a little out of the upright.  The error of a
             reading is then that of PIXEL and of GRAIN together, larger in pixels where the camera stands near
    FINE     {board, tube or ring: standard error in pixels} (optional) of what is read more sharply than the rest, such as
             the seams of a tiled floor: a line traced over a hundred pixels is known better than a corner
    ROLL     {name of a roll: how far from level that camera may be held, radians}  (optional; 0.03 where not given)
    LOOSE    [readings]  (optional) points placed after the fit, with the cameras and everything else held: what is read
             less surely, or in one picture only, is put where the cameras see it and does not move them
    CHECKS   [readings]  (optional) of pictures that the fit does not see.  With the arena held, the camera of such a
             picture is found from its other readings and each reading is predicted without itself
    LAST_STAGE  True (optional): from where the damped steps stop, go on down to the minimum with full steps.  Large fits need
             it: with hundreds of names the damped steps end centimetres short.  New arenas set it; those of 2016, 2017 and
             2021 were published without it and come out as they are

Only numpy.  Angles: yaw is the direction the camera looks in, clockwise from +y seen from above; pitch is downward.
"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def project(camera, points, centre):
    """Pixels (N, 2) of points (N, 3) for a camera (x, y, z, yaw, pitch down, roll, focal[, bend]) or, for a fisheye,
    (x, y, z, yaw, pitch down, roll, focal, k1, k2[, right, down])."""
    x, y, z, yaw, pitch, roll, focal = camera[:7]
    ahead = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    up = np.cross(right, ahead)
    right, up = np.cos(roll) * right + np.sin(roll) * up, -np.sin(roll) * right + np.cos(roll) * up
    d = points - np.array([x, y, z])
    if len(camera) > 8:                                      # a fisheye: equidistant with two terms
        across, upward = d @ right, d @ up
        flat = np.hypot(across, upward) + 1e-12
        t = np.arctan2(flat, d @ ahead)
        far = focal * t * (1 + camera[7] * t ** 2 + camera[8] * t ** 4) / flat
        shift = camera[9:11] if len(camera) > 10 else (0.0, 0.0)
        return np.stack([centre[0] + shift[0] + far * across, centre[1] + shift[1] - far * upward], axis=1)
    depth = np.maximum(d @ ahead, 1e-6)
    if len(camera) > 7:                                      # a lens that bends straight lines
        across, upward = (d @ right) / depth, (d @ up) / depth
        bend = 1 + camera[7] * np.minimum(across ** 2 + upward ** 2, 4.0)
        return np.stack([centre[0] + focal * across * bend, centre[1] - focal * upward * bend], axis=1)
    return np.stack([centre[0] + focal * (d @ right) / depth, centre[1] - focal * (d @ up) / depth], axis=1)


def offset(name):
    """("lt.w", 0.03) for "lt.w+0.03"; (name, 0.0) for a plain name."""
    for sign in "+-":
        base, mark, rest = name.rpartition(sign)
        if mark and base and rest.replace(".", "", 1).isdigit():
            return base, float(sign + rest)
    return name, 0.0


class Problem:
    """The unknown numbers of an arena and its cameras.  All readings are computed at once (21 columns a reading: a camera's eleven numbers, then those
    of the board, tube, point or ring it is of), so that thousands of readings take seconds.  A place marked "?" is no unknown of the fit: it is found for every
    state as the point of the line nearest to the pixel, and such a reading holds the line only across its direction."""

    def __init__(self, size, cameras, readings, fixed, start, pixel=2.0, boards=None, roll=None, tubes=None, grain=0.0, rings=None, fine=None, last=False):
        self.size, self.cameras, self.fixed, self.grain, self.last = size, cameras, dict(fixed), grain, last
        self.boards, self.tubes, self.roll, self.rings = dict(boards or {}), dict(tubes or {}), dict(roll or {}), dict(rings or {})
        self.fixed["0"] = 0.0
        self.pictures = sorted({r[0] for r in readings})
        self.by_picture = {p: [tuple(r) for r in readings if r[0] == p] for p in self.pictures}
        self.readings = [r for p in self.pictures for r in self.by_picture[p]]
        self.pixels = np.array([r[-2:] for r in self.readings], dtype=float).reshape(-1, 2)
        self.pixel = np.array([(fine or {}).get(r[1], pixel) if len(r) != 6 else pixel for r in self.readings], dtype=float)
        used = [n for names in cameras.values() for n in names]
        for r in self.readings:
            used += self.names_of(r)
        self.parts = {n: offset(n) for n in used}
        self.names = sorted({self.parts[n][0] for n in used} - set(self.fixed))
        missing = [n for n in self.names if n not in start]
        if missing:
            raise SystemExit(f"no first guess for: {' '.join(missing)}")
        self.index = {n: i for i, n in enumerate(self.names)}
        self.start = np.array([float(start[n]) for n in self.names])
        # step of a name for numerical derivatives and for the scaling of the normal equations
        self.scale = np.array([self.step_of(n) for n in self.names])
        self.table()

    def table(self):
        """Which name (or number) stands in which of the 21 columns of each reading."""
        columns = dict(self.index)
        for n in self.fixed:
            columns[n] = len(columns)
        n = len(self.readings)
        self.held = np.array(list(self.fixed.values()), dtype=float)
        self.column, self.shift = np.full((n, 21), columns["0"]), np.zeros((n, 21))
        self.kind, self.free, self.middle = np.zeros(n, int), np.full(n, -1), np.zeros((n, 2))
        self.round = np.array([len(self.cameras[r[0]]) > 8 for r in self.readings], dtype=bool)      # seen through a fisheye
        for i, r in enumerate(self.readings):
            camera = [*self.cameras[r[0]], "0", "0", "0", "0"][:11]
            if len(r) == 7:                                      # a board: x, y, turn, long, wide, height, a, b, second height, how it runs
                heights = [z for z in r[4].split("~") if z]
                row = [*self.boards[r[1]], heights[0], r[2], r[3], heights[-1], (0.0, 1.0, 2.0)[r[4].count("~")]]
            elif len(r) == 5 and r[1] in self.rings:             # a ring: its middle, turn and radius, and the place on it
                row, self.kind[i] = [*self.rings[r[1]], r[2]], 3
            elif len(r) == 5:                                    # a tube: its two ends and the place on it
                row, self.kind[i] = [*self.tubes[r[1]], r[2]], 1
            else:                                                # a point
                row, self.kind[i] = list(r[1:4]), 2
            for k, value in enumerate([*camera, *row]):
                if value == "?":
                    self.free[i], self.shift[i, k] = k, 0.5 if len(r) == 5 else 0.0
                elif isinstance(value, str):
                    base, self.shift[i, k] = self.parts.get(value) or offset(value)
                    self.column[i, k] = columns[base]
                else:
                    self.shift[i, k] = float(value)
            self.middle[i] = self.size[r[0]][0] / 2, self.size[r[0]][1] / 2
        self.loose = np.nonzero(self.free >= 0)[0]
        self.rolls = [n for n in self.names if n.endswith(".roll")]

    def names_of(self, r):
        """The names a reading depends on, the camera's apart."""
        if len(r) == 6:
            return list(r[1:4])
        shape, rest = (self.rings if r[1] in self.rings else self.tubes, r[2:3]) if len(r) == 5 else (self.boards, [*r[2:4], *(z for z in r[4].split("~") if z)])
        return [*shape[r[1]], *(n for n in rest if isinstance(n, str) and n != "?")]

    def step_of(self, name):
        kind = name.rsplit(".", 1)[-1]
        return {"yaw": 0.05, "pitch": 0.05, "roll": 0.01, "focal": 50.0, "bend": 0.02, "turn": 0.05, "k1": 0.02, "k2": 0.02,
                "right": 5.0, "down": 5.0}.get(kind, 0.2)

    def value(self, state, name):
        base, shift = self.parts.get(name) or offset(name)
        return (self.fixed[base] if base in self.fixed else state[self.index[base]]) + shift

    def place(self, state, reading):
        """The point (x, y, z) a reading is of."""
        if len(reading) == 6:
            return [self.value(state, n) for n in reading[1:4]]
        if len(reading) == 5:
            t = self.value(state, reading[2]) if isinstance(reading[2], str) else float(reading[2])
            if reading[1] in self.rings:
                x, y, z, turn, radius = (self.value(state, n) for n in self.rings[reading[1]])
                level, up = radius * np.cos(2 * np.pi * t), radius * np.sin(2 * np.pi * t)
                return [x + level * np.cos(turn), y + level * np.sin(turn), z + up]
            ends = [self.value(state, n) for n in self.tubes[reading[1]]]
            return [a + t * (b - a) for a, b in zip(ends[:3], ends[3:])]
        x, y, turn, long, wide = (self.value(state, n) for n in self.boards[reading[1]])
        a, b = (self.value(state, n) if isinstance(n, str) else float(n) for n in reading[2:4])
        heights = [self.value(state, z) for z in reading[4].split("~") if z]
        z = heights[0] + (heights[-1] - heights[0]) * ((a if reading[4].count("~") == 1 else b) + 1) / 2
        a, b, c, d = a * long / 2, b * wide / 2, np.cos(turn), np.sin(turn)
        return [x + a * c - b * d, y + a * d + b * c, z]

    def rows(self, state):
        return np.concatenate([state, self.held])[self.column] + self.shift

    def points(self, rows):
        """The points (n, 3) of all readings."""
        g, out = rows[:, 11:], np.zeros((len(rows), 3))
        k = self.kind == 0
        q = g[k]
        a, b, c, d = q[:, 6] * q[:, 3] / 2, q[:, 7] * q[:, 4] / 2, np.cos(q[:, 2]), np.sin(q[:, 2])
        share = np.where(q[:, 9] == 1, (q[:, 6] + 1) / 2, np.where(q[:, 9] == 2, (q[:, 7] + 1) / 2, 0.0))
        out[k] = np.stack([q[:, 0] + a * c - b * d, q[:, 1] + a * d + b * c, q[:, 5] + (q[:, 8] - q[:, 5]) * share], axis=1)
        k = self.kind == 1
        out[k] = g[k, :3] + g[k, 6:7] * (g[k, 3:6] - g[k, :3])
        k = self.kind == 2
        out[k] = g[k, :3]
        k = self.kind == 3
        q = g[k]
        level, up = q[:, 4] * np.cos(2 * np.pi * q[:, 5]), q[:, 4] * np.sin(2 * np.pi * q[:, 5])
        out[k] = np.stack([q[:, 0] + level * np.cos(q[:, 3]), q[:, 1] + level * np.sin(q[:, 3]), q[:, 2] + up], axis=1)
        return out

    def seen(self, rows):
        """project() for all readings at once, each with its own camera: pixels and depths."""
        x, y, z, yaw, pitch, roll, focal, bend = rows[:, :8].T
        cy, sy, cp, sp, cr, sr, nought = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll)[:, None], np.sin(roll)[:, None], np.zeros(len(yaw))
        ahead, right = np.stack([sy * cp, cy * cp, -sp], axis=1), np.stack([cy, -sy, nought], axis=1)
        up = np.cross(right, ahead)
        right, up = cr * right + sr * up, -sr * right + cr * up
        d = self.points(rows) - np.stack([x, y, z], axis=1)
        deep = (d * ahead).sum(axis=1)
        depth = np.maximum(deep, 1e-6)
        across, upward = (d * right).sum(axis=1) / depth, (d * up).sum(axis=1) / depth
        size = focal * (1 + bend * np.minimum(across ** 2 + upward ** 2, 4.0))
        out = np.stack([self.middle[:, 0] + size * across, self.middle[:, 1] - size * upward], axis=1)
        k = self.round
        if k.any():                                              # a fisheye: equidistant with two terms
            across, upward = (d[k] * right[k]).sum(axis=1), (d[k] * up[k]).sum(axis=1)
            flat = np.hypot(across, upward) + 1e-12
            t = np.arctan2(flat, deep[k])
            far = focal[k] * t * (1 + bend[k] * t ** 2 + rows[k, 8] * t ** 4) / flat
            out[k] = np.stack([self.middle[k, 0] + rows[k, 9] + far * across, self.middle[k, 1] + rows[k, 10] - far * upward], axis=1)
            depth = np.where(k, np.maximum(np.linalg.norm(d, axis=1), 1e-6), depth)      # what a pixel is worth there: by the distance
        return out, depth

    def predicted(self, state):
        return self.gaps(state)[1] + self.pixels

    def gaps(self, state):
        """The columns with the free places found, the misses (across the line only where a place is free), the line's direction there."""
        rows, along = self.rows(state), np.zeros((len(self.readings), 2))
        w, k = self.loose, self.free[self.loose]
        for _ in range(3 if len(w) else 0):
            here, moved = self.seen(rows)[0], rows.copy()
            moved[w, k] += 1e-4
            d = (self.seen(moved)[0] - here)[w] / 1e-4
            size2 = np.maximum((d * d).sum(axis=1), 1e-9)
            rows[w, k] = np.clip(rows[w, k] + np.clip(((self.pixels[w] - here[w]) * d).sum(axis=1) / size2, -0.5, 0.5), -3.0, 3.0)
            along[w] = d / np.sqrt(size2)[:, None]
        gap = self.seen(rows)[0] - self.pixels
        return rows, gap - (gap * along).sum(axis=1)[:, None] * along, along

    def errors_of(self, rows):
        """The error expected of each reading, in pixels: that of reading, and how far the thing is from its drawing."""
        return np.hypot(self.pixel, self.grain * np.abs(rows[:, 6]) / self.seen(rows)[1])

    def derivative(self, rows, along, weight, roll, rolls):
        """How the weighted misses change with every name, over a step of 1e-5 of its scale; for a free place only across its line."""
        many, unknown = len(self.readings), len(self.names)
        here, jac = self.seen(rows)[0], np.zeros((2 * many + len(roll), unknown))
        for k in range(self.column.shape[1]):
            which = np.nonzero(self.column[:, k] < unknown)[0]
            if not len(which):
                continue
            name, near = self.column[which, k], rows.copy()
            near[which, k] += 1e-5 * self.scale[name]
            d = self.seen(near)[0] - here
            d = (d - (d * along).sum(axis=1)[:, None] * along)[which] * weight[which][:, None] / 1e-5
            np.add.at(jac, (2 * which, name), d[:, 0])
            np.add.at(jac, (2 * which + 1, name), d[:, 1])
        jac[2 * many + np.arange(len(roll)), roll] = self.scale[roll] / rolls
        return jac

    def bottom(self, state, roll, rolls, rounds=80):
        """From where the damped steps stop down to the minimum: full Gauss-Newton steps, the weights renewed at each.  With hundreds of
        names the damped steps creep along what hangs together weakly, a camera's place and its focal length, and end short of it.
        Directions that no reading holds are left where they are."""
        normal, cost = None, np.inf
        for _ in range(rounds):
            rows, gap, along = self.gaps(state)
            self.shift[self.loose, self.free[self.loose]] = rows[self.loose, self.free[self.loose]]
            sigma = self.errors_of(rows)
            off = np.linalg.norm(gap, axis=1) / sigma
            weight = np.where(off > 2.5, 2.5 / np.maximum(off, 1e-9), 1.0) / sigma
            residual = lambda gap, state: np.concatenate([(gap * weight[:, None]).ravel(), state[roll] / rolls])      # noqa: E731,B023
            base, jac = residual(gap, state), self.derivative(rows, along, weight, roll, rolls)
            normal, cost = jac.T @ jac, float(base @ base)
            u, size, turned = np.linalg.svd(jac, full_matrices=False)
            held = size > 1e-5 * size[0]
            move = -turned[held].T @ ((u.T @ base)[held] / size[held])
            for share in (1.0, 0.5, 0.25, 0.1, 0.03):
                new = state + share * move * self.scale
                got = residual(self.gaps(new)[1], new)
                got = float(got @ got)
                if np.isfinite(got) and got < cost:
                    break
            else:
                break
            state = new
            if cost - got < 1e-7 * cost:
                break
        return state, cost, normal

    def initial_gaps(self, state):
        """Start the free points on their lines and rings before linearizing."""
        self.shift[self.loose, self.free[self.loose]] = np.where(self.kind[self.loose] == 1, 0.5, 0.0)
        ring = self.loose[self.kind[self.loose] == 3]
        if len(ring):                                            # where on its ring a pixel lies: begin at the nearest of 24 places
            rows, far = self.rows(state), np.full((24, len(ring)), np.inf)
            for i in range(24):
                rows[ring, self.free[ring]] = i / 24
                far[i] = np.linalg.norm(self.seen(rows)[0][ring] - self.pixels[ring], axis=1)
            self.shift[ring, self.free[ring]] = far.argmin(axis=0) / 24
        return self.gaps(state)

    def fit(self, state=None, steps=300):
        state = self.start.copy() if state is None else state.copy()
        many, unknown = len(self.readings), len(state)
        roll, rolls = np.array([self.index[n] for n in self.rolls], int), np.array([self.roll.get(n, 0.03) for n in self.rolls])      # cameras are held level
        rows, gap, along = self.initial_gaps(state)
        sigma = self.errors_of(rows)
        weight, damp, normal = 1 / sigma, 1e-2, np.eye(unknown)
        residual = lambda gap, state: np.concatenate([(gap * weight[:, None]).ravel(), state[roll] / rolls])      # noqa: E731
        base = residual(gap, state)
        cost = float(base @ base)
        fresh = True
        for step in range(steps):
            if fresh:                                            # the state or the weights are new: the derivatives over a step of 1e-5 of each name's scale
                jac = self.derivative(rows, along, weight, roll, rolls)
                base = residual(gap, state)
                normal, slope, fresh = jac.T @ jac, jac.T @ base, False
            try:
                move = np.linalg.solve(normal + damp * np.diag(np.diag(normal) + 1e-9), -slope)
            except np.linalg.LinAlgError:
                damp *= 10
                continue
            new = state + move * self.scale
            rows2, gap2, along2 = self.gaps(new)
            got = residual(gap2, new)
            got = float(got @ got)
            if np.isfinite(got) and got < cost:
                done = cost - got < 1e-10 * cost
                state, cost, rows, gap, along, damp, fresh = new, got, rows2, gap2, along2, max(damp / 5, 1e-10), True
                self.shift[self.loose, self.free[self.loose]] = rows[self.loose, self.free[self.loose]]
                if done and step > 130:
                    break
            else:
                damp *= 4
                if damp > 1e12:
                    break
            if step in (60, 100, 130):                    # points far from the fit count for less
                sigma = self.errors_of(rows)
                off = np.linalg.norm(gap, axis=1) / sigma
                weight = np.where(off > 2.5, 2.5 / np.maximum(off, 1e-9), 1.0) / sigma
                base = residual(gap, state)
                cost, fresh = float(base @ base), True
        if self.last:
            state, cost, normal = self.bottom(state, roll, rolls)
        rows, gap, along = self.gaps(state)
        sigma = self.errors_of(rows)
        try:
            errors = np.sqrt(np.maximum(np.diag(np.linalg.inv(normal + 1e-12 * np.eye(unknown))), 0.0)) * self.scale
        except np.linalg.LinAlgError:
            errors = np.full(unknown, np.nan)
        self.sigma, self.depth, self.focal = sigma, self.seen(rows)[1], rows[:, 6]
        return state, errors, np.linalg.norm(gap, axis=1), cost

    def centimetres(self, miss):
        """The misses at the things."""
        return 100 * miss * self.depth / np.abs(self.focal)

    def report(self, state, errors, miss):
        lines, cm = [], self.centimetres(miss)
        for p in self.pictures:
            c = [self.value(state, n) for n in self.cameras[p]]
            k = np.array([r[0] == p for r in self.readings])
            lines.append(f"{p}: camera at ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) m, yaw {np.degrees(c[3]):.1f}, down "
                         f"{np.degrees(c[4]):.1f}, roll {np.degrees(c[5]):.2f} degrees, focal {c[6]:.0f} px; "
                         f"{k.sum()} readings, median miss {np.median(miss[k]):.1f} px ({np.median(cm[k]):.1f} cm), worst {miss[k].max():.1f} px")
        lines.append(f"{'name':<26}{'value':>9}{'+-':>7}")
        for n in self.names:
            if n.rsplit(".", 1)[-1] in ("yaw", "pitch", "roll", "focal") or n.startswith("cam"):
                continue
            lines.append(f"{n:<26}{state[self.index[n]]:>9.3f}{errors[self.index[n]]:>7.3f}")
        return "\n".join(lines)


def load(path):
    spec = importlib.util.spec_from_file_location("readings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def options(data):
    return {"boards": getattr(data, "BOARDS", None), "roll": getattr(data, "ROLL", None), "tubes": getattr(data, "TUBES", None), "grain": getattr(data, "GRAIN", 0.0),
            "rings": getattr(data, "RINGS", None), "fine": getattr(data, "FINE", None), "last": getattr(data, "LAST_STAGE", False)}


def check(data, held, start, more):
    """How well the fitted arena foretells pictures that the fit never saw: {picture: misses in pixels and centimetres}."""
    pixel, out = getattr(data, "PIXEL", 2.0), {}
    for p in sorted({r[0] for r in data.CHECKS}):
        rows, camera = [r for r in data.CHECKS if r[0] == p], {p: data.CAMERAS[p]}
        whole = Problem(data.SIZE, camera, rows, held, start, pixel, **more)
        first, _, _, _ = whole.fit()
        first = dict(zip(whole.names, first))
        misses = []
        for i, row in enumerate(rows):
            if "?" in row[2:4]:                              # a line helps to place the camera; where on it the pixel lies is not known
                continue
            part = Problem(data.SIZE, camera, rows[:i] + rows[i + 1:], held, {**start, **first}, pixel, **more)
            state, _, _, _ = part.fit()
            pose = [part.value(state, n) for n in camera[p]]
            point = np.array(part.place(state, row))
            seen = project(pose, point[None], (data.SIZE[p][0] / 2, data.SIZE[p][1] / 2))[0]
            miss = float(np.linalg.norm(seen - np.array(row[-2:])))
            misses.append((miss, 100 * miss / abs(pose[6]) * float(np.linalg.norm(point - np.array(pose[:3])))))
        px, cm = np.array(misses).T
        out[p] = {"readings": len(misses), **({"lines": len(rows) - len(misses)} if len(rows) > len(misses) else {}), "median_px": round(float(np.median(px)), 1), "worst_px": round(float(px.max()), 1),
                  "median_cm": round(float(np.median(cm)), 1), "worst_cm": round(float(cm.max()), 1)}
    return out


def whole_parts(data, picture, held, start, more):
    """{thing: (shift in cm, +-)}: every thing that a picture shows with three corners or more, foretold as a whole: the camera is found
    from everything else in the picture, then the thing is moved and turned on the floor until it lies on its own readings.  A
    thing that stands in the wrong place shows here and not in check(), where its other corners hold the camera."""
    pixel, out, camera = getattr(data, "PIXEL", 2.0), {}, {picture: data.CAMERAS[picture]}
    rows = [r for r in [*data.READINGS, *getattr(data, "CHECKS", [])] if r[0] == picture]
    start, held = {**start, **held}, {n: v for n, v in held.items() if n not in camera[picture] or n in data.FIXED}
    thing = lambda r: offset(more["boards"][r[1]][0])[0].rsplit(".", 1)[0] if len(r) == 7 else None      # noqa: E731
    for name in sorted({thing(r) for r in rows} - {None}):
        mine, rest = [r for r in rows if thing(r) == name and "?" not in r[2:4]], [r for r in rows if thing(r) != name]
        if len(mine) < 3 or len(rest) < 5:
            continue
        part = Problem(data.SIZE, camera, rest, held, start, pixel, **more)
        state, errors, _, _ = part.fit()
        pose, centre = [part.value(state, n) for n in camera[picture]], (data.SIZE[picture][0] / 2, data.SIZE[picture][1] / 2)
        loose = max(errors[part.index[n]] for n in camera[picture][:2] if n in part.index)
        points, seen = np.array([part.place(state, r) for r in mine]), np.array([r[-2:] for r in mine], dtype=float)
        middle, move = points[:, :2].mean(axis=0), np.zeros(3)

        def gap(m):
            c, s = np.cos(m[2]), np.sin(m[2])
            moved = points.copy()
            moved[:, :2] = middle + (points[:, :2] - middle) @ np.array([[c, s], [-s, c]]) + m[:2]
            return (project(pose, moved, centre) - seen) / pixel
        for _ in range(25):
            base = gap(move)
            weight = 1 / np.maximum(1, np.linalg.norm(base, axis=1) / 3)[:, None]
            jac = np.stack([((gap(move + h) - base) * weight).ravel() / 1e-5 for h in 1e-5 * np.eye(3)], axis=1)
            normal = jac.T @ jac + np.diag([10.0, 10.0, 400.0])                  # a thing is at first believed to stand within 0.3 m of its place
            move = move - np.linalg.solve(normal, jac.T @ (base * weight).ravel() + np.array([10.0, 10.0, 400.0]) * move)
        out[name] = (round(100 * float(np.hypot(*move[:2])), 1), round(100 * float(np.hypot(loose, np.sqrt(np.linalg.inv(normal)[:2, :2].diagonal().max()))), 1))
    return out


def selftest():
    """A made-up arena of boards and posts seen by three cameras (two of them one camera turned), found again from
    noisy pixels and poor first guesses."""
    rng = np.random.default_rng(7)
    true = {"a.w": 0.0, "a.e": 2.5, "a.s": 0.0, "a.n": 0.4, "a.top": 1.1,
            "b.w": 3.4, "b.e": 4.7, "b.s": 1.8, "b.n": 3.1, "b.top": 0.6,
            "c.w": -2.9, "c.e": -1.6, "c.s": 2.4, "c.n": 4.3, "c.top": 0.55,
            "d.w": 0.6, "d.e": 1.0, "d.s": 4.0, "d.n": 6.2, "d.top": 1.55,
            "camA.x": 1.5, "camA.y": -9.0, "camA.z": 4.5,
            "v1.yaw": 0.05, "v1.pitch": 0.42, "v1.roll": 0.0, "v1.focal": 1100.0,
            "v2.yaw": -0.20, "v2.pitch": 0.50, "v2.roll": 0.0, "v2.focal": 1500.0,
            "camB.x": -8.0, "camB.y": 1.0, "camB.z": 2.2,
            "v3.yaw": 1.45, "v3.pitch": 0.20, "v3.roll": 0.0, "v3.focal": 900.0}
    size = {"v1": (1280, 720), "v2": (1280, 720), "v3": (1280, 720)}
    cameras = {"v1": ("camA.x", "camA.y", "camA.z", "v1.yaw", "v1.pitch", "v1.roll", "v1.focal"),
               "v2": ("camA.x", "camA.y", "camA.z", "v2.yaw", "v2.pitch", "v2.roll", "v2.focal"),
               "v3": ("camB.x", "camB.y", "camB.z", "v3.yaw", "v3.pitch", "v3.roll", "v3.focal")}
    readings = []
    for view in cameras:
        camera = [true[n] for n in cameras[view]]
        for part in "abcd":
            for xs in ("w", "e"):
                for ys in ("s", "n"):
                    for zname in (f"{part}.top", "0"):
                        names = (f"{part}.{xs}", f"{part}.{ys}", zname)
                        point = np.array([[true.get(n, 0.0) for n in names]])
                        u, v = project(camera, point, (640, 360))[0] + rng.normal(0, 1.5, 2)
                        if 0 <= u < 1280 and 0 <= v < 720:
                            readings.append((view, *names, u, v))
    fixed = {"a.w": 0.0, "a.s": 0.0, "a.e": 2.5}                       # origin, and one known length
    start = {n: v + (rng.normal(0, 0.5) if "." in n and n.rsplit(".", 1)[-1] not in ("yaw", "pitch", "roll", "focal")
                     else rng.normal(0, 0.08) if n.rsplit(".", 1)[-1] in ("yaw", "pitch") else 0.0)
             for n, v in true.items()}
    for n in start:
        if n.endswith(".focal"):
            start[n] = 1200.0
        if n.startswith("cam"):
            start[n] = true[n] + rng.normal(0, 1.5)
    problem = Problem(size, cameras, readings, fixed, start, pixel=1.5)
    state, errors, miss, _ = problem.fit()
    worst = max(abs(state[problem.index[n]] - true[n]) for n in problem.names if n.split(".")[0] in ("a", "b", "c", "d"))
    print(problem.report(state, errors, miss))
    print(f"selftest: {len(readings)} readings, {len(problem.names)} unknowns; worst error of a coordinate "
          f"{worst:.3f} m; median miss {np.median(miss):.2f} px")
    print("SELFTEST: PASS" if worst < 0.10 and np.median(miss) < 3 else "SELFTEST: FAIL")
    return worst < 0.10 and np.median(miss) < 3


def selftest_boards():
    """Turned boards and two tubes seen from the air by a camera that banks, through a lens that bends; some corners
    hidden, their edges read instead; the tubes read anywhere along their length."""
    rng = np.random.default_rng(11)
    boards = {"p": (0.0, 0.0, 0.0, 2.4, 1.2, 0.9), "q": (3.1, 1.0, 0.35, 1.2, 1.2, 0.6), "r": (-2.2, 2.4, -0.5, 2.4, 0.3, 1.1),
              "s": (1.0, 3.6, 1.2, 2.4, 0.6, 1.5), "t": (-1.8, -2.4, 0.1, 1.3, 1.0, 0.6)}
    names = ("x", "y", "turn", "long", "wide", "top")
    true = {f"{b}.{n}": v for b, values in boards.items() for n, v in zip(names, values)}
    poses = {"d1": (1.0, -4.5, 4.2, -0.05, 0.75, 0.15, 700.0), "d2": (5.5, 2.5, 3.6, -1.65, 0.62, -0.20, 700.0),
             "d3": (-4.8, 3.0, 4.6, 1.80, 0.80, 0.10, 700.0), "d4": (0.4, 1.2, 6.0, 0.30, 1.35, 0.05, 700.0)}
    cameras = {}
    for view, pose in poses.items():
        true.update({f"cam{view}.{n}": v for n, v in zip(("x", "y", "z", "yaw", "pitch", "roll"), pose)})
        cameras[view] = (*(f"cam{view}.{n}" for n in ("x", "y", "z", "yaw", "pitch", "roll")), "lens.focal", "lens.bend")
    true.update({"lens.focal": 700.0, "lens.bend": -0.06})
    size = {v: (1280, 720) for v in poses}
    shape = {b: tuple(f"{b}.{n}" for n in names[:5]) for b in boards}
    pipes = {"k": (-1.0, 1.0, 1.3, 1.2, 2.2, 0.3), "m": (2.0, -1.5, 0.1, 3.6, -0.6, 1.0)}
    tubes = {t: tuple(f"{t}.{n}" for n in ("x1", "y1", "z1", "x2", "y2", "z2")) for t in pipes}
    true.update({n: v for t, names6 in tubes.items() for n, v in zip(names6, pipes[t])})
    probe = Problem(size, cameras, [], {}, {n: 0.0 for n in true}, boards=shape, tubes=tubes)
    probe.fixed.update(true)
    readings = []
    for view in poses:
        camera = [true[n] for n in cameras[view]]
        for b in boards:
            for i, (a, c) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
                for z in (f"{b}.top", "0"):
                    hidden = z != "0" and rng.random() < 0.25             # a corner nobody can read: its edge instead
                    row = (view, b, a * 0.4 if hidden else a, c, z)
                    u, v = project(camera, np.array([probe.place(None, (*row, 0, 0))]), (640, 360))[0] + rng.normal(0, 1.5, 2)
                    if 0 <= u < 1280 and 0 <= v < 720 and (z != "0" or rng.random() < 0.5):
                        readings.append((view, b, "?" if hidden else a, c, z, u, v))
        for t in tubes:
            for part in rng.uniform(0.1, 0.9, 3):
                u, v = project(camera, np.array([probe.place(None, (view, t, part, 0, 0))]), (640, 360))[0] + rng.normal(0, 1.5, 2)
                if 0 <= u < 1280 and 0 <= v < 720:
                    readings.append((view, t, "?", u, v))
    fixed = {"p.x": 0.0, "p.y": 0.0, "p.turn": 0.0, "p.long": 2.4, **{n: true[n] for n in ("k.x1", "k.x2", "m.x1", "m.x2")}}
    spread = {"yaw": 0.08, "pitch": 0.08, "roll": 0.0, "turn": 0.15, "focal": 0.0, "bend": 0.0}
    start = {n: v + rng.normal(0, 1) * spread.get(n.rsplit(".", 1)[-1], 0.3) for n, v in true.items()}
    start.update({"lens.focal": 800.0, "lens.bend": 0.0, **{f"cam{v}.roll": 0.0 for v in poses}})
    problem = Problem(size, cameras, readings, fixed, start, pixel=1.5, boards=shape, roll={f"cam{v}.roll": 0.4 for v in poses}, tubes=tubes)
    state, errors, miss, _ = problem.fit()
    far = {n: abs(state[problem.index[n]] - true[n]) for n in problem.names if n.split(".")[0] in {**boards, **tubes}}
    worst = max(far, key=far.get)
    print(f"selftest, turned boards and tubes: {len(readings)} readings, {len(problem.names)} unknowns; worst {worst} off by {far[worst]:.3f}; "
          f"bend {state[problem.index['lens.bend']]:.3f} (true -0.060); median miss {np.median(miss):.2f} px")
    good = far[worst] < 0.06 and abs(state[problem.index["lens.bend"]] + 0.06) < 0.02 and np.median(miss) < 3
    print("SELFTEST (boards): PASS" if good else "SELFTEST (boards): FAIL")
    return good


def selftest_carried():
    """Boxes on a floor whose tiles give points, seen from inside by one action camera carried from place to place: the lens
    (focal length and two terms) is fitted with everything else, from a first guess without the two terms."""
    rng = np.random.default_rng(5)
    boxes = {"p": (0.0, 0.0, 0.1, 1.2, 0.5, 1.1), "q": (3.4, 0.6, 1.3, 1.2, 0.5, 0.8), "r": (0.8, 3.9, -0.6, 1.2, 0.5, 0.8), "s": (3.9, 4.2, 0.2, 0.6, 0.6, 0.9)}
    names = ("x", "y", "turn", "long", "wide", "top")
    true = {f"{b}.{n}": v for b, values in boxes.items() for n, v in zip(names, values)}
    poses = {"h1": (-1.6, 1.8, 1.6, 1.5, 0.35, 0.05), "h2": (2.0, -1.9, 1.7, 0.05, 0.30, -0.10), "h3": (5.6, 2.4, 1.5, -1.7, 0.25, 0.12),
             "h4": (2.2, 6.2, 1.8, 3.1, 0.40, 0.02), "h5": (1.9, 2.1, 2.1, 0.9, 0.55, -0.05)}
    cameras, lens = {}, ("lens.focal", "lens.k1", "lens.k2")
    for view, pose in poses.items():
        true.update({f"cam{view}.{n}": v for n, v in zip(("x", "y", "z", "yaw", "pitch", "roll"), pose)})
        cameras[view] = (*(f"cam{view}.{n}" for n in ("x", "y", "z", "yaw", "pitch", "roll")), *lens)
    true.update({"lens.focal": 900.0, "lens.k1": 0.05, "lens.k2": -0.01})
    size, shape = {v: (1920, 1080) for v in poses}, {b: tuple(f"{b}.{n}" for n in names[:5]) for b in boxes}
    true.update({"w.x": 2.0, "w.y": 2.4, "w.z": 0.9, "w.turn": 0.8, "w.radius": 0.8})      # a tyre standing between the boxes
    rings = {"w": ("w.x", "w.y", "w.z", "w.turn", "w.radius")}
    fixed = {f"t{k}": float(k) for k in range(-1, 6)}            # the lines between the floor's tiles, one metre apart
    fixed["tm1"] = fixed.pop("t-1")
    probe = Problem(size, cameras, [], {}, {n: 0.0 for n in true}, boards=shape, rings=rings)
    probe.fixed.update({**true, **fixed})
    readings = []
    for view in poses:
        camera = [true[n] for n in cameras[view]]
        rows = [(view, b, a, c, z) for b in boxes for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1)) for z in (f"{b}.top", "0")]
        rows += [(view, i, j, "0") for i in fixed for j in fixed if rng.random() < 0.3]
        rows += [(view, "w", t) for t in np.arange(10) / 10 if view in ("h1", "h2", "h3")]
        for row in rows:
            point = np.array([probe.place(None, (*row, 0, 0))])
            u, v = project(camera, point, (960, 540))[0] + rng.normal(0, 2.0, 2)
            if 0 <= u < 1920 and 0 <= v < 1080:
                readings.append((*row[:2], "?", u, v) if len(row) == 3 else (*row, u, v))
    spread = {"yaw": 0.08, "pitch": 0.08, "roll": 0.0, "turn": 0.15, "focal": 0.0, "k1": 0.0, "k2": 0.0}
    start = {n: v + rng.normal(0, 1) * spread.get(n.rsplit(".", 1)[-1], 0.3) for n, v in true.items()}
    start.update({"lens.focal": 1000.0, "lens.k1": 0.0, "lens.k2": 0.0, **{f"cam{v}.roll": 0.0 for v in poses}})
    problem = Problem(size, cameras, readings, fixed, start, pixel=2.0, boards=shape, roll={f"cam{v}.roll": 0.3 for v in poses}, rings=rings, last=True)
    state, errors, miss, _ = problem.fit()
    far = {n: abs(state[problem.index[n]] - true[n]) for n in problem.names if n.split(".")[0] in boxes or n in ("w.x", "w.y", "w.z", "w.radius")}
    worst = max(far, key=far.get)
    out = np.array([[np.sin(t), np.cos(t), 0.0] for t in (0.3, 0.6, 0.9)])
    edge = [project([0.0] * 6 + [values[n] for n in lens], out, (0, 0))[:, 0] for values in (true, {n: problem.value(state, n) for n in lens})]
    bent = float(np.abs(edge[0] - edge[1]).max())
    print(f"selftest, a fisheye carried about: {len(readings)} readings, {len(problem.names)} unknowns; worst {worst} off by {far[worst]:.3f}; "
          f"the lens off by {bent:.1f} px at most out to 0.9 rad; median miss {np.median(miss):.2f} px")
    held = {n: problem.value(state, n) for n in [*problem.fixed, *problem.names] if n != "0" and not n.endswith(".along")}
    held["q.x"] += 0.10                                      # a box set 10 cm beside its place: does the test of whole things find it?
    told = SimpleNamespace(READINGS=readings, SIZE=size, CAMERAS=cameras, FIXED={**fixed, **{n: held[n] for n in lens}}, PIXEL=2.0)
    shift = whole_parts(told, "h5", held, start, {"boards": shape, "rings": rings})
    print("things as a whole, one of them set 10 cm off: " + ", ".join(f"{n} {a} +- {b} cm" for n, (a, b) in shift.items()))
    good = far[worst] < 0.05 and bent < 6 and np.median(miss) < 3.5 and abs(shift["q"][0] - 10) < 4 and all(a < 5 for n, (a, b) in shift.items() if n != "q")
    print("SELFTEST (carried): PASS" if good else "SELFTEST (carried): FAIL")
    return good


def selftest_fisheye():
    """Boards, posts and two tubes in a hall seen through a fisheye by four hand-held cameras whose lens is not known: focal
    length and k1 are found with the rest, k2 and the first two sides are given, some readings are wrong by 40 pixels."""
    rng = np.random.default_rng(5)
    boards = {"p": (0.0, 0.0, 0.0, 1.22, 0.5, 1.0), "q": (4.6, 1.2, 0.3, 3.0, 0.5, 0.55), "r": (7.8, 0.4, -0.05, 1.8, 1.2, 1.3), "s": (3.0, -3.2, 1.5, 1.6, 1.7, 1.57),
              "t": (6.8, -4.6, 0.1, 1.2, 1.25, 0.9), "u": (-1.8, 3.4, 0.0, 1.22, 0.5, 0.85)}
    names = ("x", "y", "turn", "long", "wide")
    true = {f"{b}.{n}": v for b, values in boards.items() for n, v in zip((*names, "top"), values)}
    pipes = {"k": (0.5, -2.0, 1.9, 2.9, -2.1, 1.9), "m": (6.0, -1.5, 1.1, 8.5, -1.4, 1.1)}
    true.update({f"{t}.{n}": v for t, values in pipes.items() for n, v in zip(("x1", "y1", "z1", "x2", "y2", "z2"), values)})
    poses = {"g1": (-1.0, -6.5, 4.5, 0.45, 0.42, 0.10), "g2": (-2.2, -6.0, 4.7, 0.75, 0.40, -0.12), "f1": (3.2, 5.2, 1.8, 2.75, 0.10, 0.02), "h1": (9.2, -6.6, 5.1, -0.70, 0.85, 0.25)}
    cameras = {}
    for view, pose in poses.items():
        true.update({f"cam_{view}.{n}": v for n, v in zip(("x", "y", "z", "yaw", "pitch", "roll"), pose)})
        cameras[view] = (*(f"cam_{view}.{n}" for n in ("x", "y", "z", "yaw", "pitch", "roll")), "lens.focal", "lens.k1", "lens.k2")
    true.update({"lens.focal": 880.0, "lens.k1": 0.055, "lens.k2": 0.0025})
    size = {v: (1920, 1080) for v in poses}
    shape, tubes = {b: tuple(f"{b}.{n}" for n in names) for b in boards}, {t: tuple(f"{t}.{n}" for n in ("x1", "y1", "z1", "x2", "y2", "z2")) for t in pipes}
    probe = Problem(size, cameras, [], {}, {n: 0.0 for n in true}, boards=shape, tubes=tubes)
    probe.fixed.update(true)
    readings, widest = [], 0.0
    for view in poses:
        camera = [true[n] for n in cameras[view]]
        rows = [(view, b, a, c, z) for b in boards for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1)) for z in (f"{b}.top", "0") if z != "0" or rng.random() < 0.6]
        rows += [(view, t, e) for t in tubes for e in (0, 1)]
        for row in rows:
            u, v = project(camera, np.array([probe.place(None, (*row, 0, 0))]), (960, 540))[0] + rng.normal(0, 1.5, 2)
            if 0 <= u < 1920 and 0 <= v < 1080:
                wrong = rng.normal(0, 28, 2) if rng.random() < 0.03 else (0.0, 0.0)
                readings.append((*row, u + wrong[0], v + wrong[1]))
                widest = max(widest, float(np.hypot(u - 960, v - 540)) / 880)
    fixed = {"p.x": 0.0, "p.y": 0.0, "p.turn": 0.0, "p.long": 1.22, "p.wide": 0.5, "lens.k2": 0.0025}
    spread = {"yaw": 0.06, "pitch": 0.06, "roll": 0.0, "turn": 0.10, "focal": 0.0, "k1": 0.0}
    start = {n: v + rng.normal(0, 1) * spread.get(n.rsplit(".", 1)[-1], 0.25) for n, v in true.items()}
    start.update({"lens.focal": 960.0, "lens.k1": 0.0, **{f"cam_{v}.roll": 0.0 for v in poses}})
    problem = Problem(size, cameras, readings, fixed, start, pixel=1.5, boards=shape, roll={f"cam_{v}.roll": 0.5 for v in poses}, tubes=tubes, last=True)
    state, errors, miss, _ = problem.fit()
    far = {n: abs(state[problem.index[n]] - true[n]) for n in problem.names if n.split(".")[0] in {**boards, **tubes}}
    worst, focal, k1 = max(far, key=far.get), state[problem.index["lens.focal"]], state[problem.index["lens.k1"]]
    print(f"selftest, fisheye: {len(readings)} readings out to {np.degrees(widest):.0f} degrees from the axis, {len(problem.names)} unknowns; worst {worst} off by {far[worst]:.3f}; "
          f"focal {focal:.0f} (true 880), k1 {k1:.4f} (true 0.0550); median miss {np.median(miss):.2f} px")
    good = far[worst] < 0.08 and abs(focal - 880) < 18 and abs(k1 - 0.055) < 0.015 and np.median(miss) < 3
    print("SELFTEST (fisheye): PASS" if good else "SELFTEST (fisheye): FAIL")
    return good


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--selftest":
        raise SystemExit(0 if all([selftest(), selftest_boards(), selftest_carried(), selftest_fisheye()]) else 1)
    path = Path(sys.argv[1])
    data = load(path)
    more = options(data)
    kept_out = {r[0] for r in getattr(data, "CHECKS", [])}
    cameras = {p: names for p, names in data.CAMERAS.items() if p not in kept_out}
    problem = Problem(data.SIZE, cameras, data.READINGS, data.FIXED, data.START, getattr(data, "PIXEL", 2.0), **more)
    state, errors, miss, cost = problem.fit()
    print(problem.report(state, errors, miss))
    flat, cm = [(r[0], r) for r in problem.readings], problem.centimetres(miss)
    far = sorted(zip(miss, flat), key=lambda t: -t[0])[:8]
    print("farthest readings: " + "; ".join(f"{p} {','.join(map(str, r[1:-2]))} {m:.1f} px" for m, (p, r) in far))
    kinds = {"boards": [i for i, r in enumerate(problem.readings) if len(r) == 7], "tubes": [i for i, r in enumerate(problem.readings) if len(r) == 5 and r[1] not in problem.rings], "rings": [i for i, r in enumerate(problem.readings) if len(r) == 5 and r[1] in problem.rings], "points": [i for i, r in enumerate(problem.readings) if len(r) == 6]}
    print("median miss: " + "; ".join(f"{len(k)} readings on {what} {np.median(miss[k]):.2f} px, {np.median(cm[k]):.2f} cm, nine of ten within {np.quantile(cm[k], 0.9):.1f} cm" for what, k in kinds.items() if k))
    kept = list(problem.names)
    out = {"values": {n: round(float(state[problem.index[n]]), 4) for n in kept},
           "errors": {n: round(float(errors[problem.index[n]]), 4) for n in kept},
           "fixed": {k: v for k, v in problem.fixed.items() if k != "0"},
           "median_miss_px": round(float(np.median(miss)), 2), "median_miss_cm": round(float(np.median(cm)), 2), "readings": len(miss),
           "by_kind": {what: {"readings": len(k), "median_px": round(float(np.median(miss[k])), 2), "median_cm": round(float(np.median(cm[k])), 2), "nine_of_ten_cm": round(float(np.quantile(cm[k], 0.9)), 2)}
                       for what, k in kinds.items() if k}}
    loose = list(getattr(data, "LOOSE", []))
    if loose:                                                # the second pass: everything fitted so far is held
        held = {**problem.fixed, **{n: float(state[problem.index[n]]) for n in problem.names}}
        second = Problem(data.SIZE, {p: data.CAMERAS[p] for p in sorted({r[0] for r in loose})}, loose, held, data.START,
                         getattr(data, "PIXEL", 2.0), **more)
        state2, errors2, miss2, _ = second.fit()
        print(f"placed with the cameras held: {len(loose)} readings, {len(second.names)} names, median miss {np.median(miss2):.1f} px, "
              f"worst {miss2.max():.1f} px")
        print(f"{'name':<26}{'value':>9}{'+-':>7}")
        placed = list(second.names)
        for n in placed:
            print(f"{n:<26}{state2[second.index[n]]:>9.2f}{errors2[second.index[n]]:>7.2f}")
        out["values"].update({n: round(float(state2[second.index[n]]), 4) for n in placed})
        out["errors"].update({n: round(float(errors2[second.index[n]]), 4) for n in placed})
        out["loose_readings"], out["loose_median_miss_px"] = len(loose), round(float(np.median(miss2)), 2)
    if getattr(data, "CHECKS", None):                        # pictures that the fit never saw
        held = {k: v for k, v in {**problem.fixed, **out["values"]}.items() if k != "0"}
        out["checks"] = check(data, held, data.START, more)
        for p, c in out["checks"].items():
            print(f"{p}, not in the fit: {c['readings']} readings, each predicted without itself: median miss {c['median_px']} px "
                  f"({c['median_cm']} cm), worst {c['worst_px']} px ({c['worst_cm']} cm)")
        for p in out["checks"]:
            told = whole_parts(data, p, held, data.START, more)
            print(f"{p}, not in the fit: things foretold as a whole, off by " + ", ".join(f"{n} {a} +- {b} cm" for n, (a, b) in told.items()))
            if problem.last:
                out["checks"][p]["whole_cm"] = told
        shifts = [(a, n, p) for p in problem.pictures for n, (a, b) in whole_parts(data, p, held, data.START, more).items() if b < 5]
        if shifts:
            a = np.array([x[0] for x in shifts])
            print(f"the same in the pictures of the fit: {len(a)} things, off by {np.median(a):.1f} cm (median), nine of ten within {np.percentile(a, 90):.1f} cm; worst: "
                  + ", ".join(f"{n} in {p} {far} cm" for far, n, p in sorted(shifts, reverse=True)[:4]))
            if problem.last:
                out["whole_things"] = {"things": len(a), "median_cm": round(float(np.median(a)), 1), "nine_of_ten_cm": round(float(np.percentile(a, 90)), 1), "worst_cm": round(float(a.max()), 1)}
    path.with_suffix(".fit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.with_suffix('.fit.json').name}")


if __name__ == "__main__":
    main()
