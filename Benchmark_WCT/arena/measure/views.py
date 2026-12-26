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

A tube is six names, its two ends (x1, y1, z1, x2, y2, z2).  A reading on a tube is (picture, tube, t, u, v): t goes from
0 at the first end to 1 at the second, and "?" says that the pixel lies on the tube at a place that is not known.  Two
pictures from different sides then place a tube whose ends nobody sees; two of its six names may be FIXED, since a line
does not say where it ends.
All names are fitted together by least squares on the pixels, with points far off the fit counted for less.

READINGS.py defines:
    SIZE     {picture: (width, height)}
    CAMERAS  {picture: (x, y, z, yaw, pitch, roll, focal) as names}; an eighth name is the lens's bend: a point at the
             angle r from the picture's middle (as a tangent) is seen at r (1 + bend r^2)
    READINGS [(picture, xname, yname, zname, u, v), ...]         # the name "0" is the number 0
    BOARDS   {board: (x, y, turn, long, wide) as names}  (optional)
    TUBES    {tube: (x1, y1, z1, x2, y2, z2) as names}  (optional)
    FIXED    {name: value}
    START    {name: first guess}                                  # metres, radians; focal in pixels
    PIXEL    standard error of a reading in pixels (optional, 2.0)
    ROLL     {name of a roll: how far from level that camera may be held, radians}  (optional; 0.03 where not given)
    LOOSE    [readings]  (optional) points placed after the fit, with the cameras and everything else held: what is read
             less surely, or in one picture only, is put where the cameras see it and does not move them
    CHECKS   [readings]  (optional) of pictures that the fit does not see.  With the arena held, the camera of such a
             picture is found from its other readings and each reading is predicted without itself

Only numpy.  Angles: yaw is the direction the camera looks in, clockwise from +y seen from above; pitch is downward.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def project(camera, points, centre):
    """Pixels (N, 2) of points (N, 3) for a camera (x, y, z, yaw, pitch down, roll, focal[, bend])."""
    x, y, z, yaw, pitch, roll, focal = camera[:7]
    ahead = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    up = np.cross(right, ahead)
    right, up = np.cos(roll) * right + np.sin(roll) * up, -np.sin(roll) * right + np.cos(roll) * up
    d = points - np.array([x, y, z])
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
    def __init__(self, size, cameras, readings, fixed, start, pixel=2.0, boards=None, roll=None, tubes=None):
        self.size, self.cameras, self.fixed, self.pixel = size, cameras, dict(fixed), pixel
        self.boards, self.tubes, self.roll = dict(boards or {}), dict(tubes or {}), dict(roll or {})
        self.fixed["0"] = 0.0
        # "?" on a board's edge or on a tube is a number of its own: where along it the pixel lies
        start, readings = dict(start), [tuple(r) for r in readings]
        for i, r in enumerate(readings):
            for k in (2, 3):
                if len(r) == 7 and r[k] == "?":
                    name = f"edge{i}.{'ab'[k - 2]}.along"
                    start.setdefault(name, 0.0)
                    readings[i] = r = r[:k] + (name,) + r[k + 1:]
            if len(r) == 5 and r[2] == "?":
                name = f"tube{i}.t.along"
                start.setdefault(name, 0.5)
                readings[i] = (*r[:2], name, *r[3:])
        self.readings = readings
        used = [n for names in cameras.values() for n in names]
        for r in readings:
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
        self.pictures = sorted({r[0] for r in readings})
        self.by_picture = {p: [r for r in readings if r[0] == p] for p in self.pictures}
        self.pixels = np.array([r[-2:] for p in self.pictures for r in self.by_picture[p]], dtype=float)
        # which readings a name moves: only those are computed again for its derivative
        self.moved = {n: {} for n in self.names}
        for p in self.pictures:
            for i, r in enumerate(self.by_picture[p]):
                on = [*self.cameras[p], *self.names_of(r)]
                for n in {offset(n)[0] for n in on}:
                    if n in self.moved:
                        self.moved[n].setdefault(p, []).append(i)
        at = np.cumsum([0] + [len(self.by_picture[p]) for p in self.pictures])
        self.first = {p: int(k) for p, k in zip(self.pictures, at)}

    def names_of(self, r):
        """The names a reading depends on, the camera's apart."""
        if len(r) == 6:
            return list(r[1:4])
        shape, rest = (self.tubes, r[2:3]) if len(r) == 5 else (self.boards, r[2:5])
        return [*shape[r[1]], *(n for n in rest if isinstance(n, str))]

    def step_of(self, name):
        kind = name.rsplit(".", 1)[-1]
        return {"yaw": 0.05, "pitch": 0.05, "roll": 0.01, "focal": 50.0, "bend": 0.02, "turn": 0.05}.get(kind, 0.2)

    def value(self, state, name):
        base, shift = self.parts.get(name) or offset(name)
        return (self.fixed[base] if base in self.fixed else state[self.index[base]]) + shift

    def place(self, state, reading):
        """The point (x, y, z) a reading is of."""
        if len(reading) == 6:
            return [self.value(state, n) for n in reading[1:4]]
        if len(reading) == 5:
            ends = [self.value(state, n) for n in self.tubes[reading[1]]]
            t = self.value(state, reading[2]) if isinstance(reading[2], str) else float(reading[2])
            return [a + t * (b - a) for a, b in zip(ends[:3], ends[3:])]
        x, y, turn, long, wide = (self.value(state, n) for n in self.boards[reading[1]])
        a, b = (self.value(state, n) if isinstance(n, str) else float(n) for n in reading[2:4])
        a, b, c, d = a * long / 2, b * wide / 2, np.cos(turn), np.sin(turn)
        return [x + a * c - b * d, y + a * d + b * c, self.value(state, reading[4])]

    def predicted(self, state):
        out = []
        for p in self.pictures:
            camera = [self.value(state, n) for n in self.cameras[p]]
            points = np.array([self.place(state, r) for r in self.by_picture[p]])
            out.append(project(camera, points, (self.size[p][0] / 2, self.size[p][1] / 2)))
        return np.concatenate(out)

    def derivative(self, state, base, weight):
        """The residual's change with every name, over a step of 1e-5 of its scale."""
        out = np.zeros((len(base), len(state)))
        rolls = [n for n in self.names if n.endswith(".roll")]
        for k, n in enumerate(self.names):
            near = state.copy()
            near[k] += 1e-5 * self.scale[k]
            for p, which in self.moved[n].items():
                camera = [self.value(near, c) for c in self.cameras[p]]
                points = np.array([self.place(near, self.by_picture[p][i]) for i in which])
                seen = project(camera, points, (self.size[p][0] / 2, self.size[p][1] / 2))
                rows = self.first[p] + np.array(which)
                gap = (seen - self.pixels[rows]) * weight[rows][:, None] / self.pixel
                out[2 * rows, k] = (gap[:, 0] - base[2 * rows]) / 1e-5
                out[2 * rows + 1, k] = (gap[:, 1] - base[2 * rows + 1]) / 1e-5
            if n in rolls:
                j = 2 * len(self.pixels) + rolls.index(n)
                out[j, k] = (near[k] / self.roll.get(n, 0.03) - base[j]) / 1e-5
        return out

    def residual(self, state, weight):
        gap = (self.predicted(state) - self.pixels) * weight[:, None] / self.pixel
        roll = [state[self.index[n]] / self.roll.get(n, 0.03) for n in self.names if n.endswith(".roll")]      # cameras are held level
        return np.concatenate([gap.ravel(), roll])

    def fit(self, state=None, steps=300):
        state = self.start.copy() if state is None else state.copy()
        weight = np.ones(len(self.pixels))
        damp = 1e-2
        cost = float(self.residual(state, weight) @ self.residual(state, weight))
        normal = None
        for step in range(steps):
            base = self.residual(state, weight)
            jac = self.derivative(state, base, weight)
            normal = jac.T @ jac
            try:
                move = np.linalg.solve(normal + damp * np.diag(np.diag(normal) + 1e-9), -jac.T @ base)
            except np.linalg.LinAlgError:
                damp *= 10
                continue
            new = state + move * self.scale
            got = float(self.residual(new, weight) @ self.residual(new, weight))
            if np.isfinite(got) and got < cost:
                done = cost - got < 1e-10 * cost
                state, cost, damp = new, got, max(damp / 5, 1e-10)
                if done and step > 130:
                    break
            else:
                damp *= 4
                if damp > 1e12:
                    break
            if step in (60, 100, 130):                    # points far from the fit count for less
                off = np.linalg.norm(self.predicted(state) - self.pixels, axis=1) / self.pixel
                weight = np.where(off > 2.5, 2.5 / off, 1.0)
                cost = float(self.residual(state, weight) @ self.residual(state, weight))
        miss = np.linalg.norm(self.predicted(state) - self.pixels, axis=1)
        try:
            errors = np.sqrt(np.diag(np.linalg.inv(normal + 1e-12 * np.eye(len(normal))))) * self.scale
        except (np.linalg.LinAlgError, TypeError):
            errors = np.full(len(state), np.nan)
        return state, errors, miss, cost

    def report(self, state, errors, miss):
        lines = []
        for p in self.pictures:
            c = [self.value(state, n) for n in self.cameras[p]]
            mine = miss[[i for i, q in enumerate(q for q in self.pictures for _ in self.by_picture[q]) if q == p]]
            lines.append(f"{p}: camera at ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) m, yaw {np.degrees(c[3]):.1f}, down "
                         f"{np.degrees(c[4]):.1f}, roll {np.degrees(c[5]):.2f} degrees, focal {c[6]:.0f} px; "
                         f"{len(mine)} readings, median miss {np.median(mine):.1f} px, worst {mine.max():.1f} px")
        lines.append(f"{'name':<26}{'value':>9}{'+-':>7}")
        for n in self.names:
            if n.rsplit(".", 1)[-1] in ("yaw", "pitch", "roll", "focal", "along") or n.startswith("cam"):
                continue
            lines.append(f"{n:<26}{state[self.index[n]]:>9.2f}{errors[self.index[n]]:>7.2f}")
        return "\n".join(lines)


def load(path):
    spec = importlib.util.spec_from_file_location("readings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
            part = Problem(data.SIZE, camera, rows[:i] + rows[i + 1:], held, {**start, **first}, pixel, **more)
            state, _, _, _ = part.fit()
            pose = [part.value(state, n) for n in camera[p]]
            point = np.array(part.place(state, row))
            seen = project(pose, point[None], (data.SIZE[p][0] / 2, data.SIZE[p][1] / 2))[0]
            miss = float(np.linalg.norm(seen - np.array(row[-2:])))
            misses.append((miss, 100 * miss / abs(pose[6]) * float(np.linalg.norm(point - np.array(pose[:3])))))
        px, cm = np.array(misses).T
        out[p] = {"readings": len(rows), "median_px": round(float(np.median(px)), 1), "worst_px": round(float(px.max()), 1),
                  "median_cm": round(float(np.median(cm)), 1), "worst_cm": round(float(cm.max()), 1)}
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


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--selftest":
        raise SystemExit(0 if all([selftest(), selftest_boards()]) else 1)
    path = Path(sys.argv[1])
    data = load(path)
    more = {"boards": getattr(data, "BOARDS", None), "roll": getattr(data, "ROLL", None), "tubes": getattr(data, "TUBES", None)}
    kept_out = {r[0] for r in getattr(data, "CHECKS", [])}
    cameras = {p: names for p, names in data.CAMERAS.items() if p not in kept_out}
    problem = Problem(data.SIZE, cameras, data.READINGS, data.FIXED, data.START, getattr(data, "PIXEL", 2.0), **more)
    state, errors, miss, cost = problem.fit()
    print(problem.report(state, errors, miss))
    flat = [(p, r) for p in problem.pictures for r in problem.by_picture[p]]
    far = sorted(zip(miss, flat), key=lambda t: -t[0])[:8]
    print("farthest readings: " + "; ".join(f"{p} {','.join(map(str, r[1:-2]))} {m:.1f} px" for m, (p, r) in far))
    kept = [n for n in problem.names if not n.endswith(".along")]
    out = {"values": {n: round(float(state[problem.index[n]]), 4) for n in kept},
           "errors": {n: round(float(errors[problem.index[n]]), 4) for n in kept},
           "fixed": {k: v for k, v in problem.fixed.items() if k != "0"},
           "median_miss_px": round(float(np.median(miss)), 2), "readings": len(miss)}
    loose = list(getattr(data, "LOOSE", []))
    if loose:                                                # the second pass: everything fitted so far is held
        held = {**problem.fixed, **{n: float(state[problem.index[n]]) for n in problem.names}}
        second = Problem(data.SIZE, {p: data.CAMERAS[p] for p in sorted({r[0] for r in loose})}, loose, held, data.START,
                         getattr(data, "PIXEL", 2.0), **more)
        state2, errors2, miss2, _ = second.fit()
        print(f"placed with the cameras held: {len(loose)} readings, {len(second.names)} names, median miss {np.median(miss2):.1f} px, "
              f"worst {miss2.max():.1f} px")
        print(f"{'name':<26}{'value':>9}{'+-':>7}")
        placed = [n for n in second.names if not n.endswith(".along")]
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
    path.with_suffix(".fit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.with_suffix('.fit.json').name}")


if __name__ == "__main__":
    main()
