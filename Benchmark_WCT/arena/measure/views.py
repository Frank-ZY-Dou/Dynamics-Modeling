#!/usr/bin/env python3
"""Measure an arena from pixels read by hand in several pictures of it, when no drawing exists.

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
All names are fitted together by least squares on the pixels, with points far off the fit counted for less.

READINGS.py defines:
    SIZE     {picture: (width, height)}
    CAMERAS  {picture: (x, y, z, yaw, pitch, roll, focal) as names}
    READINGS [(picture, xname, yname, zname, u, v), ...]         # the name "0" is the number 0
    FIXED    {name: value}
    START    {name: first guess}                                  # metres, radians; focal in pixels
    PIXEL    standard error of a reading in pixels (optional, 2.0)
    LOOSE    [readings]  (optional) points placed after the fit, with the cameras and everything else held: what is read
             less surely, or in one picture only, is put where the cameras see it and does not move them

Only numpy.  Angles: yaw is the direction the camera looks in, clockwise from +y seen from above; pitch is downward.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


def project(camera, points, centre):
    """Pixels (N, 2) of points (N, 3) for a camera (x, y, z, yaw, pitch down, roll, focal)."""
    x, y, z, yaw, pitch, roll, focal = camera
    ahead = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), -np.sin(pitch)])
    right = np.array([np.cos(yaw), -np.sin(yaw), 0.0])
    up = np.cross(right, ahead)
    right, up = np.cos(roll) * right + np.sin(roll) * up, -np.sin(roll) * right + np.cos(roll) * up
    d = points - np.array([x, y, z])
    depth = np.maximum(d @ ahead, 1e-6)
    return np.stack([centre[0] + focal * (d @ right) / depth, centre[1] - focal * (d @ up) / depth], axis=1)


def offset(name):
    """("lt.w", 0.03) for "lt.w+0.03"; (name, 0.0) for a plain name."""
    for sign in "+-":
        base, mark, rest = name.rpartition(sign)
        if mark and base and rest.replace(".", "", 1).isdigit():
            return base, float(sign + rest)
    return name, 0.0


class Problem:
    def __init__(self, size, cameras, readings, fixed, start, pixel=2.0):
        self.size, self.cameras, self.readings, self.fixed, self.pixel = size, cameras, readings, dict(fixed), pixel
        self.fixed["0"] = 0.0
        used = [n for names in cameras.values() for n in names] + [n for r in readings for n in r[1:4]]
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
        self.pixels = np.array([r[4:6] for p in self.pictures for r in self.by_picture[p]], dtype=float)

    def step_of(self, name):
        kind = name.rsplit(".", 1)[-1]
        return {"yaw": 0.05, "pitch": 0.05, "roll": 0.01, "focal": 50.0}.get(kind, 0.2)

    def value(self, state, name):
        base, shift = self.parts.get(name) or offset(name)
        return (self.fixed[base] if base in self.fixed else state[self.index[base]]) + shift

    def predicted(self, state):
        out = []
        for p in self.pictures:
            camera = [self.value(state, n) for n in self.cameras[p]]
            points = np.array([[self.value(state, n) for n in r[1:4]] for r in self.by_picture[p]])
            out.append(project(camera, points, (self.size[p][0] / 2, self.size[p][1] / 2)))
        return np.concatenate(out)

    def residual(self, state, weight):
        gap = (self.predicted(state) - self.pixels) * weight[:, None] / self.pixel
        roll = [state[self.index[n]] / 0.03 for n in self.names if n.endswith(".roll")]      # cameras are held level
        return np.concatenate([gap.ravel(), roll])

    def fit(self, state=None, steps=300):
        state = self.start.copy() if state is None else state.copy()
        weight = np.ones(len(self.pixels))
        damp = 1e-2
        cost = float(self.residual(state, weight) @ self.residual(state, weight))
        normal = None
        for step in range(steps):
            base = self.residual(state, weight)
            jac = np.stack([(self.residual(state + 1e-5 * self.scale * e, weight) - base) / 1e-5 for e in np.eye(len(state))], axis=1)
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
            if n.rsplit(".", 1)[-1] in ("yaw", "pitch", "roll", "focal") or n.startswith("cam"):
                continue
            lines.append(f"{n:<26}{state[self.index[n]]:>9.2f}{errors[self.index[n]]:>7.2f}")
        return "\n".join(lines)


def load(path):
    spec = importlib.util.spec_from_file_location("readings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--selftest":
        raise SystemExit(0 if selftest() else 1)
    path = Path(sys.argv[1])
    data = load(path)
    problem = Problem(data.SIZE, data.CAMERAS, data.READINGS, data.FIXED, data.START, getattr(data, "PIXEL", 2.0))
    state, errors, miss, cost = problem.fit()
    print(problem.report(state, errors, miss))
    flat = [(p, r) for p in problem.pictures for r in problem.by_picture[p]]
    far = sorted(zip(miss, flat), key=lambda t: -t[0])[:8]
    print("farthest readings: " + "; ".join(f"{p} {r[1]},{r[2]},{r[3]} {m:.1f} px" for m, (p, r) in far))
    out = {"values": {n: round(float(state[problem.index[n]]), 4) for n in problem.names},
           "errors": {n: round(float(errors[problem.index[n]]), 4) for n in problem.names},
           "fixed": {k: v for k, v in problem.fixed.items() if k != "0"},
           "median_miss_px": round(float(np.median(miss)), 2), "readings": len(miss)}
    loose = list(getattr(data, "LOOSE", []))
    if loose:                                                # the second pass: everything fitted so far is held
        held = {**problem.fixed, **{n: float(state[problem.index[n]]) for n in problem.names}}
        second = Problem(data.SIZE, {p: data.CAMERAS[p] for p in sorted({r[0] for r in loose})}, loose, held, data.START,
                         getattr(data, "PIXEL", 2.0))
        state2, errors2, miss2, _ = second.fit()
        print(f"placed with the cameras held: {len(loose)} readings, {len(second.names)} names, median miss {np.median(miss2):.1f} px, "
              f"worst {miss2.max():.1f} px")
        print(f"{'name':<26}{'value':>9}{'+-':>7}")
        for n in second.names:
            print(f"{n:<26}{state2[second.index[n]]:>9.2f}{errors2[second.index[n]]:>7.2f}")
        out["values"].update({n: round(float(state2[second.index[n]]), 4) for n in second.names})
        out["errors"].update({n: round(float(errors2[second.index[n]]), 4) for n in second.names})
        out["loose_readings"], out["loose_median_miss_px"] = len(loose), round(float(np.median(miss2)), 2)
    path.with_suffix(".fit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.with_suffix('.fit.json').name}")


if __name__ == "__main__":
    main()
