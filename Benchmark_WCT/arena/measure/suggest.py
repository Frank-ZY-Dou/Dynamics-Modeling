#!/usr/bin/env python3
"""Which parts of a fitted arena are least certain, and which pictures measured them?

    python arena/measure/suggest.py arena/measure/flight2018_readings.py --top 5
    python arena/measure/suggest.py arena/measure/flight2018_readings.py --next --top 5

With --next, look for known points in other fitting frames. Check the pictures
yourself. Use --exclude FRAME LEFT TOP RIGHT BOTTOM for a blocked rectangle.

Read the fit beside the readings. Report the largest formal error of a length or
coordinate per name prefix. A turn, a fraction along a tube and a focal length
cannot be compared in centimetres. Neither the fit nor the pictures are changed.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from views import Problem, load, offset, options


def problem(data, readings, values):
    """Use the same named dimensions, lenses and pixel errors as the fit."""
    cameras = {r[0]: data.CAMERAS[r[0]] for r in readings}
    return Problem(data.SIZE, cameras, readings, data.FIXED, values, getattr(data, "PIXEL", 2.0), **options(data))


def candidates(data, readings, values, exclude=()):
    """Look for the same named point in another fitting picture. A free
    place on a line or ring need not be the same point in two pictures."""
    seen = {tuple(r[:-2]) for r in readings}
    frames = sorted({r[0] for r in readings})
    if set(frames) & {r[0] for r in getattr(data, "CHECKS", [])}:
        raise ValueError("a check picture was included in the fit")
    blocked = defaultdict(list)
    for frame, left, top, right, bottom in exclude:
        x0, y0, x1, y1 = map(float, (left, top, right, bottom))
        if frame not in frames or not (x0 < x1 and y0 < y1):
            raise ValueError(f"invalid exclusion for {frame}. Use a fitting picture and left top right bottom")
        blocked[frame].append((x0, y0, x1, y1))
    points = dict.fromkeys(tuple(r[1:-2]) for r in readings if "?" not in r[1:-2])
    missing = [(p, *point, 0, 0) for p in frames for point in points if (p, *point) not in seen]
    if not missing:
        return []
    trial = problem(data, missing, values)
    rows = trial.rows(trial.start)
    pixels, depth = trial.seen(rows)
    proposals = []
    for row, (u, v), distance in zip(trial.readings, pixels, depth):
        w, h = data.SIZE[row[0]]
        if not (distance > 1e-6 and 0 <= u < w and 0 <= v < h):
            continue
        if not any(x0 <= u <= x1 and y0 <= v <= y1 for x0, y0, x1, y1 in blocked[row[0]]):
            proposals.append((*row[:-2], u, v))
    return proposals


def lengths(data, row):
    """Names in metres, by their place in the readings format."""
    if len(row) == 6:                                   # point
        return row[1:4]
    if len(row) == 7:                                   # board, possibly sloping
        x, y, _, length, width = data.BOARDS[row[1]]
        return x, y, length, width, *(z for z in row[4].split("~") if z)
    if row[1] in getattr(data, "RINGS", {}):
        x, y, z, _, radius = data.RINGS[row[1]]
        return x, y, z, radius
    return data.TUBES[row[1]]                           # coordinates of both ends


def measured_in(data, readings):
    pictures = defaultdict(set)
    for row in readings:
        for name in lengths(data, row):
            base, _ = offset(name)
            if base != "0" and base not in data.FIXED:
                pictures[base].add(row[0])
    return pictures


def covariance(fit):
    """Joint covariance in the scaled coordinates of Problem.derivative."""
    rows, gap, along = fit.initial_gaps(fit.start)
    # As in the last stage of views.py, reduce the weight beyond 2.5 errors.
    weight = 1 / np.maximum(fit.errors_of(rows), np.linalg.norm(gap, axis=1) / 2.5)
    roll = np.array([fit.index[n] for n in fit.rolls], int)
    rolls = np.array([fit.roll.get(n, 0.03) for n in fit.rolls])
    jac = fit.derivative(rows, along, weight, roll, rolls)
    _, size, axes = np.linalg.svd(jac, full_matrices=False)
    if len(size) < len(fit.names) or not len(size) or size[-1] <= 1e-5 * size[0]:
        raise ValueError("the joint fit has unconstrained directions. Check its scale, cameras and readings")
    return (axes.T / size ** 2) @ axes


def choose(cov, jac, scale, count):
    """Greedy reduction of the sum of variances in metres squared.
    Each pair of rows of jac is one proposed pixel, divided by its reading error.
    Zero entries of scale keep cameras and angles in the update but out of the sum.
    """
    initial = np.diag(cov) @ (scale ** 2)
    if initial <= 0:
        return
    used = np.zeros(len(jac), bool)
    for _ in range(min(count, len(jac))):
        # The covariance after reading J is C - B.T (I + J B.T)^-1 B, with B = J C.
        # Only a two by two system per candidate. The trace drop is a squared norm.
        cross = (jac.reshape(-1, len(cov)) @ cov).reshape(jac.shape)
        small = np.eye(2) + cross @ jac.transpose(0, 2, 1)
        change = np.linalg.solve(np.linalg.cholesky(small), cross)
        gain = np.square(change * scale).sum(axis=(1, 2))
        gain[used] = 0
        best = int(np.argmax(gain))
        if gain[best] <= 0:
            break
        yield best, gain[best] / initial
        used[best] = True
        cov = cov - change[best].T @ change[best]


def recommend(data, readings, values, proposals, count):
    """Linearize both the fit and the proposed observations at the saved values."""
    if not proposals:
        return
    fitted = problem(data, readings, values)
    trial = problem(data, proposals, values)
    rows = trial.rows(trial.start)
    unit = trial.derivative(rows, np.zeros_like(trial.pixels), 1 / trial.errors_of(rows),
                            np.array([], int), np.array([]))
    # A candidate need only use some of the names of the joint fit.
    jac = np.zeros((len(rows), 2, len(fitted.names)))
    jac[:, :, [fitted.index[n] for n in trial.names]] = unit.reshape(len(rows), 2, -1)
    lengths_in_fit = measured_in(data, readings)
    scale = fitted.scale * [name in lengths_in_fit for name in fitted.names]
    for i, gain in choose(covariance(fitted), jac, scale, count):
        yield trial.readings[i], gain


def show_next(data, values, top, exclude):
    proposed = candidates(data, data.READINGS, values, exclude)
    chosen = list(recommend(data, data.READINGS, values, proposed, top))
    if not chosen:
        print("No further named points to suggest in the fitting pictures.")
        return
    print("Check visibility before reading. Pixels are predictions. Gain is a share of the initial summed variance.")
    print("picture  predicted pixel     gain  landmark")
    for (picture, *point, u, v), gain in chosen:
        print(f"{picture:<9}({u:6.1f}, {v:6.1f})  {gain:7.3%}  {', '.join(map(str, point))}")


def ranked(pictures, fit):
    """One row per part. A shared dimension keeps its own name and all its views."""
    parts = defaultdict(list)
    for name in pictures:
        part, _, _ = name.rpartition(".")
        parts[part or name].append(name)

    def order(name):
        return -fit["errors"][name], name

    return sorted((min(names, key=order) for names in parts.values()), key=order)


def report(data, fit, top, next_points=False, exclude=()):
    loose = getattr(data, "LOOSE", [])
    if len(data.READINGS) != fit["readings"] or len(loose) != fit.get("loose_readings", 0):
        raise ValueError("reading counts differ from the saved fit")
    if {k: v for k, v in data.FIXED.items() if k != "0"} != fit["fixed"]:
        raise ValueError("fixed dimensions differ from the saved fit")
    joint = measured_in(data, data.READINGS)
    later = measured_in(data, loose)
    # The second fit holds all names from the first. Its readings cannot add
    # evidence for a coordinate already measured in the first fit.
    later = {name: frames for name, frames in later.items() if name not in joint}
    if not joint and not later:
        print("No free lengths or coordinates in these readings.")
        return
    for name in [*joint, *later]:
        value, error = fit["values"][name], fit["errors"][name]
        if not math.isfinite(value) or not math.isfinite(error) or error < 0:
            raise ValueError(f"invalid value or formal error for {name}")

    if next_points:
        return show_next(data, fit["values"], top, exclude)

    for title, pictures in (("Joint fit", joint), ("Placed afterwards with the first fit held", later)):
        if not pictures:
            continue
        print(f"{title} (largest formal error per part)")
        print(f"{'name':<26} {'value m':>9} {'error cm':>9} {'places':>7}  pictures")
        for name in ranked(pictures, fit)[:top]:
            frames = sorted(pictures[name])
            places = {tuple(data.CAMERAS[p][:3]) for p in frames}
            print(f"{name:<26} {fit['values'][name]:9.4f} {100 * fit['errors'][name]:9.2f} {len(places):7}  {', '.join(frames)}")


def main():
    parser = argparse.ArgumentParser(description="Show which parts of a fitted arena to check first.")
    parser.add_argument("readings", type=Path, help="the NAME_readings.py used by views.py")
    parser.add_argument("--top", type=int, default=10, help="parts per fit or proposed readings to show (default: 10)")
    parser.add_argument("--next", action="store_true", help="rank new observations of known points in the fitting pictures")
    parser.add_argument("--exclude", nargs=5, action="append", default=[], metavar=("FRAME", "LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="skip points inside this rectangle in pixels before ranking (repeatable)")
    args = parser.parse_args()
    if args.exclude and not args.next:
        parser.error("--exclude requires --next")
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        fit = json.loads(args.readings.with_suffix(".fit.json").read_text())
        report(load(args.readings), fit, args.top, args.next, args.exclude)
    except (OSError, KeyError) as error:
        parser.error(f"{error}. Check the readings and run views.py to refresh their fit.")
    except (ValueError, TypeError, np.linalg.LinAlgError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
