#!/usr/bin/env python3
"""Which parts of a fitted arena are least certain, and which pictures measured them?

    python arena/measure/suggest.py arena/measure/flight2018_readings.py --top 5

Read the fit beside the readings. Report the largest formal error of a length or
coordinate per name prefix. A turn, a fraction along a tube and a focal length
cannot be compared in centimetres. Neither the fit nor the pictures are changed.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from views import Problem, load, offset, options


def problem(data, readings, values):
    """Use the same named dimensions, lenses and pixel errors as the fit."""
    cameras = {r[0]: data.CAMERAS[r[0]] for r in readings}
    return Problem(data.SIZE, cameras, readings, data.FIXED, values, getattr(data, "PIXEL", 2.0), **options(data))


def candidates(data, readings, values):
    """Look for the same named point in another fitting picture. A free
    place on a line or ring need not be the same point in two pictures."""
    seen = {tuple(r[:-2]) for r in readings}
    frames = sorted({r[0] for r in readings})
    if set(frames) & {r[0] for r in getattr(data, "CHECKS", [])}:
        raise ValueError("a check picture was included in the fit")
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
        if distance > 1e-6 and 0 <= u < w and 0 <= v < h:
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


def ranked(pictures, fit):
    """One row per part. A shared dimension keeps its own name and all its views."""
    parts = defaultdict(list)
    for name in pictures:
        part, _, _ = name.rpartition(".")
        parts[part or name].append(name)

    def order(name):
        return -fit["errors"][name], name

    return sorted((min(names, key=order) for names in parts.values()), key=order)


def report(data, fit, top):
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
    parser.add_argument("--top", type=int, default=10, help="parts per fit to show (default: 10)")
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    try:
        fit = json.loads(args.readings.with_suffix(".fit.json").read_text())
        report(load(args.readings), fit, args.top)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(f"{error}. Check the readings and run views.py to refresh their fit.")


if __name__ == "__main__":
    main()
