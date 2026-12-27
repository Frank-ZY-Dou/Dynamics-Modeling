#!/usr/bin/env python3
"""Hide fitting pixels, restore an equal number three ways and score on CHECKS.

    python arena/measure/evaluate_suggestions.py arena/measure/flight2018_readings.py --seeds 5

Only the identity of a hidden reading is given to the selectors. This simulates
a list of points known to be visible. It does not test visibility detection.
The published fit is never loaded. Output is one JSON object per split and reading budget.
"""
import argparse
import json
import random
from collections import Counter, defaultdict

import suggest
import views


def split(data, rng, hide):
    """Keep two camera positions per withheld landmark so its depth remains constrained."""
    readings = data.READINGS
    keys = [tuple(r[:-2]) for r in readings]
    frames = Counter(k[0] for k in keys)
    places = defaultdict(Counter)
    for key in keys:
        places[key[1:]][tuple(data.CAMERAS[key[0]][:3])] += 1
    copies = Counter(keys)
    hidden = set()
    for i in rng.sample(range(len(keys)), len(keys)):
        key = keys[i]
        position = tuple(data.CAMERAS[key[0]][:3])
        left = places[key[1:]]
        if "?" in key or copies[key] != 1 or frames[key[0]] <= 10:
            continue
        if len(left) - (left[position] == 1) < 2:
            continue
        hidden.add(key)
        frames[key[0]] -= 1
        left[position] -= 1
        if not left[position]:
            del left[position]
        if len(hidden) == hide:
            break
    if len(hidden) < hide:
        raise ValueError(f"can hide only {len(hidden)} readings with this split")
    return [r for k, r in zip(keys, readings) if k not in hidden], hidden


def uniform(pool, rng, count):
    """Spread readings across frames and landmarks, breaking ties at random."""
    left = rng.sample(pool, len(pool))
    frames, points = Counter(), Counter()
    for _ in range(count):
        key = min(left, key=lambda k: frames[k[0]] + points[k[1:]])
        left.remove(key)
        frames[key[0]] += 1
        points[key[1:]] += 1
        yield key


def fitted(data, readings):
    problem = suggest.problem(data, readings, data.START)
    state = problem.fit()[0]
    return dict(zip(problem.names, state))


def errors(data, values):
    more = views.options(data)
    held = {**data.FIXED, **values}
    loose = getattr(data, "LOOSE", [])
    if loose:
        cameras = {r[0]: data.CAMERAS[r[0]] for r in loose}
        second = views.Problem(data.SIZE, cameras, loose, held, data.START, getattr(data, "PIXEL", 2.0), **more)
        held.update(zip(second.names, second.fit()[0]))
    return views.check(data, held, data.START, more)


def evaluate(data, seed, hide, budgets):
    count = max(budgets)
    rng = random.Random(seed)
    readings, hidden = split(data, rng, hide)
    values = fitted(data, readings)
    available = [r for r in suggest.candidates(data, readings, values) if r[:-2] in hidden]
    pool = [r[:-2] for r in available]
    if len(pool) < count:
        raise ValueError(f"only {len(pool)} hidden points project inside their frames")
    choices = {"random": rng.sample(pool, count), "uniform": list(uniform(pool, rng, count)),
               "suggested": [r[:-2] for r, _ in suggest.recommend(data, readings, values, available, count)]}
    for method, selected in choices.items():
        if len(set(selected)) != count:
            raise ValueError(f"{method} did not select {count} distinct readings")
    # Freeze each ordering before revealing any hidden pixels or scoring the fit.
    initial = errors(data, values)
    for budget in sorted(set(budgets)):
        scores = {"initial": initial}
        for method, selected in choices.items():
            still_hidden = hidden.difference(selected[:budget])
            restored = [r for r in data.READINGS if tuple(r[:-2]) not in still_hidden]
            scores[method] = errors(data, fitted(data, restored))
        yield dict(seed=seed, hidden=len(hidden), available=len(pool), added=budget, errors=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readings")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--from-seed", type=int, default=0)
    parser.add_argument("--hide", type=int, default=64)
    parser.add_argument("--add", type=int, nargs="+", default=[10], metavar="N",
                        help="score prefixes of each selection, e.g. --add 1 5 10")
    args = parser.parse_args()
    data = views.load(args.readings)
    if not getattr(data, "CHECKS", None):
        parser.error("this comparison needs independent check pictures")
    if args.seeds < 1 or not all(0 < n < args.hide for n in args.add):
        parser.error("use at least one split and 0 < add < hide")
    for seed in range(args.from_seed, args.from_seed + args.seeds):
        try:
            for result in evaluate(data, seed, args.hide, args.add):
                print(json.dumps(result), flush=True)
        except ValueError as error:
            parser.error(f"seed {seed}: {error}")


if __name__ == "__main__":
    main()
