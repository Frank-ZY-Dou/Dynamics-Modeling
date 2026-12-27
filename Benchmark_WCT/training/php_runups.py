#!/usr/bin/env python3
"""Run-ups to platforms as the driver of a chase leaves them, made with PHP's motion matching.

    cd WORK && PHP_MOTION_DATABASE_DIR=... <php python> training/php_runups.py --out DATA/runups [--low-decks] [--jobs 16]

In SVM's clips the robot runs up from far away and square to the box.  In a chase it turns on the spot in front of a
platform, stands, sets off a little wrong and has 0.8 to 3 m.  Every motion here is: stand, most often a turn on the
spot, a walk or run of that length up to 12 degrees off or shifted to one side, the crossing, then a stop or a turn.

    nearstepw, nearstepr   over a step of 0.35 m, walking and running
    near58w, near58r       onto a platform of 0.58 m and down again, walking and running
    near76r                onto a platform of 0.76 m and down again, running
    neardash               a vault

--low-decks makes twice as many of the first group and 2.4 times as many of the second.  Runs like php_moves.py, with
the Python of PHP's motion-matching environment; make_clips.py turns the motions into clips.
"""
import sys

import php_moves as moves
from php_moves import RUN, RUNNING, WALK, WALKING, leg, skill, stand, turn


def approach(rng, run, near=0.8, far=3.0):
    speed, command = (RUNNING, RUN) if run else (WALKING, WALK)
    seconds = float(rng.uniform(near, far)) / speed
    off, aside = float(rng.uniform(-12.0, 12.0)), float(rng.uniform(-10.0, 10.0))
    bends = [(seconds, off)] if rng.random() < 0.5 else [(seconds / 2, aside), (seconds / 2, -aside)]     # off square, or beside the lane
    first = [turn(rng, (30.0, 60.0, 90.0, 135.0, 180.0)), stand(float(rng.uniform(0.4, 1.0)))] if rng.random() < 0.8 else []
    return [stand(1.0), *first, *[leg(speed, command, t, angle) for t, angle in bends]]


def ending(rng):
    walk = leg(WALKING, WALK, float(rng.uniform(0.3, 1.0)))
    return [walk, stand(2.0)] if rng.random() < 0.5 else [walk, turn(rng), stand(1.5)]


def climb(up, down, run, top):
    def make(rng):
        command, seconds = RUN if run else WALK, float(rng.uniform(*top))
        on = [leg(0.5 if run else WALKING, command, seconds)] if seconds > 0.1 else []
        return approach(rng, run) + [skill(up, command), *on, skill(down, command)] + ending(rng)
    return make


def step(name, run):
    return lambda rng: approach(rng, run) + [skill(name, RUN if run else WALK)] + ending(rng)


def vault(name):
    return lambda rng: approach(rng, True) + [skill(name, RUN), leg(RUNNING, RUN, 0.5), stand(2.0)]


def groups(low_decks):
    return {"nearstepw": (step("step", False), 120 if low_decks else 60),
            "nearstepr": (step("step_high_speed", True), 240 if low_decks else 100),
            "near58w": (climb("climb_58_up", "climb_58_down", False, (0.0, 0.8)), 140),
            "near58r": (climb("climb_58_up", "climb_58_down", True, (0.0, 0.8)), 140),
            "near76r": (climb("climb_76_high_speed_up", "climb_76_high_speed_down", True, (0.8, 1.2)), 60),
            "neardash": (vault("dash_vault"), 60)}


if __name__ == "__main__":
    moves.GROUPS = groups("--low-decks" in sys.argv)
    sys.argv = [a for a in sys.argv if a != "--low-decks"]
    sys.exit(moves.main())
