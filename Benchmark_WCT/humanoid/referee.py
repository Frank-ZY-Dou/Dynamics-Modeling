"""What the judge of a chase looks at: touches, the line, falls, and the order in which they count (game.py).

The rules are those of World Chase Tag as far as they carry over to robots (https://www.worldchasetag.com/the-rulebook):
  - a chase lasts 30 s (World Chase Tag has 20 s, for people three times as fast); the chaser wins it with a touch, the evader by not
    being touched.  World Chase Tag asks for a hand; these policies do not reach out, so any contact counts, and whether an arm made it
    is recorded (rulebook 2.1.1, 2.1.2);
  - the line round the arena counts (1.6): a robot whose hips are beyond it is out.  World Chase Tag asks more: no part of an athlete
    may touch the floor beyond it.  These policies place their feet too roughly for that; when it first happened is recorded;
  - a robot that falls has lost the chase (people get up again; the game waits for no robot to do so).
"""
from pathlib import Path

import numpy as np

import svm

ARENA = Path(__file__).resolve().parent.parent / "arena" / "wct_quad.xml"
CHASER, EVADER = "chaser", "evader"
DOWN, FALLEN = 0.45, 25               # metres: hips lower than this are down; control steps of that after which a robot has fallen: half a second
LYING, LIES = 0.5, 250                # of the upright axis of its pelvis: tilted by more than 60 degrees it lies; control steps of that after which a robot has fallen,
                                      # however high.  Not at once: who climbs a board of 0.6 m as it should lies on it for a second and a half, the slowest for almost five
BOUNCE = 5                            # control steps: who is up in between for no longer than this, a tenth of a second, has not got up
ARM = ("shoulder", "elbow", "wrist", "hand")
# Where the chaser starts in version 3 of the 12 m Quad, which does not say it itself: (x, y, heading in degrees); `inside` is on the floor north of
# the Frontline, a test and no rule.
STARTS = {"plate": (0.08, -6.23, 90.0), "inside": (0.30, -2.60, 90.0)}


def touching(world):
    """None, or whether the chaser touches the evader with an arm."""
    model, data = world.model, world.data
    groups = {svm.FIRST_ROBOT_GROUP, svm.FIRST_ROBOT_GROUP + 1}
    arm = None
    for a, b in np.asarray(data.contact.geom).reshape(-1, 2).tolist():
        if a < 0 or b < 0 or {int(model.geom_group[a]), int(model.geom_group[b])} != groups:
            continue
        chaser = a if model.geom_group[a] == svm.FIRST_ROBOT_GROUP else b
        arm = bool(arm) or any(part in model.body(int(model.geom_bodyid[chaser])).name for part in ARM)
    return arm


def touched(world, name, floor_geom):
    """Names of the arena parts that robot `name` touches now."""
    model, data, out = world.model, world.data, set()
    group = svm.FIRST_ROBOT_GROUP + list(world.pilots).index(name)
    for a, b in np.asarray(data.contact.geom[: data.ncon]).reshape(-1, 2).tolist():
        for mine, other in ((a, b), (b, a)):
            if model.geom_group[mine] == group and model.geom_group[other] == svm.TERRAIN_GROUP and other != floor_geom:
                out.add(model.geom(other).name)
    return out


def hips_out(pose, line):
    """Whether the hips of a robot are beyond the line: (east-west, south-north) metres from the middle to its outer edge."""
    return abs(float(pose[0])) > line[0] or abs(float(pose[1])) > line[1]


def over_line(world, name, floor_geom, line):
    """Whether any part of a robot touches the floor beyond the line, as World Chase Tag judges its athletes (rulebook 1.6.4).  It is
    written down and not judged.  The Starter Plate is equipment, not floor."""
    model, data = world.model, world.data
    group = svm.FIRST_ROBOT_GROUP + list(world.pilots).index(name)
    pairs = np.asarray(data.contact.geom[: data.ncon]).reshape(-1, 2)
    for k, (a, b) in enumerate(pairs.tolist()):
        if floor_geom in (a, b) and model.geom_group[b if a == floor_geom else a] == group:
            x, y = data.contact.pos[k][:2]
            if abs(x) > line[0] or abs(y) > line[1]:
                return True
    return False


def is_down(pose):
    """Whether a robot is down now: its hips are low."""
    return float(pose[2]) < DOWN


def spell(kept, step, now):
    """(first, last) step of a state that goes on, or None: breaks of up to BOUNCE steps do not end it."""
    if now:
        return (kept[0] if kept else step), step
    return kept if kept and step - kept[1] <= BOUNCE else None


class Footing:
    """Whether a robot keeps its feet.  It has fallen when its hips have been low for FALLEN control steps, or when it has lain, on a structure too, for
    LIES.  since: the step in which that began, from which the fall counts, wherever it is known to be one or the chase ends with low hips."""

    def __init__(self):
        self.low, self.flat, self.down = None, None, False

    @property
    def fallen(self):
        return any(s and s[1] - s[0] >= most for s, most in ((self.low, FALLEN), (self.flat, LIES)))

    @property
    def since(self):
        return min(s[0] for s, most, counts in ((self.low, FALLEN, self.down), (self.flat, LIES, False)) if s and (counts or s[1] - s[0] >= most))

    def look(self, step, pose):
        self.down = is_down(pose)
        self.low, self.flat = spell(self.low, step, self.down), spell(self.flat, step, float(pose[4]) < LYING)
        return self.fallen


def verdict(tag, out, down):
    """(what ended the chase, the control step from which it counts, None for a tag), or None if nothing did.  tag: whether the chaser, on its
    feet, touched the evader; out: {robot: the step in which it was out}; down: {robot: the step in which it went down}, of those that have
    fallen or are down as the chase ends.  A touch is a tag, and counts when it was made, also if the evader is down: who can still be touched is still
    in the chase.  Else what came first counts; if that is the same step for both, the chaser has lost the chase, for it was the one that had
    something to do."""
    if tag:
        return "tag", None
    events = [(step, name != CHASER, f"{name} {what}") for what, those in (("fell", down), ("out", out)) for name, step in those.items()]
    return (min(events)[2], min(events)[0]) if events else None
