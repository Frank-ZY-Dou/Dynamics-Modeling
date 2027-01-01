#!/usr/bin/env python3
"""Arenas with ground that goes up and down, as many as there are numbers: stairs, ramps, decks to climb onto, tunnels to run through.

    python arena/generate.py 1 2 3            writes arena/generated/map_001.xml, ...
    python arena/generate.py --count 24       the first 24 that pass every check, from --first on, and says why others did not
    python arena/generate.py --check          whether the files in arena/generated are what this writes (Python with numpy alone)

An arena is 12 x 12 m and the same after half a turn, so that no side is better.  Its middle row goes from line to line, a ridge, a wall with gates or both, so that who
wants to the other half must go over it or through it; before and behind it are three pieces each.  The number draws all of it.  A geom whose name begins with `up_` is ground: a robot may run on it, and the floor map knows its height (humanoid/terrain.py); one that begins with
`solid_` is a wall or a roof.  Measures are such that the pieces can be built and that robots can use them (LIMITS, measured with ten controllers):

    stairs       risers of 12 to 15 cm, treads of 30 to 35 cm
    ramps        15 to 20 degrees
    decks        45 to 75 cm high: up by a stair or a ramp, or climbed from the floor on the other sides, and dropped off
    tunnels      1.35 m high inside and 1.3 m wide, for a robot of 1.32 m; gates of the same height

An arena passes if every place on which a robot can stand is reached from the start, on foot, by climbing or by dropping, and if it has stairs, something to climb and something to run through."""
import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "generated"
ROOF, WIDE, THICK = 1.35, 1.30, 0.10        # metres: height and width inside a tunnel; its walls and its roof
COLOURS = {"deck": ".16 .18 .23", "stair": ".95 .75 .15", "ramp": ".12 .60 .58", "climb": ".93 .42 .30", "gate": ".33 .30 .72", "tile1": ".86 .87 .90", "tile2": ".72 .74 .78", "tile3": ".56 .58 .63", "tile4": ".40 .42 .48", "t1": ".78 .83 .90", "t2": ".62 .70 .82", "t3": ".46 .56 .73", "t4": ".32 .43 .63", "t5": ".21 .31 .52", "t6": ".13 .21 .40", "line": ".12 .33 .62", "low": ".90 .36 .26"}


TOWNS, BURROWS, WALLED = 100, 200, 300      # numbers from TOWNS on are towns on a hillside (terraces), from WALLED on with a wall through the middle; those below, and from BURROWS on, have a middle row and six pieces
LOW, NARROW = 0.80, 1.00                    # metres: height and width inside a low passage, for hands and knees


class Piece:
    """Boxes around a middle, (low corner, high corner, colour, kind) and blocks with a sloping upper face; kind: up (ground) or solid."""

    def __init__(self):
        self.boxes, self.slopes, self.hollows, self.has = [], [], [], set()

    def box(self, x0, x1, y0, y1, z0, z1, colour, kind="up"):
        self.boxes.append(((x0, y0, z0), (x1, y1, z1), colour, kind))
        return self

    def slope(self, axis, foot, head, z0, z1, side, colour="ramp", inside=0.0):
        self.slopes.append((axis, foot, head, z0, z1, side, colour, inside))
        return self

    def hollow(self, x0, x1, y0, y1, axis, z=0.0):
        """The inside of a low passage along an axis: no body, a mark for the floor map (humanoid/terrain.py, burrows)."""
        self.hollows.append(((x0, y0, z), (x1, y1, z + LOW), axis))
        self.has.add("low")
        return self

    def stairs(self, axis, foot, way, side, steps, riser, tread, start=0.0):
        """Steps along an axis from `foot` in the direction `way` (+1, -1), each a block of its own from the floor up; the last one before the deck."""
        for k in range(steps):
            a, b = sorted((foot + way * k * tread, foot + way * (k + 1) * tread))
            z = start + (k + 1) * riser
            self.box(*((a, b, *side) if axis == 0 else (*side, a, b)), 0.0, z, "stair")
        self.has.add("stairs")
        return self


# ---- the pieces, each inside 3 x 3 m
def hill(rng):
    p, steps = Piece(), int(rng.integers(3, 5))
    for k in range(steps):
        half = 1.5 - (1.5 - 0.55) / (steps - 1) * k if steps > 3 else 1.5 - 0.45 * k
        p.box(-half, half, -half, half, 0.15 * k, 0.15 * (k + 1), "deck" if k == steps - 1 else "stair")
    p.has.add("stairs")
    return p


def stair_deck(rng):
    """A deck with a stair on one side: up it, or climb it from the others."""
    p, steps = Piece(), int(rng.integers(4, 6))
    top, long = 0.15 * steps, 0.30 * (steps - 1)
    p.box(-1.5, 1.5 - long, -0.9, 0.9, 0.0, top, "deck").stairs(0, 1.5, -1, (-0.9, 0.9), steps - 1, 0.15, 0.30)
    p.has.add("climb")
    return p


def ramp_deck(rng):
    p, top, angle = Piece(), float(rng.choice([0.45, 0.60])), math.radians(float(rng.choice([15, 18])))
    long = top / math.tan(angle)
    long = min(long, 2.0)
    p.box(-1.5, 1.5 - long, -0.9, 0.9, 0.0, top, "deck").slope(0, 1.5, 1.5 - long, 0.0, top, (-0.9, 0.9))
    p.has.add("climb")
    return p


def spiral(rng):
    """Four blocks, each a step higher than the last, round a middle: from the highest one drops to the lowest."""
    p = Piece()
    for k, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        x, y = sorted((0.0, sx * 1.3)), sorted((0.0, sy * 1.3))
        p.box(*x, *y, 0.0, 0.15 * (k + 1), "stair" if k < 3 else "deck")
    p.has.add("climb")
    return p


def climb_box(rng):
    """A block to climb over."""
    p, top = Piece(), float(rng.choice([0.50, 0.60, 0.70]))
    p.box(-0.75, 0.75, -1.3, 1.3, 0.0, top, "climb")
    p.has.add("climb")
    return p


def twin_boxes(rng):
    """A low block against a higher one: two climbs of which each is easy."""
    p = Piece()
    p.box(-1.4, 0.0, -1.2, 1.2, 0.0, 0.35, "climb").box(0.0, 1.4, -1.2, 1.2, 0.0, 0.70, "deck")
    p.has.add("climb")
    return p


def tunnel(rng):
    p, long, half = Piece(), 1.4, WIDE / 2
    for s in (1, -1):
        y = sorted((s * half, s * (half + THICK)))
        p.box(-long, long, *y, 0.0, ROOF, "gate", "solid")
    p.box(-long, long, -half - THICK, half + THICK, ROOF, ROOF + THICK, "gate", "solid")
    p.has.add("tunnel")
    return p


def gates(rng):
    """Two gates one behind the other, turned against each other."""
    p, half = Piece(), WIDE / 2
    for x, shift in ((-1.0, 0.35), (1.0, -0.35)):
        for s in (1, -1):
            y = sorted((shift + s * half, shift + s * (half + 0.45)))
            p.box(x - 0.08, x + 0.08, *y, 0.0, ROOF, "gate", "solid")
        p.box(x - 0.08, x + 0.08, shift - half - 0.45, shift + half + 0.45, ROOF, ROOF + 0.12, "gate", "solid")
    p.has.add("tunnel")
    return p


def waves(rng):
    p, high = Piece(), float(rng.choice([0.15, 0.21]))
    for k in range(2):
        x = -1.5 + 1.5 * k
        p.slope(0, x, x + 0.75, 0.0, high, (-1.0, 1.0)).slope(0, x + 1.5, x + 0.75, 0.0, high, (-1.0, 1.0), inside=0.002)
    return p


def tiles(rng):
    p, t, n = Piece(), 0.35, 7
    h = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            while True:
                v = 0.02 * rng.integers(1, 5)
                if all(0.015 < abs(v - w) < 0.0401 for w in [h[a, b] for a, b in ((i - 1, j), (i, j - 1)) if a >= 0 and b >= 0]):
                    break
            h[i, j] = v
            p.box(-1.225 + t * i, -1.225 + t * (i + 1), -1.225 + t * j, -1.225 + t * (j + 1), 0.0, v, f"tile{int(round(v / 0.02))}")
    return p


PIECES = {f.__name__: f for f in (hill, stair_deck, ramp_deck, spiral, climb_box, twin_boxes, tunnel, gates, waves, tiles)}


# ---- the middle rows: from line to line, so that nobody gets from one half to the other without going over or through; the half with x > 0 is the other half turned
END = 5.75                                  # metres from the middle at which a middle row ends: what is left to the line is too narrow to pass


def side_way(p, s, x, half, top, kind):
    """A way up onto a ridge from its south (s = -1) or north side, between two values of x: a stair or a ramp."""
    if kind == "stair":
        steps = int(round(top / 0.15)) - 1
        for k in range(steps):
            a, b = sorted((s * (half + 0.30 * (steps - 1 - k)), s * (half + 0.30 * (steps - k))))
            p.box(*x, a, b, 0.0, 0.15 * (k + 1), "stair")
    else:
        p.slope(1, s * (half + top / math.tan(math.radians(20))), s * half, 0.0, top, tuple(x))


def ridge(rng):
    """A deck from line to line: over it by a stair or a ramp, or climb it anywhere."""
    p, half, top = Piece(), 1.0, 0.75
    p.box(-END, END, -half, half, 0.0, top, "deck")
    if rng.random() < 0.7:                    # a tower on its middle
        for k in range(3):
            w = 1.5 - 0.30 * k
            p.box(-w, w, -half, half, top + 0.15 * k, top + 0.15 * (k + 1), "stair" if k < 2 else "deck")
    kinds = ["stair", str(rng.choice(["ramp", "stair"]))]
    at = [(2.2, 3.8), (-3.9, -2.3)]
    for (a, b), kind in zip(at, kinds):
        side_way(p, -1, (a, b), half, top, kind)
        side_way(p, 1, (-b, -a), half, top, kind)
    p.has |= {"stairs", "climb"}
    return p


def gate_wall(rng):
    """A wall from line to line that nobody gets onto, with tunnels or gates to run through."""
    p, high, thick = Piece(), ROOF, float(rng.choice([0.4, 1.8]))
    doors = [-3.6, 0.0, 3.6] if rng.random() < 0.5 else [-2.2, 2.2]
    x = -END
    for d in doors:
        p.box(x, d - WIDE / 2, -thick / 2, thick / 2, 0.0, high, "gate", "solid")
        x = d + WIDE / 2
    p.box(x, END, -thick / 2, thick / 2, 0.0, high, "gate", "solid")
    p.box(-END, END, -thick / 2, thick / 2, high, high + 0.12, "deck", "solid")
    p.has.add("tunnel")
    return p


def over_and_through(rng):
    """On either half a tunnel beside a deck with a stair up on one side; the other side is climbed or dropped off."""
    p, half, top, thick = Piece(), 1.0, 0.75, 2.0
    a = 0.55 + WIDE                           # the tunnel lies next to the middle, the deck outside it
    p.box(-0.55, 0.55, -thick / 2, thick / 2, 0.0, ROOF, "gate", "solid")
    p.box(-a - 0.12, a + 0.12, -thick / 2, thick / 2, ROOF, ROOF + 0.12, "gate", "solid")
    for s in (1, -1):
        x = sorted((s * a, s * (a + 0.12)))
        p.box(*x, -thick / 2, thick / 2, 0.0, ROOF, "gate", "solid")
        x = sorted((s * (a + 0.12), s * END))
        p.box(*x, -half, half, 0.0, top, "deck")
        x = sorted((s * 3.2, s * 4.8))
        side_way(p, -s, tuple(x), half, top, "stair")
        if rng.random() < 0.5 if s > 0 else p.ramp:
            p.ramp = True
            side_way(p, s, tuple(x), half, top, "ramp")
        else:
            p.ramp = False
    p.has |= {"stairs", "climb", "tunnel"}
    return p


MIDDLE = {f.__name__: f for f in (ridge, gate_wall, over_and_through)}


def burrow_wall(rng):
    """A wall from line to line with low holes: who wants to the other half goes down on hands and knees."""
    p, half = Piece(), 0.20
    holes = [-3.5, 0.0, 3.5] if rng.random() < 0.6 else [-2.0, 2.0]
    x = -END
    for d in holes:
        a, b = d - NARROW / 2, d + NARROW / 2
        p.box(x, a, -half, half, 0.0, ROOF, "gate", "solid").box(a, b, -half, half, LOW, ROOF, "low", "solid").hollow(a, b, -half, half, 1)
        x = b
    p.box(x, END, -half, half, 0.0, ROOF, "gate", "solid").box(-END, END, -half - 0.04, half + 0.04, ROOF, ROOF + 0.08, "deck", "solid")
    return p


def over_and_under(rng):
    """A bridge from line to line, 0.90 m high, with a stair at each end of each side, and low passages under its middle: over it or under it."""
    p, half, top = Piece(), 0.80, 0.90
    holes = [0.0] if rng.random() < 0.5 else [-1.4, 1.4]
    x = -END
    for d in holes:
        a, b = d - NARROW / 2, d + NARROW / 2
        p.box(x, a, -half, half, 0.0, top, "deck").box(a, b, -half, half, LOW, top, "low").hollow(a, b, -half, half, 1)
        x = b
    p.box(x, END, -half, half, 0.0, top, "deck")
    for s in (1, -1):
        for x in ((3.9, 5.4), (-5.4, -3.9)):
            side_way(p, s, x, half, top, "stair")
    p.has |= {"stairs"}
    return p


LOWS = {f.__name__: f for f in (burrow_wall, over_and_under)}


# ---- a town on a hillside: no flat way anywhere
STEP_UP, CELL = 0.15, 3.0


def terraces(rng, walled=False):
    """Sixteen terraces of 3 x 3 m between 0 and 0.9 m.  Neighbours one step apart are stepped onto; two steps apart they have a tread between them; from three steps on, 0.45 to 0.75 m,
    there is a stair at one place of the edge, and elsewhere one climbs up or drops off.  Gates stand on some.  walled: a wall runs through the middle from line to line, and who wants to the
    other half goes through one of its low holes."""
    while True:
        h = np.zeros((4, 4), int)
        for j in range(2):
            for i in range(4):
                h[i, j] = rng.integers(0, 7)
                h[3 - i, 3 - j] = h[i, j]
        if walled:                                                                                  # level across the wall
            for i in range(2):
                h[3 - i, 1] = h[i, 2] = h[3 - i, 2] = h[i, 1]
        gaps = np.concatenate([np.abs(np.diff(h, axis=0)).ravel(), np.abs(np.diff(h, axis=1)).ravel()])
        if gaps.max() <= 5 and (gaps == 0).sum() <= (7 if walled else 3) and (gaps >= 3).sum() >= 8 and ((gaps == 1) | (gaps == 2)).sum() >= 8 and h.max() >= 5 and (h == 0).sum() >= 1:
            break
    p, taken = Piece(), []
    corner = lambda i, j: (-6.0 + CELL * i, -6.0 + CELL * j)                                             # noqa: E731
    for j in range(2):
        for i in range(4):
            x, y = corner(i, j)
            if h[i, j]:
                p.box(x, x + CELL, y, y + CELL, 0.0, STEP_UP * h[i, j], f"t{h[i, j]}")
    if walled:
        some, thick, x = [int(rng.integers(2))] if rng.random() < 0.5 else [0, 1], 0.20, -6.0       # holes in one pair of columns or in both
        for i in range(4):
            z, cx = STEP_UP * h[i, 1], -4.5 + CELL * i
            if min(i, 3 - i) in some:
                a, b = cx - NARROW / 2, cx + NARROW / 2
                p.box(x, a, -thick, 0.0, z, z + ROOF, "gate", "solid").box(a, b, -thick, 0.0, z + LOW, z + ROOF, "low", "solid").box(b, x + CELL, -thick, 0.0, z, z + ROOF, "gate", "solid")
                if i < 2:
                    p.hollow(a, b, -thick, thick, 1, z)
                taken.append((a, b, -1.6, 0.0))
            else:
                p.box(x, x + CELL, -thick, 0.0, z, z + ROOF, "gate", "solid")
            x += CELL
        taken += [(-r[1], -r[0], -r[3], -r[2]) for r in taken]
    edges = [(0, i, j) for j in range(2) for i in range(3)] + [(1, i, 0) for i in range(4)] + [(1, i, 1) for i in range(2)]
    order = [edges[k] for k in rng.permutation(len(edges))]
    for axis, i, j in order:
        a, b = h[i, j], h[i + 1, j] if axis == 0 else h[i, j + 1]
        d, low = abs(a - b), min(a, b)
        if d < 2:
            continue
        x, y = corner(i, j)
        at, along = (x + CELL, y) if axis == 0 else (y + CELL, x)
        s = -1 if a < b else 1                                                                       # the side of the edge on which the lower terrace lies
        if walled and axis == 1 and j == 1:
            continue
        if d == 2:
            q = sorted((at, at + s * 0.35))
            span = (along + 0.004, along + CELL - 0.004)
            p.box(*(q + list(span) if axis == 0 else list(span) + q), 0.0, STEP_UP * (low + 1), "stair")
            continue
        deep = 0.30 * (d - 1)
        for start in rng.permutation([0.12, 0.75, 1.38]):
            span, q = (along + start, along + start + 1.5), sorted((at, at + s * deep))
            r = (*q, *span) if axis == 0 else (*span, *q)
            full = [r, (-r[1], -r[0], -r[3], -r[2])]
            if all(r_[1] <= t[0] - 0.75 or r_[0] >= t[1] + 0.75 or r_[3] <= t[2] - 0.75 or r_[2] >= t[3] + 0.75 for r_ in full for t in taken):
                taken += full
                for k in range(d - 1):
                    q = sorted((at + s * 0.30 * (d - 2 - k), at + s * 0.30 * (d - 1 - k)))
                    p.box(*(q + list(span) if axis == 0 else list(span) + q), 0.0, STEP_UP * (low + k + 1), "stair")
                break
    for k in rng.permutation(8)[:3]:                                                                # gates
        i, j = int(k) % 4, int(k) // 4
        x, y = corner(i, j)
        cx, cy, z, across = x + CELL / 2, y + CELL / 2, STEP_UP * h[i, j], int(rng.integers(2))
        half = WIDE / 2
        for sgn in (1, -1):
            r = sorted((sgn * half, sgn * (half + 0.12)))
            box = (cx - 0.35, cx + 0.35, cy + r[0], cy + r[1]) if across else (cx + r[0], cx + r[1], cy - 0.35, cy + 0.35)
            if any(box[0] < t[1] + 0.3 and box[1] > t[0] - 0.3 and box[2] < t[3] + 0.3 and box[3] > t[2] - 0.3 for t in taken):
                break
        else:
            for sgn in (1, -1):
                r = sorted((sgn * half, sgn * (half + 0.12)))
                p.box(*((cx - 0.35, cx + 0.35, cy + r[0], cy + r[1]) if across else (cx + r[0], cx + r[1], cy - 0.35, cy + 0.35)), z, z + ROOF, "gate", "solid")
            w = half + 0.12
            p.box(*((cx - 0.35, cx + 0.35, cy - w, cy + w) if across else (cx - w, cx + w, cy - 0.35, cy + 0.35)), z + ROOF, z + ROOF + 0.12, "gate", "solid")
            p.has.add("tunnel")
    if len(taken) >= (4 if not walled else 8):
        p.has.add("stairs")
    p.has.add("climb")
    return p, "/".join("".join(str(v) for v in h[:, j]) for j in range(3, -1, -1))


def written(p, x, y, quarter, tag, lines):
    """The geoms of a piece with its middle at (x, y), turned by so many quarters, and of the same piece after half a turn of the arena."""
    c, s = ((1, 0), (0, 1), (-1, 0), (0, -1))[quarter % 4]
    for half_turn, sign in (("a", 1), ("b", -1)):
        if sign < 0 and x == 0 and y == 0:
            break
        put = lambda a, b: (sign * (x + c * a - s * b), sign * (y + s * a + c * b))                       # noqa: E731
        for k, (low, high, colour, kind) in enumerate(p.boxes):
            mx, my = put(0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]))
            hx, hy = 0.5 * (high[0] - low[0]), 0.5 * (high[1] - low[1])
            hx, hy = (hy, hx) if quarter % 2 else (hx, hy)
            lines.append(f'    <geom name="{kind}_{tag}_{k}_{half_turn}" type="box" pos="{mx:.4f} {my:.4f} {0.5 * (low[2] + high[2]):.4f}" size="{hx:.4f} {hy:.4f} {0.5 * (high[2] - low[2]):.4f}" material="{colour}" />')
        for k, (low, high, axis) in enumerate(p.hollows):
            mx, my = put(0.5 * (low[0] + high[0]), 0.5 * (low[1] + high[1]))
            hx, hy = 0.5 * (high[0] - low[0]), 0.5 * (high[1] - low[1])
            hx, hy = (hy, hx) if quarter % 2 else (hx, hy)
            lines.append(f'    <site name="low_{"xy"[(axis + quarter) % 2]}_{tag}_{k}_{half_turn}" type="box" pos="{mx:.4f} {my:.4f} {0.5 * (low[2] + high[2]):.4f}" size="{hx:.4f} {hy:.4f} {0.5 * (high[2] - low[2]):.4f}" rgba="0 0 0 0" />')
        for k, (axis, foot, head, z0, z1, side, colour, inside) in enumerate(p.slopes):
            run, rise, thick = head - foot, z1 - z0, (z1 / math.cos(math.atan2(z1 - z0, abs(head - foot))) + 0.05)
            length, angle, way = math.hypot(run, rise), math.atan2(rise, abs(run)), math.copysign(1.0, run)
            along, z = 0.5 * (foot + head) + way * math.sin(angle) * thick / 2, 0.5 * (z0 + z1) - math.cos(angle) * thick / 2
            across, half = 0.5 * (side[0] + side[1]), 0.5 * abs(side[1] - side[0]) - inside
            mx, my = put(*((along, across) if axis == 0 else (across, along)))
            ux, uy = (c * way, s * way) if axis == 0 else (-s * way, c * way)                              # uphill, before the half turn
            yaw = math.degrees(math.atan2(sign * uy, sign * ux))
            lines.append(f'    <geom name="up_{tag}_s{k}_{half_turn}" type="box" pos="{mx:.4f} {my:.4f} {z:.4f}" size="{length / 2:.4f} {half:.4f} {thick / 2:.4f}" euler="{yaw:.4f} {-math.degrees(angle):.4f} 0" material="{colour}" />')


def draw(number):
    """(the text of the arena, what it has, its plan in words)."""
    rng = np.random.default_rng([number, 2026])
    lines, has, told = [], set(), []
    if TOWNS <= number < BURROWS or number >= WALLED:
        p, plan = terraces(rng, number >= WALLED)
        written(p, 1e-6, 0.0, 0, "town", lines)
        return xml(number, lines, [f"terraces {plan}"]), p.has, [f"terraces{', walled' if number >= WALLED else ''}, in steps of 15 cm from the north: {plan}"]
    rows = MIDDLE if number < TOWNS else LOWS
    middle = list(rows)[int(rng.integers(len(rows)))]
    names = list(PIECES)
    want = {"ridge": ["tunnel", "climb"], "gate_wall": ["stairs", "climb"], "over_and_through": ["stairs", "climb"], "burrow_wall": ["stairs", "climb"], "over_and_under": ["climb", "tunnel"]}[middle]
    kinds = {"tunnel": ("tunnel", "gates"), "stairs": ("stair_deck", "hill"), "climb": ("climb_box", "twin_boxes", "spiral", "ramp_deck")}
    chosen = [str(rng.choice(kinds[w])) for w in want]
    while len(chosen) < 3:
        n = str(rng.choice(names))
        if n not in chosen:
            chosen.append(n)
    rng.shuffle(chosen)
    places = [(-4.0, -4.0), (0.0, -4.0), (4.0, -4.0)]
    p = rows[middle](rng)
    written(p, 0.0, 0.0, 0, middle.replace("_", ""), lines)
    has |= p.has
    told.append(middle)
    for k, (name, (x, y)) in enumerate(zip(chosen, places)):
        p, quarter = PIECES[name](rng), int(rng.integers(4))
        if name in ("tunnel", "gates") and y == -4.0 and x == 0.0:
            quarter = 2 * (quarter % 2)                                                                 # not into the wall behind it
        written(p, x, y, quarter, f"{name.replace('_', '')}{k}", lines)
        has |= p.has
        told.append(f"{name} at ({x:g}, {y:g})")
    return xml(number, lines, told), has, told


def xml(number, lines, told, spawn=(0.0, -5.6)):
    marks = "\n".join(f'    <geom name="line_{n}" type="box" size="{sx} {sy} 0.001" pos="{x} {y} 0.001" material="line" group="2" contype="0" conaffinity="0" />'
                      for n, sx, sy, x, y in (("north", 6.025, 0.025, 0, 6), ("south", 6.025, 0.025, 0, -6), ("east", 0.025, 6.025, 6, 0), ("west", 0.025, 6.025, -6, 0)))
    colours = "\n".join(f'    <material name="{k}" rgba="{v} 1" specular="0.1" />' for k, v in COLOURS.items() if k != "low" or number >= BURROWS)
    return f"""<mujoco model="map_{number:03d}">
  <!-- Generated by generate.py {number}: {'; '.join(told)}; the same after half a turn. -->
  <compiler angle="degree" autolimits="true" eulerseq="zyx" />
  <option timestep="0.002" gravity="0 0 -9.81" />
  <visual>
    <global offwidth="1600" offheight="1200" />
    <headlight ambient=".4 .4 .4" diffuse=".5 .5 .5" specular=".1 .1 .1" />
  </visual>
  <asset>
{colours}
  </asset>
  <default>
    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001" />
  </default>
  <worldbody>
    <light name="overhead" pos="0 0 14" dir="0 0 -1" cutoff="80" castshadow="false" diffuse=".55 .55 .55" />
    <camera name="top" pos="0 0 16" fovy="46" />
    <camera name="persp" pos="10 -10 8" xyaxes="1 1 0 -10.4 10.4 28" fovy="45" />
    <geom name="floor" type="plane" size="15 15 .1" rgba=".84 .84 .86 1" />
{marks}
{chr(10).join(lines)}
    <site name="spawn_chaser" pos="{spawn[0]:g} {spawn[1]:g} 0" size=".1" rgba="1 .2 .2 0" />
  </worldbody>
</mujoco>
"""


def again(number, spawn):
    """The text of an arena whose start is known."""
    text, _, told = draw(number)
    return xml(number, [ln for ln in text.split("\n") if ln.startswith(('    <geom name="up_', '    <geom name="solid_', '    <site name="low_'))], told, spawn)


def checked(number):
    """(the text with the place where the chaser starts, or None, and why not).  A robot must be able to use all of it."""
    sys.path.insert(0, str(HERE.parent / "humanoid"))
    import mujoco
    import navigate
    import terrain
    text, has, told = draw(number)
    if lacks := {"stairs", "climb", "low" if number >= BURROWS else "tunnel"} - has:
        return None, f"no {', '.join(sorted(lacks))}", told
    model = mujoco.MjModel.from_xml_string(text)
    parts, pipes = terrain.arena(model)
    levels = terrain.Levels(model)
    floor = navigate.ArenaMap(parts, [], radius=0.30, tubes=pipes, bounds=terrain.extent(model), levels=levels, climb={"up": 0.80, "down": 0.80, "under": (LOW, LOW)}, passages=terrain.burrows(model))
    cells = np.argwhere(floor.main & floor.fit(0.5) & (floor.relief < 0.01))
    south = cells[floor.centre[cells[:, 1]] < -1.5]
    if not len(south):
        return None, "no floor for a start in the south", told
    at = south[int(np.argmin(floor.centre[south[:, 1]] + 0.35 * np.abs(floor.centre[south[:, 0]])))]
    spawn = floor.point(at)
    far = floor.reach(*spawn)
    stand = floor.free & floor.fit(0.0, edge=0.2)
    reached = np.isfinite(far)
    share = float((stand & reached).sum() / stand.sum())
    back = floor.reach(*spawn, towards=True)
    trapped = int((stand & reached & ~np.isfinite(back)).sum())
    inside = floor.edge > 0
    raised, room = float((inside & (floor.ground > 0.1)).sum() / inside.sum()), int((stand & (floor.ground > 0.1)).sum())
    if share < 0.97 or trapped:
        return None, f"{share:.0%} of the ground is reached, {trapped} places without a way back", told
    if raised < (0.10 if number >= BURROWS else 0.16) or room < 120:
        return None, f"only {raised:.0%} of the ground is raised, {room} places to stand up there", told
    return again(number, spawn), f"{raised:.0%} raised, {len(floor.doors)} ledge lanes, {share:.0%} reached", told


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("numbers", nargs="*", type=int)
    parser.add_argument("--count", type=int, help="as many as pass, from --first on")
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="compare the files that are there with what this script writes")
    args = parser.parse_args()
    if args.check:
        wrong, files = [], sorted(OUT.glob("map_*.xml"))
        for file in files:
            text, spawn = file.read_text(), None
            for line in text.split("\n"):
                if 'name="spawn_chaser"' in line:
                    spawn = tuple(float(v) for v in line.split('pos="')[1].split('"')[0].split()[:2])
            number = int(file.stem.split("_")[1])
            if spawn is None or text != again(number, spawn):
                wrong.append(file.name)
        print(f"{len(files)} generated arenas, " + ("all as this script writes them" if not wrong else f"NOT as this script writes them: {', '.join(wrong)}"))
        return 1 if wrong or not files else 0
    OUT.mkdir(exist_ok=True)
    numbers, good = args.numbers or range(args.first, args.first + 400), []
    for n in numbers:
        text, said, told = checked(n)
        print(f"{n:4d} {'passes' if text else 'FAILS '} {said}: {'; '.join(told)}", flush=True)
        if text:
            (OUT / f"map_{n:03d}.xml").write_text(text)
            good.append(n)
        if args.count and len(good) >= args.count:
            break
    print(len(good), "written:", *good)
    return 0


if __name__ == "__main__":
    sys.exit(main())
