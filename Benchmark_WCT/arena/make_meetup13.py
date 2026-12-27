#!/usr/bin/env python3
"""Write wct_meetup13.xml and wct_meetup13_walls.xml: the arena of World Chase Tag's Meetup 13, London, 12 March 2016.

    python make_meetup13.py            # writes both files beside this script
    python make_meetup13.py --check    # compares them with what it would write; exit status 1 if they differ

World Chase Tag's video of the day is the source, "Parkour Tag - Meetup 13 - Parkour Generations" (youtu.be/QiqztJM3mRA), at 1920 x 1080:
one action camera carried by hand through the arena, which stood in Parkour Generations' gym, The Chainstore.  No drawing of it is public.
1213 pixels in 29 frames are fitted together by views.py (corners and joints: median miss 3.4 pixels, 1.3 cm at the thing; seams of the floor: 0.9
pixels), 107 more are placed with the cameras held; the readings are meetup13_readings.py, the numbers of the fit meetup13_readings.fit.json.  This script takes its numbers
from that file, rounded to the centimetre, and moves them to the middle of the floor.

  Scale.  One length is taken from outside the pictures: the tiles of the rubber floor are 1.000 m wide.  Their seams are the frame of the fit.
  With it a 4 ft board comes out 1.21 m, a 4 ft panel 1.22 m, a door of 1.981 m 1.99 m: good to about 2 per cent (see the readings).
  Accuracy.  A box foretold as a whole from everything else in a picture lies 2 cm from where the picture shows it (median of 42; nine of ten within
  4 cm); tubes 1 to 2 cm.  In three frames that the fit never saw corners are foretold to 2.9, 2.4 and 1.4 cm in the median, 6 cm at worst.
  [FIT] placed from two camera places or more; [ONE] from one place only, with what was borrowed said; [EST] not read, a guess, and why.
  Marked in the text of the two files as well, at every group of parts.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIT = json.loads(next(p for p in (HERE / "measure" / "meetup13_readings.fit.json", HERE / "meetup13_readings.fit.json") if p.exists()).read_text())
V = {**FIT["fixed"], **FIT["values"]}

THIN = 0.009                         # half the thickness of a board, 18 mm
PLATE = 0.021                        # the vault boxes' base plates: their edge is read 16 to 22 mm high in the sharpest enlargements
TUBE = 0.0212                        # radius of the steel tubes, a 42.4 mm tube: the one in the east is 42 to 44 mm thick where both its edges stand before
#                                      something light (f1205, f0842, f0834) [FIT]; the others and the low rail look alike and are taken to be the same [EST]
LEG = 0.024                          # radius of the benches' legs and feet [EST]
STRIP = 0.05                         # width of the orange corner strips (paint)
RAIL_FOOT = 0.44                     # the low rail's feet stand this far to either side of its elbows (as in the readings, "rail.1w")
PAD = 0.06                           # thickness of a bench's pad [ONE]
POST, POST_TOP = 0.0375, 2.30        # the rig's posts: 75 mm square [ONE]; they go on above every robot [EST: 2.30 m]
TUB = (0.19, 0.36)                   # the yellow tub: radius, height [ONE: one frame]
PADS_BODY = (0.15, 1.00)             # the gym bench with pads in the west: how far behind its foot bar its body begins, its height [EST]
DESK_DEPTH = 1.05                    # behind the plywood panel stands the gym's desk: people are seen over it; its depth is not read [EST]
WALL_TOP = 2.40                      # the container wall goes on above [EST]


PICTURES = sum(1 for k in V if k.startswith("cam_") and k.endswith(".yaw"))


def n(*values):
    return " ".join(f"{round(v, 4) + 0.0:g}" for v in values)


def v(name):
    """A number of the fit, to the centimetre."""
    return round(V[name], 2)


# Where the floor ends, in the readings' frame: in the west the rowing machines' feet, in the south the container wall, in the east the edge of
# the rubber floor, where the concrete of the open hall begins, in the north the foremost of the weights that stand along the windows.
WEST = round((V["rowers.x1"] + V["rowers.x2"]) / 2, 1)
EAST = round((V["edge.x1"] + V["edge.x2"]) / 2, 2)
SOUTH = round((V["wall.y1"] + V["wall.y2"]) / 2, 2)
NORTH = round(V["weights.y"], 1)
MIDDLE = (round((WEST + EAST) / 2, 2), round((SOUTH + NORTH) / 2, 2))
HALF = (round((EAST - WEST) / 2, 2), round((NORTH - SOUTH) / 2, 2))

CHASER = (2.10, -3.35)               # in the arena's frame: open floor in the south between the dark box and the box by the door, facing north
EVADERS = [(2.7, 0.9), (-1.5, 1.2), (4.95, 2.6), (-1.35, -1.35), (-4.3, -2.6), (-2.2, -4.0), (0.2, 3.9), (5.0, -1.2)]
FLOOR_NOTE = ("Every structure is something to go round: the boxes are 0.6 to 1.0 m high, the tyre stands against the wall, and the tubes and\n"
              "  the low rail close the way between the boxes at 0.46 to 0.90 m.  Nothing is walked under.  Its centre can be on 68.0 m2 of floor in one piece\n"
              "  (humanoid/navigate.py, 0.30 m kept from everything).  An eastern part of 28 m2 with the chaser's start and a western part of 39 m2 meet only at the\n"
              "  six-sided box, in two gaps: 0.76 m between it and the bench south of it, 0.74 m between it and the nearest foot of the low rail.  The evader's\n"
              "  places are 4.5 to 11.3 m away on foot.")


def arena(p):
    """From the readings' frame to the arena's."""
    return (p[0] - MIDDLE[0], p[1] - MIDDLE[1], *p[2:])


class Frame:
    """A place on the floor with a turned pair of axes: a along the long side, b to its left."""

    def __init__(self, x, y, turn):
        self.x, self.y, self.turn, self.c, self.s = x, y, turn, math.cos(turn), math.sin(turn)

    def at(self, a, b, z):
        return (self.x + a * self.c - b * self.s, self.y + a * self.s + b * self.c, z)


class Rows:
    def __init__(self):
        self.rows, self.seen = [], set()

    def add(self, text):
        self.rows.append("    " + text)

    def name(self, name):
        assert name not in self.seen, name
        self.seen.add(name)
        return name

    def box(self, name, kind, frame, a, b, low, top, extra=0.0):
        """A level box on a frame: a and b are (from, to) along its axes; extra: a turn more, in radians."""
        middle, turn = arena(frame.at((a[0] + a[1]) / 2, (b[0] + b[1]) / 2, (low + top) / 2)), math.degrees(frame.turn + extra)
        euler = "" if abs(turn) < 1e-9 else f' euler="0 0 {n(turn)}"'
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n((a[1] - a[0]) / 2, (b[1] - b[0]) / 2, (top - low) / 2)}" pos="{n(*middle)}"{euler}/>')

    def slab(self, name, kind, corners, half=THIN):
        """A flat board whose outer face is given by three corners: its first, the one along its first side, the one along its second."""
        o, p, q = corners
        x, y = [p[i] - o[i] for i in range(3)], [q[i] - o[i] for i in range(3)]
        lx, ly = math.hypot(*x), math.hypot(*y)
        x, y = [c / lx for c in x], [c / ly for c in y]
        up = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
        middle = [(p[i] + q[i]) / 2 - up[i] * half for i in range(3)]
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n(lx / 2, ly / 2, half)}" pos="{n(*arena(middle))}" xyaxes="{n(*x, *y)}"/>')

    def tube(self, name, a, b, kind="tube", radius=TUBE):
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="capsule" size="{n(radius)}" fromto="{n(*arena(a), *arena(b))}"/>')

    def strips(self, name, frame, long, wide, low, top):
        """The orange angle strips on the four upright edges, as paint."""
        for tag, sa, sb in (("1", -1, -1), ("2", 1, -1), ("3", 1, 1), ("4", -1, 1)):
            a, b = sorted((sa * long / 2, sa * (long / 2 - STRIP))), sorted((sb * wide / 2, sb * (wide / 2 - STRIP)))
            self.box(f"{name}_strip_{tag}a", "orange", frame, a, sorted((sb * wide / 2, sb * (wide / 2 + 0.002))), low, top)
            self.box(f"{name}_strip_{tag}b", "orange", frame, sorted((sa * long / 2, sa * (long / 2 + 0.002))), b, low, top)

    def vault(self, name):
        """A vault box: its body with a top board, the base plate, and a skirt sloping from each long side down to the plate's edge."""
        f, long, wide, top = Frame(v(f"{name}.x"), v(f"{name}.y"), round(V[f"{name}.turn"], 3)), v("vault.long"), v("vault.wide"), v(f"{name}.top")
        plong, pwide, skirt = v("vault.plong"), v("vault.pwide"), v("vault.skirt")
        self.box(f"{name}_body", "vault", f, (-long / 2, long / 2), (-wide / 2, wide / 2), PLATE, top - 2 * THIN)
        self.box(f"{name}_top", "board", f, (-long / 2, long / 2), (-wide / 2, wide / 2), top - 2 * THIN, top)
        self.box(f"{name}_plate", "plate", f, (-plong / 2, plong / 2), (-pwide / 2, pwide / 2), 0.0, PLATE)
        for tag, s in (("r", -1), ("l", 1)):
            foot, head = s * pwide / 2, s * wide / 2
            corners = (f.at(-long / 2 * s, foot, PLATE), f.at(long / 2 * s, foot, PLATE), f.at(-long / 2 * s, head, skirt))
            self.slab(f"{name}_skirt_{tag}", "plate", corners if s < 0 else (corners[0], corners[1], corners[2]), 0.006)
        self.strips(name, f, long, wide, PLATE, top - 2 * THIN)

    def hexagon(self, name):
        """A six-sided box on a six-sided plate: three boxes turned by 60 degrees fill a hexagon exactly.  That is how it is drawn; what
        is solid are twelve level slices across it, not drawn: the floor map takes a turned box as a box along the axes, which would make
        this one 10 cm too large towards the gap beside it that a robot can just pass."""
        f, corner, plate, top = Frame(v(f"{name}.x"), v(f"{name}.y"), round(V[f"{name}.turn"], 3)), v(f"{name}.wide") / 2, v(f"{name}.plate") / 2, v(f"{name}.top")
        for k in range(12):                                  # corners to the left and right of the frame's long axis, flat sides across it
            b0, b1 = (corner * (2 * i / 12 - 1) for i in (k, k + 1))
            a = corner * math.cos(math.pi / 6) * min(1.0, 2 * (1 - abs(b0 + b1) / 2 / corner))
            self.box(f"{name}_solid_{k + 1}", "solid", f, (-a, a), (b0, b1), PLATE, top)
        for part, kind, r, low, high in (("body", "vault_drawn", corner, PLATE, top - 2 * THIN), ("top", "board_drawn", corner, top - 2 * THIN, top), ("plate", "plate", plate, 0.0, PLATE)):
            for k in range(3):                               # the flat sides look to 0, 60 and 120 degrees
                g = Frame(f.x, f.y, f.turn + math.radians(60 * k))
                self.box(f"{name}_{part}_{k + 1}", kind, g, (-r * math.cos(math.pi / 6), r * math.cos(math.pi / 6)), (-r / 2, r / 2), low, high)
        for k in range(6):                                   # a strip on either side of every edge
            g = Frame(f.x, f.y, f.turn + math.radians(60 * k))
            flat = corner * math.cos(math.pi / 6)
            for tag, s in (("a", -1), ("b", 1)):
                self.box(f"{name}_strip_{k + 1}{tag}", "orange", g, (flat, flat + 0.002), sorted((s * corner / 2, s * (corner / 2 - 0.035))), PLATE, top - 2 * THIN)


def build():
    r = Rows()
    r.add("<!-- Five vault boxes of one make on base plates [FIT]: south-east by the door, north-east by the whiteboard, and three in the west. -->")
    for name in ("vault_se", "vault_ne", "vault_sw", "vault_w", "vault_nw"):
        r.vault(name)
    r.add("<!-- The six-sided box in the middle [FIT]: drawn as three boxes turned by 60 degrees, solid as twelve slices that are not drawn. -->")
    r.hexagon("hexagon")

    r.add("<!-- Single steel tubes from box to box, fixed to their faces: across the east 0.89 to 0.91 m above the floor (its axis) [FIT]; along the west 0.72 to "
          "0.70 m [FIT; where it meets the west box is hidden, taken in the middle of that face] and 0.52 m [FIT]; from the west box to the six-sided one 0.51 to 0.53 m [FIT]. -->")
    for name in ("tube_e", "tube_sw", "tube_nw", "tube_mid"):
        r.tube(name, *((v(f"{name}.x{k}"), v(f"{name}.y{k}"), v(f"{name}.z{k}")) for k in (1, 2)))
    r.add("<!-- A low rail on two V-shaped legs [FIT]; its north end stands over a flat bench. -->")
    z = v("rail.z")
    elbows = [(v(f"rail.x{k}"), v(f"rail.y{k}"), z) for k in (1, 2)]
    r.tube("rail", *elbows)
    for k, (x, y, _) in enumerate(elbows, 1):
        for tag, s in (("w", -1), ("e", 1)):
            r.tube(f"rail_leg_{k}{tag}", (x, y, z), (x + s * RAIL_FOOT, y, TUBE))
    r.add("<!-- Two flat gym benches, one beside the dark box, one under the rail's north end [FIT; the pad's thickness ONE]. -->")
    for name in ("bench_s", "bench_n"):
        f, long, wide, top = Frame(v(f"{name}.x"), v(f"{name}.y"), round(V[f"{name}.turn"], 3)), v("bench.long"), v("bench.wide"), v("bench.top")
        r.box(f"{name}_pad", "pad", f, (-long / 2, long / 2), (-wide / 2, wide / 2), top - PAD, top)
        for tag, s in (("1", -1), ("2", 1)):
            a = s * v("bench.flong") / 2
            r.tube(f"{name}_leg_{tag}", f.at(a, 0, LEG), f.at(a, 0, top - PAD), "dark", LEG)
            r.tube(f"{name}_foot_{tag}", f.at(a, -v("bench.fwide") / 2 + LEG, LEG), f.at(a, v("bench.fwide") / 2 - LEG, LEG), "dark", LEG)

    r.add("<!-- South: a big dark box, narrower at the top than at its foot [FIT]: two leaning boards and, between them, a stack of boxes; behind it, upright before the "
          "container wall, a tractor's tyre [FIT] as a ring of sixteen boxes: a robot can touch its tread and reach into its hole; and a plain wooden box [FIT]. -->")
    f, g, top = Frame(v("dark.fx"), v("dark.fy"), round(V["dark.turn"], 3)), Frame(v("dark.x"), v("dark.y"), round(V["dark.turn"], 3)), v("dark.top")
    long, wide, flong, fwide = v("dark.long"), v("dark.wide"), v("dark.flong"), v("dark.fwide")
    for tag, s in (("e", -1), ("w", 1)):
        r.slab(f"dark_side_{tag}", "dark_board", (f.at(-s * flong / 2, s * fwide / 2, 0.0), f.at(s * flong / 2, s * fwide / 2, 0.0), g.at(-s * long / 2, s * wide / 2, top)))
    steps = 6
    for k in range(steps):                                   # each no wider than the leaning boards leave it at its top
        low, high = top * k / steps, top * (k + 1) / steps
        t = high / top
        half = ((1 - t) * fwide + t * wide) / 2 - 2 * THIN * 1.05
        middle = Frame((1 - t) * f.x + t * g.x, (1 - t) * f.y + t * g.y, f.turn)
        half_long = ((1 - t) * flong + t * long) / 2
        r.box(f"dark_{k + 1}", "dark_board", middle, (-half_long, half_long), (-half, half), low, min(high, top - 0.001))
    radius, hole = round((V["tyre.radius"] + V["tyre.z"]) / 2, 2), v("tyre.hole")                  # it stands on the floor: its middle is as high as it is round
    x, y = (V["tyre.xe"] + V["tyre.xw"]) / 2, (V["tyre.ye"] + V["tyre.yw"]) / 2
    width, turn = math.hypot(V["tyre.xe"] - V["tyre.xw"], V["tyre.ye"] - V["tyre.yw"]), V["tyre.turn"] - math.pi / 2
    axis, level, count = (math.cos(turn), math.sin(turn), 0.0), (-math.sin(turn), math.cos(turn), 0.0), 16
    for k in range(count):
        phi = 2 * math.pi * k / count
        out = [math.cos(phi) * level[i] + math.sin(phi) * (i == 2) for i in range(3)]
        along = [-math.sin(phi) * level[i] + math.cos(phi) * (i == 2) for i in range(3)]
        middle = [(x, y, radius)[i] + out[i] * (radius + hole) / 2 for i in range(3)]
        r.add(f'<geom name="{r.name(f"tyre_{k + 1}")}" class="rubber" type="box" size="{n(width / 2, radius * math.tan(math.pi / count), (radius - hole) / 2)}" '
              f'pos="{n(*arena(middle))}" xyaxes="{n(*axis, *along)}"/>')
    f = Frame(v("plyo.x"), v("plyo.y"), round(V["plyo.turn"], 3))
    a, b = (-v("plyo.long") / 2, v("plyo.long") / 2), (-v("plyo.wide") / 2, v("plyo.wide") / 2)
    r.box("plyo_body", "wood", f, a, b, 0.0, v("plyo.top") - 2 * THIN)
    r.box("plyo_top", "wood", f, a, b, v("plyo.top") - 2 * THIN, v("plyo.top"))

    r.add("<!-- West: two wooden boxes, one on the other [FIT; their depth from west to east " + f"{v('crates.wide'):.2f} +- {FIT['errors']['crates.wide']:.2f} m" + "], and a gym bench with pads: the bar it stands on in the east is read "
          "[FIT], its body behind that is a guess [EST]. -->")
    f, top = Frame(v("crates.x"), v("crates.y"), round(V["crates.turn"], 3)), v("crates.top")
    for k in (1, 2):
        r.box(f"crate_{k}", "wood", f, (-v("crates.long") / 2, v("crates.long") / 2), (-v("crates.wide") / 2, v("crates.wide") / 2), top * (k - 1) / 2, top * k / 2)
    x, s, nn = v("pads.x"), v("pads.s"), v("pads.n")
    r.tube("pads_foot", (x, s, 0.03), (x, nn, 0.03), "dark", 0.03)
    r.box("pads_body", "dark_board", Frame(0, 0, 0), (WEST, x - PADS_BODY[0]), (s, nn), 0.0, PADS_BODY[1])

    r.add("<!-- North: the four front posts of the pull-up rig [FIT; the easternmost ONE]; its bars above 2 m, its back posts and the weights along the windows lie beyond the "
          "robots' reach or beyond the line and are left out. -->")
    for k in (1, 2, 3, 4):
        r.box(f"rig_post_{k}", "dark_board", Frame(v(f"rig.f{k}"), v("rig.front"), 0.0), (-POST, POST), (-POST, POST), 0.0, POST_TOP)
    r.add("<!-- North-east: a whiteboard that leans on a plywood panel with the gym's sign [both FIT, drawn upright: they lean less than was measured], the gym's desk behind it "
          "[EST: its depth], and a yellow tub [ONE]. -->")
    y0, y1 = (v("white.bl.y") + v("white.br.y")) / 2, round((V["panel.tl.y"] + V["panel.br.y"]) / 2, 2)
    e = round((V["panel.br.x"] + V["panel.tr.x"]) / 2, 2)
    r.box("whiteboard", "white", Frame(0, 0, 0), (v("white.bl.x"), v("white.br.x")), (y0 - THIN, y0 + THIN), 0.0, v("white.top"))
    r.box("panel", "wood", Frame(0, 0, 0), (v("panel.tl.x"), e), (y1 - THIN, y1 + THIN), 0.0, v("panel.top"))
    r.box("desk", "dark_board", Frame(0, 0, 0), (v("panel.tl.x"), e), (y1 + THIN, y1 + DESK_DEPTH), 0.0, v("panel.top") - 0.01)
    side = round(TUB[0] * math.sqrt(math.pi) / 2, 3)          # the tub is round: a box on as much floor, for the robots' depth camera tests boxes, capsules and balls only
    r.box("tub", "yellow", Frame(v("tub.x"), v("tub.y"), 0.0), (-side, side), (-side, side), 0.0, TUB[1])

    r.add("<!-- The south wall, a row of white containers [FIT: its foot, from four frames; its height EST]; its two round windows and its door as paint. -->")
    r.box("container_wall", "container", Frame(0, 0, 0), (WEST - 1.0, EAST + 1.0), (SOUTH - 0.10, SOUTH), 0.0, WALL_TOP)
    for name in ("window_e", "window_w"):
        for tag, kind, radius, depth in (("frame", "frame", v("window.radius"), 0.003), ("glass", "glass", v("window.radius") - 0.12, 0.004)):
            r.add(f'<geom name="{r.name(f"{name}_{tag}")}" class="{kind}" type="cylinder" size="{n(radius, depth)}" pos="{n(*arena((v(f"{name}.x"), SOUTH, v(f"{name}.z"))))}" euler="90 0 0"/>')
    r.box("door", "leaf", Frame(0, 0, 0), (v("door.xw"), v("door.xe")), (SOUTH, SOUTH + 0.003), v("door.bot"), v("door.top"))
    r.add("<!-- The seams of the rubber floor's tiles, one metre apart: the frame of the measurement, as paint. -->")
    for k in range(math.ceil(WEST), math.floor(EAST) + 1):
        r.box(f"seam_x{k + 6}", "seam", Frame(0, 0, 0), (k - 0.006, k + 0.006), (SOUTH, NORTH), 0.0, 0.001)
    for k in range(math.ceil(SOUTH), math.floor(NORTH) + 1):
        r.box(f"seam_y{k + 6}", "seam", Frame(0, 0, 0), (WEST, EAST), (k - 0.006, k + 0.006), 0.0, 0.001)
    return r


HEAD = """<!--
  The arena of World Chase Tag's Meetup 13, London, 12 March 2016, metric MuJoCo MJCF.  WRITTEN BY make_meetup13.py: change that, not this.

  Frame: origin = middle of the floor, +x = east (the open hall), +y = north (the tall windows), +z = up, metres and degrees.  The building's own
  bearings are not known.

  Source: World Chase Tag's video of the day, "Parkour Tag - Meetup 13 - Parkour Generations" (youtu.be/QiqztJM3mRA), at 1920 x 1080: @@READINGS@@ pixels in
  @@PICTURES@@ frames of a camera carried through the arena, fitted together, @@LOOSE@@ more placed with the cameras held.  Boxes stand within 2 cm of where a single
  frame shows them (median; nine of ten within 4 cm), tubes within 1 to 2 cm.
  Marks at every group of parts: FIT, placed from two camera places or more; ONE, from one; EST, not read, a guess.
  Scale: the tiles of the rubber floor are taken as 1.000 m wide; good to about 2 per cent.
  Build: vault boxes with black sides and orange corner strips on base plates, joined by single steel tubes of 42 mm; a tractor's tyre; gym benches and boxes; on
  black rubber tiles in the gym of Parkour Generations, The Chainstore.
  Not modelled: the tubes' fittings, the rig above the robots, ropes and rings on its posts, the weights along the windows, the rowing machines in the
  west, the tall grey boxes and the benches of the open hall beyond the east line.
  What was moved during the day: the bench beside the dark box stands there wherever it was looked at but once (at 16.9 to 18.2 s it stands further
  north); the box by the door stood 5 cm further west at 15.4 s than from 20.6 s on.
  Where the floor ends: west, the rowing machines' feet; south, the container wall, which is solid here; east, the edge of the rubber floor; north, the
  first of the weights.  Nothing marked it on the floor: the four geoms line_* say where this file takes it to end and are not drawn.

  FOR A ROBOT THAT ONLY WALKS.  @@FLOOR@@
-->
<mujoco model="@@MODEL@@">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1600" offheight="1200"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.62 0.66 0.70" rgb2="0.85 0.87 0.90" width="256" height="256"/>
    <material name="floor" rgba="0.17 0.20 0.21 1" reflectance="0.02" specular="0.1" shininess="0.1"/>
    <material name="seam" rgba="0.07 0.09 0.10 1"/>
    <material name="vault" rgba="0.06 0.07 0.08 1" specular="0.2" shininess="0.2"/>
    <material name="board" rgba="0.20 0.21 0.22 1" specular="0.2" shininess="0.2"/>
    <material name="plate" rgba="0.36 0.34 0.33 1" specular="0.1" shininess="0.1"/>
    <material name="orange" rgba="0.86 0.33 0.10 1"/>
    <material name="steel" rgba="0.62 0.65 0.67 1" specular="0.5" shininess="0.4"/>
    <material name="dark" rgba="0.08 0.09 0.10 1" specular="0.3" shininess="0.3"/>
    <material name="pad" rgba="0.12 0.13 0.14 1" specular="0.2" shininess="0.2"/>
    <material name="rubber" rgba="0.09 0.11 0.11 1" specular="0.05" shininess="0.05"/>
    <material name="wood" rgba="0.60 0.44 0.30 1" specular="0.1" shininess="0.1"/>
    <material name="white" rgba="0.88 0.90 0.90 1"/>
    <material name="yellow" rgba="0.90 0.65 0.12 1"/>
    <material name="container" rgba="0.80 0.81 0.80 1" specular="0.05" shininess="0.05"/>
    <material name="glass" rgba="0.66 0.62 0.54 1"/>
    <material name="leaf" rgba="0.60 0.45 0.28 1"/>
    <material name="wall" rgba="0.6 0.75 0.9 0.12"/>
  </asset>

  <default>
    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>
    <default class="vault"><geom material="vault"/></default>
    <default class="board"><geom material="board"/></default>
    <default class="plate"><geom material="plate"/></default>
    <default class="tube"><geom material="steel"/></default>
    <default class="dark"><geom material="dark"/></default>
    <default class="dark_board"><geom material="dark"/></default>
    <default class="pad"><geom material="pad"/></default>
    <default class="rubber"><geom material="rubber"/></default>
    <default class="wood"><geom material="wood"/></default>
    <default class="white"><geom material="white"/></default>
    <default class="yellow"><geom material="yellow"/></default>
    <default class="container"><geom material="container"/></default>
    <default class="solid"><geom rgba="0.06 0.07 0.08 0"/></default>
    <default class="vault_drawn"><geom material="vault" contype="0" conaffinity="0" group="2"/></default>
    <default class="board_drawn"><geom material="board" contype="0" conaffinity="0" group="2"/></default>
    <default class="orange"><geom material="orange" contype="0" conaffinity="0" group="2"/></default>
    <default class="seam"><geom material="seam" contype="0" conaffinity="0" group="2"/></default>
    <default class="frame"><geom material="dark" contype="0" conaffinity="0" group="2"/></default>
    <default class="glass"><geom material="glass" contype="0" conaffinity="0" group="2"/></default>
    <default class="leaf"><geom material="leaf" contype="0" conaffinity="0" group="2"/></default>
    <default class="limit"><geom rgba="0 0 0 0" contype="0" conaffinity="0" group="2"/></default>
    <default class="wall"><geom material="wall"/></default>
  </default>

  <worldbody>
    <light name="overhead" pos="0 0 12" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>
    <camera name="top" pos="0 -0.3 22" fovy="35"/>
    <camera name="persp" pos="10 11 9" xyaxes="-1 0.91 0 -0.45 -0.5 1" fovy="45"/>
"""


def document(walls):
    hx, hy = HALF
    rows = build()
    rows.add("<!-- Where the floor is taken to end; not drawn. -->")
    for name, x, y, sx, sy in (("line_east", hx, 0, 0.025, hy), ("line_west", -hx, 0, 0.025, hy), ("line_north", 0, hy, hx, 0.025), ("line_south", 0, -hy, hx, 0.025)):
        rows.add(f'<geom name="{rows.name(name)}" class="limit" type="box" size="{n(sx, sy, 0.001)}" pos="{n(x, y, 0.001)}"/>')
    if walls:
        rows.add("<!-- Four walls 2 m high, 1.0 m beyond the limits; the one in the south stands behind the real one. -->")
        for name, x, y, sx, sy in (("wall_east", hx + 1.05, 0, 0.05, hy + 1.1), ("wall_west", -hx - 1.05, 0, 0.05, hy + 1.1),
                                   ("wall_north", 0, hy + 1.05, hx + 1.1, 0.05), ("wall_south", 0, -hy - 1.05, hx + 1.1, 0.05)):
            rows.add(f'<geom name="{rows.name(name)}" class="wall" type="box" size="{n(sx, sy, 1.0)}" pos="{n(x, y, 1.0)}"/>')
    text = HEAD.replace("@@FLOOR@@", FLOOR_NOTE).replace("@@READINGS@@", str(FIT["readings"])).replace("@@PICTURES@@", str(PICTURES)).replace("@@LOOSE@@", str(FIT["loose_readings"]))
    text = text.replace("@@MODEL@@", "wct_meetup13" + ("_walls" if walls else ""))
    text += f'    <geom name="floor" type="plane" size="{n(hx + 4, hy + 4)} 0.1" material="floor"/>\n'
    text += "\n".join(rows.rows) + "\n"
    text += "    <!-- The chaser starts on the open floor in the south, facing north; the evader at one of the eight places. -->\n"
    text += f'    <site name="spawn_chaser" pos="{n(*CHASER)} 0" size="0.03" rgba="1 0.3 0.2 0"/>\n'
    for k, (x, y) in enumerate(EVADERS, 1):
        text += f'    <site name="evader_start_{k}" pos="{n(x, y)} 0" size="0.03" rgba="0.2 0.4 1 0"/>\n'
    return text + "  </worldbody>\n</mujoco>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare the files with what would be written")
    args = parser.parse_args()
    bad = 0
    for name, walls in (("wct_meetup13.xml", False), ("wct_meetup13_walls.xml", True)):
        text = document(walls)
        if args.check:
            if not (HERE / name).exists() or (HERE / name).read_text() != text:
                print(f"{name} is not what this script writes")
                bad += 1
        else:
            (HERE / name).write_text(text)
            print(f"wrote {name}: {text.count('<geom name=')} geoms")
    if args.check:
        print(f"make_meetup13 --check: {'FAIL' if bad else 'PASS'} ({sum(1 for k in V if '.' in k and not k.startswith(('cam_', 'lens')))} numbers of the fit)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
