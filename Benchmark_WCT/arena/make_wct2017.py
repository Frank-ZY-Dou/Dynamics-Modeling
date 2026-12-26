#!/usr/bin/env python3
"""Write wct_2017.xml and wct_2017_walls.xml: the arena of World Chase Tag 2 (York Hall, London, July 2017).

    python arena/make_wct2017.py            writes the two files beside this script
    python arena/make_wct2017.py --check    writes nothing; fails unless the two files are what it would write and the
                                            numbers below are those of the fit, to the centimetre

No drawing of this arena is public.  It is measured from World Chase Tag's own match videos: pixels read one by one in
seven frames from two camera positions (the camera behind the Starter Plate and the high camera on the north side),
fitted together with arena/measure/views.py.  The readings are arena/measure/wct2017_readings.py, the
numbers of the fit wct2017_readings.fit.json: 262 readings, median miss 4 pixels.  PARTS below holds those numbers,
rounded to the centimetre, in the frame they were measured in; this script moves them to the arena's middle.

  Scale.  One length is taken from outside the pictures: the west beam of the front line is one 8 ft board, 2.44 m.
  With it the east beam comes out 2.43 m and a short beam 1.23 m (a 4 ft board).
  Accuracy.  About 0.1 m near the front line, 0.2 to 0.3 m in the north, where things are seen from one side only.
  [FIT]  fitted from at least two camera positions, or from one with the thing's feet on the floor in view.
  [ONE]  seen from one camera position only, its height taken from the things beside it.
  [EST]  not in view in any frame used: estimated.
"""
import math
import sys
from pathlib import Path

MIDDLE = (0.70, 3.20)               # the middle of the floor inside the border, in the measuring frame
HALF = 6.2                          # half the floor: 12.4 m from border to border [FIT west and south, ONE east, EST north]
TUBE, RAIL, THIN = 0.024, 0.020, 0.009

# Boards on tube frames: name -> (west, east, south, north, top), metres in the measuring frame (x east, y north, the
# origin at the east end of the front line's west beam, on its south edge).
PARTS = {
    "fl_w":   (-2.44, 0.00, 0.00, 0.32, 1.10),      # front line, west beam [FIT]
    "fl_c":   (0.00, 1.69, 0.00, 0.32, 0.85),       # front line, centre beam, lower [FIT]
    "fl_e":   (1.70, 4.13, 0.00, 0.32, 1.11),       # front line, east beam [FIT]
    "fl_x":   (4.31, 5.06, 0.00, 0.38, 1.08),       # the short beam beyond the east end posts [FIT from one position]
    "square": (-3.44, -2.25, 0.37, 1.67, 0.59),     # the table behind the west end [FIT]
    "tray":   (-1.78, -0.43, 2.22, 2.94, 0.84),     # the table the plank leads to [FIT]
    "bench":  (2.87, 3.41, 1.89, 2.71, 0.30),       # the low bench behind the east beam [FIT]
    "east":   (4.58, 6.84, 3.24, 3.56, 1.05),       # the long beam on the east side [FIT]
    "west_s": (-5.17, -2.92, 2.81, 3.14, 0.84),     # the two beams by the west border [FIT]
    "west_n": (-5.13, -2.92, 4.47, 4.76, 0.84),
    "low_w":  (-1.25, -0.20, 4.42, 5.48, 0.57),     # the two low tables [FIT]
    "low_e":  (1.68, 2.73, 4.42, 5.48, 0.57),
    "green":  (3.66, 5.02, 5.61, 6.93, 0.53),       # the platform with the green board, north-east [FIT]
    "back_e": (2.20, 3.43, 6.98, 7.19, 0.96),       # the beam north-west of it [FIT]
    "back_c": (-0.12, 1.93, 6.42, 6.68, 0.90),      # the beam with a banner north of the low tables [ONE]
    "long_e": (2.20, 2.55, 7.19, 9.20, 0.96),       # the long beam running north from back_e [ONE; its north end EST]
    "long_w": (-0.26, 0.21, 7.02, 9.20, 0.95),      # the L of long beams in the north-west [ONE; its north end EST]
    "long_x": (-2.27, -0.26, 7.43, 7.87, 0.95),
    "cage":   (-3.68, -2.48, 6.50, 8.10, 0.53),     # the caged platform with the yellow board, north-west [ONE]
}
PLATE = (0.33, 1.41, -3.37, -2.54, 0.19)            # the Starter Plate [FIT]
PLANK = (-1.09, -0.73, 0.32, 2.22, 1.10, 0.84)      # west, east, south, north, height at the south end, at the north end [FIT]
LOW_PLANK = (-0.20, 1.68, 4.45, 4.77, 0.57)         # the plank between the two low tables [FIT]
HIGH = (-0.05, 1.56, 4.42, 5.17, 1.49, 1.25, 2.00)  # the high table over that plank: west, east, south, north [EST], top,
#                                                     lower edge of the banner on its south face, top of its two high posts [FIT]
RAMP_E = (3.42, 4.61, 2.11, 2.53, 0.33, 0.83)       # from the bench up to the east: low x, high x, south, north, low z, high z [FIT]
RAMP_W = (-2.13, -2.91, 3.59, 4.22, 0.31, 0.80)     # up to the bar that joins the east ends of the west beams [FIT]
RAMP_W_FOOT = -1.71                                 # where its two rails meet the floor [FIT]
CAGE_RAILS = (-3.82, -2.38, 6.30, 8.40, 1.85)       # the cage round the platform: west, east, south, north [ONE]; its top is
#                                                     where the two poles from it begin, the 1.85 m of today's tallest obstacle
POST_X = (-2.41, -0.03, 1.71, 4.08)                 # the posts of the front line [FIT]
END_POST = (4.22, 1.85)                             # the two tall posts at its east end: x, top [FIT from one position]
POLES = {                                           # slanted poles and long rails: from (x, y, z) to (x, y, z)
    "fl_brace_w": ((-2.44, 0.16, 1.05), (-2.39, -2.00, 0.03)),      # from the front line's west end south to the floor [FIT]
    "fl_brace_e": ((4.22, 0.16, 1.10), (4.20, -2.00, 0.03)),        # [EST: as the west one; a frame beside the fit's shows it so]
    "green_pole": ((3.84, 5.61, 1.17), (4.52, 4.87, 0.03)),         # from the green platform's rail to the floor [FIT]
    "high_rail_e": ((1.56, 4.80, 2.00), (3.41, 7.08, 1.17)),        # from the east high post to the post of back_e [FIT]
    "high_rail_w": ((-0.05, 4.80, 2.00), (-2.25, 7.65, 1.20)),      # from the west high post to the end of long_x [ONE]
    "cage_pole": ((-3.82, 6.30, 1.85), (-1.68, 6.88, 0.03)),        # from the cage's south-west post to the floor [ONE]
    "cage_rail": ((-3.82, 8.40, 1.85), (-2.25, 7.65, 1.20)),        # from its north-west post to the end of long_x [ONE]
}
GREEN_RAIL = 1.17                                   # the rail along the green platform's south edge [FIT]
# The chaser starts on the floor in front of the Starter Plate; the evader at one of these places, each at least 4 m
# of walking away.  Arena frame (the middle at 0, 0).
CHASER = (0.17, -5.05)
EVADERS = [(-4.6, -3.6), (-5.2, -1.2), (5.4, -0.6), (0.2, -1.6), (2.4, 0.4), (-1.6, 0.4), (5.2, 1.4), (5.0, 4.6)]


def arena(x, y):
    return round(x - MIDDLE[0], 3), round(y - MIDDLE[1], 3)


def n(*values):
    return " ".join(f"{round(v, 4):g}" for v in values)


class Rows:
    def __init__(self):
        self.rows, self.seen = [], set()

    def add(self, text):
        self.rows.append("    " + text)

    def name(self, name):
        assert name not in self.seen, name
        self.seen.add(name)
        return name

    def box(self, name, kind, west, east, south, north, low, top):
        (w, s), (e, nn) = arena(west, south), arena(east, north)
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n((e - w) / 2, (nn - s) / 2, (top - low) / 2)}" '
                 f'pos="{n((w + e) / 2, (s + nn) / 2, (low + top) / 2)}"/>')

    def tube(self, name, a, b, radius=TUBE):
        (ax, ay), (bx, by) = arena(a[0], a[1]), arena(b[0], b[1])
        self.add(f'<geom name="{self.name(name)}" class="tube" type="capsule" size="{n(radius)}" fromto="{n(ax, ay, a[2], bx, by, b[2])}"/>')

    def post(self, name, x, y, top, radius=TUBE):
        self.tube(name, (x, y, radius), (x, y, top), radius)

    def board(self, name, kind, west, east, south, north, top, legs=True):
        """A board 18 mm thick with a tube under each long edge and a post at each corner."""
        self.box(f"{name}_top", kind, west, east, south, north, top - 2 * THIN, top)
        z, inset = top - 2 * THIN - TUBE, TUBE
        if east - west > north - south:
            self.tube(f"{name}_rim_s", (west + inset, south + inset, z), (east - inset, south + inset, z))
            self.tube(f"{name}_rim_n", (west + inset, north - inset, z), (east - inset, north - inset, z))
        else:
            self.tube(f"{name}_rim_w", (west + inset, south + inset, z), (west + inset, north - inset, z))
            self.tube(f"{name}_rim_e", (east - inset, south + inset, z), (east - inset, north - inset, z))
        if legs:
            for tag, x, y in (("sw", west + inset, south + inset), ("se", east - inset, south + inset),
                              ("nw", west + inset, north - inset), ("ne", east - inset, north - inset)):
                self.post(f"{name}_leg_{tag}", x, y, z)

    def slope(self, name, kind, low_x, high_x, south, north, low_z, high_z):
        """A board 18 mm thick rising along x from (low_x, low_z) to (high_x, high_z)."""
        (lx, s), (hx, nn) = arena(low_x, south), arena(high_x, north)
        length = math.hypot(hx - lx, high_z - low_z)
        angle = -math.degrees(math.atan2(high_z - low_z, hx - lx))            # about +y: positive lowers the +x end
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n(length / 2, (nn - s) / 2, THIN)}" '
                 f'pos="{n((lx + hx) / 2, (s + nn) / 2, (low_z + high_z) / 2 - THIN)}" euler="{n(0, angle, 0)}"/>')


def build():
    r = Rows()
    # the front line
    r.add("<!-- The front line: three beams end to end, the centre one lower, on posts; a short beam beyond two tall posts at the east end; "
          "a slanted pole to the floor at each end. -->")
    for name in ("fl_w", "fl_c", "fl_e", "fl_x"):
        w, e, s, nn, top = PARTS[name]
        r.board(name, "beam", w, e, s, nn, top, legs=name == "fl_x")
    tops = {POST_X[0]: 1.10, POST_X[1]: 1.10, POST_X[2]: 1.11, POST_X[3]: 1.11}
    for k, x in enumerate(POST_X, 1):
        for tag, y in (("s", 0.04), ("n", 0.28)):
            r.post(f"fl_post_{k}{tag}", x, y, tops[x] - 2 * THIN - TUBE)
    x, top = END_POST
    r.post("fl_end_post_s", x, 0.05, top)
    r.post("fl_end_post_n", x, 0.27, top)
    r.tube("fl_end_bar", (x, 0.05, top), (x, 0.27, top))
    # the Starter Plate
    w, e, s, nn, top = PLATE
    r.add(f"<!-- Starter Plate {e - w:.2f} x {nn - s:.2f} m, top {top:.2f} m, on the south border. -->")
    r.box("sp_body", "plate", w, e, s, nn, 0.0, top)
    # tables, beams
    r.add("<!-- West: a table behind the front line's west end; the tray, with a plank up to the west beam; two beams by the border joined "
          "by a bar at their east ends, and a ramp up to that bar. -->")
    for name, kind in (("square", "board"), ("tray", "board"), ("west_s", "beam"), ("west_n", "beam")):
        r.board(name, kind, *PARTS[name])
    w, e, s, nn, z0, z1 = PLANK
    (aw, as_), (ae, an) = arena(w, s), arena(e, nn)
    length = math.hypot(an - as_, z1 - z0)
    r.add(f'<geom name="{r.name("plank_top")}" class="board" type="box" size="{n((ae - aw) / 2, length / 2, THIN)}" '
          f'pos="{n((aw + ae) / 2, (as_ + an) / 2, (z0 + z1) / 2 - THIN)}" euler="{n(math.degrees(math.atan2(z1 - z0, an - as_)), 0, 0)}"/>')
    ws, wn = PARTS["west_s"], PARTS["west_n"]
    r.tube("west_bar", (ws[1] - TUBE, ws[3], ws[4] - 0.04), (wn[1] - TUBE, wn[2], wn[4] - 0.04))
    lo, hi, s, nn, z0, z1 = RAMP_W
    r.slope("ramp_w_top", "board", lo, hi, s, nn, z0, z1)
    for tag, y in (("s", s + TUBE), ("n", nn - TUBE)):
        r.tube(f"ramp_w_rail_{tag}", (hi, y, z1 - 2 * THIN - TUBE), (RAMP_W_FOOT, y, TUBE))
    r.add("<!-- East: a low bench behind the east beam, a ramp from it up to the east, and the long beam on the east side. -->")
    r.board("bench", "board", *PARTS["bench"])
    r.board("east", "beam", *PARTS["east"])
    lo, hi, s, nn, z0, z1 = RAMP_E
    r.slope("ramp_e_top", "board", lo, hi, s, nn, z0, z1)
    for tag, y in (("s", s + TUBE), ("n", nn - TUBE)):
        r.post(f"ramp_e_post_{tag}", hi - TUBE, y, z1 - 2 * THIN - TUBE)
        r.tube(f"ramp_e_rail_{tag}", (lo, y, z0 - 2 * THIN - TUBE), (hi - TUBE, y, z1 - 2 * THIN - TUBE))
    # the middle: two low tables, the plank between them, the high table over the plank with its two high posts
    r.add("<!-- Middle: two low tables joined by a plank; over the plank the high table, a banner on its south face, a high post at "
          "each end, and from each high post a long rail down to the north. -->")
    r.board("low_w", "board", *PARTS["low_w"])
    r.board("low_e", "board", *PARTS["low_e"])
    w, e, s, nn, top = LOW_PLANK
    r.board("low_plank", "board", w, e, s, nn, top, legs=False)
    w, e, s, nn, top, banner, post = HIGH
    r.box("high_top", "board", w, e, s, nn, top - 2 * THIN, top)
    r.box("high_banner", "panel", w, e, s, s + 2 * THIN, banner, top - 2 * THIN)
    for tag, x, y in (("sw", w, s + TUBE), ("se", e, s + TUBE), ("nw", w, nn - TUBE), ("ne", e, nn - TUBE)):
        r.post(f"high_leg_{tag}", x, y, top - 2 * THIN)
    middle = (s + nn) / 2
    for tag, x in (("w", w), ("e", e)):
        r.post(f"high_post_{tag}", x, middle, post)
        r.box(f"high_cap_{tag}", "panel", x - 0.16, x + 0.16, middle - 0.14, middle + 0.14, post, post + 2 * THIN)
    # the north
    r.add("<!-- North: the platform with the green board, a rail along its south edge and a slanted pole from it; the beam beside it and the "
          "long beam north from that; the beam with a banner; the L of two long beams; the caged platform. -->")
    w, e, s, nn, top = PARTS["green"]
    r.board("green", "board", w, e, s, nn, top)
    r.post("green_post_w", w + TUBE, s + TUBE, GREEN_RAIL)
    r.post("green_post_e", e - TUBE, s + TUBE, GREEN_RAIL)
    r.tube("green_rail", (w + TUBE, s + TUBE, GREEN_RAIL), (e - TUBE, s + TUBE, GREEN_RAIL))
    for name in ("back_e", "back_c", "long_e", "long_w", "long_x"):
        r.board(name, "beam", *PARTS[name])
    w, e, s, nn, top = PARTS["back_e"]
    r.post("back_e_post", e - TUBE, (s + nn) / 2, GREEN_RAIL)
    w, e, s, nn, top = PARTS["cage"]
    r.board("cage", "board", w, e, s, nn, top)
    cw, ce, cs, cn, ctop = CAGE_RAILS
    corners = {"sw": (cw, cs), "se": (ce, cs), "ne": (ce, cn), "nw": (cw, cn)}
    for tag, (x, y) in corners.items():
        r.post(f"cage_post_{tag}", x, y, ctop)
    for a, b in (("sw", "se"), ("se", "ne"), ("ne", "nw"), ("nw", "sw")):
        r.tube(f"cage_rail_{a}_{b}", (*corners[a], ctop), (*corners[b], ctop))
    r.tube("cage_mid_w", (cw, cs, 1.0), (cw, cn, 1.0), RAIL)
    r.tube("cage_mid_n", (cw, cn, 1.0), (ce, cn, 1.0), RAIL)
    r.add("<!-- Slanted poles and the two long rails. -->")
    for name, (a, b) in POLES.items():
        r.tube(name, a, b)
    return r


HEADER = """<!--
  The arena of World Chase Tag 2 (York Hall, London, July 2017), metric MuJoCo MJCF.  WRITTEN BY make_wct2017.py:
  change that, not this.

  Frame: origin = middle of the floor inside the border, +x = east, +y = north (away from the Starter Plate), +z = up,
  metres and degrees.  East and west are the camera's right and left behind the Starter Plate; the hall's own
  bearings are not known.

  Source: no drawing of this arena is public.  It is measured from World Chase Tag's own videos of the event
  (youtube.com/@WorldChaseTag: "WCT 2 - Match 2", "Match 3", "Match 4", "WCT 2 - Best Chase Compilation"): pixels
  read one by one in seven frames from two camera positions and fitted together; make_wct2017.py names every number.
    [FIT]  fitted from two camera positions, or from one with the thing's feet on the floor in view.
    [ONE]  seen from one camera position; its height taken from the things beside it.
    [EST]  not in view in any frame used.
  Scale: the west beam of the front line taken as one 8 ft board, 2.44 m.  Accuracy: about 0.1 m near the front
  line, 0.2 to 0.3 m in the north.  Build: boards on galvanized 48 mm tubes with clamp fittings.
  Colours: as the footage of the event shows them, boards that look light under the stage's lights on galvanized
  tubes (materials "painted", "galvanized"); in footage of the qualifiers, in another hall, the same boards look dark.
  Not modelled: the banked border round the floor (flat floor here, the lines are where it begins), banners,
  sandbags under the tables, the fittings, and the plank that lay on the west one of the two long rails from the high
  posts (a tube here).  One frame of the compilation shows the arena without the high table and with a further table
  near the front line's east end: another day's set-up, not this one.

  FOR A ROBOT THAT ONLY WALKS.  Every board here is lower than the robot is tall but the high table's, which stands over
  a plank, so each structure is something to go round.  FLOORNOTE
-->"""


def document(walls, floor_note=""):
    r = build()
    lines = [HEADER.replace("FLOORNOTE", floor_note), f'<mujoco model="wct_2017{"_walls" if walls else ""}">',
             '  <compiler angle="degree" autolimits="true"/>', '  <option timestep="0.002" gravity="0 0 -9.81"/>', "",
             "  <visual>", '    <global offwidth="1600" offheight="1200"/>',
             '    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>', "  </visual>", "",
             "  <asset>",
             '    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.30 0.36" rgb2="0.05 0.05 0.08" width="256" height="256"/>',
             '    <texture name="grid" type="2d" builtin="checker" rgb1="0.30 0.24 0.20" rgb2="0.26 0.21 0.18" width="512" height="512"/>',
             '    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.03"/>',
             '    <material name="painted" rgba="0.60 0.63 0.69 1" specular="0.05" shininess="0.05"/>',
             '    <material name="banner" rgba="0.88 0.88 0.86 1" specular="0.05" shininess="0.05"/>',
             '    <material name="galvanized" rgba="0.72 0.73 0.74 1" specular="0.4" shininess="0.4"/>',
             '    <material name="line" rgba="0.45 0.45 0.47 1"/>',
             '    <material name="wall" rgba="0.6 0.75 0.9 0.12"/>', "  </asset>", "",
             "  <default>",
             '    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>',
             '    <default class="board"><geom material="painted"/></default>',
             '    <default class="panel"><geom material="banner"/></default>',
             '    <default class="beam"><geom material="painted"/></default>',
             '    <default class="tube"><geom material="galvanized"/></default>',
             '    <default class="plate"><geom material="painted"/></default>',
             '    <default class="marking"><geom material="line" contype="0" conaffinity="0" group="2"/></default>',
             '    <default class="wall"><geom material="wall"/></default>', "  </default>", "",
             "  <worldbody>",
             '    <light name="overhead" pos="0 0 12" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>',
             '    <camera name="top" pos="0 -0.3 22" fovy="40"/>',
             '    <camera name="persp" pos="12 -13 10" xyaxes="1 1 0 -8 8 20" fovy="45"/>',
             '    <geom name="floor" type="plane" size="14 14 0.1" material="floor"/>',
             f"    <!-- Where the banked border begins: the floor is {2 * HALF:.1f} m from side to side; visual only. -->"]
    for name, size, pos in (("line_south", (HALF, 0.025, 0.001), (0, -HALF, 0.001)), ("line_north", (HALF, 0.025, 0.001), (0, HALF, 0.001)),
                            ("line_west", (0.025, HALF, 0.001), (-HALF, 0, 0.001)), ("line_east", (0.025, HALF, 0.001), (HALF, 0, 0.001))):
        lines.append(f'    <geom name="{name}" class="marking" type="box" size="{n(*size)}" pos="{n(*pos)}"/>')
    lines.append("    <!-- Start sites: the chaser on the floor in front of the Starter Plate; the evader's choices on the floor it can reach. -->")
    lines.append(f'    <site name="spawn_chaser" pos="{n(CHASER[0], CHASER[1], 0)}" size="0.15" rgba="0.9 0.1 0.1 0.8"/>')
    for k, (x, y) in enumerate(EVADERS, 1):
        lines.append(f'    <site name="evader_start_{k}" pos="{n(x, y, 0)}" size="0.12" rgba="0.1 0.3 0.9 0.6"/>')
    lines.append('    <site name="quad_center" pos="0 0 0" size="0.05" rgba="1 1 1 0.5"/>')
    lines += r.rows
    if walls:
        d, h, t = HALF + 1.0, 1.0, 0.05
        lines.append("    <!-- Four walls 2 m high, 1.0 m beyond the lines, that keep the robots in; touching them is no fault. -->")
        for name, size, pos in (("wall_south", (d + t, t, h), (0, -d - t, h)), ("wall_north", (d + t, t, h), (0, d + t, h)),
                                ("wall_west", (t, d + t, h), (-d - t, 0, h)), ("wall_east", (t, d + t, h), (d + t, 0, h))):
            lines.append(f'    <geom name="{name}" class="wall" type="box" size="{n(*size)}" pos="{n(*pos)}"/>')
    lines += ["  </worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


FLOOR_NOTE = ("Its centre can be on 86.5 m2 of floor in one piece, which\n"
              "  reaches all four sides, round both ends of the front line; three pockets of 2.7, 1.2 and 0.4 m2 are closed to it (between\n"
              "  the two long beams of the north, between the two west beams, beside the plank).  The chaser starts on the floor in\n"
              "  front of the Starter Plate; the evader's places are 7 to 23 m away on foot (humanoid/terrain.py).")


# Which fitted name each number above comes from: (the number, its name in measure/wct2017_readings.fit.json).
def fitted():
    box = lambda part, names: list(zip(PARTS[part], names))
    pairs = []
    for part, names in (("fl_w", ("flL.w", "flL.e", "fl.s", "fl.n", "flL.top")), ("fl_c", ("flC.w", "flC.e", "fl.s", "fl.n", "flC.top")),
                        ("fl_e", ("flR.w", "flR.e", "fl.s", "fl.n", "flR.top")), ("square", ("sq.w", "sq.e", "sq.s", "sq.n", "sq.top")),
                        ("tray", ("tr.w", "tr.e", "tr.s", "tr.n", "tr.top")), ("bench", ("bn.w", "bn.e", "bn.s", "bn.n", "bn.top")),
                        ("east", ("E2.w", "E2.e", "E2.s", "E2.n", "E2.top")), ("west_s", ("w1.w", "w1.e", "w1.s", "w1.n", "w.top")),
                        ("west_n", ("w2.w", "w2.e", "w2.s", "w2.n", "w.top")), ("low_w", ("ltL.w", "ltL.e", "lt.s", "lt.n", "lt.top")),
                        ("low_e", ("ltR.w", "ltR.e", "lt.s", "lt.n", "lt.top")), ("green", ("pr.w", "pr.e", "pr.s", "pr.n", "pr.top")),
                        ("back_e", ("bB.w", "bB.e", "bB.s", "bB.n", "bB.top")), ("back_c", ("bA.w", "bA.e", "bA.s", "bA.n", "bA.top")),
                        ("long_x", ("LE.w", "LN.w", "LE.s", "LE.n", "L.top")), ("cage", ("pl.w", "pl.e", "pl.s", "pl.n", "pr.top"))):
        pairs += box(part, names)
    pairs += [(PARTS["fl_x"][0], "E1.w"), (PARTS["fl_x"][1], "E1.e"), (PARTS["fl_x"][4], "E1.top"),
              (PARTS["long_w"][0], "LN.w"), (PARTS["long_w"][1], "LN.e"), (PARTS["long_w"][2], "LN.s"), (PARTS["long_w"][4], "L.top"),
              (PARTS["long_e"][0], "bB.w"), (PARTS["long_e"][2], "bB.n"), (PARTS["long_e"][4], "bB.top")]
    pairs += list(zip(PLATE, ("sp.w", "sp.e", "sp.s", "sp.n", "sp.top")))
    pairs += [(PLANK[0], "st.w"), (PLANK[1], "st.e"), (PLANK[2], "fl.n"), (PLANK[3], "tr.s"), (PLANK[4], "flL.top"), (PLANK[5], "tr.top")]
    pairs += [(LOW_PLANK[0], "ltL.e"), (LOW_PLANK[1], "ltR.w"), (LOW_PLANK[4], "lt.top")]
    pairs += [(HIGH[0], "ht.w"), (HIGH[1], "ht.e"), (HIGH[2], "lt.s"), (HIGH[4], "ht.top"), (HIGH[5], "ht.ban")]
    pairs += list(zip(RAMP_E, ("rr.lo", "rr.hi", "rr.s", "rr.n", "rr.zlo", "rr.zhi")))
    pairs += list(zip(RAMP_W, ("lr.lo", "lr.hi", "lr.s", "lr.n", "lr.zlo", "lr.zhi"))) + [(RAMP_W_FOOT, "lr.g")]
    pairs += list(zip(POST_X, ("pL.x", "pLC.x", "pCR.x", "pR.x")))
    return pairs


def off_the_fit(here):
    """The numbers above that are not the fit's to the centimetre; None if the fit is not beside this script."""
    import json
    path = here / "measure" / "wct2017_readings.fit.json"
    if not path.exists():
        return None
    fit = json.loads(path.read_text())
    values = {**fit["fixed"], **fit["values"]}
    return [f"{name} {number} (fit {values[name]:.3f})" for number, name in fitted() if abs(number - values[name]) > 0.0101]


def main():
    here = Path(__file__).resolve().parent
    files = {"wct_2017.xml": document(False, FLOOR_NOTE), "wct_2017_walls.xml": document(True, FLOOR_NOTE)}
    if "--check" in sys.argv[1:]:
        bad = [name for name, text in files.items() if not (here / name).exists() or (here / name).read_text() != text]
        off = off_the_fit(here)
        print("make_wct2017 --check: " + ("PASS" if not bad and not off else "FAIL: " + ", ".join(bad + (off or []))) +
              ("" if off is None else f" ({len(fitted())} numbers compared with the fit)"))
        raise SystemExit(1 if bad or off else 0)
    for name, text in files.items():
        (here / name).write_text(text)
        print(f"wrote {name}: {text.count('<geom ')} geoms")


if __name__ == "__main__":
    main()
