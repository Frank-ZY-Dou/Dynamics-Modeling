#!/usr/bin/env python3
"""Write wct_2016.xml and wct_2016_walls.xml: the arena of the first Chase Tag championship, "The Storror Chase Off"
(Trinity Buoy Wharf, London, 18 December 2016).

    python arena/make_wct2016.py            writes the two files beside this script
    python arena/make_wct2016.py --check    writes nothing; fails unless the two files are what it would write and the
                                            numbers below are those of the fit, to the centimetre

World Chase Tag drew this arena itself, as a plan without measures, in "Explanation of Team Chase-Off rules"
(youtu.be/_xxfFsWpTuQ, November 2016): that drawing says what stands where.  The measures come from the event's
footage on World Chase Tag's own channel: pixels read one by one in seven frames from four camera places (the camera high
behind the start, a hand-held one low in the south-west, another low in the south-east, and a long lens in the
south-west corner that looks across the arena), fitted together with arena/measure/views.py.  The readings are arena/measure/wct2016_readings.py, the numbers of the fit
wct2016_readings.fit.json: 120 readings fit the cameras and the middle of the arena (median miss 5.5 pixels), 55
more place the rest with the cameras held.  The numbers below are those, rounded to the centimetre, in the frame they were measured in;
this script moves them to the middle of the floor.

  Scale.  One length is taken from outside the pictures: the low tables are 1.05 m wide, as the low tables of the same
  kit measured in the arena of 2017.  With it the two long beams whose ends are both in view come out 2.26 and 2.25 m
  (2.21 to 2.26 m in 2017) and the rails 1.20 to 1.25 m (1.17 to 1.20 m).  A man walking in the middle comes out 1.88 m:
  the scale may be a few per cent large.
  Accuracy.  From west to east about 0.1 m.  From south to north 0.2 to 0.3 m: the high camera looks through a long
  lens from 11 m away, and distance along its line of sight rests on the three other cameras.  A check that uses none of
  the readings: a sponsor's print lying flat on a table is foreshortened by the angle of view; its true proportions
  are on the videos' end card; it gives 15.2 +- 1 degrees at the low tables, the fit 14.1.
  [FIT]  fitted from at least two camera places.
  [ONE]  placed from the high camera alone: where its feet stand on the floor, or at a height read over a foot.  The
         east beam was first placed so, and the side view then showed it 0.4 m too far north and 8 cm too low: a foot
         read below a top need not be that top's foot.  The west side has had a second look only from very near (an
         eighth frame, not in the fit), which does not contradict it and cannot test it.
  [EST]  not in view in a frame used, or a height nothing in view fixes: estimated, and said so.
"""
import math
import sys
from pathlib import Path

MIDDLE = (-0.85, -1.60)             # the middle of the floor, in the measuring frame
HALF = (6.75, 6.50)                 # half the floor: 13.5 m west to east, 13.0 m south to north [EST: set by what stands
#                                     nearest each side, as World Chase Tag's drawing frames it; the hall's floor goes on]
TUBE, RAIL, THIN = 0.021, 0.021, 0.009

# Boards on tube frames: name -> (west, east, south, north, top), metres in the measuring frame (x east, y north, the
# origin at the south-west corner of the east low table).
PARTS = {
    "fl_w":  (-5.31, -2.06, -4.87, -4.54, 0.84),    # front line, west beam [ONE; its west end EST: as long as the east beam]
    "fl_c":  (-1.84, -0.41, -5.06, -4.58, 0.62),    # front line, the low centre board hanging between two bars [ONE; height EST]
    "fl_e":  (-0.22, 3.03, -4.87, -4.54, 0.84),     # front line, east beam [ONE]
    "sw":    (-6.64, -4.38, -3.32, -2.50, 0.37),    # the low platform behind the west beam [ONE; its west end EST]
    "w1":    (-7.13, -4.87, -1.58, -1.32, 0.85),    # the two beams on the west side [ONE; w1's west end is out of the frame:
    "w2":    (-7.06, -4.80, -0.03, 0.30, 0.85),     #  as long as w2; w2's height taken as w1's]
    "nw":    (-5.04, -4.09, 1.58, 3.07, 0.57),      # the platform in the north-west [ONE; its height EST: the yellow platform's]
    "low_w": (-2.81, -1.79, 0.00, 0.96, 0.62),      # the two low tables [FIT]
    "low_e": (0.00, 1.05, 0.00, 0.96, 0.62),
    "ye":    (2.05, 3.34, 0.84, 2.48, 0.59),        # the platform with the yellow board, north-east [FIT]
    "e1":    (2.77, 5.02, -2.20, -1.96, 1.06),      # the beam on the east side [FIT: the high camera and the side view]
}
PLATE = (-1.68, -0.60, -8.24, -7.41, 0.19)          # the Starter Plate [EST: 1.08 x 0.83 x 0.19 m and 2.54 m south of the front
#                                                     line, as measured in 2017; a view from above shows it, nothing places it]
BOARD = (-1.82, 0.08, 1.85, 2.23, 1.01, 1.23)       # the sloping board "THE OCHO": west, east, south, north, height of its
#                                                     south edge, of its north edge [FIT]
TOWERS = ((-2.03, -1.66), (0.02, 0.39), 2.85, 4.44, 1.59)   # two long frames on posts behind the board: west and east edges
#                                                     of each, south, north, top; a cap board lies on each [FIT]
RAMP_W = (-4.70, -3.46, -1.36, -0.83, 0.85, -3.84)  # from the east end of w1 down to the east: high x, where its two rails
#                                                     meet the floor, south, north, high z [ONE], where the board ends [EST]
RAMP_E = (4.08, 4.72, -2.20, -3.63, 1.06)           # from e1 down to the south: west, east, high y, where it meets the floor,
#                                                     high z [FIT: the high camera and the side view]
RAILS = {                                           # rails on two posts: (x, south post y, north post y, top)
    "ye_rail_w": (1.91, 0.82, 2.46, 1.22),          # along the yellow platform's west side [FIT]
    "ye_rail_e": (3.51, 0.84, 2.58, 1.25),          # along its east side [FIT]
    "nw_rail":   (-3.83, 1.70, 3.34, 1.20),         # along the north-west platform's east side [FIT: its two elbows, each
}                                                   #  read from the high camera and from the south-west camera]
EAST_RAIL = ((2.84, -2.28), (3.14, -3.95), 0.79)        # a level rail from the south-west leg of e1 south to a post: its north
#                                                     end, its south end, its height [FIT: the high camera and the side view]
NW_FRAME = ((-5.04, 1.58, 1.90), (-5.04, 3.07, 1.90))       # the tall frame on the north-west platform's west side: its two
#                                                     posts [EST: the high camera shows its top bar, 1.8 to 1.9 m up, and a rail
#                                                     slanting from it down to the lower rail; where its posts stand is not read]
POLES = {                                           # slanted rails, poles and bars: from (x, y, z) to (x, y, z)
    "board_rail_w": ((-1.82, 2.85, 1.59), (-1.82, 0.96, 0.62)),     # from each tower down to a low table: the board lies on
    "board_rail_e": ((0.08, 2.85, 1.59), (0.08, 0.96, 0.62)),       #  these two [FIT at both ends]
    "low_bar":      ((-1.79, 0.03, 0.47), (0.00, 0.03, 0.47)),      # the bar between the two low tables [ONE]
    "tower_rail":   ((0.39, 2.85, 1.37), (1.91, 2.46, 0.93)),       # from the east tower to the yellow platform's west rail [ONE]
    "ye_e1_rail":   ((3.51, 0.84, 1.25), (4.99, -2.08, 1.02)),      # from its east rail to the east end of e1 [upper end FIT;
    #                                                                 lower end ONE, from the south-east camera]
    "nw_slant":     ((-5.04, 1.58, 1.90), (-3.83, 1.70, 1.20)),     # from the tall frame down to the lower rail [EST]
    "e1_brace":     ((2.80, -2.08, 1.00), (2.13, -2.16, 0.03)),     # from the west end of e1 to the floor [ONE]
    "fl_brace_w":   ((-5.28, -4.71, 0.78), (-5.28, -6.71, 0.03)),   # from each end of the front line south to the floor [EST:
    "fl_brace_e":   ((3.00, -4.71, 0.78), (3.00, -6.71, 0.03)),     #  World Chase Tag's drawing has them; 2 m long, as in 2017]
    "w1_brace":     ((-5.65, -1.45, 0.78), (-7.11, -2.31, 0.03)),   # under w1, down to the floor to the south-west [EST]
}
# The chaser starts on the floor in front of the Starter Plate; the evader at one of these places, each at least 4 m
# of walking away.  Arena frame (the middle of the floor at 0, 0).
CHASER = (-0.28, -4.95)
EVADERS = [(-5.6, -3.4), (5.6, -3.6), (-2.9, 2.2), (-0.3, 0.6), (2.6, 0.3), (-5.4, 5.2), (0.0, 5.6), (5.4, 3.6)]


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
        z, inset = top - 2 * THIN - TUBE, 0.03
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

    def tilted(self, name, kind, west, east, south, north, z_first, z_second, along, lift=0.0):
        """A board 18 mm thick whose height changes along x (from west to east) or along y (from south to north)."""
        (w, s), (e, nn) = arena(west, south), arena(east, north)
        if along == "x":
            length = math.hypot(e - w, z_second - z_first)
            size, euler = (length / 2, (nn - s) / 2, THIN), (0, -math.degrees(math.atan2(z_second - z_first, e - w)), 0)
        else:
            length = math.hypot(nn - s, z_second - z_first)
            size, euler = ((e - w) / 2, length / 2, THIN), (math.degrees(math.atan2(z_second - z_first, nn - s)), 0, 0)
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n(*size)}" '
                 f'pos="{n((w + e) / 2, (s + nn) / 2, (z_first + z_second) / 2 - THIN + lift)}" euler="{n(*euler)}"/>')

    def mark(self, name, colour, west, east, south, north, top):
        """A sponsor's print on a board: paint, 2 mm thick, nothing to touch."""
        (w, s), (e, nn) = arena(west, south), arena(east, north)
        self.add(f'<geom name="{self.name(name)}" class="{colour}" type="box" size="{n((e - w) / 2, (nn - s) / 2, 0.001)}" '
                 f'pos="{n((w + e) / 2, (s + nn) / 2, top + 0.001)}"/>')


def build():
    r = Rows()
    r.add("<!-- The front line: two beams and, hanging between them on two bars, a lower board; a pole from each end south to the floor. -->")
    for name in ("fl_w", "fl_e"):
        r.board(name, "beam", *PARTS[name])
    w, e, s, nn, top = PARTS["fl_c"]
    r.board("fl_c", "beam", w, e, s, nn, top, legs=False)
    for tag, y in (("s", PARTS["fl_w"][2] + 0.03), ("n", PARTS["fl_w"][3] - 0.03)):
        r.tube(f"fl_c_bar_{tag}", (PARTS["fl_w"][1] - 0.03, y, top - 2 * THIN - TUBE), (PARTS["fl_e"][0] + 0.03, y, top - 2 * THIN - TUBE))
    w, e, s, nn, top = PLATE
    r.add(f"<!-- Starter Plate {e - w:.2f} x {nn - s:.2f} m, top {top:.2f} m, on the south side. -->")
    r.box("sp_body", "board", w, e, s, nn, 0.0, top)
    r.add("<!-- West: a low platform behind the front line's west beam; two beams, and from the east end of the southern one a ramp "
          "down to the east; the platform of the north-west with a rail on its east side and a tall frame on its west side. -->")
    r.board("sw", "board", *PARTS["sw"])
    r.board("w1", "beam", *PARTS["w1"])
    r.board("w2", "beam", *PARTS["w2"])
    hi, foot, s, nn, z, end = RAMP_W
    drop = z * (end - hi) / (foot - hi)                                        # how far the board's lower edge is below its upper
    r.tilted("ramp_w_top", "board", hi, end, s, nn, z, z - drop, "x")
    for tag, y in (("s", s + TUBE), ("n", nn - TUBE)):
        r.tube(f"ramp_w_rail_{tag}", (hi, y, z - 2 * THIN - TUBE), (foot, y, TUBE))
    r.board("nw", "board", *PARTS["nw"])
    for tag, (x, y, top) in zip(("s", "n"), NW_FRAME):
        r.post(f"nw_tall_{tag}", x, y, top)
    r.tube("nw_tall_bar", NW_FRAME[0], NW_FRAME[1])
    r.add("<!-- Middle: two low tables joined by a bar; behind them two towers, a cap board on each; from each tower a rail down to a "
          "low table, and on the two rails the sloping board. -->")
    r.board("low_w", "board", *PARTS["low_w"])
    r.board("low_e", "board", *PARTS["low_e"])
    w, e, s, nn, z_s, z_n = BOARD
    r.tilted("board_top", "panel", w, e, s, nn, z_s, z_n, "y", lift=0.03)
    west, east, s, nn, top = TOWERS
    for tag, (w, e) in (("w", west), ("e", east)):
        r.box(f"tower_{tag}_cap", "board", w, e, s, nn, top - 2 * THIN, top)
        for k, (x, y) in enumerate(((w + 0.03, s + 0.03), (e - 0.03, s + 0.03), (w + 0.03, nn - 0.03), (e - 0.03, nn - 0.03)), 1):
            r.post(f"tower_{tag}_post_{k}", x, y, top - 2 * THIN - TUBE)
        for side, x in (("w", w + 0.03), ("e", e - 0.03)):
            r.tube(f"tower_{tag}_bar_{side}", (x, s + 0.03, top - 2 * THIN - TUBE), (x, nn - 0.03, top - 2 * THIN - TUBE))
    r.add("<!-- East: the platform with the yellow board, a rail on each side; the beam on the east side with a ramp from it down to the "
          "south, and a level rail from its west end south to a post. -->")
    r.board("ye", "board", *PARTS["ye"])
    r.board("e1", "beam", *PARTS["e1"])
    w, e, hi, foot, z = RAMP_E
    r.tilted("ramp_e_top", "board", w, e, foot, hi, 2 * THIN, z, "y")
    for tag, x in (("w", w + TUBE), ("e", e - TUBE)):
        r.tube(f"ramp_e_rail_{tag}", (x, hi, z - 2 * THIN - TUBE), (x, foot, TUBE))
    (xn, yn), (xs, ys), top = EAST_RAIL
    r.tube("e1_rail_bar", (xn, yn, top), (xs, ys, top))
    r.post("e1_rail_post", xs, ys, top)
    r.add("<!-- Rails on two posts, then slanted rails, poles and bars. -->")
    for name, (x, s, nn, top) in RAILS.items():
        r.post(f"{name}_post_s", x, s, top)
        r.post(f"{name}_post_n", x, nn, top)
        r.tube(f"{name}_bar", (x, s, top), (x, nn, top))
    for name, (a, b) in POLES.items():
        r.tube(name, a, b)
    r.add("<!-- The sponsors' prints, as paint: they tell the boards apart in a picture. -->")
    w, e, s, nn, top = PARTS["ye"]
    r.mark("print_ye", "yellow", w + 0.22, e - 0.38, s + 0.45, nn - 0.45, top)
    for name in ("low_w", "low_e"):
        w, e, s, nn, top = PARTS[name]
        r.mark(f"print_{name}", "white", (w + e) / 2 - 0.335, (w + e) / 2 + 0.335, s + 0.36, s + 0.70, top)
    for name in ("fl_w", "fl_c", "fl_e"):
        w, e, s, nn, top = PARTS[name]
        r.mark(f"print_{name}", "white", (w + e) / 2 - 0.32, (w + e) / 2 + 0.32, (s + nn) / 2 - 0.10, (s + nn) / 2 + 0.10, top)
    return r


HEADER = """<!--
  The arena of the first Chase Tag championship, "The Storror Chase Off" (Trinity Buoy Wharf, London, 18 December 2016),
  metric MuJoCo MJCF.  WRITTEN BY make_wct2016.py: change that, not this.

  Frame: origin = middle of the floor, +x = east, +y = north (away from the Starter Plate), +z = up, metres and degrees.
  East and west are the camera's right and left behind the start; the hall's own bearings are not known.

  Source: World Chase Tag's own plan of this arena, without measures, in "Explanation of Team Chase-Off rules"
  (youtu.be/_xxfFsWpTuQ), for what stands where; for the measures, the event's footage on World Chase Tag's channel
  ("Chase Tag Championship Final: Evasion Compilation", youtu.be/COJKU8s2pMw; "Chase Tag Championships - Highlights 2",
  youtu.be/syj1OCHD7jc): pixels read one by one in seven frames from four camera places and fitted together;
  make_wct2016.py names every number.
    [FIT]  fitted from at least two camera places: the two low tables, the sloping board, the two towers, the platform
           with the yellow board and its rails, the rail of the north-west, the east beam with its ramp and its rail.
    [ONE]  placed from the high camera alone, by its feet on the floor or a height read over a foot: the front line, the
           beams and the ramp of the west side, the platforms of the south-west and north-west.
    [EST]  not in view in a frame used, or a height nothing fixes: the Starter Plate (taken as measured in 2017), the far
           ends of three boards, the tall frame in the north-west, three brace poles, where the floor ends.
  Scale: the low tables taken 1.05 m wide, as the same kit's low tables measured in 2017; the long beams then come out
  as long as that kit's.  Accuracy: about 0.1 m from west to east, 0.2 to 0.3 m from south to north (the high camera's
  line of sight).  Build: dark boards on dark tubes with light clamp fittings.
  Not modelled: the fittings, the sandbags under the tables, the hall.  No line marked where the arena ended: the four
  geoms line_* say where this file takes it to end and are not drawn.

  FOR A ROBOT THAT ONLY WALKS.  Every board here is lower than the robot is tall, the caps of the two towers excepted,
  so each structure is something to go round.  FLOORNOTE
-->"""


def document(walls, floor_note=""):
    r = build()
    hx, hy = HALF
    lines = [HEADER.replace("FLOORNOTE", floor_note), f'<mujoco model="wct_2016{"_walls" if walls else ""}">',
             '  <compiler angle="degree" autolimits="true"/>', '  <option timestep="0.002" gravity="0 0 -9.81"/>', "",
             "  <visual>", '    <global offwidth="1600" offheight="1200"/>',
             '    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>', "  </visual>", "",
             "  <asset>",
             '    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.30 0.36" rgb2="0.05 0.05 0.08" width="256" height="256"/>',
             '    <texture name="grid" type="2d" builtin="checker" rgb1="0.46 0.43 0.39" rgb2="0.42 0.39 0.36" width="512" height="512"/>',
             '    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.03"/>',
             '    <material name="wood" rgba="0.17 0.18 0.19 1" specular="0.2" shininess="0.2"/>',
             '    <material name="beam" rgba="0.10 0.10 0.11 1" specular="0.2" shininess="0.2"/>',
             '    <material name="banner" rgba="0.42 0.43 0.44 1" specular="0.05" shininess="0.05"/>',
             '    <material name="tube" rgba="0.08 0.08 0.09 1" specular="0.4" shininess="0.4"/>',
             '    <material name="print_white" rgba="0.90 0.90 0.88 1"/>',
             '    <material name="print_yellow" rgba="0.92 0.74 0.16 1"/>',
             '    <material name="wall" rgba="0.6 0.75 0.9 0.12"/>', "  </asset>", "",
             "  <default>",
             '    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>',
             '    <default class="board"><geom material="wood"/></default>',
             '    <default class="panel"><geom material="banner"/></default>',
             '    <default class="beam"><geom material="beam"/></default>',
             '    <default class="tube"><geom material="tube"/></default>',
             '    <default class="white"><geom material="print_white" contype="0" conaffinity="0" group="2"/></default>',
             '    <default class="yellow"><geom material="print_yellow" contype="0" conaffinity="0" group="2"/></default>',
             '    <default class="limit"><geom rgba="0 0 0 0" contype="0" conaffinity="0" group="2"/></default>',
             '    <default class="wall"><geom material="wall"/></default>', "  </default>", "",
             "  <worldbody>",
             '    <light name="overhead" pos="0 0 12" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>',
             '    <camera name="top" pos="0 -0.3 24" fovy="40"/>',
             '    <camera name="persp" pos="12 -13 10" xyaxes="1 1 0 -8 8 20" fovy="45"/>',
             '    <geom name="floor" type="plane" size="15 15 0.1" material="floor"/>',
             f"    <!-- Where the floor of the arena ends: {2 * hx:.1f} m from west to east, {2 * hy:.1f} m from south to north.  Nothing marked it "
             "in the hall, so these four are not drawn; the floor map reads its extent from them. -->"]
    for name, size, pos in (("line_south", (hx, 0.025, 0.001), (0, -hy, 0.001)), ("line_north", (hx, 0.025, 0.001), (0, hy, 0.001)),
                            ("line_west", (0.025, hy, 0.001), (-hx, 0, 0.001)), ("line_east", (0.025, hy, 0.001), (hx, 0, 0.001))):
        lines.append(f'    <geom name="{name}" class="limit" type="box" size="{n(*size)}" pos="{n(*pos)}"/>')
    lines.append("    <!-- Start sites: the chaser on the floor in front of the Starter Plate; the evader's choices on the floor it can reach. -->")
    lines.append(f'    <site name="spawn_chaser" pos="{n(CHASER[0], CHASER[1], 0)}" size="0.15" rgba="0.9 0.1 0.1 0.8"/>')
    for k, (x, y) in enumerate(EVADERS, 1):
        lines.append(f'    <site name="evader_start_{k}" pos="{n(x, y, 0)}" size="0.12" rgba="0.1 0.3 0.9 0.6"/>')
    lines.append('    <site name="quad_center" pos="0 0 0" size="0.05" rgba="1 1 1 0.5"/>')
    lines += r.rows
    if walls:
        dx, dy, h, t = hx + 1.0, hy + 1.0, 1.0, 0.05
        lines.append("    <!-- Four walls 2 m high, 1.0 m beyond the lines, that keep the robots in; touching them is no fault. -->")
        for name, size, pos in (("wall_south", (dx + t, t, h), (0, -dy - t, h)), ("wall_north", (dx + t, t, h), (0, dy + t, h)),
                                ("wall_west", (t, dy + t, h), (-dx - t, 0, h)), ("wall_east", (t, dy + t, h), (dx + t, 0, h))):
            lines.append(f'    <geom name="{name}" class="wall" type="box" size="{n(*size)}" pos="{n(*pos)}"/>')
    lines += ["  </worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


FLOOR_NOTE = ("Its centre can be on 116.2 m2 of floor in one piece, which\n"
              "  reaches all four sides, round both ends of the front line; one pocket of 1.1 m2 is closed to it (between the two low\n"
              "  tables, under the sloping board).  The chaser starts on the floor in front of the Starter Plate; the evader's places\n"
              "  are 7 to 25 m away on foot (humanoid/terrain.py).")


def fitted(v):
    """(number above, what the fit gives for it): v maps the names of measure/wct2016_readings.fit.json to values."""
    mean = lambda *names: sum(v[k] for k in names) / len(names)
    P, pairs = PARTS, []
    pairs += list(zip(P["low_w"], (v["ltL.w"], v["ltL.e"], v["lt.s"], v["lt.n"], v["lt.top"])))
    pairs += list(zip(P["low_e"], (v["ltR.w"], v["ltR.e"], v["lt.s"], v["lt.n"], v["lt.top"])))
    pairs += list(zip(P["ye"], (v["ye.w"], v["ye.e"], v["ye.s"], v["ye.n"], v["ye.top"])))
    pairs += list(zip(P["e1"], (v["e1.w"], v["e1.e"], v["e1.s"], v["e1.n"], v["e1.top"])))
    pairs += list(zip(BOARD, (v["dm.w"], v["dm.e"], v["dm.s"], v["dm.n"], v["dm.zs"], v["dm.zn"])))
    pairs += list(zip(TOWERS[0] + TOWERS[1] + TOWERS[2:], (v["twL.w"], v["twL.e"], v["twR.w"], v["twR.e"], v["tw.s"], v["tw.n"], v["tw.top"])))
    pairs += list(zip(RAILS["ye_rail_w"], (v["yw.x"], v["yw.s"], v["yw.n"], v["yw.top"])))
    pairs += list(zip(RAILS["ye_rail_e"], (v["yr.x"], v["yr.s"], v["yr.n"], v["yr.top"])))
    pairs += list(zip(RAILS["nw_rail"], (mean("nws.x", "nwn.x"), v["nws.y"], v["nwn.y"], v["nwrail.top"])))
    pairs += list(zip(EAST_RAIL[0] + EAST_RAIL[1] + EAST_RAIL[2:], (v["er.xn"], v["er.yn"], v["er.xs"], v["er.ys"], v["er.top"])))
    pairs += list(zip(RAMP_E, (v["re.w"], v["re.e"], v["e1.s"], v["re.foot"], v["e1.top"])))
    length = mean("w2ne.x", "w2se.x") - v["w2nw.x"]
    pairs += list(zip(P["w1"], (mean("w1ne.x", "w1se.x") - length, mean("w1ne.x", "w1se.x"), v["w1se.y"], v["w1ne.y"], v["w1.top"])))
    pairs += list(zip(P["w2"], (v["w2nw.x"], mean("w2ne.x", "w2se.x"), v["w2se.y"], v["w2ne.y"], v["w1.top"])))
    pairs += list(zip(RAMP_W[:5], (mean("rwc.x", "rwd.x"), mean("rwa.x", "rwb.x"), mean("rwc.y", "rwa.y"), mean("rwd.y", "rwb.y"), v["w1.top"])))
    pairs += list(zip(P["sw"], (mean("swne.x", "swse.x") - length, mean("swne.x", "swse.x"), v["swse.y"], v["swne.y"], v["sw.top"])))
    pairs += list(zip(P["nw"], (mean("nwnw.x", "nwsw.x"), mean("nwne.x", "nwse.x"), mean("nwsw.y", "nwse.y"), mean("nwnw.y", "nwne.y"), v["nw.top"])))
    south, north = mean("flEsw.y", "flEsw2.y", "flEse.y"), mean("flEnw.y", "flEnw2.y", "flEne.y")
    east = (mean("flEnw.x", "flEsw.x", "flEnw2.x", "flEsw2.x"), mean("flEne.x", "flEse.x"))
    pairs += list(zip(P["fl_e"], (east[0], east[1], south, north, v["fl.top"])))
    pairs += list(zip(P["fl_w"], (mean("flWne.x", "flWse.x") - (east[1] - east[0]), mean("flWne.x", "flWse.x"), south, north, v["fl.top"])))
    pairs += list(zip(P["fl_c"], (mean("flCnw.x", "flCsw.x"), mean("flCne.x", "flCse.x"), mean("flCsw.y", "flCse.y"), mean("flCnw.y", "flCne.y"), v["flC.top"])))
    pairs += list(zip(POLES["e1_brace"][1][:2], (v["e1b.x"], v["e1b.y"])))
    pairs += list(zip(PLATE[2:4], (south - 3.37, south - 2.54)))
    return pairs


def off_the_fit(here):
    """The numbers above that are not the fit's to the centimetre; None if the fit is not beside this script."""
    import json
    path = here / "measure" / "wct2016_readings.fit.json"
    if not path.exists():
        return None
    fit = json.loads(path.read_text())
    pairs = fitted({**fit["fixed"], **fit["values"]})
    return [f"{number} (fit {value:.3f})" for number, value in pairs if abs(number - value) > 0.0101], len(pairs)


def main():
    here = Path(__file__).resolve().parent
    files = {"wct_2016.xml": document(False, FLOOR_NOTE), "wct_2016_walls.xml": document(True, FLOOR_NOTE)}
    if "--check" in sys.argv[1:]:
        bad = [name for name, text in files.items() if not (here / name).exists() or (here / name).read_text() != text]
        found = off_the_fit(here)
        off, count = found if found else ([], 0)
        print("make_wct2016 --check: " + ("PASS" if not bad and not off else "FAIL: " + ", ".join(bad + off)) +
              ("" if found is None else f" ({count} numbers compared with the fit)"))
        raise SystemExit(1 if bad or off else 0)
    for name, text in files.items():
        (here / name).write_text(text)
        print(f"wrote {name}: {text.count('<geom ')} geoms")


if __name__ == "__main__":
    main()
