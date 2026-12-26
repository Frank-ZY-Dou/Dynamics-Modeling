#!/usr/bin/env python3
"""Write wct_2021.xml and wct_2021_walls.xml: the arena of World Chase Tag's Backyard Flight Club, 2021.

    python arena/make_wct2021.py            # writes both files beside this script
    python arena/make_wct2021.py --check    # compares them with what it would write; exit status 1 if they differ

World Chase Tag's video of the event is the source, "[BYFC] - 1v1 Parkour Tag Finals" (youtu.be/hYAtiX-8p80), at
3840 x 2160: a small camera on a pole follows the players a good 3 m above the ground, on every side of the arena, and a
camera on a stand films along the ground.  No drawing of this arena is public.  748 pixels read one by one in 23 frames are
fitted together by arena/measure/views.py (median miss 9.5 pixels, 2 cm at the thing); the readings are
arena/measure/wct2021_readings.py, the numbers of the fit wct2021_readings.fit.json.  This script takes its numbers from
that file, rounded to the centimetre, and moves them to the middle of the floor.

  Scale.  One length is taken from outside the pictures: the square tables are 1.07 m wide.  With it the kit's other
  parts come out as the 12 m Quad's drawings give them (see the readings): good to about 2 per cent.
  Accuracy.  Boards 2 to 3 cm, tubes about 5 cm.  Two frames that the fit never saw are foretold to 2.6 and 5.9 cm in the
  median, 17 cm at worst (a corner of the west cage).
  All 25 boards and nearly all tubes are fitted from two directions or more.  Marked below: [ONE] read in one direction
  only, on a part whose place is known; [EST] not in view.
  Boards stand turned by up to 11 degrees, as they did.  The ground is a lawn, level to a few centimetres; here it is flat.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIT = json.loads((HERE / "measure" / "wct2021_readings.fit.json").read_text())
V = {**FIT["fixed"], **FIT["values"]}

MIDDLE = (1.50, 0.10)                # the arena's middle in the readings' frame, whose origin is the middle of the west table
HALF = (6.50, 5.80)                  # half the floor: 13.0 m west to east, 11.6 m south to north [EST: a rectangle round the
#                                      structures; 1 m beyond it, in the south, stands the hedge, in the north the public]
THIN = 0.009                         # half the thickness of a board
TUBE = 0.024                         # radius of the scaffold tube, 48 mm
INSET = 0.035                        # a leg's middle inside the board's edge
STRUT_W = (0.14, -1.88)              # the west strut's foot from its head: the direction is read, the length is the other strut's [EST]

CHASER = (0.20, -4.20)               # in the arena's frame: on the open lawn in the south, just north of the row, facing north
EVADERS = [(-5.6, 0.6), (-3.9, 4.6), (-2.9, -0.9), (-0.2, 3.1), (0.3, 5.3), (5.6, 4.4), (5.6, 1.8), (-5.7, 2.6)]
FLOOR_NOTE = ("Its centre can be on 63.2 m2 of lawn in one piece: from the chaser's start in the south past the\n"
              "  west table, round the north side and down to the arena's east edge, 32 m from end to end; there is a way in under the west\n"
              "  tower.  The rest is closed to it by bars and struts at knee to chest height: the two corners in the south (6.7 and 6.2 m2)\n"
              "  and pockets between the parts.  The evader's places are 5 to 26 m away on foot (humanoid/terrain.py, which takes a\n"
              "  turned board as a box along the axes, up to 10 cm larger).")


def n(*values):
    return " ".join(f"{round(v, 4) + 0.0:g}" for v in values)


def v(name):
    """A number of the fit, to the centimetre."""
    return round(V[name], 2)


def arena(p):
    """From the readings' frame to the arena's."""
    return (p[0] - MIDDLE[0], p[1] - MIDDLE[1], *p[2:])


class Board:
    """A board of the fit: its middle, the turn of its long side, its sides, and the height of its top at a place."""

    def __init__(self, name):
        self.name = name
        self.x, self.y, self.long, self.wide = (v(f"{name}.{k}") for k in ("x", "y", "long", "wide"))
        self.turn = round(V[f"{name}.turn"], 3)
        self.north = abs(math.sin(self.turn)) > 0.7            # the long side runs from south to north
        self.ends = {k: v(f"{name}.{k}") for k in ("top", "zn", "zs", "ze", "zw") if f"{name}.{k}" in V}

    def level(self, end=None):
        """One height for a board that is level but was read at both ends: that of an end, or the mean."""
        self.ends = {"top": self.ends[end] if end else round(sum(self.ends.values()) / len(self.ends), 2)}
        return self

    def top(self, a, b):
        if "top" in self.ends:
            return self.ends["top"]
        first, last = (self.ends["zs"], self.ends["zn"]) if "zn" in self.ends else (self.ends["zw"], self.ends["ze"])
        along = a if ("zn" in self.ends) == self.north else b      # b grows to the north on a board that lies east-west
        return first + (last - first) * (along + 1) / 2

    def at(self, a, b, z=None):
        """The point (a, b) of the board, each from -1 to 1, at its top or at a height given."""
        c, s = math.cos(self.turn), math.sin(self.turn)
        a_, b_ = a * self.long / 2, b * self.wide / 2
        return (self.x + a_ * c - b_ * s, self.y + a_ * s + b_ * c, self.top(a, b) if z is None else z)

    def leg(self, corner, z=None):
        """The place of a leg, named by the compass, at a height."""
        ew, ns = (-1 if "w" in corner else 1), (-1 if "s" in corner else 1)
        a, b = (ns, -ew) if self.north else (ew, ns)
        return self.at(a * (1 - 2 * INSET / self.long), b * (1 - 2 * INSET / self.wide), z)


class Rows:
    def __init__(self):
        self.rows, self.seen = [], set()

    def add(self, text):
        self.rows.append("    " + text)

    def name(self, name):
        assert name not in self.seen, name
        self.seen.add(name)
        return name

    def tube(self, name, a, b, kind="tube"):
        """A scaffold tube, black, or plain galvanized steel (kind "steel") where the pictures show one."""
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="capsule" size="{n(TUBE)}" fromto="{n(*arena(a), *arena(b))}"/>')

    def post(self, name, p, top=None, kind="tube"):
        """An upright tube from the floor to a height (to p's own without one)."""
        self.tube(name, (p[0], p[1], TUBE), (p[0], p[1], p[2] if top is None else top), kind)

    def slab(self, name, kind, corners, lift=0.0):
        """A flat board given by three corners: its first, the one along its long side, the one along its wide side."""
        o, p, q = corners
        x, y = [p[i] - o[i] for i in range(3)], [q[i] - o[i] for i in range(3)]
        lx, ly = math.hypot(*x), math.hypot(*y)
        x, y = [c / lx for c in x], [c / ly for c in y]
        up = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
        middle = [(p[i] + q[i]) / 2 + up[i] * (lift - THIN) for i in range(3)]
        flat = abs(up[2] - 1) < 1e-9 and abs(math.degrees(math.atan2(x[1], x[0])) % 90) < 1e-6
        frame = "" if flat and abs(x[0] - 1) < 1e-9 else f' xyaxes="{n(*x, *y)}"'
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n(lx / 2, ly / 2, THIN)}" pos="{n(*arena(middle))}"{frame}/>')

    def board(self, name, board, kind="board", legs="sw se nw ne", rims=True):
        """A board 18 mm thick with a tube under each long edge and legs at the corners named."""
        self.slab(f"{name}_top", kind, (board.at(-1, -1), board.at(1, -1), board.at(-1, 1)))
        under = 2 * THIN + TUBE
        if rims:
            for tag, b in (("a", -1), ("b", 1)):
                b *= 1 - 2 * INSET / board.wide
                p, q = (board.at(a * (1 - 2 * INSET / board.long), b) for a in (-1, 1))
                self.tube(f"{name}_rim_{tag}", (*p[:2], p[2] - under), (*q[:2], q[2] - under))
        for corner in legs.split():
            p = board.leg(corner)
            self.post(f"{name}_leg_{corner}", p, p[2] - under)


def build():
    r = Rows()
    b = {k[:-5]: Board(k[:-5]) for k in V if k.endswith(".long")}
    for name in ("bar_s", "bar_n", "arm"):                     # their near ends are read best
        b[name].level("ze")
    b["beam_s"].level()
    under = 2 * THIN + TUBE
    point = lambda name, z: (v(f"{name}.x"), v(f"{name}.y"), v(f"{name}.{z}") if isinstance(z, str) else z)
    part = lambda p, q, k: tuple(p[i] + k * (q[i] - p[i]) for i in range(3))

    r.add("<!-- Middle: two square tables with a board between them; behind them two towers, a rail from each down to a table, and on "
          "the two rails the sloping board; a bar between the towers; a hand rail along the east table's south side. -->")
    r.board("table_w", b["table_w"])
    r.board("table_e", b["table_e"])
    r.board("plank", b["plank"], legs="")
    for side, corner in (("w", "se"), ("e", "sw")):
        tower = b[f"tower_{side}"]
        r.board(f"tower_{side}", tower)
        for end, z in (("s", v(f"tower_{side}.cs")), ("n", v(f"tower_{side}.cn"))):      # a cross bar between the two legs of an end
            r.tube(f"tower_{side}_cross_{end}", tower.leg(end + "w", z), tower.leg(end + "e", z))
        p = tower.leg(corner)
        r.tube(f"rail_{side}", (*p[:2], p[2] - under), point(f"rail_{side}", "z"))
    tower = b["tower_e"]
    r.tube("tower_e_rail_1", tower.leg("se", v("tower_e.cs")), tower.leg("ne", v("tower_e.cn")))
    r.tube("tower_e_rail_2", tower.leg("se", v("tower_e.rail")), tower.leg("ne", v("tower_e.rail")))
    p = tower.leg("sw")
    r.tube("brace", tower.leg("sw", v("tower_e.cs")), part((*p[:2], p[2] - under), point("rail_e", "z"), 0.76))      # [ONE: where it meets the rail]
    s = b["board"]
    r.slab("board_top", "panel", (s.at(-1, -1), s.at(1, -1), s.at(-1, 1)))
    r.tube("tie", b["tower_w"].leg("ne", v("tie.w")), tower.leg("nw", v("tie.e")))
    r.post("hand_post_w", point("k1", "top"))
    r.post("hand_post_e", point("k2", "top"))
    r.tube("hand_rail", point("k1", "top"), point("k2", "top"))

    r.add("<!-- North-west: a platform in a cage of four posts, two of them high; a pole from the cage down to the west table, and a "
          "board from it up to the west tower. -->")
    r.board("deck_w", b["deck_w"])
    for tag, post, corner in (("sw", "cap", "ca"), ("nw", "cbp", "cb"), ("ne", "ccp", "cc"), ("se", "cdp", "cd")):
        r.post(f"cage_w_post_{tag}", point(post, v(f"{corner}.top")))
    tops, mids = [point(n, "top") for n in ("ca", "cb", "cc", "cd")], [point(f"{n}p", v(f"{n}.mid")) for n in ("ca", "cb", "cc", "cd")]
    for k, (p, q) in enumerate(((tops[0], tops[1]), (tops[1], tops[2]), (tops[2], tops[3]), (tops[3], tops[0]),
                                (mids[1], mids[2]), (mids[2], mids[3]), (mids[3], mids[0])), 1):
        r.tube(f"cage_w_rail_{k}", p, q)
    for k, share in enumerate((0.285, 0.60), 1):               # two short uprights between the rails of the north side
        r.tube(f"cage_w_upright_{k}", part(mids[1], mids[2], share), part(tops[1], tops[2], share), "steel")
    r.tube("pole", mids[3], point("pole", "z"))
    r.board("ramp_w", b["ramp_w"], "beam", legs="")

    r.add("<!-- North-east: a lower board beside the east tower and a board from that tower down to the east; a platform in a cage with "
          "two high posts on its east side; a bar from the east table's leg up to that cage. -->")
    r.board("shelf", b["shelf"], "beam", legs="se ne")
    ramp = b["ramp_e"]
    r.board("ramp_e", ramp, "beam", legs="")
    for tag, side in (("s", -1), ("n", 1)):                    # its trestle, seven tenths of the way down
        p = ramp.at(0.4, side * (1 - 2 * INSET / ramp.wide))    # [ONE]
        r.post(f"ramp_e_leg_{tag}", p, p[2] - under)
    r.board("deck_e", b["deck_e"])
    for tag, name in (("sw", "d1"), ("se", "d2"), ("ne", "d3")):
        r.post(f"cage_e_post_{tag}", point(name, "top"))
    p = b["shelf"].leg("se")
    r.tube("cage_e_rail_w", (*p[:2], p[2] - under), point("d1", "top"))
    r.tube("cage_e_rail_s", point("d1", "top"), point("d2", "rail"))
    for k, z in enumerate(("top", "mid", "low"), 1):           # three rails on the east side, and a short upright between two of them
        r.tube(f"cage_e_rail_{k}", point("d3", z), point("d2", z))
    r.tube("cage_e_upright", part(point("d3", "mid"), point("d2", "mid"), 0.22), part(point("d3", "top"), point("d2", "top"), 0.22))
    r.tube("cage_e_stub", (v("stub.x"), v("stub.y"), b["deck_e"].ends["top"]), point("stub", "top"), "steel")
    r.tube("cage_e_rail_n", point("stub", "top"), point("d3", "mid"), "steel")
    r.tube("bar_e", *((v(f"bar_e.x{k}"), v(f"bar_e.y{k}"), v(f"bar_e.z{k}")) for k in (1, 2)))

    r.add("<!-- South-east: a beam from the east table to the south, a high short board with a post beside it, a low platform, the high "
          "beam with its rails and a board from it to the east, and a table by the hedge. -->")
    r.board("beam_s", b["beam_s"], "beam", legs="")            # it lies on the high short board's legs and the hand rail's post
    r.board("stool", b["stool"], "beam")
    r.post("mast", point("mast", "top"))
    for k, z in enumerate((0.36, 0.97), 1):                    # two couplers from it to the board's leg [ONE]
        r.tube(f"mast_bar_{k}", b["stool"].leg("sw", z), point("mast", z))
    r.board("deck_s", b["deck_s"])
    high = b["high"]
    r.board("high", high, "beam")
    for k, side in ((1, "w"), (2, "e"), (3, "w"), (4, "w")):
        r.tube(f"high_rung_{k}", high.leg("s" + side, v(f"high.r{k}")), high.leg("n" + side, v(f"high.r{k}")))
    r.tube("high_cross", high.leg("nw", v("high.cn")), high.leg("ne", v("high.cn")))
    arm = b["arm"]
    r.board("arm", arm, "beam", legs="")
    for tag, a, bar in (("w", -0.95, 0.75), ("e", 0.57, 0.50)):  # a trestle against the high beam, another a fifth of the way in from the free end [ONE]
        south, north = (arm.at(a, side * (1 - 2 * INSET / arm.wide)) for side in (-1, 1))
        r.post(f"arm_leg_{tag}s", south, south[2] - under)
        r.post(f"arm_leg_{tag}n", north, north[2] - under)
        r.tube(f"arm_bar_{tag}", (*south[:2], bar), (*north[:2], bar))
    r.board("table_s", b["table_s"])

    r.add("<!-- South: the row of three beams along the hedge, the middle one lower and hung between the others; a hoop on each end of the "
          "row and a strut from there to the ground. -->")
    w, m, e = b["hedge_w"], b["hedge_m"], b["hedge_e"]
    r.board("hedge_w", w, "beam")
    r.board("hedge_m", m, "beam", legs="")
    r.board("hedge_e", e, "beam", legs="sw nw")
    hoops = {"w": ((v("g.x"), v("g2.y"), v("g.top")), (v("g.x"), v("g1.y"), v("g.top"))),
             "e": ((v("e.x"), v("e2.y"), v("e.top")), (v("e.x"), v("e1.y"), v("e.top")))}
    for tag, ends in hoops.items():
        for end, p in zip("sn", ends):
            r.post(f"hoop_{tag}_post_{end}", p)
        r.tube(f"hoop_{tag}_bar", *ends)
    r.tube("hoop_e_cross", (v("e.x"), v("e2.y"), v("e.bar")), (v("e.x"), v("e1.y"), v("e.bar")))
    r.tube("hoop_e_link", (v("e.x"), v("e1.y"), v("e.bar")), b["table_s"].leg("sw", v("e.bar")))
    r.tube("strut_e", (v("e.x"), v("e2.y"), v("strut_e.z")), (v("strut_e.x"), v("strut_e.y"), TUBE))
    p = point("strut_w", "z")
    r.tube("strut_w", p, (p[0] + STRUT_W[0], p[1] + STRUT_W[1], TUBE))

    r.add("<!-- South-west: a table with a board from it up to the row, a platform with a light frame on its west side, a rail along its "
          "north side and a strut from there up to that board; in the west two parallel boards with a frame across their east ends, and "
          "a low bar from there to the table. -->")
    r.board("table_m", b["table_m"])
    r.board("link", b["link"], "beam", legs="")
    r.board("deck_sw", b["deck_sw"])
    f1, f2 = ([point(name, z) for z in ("top", "mid", "low")] for name in ("f1", "f2"))
    r.post("frame_post_n", f1[0], kind="steel")
    r.post("frame_post_s", f2[0], kind="steel")
    for k, (p, q) in enumerate(zip(f1, f2), 1):
        r.tube(f"frame_rail_{k}", p, q, "steel")
    r.tube("frame_upright", part(f1[2], f2[2], 0.5), part(f1[1], f2[1], 0.5))
    r.post("deck_sw_post", point("f3", "top"))
    r.tube("deck_sw_rail", point("f1", "rail"), point("f3", "top"))
    r.tube("strut_m", *((v(f"strut_m.x{k}"), v(f"strut_m.y{k}"), v(f"strut_m.z{k}")) for k in (1, 2)))
    r.board("bar_s", b["bar_s"], "beam")
    r.board("bar_n", b["bar_n"], "beam")
    r.tube("bars_rail_w", b["bar_s"].leg("nw", 0.70), b["bar_n"].leg("sw", 0.70))      # between their west ends [ONE: its height
    #                                                                                   from the frame at 185.0 s and the check frame at 410.7 s]
    x = round((V["h1.x"] + V["h2.x"]) / 2, 2)
    for tag, name in (("s", "h1"), ("n", "h2")):
        r.post(f"gate_post_{tag}", (x, v(f"{name}.y"), round((V["h1.top"] + V["h2.top"]) / 2, 2)))
    for k, z in enumerate(("top", "mid", "low"), 1):
        height = round((V[f"h1.{z}"] + V[f"h2.{z}"]) / 2, 2)
        r.tube(f"gate_rail_{k}", (x, v("h1.y"), height), (x, v("h2.y"), height))
    r.tube("low_bar", b["bar_s"].leg("se", v("low.w")), b["table_m"].leg("nw", v("low.e")))

    r.add("<!-- The sheets that hang on the tables' and platforms' sides, as paint without their prints: they tell the parts apart in "
          "a picture. -->")
    for name, side, colour in (("table_w", "s", "white"), ("table_e", "s", "white"), ("deck_e", "s", "white"),
                               ("deck_w", "s", "dark"), ("table_m", "e", "dark"), ("table_s", "e", "dark")):
        t = b[name]
        end = (side == "s") == t.north                         # on one of the two short sides, or on a long one
        place = (lambda f, z: t.at(-1.003 if side == "s" else 1.003, f, z)) if end else (lambda f, z: t.at(f, -1.003, z))
        o, p, q = place(-0.86, 0.12), place(0.86, 0.12), place(-0.86, t.ends["top"] - 0.09)
        middle = [(p[i] + q[i]) / 2 for i in range(3)]
        r.add(f'<geom name="{r.name("print_" + name)}" class="{colour}" type="box" '
              f'size="{n(math.hypot(p[0] - o[0], p[1] - o[1]) / 2, 0.002, (q[2] - o[2]) / 2)}" '
              f'pos="{n(*arena(middle))}" euler="0 0 {n(math.degrees(math.atan2(p[1] - o[1], p[0] - o[0])))}"/>')
    return r


HEAD = """<!--
  The arena of World Chase Tag's Backyard Flight Club, 2021, metric MuJoCo MJCF.  WRITTEN BY make_wct2021.py: change that,
  not this.

  Frame: origin = middle of the floor, +x = east, +y = north (the house's side; the hedge is in the south), +z = up, metres
  and degrees.  The garden's own bearings are not known.

  Source: World Chase Tag's video of the event, "[BYFC] - 1v1 Parkour Tag Finals" (youtu.be/hYAtiX-8p80), at 3840 x 2160:
  748 pixels read one by one in 23 frames, from above and along the ground, fitted together (arena/measure/).  Boards are
  good to 2 or 3 cm, tubes to about 5 cm; make_wct2021.py marks what was read in one direction only and what is estimated.
  Scale: from the kit, whose parts the 12 m Quad's drawings give.
  Build: dark boards on black scaffold tubes with clamp fittings, some tubes plain galvanized steel, on a lawn.
  Not modelled: the fittings, low bars between a part's own legs, the sheets' prints, the slope of the lawn, the garden.
  No line marked where the arena ended: the four geoms line_* say where this file takes it to end and are not drawn.

  FOR A ROBOT THAT ONLY WALKS.  @@FLOOR@@
-->
<mujoco model="wct_2021">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1600" offheight="1200"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.68 0.85" rgb2="0.85 0.90 0.95" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.33 0.42 0.22" rgb2="0.30 0.39 0.20" width="512" height="512"/>
    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.0"/>
    <material name="wood" rgba="0.20 0.22 0.25 1" specular="0.2" shininess="0.2"/>
    <material name="beam" rgba="0.17 0.19 0.22 1" specular="0.2" shininess="0.2"/>
    <material name="banner" rgba="0.36 0.38 0.41 1" specular="0.05" shininess="0.05"/>
    <material name="tube" rgba="0.06 0.06 0.07 1" specular="0.4" shininess="0.4"/>
    <material name="galvanized" rgba="0.60 0.62 0.64 1" specular="0.4" shininess="0.4"/>
    <material name="print_white" rgba="0.90 0.90 0.88 1"/>
    <material name="print_dark" rgba="0.05 0.05 0.06 1"/>
    <material name="wall" rgba="0.6 0.75 0.9 0.12"/>
  </asset>

  <default>
    <default class="board"><geom material="wood"/></default>
    <default class="panel"><geom material="banner"/></default>
    <default class="beam"><geom material="beam"/></default>
    <default class="tube"><geom material="tube"/></default>
    <default class="steel"><geom material="galvanized"/></default>
    <default class="white"><geom material="print_white" contype="0" conaffinity="0" group="2"/></default>
    <default class="dark"><geom material="print_dark" contype="0" conaffinity="0" group="2"/></default>
    <default class="limit"><geom rgba="0 0 0 0" contype="0" conaffinity="0" group="2"/></default>
    <default class="wall"><geom material="wall"/></default>
  </default>

  <worldbody>
    <light name="overhead" pos="0 0 12" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>
    <camera name="top" pos="0 -0.3 24" fovy="40"/>
    <camera name="persp" pos="12 -13 10" xyaxes="1 1 0 -8 8 20" fovy="45"/>
"""


def document(walls):
    hx, hy = HALF
    rows = build()
    rows.add("<!-- Where the floor is taken to end; not drawn. -->")
    for name, x, y, sx, sy in (("line_east", hx, 0, 0.025, hy), ("line_west", -hx, 0, 0.025, hy), ("line_north", 0, hy, hx, 0.025), ("line_south", 0, -hy, hx, 0.025)):
        rows.add(f'<geom name="{rows.name(name)}" class="limit" type="box" size="{n(sx, sy, 0.001)}" pos="{n(x, y, 0.001)}"/>')
    if walls:
        rows.add("<!-- Four walls 2 m high, 1.0 m beyond the limits. -->")
        for name, x, y, sx, sy in (("wall_east", hx + 1.05, 0, 0.05, hy + 1.1), ("wall_west", -hx - 1.05, 0, 0.05, hy + 1.1),
                                   ("wall_north", 0, hy + 1.05, hx + 1.1, 0.05), ("wall_south", 0, -hy - 1.05, hx + 1.1, 0.05)):
            rows.add(f'<geom name="{rows.name(name)}" class="wall" type="box" size="{n(sx, sy, 1.0)}" pos="{n(x, y, 1.0)}"/>')
    text = HEAD.replace("@@FLOOR@@", FLOOR_NOTE)
    text += f'    <geom name="floor" type="plane" size="{n(hx + 4, hy + 4)} 0.1" material="floor"/>\n'
    text += "\n".join(rows.rows) + "\n"
    text += "    <!-- The chaser starts on the open lawn, facing north; the evader at one of the eight places. -->\n"
    text += f'    <site name="spawn_chaser" pos="{n(*CHASER)} 0.8" size="0.03" rgba="1 0.3 0.2 0"/>\n'
    for k, (x, y) in enumerate(EVADERS, 1):
        text += f'    <site name="evader_start_{k}" pos="{n(x, y)} 0.8" size="0.03" rgba="0.2 0.4 1 0"/>\n'
    return text + "  </worldbody>\n</mujoco>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare the files with what would be written")
    args = parser.parse_args()
    bad = 0
    for name, walls in (("wct_2021.xml", False), ("wct_2021_walls.xml", True)):
        text = document(walls)
        if args.check:
            if not (HERE / name).exists() or (HERE / name).read_text() != text:
                print(f"{name} is not what this script writes")
                bad += 1
        else:
            (HERE / name).write_text(text)
            print(f"wrote {name}: {text.count('<geom name=')} geoms")
    if args.check:
        print(f"make_wct2021 --check: {'FAIL' if bad else 'PASS'} ({sum(1 for k in V if '.' in k and not k.startswith('cam_'))} numbers of the fit)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
