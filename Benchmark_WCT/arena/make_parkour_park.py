#!/usr/bin/env python3
"""Write parkour_park.xml and parkour_park_walls.xml, the parkour park of this folder.

    python arena/make_parkour_park.py            writes the two files beside this script
    python arena/make_parkour_park.py --check    writes nothing; fails unless the two files are what it would write

The arena is Lappset's example area "Parkour S" (13 m by 10 m).  Every size of a product comes from the maker's data
sheet of that product; where each product stands and how it is turned was read off the small plan on page 20 of the
maker's brochure "Lappset Parkour Solutions" (see PLACES below and the header of the file this writes).  This script
is the record of how the numbers of the file follow from those two; the file itself is what a game reads.  It needs
only Python's standard library.
"""
import math
import sys
from pathlib import Path

M = 1.11                 # Cloxx module: ball centre to ball centre (precision bar 1310 mm = 1110 + one 200 mm ball)
TUBE = 0.03              # tube radius (the bar of the precision bar tops at 170 mm with its ball centre at 140 mm)
BALL = 0.10              # ball radius (200 mm in the sheets' drawings)
RUNG = 0.017             # the rungs of the monkey bars are thinner than the frame; their size is not in the sheet
FOOT = 0.10              # height of the ball at the foot of a post
Z1, Z2, Z3 = 0.62, 1.405, 2.19          # Spider Cage S: tube axes under the platforms of 650 and 1435 mm, and the top (2290 mm)
ZT = 1.73                # Gibbonswing S: axis of the monkey bars (total height 1830 mm, free fall height 1760 mm)
THIN = 0.009             # half the thickness of a panel (18 mm; the sheets do not give it)

# Where the products stand: metres, origin at the middle of the area, +x east (the 13 m side), +y north.
# Read off the brochure's plan (925 x 718 pixels for 13 m x 10 m at 400 dpi, about 1.4 cm a pixel, a blurred picture):
# the joints of each product were located, and the product's own geometry was laid through them.
PLACES = {
    "spider_cage": ((3.03, 2.08), -31.5),        # its corner joint (where the three cells meet); turn of the two-cell side
    "tic_tac_cube": ((0.08, -0.87), 0.0),        # its middle; the hexagon's corners at 4 degrees and every 60 from there
    "gibbonswing": ((-3.475, -1.095), -75.0),    # middle of the monkey bars; direction of the bars' long side
    "vault_rails": ((2.54, -1.56), -114.0),      # the corner post; direction of the long rail
    "precision_bar_a": ((-1.39, 3.49), -146.9),  # first ball; direction of the bar (this one carries the extra part)
    "precision_bar_b": ((-1.0226, 3.0728), -112.5),
    "precision_bar_c": ((0.237, 2.9795), -140.3),
    "precision_ball_1": ((-3.47, 1.34), 0.0),
    "precision_ball_2": ((0.15, 1.70), 0.0),
    "precision_ball_3": ((4.7, 3.5), 0.0),       # the yellow one: not to be seen on the plan; from the perspective picture
    "info_sign": ((4.665, -4.205), 0.0),         # its west post; the board runs east
}
# Paint on the safety surface, from the same plan: (x, y) of 13 dots and (x, y, length, direction) of 22 dashes.
DOTS = [(-5.78, -0.86), (-4.66, -1.87), (-3.37, 3.10), (-2.28, -0.72), (-1.61, -3.52), (-1.31, 0.20), (-1.04, 0.99),
        (0.34, 4.06), (0.43, -3.00), (0.72, 2.26), (1.52, -2.33), (2.35, -3.39), (2.91, -2.47)]
DASHES = [(-6.18, 2.34, 0.97, 104.3), (-4.88, 2.64, 0.97, 103.7), (-4.22, 2.77, 0.97, 105.6), (-5.47, 0.19, 0.96, 104.9),
          (-4.93, 0.28, 1.04, 104.0), (-5.17, -1.44, 0.97, 51.7), (-3.92, 1.85, 1.06, 28.9), (-3.93, 0.57, 0.98, 15.7),
          (-2.93, -2.79, 1.00, 13.7), (-2.82, -3.17, 0.97, 13.5), (-2.90, -3.91, 0.92, 161.4), (-1.58, -0.69, 0.92, 85.2),
          (-1.18, -0.73, 0.91, 89.4), (-1.12, -2.57, 0.94, 147.2), (-0.76, -2.15, 0.98, 145.6), (3.30, -1.12, 1.03, 156.6),
          (3.46, -0.70, 0.95, 157.4), (3.53, -0.30, 1.02, 155.9), (-0.71, 3.89, 0.97, 36.0), (0.87, 3.54, 1.02, 44.0),
          (-1.72, 1.36, 0.95, 67.4)]
COLOURS = {"hpl_grey": "0.26 0.27 0.29", "hpl_yellow": "0.95 0.78 0.10", "hpl_black": "0.07 0.07 0.08"}
HALF = (6.5, 5.0)
CHASER = (0.0, -4.5)
EVADERS = [(-5.5, 3.8), (-0.5, 4.2), (2.0, 4.0), (5.6, 1.0), (5.5, -2.0), (1.8, 0.2), (-5.6, 0.2), (-5.8, -3.6), (5.8, 4.2), (-2.4, 1.5)]


def n(*values):
    return " ".join(f"{round(v, 5):g}" for v in values)


class Body:
    """The lines of one product, in its own frame."""

    def __init__(self, name, short):
        (x, y), turn = PLACES[name]
        self.short, self.rows = short, [f'    <body name="{name}" pos="{n(x, y, 0)}"' + (f' euler="0 0 {n(turn)}"' if turn else "") + ">"]
        self.count = {}

    def name(self, kind):
        self.count[kind] = self.count.get(kind, 0) + 1
        return f"{self.short}_{kind}_{self.count[kind]}"

    def tube(self, a, b, radius=TUBE, kind="tube"):
        self.rows.append(f'      <geom name="{self.name(kind)}" class="cloxx" type="capsule" size="{n(radius)}" fromto="{n(*a, *b)}"/>')

    def post(self, x, y, top, low=TUBE):
        self.tube((x, y, low), (x, y, top), kind="post")

    def ball(self, x, y, z, radius=BALL, material=None):
        self.rows.append(f'      <geom name="{self.name("ball")}" class="ball" type="sphere" size="{n(radius)}" pos="{n(x, y, z)}"'
                         + (f' material="{material}"' if material else "") + "/>")

    def panel(self, kind, centre, half, material, tiles=(1, 1), axes=None):
        """A panel: what is drawn is one box that nothing collides with; what is solid are `tiles` boxes in its place that
        are not drawn.  half: half sizes along the panel's own first and second axis, and half its thickness."""
        frame = f' xyaxes="{n(*axes[0], *axes[1])}"' if axes else ""
        e1, e2 = axes if axes else ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self.rows.append(f'      <geom name="{self.short}_{kind}" class="drawn" material="{material}" type="box" size="{n(*half)}" pos="{n(*centre)}"{frame}/>')
        a, b = tiles
        for i in range(a):
            for j in range(b):
                s, t = half[0] * (2 * i + 1 - a) / a, half[1] * (2 * j + 1 - b) / b
                at = [centre[k] + s * e1[k] + t * e2[k] for k in range(3)]
                self.rows.append(f'      <geom name="{self.short}_{kind}_solid_{i * b + j + 1}" class="solid" rgba="{COLOURS[material]} 0" type="box" '
                                 f'size="{n(half[0] / a, half[1] / b, half[2])}" pos="{n(*at)}"{frame}/>')

    def note(self, words):
        self.rows.append(f"      <!-- {words} -->")

    def end(self):
        return self.rows + ["    </body>"]


def spider_cage():
    b = Body("spider_cage", "cage")
    b.note("Spider Cage S, 220520: three cells of 1.11 m in an L, 2420 x 2420 x 2290 mm; platforms at 650 and 1435 mm, a wall, hanging bars.")
    b.note("Joints: a1 a2 a3 along the two-cell side, b1 b2 b3 one module to its right, c2 c3 one module to its left; the body's origin is a2.")
    joint = {"a1": (-M, 0), "a2": (0, 0), "a3": (M, 0), "b1": (-M, -M), "b2": (0, -M), "b3": (M, -M), "c2": (0, M), "c3": (M, M)}
    low = ("a1", "b1")                                         # the two outer posts of the low platform end under it
    for name, (x, y) in joint.items():
        b.post(x, y, Z1 if name in low else Z3)
        for z in (FOOT, Z1) if name in low else (FOOT, Z1, Z2, Z3):
            b.ball(x, y, z)

    def bar(p, q, z):
        b.tube((*joint[p], z), (*joint[q], z))
    for p, q in (("a2", "c2"), ("c2", "c3"), ("c3", "a3"), ("a2", "a3"), ("a2", "b2"), ("b2", "b3"), ("b3", "a3")):
        bar(p, q, Z3)                                          # the top frame over the open cell and the high platform
    for p, q in (("a2", "a3"), ("a3", "b3"), ("b3", "b2"), ("b2", "a2"), ("c2", "c3")):
        bar(p, q, Z2)                                          # the frame of the high platform, and a hanging bar
    for p, q in (("a1", "a2"), ("a2", "b2"), ("b2", "b1"), ("b1", "a1"), ("c2", "c3")):
        bar(p, q, Z1)                                          # the frame of the low platform, and a hanging bar
    edge = M / 2 - TUBE                                        # a panel ends at the tubes round it
    b.panel("platform_low", (-M / 2, -M / 2, Z1 + TUBE - THIN), (edge, edge, THIN), "hpl_grey", (5, 5))
    b.panel("platform_high", (M / 2, -M / 2, Z2 + TUBE - THIN), (edge, edge, THIN), "hpl_yellow")
    b.panel("board", (M / 2, -M, (Z1 + Z2) / 2), (edge, (Z2 - Z1) / 2 - TUBE, THIN), "hpl_black", (5, 1), ((1, 0, 0), (0, 0, 1)))
    return b.end()


def tic_tac_cube():
    b = Body("tic_tac_cube", "cube")
    b.note("Tic-Tac Cube M, 220531: a cube of 1.11 m on one corner, 2420 x 2400 x 2190 mm, panels on its three upper faces, three legs.")
    low, ring = 0.17, M * math.sqrt(2.0 / 3.0)                 # ball centre of the lowest corner (its top corner ends at 2190 mm)
    rise = M / math.sqrt(3.0)

    def corner(angle, z, radius=ring):
        return (radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle)), z)
    bottom, top = (0.0, 0.0, low), (0.0, 0.0, low + 3 * rise)
    lower = [corner(64 + 120 * k, low + rise) for k in range(3)]
    upper = [corner(124 + 120 * k, low + 2 * rise) for k in range(3)]
    b.tube((0, 0, TUBE), bottom, kind="foot")
    for k in range(3):
        b.tube(bottom, lower[k], kind="edge")
        b.tube(top, upper[k], kind="edge")
        b.tube(lower[k], upper[k], kind="edge")
        b.tube(lower[k], upper[k - 1], kind="edge")
    for p in (bottom, top, *lower, *upper):
        b.ball(*p)
    for k in range(3):                                         # the face that holds the top corner, lower[k] and the upper corners beside it
        e1 = [(upper[k - 1][i] - top[i]) / M for i in range(3)]
        e2 = [(upper[k][i] - top[i]) / M for i in range(3)]
        centre = [top[i] + (e1[i] + e2[i]) * M / 2 for i in range(3)]
        b.panel(f"face_{k + 1}", centre, (M / 2 - TUBE, M / 2 - TUBE, THIN), "hpl_yellow" if k == 0 else "hpl_grey", (3, 3), (e1, e2))
    for k in range(3):                                         # a leg from each upper corner, out and down to the ground 1.5 m from the middle
        angle = 124 + 120 * k
        way = [upper[k], corner(angle, 1.33, 1.25), corner(angle, 0.95, 1.44), corner(angle, 0.024, 1.50)]
        for p, q in zip(way, way[1:]):
            b.tube(p, q, 0.024, kind="leg")
    return b.end()


def gibbonswing():
    b = Body("gibbonswing", "gib")
    b.note("Gibbonswing S, 220510: monkey bars 2.22 m long and 1.11 m wide at 1.73 m, four curved supports, 4630 x 3520 x 1830 mm.")
    corners = {(-1, -1): (-1, 0), (-1, 1): (0, 1), (1, -1): (0, -1), (1, 1): (1, 0)}       # corner of the bars: where its support goes
    for (i, j), (dx, dy) in corners.items():
        x, y = i * M, j * M / 2
        b.post(x, y, ZT)
        for z in (FOOT, Z1, ZT):
            b.ball(x, y, z)
        fx, fy = x + dx * M, y + dy * M
        b.post(fx, fy, Z1)
        for z in (FOOT, Z1):
            b.ball(fx, fy, z)
        b.tube((x, y, Z1), (fx, fy, Z1), kind="brace")
        arc = [(x + dx * M * math.sin(math.radians(a)), y + dy * M * math.sin(math.radians(a)), Z1 + M * math.cos(math.radians(a)))
               for a in range(0, 91, 18)]                      # a quarter circle of one module from the bars down to the outer joint
        for p, q in zip(arc, arc[1:]):
            b.tube(p, q, kind="arc")
    for j in (-1, 1):
        b.tube((-M, j * M / 2, ZT), (M, j * M / 2, ZT), kind="rail")
    for i in (-1, 1):
        b.tube((i * M, -M / 2, ZT), (i * M, M / 2, ZT), kind="rail")
    for k in range(1, 7):
        x = -M + 2 * M * k / 7
        b.tube((x, -M / 2, ZT), (x, M / 2, ZT), RUNG, kind="rung")
    return b.end()


def vault_rails():
    b = Body("vault_rails", "vault")
    b.note("Vault Rails S, 220547: two rails at 650 mm in an L, 2410 x 1310 x 720 mm; three posts.")
    for x, y in ((0, 0), (2 * M, 0), (0, M)):
        b.post(x, y, Z1)
        for z in (FOOT, Z1):
            b.ball(x, y, z)
    b.tube((0, 0, Z1), (2 * M, 0, Z1), kind="rail")
    b.tube((0, 0, Z1), (0, M, Z1), kind="rail")
    return b.end()


def precision_bar(letter, extra):
    b = Body(f"precision_bar_{letter}", f"bar_{letter}")
    b.note("Precision Bar, 220540: 1310 x 200 x 240 mm, the bar's top at 170 mm" + (", with a Precision Bar Extra, 220539 (1170 mm)." if extra else "."))
    stops = [0.0, M] + ([M + 1.07] if extra else [])
    for x in stops:
        b.post(x, 0, 0.14)
        b.ball(x, 0, 0.14)
    b.tube((0, 0, 0.14), (stops[-1], 0, 0.14), kind="bar")
    return b.end()


def precision_ball(k, material):
    b = Body(f"precision_ball_{k}", f"pball_{k}")
    b.note("Precision Ball, 220501 (yellow) and 220502 (grey): 450 mm across, its top at 540 mm.")
    b.tube((0, 0, 0.04), (0, 0, 0.12), 0.04, kind="stem")
    b.ball(0, 0, 0.315, 0.225, material)
    return b.end()


def info_sign():
    b = Body("info_sign", "sign")
    b.note("Info Sign, 220590: 1310 x 200 x 1880 mm, a board between two posts.")
    for x in (0, M):
        b.post(x, 0, 1.78)
        b.ball(x, 0, 1.78)
    b.tube((0, 0, 1.78), (M, 0, 1.78), kind="bar")
    b.panel("board", (M / 2, 0, 1.27), (0.475, 0.45, THIN), "hpl_grey", (1, 1), ((1, 0, 0), (0, 0, 1)))
    b.rows.append(f'      <geom name="sign_poster" class="drawn" material="mark" type="box" size="0.3 0.27 0.0005" pos="{n(M / 2, THIN + 0.0005, 1.33)}" xyaxes="1 0 0 0 0 1"/>')
    return b.end()


HEADER = """<!--
  parkour_park.xml: a parkour park as an arena, metres.

  What it is in the world: "Parkour S", an example area of the playground maker Lappset (Rovaniemi, Finland) for its
  Cloxx parkour equipment: a safety surface of 13 m by 10 m with a climbing frame, a cube on its corner, monkey bars,
  vault rails, three balance bars, three balls and a sign.  Here two robots play this benchmark's chase on it.  None of
  it is climbed: a robot goes round the frames, between their posts, and under the monkey bars.

  Where the numbers come from (read 2026-12-22):
  - The area, 13 m by 10 m: Lappset's data sheet of the area, webapi.lappset.com/server/api/v1/en/pdf/220591.
  - Every product's size, and what it consists of: the data sheet of that product at the same address (220520 Spider
    Cage S, 220531 Tic-Tac Cube M, 220510 Gibbonswing S, 220547 Vault Rails S, 220540 Precision Bar, 220539 Precision
    Bar Extra, 220502 Precision Ball, 220590 Info Sign), each with a top view and a side view in millimetres.  From
    them: balls of 200 mm on tubes of 60 mm, 1.11 m from ball to ball; rails and the low platform at 650 mm, the high
    platform at 1435 mm, the cage's top at 2290 mm, the monkey bars at 1830 mm, a ball of 450 mm with its top at 540 mm
    (220501 is the same ball in yellow, by the table on page 33 of the brochure below).
  - Where each product stands and how it is turned: the plan on page 20 of the maker's brochure "Lappset Parkour
    Solutions" (premierplaysolutions.co.uk/brochure/LAPPSET_PARKOUR_SOLUTIONS_EN.pdf).  It is a small, blurred picture
    with no measures, about 1.4 cm of the area to a pixel: the joints of one product lie 1.10 to 1.19 m apart on it
    where the sheets say 1.11 m.  So places are good to about 0.3 m and turns to a few degrees.  The white dots and
    dashes painted on the surface are from the same plan.
  What is not from a drawing, and is our reading: which sides of the cage carry bars; the legs of the cube (three, to
  the ground 1.5 m from its middle, as its top view shows them); panels 18 mm thick; the place of the yellow ball, which
  cannot be seen on a yellow plan and is taken from the brochure's perspective picture (to about a metre); that the two
  joints in the south-east corner are the info sign.  The brochure's list names the Spider Cage M for this area; its
  plan, and the height of 2290 mm in the area's data sheet, show the Spider Cage S, which is what stands here.  The
  area is outdoors in the world; the pictures of this repository show it in the hall of the other arenas.

  Frame: origin at the middle of the area, +x east, +y north, +z up; the area's edges at x = ±6.5 and y = ±5, drawn as
  lines.  Every product is a body; its geoms are in its own frame, so the numbers in a body are the product's own.
  Tubes are capsules and balls are spheres, both solid.  A panel is written twice: one box of class `drawn`, which is
  what pictures show and nothing collides with, and in the same place boxes of class `solid`, not drawn (alpha 0),
  which are what a robot meets and what its depth camera sees.  A turned panel is solid in several small boxes because
  the floor map of humanoid/terrain.py takes every box as large as its bounding box along the world's axes.
  The surface, its lines and its paint are visual only, at most 2 mm thick: the robots stand on the floor plane.
  spawn_chaser: where the chaser starts, on the floor near the middle of the south edge, facing north.
  evader_start_0 to 9: the places an evader may start from (humanoid/game.py takes those at least 4 m from the chaser).
  Contact settings, light and cameras are those of wct_quad.xml.  Written by make_parkour_park.py of this folder,
  which holds the places read off the plan.
-->
<mujoco model="parkour_park">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1600" offheight="1200"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.30 0.36" rgb2="0.05 0.05 0.08" width="256" height="256"/>
    <!-- 1 m checker squares: a 2 x 2 checker repeated every 2 m. -->
    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.89 0.90" rgb2="0.82 0.83 0.85" width="512" height="512"/>
    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.03"/>
    <material name="line" rgba="0.30 0.30 0.32 1"/>
    <!-- Colours as in the maker's pictures: galvanized tubes, black balls, panels in dark grey and yellow, a yellow
         safety surface with white paint.  Colours only: the data sheets offer the panels in grey or yellow. -->
    <material name="galvanized" rgba="0.60 0.62 0.64 1" specular="0.4" shininess="0.4"/>
    <material name="ball" rgba="0.09 0.09 0.10 1" specular="0.1" shininess="0.1"/>
    <material name="ball_yellow" rgba="0.93 0.76 0.08 1" specular="0.1" shininess="0.1"/>
    <material name="hpl_grey" rgba="0.26 0.27 0.29 1" specular="0.05" shininess="0.05"/>
    <material name="hpl_yellow" rgba="0.95 0.78 0.10 1" specular="0.05" shininess="0.05"/>
    <material name="hpl_black" rgba="0.07 0.07 0.08 1" specular="0.05" shininess="0.05"/>
    <material name="surface" rgba="0.93 0.72 0.08 1" specular="0.05" shininess="0.05"/>
    <material name="mark" rgba="0.93 0.93 0.90 1"/>
  </asset>

  <default>
    <!-- Contact: stiffer than MuJoCo's default (solref 0.02 1), as in wct_quad.xml.  timeconst 0.005 respects MuJoCo's
         limit of at least 2 x timestep (0.002).  Geoms added later without a class (probes, placeholders, robots)
         inherit this root default. -->
    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>
    <default class="cloxx"><geom material="galvanized"/></default>
    <default class="ball"><geom material="ball"/></default>
    <default class="solid"><geom/></default>
    <default class="drawn"><geom contype="0" conaffinity="0" group="2"/></default>
    <default class="marking"><geom material="line" contype="0" conaffinity="0" group="2"/></default>
  </default>

  <worldbody>
    <light name="overhead" pos="0 0 14.5" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>

    <camera name="top" pos="0 -0.3 23.9" fovy="40"/>
    <camera name="persp" pos="15.1 -15.1 11.9" xyaxes="1 1 0 -10.4 10.4 28" fovy="45"/>
    <camera name="chaser_view" pos="0 -6.8 2.4" xyaxes="1 0 0 0 1.6 7.8" fovy="70"/>

    <geom name="floor" type="plane" size="15.5 15.5 0.1" material="floor"/>

    <!-- The safety surface: 1.5 mm of colour, visual only; its edges as lines; the paint on it. -->
"""


def files():
    """{file name: its text}."""
    rows = [HEADER.rstrip("\n")]
    rows.append(f'    <geom name="mat_surface" class="marking" material="surface" type="box" size="{n(HALF[0], HALF[1], 0.00075)}" pos="0 0 0.00075"/>')
    for name, size, pos in (("line_south", (HALF[0] + 0.025, 0.025), (0, -HALF[1])), ("line_north", (HALF[0] + 0.025, 0.025), (0, HALF[1])),
                            ("line_west", (0.025, HALF[1] + 0.025), (-HALF[0], 0)), ("line_east", (0.025, HALF[1] + 0.025), (HALF[0], 0))):
        rows.append(f'    <geom name="{name}" class="marking" type="box" size="{n(*size, 0.001)}" pos="{n(*pos, 0.001)}"/>')
    for k, (x, y) in enumerate(DOTS):
        rows.append(f'    <geom name="line_dot_{k + 1}" class="marking" material="mark" type="cylinder" size="0.15 0.001" pos="{n(x, y, 0.001)}"/>')
    for k, (x, y, length, turn) in enumerate(DASHES):
        rows.append(f'    <geom name="line_dash_{k + 1}" class="marking" material="mark" type="box" size="{n(length / 2, 0.04, 0.001)}" '
                    f'pos="{n(x, y, 0.001)}" euler="0 0 {n(turn)}"/>')
    rows.append("")
    for part in (spider_cage(), tic_tac_cube(), gibbonswing(), vault_rails(), precision_bar("a", True), precision_bar("b", False),
                 precision_bar("c", False), precision_ball(1, None), precision_ball(2, None), precision_ball(3, "ball_yellow"), info_sign()):
        rows += part + [""]
    rows.append(f'    <site name="spawn_chaser" pos="{n(*CHASER, 0)}" size="0.15" rgba="0.9 0.1 0.1 0.8"/>')
    rows.append(f'    <site name="spawn_evader" pos="{n(*EVADERS[0], 0)}" size="0.15" rgba="0.1 0.3 0.9 0.8"/>')
    for k, (x, y) in enumerate(EVADERS):
        rows.append(f'    <site name="evader_start_{k}" pos="{n(x, y, 0)}" size="0.10" rgba="0.1 0.3 0.9 0.4"/>')
    rows += ['    <site name="quad_center" pos="0 0 0" size="0.05" rgba="1 1 1 0.5"/>', "  </worldbody>", "</mujoco>", ""]
    park = "\n".join(rows)
    x, y = HALF[0] + 1.0, HALF[1] + 1.0
    walls = f"""<mujoco model="parkour_park_walls">
  <!-- parkour_park.xml with walls on every side, as arena/wct_quad_walls.xml has them: robots cannot leave, and films show
       nothing of the walls.  Inner faces 1.0 m beyond the area's edges, at x = ±{n(x)} and y = ±{n(y)}; 2 m high, 0.1 m
       thick boxes in body `walls`, in the terrain group, so robots see them in their depth images and collide with
       them.  The area's own edges are its boundary; touching a wall is no fault. -->
  <include file="parkour_park.xml"/>
  <worldbody>
    <body name="walls">
      <geom name="wall_n" type="box" size="{n(x + 0.15)} 0.05 1.0" pos="0 {n(y + 0.05)} 1.0" rgba="0.5 0.5 0.5 0"/>
      <geom name="wall_s" type="box" size="{n(x + 0.15)} 0.05 1.0" pos="0 {n(-y - 0.05)} 1.0" rgba="0.5 0.5 0.5 0"/>
      <geom name="wall_e" type="box" size="0.05 {n(y + 0.15)} 1.0" pos="{n(x + 0.05)} 0 1.0" rgba="0.5 0.5 0.5 0"/>
      <geom name="wall_w" type="box" size="0.05 {n(y + 0.15)} 1.0" pos="{n(-x - 0.05)} 0 1.0" rgba="0.5 0.5 0.5 0"/>
    </body>
  </worldbody>
</mujoco>
"""
    return {"parkour_park.xml": park, "parkour_park_walls.xml": walls}


def main():
    here, wrong = Path(__file__).resolve().parent, []
    for name, text in files().items():
        if "--check" in sys.argv[1:]:
            if not (here / name).is_file() or (here / name).read_text() != text:
                wrong.append(name)
        else:
            (here / name).write_text(text)
            print(f"wrote {here / name}: {text.count(chr(10))} lines")
    if wrong:
        sys.exit(f"not what this script writes: {', '.join(wrong)}")
    if "--check" in sys.argv[1:]:
        print("parkour_park.xml and parkour_park_walls.xml are what this script writes")


if __name__ == "__main__":
    main()
