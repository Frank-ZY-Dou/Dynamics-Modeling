#!/usr/bin/env python3
"""Write wct_quad8.xml and wct_quad8_walls.xml: World Chase Tag's small arena, the 8 m "Compact Quad".

    python arena/make_quad8.py            writes the two files beside this script
    python arena/make_quad8.py --check    writes nothing; fails unless the two files are what it would write

Source of the layout: the only public drawing of this arena, the "8m QUAD Clearance" top view of World Chase Tag
Americas (americanparkour.com/news/world-chase-tag-americas-offers-new-8-meter-quad/, July 2023), a rendered picture of
855 x 855 pixels.  PIXELS below holds what was read from it; this script turns the readings into metres and is the
record of how every number of the arena file follows from the drawing.  Standard library only.

  Scale.  The official size, 8.1 m x 8.1 m (worldchasetag.com/quad), is the outer square of the drawing, banked border
  included: the licensee asks for a footprint of "31 feet" for this arena and "44 feet" for the 12.1 m one, each "a
  minimum of 4 feet of clearance" more than the arena, and 8.1 m + 4 ft = 30.6 ft, 12.1 m + 4 ft = 43.7 ft.  The outer
  square is 656 pixels, so 81.1 pixels are a metre and the floor inside the border is 7.2 m.
  Perspective.  The picture is rendered from above the arena's middle, so a thing h high lies farther from the middle
  than its foot by the factor H / (H - h).  H = 14.3 m: the tallest rail (the outermost rung of the south-west ladder)
  read as the 1.85 m that the specification gives for the obstacles.  Readings are brought back to the floor with it.
  Heights.  [PAR] read from that displacement (a board's legs give 1.17 and 1.20 m; the ladders' rungs); good to
  about 0.15 m.  [MOD] taken from the same module in the 12 m arena (wct_quad.xml, measured there on an oblique
  drawing): the two caged platforms are its Tilted Cube and its Loading Bay.  [EST] not to be seen in a top view.
"""
import sys
from pathlib import Path

PX_PER_M = 656.0 / 8.1              # the outer square: columns 96.5 to 752.5, rows 81.5 to 739.5
MIDDLE = (424.5, 410.5)             # its middle in pixels: the camera stands above it
CAMERA = 14.3                       # metres above the floor
TUBE, RAIL, THIN = 0.024, 0.020, 0.009

# What was read from the drawing, in pixels (x to the right, y downwards), with the height the reading belongs to.
PIXELS = {
    "floor":       ((133.5, 718.0, 117.7, 703.6), 0.0),      # inside the banked border
    "cube_deck":   ((219.6, 308.9, 179.8, 326.5), 0.60),     # north-west platform
    "cube_cage":   ((193.5, 317.0, 156.4, 331.2), 1.30),     # the rails around it (mean height of the leaning top)
    "bay_deck":    ((543.2, 635.2, 487.5, 634.1), 0.60),     # south-east platform
    "bay_cage":    ((538.6, 661.4, 485.2, 639.8), 1.30),
    "ne_board_w":  ((475.7, 510.4, 135.0, 323.0), 1.15),     # north-east frame: two boards lying north-south
    "ne_board_e":  ((671.3, 706.1, 135.0, 324.1), 1.15),
    "sw_board_n":  ((190.9, 339.8, 446.7, 483.7), 1.15),     # south-west frame: two boards lying east-west
    "sw_board_s":  ((190.9, 339.8, 634.8, 672.8), 1.15),
    "beam_n":      ((315.9, 475.7, 214.6, 243.9), 1.15),     # cube to north-east frame
    "beam_w":      ((250.0, 282.2, 334.0, 446.7), 1.15),     # cube to south-west frame
    "beam_e":      ((577.4, 605.7, 324.0, 482.0), 1.15),     # north-east frame to bay
    "beam_s":      ((349.6, 536.4, 541.9, 581.0), 1.15),     # bay to south-west frame
    "plank_n":     ((241.3, 282.2, 40.0, 175.4), 0.60),      # from the cube's deck over the border
    "plank_e":     ((661.4, 795.9, 539.8, 579.5), 0.60),     # from the bay's deck over the border
    "plate":       ((390.9, 466.4, 739.2, 811.8), 0.30),     # Starter Plate, outside the south border
}
LADDER_SW = [(187.0, 0.50), (176.7, 1.05), (170.2, 1.40), (162.2, 1.85)]     # pixel column and height of its four rungs [PAR]
LADDER_NE = [(154.6, 0.30), (147.6, 0.65), (140.9, 1.00)]                     # pixel row and height of its three rungs [PAR]
SW_MID_RAIL_ROW = 570.7                                                        # pixel row of the rail across the south-west frame
BOARD_TOP, DECK_TOP, PLATE_TOP = 1.15, 0.60, 0.30
CHASER = (0.05, -3.55)             # on the floor in front of the Starter Plate: a walking robot does not step down from it
# Where an evader may start: the floor the chaser can reach on foot, outside the ring of structures (see the header
# of the arena file); each at least 4 m of walking from the Starter Plate.  All are on the west side.  The other end of
# that floor, the south-east corner, is blind and 5 m from the chaser: of 64 games measured with a start there, every
# one that began in it was a tag within three seconds, so it is no start.
EVADERS = [(-3.8, -2.9), (-3.6, -1.5), (-3.7, 0.4), (-3.6, 2.2), (-3.3, 3.5)]


def metres(px, py, height=0.0):
    """Plan position (x east, y north) of what the drawing shows at pixel (px, py) and is `height` high."""
    f = (CAMERA - height) / CAMERA / PX_PER_M
    return (px - MIDDLE[0]) * f, (MIDDLE[1] - py) * f


def rect(name):
    (x0, x1, y0, y1), h = PIXELS[name]
    (a, d), (b, c) = metres(x0, y0, h), metres(x1, y1, h)
    return round(a, 3), round(b, 3), round(c, 3), round(d, 3)          # west, east, south, north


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
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n((east - west) / 2, (north - south) / 2, (top - low) / 2)}" '
                 f'pos="{n((west + east) / 2, (south + north) / 2, (low + top) / 2)}"/>')

    def tube(self, name, a, b, radius=TUBE):
        self.add(f'<geom name="{self.name(name)}" class="tube" type="capsule" size="{n(radius)}" fromto="{n(*a, *b)}"/>')

    def post(self, name, x, y, top, radius=TUBE):
        self.tube(name, (x, y, radius), (x, y, top), radius)

    def board(self, name, kind, west, east, south, north, top, legs=True):
        """A board 18 mm thick with a tube under each long edge and a post at each corner."""
        self.box(f"{name}_top", kind, west, east, south, north, top - 2 * THIN, top)
        z = top - 2 * THIN - TUBE
        inset = TUBE
        long_x = east - west > north - south
        if long_x:
            self.tube(f"{name}_rim_s", (west + inset, south + inset, z), (east - inset, south + inset, z))
            self.tube(f"{name}_rim_n", (west + inset, north - inset, z), (east - inset, north - inset, z))
        else:
            self.tube(f"{name}_rim_w", (west + inset, south + inset, z), (west + inset, north - inset, z))
            self.tube(f"{name}_rim_e", (east - inset, south + inset, z), (east - inset, north - inset, z))
        if legs:
            for tag, x, y in (("sw", west + inset, south + inset), ("se", east - inset, south + inset),
                              ("nw", west + inset, north - inset), ("ne", east - inset, north - inset)):
                self.post(f"{name}_leg_{tag}", x, y, z)


def build():
    r = Rows()
    w, e, s, nn = rect("floor")
    half = round(8.1 / 2, 3)
    # the Starter Plate
    pw, pe, ps, pn = rect("plate")
    r.add(f"<!-- Starter Plate {pe - pw:.2f} x {pn - ps:.2f} m [PLAN], top {PLATE_TOP:.2f} m [MOD], outside the south border. -->")
    r.board("sp", "plate", pw, pe, ps, pn, PLATE_TOP)
    # north-west: the Tilted Cube
    cw, ce, cs, cn = rect("cube_deck")
    gw, ge, gs, gn = rect("cube_cage")
    r.add(f"<!-- Tilted Cube: deck {ce - cw:.2f} x {cn - cs:.2f} m [PLAN], top {DECK_TOP:.2f} m, closed on the south and east sides, and a leaning cage "
          "whose corner posts are 1.60 (north-west), 1.51, 1.02 and 0.87 m (south-east) high [MOD]; its north rail reads 1.53 and 1.14 m here [PAR]. -->")
    r.box("tc_deck", "board", cw, ce, cs, cn, DECK_TOP - 2 * THIN, DECK_TOP)
    r.box("tc_south", "panel", cw, ce, cs, cs + 2 * THIN, 0.0, DECK_TOP - 2 * THIN)
    r.box("tc_east", "panel", ce - 2 * THIN, ce, cs, cn, 0.0, DECK_TOP - 2 * THIN)
    r.post("tc_leg_nw", cw + TUBE, cn - TUBE, DECK_TOP - 2 * THIN - TUBE)
    posts = {"nw": (gw, gn, 1.60), "sw": (gw, gs, 1.51), "ne": (ge, gn, 1.02), "se": (ge, gs, 0.87)}
    for tag, (x, y, top) in posts.items():
        r.post(f"tc_post_{tag}", x, y, top)
    for a, b in (("sw", "se"), ("sw", "nw"), ("nw", "ne"), ("se", "ne")):
        r.tube(f"tc_rail_{a}_{b}", posts[a], posts[b])
    r.tube("tc_mid_s", (gw, gs, 0.76), (ge, gs, 0.76), RAIL)
    r.tube("tc_mid_n", (gw, gn, 0.80), (ge, gn, 0.80), RAIL)
    r.tube("tc_low_w", (gw, gs, 0.31), (gw, gn, 0.31), RAIL)
    # south-east: the Loading Bay
    bw, be, bs, bn = rect("bay_deck")
    hw, he, hs, hn = rect("bay_cage")
    r.add(f"<!-- Loading Bay: deck {be - bw:.2f} x {bn - bs:.2f} m [PLAN], top {DECK_TOP:.2f} m, closed on the south and west sides; cage posts 1.52 m in the "
          "east, 1.12 and 1.18 m in the west, three rails on the east side at 0.62, 1.10 and 1.52 m [MOD; the drawing shows the three, PAR 0.9, 1.1, 1.5]. -->")
    r.box("lbay_deck", "board", bw, be, bs, bn, DECK_TOP - 2 * THIN, DECK_TOP)
    r.box("lbay_south", "panel", bw, be, bs, bs + 2 * THIN, 0.0, DECK_TOP - 2 * THIN)
    r.box("lbay_west", "panel", bw, bw + 2 * THIN, bs, bn, 0.0, DECK_TOP - 2 * THIN)
    r.post("lbay_leg_ne", be - TUBE, bn - TUBE, DECK_TOP - 2 * THIN - TUBE)
    posts = {"sw": (hw, hs, 1.12), "se": (he, hs, 1.52), "ne": (he, hn, 1.52), "nw": (hw, hn, 1.18)}
    for tag, (x, y, top) in posts.items():
        r.post(f"lbay_post_{tag}", x, y, top)
    r.tube("lbay_rail_s", (hw, hs, 1.11), (he, hs, 1.11))
    r.tube("lbay_rail_w", posts["sw"], posts["nw"])
    r.tube("lbay_rail_n", (hw, hn, 1.18), (he, hn, 1.18), RAIL)
    for k, z in enumerate((0.62, 1.10, 1.52), 1):
        r.tube(f"lbay_rail_e{k}", (he, hs, z), (he, hn, z), TUBE if z > 1.5 else RAIL)
    # north-east frame: two boards lying north-south, a ladder of three rungs at their north ends, a rail at the south
    aw, ae, as_, an = rect("ne_board_w")
    dw, de, ds, dn = rect("ne_board_e")
    r.add(f"<!-- North-east frame: two boards {ae - aw:.2f} x {an - as_:.2f} m lying north-south, top {BOARD_TOP:.2f} m [PAR: their legs read 1.17 and 1.20 m]; "
          "between their north ends three rungs at 0.30, 0.65 and 1.00 m [PAR], between their south ends a rail at 0.60 m [PAR]. -->")
    r.board("ne_w", "beam", aw, ae, as_, an, BOARD_TOP)
    r.board("ne_e", "beam", dw, de, ds, dn, BOARD_TOP)
    for k, (row, z) in enumerate(LADDER_NE, 1):
        y = metres(MIDDLE[0], row, z)[1]
        r.tube(f"ne_rung_{k}", (ae - TUBE, y, z), (dw + TUBE, y, z), RAIL)
    r.tube("ne_rail_s", (ae - TUBE, as_ + TUBE, 0.60), (dw + TUBE, ds + TUBE, 0.60), RAIL)
    # south-west frame: two boards lying east-west, a ladder of four rungs west of them, rails on the east and across
    nw_, ne_, ns_, nn_ = rect("sw_board_n")
    sw_, se_, ss_, sn_ = rect("sw_board_s")
    r.add(f"<!-- South-west frame: two boards {ne_ - nw_:.2f} x {nn_ - ns_:.2f} m lying east-west, top {BOARD_TOP:.2f} m [PAR]; west of them a ladder of four "
          "rungs at 0.50, 1.05, 1.40 and 1.85 m [PAR; the top one is the specification's 1.85 m], a rail across the middle and one along the east ends, "
          "both taken under the boards [EST]. -->")
    r.board("sw_n", "beam", nw_, ne_, ns_, nn_, BOARD_TOP)
    r.board("sw_s", "beam", sw_, se_, ss_, sn_, BOARD_TOP)
    ladder_x = round(sum(metres(col, MIDDLE[1], z)[0] for col, z in LADDER_SW) / len(LADDER_SW), 3)
    ys, yn = ss_ + TUBE, nn_ - TUBE
    r.post("sw_ladder_post_s", ladder_x, ys, 1.85)
    r.post("sw_ladder_post_n", ladder_x, yn, 1.85)
    for k, (col, z) in enumerate(LADDER_SW, 1):
        r.tube(f"sw_rung_{k}", (ladder_x, ys, z), (ladder_x, yn, z), TUBE if z > 1.8 else RAIL)
    z = BOARD_TOP - 2 * THIN - TUBE
    r.tube("sw_tie_s", (ladder_x, ys, z), (sw_ + TUBE, ys, z), RAIL)
    r.tube("sw_tie_n", (ladder_x, yn, z), (nw_ + TUBE, yn, z), RAIL)
    mid = round(metres(MIDDLE[0], SW_MID_RAIL_ROW, z)[1], 3)
    r.tube("sw_rail_mid", (ladder_x, mid, z), (ne_ - TUBE, mid, z), RAIL)
    r.tube("sw_rail_e", (ne_ - TUBE, sn_ - TUBE, z), (ne_ - TUBE, ns_ + TUBE, z), RAIL)
    # the four beams of the ring, and the two planks over the border
    r.add(f"<!-- The ring: four beams from one structure to the next, each resting on them, taken at the boards' height {BOARD_TOP:.2f} m [EST: a top view "
          "does not tell which beam is how high]. -->")
    for name in ("beam_n", "beam_w", "beam_e", "beam_s"):
        r.board(name, "beam", *rect(name), BOARD_TOP, legs=False)
    r.add(f"<!-- Two planks lead from the decks over the border, level with the decks ({DECK_TOP:.2f} m) [EST: the cage's rails are drawn over them]; each "
          "stands on two posts beyond the border. -->")
    w_, e_, s_, n_ = rect("plank_n")
    r.board("plank_n", "beam", w_, e_, s_, n_, DECK_TOP, legs=False)
    r.post("plank_n_post_w", w_ + TUBE, n_ - TUBE, DECK_TOP - 2 * THIN - TUBE)
    r.post("plank_n_post_e", e_ - TUBE, n_ - TUBE, DECK_TOP - 2 * THIN - TUBE)
    w_, e_, s_, n_ = rect("plank_e")
    r.board("plank_e", "beam", w_, e_, s_, n_, DECK_TOP, legs=False)
    r.post("plank_e_post_s", e_ - TUBE, s_ + TUBE, DECK_TOP - 2 * THIN - TUBE)
    r.post("plank_e_post_n", e_ - TUBE, n_ - TUBE, DECK_TOP - 2 * THIN - TUBE)
    return r, half, (w, e, s, nn)


HEADER = """<!--
  World Chase Tag's 8 m arena (the "Compact Quad"), metric MuJoCo MJCF.  WRITTEN BY make_quad8.py: change that, not this.

  Frame: origin = middle of the arena, +x = east (right in the drawing), +y = north, +z = up, metres and degrees.

  Source tags:
    [SPEC]  https://www.worldchasetag.com/quad: Compact Quad 8.1 m x 8.1 m, obstacle height 1.85 m, 18 mm boards on a
            galvanized modular frame.  The 8.1 m is the outer size, border included (see make_quad8.py).
    [PLAN]  The top view "8m QUAD Clearance" of World Chase Tag Americas, the only public drawing of this arena:
            656 pixels for 8.1 m, perspective taken out.  Positions are good to about 3 cm.
    [PAR]   Heights read from the same drawing: a thing h high lies farther from the middle than its foot.  Good to
            about 0.15 m.
    [MOD]   Heights of the two caged platforms: those of the same modules in the 12 m arena (wct_quad.xml).
    [EST]   What a top view cannot show.
  Not modelled: the banked border between the floor (FLOOR m square) and the outer size (8.1 m), which is flat floor
  here; signage; padding.  The lines drawn here are the outer square.  Build: 18 mm boards on 48 mm tubes, rails 40 mm.

  FOR A ROBOT THAT ONLY WALKS.  This arena is built to be vaulted.  Its boards and beams stand at about 1.15 m and close
  a ring, and the two planks close the way round it; a robot 1.32 m tall neither passes under them nor climbs them.
  Within the outer square the floor it can stand on is in four pieces: 16.9 m2 round the west, south and south-east
  (the Starter Plate is on that one), 8.3 m2 in the north-east, 4.1 m2 in the middle of the ring, 1.3 m2 inside the
  north-east frame.  In the hall the border takes the outer 0.45 m of that floor, and no piece is larger than 5.5 m2.
  The evader's start sites below are on the first piece, along its west side; its south-east end is blind.
-->"""


def document(walls):
    r, half, floor = build()
    lines = [HEADER.replace("FLOOR", f"{floor[1] - floor[0]:.1f}"), f'<mujoco model="wct_quad8{"_walls" if walls else ""}">',
             '  <compiler angle="degree" autolimits="true"/>', '  <option timestep="0.002" gravity="0 0 -9.81"/>', "",
             "  <visual>", '    <global offwidth="1600" offheight="1200"/>',
             '    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>', "  </visual>", "",
             "  <asset>",
             '    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.30 0.36" rgb2="0.05 0.05 0.08" width="256" height="256"/>',
             '    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.89 0.90" rgb2="0.82 0.83 0.85" width="512" height="512"/>',
             '    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.03"/>',
             '    <material name="wood" rgba="0.17 0.17 0.18 1" specular="0.05" shininess="0.05"/>',
             '    <material name="panel" rgba="0.24 0.24 0.26 1" specular="0.05" shininess="0.05"/>',
             '    <material name="beam" rgba="0.09 0.09 0.10 1" specular="0.05" shininess="0.05"/>',
             '    <material name="steel" rgba="0.13 0.13 0.14 1" specular="0.3" shininess="0.3"/>',
             '    <material name="line" rgba="0.30 0.30 0.32 1"/>',
             '    <material name="plate" rgba="0.55 0.12 0.12 1" specular="0.05" shininess="0.05"/>',
             '    <material name="wall" rgba="0.6 0.75 0.9 0.12"/>', "  </asset>", "",
             "  <default>",
             '    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>',
             '    <default class="board"><geom material="wood"/></default>',
             '    <default class="panel"><geom material="panel"/></default>',
             '    <default class="beam"><geom material="beam"/></default>',
             '    <default class="tube"><geom material="steel"/></default>',
             '    <default class="plate"><geom material="plate"/></default>',
             '    <default class="marking"><geom material="line" contype="0" conaffinity="0" group="2"/></default>',
             '    <default class="wall"><geom material="wall"/></default>', "  </default>", "",
             "  <worldbody>",
             '    <light name="overhead" pos="0 0 12" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>',
             '    <camera name="top" pos="0 -0.3 16" fovy="40"/>',
             '    <camera name="persp" pos="10 -10 8" xyaxes="1 1 0 -8 8 20" fovy="45"/>',
             '    <geom name="floor" type="plane" size="12 12 0.1" material="floor"/>',
             f"    <!-- The outer square, {2 * half:.1f} m [SPEC]; visual only. -->"]
    for name, size, pos in (("line_south", (half, 0.025, 0.001), (0, -half, 0.001)), ("line_north", (half, 0.025, 0.001), (0, half, 0.001)),
                            ("line_west", (0.025, half, 0.001), (-half, 0, 0.001)), ("line_east", (0.025, half, 0.001), (half, 0, 0.001))):
        lines.append(f'    <geom name="{name}" class="marking" type="box" size="{n(*size)}" pos="{n(*pos)}"/>')
    lines.append(f"    <!-- The floor inside the border, {floor[1] - floor[0]:.2f} x {floor[3] - floor[2]:.2f} m [PLAN]; visual only. -->")
    for name, (x0, y0, x1, y1) in (("border_south", (floor[0], floor[2], floor[1], floor[2])), ("border_north", (floor[0], floor[3], floor[1], floor[3])),
                                   ("border_west", (floor[0], floor[2], floor[0], floor[3])), ("border_east", (floor[1], floor[2], floor[1], floor[3]))):
        lines.append(f'    <geom name="{name}" class="marking" type="box" size="{n(max((x1 - x0) / 2, 0.015), max((y1 - y0) / 2, 0.015), 0.001)}" '
                     f'pos="{n((x0 + x1) / 2, (y0 + y1) / 2, 0.001)}"/>')
    lines.append("    <!-- Start sites: the chaser on the floor in front of the Starter Plate; the evader's choices on the floor it can reach. -->")
    lines.append(f'    <site name="spawn_chaser" pos="{n(CHASER[0], CHASER[1], 0)}" size="0.15" rgba="0.9 0.1 0.1 0.8"/>')
    for k, (x, y) in enumerate(EVADERS, 1):
        lines.append(f'    <site name="evader_start_{k}" pos="{n(x, y, 0)}" size="0.12" rgba="0.1 0.3 0.9 0.6"/>')
    lines.append('    <site name="quad_center" pos="0 0 0" size="0.05" rgba="1 1 1 0.5"/>')
    lines += r.rows
    if walls:
        d, h, t = half + 1.0, 1.0, 0.05
        lines.append("    <!-- Four walls 2 m high, 1.0 m beyond the outer square, that keep the robots in; touching them is no fault. -->")
        for name, size, pos in (("wall_south", (d + t, t, h), (0, -d - t, h)), ("wall_north", (d + t, t, h), (0, d + t, h)),
                                ("wall_west", (t, d + t, h), (-d - t, 0, h)), ("wall_east", (t, d + t, h), (d + t, 0, h))):
            lines.append(f'    <geom name="{name}" class="wall" type="box" size="{n(*size)}" pos="{n(*pos)}"/>')
    lines += ["  </worldbody>", "</mujoco>", ""]
    return "\n".join(lines)


def main():
    here = Path(__file__).resolve().parent
    files = {"wct_quad8.xml": document(False), "wct_quad8_walls.xml": document(True)}
    if "--check" in sys.argv[1:]:
        bad = [name for name, text in files.items() if not (here / name).exists() or (here / name).read_text() != text]
        print("make_quad8 --check: " + ("PASS" if not bad else "FAIL: " + ", ".join(bad)))
        raise SystemExit(1 if bad else 0)
    for name, text in files.items():
        (here / name).write_text(text)
        print(f"wrote {name}: {text.count('<geom ')} geoms")


if __name__ == "__main__":
    main()
