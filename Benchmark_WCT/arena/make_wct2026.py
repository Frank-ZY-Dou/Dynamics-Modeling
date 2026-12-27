#!/usr/bin/env python3
"""Write wct_2026.xml and wct_2026_walls.xml: the 12 m Quad as it stood at World Chase Tag's World Championship WCT 7, June 2026.

    python arena/make_wct2026.py            # writes both files beside this script
    python arena/make_wct2026.py --check    # compares them with what it would write; exit status 1 if they differ

The source is World Chase Tag's broadcast of a semi-final, "World #1 vs World #2, Hollywood Freerunners v Parkour59, WCT7 Open Semi-Final"
(youtu.be/6evVY388P6k), 1920 x 1080: a high camera that hangs over the south side and pans and zooms, and cameras at a man's height on
all four sides.  3043 readings in 22 frames are fitted together (median miss 1.0 cm on boards, 0.4 cm on tubes); the readings are
wct2026_readings.py, the numbers of the fit wct2026_readings.fit.json.  This script takes its numbers from that file, rounded to
the centimetre.

  Scale.  One length is taken from outside the pictures: the floor inside the bank is 12.10 m wide, World Chase Tag's 12.1 m.  With it the
  Lazy Boy comes out as a sheet of 1.22 m, the middle tables 1.07 m and the Ridge 2.17 x 0.33 m, as in the kit of 2021; good to about 3 per cent.
  Accuracy.  Boards and most tubes 1 to 2 cm in the scale of the fit.  Two frames that the fit never saw are foretold to 1.5 and 2.1 cm (median).
  [FIT]  read from at least two camera places.  Everything that is not marked is of this kind.
  [ONE]  seen from one camera place, or placed by hand from one or two frames.
  [EST]  not in view: estimated from the part's like.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "wct2026_readings.fit.json"
FIT = json.loads(next(p for p in (HERE / "measure" / NAME, HERE / NAME) if p.exists()).read_text())
V = {**FIT["fixed"], **FIT["values"]}

THIN = 0.009                         # half the thickness of a board, 18 mm
TUBE = 0.024                         # radius of the scaffold tube, 48 mm
INSET = 0.024                        # a leg's middle inside the board's edge
FOOT = 0.03                          # the middle of a foot's fitting above the floor
PRINTS = {                           # the sheets on the sides of tables and platforms: which sides, which colour
    "lzb": ("nsew", "red"), "tc": ("nsew", "orange"), "lbay": ("nsew", "orange"), "ltb": ("nsew", "white"), "rtb": ("nsew", "white"), "rt": ("nsew", "blue"), "lt": ("ew", "dark")}
BANKS = {                            # the bank's banners along each side, from the side's west or south end: (share of the side, colour)
    "south": ((0.455, "red"), (0.09, "dark"), (0.455, "blue")), "north": ((1.0, "orange"),),
    "west": ((0.36, "red"), (0.38, "dark"), (0.26, "orange")), "east": ((0.34, "blue"), (0.34, "purple"), (0.32, "orange"))}

CHASER = (0.10, -2.60)               # on the floor behind the front line's middle, facing north: where an athlete lands who has vaulted it
EVADERS = [(-2.6, 0.5), (-4.0, 1.7), (-5.3, 1.8), (-5.3, 3.6), (-5.3, 5.3), (-3.6, 5.3), (-2.0, 5.2), (0.0, 4.4)]
FLOOR_NOTE = ("Its centre can be on 27.9 m2 of floor in one piece: the middle behind the front line, out between the T and the west table\n"
              "  to the west side, north round the Tilted Cube, under the board from the Cube to the west tower and under that tower to the floor between\n"
              "  the towers, 19 m from end to end.  The north-east and the east side (12.0 m2) are closed to it by two rails along the east tower's\n"
              "  east side, 0.78 and 1.03 m high; the front line, the Sisters, the Right Tray, the Ridge and the Bench close the south, which the two\n"
              "  braces divide into three (7.4, 7.6 and 7.2 m2).  The evader's places are 5 to 16 m away on foot (humanoid/terrain.py).")


def n(*values):
    return " ".join(f"{round(v, 4) + 0.0:g}" for v in values)


def v(name):
    """A number of the fit, to the centimetre."""
    return round(V[name], 2)


HALF = (round(V["floor.long"] / 2, 2), round(V["floor.wide"] / 2, 2))      # half the floor inside the bank
BANK = (round((V["bank.long"] + V["bank.wide"] - V["floor.long"] - V["floor.wide"]) / 4, 2), v("bank.top"))      # how far out the bank's upper edge lies, and how high [ONE, +-0.05]


class Board:
    """A board of the fit: its middle, the turn of its long side, its sides (seen from above), and the height of its top at a place."""

    def __init__(self, name):
        self.name = name
        self.x, self.y, self.long, self.wide = (v(f"{name}.{k}") for k in ("x", "y", "long", "wide"))
        self.turn = round(V[f"{name}.turn"], 3)
        self.north = abs(math.sin(self.turn)) > 0.7            # the long side runs from south to north
        self.ends = {k: v(f"{name}.{k}") for k in ("top", "zn", "zs", "ze", "zw") if f"{name}.{k}" in V}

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


UNDER = 2 * THIN + TUBE                                        # from a board's top to the axis of the tube under its edge


class Rows:
    def __init__(self):
        self.rows, self.seen = [], set()

    def add(self, text):
        self.rows.append("    " + text)

    def name(self, name):
        assert name not in self.seen, name
        self.seen.add(name)
        return name

    def tube(self, name, a, b):
        """A scaffold tube, black."""
        self.add(f'<geom name="{self.name(name)}" class="tube" type="capsule" size="{n(TUBE)}" fromto="{n(*a, *b)}"/>')

    def post(self, name, p, top, low=TUBE):
        """An upright tube from the floor (or from a height) to a height."""
        self.tube(name, (p[0], p[1], low), (p[0], p[1], top))

    def slab(self, name, kind, corners, lift=0.0):
        """A flat board given by three corners: its first, the one along its long side, the one along its wide side."""
        o, p, q = corners
        x, y = [p[i] - o[i] for i in range(3)], [q[i] - o[i] for i in range(3)]
        lx, ly = math.hypot(*x), math.hypot(*y)
        x, y = [c / lx for c in x], [c / ly for c in y]
        up = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
        middle = [(p[i] + q[i]) / 2 + up[i] * (lift - THIN) for i in range(3)]
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n(lx / 2, ly / 2, THIN)}" pos="{n(*middle)}" xyaxes="{n(*x, *y)}"/>')

    def board(self, name, board, kind="board", legs="sw se nw ne", feet="", rims=True, pieces=1):
        """A board 18 mm thick with a tube under each long edge, legs at the corners named, and bars along the floor between the
        legs of the sides named (n, s, e, w).  The floor map (humanoid/terrain.py) takes a box as large as its bounding box, so a sloping
        board under which a way leads is written in pieces."""
        for k in range(pieces):
            a0, a1 = -1 + 2 * k / pieces, -1 + 2 * (k + 1) / pieces
            self.slab(f"{name}_top" + (f"_{k + 1}" if pieces > 1 else ""), kind, (board.at(a0, -1), board.at(a1, -1), board.at(a0, 1)))
        if rims:
            for tag, b in (("a", -1), ("b", 1)):
                b *= 1 - 2 * INSET / board.wide
                p, q = (board.at(a * (1 - 2 * INSET / board.long), b) for a in (-1, 1))
                self.tube(f"{name}_rim_{tag}", (*p[:2], p[2] - UNDER), (*q[:2], q[2] - UNDER))
        for corner in legs.split():
            p = board.leg(corner)
            self.post(f"{name}_leg_{corner}", p, p[2] - UNDER)
        for side in feet:
            a, b = {"n": ("nw", "ne"), "s": ("sw", "se"), "e": ("se", "ne"), "w": ("sw", "nw")}[side]
            self.tube(f"{name}_foot_{side}", board.leg(a, FOOT), board.leg(b, FOOT))

    def sheets(self, name, board, sides, colour):
        """The printed sheets that hang on the sides of a table or a platform: paint, not solid."""
        for side in sides:
            a, b = {"n": ("nw", "ne"), "s": ("sw", "se"), "e": ("se", "ne"), "w": ("sw", "nw")}[side]
            p, q = board.leg(a, 0.0), board.leg(b, 0.0)
            low, high = 0.09, board.ends["top"] - 0.09
            self.add(f'<geom name="{self.name(f"print_{name}_{side}")}" class="{colour}" type="box" size="{n(math.dist(p, q) / 2 - 0.05, 0.002, (high - low) / 2)}" '
                     f'pos="{n((p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (low + high) / 2)}" euler="0 0 {n(math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])))}"/>')


def point(name, z):
    """A post's place at one of its heights (a name of the fit without the post, or a number)."""
    return (v(f"{name}.x"), v(f"{name}.y"), v(f"{name}.{z}") if isinstance(z, str) else z)


def ends(name):
    """The two ends of a tube that is six numbers of the fit."""
    return tuple((v(f"{name}.x{k}"), v(f"{name}.y{k}"), v(f"{name}.z{k}") if f"{name}.z{k}" in V else v(f"lad.z{k}")) for k in (1, 2))


def share(p, q, k):
    return tuple(p[i] + k * (q[i] - p[i]) for i in range(3))


def build():
    r = Rows()
    b = {k[:-5]: Board(k[:-5]) for k in V if k.endswith(".long") and k[:-5] not in ("floor", "bank", "plate")}

    r.add("<!-- The front line: three boards end to end, the middle one lower and hung between the others; at each end a tall frame, and a brace "
          "down to the foot of the bank. -->")
    r.board("fl_w", b["fl_L"], "beam", legs="se ne", feet="e")
    r.board("fl_c", b["fl_C"], "beam", legs="")
    r.board("fl_e", b["fl_R"], "beam", legs="sw nw", feet="w")
    for side, frame, board in (("w", "flw", b["fl_L"]), ("e", "fle", b["fl_R"])):      # the legs under the outer ends stand well inside them; the frames hang on them [ONE: seen from above only]
        hang = v(f"{frame}.low")
        legs = {tag: point(f"{frame}l_{tag}", FOOT) for tag in "ns"}
        for tag, p in legs.items():
            r.post(f"fl_{side}_end_leg_{tag}", p, board.ends["top"] - UNDER)
            q = point(f"{frame}_{tag}", "top")
            r.post(f"fl_{side}_frame_{tag}", q, q[2], hang)
            r.tube(f"fl_{side}_frame_hold_{tag}", (*p[:2], hang), (*q[:2], hang))
        r.tube(f"fl_{side}_end_foot", legs["n"], legs["s"])
        r.tube(f"fl_{side}_frame_top", point(f"{frame}_n", "top"), point(f"{frame}_s", "top"))
        r.tube(f"fl_{side}_brace", *ends(f"br_{side}"))

    r.add("<!-- South-west: the T, a table with a plank up to the front line; the platform beside the front line's end (Lazy Boy) with a tall frame on its "
          "west side, a rail along its north side, and a strut from that rail's post up to the plank. -->")
    r.board("t_table", b["lt"], feet="ew")
    r.board("t_plank", b["lt_plank"], "beam", legs="")
    r.board("lazy", b["lzb"], feet="nsew")
    low = v("hang.low")                                        # the posts of all cages end here, on couplers to the platform's legs
    nw, sw, ne = (point(k, "top") for k in ("lzg_nw", "lzg_sw", "lzg_ne"))
    for tag, p in (("nw", nw), ("sw", sw), ("ne", ne)):
        r.post(f"lazy_post_{tag}", p, p[2], TUBE if tag == "sw" else low)      # the south-west one stands on the floor
    r.tube("lazy_rail_top", nw, sw)
    for k, name in ((2, "lzg_r2"), (3, "lzg_r3")):
        r.tube(f"lazy_rail_{k}", point("lzg_nw", v(f"{name}.a")), point("lzg_sw", v(f"{name}.b")))
    k = (v("lzg_up.y") - nw[1]) / (sw[1] - nw[1])
    r.tube("lazy_upright", *(share(point("lzg_nw", v(f"{name}.a")), point("lzg_sw", v(f"{name}.b")), k) for name in ("lzg_r3", "lzg_r2")))
    r.tube("lazy_rail_n", point("lzg_nw", v("lzg_n.a")), ne)
    r.tube("lazy_strut", *ends("lz_pl"))

    r.add("<!-- West: two long parallel boards (Sisters) that reach the bank, a tall frame of two posts and three rails between their east ends, and a tube "
          "from there to the T.  Their west legs are hidden by the bank from the floor. -->")
    for tag, name in (("n", "ss_N"), ("s", "ss_S")):           # the west legs [ONE: seen from the north-west only]
        r.board(f"sister_{tag}", b[name], "beam", feet="ew")
    s, t = point("ssg_s", "top"), point("ssg_n", "top")
    for tag, p, near in (("s", s, b["ss_S"].leg("ne")), ("n", t, b["ss_N"].leg("se"))):      # the frame hangs on the two inner legs
        r.post(f"sisters_post_{tag}", p, p[2], v("ssg.low"))
        for k, z in enumerate((v("ssg.low"), v("ssg.hold")), 1):
            r.tube(f"sisters_hold_{tag}{k}", (*near[:2], z), (*p[:2], z))
    r.tube("sisters_rail_top", s, t)
    for k, name in ((2, "ssg_r2"), (3, "ssg_r3")):
        r.tube(f"sisters_rail_{k}", point("ssg_s", v(f"{name}.a")), point("ssg_n", v(f"{name}.b")))
    r.tube("sisters_to_t", *ends("ss_lt"))

    r.add("<!-- North-west: a platform in a cage that leans (Tilted Cube): the rail over its west side stands at 2.0 m, the one over its east side at 1.3 m; "
          "a tube from its south-east corner down to the west table, a board from its north-east corner up to the west tower. -->")
    r.board("cube", b["tc"], feet="nsew")
    x = {k: v(f"tcg_{k}.x") for k in ("nw", "sw", "se", "ne")}
    z = {k: v(f"tcg_{k}.top") for k in ("nw", "sw", "se", "ne")}
    elbow = {"nw": (x["nw"], v("tcg_en.y"), z["nw"]), "sw": (x["sw"], v("tcg_es.y"), z["sw"]), "se": (x["se"], v("tcg_es2.y"), z["se"]), "ne": (x["ne"], v("tcg_en2.y"), z["ne"])}
    for k in ("nw", "sw", "se", "ne"):
        r.post(f"cube_post_{k}", point(f"tcg_{k}", 0.0), z[k], low)
    for p, q in (("nw", "sw"), ("sw", "se"), ("se", "ne"), ("ne", "nw")):
        r.tube(f"cube_top_{p}_{q}", elbow[p], elbow[q])
    mid = {s: (point(f"tcg_{s}w", v(f"tcg_mid_{s}.a")), point(f"tcg_{s}e", v(f"tcg_mid_{s}.b"))) for s in "ns"}
    for s in "ns":
        r.tube(f"cube_mid_{s}", *mid[s])
    for k in (1, 2):                                           # two uprights on its north side, between the two rails: their x is read, their ends lie on the rails
        x1, x2 = v(f"tcg_bar{k}.x1"), v(f"tcg_bar{k}.x2")
        r.tube(f"cube_bar_{k}", share(elbow["nw"], elbow["ne"], (x1 - x["nw"]) / (x["ne"] - x["nw"])), share(*mid["n"], (x2 - x["nw"]) / (x["ne"] - x["nw"])))
    r.tube("cube_brace", point("tcg_nw", v("tcg_brace.z1")), (x["nw"], v("tcg_brace.y2"), z["nw"]))
    r.tube("cube_to_table", *ends("tc_ltb"))
    r.board("cube_board", b["tcc"], "beam", legs="", pieces=6)

    r.add("<!-- North: two towers (Mountain); from each a ladder tube down to a table, on the two a sloping board; a bar between their north legs, which stand "
          "at the foot of the bank; two rails along the east tower's east side close the way under it.  A board leads from it to the north-east cage, "
          "a wide ramp down to the east. -->")
    r.board("tower_w", b["mt_W"], "beam", feet="s")            # the north legs stand on small plates, not on a bar
    r.board("tower_e", b["mt_E"], "beam", feet="s")
    r.tube("tower_w_cross", *ends("mtw_c"))
    r.tube("tower_e_cross", *ends("mte_c"))
    r.tube("tower_e_rail_1", *ends("mte_r1"))
    r.tube("tower_e_rail_2", *ends("mte_r2"))
    r.tube("towers_bar", *ends("mt_bar"))
    r.tube("ladder_w", *ends("lad_w"))
    r.tube("ladder_e", *ends("lad_e"))
    s = b["mt_lad"]
    r.slab("ladder_board", "board", (s.at(-1, -1), s.at(1, -1), s.at(-1, 1)))
    r.board("bay_board", b["bay_beam"], "beam", legs="")
    r.post("bay_board_leg", point("bay_leg", 0.0), v("bay_leg.z2"))      # [ONE: from above only]
    ramp = b["ramp"]
    r.board("ramp", ramp, legs="", pieces=6)
    y = v("rl.y")                                              # the leaning leg under its south edge and a bar from there to the edge [ONE: from the north-east only]; its
    r.tube("ramp_leg_s", (v("rl.x1"), y, v("rl.z1")), (v("rl.x2"), y, FOOT))      # like under the north edge is hidden by the ballast between them [EST]
    r.tube("ramp_leg_n", (v("rl.x1"), 2 * ramp.y - y, v("rl.z1")), (v("rl.x2"), 2 * ramp.y - y, FOOT))
    r.tube("ramp_foot", (v("rl.x2"), y, FOOT), (v("rl.x2"), 2 * ramp.y - y, FOOT))
    r.tube("ramp_bar", (v("rb.x1"), y, v("rb.z1")), (v("rb.x2"), y, v("rb.z2")))

    r.add("<!-- North-east: a platform in a cage (Loading Bay) with a high frame of three rails on its east side, a rail along its south side and one along its west "
          "side, a slanted rail to a stub on its north edge; a tube from it down to the east table, with a strut. -->")
    r.board("bay", b["lbay"], feet="nsew")
    se, ne, sw = (point(k, "top") for k in ("lbg_se", "lbg_ne", "lbg_sw"))
    for tag, p in (("se", se), ("ne", ne), ("sw", sw)):
        r.post(f"bay_post_{tag}", p, p[2], low)
    r.tube("bay_rail_top", se, ne)
    r.tube("bay_rail_mid", point("lbg_se", v("lbg_mid_e.a")), point("lbg_ne", v("lbg_mid_e.b")))
    r.tube("bay_rail_low", point("lbg_se", v("lbg_low_e.a")), point("lbg_ne", v("lbg_low_e.b")))
    k = (v("lbg_up.y") - se[1]) / (ne[1] - se[1])
    r.tube("bay_upright", share(point("lbg_se", v("lbg_mid_e.a")), point("lbg_ne", v("lbg_mid_e.b")), k), share(se, ne, k))
    r.tube("bay_rail_s", sw, point("lbg_se", v("lbg_s.b")))
    r.tube("bay_rail_w", sw, (v("lbg_w.x2"), v("lbg_w.y2"), v("lbg_w.z2")))
    r.post("bay_stub", point("lbg_st", 0.0), v("lbg_st.top"), b["lbay"].ends["top"])
    r.tube("bay_rail_n", point("lbg_ne", v("lbg_n.a")), point("lbg_st", "top"))
    r.tube("bay_to_table", *ends("lb_rtb"))
    r.tube("bay_strut", *ends("lb_strut"))

    r.add("<!-- Middle: two square tables joined by a board; on the east one's south side a rail on two posts and a mast; from it a plank to the Sled. -->")
    r.board("table_w", b["ltb"], feet="nsew")
    r.board("table_e", b["rtb"], feet="nsew")
    r.board("tables_board", b["tcn"], "beam", legs="")
    y, top = v("rt_rail.y"), v("rt_rail.z")
    for tag, k in (("w", "x1"), ("e", "x2")):
        r.post(f"table_e_post_{tag}", (v(f"rt_rail.{k}"), y), top, low)
    r.tube("table_e_rail", (v("rt_rail.x1"), y, top), (v("rt_rail.x2"), y, top))
    r.tube("table_e_rail_low", (v("rt_rail.x1"), y, low), (v("rt_rail.x2"), y, low))
    r.post("table_e_mast", point("rtm", 0.0), v("rtm.top"), v("rtm.end"))
    r.board("plank", b["plank"], "beam", legs="")

    r.add("<!-- East: the Sled, a low deck with a high narrow board at its west end and a mast; the Ridge, a high board on four legs with three rails on its west side "
          "and one on its east side; the Bench, a board from the Ridge out over the bank, on two pairs of legs. -->")
    r.board("sled_high", b["sl_w"], "beam", feet="ns")
    deck = b["sl"]
    r.board("sled", deck, legs="")
    foot = ends("sl_foot")
    for tag, k in (("s", "sll_s.y"), ("n", "sll_n.y")):        # its east legs stand 0.4 m inside its end; from each a bar along the floor to the high board's leg
        p = (v("sll.x"), v(k))
        r.post(f"sled_leg_{tag}", p, deck.ends["top"] - UNDER)
        r.tube(f"sled_foot_{tag}", (foot[0][0], p[1], FOOT), (*p, FOOT))
    r.post("sled_mast", point("slm", 0.0), v("slm.top"), v("slm.end"))      # it ends on a coupler to the high board's leg [ONE]
    ridge = b["rg"]
    r.board("ridge", ridge, "beam", feet="ns")
    for k in (1, 2, 3):
        r.tube(f"ridge_rail_w{k}", *ends(f"rgw{k}"))
    r.tube("ridge_rail_e", *ends("rge"))
    for side in "ns":                                          # [ONE: from one picture]
        r.tube(f"ridge_cross_{side}", ridge.leg(side + "w", v(f"rgc_{side}.z")), ridge.leg(side + "e", v(f"rgc_{side}.z")))
    bench = b["bn"]
    r.board("bench", bench, "beam", legs="")
    for end in "we":
        for tag in "ns":
            r.post(f"bench_leg_{end}{tag}", (v(f"bn{end}.x"), v(f"bn{end}_{tag}.y")), bench.ends["top"] - UNDER)
    r.tube("bench_foot_w", (v("bnw.x"), v("bnw_s.y"), FOOT), (v("bnw.x"), v("bnw_n.y"), FOOT))
    r.tube("bench_cross_e", (v("bne.x"), v("bne_s.y"), v("bne_c.a")), (v("bne.x"), v("bne_n.y"), v("bne_c.b")))
    r.add("<!-- South-east: the table at the front line's east end. -->")
    r.board("table_se", b["rt"], feet="nsew")

    r.add("<!-- The printed sheets on the sides of the tables and platforms, as paint without their prints. -->")
    for name, (sides, colour) in PRINTS.items():
        r.sheets(name, b[name], sides, colour)
    return r


def border(r):
    """The bank round the floor, a board sloping up from the floor's edge on each side, with its banners' colours as paint; and the Starter Plate outside it."""
    (hx, hy), (out, high) = HALF, BANK
    r.add(f"<!-- The bank round the floor: it rises from the floor's edge to {high:.2f} m, {out:.2f} m further out. -->")
    side = {"south": lambda t, k: (-hx - k * out + t * 2 * (hx + k * out), -hy - k * out, k * high), "north": lambda t, k: (hx + k * out - t * 2 * (hx + k * out), hy + k * out, k * high),
            "west": lambda t, k: (-hx - k * out, hy + k * out - t * 2 * (hy + k * out), k * high), "east": lambda t, k: (hx + k * out, -hy - k * out + t * 2 * (hy + k * out), k * high)}
    for name, at in side.items():
        low, far, up = at(0, 0), at(1, 0), at(0, 1)
        up = (low[0], up[1], up[2]) if name in ("south", "north") else (up[0], low[1], up[2])
        r.slab(f"bank_{name}", "bank", (low, far, up))
        done = 0.0
        for k, (part, colour) in enumerate(BANKS[name], 1):
            a, b_ = (done, done + part) if name in ("south", "east") else (1 - done, 1 - done - part)
            a, b_ = min(a, b_), max(a, b_)
            o, p, q = (share(low, far, a), share(low, far, b_), share(share(low, far, a), tuple(share(low, far, a)[i] + up[i] - low[i] for i in range(3)), 1.0))
            o, p, q = (share(o, q, 0.13), tuple(p[i] + 0.13 * (q[i] - o[i]) for i in range(3)), share(o, q, 0.87))
            r.slab(f"banner_{name}_{k}", colour, (o, p, q), lift=0.004 + THIN)
            done += part
    plate = Board("plate")
    top = plate.ends["top"]
    r.add("<!-- The Starter Plate, outside the bank in the south, a closed box. -->")
    r.add(f'<geom name="{r.name("starter_plate")}" class="board" type="box" size="{n(plate.long / 2, plate.wide / 2, top / 2)}" pos="{n(plate.x, plate.y, top / 2)}" euler="0 0 {n(math.degrees(plate.turn))}"/>')


HEAD = """<!--
  The 12 m Quad as it stood at World Chase Tag's World Championship WCT 7 (Evry-Courcouronnes near Paris, 6 and 7 June 2026), metric
  MuJoCo MJCF.  WRITTEN BY make_wct2026.py: change that, not this.

  Frame: origin = middle of the floor inside the bank, +x = east, +y = north (away from the Starter Plate), +z = up, metres and degrees.
  "North" is the far side as the high camera sees it; the hall's own bearings are not known.

  Source: World Chase Tag's broadcast "World #1 vs World #2, Hollywood Freerunners v Parkour59, WCT7 Open Semi-Final"
  (youtu.be/6evVY388P6k), 1920 x 1080: 3043 readings in 22 frames, from above and from all four sides at a man's height, fitted together.
  make_wct2026.py marks what was seen from one place only and what is estimated.
  Scale: the floor inside the bank is 12.10 m from west to east.
  Build: grey boards on black scaffold tubes with clamp fittings, a white floor inside a sloping bank with banners.
  Not modelled: the fittings, the sheets' prints, the rails and posts outside the bank at the Sisters' west ends, the ballast under the ramp.

  FOR A ROBOT THAT ONLY WALKS.  @@FLOOR@@
-->
<mujoco model="wct_2026">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1600" offheight="1200"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.16 0.12 0.20" rgb2="0.03 0.02 0.05" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.88 0.90" rgb2="0.84 0.84 0.87" width="512" height="512"/>
    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.04"/>
    <material name="wood" rgba="0.50 0.49 0.52 1" specular="0.1" shininess="0.1"/>
    <material name="beam" rgba="0.54 0.53 0.56 1" specular="0.1" shininess="0.1"/>
    <material name="tube" rgba="0.07 0.07 0.09 1" specular="0.4" shininess="0.4"/>
    <material name="bank" rgba="0.16 0.16 0.18 1" specular="0.05" shininess="0.05"/>
    <material name="red" rgba="0.82 0.20 0.17 1"/>
    <material name="orange" rgba="0.95 0.45 0.10 1"/>
    <material name="purple" rgba="0.49 0.25 0.72 1"/>
    <material name="blue" rgba="0.17 0.30 0.72 1"/>
    <material name="white" rgba="0.92 0.92 0.93 1"/>
    <material name="wall" rgba="0.6 0.75 0.9 0.12"/>
  </asset>

  <default>
    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>
    <default class="board"><geom material="wood"/></default>
    <default class="beam"><geom material="beam"/></default>
    <default class="tube"><geom material="tube"/></default>
    <default class="bank"><geom material="bank"/></default>
    <default class="red"><geom material="red" contype="0" conaffinity="0" group="2"/></default>
    <default class="orange"><geom material="orange" contype="0" conaffinity="0" group="2"/></default>
    <default class="purple"><geom material="purple" contype="0" conaffinity="0" group="2"/></default>
    <default class="blue"><geom material="blue" contype="0" conaffinity="0" group="2"/></default>
    <default class="white"><geom material="white" contype="0" conaffinity="0" group="2"/></default>
    <default class="dark"><geom material="bank" contype="0" conaffinity="0" group="2"/></default>
    <default class="limit"><geom rgba="0 0 0 0" contype="0" conaffinity="0" group="2"/></default>
    <default class="wall"><geom material="wall"/></default>
  </default>

  <worldbody>
    <light name="overhead" pos="0 0 12" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>
    <camera name="top" pos="0 -0.3 22" fovy="40"/>
    <camera name="persp" pos="12 -13 10" xyaxes="1 1 0 -8 8 20" fovy="45"/>
"""


def document(walls):
    hx, hy = HALF
    rows = build()
    border(rows)
    rows.add("<!-- Where the floor ends and the bank begins; not drawn. -->")
    for name, x, y, sx, sy in (("line_east", hx, 0, 0.025, hy), ("line_west", -hx, 0, 0.025, hy), ("line_north", 0, hy, hx, 0.025), ("line_south", 0, -hy, hx, 0.025)):
        rows.add(f'<geom name="{rows.name(name)}" class="limit" type="box" size="{n(sx, sy, 0.001)}" pos="{n(x, y, 0.001)}"/>')
    if walls:
        rows.add("<!-- Four walls 2 m high, 1.0 m beyond the lines; in the south 1.5 m, behind the Starter Plate. -->")
        for name, x, y, sx, sy in (("wall_east", hx + 1.05, -0.25, 0.05, hy + 1.35), ("wall_west", -hx - 1.05, -0.25, 0.05, hy + 1.35),
                                   ("wall_north", 0, hy + 1.05, hx + 1.1, 0.05), ("wall_south", 0, -hy - 1.55, hx + 1.1, 0.05)):
            rows.add(f'<geom name="{rows.name(name)}" class="wall" type="box" size="{n(sx, sy, 1.0)}" pos="{n(x, y, 1.0)}"/>')
    text = HEAD.replace("@@FLOOR@@", FLOOR_NOTE)
    text += f'    <geom name="floor" type="plane" size="{n(hx + 4, hy + 4)} 0.1" material="floor"/>\n'
    text += "\n".join(rows.rows) + "\n"
    text += "    <!-- The chaser starts behind the front line, facing north; the evader at one of the eight places. -->\n"
    text += f'    <site name="spawn_chaser" pos="{n(*CHASER)} 0.8" size="0.03" rgba="1 0.3 0.2 0"/>\n'
    for k, (x, y) in enumerate(EVADERS, 1):
        text += f'    <site name="evader_start_{k}" pos="{n(x, y)} 0.8" size="0.03" rgba="0.2 0.4 1 0"/>\n'
    return text + "  </worldbody>\n</mujoco>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare the files with what would be written")
    args = parser.parse_args()
    bad = 0
    for name, walls in (("wct_2026.xml", False), ("wct_2026_walls.xml", True)):
        text = document(walls)
        if args.check:
            if not (HERE / name).exists() or (HERE / name).read_text() != text:
                print(f"{name} is not what this script writes")
                bad += 1
        else:
            (HERE / name).write_text(text)
            print(f"wrote {name}: {text.count('<geom name=')} geoms")
    if args.check:
        print(f"make_wct2026 --check: {'FAIL' if bad else 'PASS'} ({sum(1 for k in V if '.' in k and not k.startswith(('cam_', 'lens_')))} numbers of the fit)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
