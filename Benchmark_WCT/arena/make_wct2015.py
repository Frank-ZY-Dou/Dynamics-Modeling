#!/usr/bin/env python3
"""Write wct_2015.xml and wct_2015_walls.xml: "Ultimate Tag at The Chainstore, London", World Chase Tag, December 2015.

    python make_wct2015.py            # writes both files beside this script
    python make_wct2015.py --check    # compares them with what it would write; exit status 1 if they differ

World Chase Tag's video of the event is the source, "Ultimate Tag at The Chainstore, London" (youtu.be/59zZFmS4Jgw), at
1920 x 1080: the parkour gym of Parkour Generations, filmed from the gallery's stairs, from the floor and by a camera on
a player's head.  No drawing of it is public.  The pixels read one by one are in wct2015_readings.py, the numbers of
their common fit in wct2015_readings.fit.json.  This script takes its numbers from that file, rounded to the
centimetre, and moves them to the middle of the field.

  Scale.  One length is taken from outside the pictures: the vault boxes are 1.22 m long (a sheet of 4 ft).
  Marks.  [FIT] placed from two camera places or more; [ONE] seen from one place only, with what was borrowed from the
  parts beside it; [EST] in no frame, or a boundary that this file draws, with the reason.  A part without a mark of its
  own is FIT.
  The field.  The hall between its north wall and the wall under the gallery, from where the gym's stacked equipment
  begins in the west to 0.5 m beyond the big deck in the east.  What stands farther east was measured (it is in the fit)
  but no way on foot leads there, and rails and boards among it are missing: it is left out.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIT = json.loads(next(p for p in (HERE / "measure" / "wct2015_readings.fit.json", HERE / "wct2015_readings.fit.json") if p.exists()).read_text())
V = {**FIT["fixed"], **FIT["values"]}


def v(name):
    """A number of the fit, to the centimetre."""
    return round(V[name], 2)


WEST, EAST = -10.50, 10.30           # [EST: lines this file draws: 8 cm before the wooden boxes of the south-west corner; 0.5 m beyond the deck]
SOUTH, NORTH = v("gw.y"), 0.0        # the wall under the gallery [ONE]; the north wall
MIDDLE = ((WEST + EAST) / 2, round((SOUTH + NORTH) / 2, 2))
HALF = (round((EAST - WEST) / 2, 2), round((NORTH - SOUTH) / 2, 2))
THIN = 0.009                         # half the thickness of a board
TUBE = 0.024                         # radius of the scaffold tube, 48 mm
RACKS = round(max(V["rk3.y"], V["rk4.y"]) + 0.05, 2)      # where the racks' front posts stand [ONE], carried on east to the desk [EST]
STEPS = 15                           # of the stairs [EST: their slope is read, single steps are not]

CHASER = (-2.6, -4.2)                # in the field's frame: on the open black floor in the south-west, facing north
EVADERS = [(-8.2, -3.4), (-7.4, 2.2), (-1.0, 2.4), (3.6, -1.0), (3.5, 2.6), (5.4, 2.6), (7.2, -3.4), (3.9, -4.7)]
FLOOR_NOTE = ("Its centre can be on 121.9 m2 of floor in one piece: the whole west hall and, east of it, a loop\n"
              "  17.6 m round about the cube, the long light block and the platform: through the gap between the first light block and the cube\n"
              "  (0.9 m wide), down the lane east of them, and back past the stairs.  No beam that a way leads under is high enough to pass (1.45 m);\n"
              "  bars, rails and boards from 0.35 to 1.33 m close the ways between the boxes, through the rail frame, under the decks and to\n"
              "  the east.  Closed to it: 8.9 m2 in the south-east behind the long rail, 5.5 m2 in the north-east behind the decks.  The evader's places\n"
              "  are 5.9 to 12.3 m away on foot (humanoid/terrain.py, radius 0.30 m).")


def n(*values):
    return " ".join(f"{round(x, 4) + 0.0:g}" for x in values)


def field(p):
    """From the readings' frame to the field's."""
    return (p[0] - MIDDLE[0], p[1] - MIDDLE[1], *p[2:])


class Board:
    """A board or box of the fit: its middle, the turn of its long side, its two sides."""

    def __init__(self, x, y, turn, long, wide):
        self.x, self.y, self.turn, self.long, self.wide = x, y, turn, long, wide

    @classmethod
    def of(cls, name, long=None, wide=None):
        side = lambda k, shared: v(f"{name}.{k}") if f"{name}.{k}" in V else v(f"{shared}.{k}")
        shared = "vb" if name.startswith("vb") else "v"
        x, y, turn = (V.get(f"{name}.{k}", V.get(f"{name.replace('vb', 'v')}.{k}")) for k in ("x", "y", "turn"))
        return cls(round(x, 2), round(y, 2), round(turn, 3), long or side("long", shared), wide or side("wide", shared))

    def at(self, a, b, z):
        """The point (a, b) of the board, each from -1 to 1, at a height."""
        c, s = math.cos(self.turn), math.sin(self.turn)
        a_, b_ = a * self.long / 2, b * self.wide / 2
        return (self.x + a_ * c - b_ * s, self.y + a_ * s + b_ * c, z)


class Rows:
    def __init__(self):
        self.rows, self.seen = [], set()

    def add(self, text):
        self.rows.append("    " + text)

    def note(self, text):
        self.add(f"<!-- {text} -->")

    def name(self, name):
        assert name not in self.seen, name
        self.seen.add(name)
        return name

    def tube(self, name, a, b, kind="steel", size=TUBE):
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="capsule" size="{n(size)}" fromto="{n(*field(a), *field(b))}"/>')

    def post(self, name, x, y, top, kind="steel", foot=0.0):
        self.tube(name, (x, y, foot + TUBE), (x, y, top), kind)

    def box(self, name, kind, board, low, top, pieces=1, a=(-1, 1)):
        """An upright box on a board's outline, from a height to a height.  The floor map takes a turned box as large as
        its bounding box, so a long or strongly turned one is written in pieces along its length."""
        step = (a[1] - a[0]) / pieces
        for k in range(pieces):
            m = board.at(a[0] + (k + 0.5) * step, 0, (low + top) / 2)
            turn = "" if abs(board.turn) < 5e-4 else f' euler="0 0 {n(math.degrees(board.turn))}"'
            self.add(f'<geom name="{self.name(name + (f"_{k + 1}" if pieces > 1 else ""))}" class="{kind}" type="box" '
                     f'size="{n(board.long * step / 4, board.wide / 2, (top - low) / 2)}" pos="{n(*field(m))}"{turn}/>')

    def slab(self, name, kind, corners):
        """A flat board 18 mm thick given by three corners of its top: its first, the one along its long side, the one along its wide side."""
        o, p, q = corners
        x, y = [p[i] - o[i] for i in range(3)], [q[i] - o[i] for i in range(3)]
        lx, ly = math.hypot(*x), math.hypot(*y)
        x, y = [c / lx for c in x], [c / ly for c in y]
        up = (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])
        m = [(p[i] + q[i]) / 2 - up[i] * THIN for i in range(3)]
        self.add(f'<geom name="{self.name(name)}" class="{kind}" type="box" size="{n(lx / 2, ly / 2, THIN)}" pos="{n(*field(m))}" xyaxes="{n(*x, *y)}"/>')

    def plan(self, name, kind, x0, x1, y0, y1, low, top):
        """A box along the walls, from its limits."""
        self.box(name, kind, Board((x0 + x1) / 2, (y0 + y1) / 2, 0.0, x1 - x0, y1 - y0), low, top)

    def hexagon(self, name, kind, x, y, turn, across, low, top):
        """A six-sided prism: three boxes that cross in its middle fill it exactly.  `across` is from corner to corner."""
        for k in range(3):
            self.box(f"{name}_{k + 1}", kind, Board(x, y, turn + math.pi / 6 + k * math.pi / 3, across * math.cos(math.pi / 6), across / 2), low, top)


def build():
    r = Rows()
    under = 2 * THIN + TUBE                                    # from a board's top to the middle of the tube that carries it

    r.note("West: vault boxes on the black rubber floor, dark with orange edges, a slanted skirt board along each long side; bars between two and two of them.")
    for k in (1, 2, 3, 4, 5):
        b, top = Board.of(f"v{k}"), v(f"v{k}.top")
        r.box(f"vault_{k}", "vault", b, 0.0, top)
        foot = Board.of(f"vb{k}") if k < 5 else Board(b.x, b.y, b.turn, v("vb.long"), v("vb.wide"))      # box 5: the feet of the others [ONE]
        for tag, side in (("a", -1), ("b", 1)):                # its lower edge on the floor, its upper one on the box
            r.slab(f"vault_{k}_skirt_{tag}", "skirt", (foot.at(-1, side, 0.018), foot.at(1, side, 0.018), foot.at(-1, side * b.wide / foot.wide, v("v.skirt")))
                   if side < 0 else (foot.at(1, side, 0.018), foot.at(-1, side, 0.018), foot.at(1, side * b.wide / foot.wide, v("v.skirt"))))
        for i, (p, q) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1)), 1):      # paint: the orange edges
            m = b.at(p, q, (0.05 + top) / 2)
            r.add(f'<geom name="{r.name(f"vault_{k}_edge_{i}")}" class="orange" type="box" size="{n(0.022, 0.022, (top - 0.05) / 2)}" pos="{n(*field(m))}" euler="0 0 {n(math.degrees(b.turn))}"/>')
    for k, (south, north) in enumerate(((1, 3), (1, 3), (2, 4), (2, 4)), 1):      # each from the north face of one box to the south face of the other
        x = lambda y: V[f"b{k}.xs"] + (V[f"b{k}.xn"] - V[f"b{k}.xs"]) * (y + 5.5) / (V[f"b{k}.yn"] + 5.5)
        a, b = v(f"v{south}.y") + v("v.wide") / 2, v(f"v{north}.y") - v("v.wide") / 2
        r.tube(f"bar_{k}", (x(a), a, v("bars.z")), (x(b), b, v("bars.z")), "bright")
    r.box("step_1", "vault", Board.of("s1"), 0.0, v("s1.top"))
    r.box("step_2", "vault", Board.of("s2"), 0.0, v("s2.top"))

    r.note("North-west: two weight benches before the racks.  Bench B stands by its seat's corners, read from two places, and 0.43 m high as such benches are [ONE]; "
           "bench A by its two feet, its seat like that of B [ONE].")
    bench = {"b": Board(v("bB.x"), v("bB.y"), round(V["bB.turn"], 3), v("bB.long"), v("bB.wide"))}
    dx, dy = V["baf.nx"] - V["baf.sx"], V["baf.ny"] - V["baf.sy"]
    bench["a"] = Board(round((V["baf.nx"] + V["baf.sx"]) / 2, 2), round((V["baf.ny"] + V["baf.sy"]) / 2, 2), round(math.atan2(dy, dx), 3), round(math.hypot(dx, dy) + 0.10, 2), v("bB.wide"))
    for tag, b in sorted(bench.items()):
        r.box(f"bench_{tag}", "vault", b, v("bB.top") - 0.06, v("bB.top"), pieces=4)
        for end, a in (("1", -0.85), ("2", 0.85)):
            r.post(f"bench_{tag}_leg_{end}", *b.at(a, 0, 0)[:2], v("bB.top") - 0.06, "dark")

    r.note("The middle of the hall: two low six-sided posts on six-sided plates, a long low box, a long trestle before the door [its east end and its legs from one place: ONE], the reception desk.")
    for k in (1, 2):
        r.hexagon(f"hex_{k}_plate", "plate", v(f"g{k}.x"), v(f"g{k}.y"), round(V[f"h{k}.turn"], 3), v("hexp.d"), 0.0, 0.018)
        r.hexagon(f"hex_{k}_post", "vault", v(f"h{k}.x"), v(f"h{k}.y"), round(V[f"h{k}.turn"], 3), v("hex.d"), 0.0, v("hex.top"))
    r.box("low_box", "vault", Board.of("dark"), 0.0, v("dark.top"), pieces=3)
    w, e = (v("hu.wx"), v("hu.wy"), v("hu.z")), (v("hu.ex"), v("hu.ey"), v("hu.z"))
    r.tube("trestle_bar", w, e, "dark")
    for tag, p in (("w", w), ("e", e)):
        for side, k in (("s", 1), ("n", -1)):                  # the south-west foot was read [ONE]; the others stand like it
            r.tube(f"trestle_leg_{tag}{side}", p, (round(p[0] + k * (V["huf.sx"] - V["hu.wx"]), 2), round(p[1] + k * (V["huf.sy"] - V["hu.wy"]), 2), TUBE), "dark")
    r.plan("desk", "wood", v("desk.wx"), v("desk2.ex"), round((V["desk.wy"] + V["desk.ey"]) / 2, 2), round((V["desk.wy"] + V["desk.ey"]) / 2 + 0.6, 2), 0.0, v("desk.top"))

    r.note("The rail frame at the edge of the black floor: two high posts in the south, two lower ones in the north, level rails between them, and two tubes on the floor.")
    c = {k: (v(f"r{k}.x"), v(f"r{k}.y")) for k in ("nw", "ne", "sw", "se")}
    foot = v("r.foot")
    for k in ("nw", "ne"):
        r.post(f"frame_post_{k}", *c[k], v(f"r{k}.top"))
    for k in ("sw", "se"):
        r.post(f"frame_post_{k}", *c[k], v("rs.top"))
    for tag, zw, ze in (("top", v("rnw.top"), v("rne.top")), ("mid", v("rnw.mid"), v("rne.mid")), ("low", foot, foot)):
        r.tube(f"frame_n_{tag}", (*c["nw"], zw), (*c["ne"], ze))
    for tag, z in (("top", v("rs.top")), ("mid", v("rs.mid")), ("low", v("rs.low")), ("foot", foot)):
        r.tube(f"frame_s_{tag}", (*c["sw"], z), (*c["se"], z))
    r.tube("frame_w", (*c["nw"], v("rnw.top")), (*c["sw"], v("rs.mid")))
    r.tube("frame_e", (*c["ne"], v("rne.top")), (*c["se"], v("rs.mid")))
    r.tube("frame_floor_w", (v("rb.wnx"), v("rb.wny"), TUBE), (v("rb.wsx"), v("rb.wsy"), TUBE))      # [its south end: ONE]
    r.tube("frame_floor_e", (v("rb.enx"), v("rb.eny"), TUBE), (v("rb.esx"), v("rb.esy"), TUBE))

    r.note("The light blocks: a low block from the north wall, a cube, a second low block to the big platform, the platform with a high slab upright against its east side; "
           "west of it three upright slabs, open to the north; a slab that stands turned before the stairs.")
    r.box("block_1", "light", Board.of("block1"), 0.0, v("block1.top"))
    r.box("cube", "light", Board.of("cube"), 0.0, v("cube.top"))
    r.box("block_2", "light", Board.of("block2"), 0.0, v("block2.top"), pieces=2)
    r.box("platform", "light", Board.of("p"), 0.0, v("p.top"))
    r.box("slab_high", "light", Board.of("sl"), 0.0, v("sl.top"))
    q, wall = Board.of("q"), round((V["q.wide"] - V["qi.wide"]) / 2, 2)
    for tag, b in (("e", -1), ("w", 1)):
        m = q.at(0, b * (1 - wall / q.wide), 0)
        r.box(f"bay_{tag}", "light", Board(m[0], m[1], q.turn, q.long, wall), 0.0, v("q.top"))
    m = q.at(-1 + wall / q.long, 0, 0)
    r.box("bay_s", "light", Board(m[0], m[1], q.turn, wall, q.wide - 2 * wall), 0.0, v("q.top"))      # [ONE: seen from above in the south-east]
    r.box("slab_stairs", "light", Board.of("w1"), 0.0, v("w1.top"), pieces=6)

    r.note("The stairs to the gallery with the post at their foot; closed below [their slope from one place: ONE; the single steps: EST].")
    x0, x1, y0, y1 = v("st.tx"), round((V["st.nx"] + V["st.sx"]) / 2, 2), v("st.sy"), v("st.ny")
    for k in range(STEPS):
        run = (x1 - x0) / STEPS
        r.plan(f"stairs_{k + 1}", "stairs", x1 - (k + 1) * run, x1 - k * run, y0, y1, 0.0, (k + 1) * v("st.tz") / STEPS)
    r.post("stairs_post", v("st.px"), v("st.py"), v("st.pz"))

    r.note("North-east: a table by the north wall, a low bar with hazard tape from it to the decks, a ladder that stands out from the wall [its height: ONE; its rungs are not modelled].")
    t = Board.of("t0")
    r.slab("table_n_top", "board", (t.at(-1, -1, v("t0.top")), t.at(1, -1, v("t0.top")), t.at(-1, 1, v("t0.top"))))
    for tag, a, b in (("sw", -1, -1), ("se", 1, -1), ("ne", 1, 1), ("nw", -1, 1)):
        r.post(f"table_n_leg_{tag}", *t.at(a * (1 - 0.07 / t.long), b * (1 - 0.07 / t.wide), 0)[:2], v("t0.top") - under)
    r.tube("tape_bar", (v("tape.wx"), v("tape.wy"), v("tape.z")), (v("tape.ex"), v("tape.ey"), v("tape.z")), "hazard")
    r.tube("ladder_n", (v("lad1.nx"), v("lad1.ny"), TUBE), (v("lad1.nx"), v("lad1.ny"), 4.0), "dark")
    r.tube("ladder_s", (v("lad1.sx"), v("lad1.sy"), TUBE), (v("lad1.sx"), v("lad1.sy"), 4.0), "dark")

    r.note("The big deck, three boards at one height on scaffold posts, with a rail at its south-east; a lower deck north-west of it; the pile of mats below; a closing board under the "
           "deck's south-east side [ONE: its lower edge is hidden]; a rail frame from the deck's corner to the west.")
    deck, t1 = v("t1.deck"), Board.of("t1")
    j = t1.at(V["t1.j"], -1, 0)                                # where the post stands at the south edge
    sw, nw = (v("mf.ex"), v("mf.ey")), (v("t1l.x"), v("t1l.y"))
    r.slab("deck_front", "board", (t1.at(-1, -1, deck), t1.at(1, -1, deck), t1.at(-1, 1, deck)))
    a, b, d = t1.at(1, -1, deck), (v("t1b.sx"), v("t1b.sy"), deck), t1.at(1, 1, deck)
    r.slab("deck_east", "board", (a, b, d))
    r.slab("deck_north", "board", ((v("t1c.sx"), v("t1c.sy"), deck), (v("t1c.ex"), round(v("t1c.sy") + v("t1c.ey") - v("t1c.wy"), 2), deck), (v("t1c.nx"), v("t1c.ny"), deck)))
    r.post("deck_post_sw", *sw, deck - under)
    r.post("deck_post_nw", *nw, 2.66)                          # [its top: ONE]
    r.post("deck_post_s", j[0], j[1], v("t1.rail"))
    r.post("deck_post_se", v("t1b.sx"), v("t1b.sy"), v("t1.rail"))
    r.post("deck_post_e", v("t1b.nx"), v("t1b.ny"), v("uf.top"))
    r.post("deck_post_ne", v("t1c.ex"), v("t1c.ey"), v("uf.top"))
    r.tube("deck_top_e", (v("t1b.nx"), v("t1b.ny"), v("uf.top")), (v("t1c.ex"), v("t1c.ey"), v("uf.top")))      # [ONE, and the height of the post below its north end]
    r.post("deck_post_n", v("t1c.nx"), v("t1c.ny"), deck - under)
    r.tube("deck_rail_s", (j[0], j[1], v("t1.rail")), (v("t1b.sx"), v("t1b.sy"), v("t1.rail")))
    z = deck - under
    for tag, p, q in (("s", sw, (v("t1b.sx"), v("t1b.sy"))), ("m", nw, (v("t1b.nx"), v("t1b.ny"))), ("n", (v("t1c.nx"), v("t1c.ny")), (v("t1c.ex"), v("t1c.ey"))),
                      ("w", sw, nw), ("e", (v("t1b.sx"), v("t1b.sy")), (v("t1c.ex"), v("t1c.ey")))):
        r.tube(f"deck_rim_{tag}", (*p, z), (*q, z))
    r.box("deck_panel", "board", Board((j[0] + V["t1b.sx"]) / 2, (j[1] + V["t1b.sy"]) / 2, 0.0, V["t1b.sx"] - j[0] - 0.1, 0.018), 0.02, z - TUBE)
    pn = (v("pn.x"), v("pn.y"))
    t3 = Board.of("t3")
    r.slab("low_deck_top", "board", (t3.at(-1, -1, v("t3.top")), t3.at(1, -1, v("t3.top")), t3.at(-1, 1, v("t3.top"))))
    r.post("low_deck_post", *pn, 2.63)                         # [its top: ONE]
    r.tube("low_deck_rim_w", (*pn, v("t1l.z")), (*nw, v("t1l.z")))
    r.tube("low_deck_rim_e", (v("t1c.nx"), v("t1c.ny"), v("t1l.z")), (v("t1c.sx"), v("t1c.sy"), v("t1l.z")))
    r.post("low_deck_post_e", v("t1c.sx"), v("t1c.sy"), deck - under)
    r.tube("low_deck_foot", (*pn, v("pn.low")), (*nw, v("pn.low")))
    r.tube("low_deck_rail", (*pn, v("pn.z")), (v("t1c.nx"), v("t1c.ny"), v("pn.z")))
    r.box("mats", "mat", Board.of("mat"), 0.0, v("mat.top"))
    mw = (v("mf.wx"), v("mf.wy"))
    r.post("mat_rail_post", *mw, v("mf.top"))
    r.tube("mat_rail_top", (*mw, v("mf.top")), (*sw, v("mf.top")))
    r.tube("mat_rail_mid", (*mw, v("mf.mid")), (*sw, v("mf.mid")))

    r.note("A low rail frame east of the platform and a loose board on two rails from it to the deck's rail frame.")
    f, z = Board.of("f2"), v("f2.top")
    p = {k: f.at(a, b, 0)[:2] for k, (a, b) in {"sw": (-1, -1), "se": (1, -1), "ne": (1, 1), "nw": (-1, 1)}.items()}
    for k, q in p.items():
        r.post(f"low_frame_post_{k}", *q, z)                   # [the south-east one: EST, by the others]
    for tag, a, b in (("n", "nw", "ne"), ("s", "sw", "se"), ("w", "nw", "sw")):
        r.tube(f"low_frame_top_{tag}", (*p[a], z), (*p[b], z))
        r.tube(f"low_frame_foot_{tag}", (*p[a], 0.05), (*p[b], 0.05))
    r.tube("low_frame_cross", f.at(V["f2.n2"], 1, z), f.at(V["f2.s2"], -1, z))
    r.tube("board_rail_1", f.at(V["f2.n1"], 1, z), (v("mf.jx"), v("mf.jy"), v("mf.top")))
    r.tube("board_rail_2", f.at(V["f2.n2"], 1, z), (*sw, v("mf.top")))
    b = Board.of("bd1")
    r.slab("loose_board", "board", (b.at(-1, -1, v("bd1.top")), b.at(1, -1, v("bd1.top")), b.at(-1, 1, v("bd1.top"))))

    r.note("South-east: a table whose two rails go on to the long low rail of the round frame, three posts of that rail on their black plates, and the high frame of four posts "
           "with rails round its top.  The round frame's bent rail and what stands farther east are left out.")
    t = Board.of("t2")
    r.slab("table_s_top", "board", (t.at(-1, -1, v("t2.board")), t.at(1, -1, v("t2.board")), t.at(-1, 1, v("t2.board"))))
    legs = {"n": (v("t2f.nwx"), v("t2f.nwy")), "s": (v("t2f.swx"), v("t2f.swy"))}
    rail = {"n": (v("t2e.nx"), v("t2e.ny")), "s": (v("t2e.sx"), v("t2e.sy"))}
    for k in "ns":
        r.post(f"table_s_leg_{k}", *legs[k], v("t2.board") - under)
        r.tube(f"table_s_rail_{k}", (*legs[k], v("t2.board") - under), (*rail[k], v("t2e.z")))
    r.tube("table_s_foot", (*legs["n"], 0.05), (*legs["s"], 0.05))
    x, z = round((V["lr1.xn"] + V["lr1.xs"]) / 2, 2), v("lr1.z")
    r.tube("long_rail", (x, p["se"][1], z), (x, v("plF.y"), z))
    for k in "HGF":
        r.post(f"long_rail_post_{k.lower()}", x, v(f"pl{k}.y"), z)
        r.box(f"plate_{k.lower()}", "plate", Board(v(f"pl{k}.x"), v(f"pl{k}.y"), 0.0, v("pls.long"), v("pls.wide")), 0.0, 0.01)      # [their size: that of A and C]
    high = {k: ((V[f"k{i}.x"] + V[f"pl{c}.x"]) / 2, (V[f"k{i}.y"] + V[f"pl{c}.y"]) / 2) for k, i, c in (("nw", 2, "A"), ("sw", 3, "B"), ("ne", 1, "C"), ("se", 4, "D"))}
    for k, q in high.items():
        r.post(f"high_post_{k}", *q, v("k.top"))
        r.box(f"plate_high_{k}", "plate", Board(*q, 0.0, *((v("plB.long"), v("plB.wide")) if k == "sw" else (v("pls.long"), v("pls.wide")))), 0.0, 0.01)
    for tag, a, b in (("w", "nw", "sw"), ("e", "ne", "se"), ("n", "nw", "ne"), ("s", "sw", "se")):
        r.tube(f"high_top_{tag}", (*high[a], v("k.top")), (*high[b], v("k.top")))
    for tag in ("mid", "low"):
        q = "km" if tag == "mid" else "kl"
        r.tube(f"high_{tag}_e", (*high["ne"], v(f"{q}.zn")), (*high["se"], v(f"{q}.zs")))
    top, red = Board.of("fm"), Board.of("fmb") if "fmb.x" in V else Board(v("fm.x"), v("fm.y"), round(V["fm.turn"], 3), v("fmb.long"), v("fmb.wide"))
    for k, colour in enumerate(("red", "yellow", "teal")):     # a stack of three foam trapezes
        share = (k + 0.5) / 3
        side = lambda s: getattr(red, s) + (getattr(top, s) - getattr(red, s)) * share
        r.box(f"foam_{colour}", f"foam_{colour}", Board(top.x, top.y, top.turn, side("long"), side("wide")), k * v("fm.top") / 3, (k + 1) * v("fm.top") / 3)

    r.note("The hall: its north wall and the wall under the gallery [ONE], see-through here; and two closed zones, see-through too, where this file ends the floor because the gym's equipment stands "
           "there: the racks along the north wall as far as the desk [their front posts: ONE; the rest EST] and the space behind the desk [EST].")
    r.plan("hall_north", "hall", WEST - 1.0, EAST + 1.0, 0.0, 0.10, 0.0, 2.5)
    r.plan("hall_south", "hall", WEST - 1.0, v("st.tx"), SOUTH - 0.10, SOUTH, 0.0, 2.5)
    r.plan("zone_racks", "hall", WEST - 1.0, v("desk.wx"), RACKS, 0.0, 0.0, 2.0)
    r.plan("zone_desk", "hall", v("desk.wx"), v("desk2.ex"), round((V["desk.wy"] + V["desk.ey"]) / 2 + 0.6, 2), 0.0, 0.0, 2.0)
    return r


HEAD = """<!--
  "Ultimate Tag at The Chainstore, London", World Chase Tag, December 2015: the parkour gym of Parkour Generations, metric
  MuJoCo MJCF.  WRITTEN BY make_wct2015.py: change that, not this.

  Frame: origin = middle of the field, +x = east, +y = north (the wall with the double door and the gym's sign), +z = up,
  metres and degrees.  The hall's own bearings are not known: north is a name here.

  Source: World Chase Tag's video of the event, "Ultimate Tag at The Chainstore, London" (youtu.be/59zZFmS4Jgw), at 1920 x 1080:
  @@READ@@ pixels read one by one in 12 frames from 9 camera places, fitted together; two more frames that the fit never saw are
  foretold to @@SEEN@@ cm (median).  Scale: the vault boxes, 1.22 m long.  make_wct2015.py marks what was seen from one place only
  and what is estimated.
  Movable things (boxes, bars, foam, the loose board) stand as they stood from 62 to 79 s of the video.
  Not modelled: clamps, the climbing rope, the stairs' hand rails, rails above 2.5 m, ladders flat on the walls, windows and door, mats
  on the floor under the deck, the tyres, boxes and one more slab beyond the field's south line.

  FOR A ROBOT THAT ONLY WALKS.  @@FLOOR@@
-->
<mujoco model="wct_2015">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="1600" offheight="1200"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.68 0.85" rgb2="0.85 0.90 0.95" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.60 0.59 0.58" rgb2="0.57 0.56 0.55" width="512" height="512"/>
    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.0"/>
    <material name="rubber" rgba="0.17 0.17 0.21 1"/>
    <material name="vault" rgba="0.12 0.11 0.13 1" specular="0.2" shininess="0.2"/>
    <material name="skirt" rgba="0.36 0.34 0.35 1" specular="0.1" shininess="0.1"/>
    <material name="orange" rgba="0.86 0.36 0.12 1"/>
    <material name="light" rgba="0.80 0.78 0.70 1" specular="0.1" shininess="0.1"/>
    <material name="board" rgba="0.27 0.20 0.23 1" specular="0.3" shininess="0.3"/>
    <material name="wood" rgba="0.78 0.62 0.42 1" specular="0.1" shininess="0.1"/>
    <material name="galvanized" rgba="0.62 0.64 0.66 1" specular="0.4" shininess="0.4"/>
    <material name="bright" rgba="0.82 0.83 0.85 1" specular="0.4" shininess="0.4"/>
    <material name="dark" rgba="0.08 0.08 0.09 1" specular="0.3" shininess="0.3"/>
    <material name="hazard" rgba="0.80 0.76 0.20 1"/>
    <material name="plate" rgba="0.16 0.16 0.18 1"/>
    <material name="mat" rgba="0.86 0.36 0.52 1"/>
    <material name="foam_red" rgba="0.62 0.12 0.18 1"/>
    <material name="foam_yellow" rgba="0.86 0.78 0.12 1"/>
    <material name="foam_teal" rgba="0.12 0.55 0.52 1"/>
    <material name="hall" rgba="0.86 0.90 0.84 0.16"/>
    <material name="wall" rgba="0.6 0.75 0.9 0.12"/>
  </asset>

  <default>
    <!-- Contact as in wct_quad.xml: stiffer than MuJoCo's default, so that what lands on an 18 mm board stops within it. -->
    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>
    <default class="vault"><geom material="vault"/></default>
    <default class="skirt"><geom material="skirt"/></default>
    <default class="light"><geom material="light"/></default>
    <default class="board"><geom material="board"/></default>
    <default class="wood"><geom material="wood"/></default>
    <default class="stairs"><geom material="light"/></default>
    <default class="steel"><geom material="galvanized"/></default>
    <default class="bright"><geom material="bright"/></default>
    <default class="dark"><geom material="dark"/></default>
    <default class="hazard"><geom material="hazard"/></default>
    <default class="plate"><geom material="plate"/></default>
    <default class="mat"><geom material="mat"/></default>
    <default class="foam_red"><geom material="foam_red"/></default>
    <default class="foam_yellow"><geom material="foam_yellow"/></default>
    <default class="foam_teal"><geom material="foam_teal"/></default>
    <default class="orange"><geom material="orange" contype="0" conaffinity="0" group="2"/></default>
    <default class="paint"><geom material="rubber" contype="0" conaffinity="0" group="2"/></default>
    <default class="limit"><geom rgba="0 0 0 0" contype="0" conaffinity="0" group="2"/></default>
    <default class="hall"><geom material="hall"/></default>
    <default class="wall"><geom material="wall"/></default>
  </default>

  <worldbody>
    <light name="overhead" pos="0 0 14" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>
    <camera name="top" pos="0 0 30" fovy="38"/>
    <camera name="persp" pos="-13 -15 12" xyaxes="1 -0.85 0 0.42 0.5 1" fovy="45"/>
    <camera name="gallery" pos="@@GALLERY@@" xyaxes="0.8 -0.6 0 0.22 0.29 0.93" fovy="62"/>
"""


def document(walls):
    hx, hy = HALF
    rows = build()
    rows.note("Paint: the black rubber floor in the west; its edge runs from the north wall to the south, turned by a degree and a half.")
    x_n, x_s = V["edge.x1"], V["edge.x1"] + (V["edge.x2"] - V["edge.x1"]) * (SOUTH - V["edge.y1"]) / (V["edge.y2"] - V["edge.y1"])
    parts = 6                                                  # the edge is not quite parallel to the wall: strips
    for k in range(parts):
        y1, y0 = NORTH + (SOUTH - NORTH) * k / parts, NORTH + (SOUTH - NORTH) * (k + 1) / parts
        x = x_n + (x_s - x_n) * (k + 0.5) / parts
        rows.add(f'<geom name="{rows.name(f"rubber_{k + 1}")}" class="paint" type="box" size="{n((x - WEST) / 2, (y1 - y0) / 2, 0.001)}" pos="{n(*field(((x + WEST) / 2, (y0 + y1) / 2)), 0.0005)}"/>')
    rows.note("Where the field ends; not drawn.")
    for name, x, y, sx, sy in (("line_east", hx, 0, 0.025, hy), ("line_west", -hx, 0, 0.025, hy), ("line_north", 0, hy, hx, 0.025), ("line_south", 0, -hy, hx, 0.025)):
        rows.add(f'<geom name="{rows.name(name)}" class="limit" type="box" size="{n(sx, sy, 0.001)}" pos="{n(x, y, 0.001)}"/>')
    if walls:
        rows.note("Four walls 2 m high, 1.0 m beyond the limits.")
        for name, x, y, sx, sy in (("wall_east", hx + 1.05, 0, 0.05, hy + 1.1), ("wall_west", -hx - 1.05, 0, 0.05, hy + 1.1),
                                   ("wall_north", 0, hy + 1.05, hx + 1.1, 0.05), ("wall_south", 0, -hy - 1.05, hx + 1.1, 0.05)):
            rows.add(f'<geom name="{rows.name(name)}" class="wall" type="box" size="{n(sx, sy, 1.0)}" pos="{n(x, y, 1.0)}"/>')
    seen = " and ".join(f"{c['median_cm']:g}" for c in FIT["checks"].values())
    text = HEAD.replace("@@FLOOR@@", FLOOR_NOTE).replace("@@READ@@", str(FIT["readings"] + FIT["loose_readings"])).replace("@@SEEN@@", seen)
    text = text.replace("@@GALLERY@@", n(*field((V["cam_f2254.x"], V["cam_f2254.y"], V["cam_f2254.z"]))))
    text += f'    <geom name="floor" type="plane" size="{n(hx + 4, hy + 4)} 0.1" material="floor"/>\n'
    text += "\n".join(rows.rows) + "\n"
    text += "    <!-- The chaser starts in the west hall, facing north; the evader at one of the eight places. -->\n"
    text += f'    <site name="spawn_chaser" pos="{n(*CHASER)} 0.8" size="0.03" rgba="1 0.3 0.2 0"/>\n'
    for k, (x, y) in enumerate(EVADERS, 1):
        text += f'    <site name="evader_start_{k}" pos="{n(x, y)} 0.8" size="0.03" rgba="0.2 0.4 1 0"/>\n'
    return text + "  </worldbody>\n</mujoco>\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare the files with what would be written")
    args = parser.parse_args()
    bad = 0
    for name, walls in (("wct_2015.xml", False), ("wct_2015_walls.xml", True)):
        text = document(walls)
        if args.check:
            if not (HERE / name).exists() or (HERE / name).read_text() != text:
                print(f"{name} is not what this script writes")
                bad += 1
        else:
            (HERE / name).write_text(text)
            print(f"wrote {name}: {text.count('<geom name=')} geoms")
    if args.check:
        print(f"make_wct2015 --check: {'FAIL' if bad else 'PASS'} ({sum(1 for k in V if '.' in k and not k.startswith('cam_'))} numbers of the fit)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
