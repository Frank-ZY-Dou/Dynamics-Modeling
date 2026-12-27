"""Readings for "Ultimate Tag at The Chainstore, London", World Chase Tag, December 2015, for views.py.

    python views.py wct2015_readings.py      # the fit again, about a minute and a half

SOURCE.  One video on World Chase Tag's channel, "Ultimate Tag at The Chainstore, London" (youtu.be/59zZFmS4Jgw, uploaded on
17 December 2015), 1920 x 1080, 29.97 frames a second: people training in the parkour gym of Parkour Generations play tag, first
without touching the ground, then over the whole hall.  A picture is named by its number in the video: "f2190" is frame 2190, at
2190 x 1001 / 30000 = 73.07 s.  Twelve pictures from nine camera places: the top of the gallery's stairs in two shots (f1964; f2190,
f2254, f2308, one slow pan), four places on the floor at a man's height (f1799, f1874, f2037, f2075), and a camera on a player's head
from three high places (f0591 on the tall box in the east; f0763 and f1653 on the platform; f1541 on the round frame).  Two more
pictures, f0975 and f1505, are kept out of the fit and check it (CHECKS).  Two other videos of the channel show the same hall with
other layouts (QiqztJM3mRA, eN86HD5uYAo); one frame of the first showed what the vault boxes' feet are; nothing was measured in them.

LENS.  A GoPro: a point at the angle t from the axis is seen focal t (1 + k1 t^2 + k2 t^4) from the picture's middle.  k1 and k2 come from
matches found by a program between 48 gallery frames (43 435 points, median miss 0.82 px) and are held; the focal length is fitted, one for
the gallery's and the floor's shots, one with a k1 and k2 of its own for the head camera.  40 of 45 straight lines of the hall come
out straight to 0.26 px (median), though they bow by up to 25 px in the picture.  From 76.3 s to 78.2 s the film's editor zoomed into the
shot by 1.7: f2308 has a focal length of its own.

FRAME.  Metres; x along the north wall to the east, y to the north, z up; origin where the edge of the black rubber floor meets the
north wall.  "North" is the wall with the double door and the gym's sign; the hall's own bearings are not known.  z = 0 is the floor.

SCALE.  One length is taken from outside the pictures: the vault boxes are 1.22 m long, a sheet of 4 ft.  With it eight widths of boards
that should be 4 ft come out at 1.20 to 1.28 m, 1.235 in the mean, and a man on the cube 1.82 and 1.85 m tall in two pictures.  The
scale is good to 2 or 3 per cent.

WHAT CHECKS IT.  Parts built alike, read apart, come out alike: the sides and heights of the light platforms and slabs 1.54 to 1.57 m (seven
readings of one size), the two rail frames 2.38 to 2.39 m long.  The four posts of the high frame, read at their tops from the gallery and the
floor, stand over their base plates, read from above, within 1 to 9 cm.  The two pictures that the fit never saw are foretold to 3.9 and
4.8 cm (median; worst 20 cm, at the loose slab before the stairs).  The finished arena, drawn into all fourteen pictures, lies on the things there.
"""
import math


SIZE, CAMERAS, READINGS, START, ROLL = {}, {}, [], {}, {}
FIXED = {"bB.top": 0.43, "0": 0.0, "north.y": 0.0, "edge.x1": 0.0, "edge.y1": -1.0, "edge.y2": -8.0, "v.long": 1.22, "lens.k1": 0.0554, "lens.k2": 0.0025}
PIXEL = 2.0

# ---- cameras: place, yaw, pitch down, roll; the lens is one for all pictures of a kind
PICTURES = {
    "f2190": ("G1", (0.0, -10.3, 4.2), (-0.166, 0.440, -0.019)),
    "f2308": ("G1", (0.0, -10.3, 4.2), (1.052, 0.290, -0.004)),
    "f1964": ("G2", (-1.73, -12.47, 5.16), (-0.616, 0.503, -0.120)),
    "f1874": ("F2", (6.14, -8.10, 1.90), (-0.340, -0.166, -0.006)),
    "f2254": ("G1", (0.29, -11.44, 4.90), (0.552, 0.389, 0.148)),
    "f2037": ("F3", (5.78, -4.17, 1.70), (-2.687, -0.109, 0.006)),
    "f2075": ("F4", (6.05, -10.68, 1.68), (2.031, -0.186, -0.031)),
    "f1799": ("F1", (6.57, -8.22, 1.59), (1.502, -0.338, -0.085)),
    "f1653": ("H", (3.96, -9.94, 2.95), (2.821, 1.170, -0.007)),
    "f0763": ("H", (4.48, -9.68, 3.15), (2.949, 0.800, -0.055)),
    "f0591": ("H", (12.07, -3.69, 3.90), (-1.915, 1.222, -0.085)),
    "f1541": ("H", (9.39, -12.94, 5.49), (-0.630, 1.082, -0.084)),
}
FOCAL = {**{s: "lens.focal" for s in ("f2190", "f2254", "f1964", "f1874", "f1799", "f2075", "f2037")}, **{s: "head.focal" for s in ("f0591", "f1541", "f1653", "f0763", "f1505", "f0975")}}          # fitted apart they came to 870-893: one lens.  f2308 alone lies in the editor's zoom
# two pictures set aside at the start: the fit never sees them
ASIDE_PICTURES = {
    "f1505": ("H", (7.67, -4.75, 2.85), (-2.399, 0.988, 0.134)),
    "f0975": ("H", (9.32, -13.09, 5.48), (-1.076, 1.162, -0.020)),
}
for s, (kind, place3, turn3) in {**PICTURES, **ASIDE_PICTURES}.items():
    lens = "head" if kind == "H" else "lens"
    SIZE[s] = (1920, 1080)
    CAMERAS[s] = (*(f"cam_{s}.{n}" for n in ("x", "y", "z", "yaw", "pitch", "roll")), FOCAL.get(s, f"cam_{s}.focal"), f"{lens}.k1", f"{lens}.k2")
    START.update({f"cam_{s}.{n}": v for n, v in zip(("x", "y", "z", "yaw", "pitch", "roll"), (*place3, *turn3))})
    ROLL[f"cam_{s}.roll"] = 3.0 if kind == "H" else 0.12
    START[FOCAL.get(s, f"cam_{s}.focal")] = 880.0                              # one for each picture: the film's editor zoomed into some shots


# ---- boards and boxes: middle x, y, turn of the long side from east, long, wide, heights; first guesses.  A name in place of a number is shared.
GUESS = {
    "v1": (-5.40, -5.93, 0.02, "v.long", "v.wide", {"top": 0.95}),           # vault boxes with a slanted skirt along both long sides
    "v2": (-3.59, -6.40, -0.03, "v.long", "v.wide", {"top": 0.95}),
    "v3": (-5.44, -3.37, 0.04, "v.long", "v.wide", {"top": 0.95}),
    "v4": (-3.78, -3.29, 0.04, "v.long", "v.wide", {"top": 0.76}),           # lower than the three others
    "v5": (-8.90, -7.40, 1.57, "v.long", "v.wide", {"top": 0.60}),           # a fifth box in the far west, lower
    "s1": (-7.80, -5.80, 1.08, 0.50, 0.35, {"top": 0.15}),                   # a small step
    **{f"vb{i}": (dict(zip((1, 2, 3, 4), (-5.88, -3.95, -5.68, -3.92)))[i], f"v{i}.y", f"v{i}.turn", "vb.long", "vb.wide", {}) for i in (1, 2, 3, 4)},      # their feet: the lower edges of the two skirts, taken as far out in front as behind
    "bB": (-7.60, -2.45, 0.6, 1.10, 0.28, {"top": 0.45}),                    # the nearer one of two benches in the north-west
    "mat": (6.85, -4.45, 0.0, 1.00, 0.95, {"top": 0.45}),                    # the pile of mats under the deck: its pink top
    "bd1": (7.25, -6.00, 1.57, 1.80, 0.60, {"top": 1.17}),                   # the dark board from the mat frame to the low frame f2
    "s2": (-1.60, -7.40, 0.0, 0.45, 0.35, {"top": 0.20}),                    # another, nearer
    "dark": (1.97, -4.70, 0.02, 1.50, 0.30, {"top": 0.30}),                  # the long dark box
    "block1": (4.20, -1.70, 1.57, 3.10, 0.42, {"top": 0.50}),                # the light block from the north wall
    "cube": (4.55, -4.60, 1.57, 0.99, 0.95, {"top": 0.85}),                  # the light cube with the slots
    "block2": (4.85, -6.60, 1.57, 3.00, 0.42, {"top": 0.50}),                # the light block from the cube to the platform
    "t0": (5.90, -0.85, 0.05, 1.25, 1.20, {"top": 0.75}),                    # the table by the north wall
    "t1": (9.20, -4.40, 0.0, 2.20, 1.20, {"deck": 1.35, "rail": 2.05}),      # the big deck: its front board
    "t3": (8.05, -3.30, 0.0, 1.22, 1.22, {"top": 0.69}),                    # the lower deck west of its north board
    "td": (13.10, -4.10, 0.0, 1.70, 1.20, {"top": 2.75}),                    # the tall dark box
    "fm": (11.45, -6.42, 0.0, 0.50, 0.90, {"top": 0.95}),                    # the foam stack: its teal top
    "fmb": ("fm.x", "fm.y", "fm.turn", 1.00, 0.98, {}),                      # and its red foot
    "f2": (8.20, -7.75, 0.0, 2.80, 1.00, {"top": 1.20}),                     # the low rail frame east of the platform
    "t2": (7.80, -12.10, 0.05, 1.50, 1.50, {"board": 0.90}),                 # the table in the south-east
    "p": (5.70, -9.20, 1.57, 2.00, 1.80, {"top": 1.10}),                     # the big light platform
    "sl": (6.60, -9.10, 1.57, 2.00, 0.12, {"top": 2.25, "base": "p.top"}),   # the slab that stands on the floor against its east side; its west face shows above the platform
    "plA": ("plA.x", "plA.y", 0.0, "pls.long", "pls.wide", {}), "plC": ("plC.x", "plC.y", 0.0, "pls.long", "pls.wide", {}),      # two of the small black plates
    "plB": (9.90, -10.05, 0.0, 0.55, 0.42, {}),                              # the black plate under the high frame's south-west post
    **{f"h{i}": (x, y, t, "hex.d", "hex.d", {}) for i, x, y, t in ((1, 0.90, -2.75, 0.72), (2, 2.60, -2.44, 0.56), (3, 12.07, -9.40, 0.59), (4, 12.0, -11.2, 0.10), (5, 12.0, -13.3, 0.5))},
    **{f"g{i}": (f"g{i}.x" if i < 3 else f"h{i}.x", f"g{i}.y" if i < 3 else f"h{i}.y", f"h{i}.turn", "hexp.d", "hexp.d", {}) for i in range(1, 6)},      # their hexagonal plates
    "q": (1.15, -9.40, 1.57, 1.55, 1.65, {"top": 1.58}),                     # the second light platform, west of the first: hollow, open to the north
    "qi": ("q.x", "q.y", "q.turn", "q.long", 1.40, {"top": "q.top"}),        # its inside: between the two upright slabs
    "w1": (4.66, -12.10, 2.13, 1.57, 0.13, {"top": 1.57}),                   # the light slab that stands before the stairs, its long side to the north-west
    "pl4": (12.36, -13.52, 0.38, 0.62, 0.50, {}),                            # the black plate under the post q1
}
NORTHWARD = {"block1", "cube", "block2", "v5", "p", "sl", "q", "qi", "bd1"}
BOARDS = {}
TOP = {}
for b, (x, y, turn, long, wide, tops) in GUESS.items():
    BOARDS[b] = (*(v if isinstance(v, str) else f"{b}.{n}" for n, v in zip(("x", "y", "turn"), (x, y, turn))), long if isinstance(long, str) else f"{b}.long", wide if isinstance(wide, str) else f"{b}.wide")
    START.update({f"{b}.{n}": v for n, v in zip(("x", "y", "turn"), (x, y, turn)) if not isinstance(v, str)})
    for n, v in (("long", long), ("wide", wide)):
        if not isinstance(v, str):
            START[f"{b}.{n}"] = v
    for n, v in tops.items():
        TOP[b, n] = v if isinstance(v, str) else f"{b}.{n}"
        if not isinstance(v, str):
            START[f"{b}.{n}"] = v
START.update({"pls.long": 0.34, "pls.wide": 0.32, "v.skirt": 0.12, "vb.long": 1.30, "vb.wide": 0.80, "v.wide": 0.48, "hex.d": 0.37, "hexp.d": 0.87})
TUBES = {"edge": ("edge.x1", "edge.y1", "0", "edge.x2", "edge.y2", "0"),
         **{b: (f"{b}.xs", "bars.ys", "bars.z", f"{b}.xn", f"{b}.yn", "bars.z") for b in ("b1", "b2", "b3", "b4")},      # the bars between the vault boxes, level and alike high
         "kmid": ("km.xn", "km.yn", "km.zn", "km.xs", "km.ys", "km.zs"), "klow": ("kl.xn", "km.yn", "kl.zn", "kl.xs", "km.ys", "kl.zs"),      # the high frame's two rails on its east side
         "hu": ("hu.wx", "hu.wy", "hu.z", "hu.ex", "hu.ey", "hu.z"),                                                     # the bar of the low trestle before the door
         "tape": ("tape.wx", "tape.wy", "tape.z", "tape.ex", "tape.ey", "tape.z"),                                      # a low bar with hazard tape from table t0 to the deck
         "gwall": ("gw.x1", "gw.y", "0", "gw.x2", "gw.y", "0"),                                                         # the foot of the wall under the gallery
         "lr1": ("lr1.xn", "lr1.yn", "lr1.z", "lr1.xs", "lr1.ys", "lr1.z")}                                             # the round frame's low rail, west side
FIXED.update({"gw.x1": -4.0, "gw.x2": -11.0, "km.yn": -8.4, "km.ys": -9.95, "bars.ys": -5.5, "lr1.yn": -8.4, "lr1.ys": -12.9})
START.update({"bars.z": 0.75, "lr1.xn": 8.75, "lr1.xs": 8.80, "lr1.z": 1.13, "b1.xs": -6.0, "b2.xs": -5.5, "b3.xs": -4.3, "b4.xs": -3.7, "b1.xn": -5.9, "b2.xn": -5.4, "b3.xn": -4.2, "b4.xn": -3.6,
              **{f"b{i}.yn": -3.05 for i in range(1, 5)}})     # the edge of the black floor
START["edge.x2"] = 0.0
START.update({"n3.m1": 6.0, "n3.m2": 6.5, "n3.m3": 7.0, "n3.t": 2.5, "n3.b": 2.0})


def corner(board, name):
    """(a, b) on a board for a corner named by the compass; for one letter a point somewhere on that edge."""
    ew = {"w": -1, "e": 1}.get(next((c for c in name if c in "we"), ""), "?")
    ns = {"s": -1, "n": 1}.get(next((c for c in name if c in "sn"), ""), "?")
    return (ns, ew if ew == "?" else -ew) if board in NORTHWARD else (ew, ns)


# points of their own: words -> names of x, y, z
FREE = {
    "t2 foot nw": ("t2f.nwx", "t2f.nwy", "0"), "t2 frame foot_sw": ("t2f.nwx", "t2f.nwy", "0"), "t2 foot sw": ("t2f.swx", "t2f.swy", "0"),      # the table's two west feet
    "hu top w": ("hu.wx", "hu.wy", "hu.z"), "hu top e": ("hu.ex", "hu.ey", "hu.z"), "hu foot ws": ("huf.sx", "huf.sy", "0"),                                 # the low trestle before the door
    "bB foot ws": ("bbf.wx", "bbf.wy", "0"), "bB foot es": ("bbf.ex", "bbf.ey", "0"), "bA foot s": ("baf.sx", "baf.sy", "0"), "bA foot n": ("baf.nx", "baf.ny", "0"),
    "rk3 foot": ("rk3.x", "rk3.y", "0"), "rk3 tag": ("rk3.x", "rk3.y", "rk.tag"), "rk4 tag": ("rk4.x", "rk4.y", "rk.tag"),                                        # two posts of the racks' front row
    "r.basew north": ("rb.wnx", "rb.wny", "0"), "r.basew south": ("rb.wsx", "rb.wsy", "0"), "r.basee north": ("rb.enx", "rb.eny", "0"), "r.basee south": ("rb.esx", "rb.esy", "0"),      # two tubes on the floor under frame r
    "swb foot_s": ("swb.x", "swb.ys", "0"), "swb foot_n": ("swb.x", "swb.yn", "0"), "swb top_n": ("swb.x", "swb.yn", "swb.top"),
    "st top": ("st.tx", "st.ny", "st.tz"), "tyre foot a": ("tya.x", "tya.y", "0"), "tyre foot b": ("tyb.x", "tyb.y", "0"), "tyre foot c": ("tyc.x", "tyc.y", "0"),
    "st fn": ("st.nx", "st.ny", "0"), "st post": ("st.px", "st.py", "0"), "st post_top": ("st.px", "st.py", "st.pz"), "st fs": ("st.sx", "st.sy", "0"), "wh corner": ("wh.x", "wh.y", "0"), "rd e": ("rd.ex", "rd.ey", "0"), "rd w": ("rd.wx", "rd.wy", "0"),      # the stairs' two stringers, the white wall's corner, the red door
    "pN joint": ("pn.x", "pn.y", "pn.z"), "pN foot": ("pn.x", "pn.y", "pn.low"), "tape w": ("tape.wx", "tape.wy", "tape.z"), "tape e": ("tape.ex", "tape.ey", "tape.z"),
    **{f"plate{c} centre": (f"pl{c}.x", f"pl{c}.y", "0") for c in "ACDFGH"},                                      # the round frame's black plates on the floor
    "t2 frame top_nw": ("t2e.nx", "t2e.ny", "t2e.z"), "t2 frame top_ne": ("t2e.sx", "t2e.sy", "t2e.z"),
    "ladN1 foot s": ("lad1.sx", "lad1.sy", "0"), "ladN1 foot n": ("lad1.nx", "lad1.ny", "0"),
    "door d1": ("door.x1", "door.y", "door.z1"), "door d2": ("door.x2", "door.y", "door.z1"), "door s1t": ("door.x3", "door.y", "door.z3"), "door s1b": ("door.x4", "door.y", "door.z4"),
    "door s2t": ("door.x5", "door.y", "door.z5"), "door s2b": ("door.x6", "door.y", "door.z6"), "sign tl": ("sign.x1", "north.y", "sign.z"), "sign tr": ("sign.x2", "north.y", "sign.z"),
    "bandn t": ("bn.x", "north.y", "band.top"), "bandn b": ("bn.x", "north.y", "band.bot"),
    "desk top w": ("desk.wx", "desk.wy", "desk.top"), "desk top e": ("desk.ex", "desk.ey", "desk.top"), "desk foot w": ("desk.wx", "desk.wy", "0"), "desk foot e": ("desk.ex", "desk.ey", "0"),
    "desk2 foot e": ("desk2.ex", "desk2.ey", "0"), "desk2 foot w": ("desk2.wx", "desk2.wy", "0"),
    "t1 deck right_back": ("t1b.sx", "t1b.sy", "t1.deck"), "t1 deck back_mid": ("t1b.nx", "t1b.ny", "t1.deck"),       # the east board's two east corners
    "t1 deck left_back": ("t1c.nx", "t1c.ny", "t1.deck"), "t1 deck c_sw": ("t1c.sx", "t1c.sy", "t1.deck"),             # the north board's two west corners
    "td top far": ("td.fx", "td.fy", "td.top"),                                                                   # its north side is longer than its south side
    "k1 foot": ("k1f.x", "k1f.y", "0"), "bent junction": ("bj.x", "bj.y", "k.top"), "stub1 top": ("stub1.x", "stub1.y", "stub1.top"),
    "mf w_mid": ("mf.wx", "mf.wy", "mf.mid"), "mf top_j": ("mf.jx", "mf.jy", "mf.top"),
    "rail1 c": ("t1b.sx", "t1b.sy", "t1.rail"), "t1.pe top": ("t1b.sx", "t1b.sy", "t1.rail"), "t1.pe deck": ("t1b.sx", "t1b.sy", "t1.deck"), "t1.pe foot": ("t1b.sx", "t1b.sy", "0"),
    "t1.pm deck": ("t1b.nx", "t1b.ny", "t1.deck"), "t1.pm foot": ("t1b.nx", "t1b.ny", "0"), "uf post_foot": ("t1b.nx", "t1b.ny", "t1.deck"), "uf post_top": ("t1b.nx", "t1b.ny", "uf.top"),
    "uf rail_l": ("t1b.nx", "t1b.ny", "uf.rail"), "uf rail_r": ("t1b.sx", "t1b.sy", "uf.rail"),
    "t1.pn deck": ("t1c.ex", "t1c.ey", "t1.deck"), "t1.pn foot": ("t1c.ex", "t1c.ey", "0"), "t1.pn top": ("t1c.ex", "t1c.ey", "t1n.top"), "t1 deck c_nw": ("t1c.wx", "t1c.wy", "t1.deck"),
    "mf top_w": ("mf.wx", "mf.wy", "mf.top"), "mf top_e": ("mf.ex", "mf.ey", "mf.top"), "mf w_foot": ("mf.wx", "mf.wy", "0"), "mf e_foot": ("mf.ex", "mf.ey", "0"),
    "t1.pL foot": ("t1l.x", "t1l.y", "t1l.z"),
    "q1 foot": ("q1.x", "q1.y", "0"), "q1 fitting": ("q1.x", "q1.y", "q1.fit"),
    "stub1 foot": ("stub1.x", "stub1.y", "0"),
    "k1 top": ("k1.x", "k1.y", "k.top"), "k2 top": ("k2.x", "k2.y", "k.top"), "k3 top": ("k3.x", "k3.y", "k.top"), "k4 top": ("k4.x", "k4.y", "k.top"),
}
START.update({"door.y": 0.1, **{f"door.x{i}": v for i, v in zip(range(1, 7), (1.2, 2.7, 2.5, 2.5, 2.5, 2.5))}, "door.z1": 2.4, "door.z3": 2.2, "door.z4": 1.4, "door.z5": 1.3, "door.z6": 0.5,
              "sign.x1": -2.4, "sign.x2": -0.6, "sign.z": 2.4, "bn.x": 8.6, "band.top": 2.4, "band.bot": 2.1, "n3.y": 0.1, "e3.x": 15.0, "e3.m1": -9.0, "e3.m2": -9.6, "e3.m3": -10.2, "e3.t": 2.4,
              "desk.wx": -2.9, "desk.wy": -2.5, "desk.ex": -0.9, "desk.ey": -2.4, "desk.top": 1.2, "desk2.ex": -0.5, "desk2.ey": -2.4, "desk2.wx": -0.8, "desk2.wy": -2.4})
START.update({"st.pz": 0.95, "st.px": 2.8, "st.py": -11.2, "st.nx": 2.4, "st.ny": -11.2, "st.sx": 2.6, "st.sy": -12.2, "wh.x": 3.0, "wh.y": -12.4, "rd.ex": 4.4, "rd.ey": -14.0, "rd.wx": 3.4, "rd.wy": -14.0})
START.update({"rk.tag": 0.1, "pn.low": 0.06, "g1.x": 0.9, "g1.y": -2.75, "g2.x": 2.6, "g2.y": -2.44, "t2f.nwx": 6.05, "t2f.nwy": -10.7, "t2f.swx": 6.0, "t2f.swy": -11.95, **{f"r{c}.{n}": v for c, x, y in (("nw", 0.0, -6.1), ("ne", 2.45, -6.2), ("sw", 0.0, -7.1), ("se", 2.4, -7.2)) for n, v in (("x", x), ("y", y))},
              "rnw.top": 1.12, "rnw.mid": 0.55, "rne.top": 1.03, "rne.mid": 0.5, "rs.top": 1.9, "rs.mid": 1.07, "rs.low": 0.53, "r.foot": 0.05, "hu.wx": 1.65, "hu.wy": -0.45, "huf.sx": 1.7, "huf.sy": -0.9, "hu.ex": 3.9, "hu.ey": -0.9, "hu.z": 0.45, "bbf.wx": -8.0, "bbf.wy": -2.65, "bbf.ex": -7.35, "bbf.ey": -2.15, "baf.sx": -9.34, "baf.sy": -2.97, "baf.nx": -9.06, "baf.ny": -1.95,
              "rk3.x": -8.6, "rk3.y": -1.65, "rk4.x": -7.25, "rk4.y": -1.85, "rb.wsx": -0.1, "rb.wsy": -7.8, "rb.wnx": 0.0, "rb.wny": -5.7, "rb.enx": 2.3, "rb.eny": -5.6, "rb.esx": 2.4, "rb.esy": -7.9, "swb.x": -10.55, "swb.ys": -8.34, "swb.yn": -7.55, "swb.top": 0.67,
              "st.tx": -0.33, "st.tz": 3.2, "tya.x": 6.34, "tya.y": -12.93, "tyb.x": 5.62, "tyb.y": -12.78, "tyc.x": 5.27, "tyc.y": -13.15,
              "gw.y": -12.05, "hex.top": 0.38, "hexl.top": 0.18})
START.update({"pn.x": 7.45, "pn.y": -2.65, "pn.z": 1.28, "tape.wx": 7.1, "tape.wy": -1.55, "tape.ex": 7.4, "tape.ey": -2.6, "tape.z": 0.35})
START.update({"plA.x": 10.0, "plA.y": -8.4, "plC.x": 11.5, "plC.y": -8.4, "plD.x": 11.4, "plD.y": -10.1, "plF.x": 8.8, "plF.y": -12.8, "plG.x": 8.9, "plG.y": -10.1, "plH.x": 8.9, "plH.y": -8.4,
              "t2e.nx": 8.7, "t2e.ny": -10.9, "t2e.sx": 8.7, "t2e.sy": -12.2, "t2e.z": 0.95})
START.update({"td.fx": 13.2, "td.fy": -3.1, "km.xn": 11.1, "km.xs": 11.2, "km.zn": 1.85, "km.zs": 1.85, "kl.xn": 11.1, "kl.xs": 11.2, "kl.zn": 0.8, "kl.zs": 0.8,
              "k1f.x": 11.2, "k1f.y": -8.6, "bj.x": 11.4, "bj.y": -10.8, "stub1.top": 0.4, "mf.mid": 0.5, "mf.jx": 7.02, "mf.jy": -5.1})
START.update({"lad1.sx": 9.2, "lad1.nx": 9.2, "lad1.sy": -0.5, "lad1.ny": -0.2, "head.k1": 0.0554, "head.k2": 0.0025, "uf.top": 3.3, "uf.rail": 2.4, "t1c.ex": 9.9, "t1c.ey": -2.6, "t1n.top": 2.6, "t1c.wx": 8.8, "t1c.wy": -1.5})
START.update({"t1b.sx": 11.3, "t1b.sy": -5.0, "t1b.nx": 11.0, "t1b.ny": -3.7, "t1c.nx": 9.2, "t1c.ny": -2.7, "t1c.sx": 9.6, "t1c.sy": -3.9, "mf.wx": 6.47, "mf.wy": -5.56, "mf.ex": 7.78, "mf.ey": -5.46,
              "mf.top": 1.2, "t1l.x": 8.1, "t1l.y": -3.9, "t1l.z": 0.4, "q1.x": 12.72, "q1.y": -13.52, "q1.fit": 1.9, "stub1.x": 14.0, "stub1.y": -12.0,
              "f2.n1": -0.2, "f2.n2": 0.2, "f2.s2": -0.2, "t1.seam": 0.35, "t1.j": 0.0,
              "k1.x": 11.5, "k1.y": -9.5, "k2.x": 10.5, "k2.y": -9.6, "k3.x": 10.6, "k3.y": -11.2, "k4.x": 11.6, "k4.y": -11.2, "k.top": 2.3})
# corners that the raw words call by their place in the picture, put to the compass
COMPASS = {"t1 deck left_front": "nw", "t1 deck front": "sw", 
           "td top s": "sw", "td top e": "se", "td top w": "nw", "td foot s": "sw", "td foot e": "se",
           "fm top fl": "nw", "fm top fr": "sw", "fm top br": "se", "fm top bl": "ne", "fm foot fl": "nw", "fm foot fr": "sw", "fm foot br": "se", "fm foot bl": "ne",
           "t2 board nw": "ne", "t2 board ne": "se", "t2 board se": "sw", "t2 board sw": "nw"}
W1 = {"nn_e": (1, -1), "nn_w": (1, 1), "ss_e": (-1, -1), "ss_w": (-1, 1), "e": ("?", -1), "w": ("?", 1)}      # nn, ss: its north-west and south-east end; e, w: its sides
ON = {**{f"w1 {k} {c}": ("w1", *q, "w1.top" if k == "top" else "0") for c, q in W1.items() for k in ("top", "floor")},
      "t2c nw": ("t2", -1, 1, "t2.board"), "t2c ne": ("t2", 1, 1, "t2.board"), "t2c se": ("t2", 1, -1, "t2.board"), "t2c sw": ("t2", -1, -1, "t2.board"),
      "plateB centre": ("plB", 0, 0, "0"), "plateE centre": ("pl4", 0, 0, "0"), **{f"pl1 {c}": ("plB", *q, "0") for c, q in (("nw", (-1, 1)), ("ne", (1, 1)), ("se", (1, -1)), ("sw", (-1, -1)))},
      "t1 deck seam_right": ("t1", 1, -1, "t1.deck"), "t1 deck right_joint": ("t1", "t1.j", -1, "t1.deck"), "rail1 a": ("t1", "t1.j", -1, "t1.rail"), 
      "f2 top n1": ("f2", "f2.n1", 1, "f2.top"), "f2 top n2": ("f2", "f2.n2", 1, "f2.top"), "f2 top s2": ("f2", "f2.s2", -1, "f2.top"), "t2 board north": ("t2", -1, 1, "t2.board"), "t2 board east": ("t2", 1, 1, "t2.board"), "t2 board south": ("t2", 1, -1, "t2.board"),
      "pl4 n": ("pl4", 1, 1, "0"), "pl4 e": ("pl4", 1, -1, "0"), "pl4 s": ("pl4", -1, -1, "0"), "pl4 w": ("pl4", -1, 1, "0"), "plq1 n": ("pl4", 1, 1, "0"), "plq1 e": ("pl4", 1, -1, "0"), "plq1 s": ("pl4", -1, -1, "0"), "plq1 w": ("pl4", -1, 1, "0")}


# which corner of a hexagon a word means in a picture: corner k stands at 60 k degrees from the turn (tools/hexes.py)
HEX = {"h1": {"foot front": 4, "foot right": 5, "foot left": 3, "plate front": 4, "plate right": 5, "plate a": 2, "plate b": 3, "plate c": 4, "plate d": 5, "top front": 4},
       "h2": {"foot front": 4, "foot right": 5, "foot left": 3, "plate front": 4, "plate right": 5, "plate left": 3, "plate back_right": 0, "top front": 4, "top left": 3, "top right": 5, "plate a": 2, "plate c": 4, "plate d": 5},
       "h3": {"f1799 plate w": 1, "f1799 plate e": 4, "f2075 plate w": 1, "f2075 plate s": 2, "f2075 plate e": 4, "foot front": 3, "plate w": 1, "plate s": 3},
       "h4": {"f1799 plate e": 4, "f1799 plate s": 2, "f2075 plate e": 4, "f2075 plate w": 1, "f2308 foot front": 3, "f2308 plate s": 3, "f2075 foot front": 0, "f2075 top front": 0}}


def reading(picture, words, u, v):
    key = " ".join(words)
    if words[0] in ("v1", "v2", "v3", "v4") and words[1] == "skirt":
        return (picture, words[0].replace("v", "vb"), *corner(words[0], words[2]), "0", u, v)
    if words[0] in HEX and len(words) == 3:
        k = HEX[words[0]].get(f"{picture} {words[1]} {words[2]}", HEX[words[0]].get(f"{words[1]} {words[2]}"))
        if k is not None:
            return (picture, words[0].replace("h", "g") if words[1] == "plate" else words[0], round(math.cos(math.pi / 3 * k), 6), round(math.sin(math.pi / 3 * k), 6), "0" if words[1] != "top" else "hex.top" if words[0] in ("h1", "h2") else "hexl.top", u, v)
        return None
    if words[0] in ("kmid", "klow"):                         # where a leg in front hides the ends
        return (picture, words[0], "?", u, v)
    if words == ["gwall", "floor", "along"]:
        return (picture, "gwall", "?", u, v)
    if words[1:] == ["along"] and words[0] in ("tape", "hu"):
        return (picture, words[0], "?", u, v)
    if words[0] in ("b1", "b2", "b3", "b4", "lr1") and words[1:] in (["along"], ["end", "n"]):
        return (picture, words[0], "?" if words[1] == "along" else 1, u, v)
    if key in FREE:
        return (picture, *FREE[key], u, v)
    if key in ON:
        return (picture, *ON[key], u, v)
    if words[0] in ("r.nw", "r.ne", "r.sw", "r.se"):         # the rail frame's four posts, each with a place of its own
        c = words[0][2:]
        return (picture, f"r{c}.x", f"r{c}.y", "r.foot" if words[1] == "foot" else f"{'rs' if c[0] == 's' else 'r' + c}.{words[1]}", u, v)
    if key in COMPASS:
        board = "fmb" if words[0] == "fm" and words[1] == "foot" else words[0]
        return (picture, board, *corner(board, COMPASS[key]), "0" if words[1] == "foot" else TOP[words[0], words[1]], u, v)
    part, *rest = words
    if part in GUESS and len(rest) == 2 and (rest[0] in ("foot", "floor", "skt", "end") or (part, rest[0]) in TOP) and set(rest[1]) <= set("nsew"):
        kind, where = rest
        return (picture, part, *corner(part, where), "0" if kind in ("foot", "floor") else "v.skirt" if kind == "skt" else "0+0.018" if kind == "end" else TOP[part, kind], u, v)
    if part == "floor_edge":
        return (picture, "edge", "?", u, v)
    if part == "n3":
        return (picture, f"n3.{rest[0]}", "n3.y", f"n3.{rest[1]}", u, v)
    if part == "e3":
        return (picture, "e3.x", f"e3.{rest[0]}", f"e3.{rest[1]}", u, v)
    return None


READ = {
    "f2190": """
    n3 m1 t 1602.8 342; n3 m2 t 1640.5 346.3; n3 m3 t 1676.6 350.8; n3 m1 b 1595.3 378.8;
    v1 top sw 294.2 662.2; v1 top se 406.1 676.7; v1 top ne 443.3 640; v1 skt sw 335.6 754.4; v1 skt se 438.6 774.4; v1 skirt sw 328.9 776.7; v1 skirt se 445.6 798.9;
    v2 top sw 433.1 751.1; v2 top se 591.9 773.9; v2 top ne 620.3 727.2; v2 top nw 468.3 707.2; v2 skt sw 468.3 830.8; v2 end se 619.7 871.1; v2 end ne 643.3 821.1;
    v2 skirt ne 655.8 808.6; v2 skirt se 616 886;
    v3 top sw 471.3 525.5; v3 top se 575 527; v3 top ne 595.5 505.5; v3 top nw 493.8 503.8; v3 skt sw 494.5 605.5; v3 skt se 595 610; v3 end ne 614.3 591.3;
    v3 skirt sw 488.8 620; v3 skirt se 590 628.8;
    v4 top sw 623.8 547; v4 top se 743.8 550.5; v4 top ne 760.5 528.8; v4 top nw 642.5 525; v4 skt sw 639.3 613.8; v4 skirt sw 632.5 630.5; v4 skirt se 753.8 638;
    v5 top ne 85.6 698.9; v5 top nw 60.6 692.8; v5 skt ne 106.9 745; v5 skt se 18.9 820.6;
    s1 top sw 205.6 690; s1 top se 248.1 671.1; s1 top nw 200.6 667.8; s1 top ne 234.7 656.1; s1 foot sw 211.1 699.7; s1 foot se 254.2 679.7;
    b1 end n 497.5 553; b1 along 396.7 635;
    b2 end n 557 553.8; b2 along 449.4 653.1;
    b3 end n 648.8 558; b3 along 512.8 712.2;
    b4 along 598.9 722.5;
    h1 foot front 1196.4 631.1; h1 foot right 1209.4 620.6; h1 foot left 1180.3 623.3; h1 plate front 1203.3 644.2; h1 plate right 1232.2 625.6;
    h2 foot front 1351.1 615.6; h2 top front 1360 574.7; h2 foot left 1333.9 612.8; h2 top left 1341.4 574.7; h2 foot right 1363.6 612.8; h2 top right 1371.9 569.2;
    h2 plate front 1350.6 630.3; h2 plate right 1383.9 615.6; h2 plate left 1314.4 619.2;
    dark top sw 1265.6 720.6; dark top se 1453.9 731.7; dark top ne 1451.7 710.8; dark top nw 1261.7 701.1; dark floor sw 1260 753.3; dark floor se 1449.7 755.3;
    floor_edge 1100.6 762.2; floor_edge 1095 678.9;
    block1 top sw 1538.1 608.6; block1 top se 1575.6 606.7; block1 top nw 1422.2 479.4; block1 floor sw 1523.6 654.4; block1 floor se 1563.3 655.8;
    block1 floor w 1438.9 555.8; block1 floor w 1500 640.6;
    cube top nw 1600.6 609.4; cube top ne 1691.7 609.4; cube top se 1756.9 673.9; cube top sw 1663.9 678.1; cube floor sw 1615.3 779.4; cube floor nw 1566.1 705.8;
    block2 top nw 1698.6 725.3; block2 top ne 1738.3 721.7; block2 top w 1764.8 809.4; block2 top w 1845.5 915.8; block2 top e 1920 941.6; block2 floor w 1666.5 781.9;
    block2 floor w 1831 1028.7;
    t0 top nw 1541.7 465; t0 top ne 1619.4 469.7; t0 top se 1668.1 510; t0 top sw 1586.7 507.2; t0 foot sw 1570 571.1; t0 foot se 1653.3 571.1; t0 foot nw 1525 523.3;
    r.sw top 1184.7 761.7; r.sw foot 1135.6 1006.7; r.se top 1661.6 764.2; r.se mid 1598.7 883.5; r.se low 1560 949.7; r.se foot 1535.8 1001.3; r.sw mid 1156.9 895.6;
    r.sw low 1141.7 953.9; r.nw top 1149.4 753.9; r.nw mid 1141.7 821.9; r.nw foot 1133.3 876.1; r.ne top 1533 769; r.ne mid 1497.2 828.3; r.ne foot 1479.4 875.5;
    r.basew north 1114.4 813.6; r.basee north 1469.7 835.2; r.basew south 1113.3 1080;
    desk top w 786.7 459.3; desk top e 990 463.3; desk foot w 800 576.7; desk foot e 987.7 584.3;
    desk2 foot w 996.7 585.7; desk2 foot e 1025.7 585.7;
    door d1 1072.1 322.9; door d2 1193.8 326.7; door s1t 1178.8 343.3; door s1b 1174.6 410.8; door s2t 1173.3 423.8; door s2b 1169.2 487.1;
    sign tl 834.6 310; sign tr 997.1 309.2;
    bandn t 1715.6 364.1; bandn b 1711.2 386.5;
    ladN1 foot n 1709.1 531.2; ladN1 foot s 1721.5 538.5;
    t3 top nw 1744.3 565; t3 top sw 1807.4 619.3;
    pN joint 1757.4 517.4; pN foot 1728 617;
    tape w 1654.1 544.3; tape e 1728 584.6;
    s2 top nw 819.8 847.3; s2 top ne 896.4 841.6; s2 top sw 817.5 903; s2 top se 899.3 900; s2 foot sw 826.6 936.4; s2 foot se 903.9 933.6;
    bA foot s 291 593; bA foot n 357 556;
    bB foot ws 377.5 596.5; bB foot es 447 603; bB top sw 378.7 559.3; bB top se 445.7 560.9; bB top ne 457.4 550; bB top nw 383 547.4;
    hu top w 1227.9 489; hu top e 1431 503; hu along 1300 494.5; hu foot ws 1228.6 542.4;
    rk3 tag 391 541;
    rk4 tag 466.5 544;
    """,
    "f2308": """
    n3 m1 t 521 435.3; n3 m2 t 566.7 425.7; n3 m3 t 608.3 418.3; n3 m1 b 525 480;
    t1 deck left_front 830.6 588.3; t1 deck front 935.6 610.6; t1 deck right_joint 1008.3 574.4; t1 deck seam_right 1038.9 560.6; t1 deck right_back 1079.2 539.7;
    t1 deck back_mid 977.8 523; t1 deck left_back 823 530; t1.pL foot 833.3 646.7; t1 deck c_sw 913 549;
    rail1 a 1012.8 506.1; rail1 c 1079.4 479.7;
    mf top_w 851.4 670.3; mf top_j 916.7 638.3; mf top_e 936.1 628.6; mf w_foot 858.3 796.7; mf w_mid 856.9 743.9; mf e_foot 934.7 738.3;
    bd1 top ne 980.6 636.1; bd1 top se 1105 661.9; bd1 top sw 1083.3 682.8;
    td top s 1087.2 406.9; td top e 1135 391.7; td top w 1000.3 397.8; td top far 1066.9 382.5; td foot s 1082.2 600.6; td foot e 1128.6 574.2;
    uf post_foot 980.8 522.8; uf rail_l 982.2 415.8; uf rail_r 1082.2 429.2;
    fm top fl 1130.8 567.2; fm top fr 1207.2 583.9; fm top br 1221.1 576.9; fm top bl 1148.9 560.3; fm foot fl 1113.3 653.3; fm foot fr 1186.4 671.4;
    f2 top nw 1042.2 726.1; f2 foot nw 1039.4 853.9; f2 top n1 1089.4 683; f2 top n2 1125.6 664.4; f2 top ne 1174.2 627.5; f2 foot ne 1165.8 734;
    k1 top 1419.2 456.4;
    k2 top 1381.7 480;
    k3 top 1552.5 504.4;
    k4 top 1567 477.8;
    kmid left 1408 514.7; kmid right 1541.4 538.3;
    klow left 1396.9 611.1; klow right 1524.7 636.9;
    bent junction 1623.3 486.9;
    pl1 nw 1484 774; pl1 ne 1492 750; pl1 se 1533.5 759.7; pl1 sw 1527 781;
    pl4 n 1711 760; pl4 e 1744 781.5; pl4 s 1715.6 791; pl4 w 1684 769.4;
    plateF centre 1798.8 889.3;
    q1 foot 1712 762; q1 fitting 1760.5 543;
    t2 board nw 1601.3 811.8; t2 board ne 1763.6 851.1; t2 board se 1772.5 956; t2 board sw 1574 907.5; t2 frame top_nw 1607 748.2; t2 frame top_ne 1759 779;
    t2 frame foot_sw 1545 1020;
    h3 foot front 1487 680; h3 plate w 1444.2 667.5; h3 plate s 1495.6 691.1;
    h4 foot front 1638.6 710.8; h4 plate s 1637 717.6;
    stub1 top 1596 612; stub1 foot 1584 664;
    block1 top sw 536.3 760; block1 top se 579.1 740.9; block1 floor sw 541.9 818.1; block1 floor se 586 798.1;
    cube top nw 594.4 736.3; cube top sw 684.7 779.5; cube top se 786 730.7; cube top ne 694 693.5; cube floor sw 697.7 901.4;
    block2 top nw 749.8 806.5; block2 top ne 788.4 783.3; block2 top w 1027.9 933; block2 top e 1072.1 894.9; block2 floor nw 751.2 872.6;
    block2 floor w 1003.7 1000.5;
    p top nw 1008.4 957.7;
    sl top nw 1191.3 636.9; sl top sw 1490.3 697.4; sl base nw 1180 801; sl base sw 1451.8 874.4;
    bandn t 655 420; bandn b 656.7 442.3;
    e3 m1 t 1751.4 442.7; e3 m2 t 1798.6 450.5; e3 m3 t 1845.9 458.4;
    lr1 along 1490 695.3; lr1 along 1570 708.5; lr1 along 1650 724.4; lr1 along 1780 750.5;
    t3 top ne 820.4 586.3; t3 top sw 833.5 640.7;
    tape along 650.9 632; tape along 698.7 637;
    w1 top nn_e 1717.4 1005.1; w1 top nn_w 1719 1029; w1 top e 1880 989.8; w1 top w 1880 1012.5;
    mat top nw 833.5 650.4; mat top ne 861.7 640.7; mat top se 944.3 664.6; mat top sw 924.8 679.8;
    """,
    "f1964": """
    v3 top sw 1019.7 460; v3 top se 1121.1 476.7; v3 top ne 1141.9 458.3; v3 top nw 1048.3 444.4; v3 skt sw 1027.5 536.1; v3 skt se 1123.9 564.7;
    v3 end ne 1144.2 548.1;
    v4 top sw 1166.1 505.6; v4 top nw 1185.6 487.8; v4 top ne 1302.2 505.6; v4 skt sw 1168.3 571.1; v4 skirt sw 1165 584.2;
    v2 top sw 969.7 666.7; v2 top se 1116.1 718.3; v2 top ne 1151.1 680; v2 top nw 1005.8 635; v2 skt sw 981.7 744.4; v2 end se 1115.6 817.5;
    v1 top ne 990 566.7; v1 top sw 847.2 565.6; v1 top nw 883.9 538.3; v1 skt sw 865.8 649.4;
    v5 top ne 643.6 566.9; v5 top se 553.9 614.2; v5 top sw 532.5 598.9; v5 top nw 625 552.8; v5 skt ne 655.6 603.6; v5 skt se 568.6 656.4;
    b1 end n 1040.6 490.6; b1 along 960 542.5;
    b2 along 1087.8 509.2; b2 along 992.8 575.8;
    b3 end n 1188.6 518.9; b3 along 1124.4 577.8; b3 along 1047.5 645.3;
    b4 along 1258.6 532.2; b4 along 1137.8 663.3;
    desk top w 1336.6 442.4; desk top e 1539 479.3; desk foot e 1515.5 601;
    desk2 foot e 1555.5 610.5;
    floor_edge 1621.7 606.2; floor_edge 1615.9 689; floor_edge 1606.2 764.8; floor_edge 1595.9 844.1;
    door d1 1640 334.2; door d2 1768.5 352.7; door s1t 1751.2 369.6; door s1b 1738.1 445; door s2t 1733.1 459.2; door s2b 1718.5 528.1;
    sign tl 1393.8 293.8; sign tr 1561.9 311.5;
    s2 top nw 1314.3 835.9; s2 top ne 1387.7 848.9; s2 top sw 1301.4 889.1; s2 top se 1379.1 906.4; s2 foot sw 1301.4 923.9;
    s1 top se 790.6 558.9; s1 foot se 791.3 570.9;
    bA foot s 837 497.6;
    bB foot ws 921.5 508.5; bB top ne 999.3 480; bB top se 990.2 489.1;
    rk3 foot 940 468; rk3 tag 935.5 463;
    rk4 tag 1008 475.5;
    swb foot_s 441.9 675.2; swb foot_n 498 640.5; swb top_n 482.4 589;
    """,
    "f1874": """
    n3 m1 t 1327.8 623.8; n3 m2 t 1397.5 619.4; n3 m3 t 1466.9 614.4; n3 m1 b 1329.4 681.3;
    cube top sw 759.2 950; cube top w 806 920; cube top se 1091.7 978.3; cube top ne 1121 898;
    dark top sw 325 968.8; dark top nw 367.5 960; dark top se 516.7 1043.8; dark top ne 555.8 1034.2; dark floor sw 327.1 1019.6;
    desk top w 297 738.3; desk top e 412 750; desk foot w 293.8 861.7; desk foot e 414.6 894;
    desk2 foot e 438.3 900;
    h2 foot front 731.7 976.7; h2 plate front 709 989; h2 plate left 678 972; h2 top front 728.8 912.5;
    h1 foot front 506 953; h1 top front 505.4 887.5;
    r.ne top 167.5 882.5; r.ne mid 181 1038;
    t0 top nw 1244 814; t0 top ne 1398 809; t0 top se 1426 832; t0 top sw 1249 846; t0 foot sw 1244 961; t0 foot se 1420 953;
    mf top_w 1421 922; mf top_j 1699 892; mf top_e 1780 878;
    t1 deck front 1778 815; t1.pL foot 1620 933; t1 deck left_back 1715 745;
    v4 top se 191 778; v4 skt se 188 861; v4 top sw 141.7 765; v4 skt sw 140 835;
    v3 top se 125 744; v3 skt se 123.3 837; v3 top sw 88 740;
    b4 end n 178.3 787;
    b3 end n 150 778.5;
    b2 end n 115 768;
    b1 end n 92 761.5;
    floor_edge 487 914; floor_edge 304 949; floor_edge 200 966;
    door d1 645.4 669.6; door d2 759.6 669.6; door s1t 746.5 688.8; door s1b 746.5 773.1; door s2t 746.5 787.7;
    sign tl 445.4 644.6; sign tr 555.8 644.6;
    bandn t 1544 621.3; bandn b 1546.6 656.3;
    t3 top nw 1522.5 880; t3 top ne 1721 855;
    pN joint 1523 776; pN foot 1525 992;
    tape e 1519 936;
    mat top nw 1601.5 944.1; mat top sw 1726.5 1029.4; mat top se 1829.4 1002.9;
    hu top w 753 853; hu along 870 865; hu along 1005 869.5;
    """,
    "f2254": """
    n3 m1 t 949.1 351.3; n3 m2 t 982 353; n3 m3 t 1017.3 354.8;
    r.nw top 523.8 800.4; r.sw top 542.5 806.7; r.se top 1005.8 719.2; r.ne top 897.9 747.5; r.sw foot 569.6 1060; r.se foot 955 952.5; r.sw mid 557.1 925.4;
    r.sw low 564.6 1001.7; r.se mid 975.8 835.8; r.se low 962.5 899.2; r.ne mid 883.3 801.7; r.ne foot 884.2 851.7; r.nw foot 532.1 925.4; r.basew north 511.3 865;
    r.basee north 861.3 810.8; r.basee south 1013.3 1025.4;
    dark top sw 650 742.9; dark top se 834.2 719.2; dark top nw 640.4 724.6; dark top ne 827.9 703.3; dark floor sw 650.8 774.2;
    cube top nw 955.1 589; cube top sw 1017 640.6; cube top se 1102.8 624; cube top ne 1040 579.2; cube floor nw 938 680;
    block2 top nw 1056.8 679.2; block2 top ne 1094 669.2; block2 top w 1254 843.2; block2 top e 1296 825.2; block2 floor nw 1040.8 728.8; block2 floor w 1224 898;
    p top nw 1247.6 850.9; p top w 1376.7 953.6;
    sl top nw 1457.4 645.6; sl top sw 1682 766.2; sl base nw 1401 769.7; sl base sw 1601 899.5;
    f2 top nw 1300 682; f2 foot nw 1266 784; f2 top n1 1346 661.2; f2 top n2 1374 656;
    mf top_w 1164 598; mf top_j 1218 588; mf top_e 1234 583.2;
    t1 deck right_joint 1308.3 561.3; t1 deck right_back 1362.6 549.1;
    td top w 1319.1 416.5; td top s 1395.2 443.9; td top e 1431.3 442.6; td top far 1380 417.8;
    rail1 a 1319.1 504.8; rail1 c 1373.5 498.3;
    t0 top ne 969.1 462.6; t0 top se 1014.8 494.8;
    t2 board nw 1707.7 895.4; t2 board ne 1830.8 973.8; t2 board se 1816.4 1055.9; t2 board sw 1674.4 967.7; t2 frame top_nw 1734.4 845.6;
    t2 frame foot_sw 1619 1048.2;
    h1 plate a 519.6 654.6; h1 plate b 536.3 674.2; h1 plate c 580 677.5; h1 plate d 607 657.5;
    h2 plate a 669.6 617.1; h2 plate c 730 640; h2 plate d 755 622.1;
    bandn t 1053.9 367; bandn b 1051.7 383.9;
    q top ne 1114.5 952;
    qi top ne 1090.5 960;
    """,
    "f2037": """
    cube top sw 1251.8 905.3; cube top se 875.3 1035;
    block2 top w 872.4 1042; block2 top sw 645.9 854; block2 top se 564.7 872.9;
    p top nw 876.5 655.3; p top ne 575.3 651.2; p floor nw 882.9 918.8; p floor n 762.4 940.6;
    sl top ne 547 472.4; sl top nw 578.4 469.7; sl top se 508.1 500.5; sl foot ne 562.2 972.4;
    dark top nw 1738 910; dark top sw 1673.5 905.3; dark top s 1611.8 977.6;
    floor_edge 1588.2 874.7; floor_edge 1919.4 898.2;
    q floor ne 1016 875.5; q floor se 899.5 834; q top ne 1013.8 645.4; q top se 896.5 645.4; q top nw 1170.8 642.7;
    qi floor ne 1030.5 874; qi top nw 1158 645;
    w1 floor ss_e 462 810;
    gwall floor along 1211.8 740; gwall floor along 1256 731; gwall floor along 1300 721.5; gwall floor along 1378 707.6;
    st top 1015 490;
    """,
    "f2075": """
    k2 top 80 526.9;
    k3 top 410.5 537.2;
    k1 top 186.2 576.6; k1 foot 189.7 988;
    k4 top 437.8 585;
    kmid left 181 684.5; kmid right 427.6 693.1;
    klow left 186.2 865.5; klow right 444.8 872.4;
    bent junction 529.3 588.9;
    q1 fitting 765 604; q1 foot 782.9 988.9;
    lr1 along 0 889.7; lr1 along 850 867.5;
    t2 frame top_nw 625.7 963.9; t2 frame top_ne 947 927;
    stub1 top 520.4 855; stub1 foot 520.4 921;
    h3 plate w 298.3 963.8; h3 plate s 332.8 982.8; h3 plate e 425.9 962;
    h4 foot front 620.4 953; h4 plate e 678.6 951.4; h4 plate w 568.6 958.6; h4 top front 620.9 919.6;
    plq1 w 728.7 1002.2; plq1 n 762.2 982.6; plq1 e 842.6 993; plq1 s 807 1016;
    e3 m1 t 670.4 640.7; e3 m2 t 723.2 641.4;
    """,
    "f1799": """
    td top s 455.4 723.3; td foot s 460.4 1074.6; td top w 327.9 726.7; td top e 543.8 738.3;
    t1 deck right_back 387.5 905.8; t1 deck right_joint 206 928.8;
    rail1 a 204.2 749.6;
    uf post_top 260.4 512; uf post_foot 225 889.2;
    k3 top 1391.5 607.7;
    k2 top 1036.2 638.7;
    k4 top 1293.6 671.5;
    bent junction 1374.5 660;
    kmid left 1074.5 798.3; kmid right 1300 775.7;
    klow left 1106.4 981.3; klow right 1317 954.9;
    lr1 along 1106.4 1028; lr1 along 1348.9 994; lr1 along 1620 930.2;
    h3 plate w 1138.3 1068.5; h3 plate e 1267.2 1051.5;
    h4 plate e 1514 1008.9; h4 plate s 1429.8 1032.3;
    fm top fl 524.8 978; fm top fr 684.8 988.8; fm top br 707.2 977.2; fm top bl 550 970;
    e3 m1 t 1347.7 710.2; e3 m3 t 1447.7 698.3;
    """,
    "f1653": """
    t2c ne 194.9 325.1; t2c se 359 103; t2c sw 600 123.6; t2c nw 402.6 392.8;
    t2 foot nw 522 508.2; t2 foot sw 641 277.4;
    w1 top nn_w 1045.7 157.1; w1 floor nn_e 978 480; w1 floor nn_w 1017.1 484.8; w1 floor e 921.9 223.8; w1 floor e 945.7 333.3; w1 floor e 962.4 419;
    q floor se 1516.7 987.1;
    st post 1370.5 646.7; st fn 1344.3 607.6; st fs 1376.7 410.5; st post_top 1599.5 454;
    wh corner 1317 383.3;
    rd e 1122.9 128.6; rd w 1307.6 153.3;
    """,
    "f0763": """
    sl top se 374 690.5; sl top sw 501 716;
    t2c sw 667.5 495; t2c se 427.5 479; t2c nw 530 772.5;
    t2 foot nw 625 865; t2 foot sw 705 635; t2 frame top_ne 257.5 475; t2 frame top_nw 110 652.5;
    w1 top nn_e 1102.5 490; w1 top nn_w 1167.5 489; w1 floor nn_e 1072.5 782.5; w1 floor nn_w 1116 782.5; w1 top ss_e 920 252.5; w1 floor e 952.5 550;
    w1 floor e 1005 660; w1 floor e 1040 715;
    rd e 1114 442.5; rd w 1274 435;
    wh corner 1345 637.5;
    st fs 1400 645; st fn 1426.5 826.5; st post 1467.5 852.5; st post_top 1629 631.6;
    tyre foot a 733 486.7; tyre foot b 853 516.7; tyre foot c 933 473;
    """,
    "f0591": """
    plateA centre 356.2 307.1;
    plateB centre 211.2 287.7;
    plateC centre 249.7 515.6;
    plateD centre 121.4 452.4;
    plateE centre 42.9 342.9;
    plateF centre 111.9 171.4;
    plateG centre 288.1 171.4;
    plateH centre 428.6 178.6;
    t1.pe top 705.2 90.5; t1.pe deck 750.5 231; t1.pe foot 812.4 391.4; t1.pm deck 1062.4 283.3; t1.pm foot 1033.8 445.2; t1.pn top 1509 176; t1.pn deck 1375.7 368;
    t1.pn foot 1270.5 494; t1 deck c_nw 1387.6 152.4;
    ladN1 foot s 1611.4 461.9; ladN1 foot n 1659 476.2;
    n3 m1 b 1810 23.8; n3 m2 t 1901.3 30.5;
    plC floor sw 246.2 488.5; plC floor nw 274.5 496.1; plC floor ne 253.8 543; plC floor se 226.1 533.9;
    plA floor sw 352.3 285.8; plA floor nw 381.1 288; plA floor ne 359.1 328.9; plA floor se 332.1 325.2;
    """,
    "f1541": """
    f2 top sw 977 168.7; f2 top nw 1043.5 96.1; f2 foot sw 983.5 277.4; f2 foot nw 1042.2 205.7; f2 top n1 1142.2 121.7; f2 top n2 1197.4 139.1;
    f2 top s2 1143.5 217.4; f2 top ne 1322.6 179.6;
    t2 board north 758.3 420; t2 board east 930 501.3; t2 board south 805.2 675.2;
    p top sw 522.2 179.6; p top se 673.5 229.6;
    sl top se 651.7 116.5; sl foot se 740 387; sl foot ne 858.3 268.7;
    plateF centre 967 937;
    plateG centre 1164 565;
    q top se 424 166; q top sw 346 139; q top ne 555 72; q floor se 493 291;
    w1 floor e 554.7 500.5; w1 floor e 541 575; w1 floor e 524 637; w1 top ss_e 393.6 543;
    bd1 top nw 1188.5 56; bd1 top ne 1235 67; bd1 top se 1195.9 128.3; bd1 top sw 1142 108.5;
    """,
}
# The two pictures that the fit never sees.
UNSEEN = {
    "f1505": """
    cube top sw 1542.5 305; cube top nw 1731.5 481; cube top ne 1638.5 620; cube top se 1417.5 395; cube floor se 1305 557.5; cube floor ne 1467.5 747.5;
    block1 top sw 1790 715; block1 top se 1762.5 780; block1 floor sw 1702.5 760; block1 floor se 1667.5 822.5;
    block2 top ne 1360 472.5; block2 top nw 1404 411;
    mf top_w 1292.5 545;
    f2 top nw 907.5 175; f2 top sw 757.5 62.5; f2 foot nw 893 398; f2 foot sw 769 265; f2 top n1 688 270;
    t1 deck front 928.5 740;
    """,
    "f0975": """
    t2c nw 1050 240; t2c sw 867.6 323.3; t2c ne 1170.5 399.5;
    t2 frame top_ne 1092.4 700; t2 frame top_nw 1293.8 583.8;
    w1 top nn_w 800 38.1; w1 top nn_e 811 48.6; w1 top ss_e 656.2 197.1; w1 top ss_w 651.4 179.5; w1 floor nn_e 834.3 223.8; w1 floor e 790.5 279.5;
    w1 floor e 757 315;
    sl floor se 1045.2 203.3;
    plateF centre 991.9 798.1;
    plateG centre 1351 574.3;
    plateB centre 1446.7 723.8;
    plateH centre 1506.7 467.1;
    f2 top sw 1371.7 104.6; f2 foot sw 1327.9 212.5; f2 top s2 1510 238.8; f2 top n2 1601.7 188.8; f2 top n1 1557.9 142.9;
    mf top_w 1592.5 32.5; mf top_e 1690.4 121.3;
    """,
}


def every(texts):
    for picture, text in texts.items():
        for item in text.replace("\n", " ").split(";"):
            if item.strip():
                *words, u, v = item.split()
                yield picture, words, float(u), float(v)


ALONE = {"swb", "st top", "tyre", "gwall"}              # seen from one place only: placed after the fit, with the cameras held
LOOSE = []
for picture, words, u, v in every(READ):
    (LOOSE if words[0] in ALONE or " ".join(words) in ALONE else READINGS).append(reading(picture, words, u, v))
CHECKS = [reading(*row) for row in every(UNSEEN)]

LEFT_OUT = """Read, and not used, with the reason:
  f2190: h2 plate back_right 1373.3 590 : in the post's shadow, 8 px off
  f2308: bd1 top nw 961.1 646.7 : there the rail in front covers its edge, no corner
  f2308: pl2 1473 824, 1479 808 : mostly hidden by a tube
  f2308: pl3 1534.4 712.0 : half hidden
  f2308: cube floor nw 606.0 839.1 : the light face ends above the floor there, 17 px off
  f1964: bB foot e 992 493 : a bracket of the seat, not a foot
  f1874: t1 deck left_front 1612.0 799.0 : the post hides the corner
  f1874: bd1 1769 921 and 1857 891 : there its two rails pass over and under it, no corners
  f1874: hu foot 778.8 899.2 and 741.5 885.8 : the dark legs fade on the dark floor there, no feet
  f2254: t1 deck left_front 1155.2 519.1 : doubled by motion, 9 px off f2308
  f2254: t1 deck front 1262.6 570.0: looked at again, not that corner
  f2254: t1 deck left_back 1175.7 481.7: looked at again, not that corner
  f2254: fm top fl 1382.2 608.3: looked at again, not that corner
  f2254: fm top fr 1434.3 641.7: looked at again, not that corner
  f2254: fm top br 1460.4 610.0: looked at again, not that corner
  f2254: fm top bl 1399.6 578.7: looked at again, not that corner
  f2037: sl foot se 511.9 842.7 : 49 px off, floor and slab have one tone there; f1541 shows this corner better
  f2037: dark floor nw 1735 983.5 : 20 px too low, the shadow was read
  f1799: t1.pn 98.0 866.0 : where the deck hides the post, not where they meet
  f1799: k1 top 1057.4 692.8 : where the rail k1-k4 passes behind a leg, not its end
  f1653: w1 top nn_e 974.3 141.4 : the slab's top edge is rounded there, 28 px off
  f1653: p top sw 1438 1018 : its corner is rounded, 13 cm beyond the place that three other frames give
  f0591: fm foot br 490.5 330.0: the foam stack stood elsewhere at that second
  f0591: fm foot bl 635.7 309.5: the foam stack stood elsewhere at that second
  f0591: fm foot fl 652.4 188.1: the foam stack stood elsewhere at that second
  f1541: sl top sw 638.7 120.9 : the far edge of the slab's rounded top, 15 px off
  f1541: w1 top nn_e 461.6 346.8, nn_w 445 347 : a man's arm lies on that end, no corner is seen
  f1541: w1 top ss_w 380 531 : where the next slab's rounded edge begins, 13 px off
"""
LAST_STAGE = True                                            # down to the minimum: views.py
