"""Readings for the arena of World Chase Tag's Meetup 13, 12 March 2016, for views.py (the copy beside this file, which knows a fisheye lens,
rings, readings sharper than the rest, and a test that leaves out whole things).

    python views.py meetup13_readings.py                  # the fit again, a minute (with one thread: OMP_NUM_THREADS=1)

SOURCE.  One video on World Chase Tag's channel, "Parkour Tag - Meetup 13 - Parkour Generations" (youtu.be/QiqztJM3mRA, uploaded 18 March
2016), at 1920 x 1080 and 30 frames a second, "shot entirely using a Go Pro 4 and a Feiyu G4 gimbal" on 12 March 2016 in Parkour Generations'
gym, The Chainstore, in London.  A picture is named by its number in the video: "f0619" is the frame at 619 / 30 = 20.63 s.  One man carries the
camera through the arena, 1.1 to 2.1 m above the floor; every picture has a camera place of its own.  Many games are cut together; the
sharpest frames were chosen that show the arena from places far apart.  Three pictures, f0799, f0860 and f1983, are kept out of the fit and
check it (CHECKS).

FRAME.  Metres; x to the east, y to the north, z up; the origin is a crossing of the floor's seams.  "North" is the side of the tall windows with
the pull-up rig, "south" the white wall of containers with the door and the two round windows, "west" the wall with the rowing machines and the
clock, "east" the open hall.  The building's bearings are not known.  z = 0 is the black rubber floor.

SCALE.  The floor is laid with square tiles, and their seams are the frame of the fit: s0 to s10 run from south to north at x = -4, -3 ... 6, t0 to
t10 from west to east at y = 4, 3 ... -6.  One length is taken from outside the pictures: a tile is 1.000 m.  That the tiles are square and alike
was tested first: 645 pieces of seams in 113 frames, laid on the floor through the cameras of an automatic reconstruction that knew nothing of
tiles, lie on one grid, as wide from west to east as from south to north to 0.5 per cent, at right angles to half a degree, every line within
3.5 cm of its place.  The length itself is tested by everything else: the base plates of the five vault boxes come out 1.21 m long (a board of
4 ft: 1.219), the plywood panel 1.22 m high (1.219), the leaf of the door 1.99 m (a common British door: 1.981), the wooden plyometric box
0.51 x 0.56 x 0.74 m (0.51 x 0.61 x 0.76), two such boxes on each other 1.19 m high (1.22).  (The steel
tubes are no test: 42 to 44 mm thick, they are the 42.4 mm size and not the 48.3 mm of World Chase Tag's own kit, but that is read off the same scale.)  The red band on the west wall lies 1.98 to 2.28 m above the floor; measured apart in another video of the same hall (December 2015,
arena wct2015), with a board of 1.22 m for its scale, 2.00 to 2.30 m.  So the scale is good to about 2 per cent; if anything, the arena is
up to 1 per cent larger than given here.

LENS.  The camera's lens is a wide one: straight lines are bent by up to 88 pixels.  It is described as a fisheye, focal t (1 + k1 t^2 + k2 t^4) for the
angle t from the axis, the same for all pictures.  Its three numbers come from 139,200 pixels matched automatically between 317 frames, and are held
here.  Fitted from the readings of this file alone they are 875 +- 2 px, 0.071 +- 0.004 and 0.002 +- 0.003, a lens that differs from the one held
by up to 6 pixels at the picture's edge; no vault box then moves by more than 1 cm, nothing by more than 2.2 cm, and the unseen pictures are foretold alike.  30 lines that are
straight in the hall (seams and tubes, 450 to 1050 pixels long) come out straight to 1.0 pixel (median of the rms).

HOW IT WAS READ.  Corners were read one by one in enlargements (HAND).  The middle lines of the steel tubes (TUBE_LINES) were traced by a program
near the place where the fit so far expected them and judged by eye.  So were the seams (SEAMS): every piece was looked at in an enlargement
with its contrast stretched; those that the program had missed were pointed at by hand.  A piece that lies on something else is worse than
none: in a first version of this fit nine such pieces (on the low rail's leg, on the panel's foot, on a bench) turned some cameras, and the
box by the door stood 10 cm out of place.  The first guesses of the cameras come from the automatic reconstruction (COLMAP); the fit uses none of
its points.

WHAT CHECKS IT.  The three pictures that the fit never saw bring their own seams, which say where on the floor their cameras stood.  Each corner and joint in them is
foretold from the others to 2.9, 2.4 and 1.4 cm (median; worst 5.9).  That alone would not have shown the misplaced box, whose other
corners hold the camera; so every box is also foretold as a whole, from everything else in the picture: 1.3 to 4.8 cm off
in the unseen pictures, and in those of the fit, 42 times a box or bench in a picture, 1.9 cm (median), nine of ten within 3.8 cm.  So the boxes
stood still from 4 s to 73 s, but for the box by the door: at 15.4 s it stood 5 cm further west than from 20.6 s on (early_se); a runner
vaults its tube at 16 s, which may have pushed it.  The
bench beside the dark box was moved: from 16.9 to 18.2 s, in one game, it stands in the middle of the floor; wherever else it was looked at (3 to 4,
22 to 27, 37, 43, 65, 73 and 80 s) it stands where it is given here, and only there was it read.
The five vault boxes, each fitted with sizes of its own, come out 1.15 to 1.19 m long on plates of 1.19 to 1.24 m.  The tyre's middle comes out as high as its radius: it stands on the floor.
"""
import math

SIZE, CAMERAS, READINGS, LOOSE, CHECKS, START, ROLL = {}, {}, [], [], [], {}, {}
FIXED = {**{f"s{i}": i - 4.0 for i in range(11)}, **{f"t{j}": 4.0 - j for j in range(11)},      # the seams of the floor's tiles: the frame and the scale
         "lens.focal": 885.4, "lens.k1": 0.0564, "lens.k2": 0.0104,                         # see LENS
         "tube_sw.x2": -2.36, "tube_sw.y2": -1.20,      # the end at the west box is hidden: it is taken to lie in the middle of the box's face
         "tube_nw.y1": -0.03, "tube_mid.x2": 0.45,      # the hidden ends of two more tubes: in the plane of the face they are fixed to
         "wall.x1": -4.0, "wall.x2": 6.0, "edge.y1": -6.0, "edge.y2": 5.0, "band.y1": -4.0, "band.y2": 5.0, "rowers.y2": -1.5,
         "weights.x1": -1.0, "weights.x2": 1.0}      # where long lines are taken to end
PIXEL = 4.0                                                  # of a picture 1920 pixels wide
SHARP = 1.5                                                  # of the points on a seam: a line traced over a hundred pixels is known better than a corner

# What stands in the arena.
#   vault_se vault_ne vault_sw vault_w vault_nw   five vault boxes of one make: black sides, orange corner strips, each on a base plate with two
#                                                 sloping skirts; .top = the top board, .post = the lower end of a corner strip on the plate,
#                                                 .skirt = where a strip meets the upper edge of a skirt, .plate = the plate's edge on the floor
#   hexagon                                       a six-sided box of the same make on a six-sided plate (corners ne n nw sw s se)
#   dark        the big dark box before the tyre, narrower at the top than at its foot;  plyo = the plain wooden box behind the tyre
#   crates      two plyometric boxes, one on the other, in the west;  bench_s, bench_n = two flat gym benches, .foot = the ends of the bars they stand on
#   tube_e tube_sw tube_nw tube_mid               the steel tubes from box to box, read in the middle of the tube; .1 .2 = the fitting at an end
#   rail        the low rail on two V-shaped legs: .1 its south elbow, .2 its north elbow, w and e the feet
#   tyre_e tyre_w                                 the outer circles of the standing tyre's two faces, _hole = the rim of its hole
#   window_e window_w                             the round windows in the south wall;  rig = the feet of the pull-up rig's posts, f in front, b behind
#   early_se, early_e                             the box by the door and its tube where they stood at 15.4 s (f0462), 5 cm further west than later;
#                                                 not in the arena
VAULTS = ("vault_se", "vault_ne", "vault_sw", "vault_w", "vault_nw", "early_se")
BENCHES = ("bench_s", "bench_n")
NORTHWARD = {"early_se", "vault_se", "vault_ne", "vault_w", "dark", "crates", "bench_s"}      # boxes whose long side runs from south to north
HEXAGON = {"ne": 30, "n": 90, "nw": 150, "sw": 210, "s": 270, "se": 330}          # its corners, degrees from east
BOARDS, PLACE = {}, {}                                       # PLACE: a word of the tables below -> (board, the name of its height)
for b in VAULTS:
    BOARDS[b] = (f"{b}.x", f"{b}.y", f"{b}.turn", "vault.long", "vault.wide")                # built alike: they share their sizes
    BOARDS[f"{b}_plate"] = (f"{b}.x", f"{b}.y", f"{b}.turn", "vault.plong", "vault.pwide")
    PLACE.update({f"{b}.top": (b, f"{b}.top".replace("early", "vault")), f"{b}.skirt": (b, "vault.skirt"), f"{b}.post": (b, "0+0.03"), f"{b}.plate": (f"{b}_plate", "0")})
for b in BENCHES:
    BOARDS[b] = (f"{b}.x", f"{b}.y", f"{b}.turn", "bench.long", "bench.wide")
    BOARDS[f"{b}_foot"] = (f"{b}.x", f"{b}.y", f"{b}.turn", "bench.flong", "bench.fwide")
    PLACE.update({f"{b}.top": (b, "bench.top"), f"{b}.foot": (f"{b}_foot", "0+0.02")})
for b in ("dark", "plyo", "crates"):
    BOARDS[b] = tuple(f"{b}.{n}" for n in ("x", "y", "turn", "long", "wide"))
    PLACE.update({f"{b}.top": (b, f"{b}.top"), f"{b}.foot": (b, "0")})
BOARDS["dark_foot"], PLACE["dark.foot"] = ("dark.fx", "dark.fy", "dark.turn", "dark.flong", "dark.fwide"), ("dark_foot", "0")
BOARDS["hexagon"] = ("hexagon.x", "hexagon.y", "hexagon.turn", "hexagon.wide", "hexagon.wide")      # wide: from corner to corner
BOARDS["hexagon_plate"] = ("hexagon.x", "hexagon.y", "hexagon.turn", "hexagon.plate", "hexagon.plate")
PLACE.update({"hexagon.top": ("hexagon", "hexagon.top"), "hexagon.post": ("hexagon", "0+0.03"), "hexagon.plate": ("hexagon_plate", "0")})
TUBES = {"early_e": ("early_e.x1", "early_e.y1", "tube_e.z1", "tube_e.x2", "tube_e.y2", "tube_e.z2"),
         "tube_e": ("tube_e.x1", "tube_e.y1", "tube_e.z1", "tube_e.x2", "tube_e.y2", "tube_e.z2"),
         "tube_sw": ("tube_sw.x1", "tube_sw.y1", "tube_sw.z1", "tube_sw.x2", "tube_sw.y2", "tube_sw.z2"),
         "tube_nw": ("tube_nw.x1", "tube_nw.y1", "tube_nw.z1", "tube_nw.x2", "tube_nw.y2", "tube_nw.z2"),
         "tube_mid": ("tube_mid.x1", "tube_mid.y1", "tube_mid.z1", "tube_mid.x2", "tube_mid.y2", "tube_mid.z2"),
         "rail": ("rail.x1", "rail.y1", "rail.z", "rail.x2", "rail.y2", "rail.z"),
         "wall_foot": ("wall.x1", "wall.y1", "0", "wall.x2", "wall.y2", "0"),            # where the floor meets the south wall: a blue gleam
         "sheet": ("wall.x1", "sheet.y1", "sheet.z", "wall.x2", "sheet.y2", "sheet.z"),  # the lower edge of that wall's white sheet
         "edge": ("edge.x1", "edge.y1", "0", "edge.x2", "edge.y2", "0"),                 # the east edge of the rubber floor
         "band_top": ("band.x1", "band.y1", "band.top", "band.x2", "band.y2", "band.top"),      # the red band painted on the west wall
         "band_low": ("band.x1", "band.y1", "band.low", "band.x2", "band.y2", "band.low"),
         "rowers": ("rowers.x1", "band.y1", "0", "rowers.x2", "rowers.y2", "0"),                 # the front feet of the rowing machines
         "weights": ("weights.x1", "weights.y", "0", "weights.x2", "weights.y", "0")}            # the front of the foremost stack of weights in the north
RINGS = {"tyre_e": ("tyre.xe", "tyre.ye", "tyre.z", "tyre.turn", "tyre.radius"), "tyre_e_hole": ("tyre.xe", "tyre.ye", "tyre.z", "tyre.turn", "tyre.hole"),
         "tyre_w": ("tyre.xw", "tyre.yw", "tyre.z", "tyre.turn", "tyre.radius"), "tyre_w_hole": ("tyre.xw", "tyre.yw", "tyre.z", "tyre.turn", "tyre.hole"),
         "window_e": ("window_e.x", "window_e.y", "window_e.z", "window.turn", "window.radius"),
         "window_w": ("window_w.x", "window_w.y", "window_w.z", "window.turn", "window.radius")}
POINTS = {"early_e.1": ("early_e.x1", "early_e.y1", "tube_e.z1"), **{f"{t}.{k}": tuple(f"{t}.{n}{k}" for n in "xyz") for t in ("tube_e", "tube_sw", "tube_nw", "tube_mid") for k in (1, 2)},
          **{f"rail.{k}{side}": (f"rail.x{k}{shift}", f"rail.y{k}", "0+0.03" if side else "rail.z") for k in (1, 2) for side, shift in (("", ""), ("w", "-0.44"), ("e", "+0.44"))},
          **{f"rig.f{k}": (f"rig.f{k}", "rig.front", "0") for k in range(1, 5)}, **{f"rig.b{k}": (f"rig.b{k}", "rig.back", "0") for k in range(1, 6)},      # two straight rows
          "door.te": ("door.xe", "door.y", "door.top"), "door.tw": ("door.xw", "door.y", "door.top"), "door.bw": ("door.xw", "door.y", "door.bot"),      # its leaf: t top, b bottom, e east, w west
          **{f"white.t{k}": (f"white.t{k}.x", f"white.t{k}.y", "white.top") for k in "lr"}, **{f"white.b{k}": (f"white.b{k}.x", f"white.b{k}.y", "0") for k in "lr"},      # the whiteboard: l west, r east
          "panel.tl": ("panel.tl.x", "panel.tl.y", "panel.top"), "panel.tr": ("panel.tr.x", "panel.tl.y", "panel.top"), "panel.br": ("panel.br.x", "panel.br.y", "0"),      # the plywood panel
          "tub": ("tub.x", "tub.y", "0"),                    # the yellow tub: the middle of its foot
          "pads.s": ("pads.x", "pads.s", "0"), "pads.n": ("pads.x", "pads.n", "0")}      # the foot bar of a gym bench with pads in the west: its two ends

GUESS = {                                                    # first guesses
    "early_se.x": 4.19, "early_se.y": -3.42, "early_se.turn": 1.52,
    "vault_se.x": 4.24, "vault_se.y": -3.41, "vault_se.turn": 1.56, "vault_se.top": 1.01,
    "vault_ne.x": 4.66, "vault_ne.y": 0.24, "vault_ne.turn": 1.56, "vault_ne.top": 1.01,
    "vault_sw.x": -2.08, "vault_sw.y": -3.49, "vault_sw.turn": -0.1, "vault_sw.top": 0.82,
    "vault_w.x": -2.33, "vault_w.y": -0.61, "vault_w.turn": 1.47, "vault_w.top": 0.82,
    "vault_nw.x": -1.99, "vault_nw.y": 2.21, "vault_nw.turn": 0.01, "vault_nw.top": 0.62,
    "hexagon.x": 0.69, "hexagon.y": -0.43, "hexagon.turn": -0.05, "hexagon.top": 0.63, "hexagon.wide": 0.48, "hexagon.plate": 0.82,
    "dark.x": 0.96, "dark.y": -3.23, "dark.turn": 1.73, "dark.top": 0.99, "dark.long": 1.1, "dark.wide": 0.33, "dark.fx": 0.99, "dark.fy": -3.23, "dark.flong": 1.13, "dark.fwide": 0.81,
    "plyo.x": -0.21, "plyo.y": -3.58, "plyo.turn": 0.12, "plyo.top": 0.74, "plyo.long": 0.52, "plyo.wide": 0.57,
    "crates.x": -4.27, "crates.y": 0.88, "crates.turn": 1.38, "crates.top": 1.19, "crates.long": 0.72, "crates.wide": 0.71,
    "bench_s.x": 0.83, "bench_s.y": -1.98, "bench_s.turn": 1.6,
    "bench_n.x": 1.9, "bench_n.y": 2.48, "bench_n.turn": -0.05,
    "early_e.x1": 4.38, "early_e.y1": -2.81,
    "vault.long": 1.18, "vault.wide": 0.48, "vault.plong": 1.21, "vault.pwide": 0.74, "vault.skirt": 0.11,
    "bench.long": 1.1, "bench.wide": 0.26, "bench.flong": 1.01, "bench.fwide": 0.55, "bench.top": 0.44,
    "tyre.xe": 0.7, "tyre.ye": -4.35, "tyre.xw": 0.15, "tyre.yw": -4.39, "tyre.z": 0.92, "tyre.turn": 1.64, "tyre.radius": 0.92, "tyre.hole": 0.53,
    "window_e.x": 3.33, "window_e.y": -5.36, "window_e.z": 1.49,
    "window_w.x": -1.45, "window_w.y": -5.34, "window_w.z": 1.49,
    "window.turn": 0, "window.radius": 0.45,
    "tube_e.x1": 4.45, "tube_e.y1": -2.82, "tube_e.z1": 0.89, "tube_e.x2": 4.48, "tube_e.y2": -0.36, "tube_e.z2": 0.9,
    "tube_sw.x1": -2.4, "tube_sw.y1": -3.21, "tube_sw.z1": 0.72, "tube_sw.x2": -2.46, "tube_sw.z2": 0.69,
    "tube_nw.x1": -2.46, "tube_nw.z1": 0.52, "tube_nw.x2": -2.34, "tube_nw.y2": 1.96, "tube_nw.z2": 0.52,
    "tube_mid.x1": -2.08, "tube_mid.y1": -0.28, "tube_mid.z1": 0.51, "tube_mid.y2": -0.42, "tube_mid.z2": 0.54,
    "rail.x1": 1.96, "rail.y1": 0.12, "rail.x2": 2.1, "rail.y2": 2.28, "rail.z": 0.46,
    "rig.f1": -4.65, "rig.f2": -3.55, "rig.f3": -0.56, "rig.f4": 2.45, "rig.b1": -4.73, "rig.b2": -3.58, "rig.b3": -1.65, "rig.b4": -0.62, "rig.b5": 1.33, "rig.front": 2.67, "rig.back": 4.59,
    "wall.y1": -5.39, "wall.y2": -5.56,
    "sheet.y1": -5.55, "sheet.y2": -5.77, "sheet.z": 0.07,
    "edge.x1": 5.87, "edge.x2": 6.2,
    "band.x1": -6.1, "band.x2": -6.2, "band.top": 2.26, "band.low": 1.97,
    "door.xe": 5.52, "door.xw": 4.57, "door.y": -5.41, "door.top": 2.18, "door.bot": 0.2,
    "white.tl.x": 3.07, "white.tl.y": 2.94, "white.tr.x": 4.21, "white.tr.y": 3.03, "white.bl.x": 3.06, "white.bl.y": 3, "white.br.x": 4.22, "white.br.y": 2.96, "white.top": 0.88,
    "panel.tl.x": 3.07, "panel.tl.y": 3.07, "panel.br.x": 4.98, "panel.br.y": 3.07, "panel.tr.x": 4.98, "panel.top": 1.21,
    "rowers.x1": -5, "rowers.x2": -5.2,
    "weights.y": 4.1,
    "pads.x": -4, "pads.s": -1.87, "pads.n": -1.15,
    "tub.x": 2.86, "tub.y": 2.88,
}
START.update(GUESS)

# The pictures: place of the camera, yaw, pitch down, roll (radians); first guesses.
PICTURES = {
    "f0120": (1.33, -1.89, 1.22, -2.35, 0.10, -0.01),  # 4.00 s
    "f0128": (1.11, -2.11, 1.20, -2.37, 0.04, -0.01),  # 4.27 s
    "f0462": (5.72, -0.35, 1.25, -2.15, 0.01, -0.02),  # 15.40 s
    "f0506": (4.70, -3.62, 1.33, -0.73, 0.03, 0.01),  # 16.87 s
    "f0619": (6.40, 0.12, 1.37, -2.75, -0.01, -0.04),  # 20.63 s
    "f0657": (4.39, 0.54, 1.43, -2.46, 0.02, -0.07),  # 21.90 s
    "f0666": (3.73, 0.41, 1.29, -2.33, 0.03, -0.06),  # 22.20 s
    "f0677": (2.93, -0.13, 1.27, -2.09, 0.05, -0.05),  # 22.57 s
    "f0687": (2.27, -0.62, 1.33, -1.87, 0.07, -0.04),  # 22.90 s
    "f0719": (-0.43, -1.09, 1.27, -1.00, 0.09, -0.00),  # 23.97 s
    "f0720": (-0.50, -1.10, 1.27, -1.00, 0.08, -0.00),  # 24.00 s
    "f0799": (-0.27, -1.19, 1.18, 2.50, -0.03, -0.01),  # 26.63 s  not in the fit: CHECKS
    "f0834": (1.59, -1.46, 1.21, 1.90, -0.02, 0.02),  # 27.80 s
    "f0842": (1.96, -1.61, 1.20, 1.82, -0.03, 0.02),  # 28.07 s
    "f0860": (2.60, -1.96, 1.14, 1.52, -0.02, 0.04),  # 28.67 s  not in the fit: CHECKS
    "f1007": (-2.52, -0.44, 1.99, -1.01, 0.26, -0.00),  # 33.57 s
    "f1011": (-2.62, -0.37, 2.08, -1.01, 0.32, 0.00),  # 33.70 s
    "f1099": (-0.42, -1.87, 1.08, 2.79, 0.41, 0.03),  # 36.63 s
    "f1184": (3.20, 0.01, 1.28, 0.99, 0.30, -0.00),  # 39.47 s
    "f1205": (3.10, -0.17, 1.23, 1.06, 0.33, -0.02),  # 40.17 s
    "f1328": (0.90, -0.72, 1.13, 0.34, 0.06, 0.00),  # 44.27 s
    "f1728": (3.23, -0.58, 1.21, 0.65, 0.09, 0.02),  # 57.60 s
    "f1788": (0.22, -0.75, 1.16, -0.69, 0.26, 0.05),  # 59.60 s
    "f1890": (4.43, -3.02, 1.25, 0.79, 0.05, -0.03),  # 63.00 s
    "f1920": (3.41, -2.73, 1.21, 0.32, -0.03, -0.01),  # 64.00 s
    "f1951": (2.03, -2.67, 1.19, -0.85, 0.12, 0.02),  # 65.03 s
    "f1958": (1.66, -2.41, 1.19, -1.00, 0.14, 0.03),  # 65.27 s
    "f1973": (0.90, -1.58, 1.21, -1.17, 0.06, 0.03),  # 65.77 s
    "f1983": (0.37, -1.17, 1.23, -1.14, 0.03, 0.02),  # 66.10 s  not in the fit: CHECKS
    "f2136": (-1.45, -1.93, 1.16, -2.16, 0.16, 0.06),  # 71.20 s
    "f2191": (2.44, -0.93, 1.10, -2.25, 0.18, -0.01),  # 73.03 s
    "f2513": (-1.95, 1.37, 1.20, -0.48, 0.06, 0.04),  # 83.77 s
}
for s, guess in PICTURES.items():
    names = ("x", "y", "z", "yaw", "pitch", "roll")
    SIZE[s] = (1920, 1080)
    CAMERAS[s] = (*(f"cam_{s}.{n}" for n in names), "lens.focal", "lens.k1", "lens.k2")
    START.update({f"cam_{s}.{n}": v for n, v in zip(names, guess)})
    ROLL[f"cam_{s}.roll"] = 0.3                              # a camera in the hand banks


def place(board, corner):
    """(a, b) on a board for a corner named by the compass, "sw"; for one letter, "s", a point somewhere on that edge."""
    if board.startswith("hexagon"):
        return math.cos(math.radians(HEXAGON[corner])), math.sin(math.radians(HEXAGON[corner]))
    ew = {"w": -1, "e": 1}.get(corner[-1], "?")
    ns = {"s": -1, "n": 1}.get(corner[0], "?")
    return (ns, ew if ew == "?" else -ew) if board.rsplit("_", 1)[0] in NORTHWARD or board in NORTHWARD else (ew, ns)


def readings(table):
    """The rows of a table: a picture, a word, and then either corners of a box, each a name and a pixel (u, v), or pixels alone.  Pixels alone
    lie on the point of that name (POINTS, or a crossing of two seams, "s1,t2"), or anywhere on the tube, ring or piece of a seam of that name;
    "s8/4" is the piece of the seam s8 between t4 and t5, "t3/6" that of t3 between s6 and s7; a b behind it says that the camera was turning and
    the seam is a blurred band of which the middle was read, no better than a corner."""
    out = []
    for line in table.strip().splitlines():
        picture, word, *rest = line.split()
        if word in PLACE:
            board, height = PLACE[word]
            out += [(picture, board, *place(board, c), height, float(u), float(v)) for c, u, v in zip(rest[::3], rest[1::3], rest[2::3])]
            continue
        if "/" in word:
            seam, k = word.rstrip("b").split("/")
            a, b = (f"t{k}", f"t{int(k) + 1}") if seam[0] == "s" else (f"s{k}", f"s{int(k) + 1}")
            TUBES[word] = (seam, a, "0", seam, b, "0") if seam[0] == "s" else (a, seam, "0", b, seam, "0")
        point = POINTS.get(word) or ((*word.split(","), "0") if "," in word else None)
        out += [(picture, *point, float(u), float(v)) if point else (picture, word, "?", float(u), float(v)) for u, v in zip(rest[::2], rest[1::2])]
    return out


HAND = """
f0120 vault_sw.plate  nw 1393 717
f0120 vault_sw.skirt  nw 1363 691
f0120 vault_sw.top    ne 1244 565  nw 1374 541
f0120 vault_w.plate   se 1830 842
f0120 vault_w.post    se 1833 828
f0120 vault_w.top     se 1868 597  sw 1853 579
f0120 dark.top        se 305 592  ne 590 706  nw 835 647  w 598 598  s 380 582
f0120 plyo.foot       ne 941 958  nw 1052 886
f0120 plyo.top        ne 942 668  nw 1061 632  sw 905 608
f0120 tube_sw.1       1351 566
f0120 window_w        930 399  847 308  800 344  903 474
f0128 vault_sw.plate  ne 1304 884  nw 1437 791
f0128 vault_sw.post   se 1154 833  ne 1272 866
f0128 vault_sw.skirt  nw 1412 759
f0128 vault_sw.top    ne 1282 622  nw 1420 595
f0128 dark.top        se 200 657  s 300 652
f0128 plyo.top        sw 912 677  ne 951 754  nw 1094 708
f0128 tube_sw.1       1396 625
f0128 tyre_e          359 521  356 576  363 442  384 348
f0128 tyre_w          849 623  827 490  792 388  739 317
f0128 window_w        938 447  851 353  867 540  792 399
f0462 early_se.plate  ne 483 950  nw 672 886
f0462 early_se.post   ne 521 933  nw 633 896
f0462 early_se.top    se 375 602  sw 478 596  nw 626 610  ne 496 623
f0462 vault_ne.top    se 1479 784  sw 1482 688
f0462 hexagon.top     s 1421 643  se 1439 649  ne 1489 649
f0462 dark.top        se 901 574  ne 1054 574
f0462 tyre_e          780 574  788 527  803 501  823 478  849 460  782 602  795 639
f0462 tyre_e_hole     817 574  831 531  851 513  872 507  837 624  855 643
f0462 tyre_w_hole     856 574  896 512  890 631
f0462 window_e        399 502  528 503  464 425  464 579
f0462 early_e.1       520 654
f0506 vault_ne.plate  sw 1481 892
f0506 vault_ne.post   sw 1518 891  se 1649 914
f0506 vault_ne.top    sw 1543 616  se 1684 620  nw 1568 590  ne 1676 592
f0506 vault_w.plate   se 520 679  ne 657 666
f0506 vault_w.skirt   ne 650 650
f0506 vault_w.top     se 515 575  ne 647 570  sw 498 570
f0506 dark.foot       se 194 915  ne 484 847
f0506 dark.top        se 142 610  ne 452 602
f0506 bench_n.foot    sw 1150 686  nw 1188 672  se 1270 706
f0506 bench_n.top     nw 1172 621  sw 1160 627  ne 1301 637  se 1290 641
f0506 crates.top      sw 590 521  se 605 521  ne 670 521
f0506 rail.1          1047 674
f0506 rail.1e         1110 771
f0506 rail.1w         980 749
f0506 rail.2          1240 634
f0506 rail.2e         1296 701
f0506 rail.2w         1186 689
f0506 tube_e.2        1561 641
f0506 rig.f4          1304 691
f0619 vault_se.plate  ne 1106 881  nw 1250 848
f0619 vault_se.post   ne 1128 869  nw 1219 848
f0619 vault_se.top    se 1010 612  sw 1092 606  nw 1222 619  ne 1127 631
f0619 vault_ne.top    se 1767 742
f0619 dark.top        se 1444 578  ne 1604 576
f0619 tube_e.1        1140 654
f0619 tyre_e          1333 575  1338 535  1350 505  1368 484  1394 470  1336 600  1346 638
f0619 tyre_e_hole     1371 575  1385 535  1399 521  1419 514  1385 623  1403 640
f0619 tyre_w_hole     1411 575  1443 518  1441 634
f0619 window_e        1006 526  1119 526  1062 460  1066 590
f0657 vault_se.plate  nw 538 932
f0657 vault_sw.plate  ne 1242 688  nw 1339 661
f0657 vault_sw.skirt  nw 1327 649
f0657 vault_sw.top    ne 1240 582  nw 1322 567
f0657 vault_w.plate   ne 1695 706
f0657 vault_w.top     ne 1705 571
f0657 hexagon.plate   ne 1553 871  se 1456 851
f0657 hexagon.post    ne 1547 852  n 1589 845  se 1493 843
f0657 hexagon.top     ne 1551 700  s 1487 684  se 1494 699
f0657 dark.foot       se 904 761
f0657 dark.top        se 919 598  ne 1086 605
f0657 plyo.top        nw 1161 609
f0657 rail.1w         1627 936
f0666 vault_se.plate  nw 235 964
f0666 vault_sw.plate  ne 1087 681  nw 1195 653
f0666 vault_sw.skirt  nw 1182 640
f0666 vault_sw.top    ne 1083 567  nw 1180 556
f0666 vault_w.plate   ne 1567 697
f0666 vault_w.skirt   se 1389 662
f0666 vault_w.top     se 1393 560  ne 1581 556
f0666 hexagon.plate   se 1303 874  ne 1411 893  n 1508 860
f0666 hexagon.post    se 1346 858  ne 1402 868  n 1456 852
f0666 dark.foot       ne 848 800
f0666 plyo.top        nw 991 595
f0666 bench_s.foot    nw 1165 797  ne 1095 838
f0666 bench_s.top     ne 1115 720  nw 1145 706
f0666 rail.1          1492 905
f0666 tube_sw.1       1158 569
f0666 tube_mid.1      1532 607
f0677 vault_sw.plate  ne 889 706  nw 1000 666
f0677 vault_sw.post   ne 872 699
f0677 vault_sw.skirt  nw 976 650
f0677 vault_sw.top    ne 872 573  nw 975 554
f0677 vault_w.plate   se 1222 700  ne 1437 714
f0677 vault_w.skirt   se 1232 678  ne 1437 708
f0677 vault_w.top     se 1231 559  ne 1437 558
f0677 vault_nw.plate  se 1834 747  sw 1757 691
f0677 vault_nw.post   se 1858 740
f0677 vault_nw.top    sw 1772 577  se 1866 607
f0677 hexagon.plate   se 1175 1006  ne 1343 1030  n 1449 963
f0677 hexagon.post    se 1233 974  ne 1322 989  n 1381 956
f0677 hexagon.top     s 1218 728  se 1236 751  ne 1332 758  n 1398 737
f0677 bench_s.foot    nw 975 872  sw 735 832
f0677 bench_s.top     ne 926 793
f0677 crates.foot     se 1506 649  ne 1602 650
f0677 crates.top      se 1503 479  ne 1601 479
f0677 tube_sw.1       958 572
f0677 tube_nw.2       1788 601
f0677 tube_mid.1      1393 616
f0687 hexagon.top     s 1198 848  se 1257 900  ne 1397 902  n 1451 862
f0719 vault_w.plate   ne 1004 1020
f0719 vault_w.skirt   ne 971 959
f0719 vault_w.top     se 400 726  ne 972 668  nw 889 634
f0719 vault_nw.plate  sw 1271 775  se 1557 858
f0719 vault_nw.post   se 1563 841
f0719 vault_nw.skirt  sw 1299 742
f0719 vault_nw.top    sw 1307 623  se 1586 671  ne 1625 648  nw 1362 610
f0719 crates.top      se 820 484  ne 977 483
f0719 tube_nw.2       1352 657
f0719 tube_mid.1      873 811
f0719 rig.f1          1104 668
f0719 rig.f3          1824 837
f0720 vault_w.plate   ne 1027 1036
f0720 vault_w.skirt   ne 978 968
f0720 vault_w.top     se 397 732  ne 990 675  nw 895 636
f0720 vault_nw.plate  se 1575 863  sw 1290 780
f0720 vault_nw.post   se 1574 843
f0720 vault_nw.skirt  sw 1317 745
f0720 vault_nw.top    sw 1312 622  nw 1377 611  se 1598 671  ne 1645 648
f0720 crates.top      se 825 484  ne 980 482
f0834 vault_se.plate  ne 1029 873  nw 1122 949  sw 1404 890
f0834 vault_se.post   ne 1044 878  nw 1106 933
f0834 vault_se.skirt  sw 1383 851
f0834 vault_se.top    ne 1046 621  nw 1115 633  sw 1395 622
f0834 vault_ne.plate  sw 325 939
f0834 vault_ne.post   sw 332 922
f0834 vault_ne.top    sw 317.5 611
f0842 vault_se.plate  ne 1104 914  nw 1204 1014  sw 1522 938
f0842 vault_se.post   ne 1127 928  nw 1194 988
f0842 vault_se.skirt  sw 1492 891
f0842 vault_se.top    ne 1136 625  nw 1207 638  sw 1511 629
f0842 vault_ne.plate  sw 303 975  se 397 884
f0842 vault_ne.post   sw 317 955
f0842 vault_ne.skirt  nw 9 876
f0842 vault_ne.top    sw 297 611  se 365 602
f0842 tube_e.1        1138 657
f0842 tube_e.2        314 645
f0842 window_e        1768 491  1859 364  1867 618
f1007 vault_nw.top    sw 1748 925  nw 1787 852
f1007 tube_nw.2       1822 990
f1007 s1,t1           1655 890
f1007 s1,t2           1552 1021
f1011 vault_nw.top    sw 1755 938  nw 1793 858
f1011 tube_nw.2       1819 1012
f1011 rig.f1          1287 741
f1011 rig.f2          1505 856
f1011 s1,t0           1718 786
f1011 s1,t1           1656 882
f1011 s1,t2           1551 1019
f1099 vault_se.plate  nw 72 526  sw 287 440
f1099 vault_se.post   nw 62 518
f1099 vault_se.skirt  sw 272 417
f1099 vault_se.top    sw 242 237
f1099 dark.foot       nw 640 842
f1099 dark.top        nw 444 263  sw 729 220
f1099 plyo.foot       ne 996 750  nw 1262 793
f1099 plyo.top        ne 1003 386  nw 1318 425  sw 1287 352  se 1060 340
f1099 bench_s.foot    se 320 805  sw 520 908
f1099 tyre_e          747 172  775 24
f1099 tyre_w          1131 204  1120 94  1123 333
f1099 window_e        482 109  594 109  541 201
f1099 window_w        1467 131  1699 128  1590 254
f1184 vault_ne.plate  nw 908 942
f1184 vault_ne.top    se 1679 478  sw 1734 553
f1205 vault_ne.plate  nw 824 843  sw 1404 1037
f1205 vault_ne.post   sw 1400 977
f1205 vault_ne.skirt  nw 868 782
f1205 vault_ne.top    nw 846 372  sw 1550 435  se 1523 386  ne 957 339
f1205 tube_e.2        1545 497
f1328 bench_n.top     sw 791 677
f1328 rail.1          1425 920
f1328 rail.2          1000 664
f1728 vault_ne.plate  nw 937 992
f1728 vault_ne.skirt  nw 990 942
f1728 vault_ne.top    sw 1603 657  se 1673 612
f1728 tube_e.2        1610 722
f1788 vault_w.plate   se 35 873  ne 500 757
f1788 vault_w.skirt   ne 479 692  se 43 802
f1788 vault_w.top     ne 456 447
f1788 vault_nw.plate  se 1082 639  sw 852 568  ne 1164 597
f1788 vault_nw.post   se 1090 623  ne 1151 596
f1788 vault_nw.skirt  sw 876 538
f1788 vault_nw.top    sw 876 428  se 1104 469  ne 1166 456
f1788 crates.top      sw 410 301  se 429 300  ne 582 297
f1788 tube_nw.2       916 456
f1788 tube_mid.1      373 571
f1788 rig.f1          735 473
f1788 rig.f2          843 502
f1890 vault_ne.plate  sw 251 985  se 494 926
f1890 vault_ne.post   se 450 933
f1890 vault_ne.top    sw 231 618  se 406 598
f1890 tube_e.2        262 648
f1920 rail.1          238 804
f1920 rail.1e         380 950
f1920 rail.1w         143 944
f1951 vault_sw.top    ne 128 547  nw 188 517
f1951 vault_nw.top    sw 1013 508  se 1150 528  ne 1193 520
f1951 bench_s.foot    nw 915 923  ne 1090 1025
f1951 bench_s.top     ne 1065 810  nw 975 777
f1951 bench_n.top     sw 1591 604  se 1822 635
f1951 rail.1          1691 742
f1951 rail.1e         1806 930
f1951 rail.1w         1520 850
f1958 vault_sw.plate  ne 247 783  nw 321 678
f1958 vault_sw.top    ne 187 535  nw 276 504
f1958 vault_w.top     ne 960 498
f1958 vault_nw.top    sw 1160 508  se 1310 535  ne 1355 531
f1958 hexagon.post    s 1345 935  se 1440 955
f1958 hexagon.top     sw 1330 665  s 1372 700  se 1493 712  ne 1523 696
f1958 bench_s.top     ne 1235 942  nw 1120 872
f1958 tube_sw.1       270 530
f1958 tube_nw.2       1185 533
f1958 tube_mid.1      915 558
f1973 vault_sw.plate  ne 60 924  nw 250 780
f1973 vault_sw.post   ne 37 908
f1973 vault_sw.skirt  nw 215 755
f1973 vault_sw.top    nw 205 575
f1973 vault_w.plate   se 712 834  ne 1037 812
f1973 vault_w.skirt   ne 1019 778
f1973 vault_w.top     ne 1028 591
f1973 vault_nw.plate  se 1472 780  sw 1288 720
f1973 vault_nw.post   se 1472 769  ne 1531 750
f1973 vault_nw.skirt  sw 1307 696
f1973 vault_nw.top    se 1491 641  ne 1545 632  nw 1360 600
f1973 hexagon.top     sw 1598 1000
f1973 crates.top      sw 936 486  se 956 487  ne 1061 488
f1973 tube_sw.1       173 609
f1973 tube_nw.2       1338 630
f1973 tube_mid.1      966 672
f1973 rig.f3          1712 793
f2136 vault_sw.plate  nw 803 947
f2136 vault_sw.skirt  nw 751 885
f2136 vault_sw.top    ne 82 653  se 84 580  nw 754 559  sw 650 525
f2136 tube_sw.1       656 625
f2136 window_w        177 275  30 423  142 367
f2191 hexagon.post    s 1625 953  se 1681 1034  ne 1800 1058
f2191 hexagon.top     se 1768 711
f2191 bench_s.top     ne 1265 742
f2513 rig.f1          396 853
f2513 rig.f2          612 970
"""

TUBE_LINES = """
f0120 tube_sw         1374 570  1505 585  1604 595  1721 606  1824 616
f0462 early_e         538 661  585 672  803 713  912 729  1345 776
f0506 rail            1062 679  1105 667  1145 655  1182 643  1214 634
f0619 tube_e          1155 658  1208 670  1390 704  1499 721  1660 745
f0666 rail            1536 907  1623 920  1715 932  1809 943  1905 952
f0666 tube_sw         1166 569  1207 571  1251 572  1331 573  1384 573
f0666 tube_mid        1528 612  1516 623  1500 636  1482 651  1460 668
f0677 tube_sw         966 572  1008 573  1083 574  1161 574  1219 573
f0677 tube_nw         1460 603  1536 603  1627 604  1697 605  1768 607
f0719 tube_nw         978 732  1119 706  1206 689  1286 672  1341 661
f0719 tube_mid        902 838  951 875  1017 929  1089 987  1191 1070
f0842 tube_e          1076 662  833 671  705 670  569 666  344 650
f1205 tube_e          1892 566  1825 552  1755 538  1684 524  1612 510
f1788 tube_nw         482 520  620 499  734 482  821 469  897 459
f1788 tube_mid        378 587  419 635  517 751  625 871  810 1053
f1958 tube_sw         347 528  429 525  531 522  585 520  649 519
f1958 tube_nw         1076 535  1103 534  1136 532  1159 531  1183 530
f1958 tube_mid        955 572  1011 591  1085 612  1198 643  1323 676
f1973 tube_sw         191 614  263 616  421 617  525 616  666 612
f1973 tube_nw         1034 647  1122 643  1199 639  1266 635  1327 630
f1973 tube_mid        984 682  1064 731  1136 773  1357 891  1523 976
"""

SEAMS = """
f0120 s2/5   1636.4 815.9  1699.8 826  1745 833.5  1790.3 841.3
f0120 s3/5   1612.2 950.7  1675.1 964.3  1735.1 977.2  1795 990  1858 1003.3
f0120 t6/2   1531 1051.2  1543.8 1016.8  1582.4 903.7  1593.3 868.6  1608.8 815.7
f0120 t7/3   952.7 1049.6  1043.5 989.2  1088.8 959.2  1144.4 922.5  1192.8 890.7
f0128 s2/5   1708.2 890.2  1759.5 898.4  1835.1 908.9  1889.7 915.3
f0128 t6/2   1675.4 1062.1  1683.5 1016.7  1689.1 971  1693.2 891.3
f0128 t7/2   1327.4 916.5  1377.6 868.5  1402.3 844.2
f0128 t7/3   1161.4 1064.8  1200.2 1030.4  1241.1 993.8  1282 957.2  1327.4 916.3
f0462 s7/4   1373.6 924.9  1290.9 915.2
f0462 s7/5   1216.8 904.2  1116.8 888.1  1025.9 871.5
f0462 s8/5   1085.7 1059.4  958.2 1020.5  849.9 982.9
f0462 t5/7   1243.8 926.9  1208 978.4  1161.1 1042.8
f0462 t6/6   1079.4 807.2  1048.2 828.4  1009.7 854.1
f0462 t6/7   974.3 874.6  916 910.8  845.5 953.1
f0462 t6/8   791.6 982.4  726 1016.7  644.9 1057.4
f0506 s5/3   972.9 718  946.5 724.6  916.1 732
f0506 s6/2   1176.9 713.6  1161.2 719.4  1144.4 725.5
f0506 s6/3   1128.7 733.5  1071.2 751.6  1047.5 757.3
f0506 s7/2   1339.4 724.9  1320.8 737.4  1299.7 751.3
f0506 s7/3   1282.3 762.9  1255.7 779.9  1225 799.1
f0506 s9/4   1679.3 941.8  1680.5 969.8  1681.5 998.4
f0506 t3/5   1044.4 712.9  1124.1 726.3
f0506 t3/6   1156.6 733.6  1211 742.3  1269.1 751.1
f0506 t4/6   1056.8 767.5  1136.6 786.3  1189.2 798.5
f0506 t4/7   1230.8 807.1  1269.7 815  1310.2 823
f0506 t6/3   482.7 730.6  495.4 740.2  508.1 749.7
f0506 t6/4   521.9 757.9  541.4 770.8  563.3 784.9
f0619 s7/5   1686.2 882.4  1611.9 864.6  1544.1 848
f0619 s8/4   1720 1040
f0619 s8/5   1573.8 986.9  1478.1 950.7  1395.5 918.3
f0619 s8/6   1344.5 899.3  1296.3 879.4  1253.1 861.3
f0619 s9/5   1238.7 1056.2  1196.3 1026.5  1158.4 999.6
f0619 s9/6   1080 940  1100 952
f0619 s9/7   989.8 876.5  957.8 850.4  930.7 828
f0619 t5/7   1650 975  1680 955
f0619 t5/8   1589.6 1020.2  1540.6 1054.6
f0619 t6/7   1503.9 850.6  1452.3 874  1392.9 899.7
f0619 t6/8   1341.8 918.2  1264.9 945.8  1176.3 974.8
f0619 t6/9   1101.8 995.7  991.6 1025.9  869.3 1054.5
f0657 t5/6   1131.6 1005.9  1169.6 983.4  1206 958.2
f0657 t6/6   963.1 897.7  1034.6 868.3  1100.2 841  1145.9 821.7
f0657 t6/7   719 986.7  759.9 970.4  801.4 956  846.8 942.8
f0666 t3/4   1799.4 830.1  1807.7 858.1  1816.9 890.4
f0666 t3/5   1850.5 1005.8  1859.7 1048
f0666 t5/6   1023.4 989.5  975.5 1020.3  921.8 1053.6
f0666 t6/6   786.3 902.6  832.3 884  892.4 859.4  938 840.6
f0677 t3/2   1641.7 723.5  1658.2 743.8  1677.2 767.6
f0677 t3/3   1692.3 789.1  1716.5 821.9  1745.3 861.8
f0677 t3/4   1768.9 898.7  1810 956.1  1860.4 1029.5
f0677 t4/2   1449.5 726.9  1450.7 744  1452 764.9
f0677 t4/3   1452.5 783.4  1454 814.5  1455.4 852.2
f0677 t4/4   1453.9 886  1454.2 941.3  1453.3 1012.4
f0677 t6/4   908.8 819.5  866.7 844.8  818.4 873.4
f0677 t6/5   728.4 923.8  638.5 972.7  531.2 1028.9
f0687 t3/2   1561.5 748.4  1590 773.1  1623.2 802.3
f0687 t3/3   1651.1 828.5  1695.9 868.3  1749.7 917.1
f0687 t3/4   1787.1 957  1835.4 1003.6  1886.2 1053.8
f0687 t4/4   1453.2 986.1  1472.8 1042.3
f0687 t6/3   874.2 815.6  836.6 851.2  791.1 893.8
f0719 s1/1   1264.5 731.6  1241.7 738.6
f0719 s1/2   1208.8 748.9  1151.7 765.7  1087 783.8
f0719 t1/2   1649.5 775.1  1704.9 785.7
f0719 t1/3   1758.4 797.7  1822.4 810.3  1888.5 823.1
f0719 t2/2   1608.1 852.9  1644.9 863
f0719 t2/3   1705.7 880.3  1791.7 903.7  1881.7 927.5
f0719 t3/2   1293.7 894.6  1395.7 937.8  1513.7 985.7
f0719 t3/3   1605.7 1019.4  1703.8 1054
f0720 s1/1   1275.6 733.9  1250.2 740.6
f0720 s1/2   1218 752.8  1161 770.2  1096.2 789
f0720 t1/2   1661.8 777.1  1717.8 787.7
f0720 t1/3   1767.3 798.3  1826.9 810.6  1893 823.9
f0720 t2/2   1624.7 857.8  1661.9 868.9
f0720 t2/3   1718.5 882.7  1799.2 904.3  1883.4 926.3
f0720 t3/1   1093 806.1  1161.6 836.6  1242.2 871.4
f0720 t3/2   1310.6 901.8  1416 945.6  1537.5 993.8
f0720 t3/3   1631.8 1027.4  1715.8 1057.4
f0834 s8/5   563.2 987.3  689.9 983.5  813.8 975.5
f0834 s9/4   427.5 866.7  480.2 867  528.6 866.9
f0834 s9/5   587.9 868.3  680.4 866.8  771.6 863.6
f0834 t4/7   91.9 1050.5  133.3 1012.1  169.8 978.6
f0834 t5/7   491 1050.5  506.5 1000.6
f0834 t6/7   903.4 1054.6  883.9 1014.7  867.4 980.3
f0834 t6/8   846.7 950  825.5 907.7  808.7 873.3
f0834 t6/9   798.6 851.4  787.4 826.2  778.1 804.8
f0842 s8/5   610 1046  650 1046  700 1045  750 1043  810 1040
f0842 s9/4   431.4 891.9  488.3 894.7  541.1 896.6
f0842 s9/5   606.5 897.9  709.5 897.3  812 894.3
f0842 t4/7   84.9 1054.2  124.3 1022.2
f0842 t5/8   547.5 947.5  522.5 1005  490 1072.5
f0842 t6/8   890.2 1009  869.6 953.1  853.8 908.8
f0842 t6/9   845.3 881.1  833.8 850.6  824.3 825.2
f1007 s0/0   1522.9 733  1493.8 757.5  1460.5 784.9
f1007 s0/1   1430.1 804.2  1385.3 834.9  1333.3 869.2
f1007 s1/0   1710.8 809.6  1690.4 840.7  1666.3 876
f1007 s1/1   1644 904.7  1610 948.9  1568.5 999.9
f1007 t0/0   1559.4 740.1  1623.9 764  1691.9 789.2
f1007 t1/0   1471.6 807.3  1545.3 840  1624.4 874.9
f1007 t1/1   1676.8 900.2  1717.2 918.4
f1007 t2/0   1340.2 898.7  1422.2 948.4  1512.6 1002.3
f1007 t2/1   1576.4 1036.2  1613.9 1057.3
f1011 s0/0   1528.7 715  1497.4 738.4  1461.5 764.4
f1011 s0/1   1432.5 787.4  1387 819.8  1334.1 856
f1011 s1/0   1714.5 797.2  1693.6 830  1668.8 867.3
f1011 s1/1   1646.6 898.3  1611.6 944.9  1568.9 998.5
f1011 t0/0   1564.1 719.9  1628.3 747.1  1695.8 776
f1011 t1/0   1474.9 791.2  1548.6 827.1  1627.2 865.4
f1011 t1/1   1683.5 895.1  1728 917.3
f1011 t2/0   1341.8 887.5  1423.4 940.9  1512.9 998.8
f1011 t2/1   1575.4 1035.9  1612.3 1058.4
f1099 t6/5   83.3 912  128.9 966.1  178.9 1020.4  231.3 1072.4
f1099 t7/2   1876 997.3  1738.2 983.4  1582.9 963.2
f1099 t7/3   1443.7 941.9  1232.9 902.4  1025.8 854.4
f1099 t7/4   895 812.4  776.8 779.4
f1099 t7/6   251.3 579.9  219.1 564.9  188.6 550.3
f1184 s7/1   78.6 847.9  92.8 903.4  112.7 972
f1184 s8/2   520.9 836.2  602.6 895.6  708.9 967.1
f1184 t1/9   634.5 599.4  697.5 577.3  751.3 558.6
f1184 t3/8   793.9 972.4  860 914.5
f1205 s7/1   38.2 802.1  54.8 851.1  77.1 911.2
f1205 s7/2   98.2 954.3  119 999.3  144.4 1050.6
f1205 s8/2   462 772.7  542.5 821.1  645.3 878.7
f1205 s8/3   735 920.4  862.9 980.7  1026.2 1048.7
f1205 s9/1   550.1 585  603.5 601.6  665.1 620.4
f1205 s9/4   1539.3 833.1  1638.7 853
f1205 t1/9   563.2 559.2  623.1 537.2  674.2 518.7
f1205 t2/7   143.4 913  275.6 841  396 776.3
f1205 t3/7   502.6 1037.9  583 977.5  655.5 922.3
f1328 t1/2   125.8 763.6  171.5 764.6  218.7 765.3
f1328 t1/3   268.1 766.2  348 766.1  430.6 765.2
f1328 t1/5   722.7 752.7  801.2 747.8  877.1 742.3
f1328 t1/6   981.2 732.4  1015.1 729.2
f1328 t2/4   445.2 857.6  558.4 853  672.2 846
f1328 t2/5   755.8 839.5  864.1 829.5  966.2 818
f1328 t2/6   1027.8 811.7  1080.1 802.7  1125.2 794.6
f1328 t3/3   40.5 1020.5  141.2 1030.4  250.2 1037.6
f1328 t3/4   359.4 1039  524.5 1033  692.4 1018.8
f1328 t3/5   815 1007.5  968.6 982.3  1105.8 953.8
f1328 t3/6   1178.4 938.5  1237.6 922.5  1291.8 906.8
f1728 s6/1   60.4 820.9  20.7 879.7
f1728 s7/1   328.1 796.4  325.6 832.2  323.1 876
f1728 s7/2   323.8 914.7  325.2 971.5  328.6 1042.6
f1728 s9/1   812.1 734.2  851.2 755.6  896.8 780.2
f1728 t2/6   42.2 928  160.6 916.5  280.4 902.5
f1728 t3/7   595.1 1061.3  682 1038.6  763.4 1015.4
f1728 t3/8   833.2 995.6  902.4 970.8
f1788 s4/0   1521.8 598.4  1513.1 616.5  1502.7 637.6
f1788 s4/1   1495 656.6  1482.7 686.2  1467.2 722
f1788 s5/0   1723.9 646.7  1730.1 670.3  1737.1 698
f1788 s5/1   1745.7 721.3  1757.9 758.3  1771.9 803.8
f1788 s5/2   1778.6 846.1  1798.2 913.9  1820.7 1002.3
f1788 t1/2   1188.8 569  1225 577.9  1262.5 587.3
f1788 t1/4   1532.3 657.8  1619.4 679.3  1707.8 701.2
f1788 t1/5   1764.8 715.3  1825.4 730.2  1890.2 746.2
f1788 t2/2   1127.9 635.2  1159.2 644.7
f1788 t2/4   1497 749.3  1610.5 781.5  1726.2 813.8
f1788 t2/5   1807 833.8  1879.3 853.9
f1788 t3/2   808.9 659.7  884.2 695.6  973.9 737
f1788 t3/3   1052.6 769.2  1172.8 818.9  1310.4 873
f1788 t3/4   1422.3 916.4  1582.9 971  1747.6 1023
f1890 s8/2   175.6 794.7  171.9 816.1  167.8 841.3
f1890 s8/3   168.9 863.7  164.4 897.7  159.5 939.1
f1890 s8/4   155.2 970.4  152.7 1009.5  150.5 1055.6
f1890 s9/4   501.8 951.4  525.3 981.4  550.2 1012.1
f1890 t3/7   29.8 873.6  87.1 865.2  144.1 856.5
f1890 t4/7   39.2 973.7  114.1 962
f1920 s7/2b  597 805  590 845
f1920 s7/3b  584 870  572 905  563 945
f1920 s7/4b  556 970  550 1000
f1920 t2/4   116.7 793  156.6 795.6  198.1 798
f1920 t2/5   315.2 799.8  361.7 798.7  409.4 797.3
f1920 t2/6   451.6 800.8  518.8 800  587.2 798.4
f1920 t3/4   26.8 844.4  79.8 848.4  132.3 851.7
f1920 t3/5   230.3 855.8  339.5 860.1
f1920 t3/6   391.1 859.8  474.2 858.9  559.4 856.5
f1920 t3/7   623.9 856.6  710.5 851.6  796.1 845.3
f1920 t4/5   37.4 938.3  124.7 946.4  219.7 952.9
f1920 t4/6   295.4 954.9  408.4 956.6  515 955.2
f1951 s5/3b  1385 795  1410 770  1440 745  1467 720
f1951 t2/5   1537.8 697.2  1589.1 708  1645.8 719.9
f1951 t2/6   1745.4 735.3  1818 749.8  1887.6 763.6
f1951 t3/4   1280.2 702.3  1350.8 718.7  1427.2 736
f1951 t3/5   1479.4 746.5  1537.1 759.8  1673.8 790.5
f1951 t3/6   1789.5 813.6  1840.2 825.1  1891.4 836.6
f1951 t4/2   867.4 654.6  902.6 666.2  944.3 679.9
f1951 t4/3   979 694.4  1036.4 712.3  1101.7 732.3
f1951 t4/5   1400.7 827.5  1508.4 859.6  1624.9 892.9
f1951 t4/6   1704.5 909.8  1790.6 932.7  1885 957
f1951 t5/3   792.3 733.7  843.4 763.1  904.7 797.3
f1951 t5/5   1232 955.8  1347 1006.2  1468.1 1056.2
f1958 s5/3b  1607 860  1625 830  1640 800
f1958 t2/4   1548.3 699.4  1617.9 715.6  1691.9 732.6
f1958 t2/5   1745.1 747  1812.2 764.7  1886 784.3
f1958 t3/4   1459.3 745.1  1541.1 767.8  1630.1 792.1
f1958 t3/5   1690.4 809.5  1763 830.1  1838.6 851.3
f1958 t4/2   998.2 668.3  1036.2 684.8  1081.8 704.4
f1958 t4/3   1121.5 720.6  1186.2 746.9  1260.8 776.8
f1958 t4/5   1613.6 918.3  1735.5 963.9  1866.5 1011.4
f1958 t5/2   801.2 689.3  833.6 712.7  872 740.1
f1958 t5/3   906.5 766.3  962.9 805.5  1032.4 852.6
f1973 s4/1b  1845 800  1815 830  1787 860
f1973 s4/2b  1752 900  1698 940
f1973 t2/2   1510.1 780.1  1534.6 790.1
f1973 t2/3   1580.8 803.6  1658 829.3  1742.7 857.3
f1973 t2/4   1811.2 877.8  1877.5 897.9
f1973 t3/3   1440.4 858.4  1526.9 896.2  1625.7 938.7
f1973 t4/2   1068.2 824  1113.2 855.2  1169.8 893.9
f1973 t4/3   1222.1 927.3  1305.5 982.1  1407 1046.8
f2136 s0/4   1730.8 907.6  1776.1 916.2  1815.4 923.7  1857.7 931.6
f2136 s0/5   1467.6 853.9  1516.3 863  1567.7 874  1607.2 883.2
f2136 s1/5   1354.3 1043.2  1402.6 1057.7  1442.7 1065.8
f2136 t5/0   1723 870  1738.1 904.2  1754.5 941.2  1770.8 978.2
f2191 t5/4b  1460.5 945.4  1474.2 907.8  1493.1 859.1  1508.5 822.1
f2191 t5/5b  1425.7 1058.1  1447.7 1006.9  1457.3 980.7  1467.9 948.2
f2191 t6/4   1169.1 743.2  1123.4 776.7  1068.2 816.1
f2191 t6/5   965.2 890.2  854.1 963.4  721.4 1045.5
f2513 s0/0   773.9 808.1  707.1 836.1  628.2 868.3
f2513 t1/0   617.7 888.7  676.2 913.7  737.2 938.5
f2513 t2/0   213.2 917.9  235.5 946.1  258.9 973.1
"""

# Read less surely, or in one or two pictures only, or of no use for the cameras: placed after the fit with everything else held.
PLACED = """
f0120 pads.n          1795 706
f0120 pads.s          1660 693
f0120 rowers          1450 636  1640 648
f0462 door.te         69 355
f0462 wall_foot       200 790  250 782
f0506 rig.b4          1100 628
f0506 panel.tl        1406 532
f0506 white.tl        1396 578
f0506 white.tr        1558 584
f0619 door.bw         905 727
f0619 sheet           935 729  1000 720
f0619 wall_foot       870 752  1000 737
f0677 band_low        1271 410  1380 402  1553 393  1642 388
f0677 band_top        1271 379  1380 371  1526 362  1642 357
f0719 rig.b3          1675 692
f0719 band_low        328 356  434 355  844 369  952 374
f0719 band_top        328 305  439 306  836 327  952 336
f0719 rowers          80 762  250 745
f0842 door.bw         1613 784
f0842 door.te         1468 387
f0842 door.tw         1605 362
f0842 edge            409 803  568 815  829 820  1068 812
f0842 sheet           1650 805  1900 865
f0842 wall_foot       1700 843  1800 873  1900 903
f1011 rig.b1          1476 642
f1011 rig.b2          1649 703
f1099 sheet           1400 458  1700 518
f1099 wall_foot       1400 487  1550 517  1700 545
f1205 edge            1510 656  1657 681  1910 721
f1205 white.bl        49 776
f1205 white.br        361 647
f1728 panel.br        780 719
f1728 panel.tl        327 458
f1728 panel.tr        778 456
f1728 tub             292 797
f1728 white.bl        343 781
f1728 white.br        629 748
f1728 white.tl        326 552
f1728 white.tr        616 540
f1788 rig.b5          1768 622
f1788 band_low        312 185  399 187  552 194  667 200
f1788 band_top        312 139  399 143  549 154  663 164
f1788 weights         1490 582  1560 597
f1890 edge            562 730  748 843  850 892
f1890 white.bl        28 764
f1890 white.br        221 740
f1890 white.tl        11 607
f1890 white.tr        206 593
f1958 band_low        965 344  1054 354
f1958 band_top        938 316  1054 328
f1973 band_low        1082 403  1157 410
f1973 band_top        1041 371  1157 382
f1973 pads.n          682 698
f1973 pads.s          560 697
f1973 rowers          300 664  440 661  530 657
f2513 rig.b1          750 725
f2513 band_low        178 301  253 311  402 330  501 347
f2513 band_top        137 225  253 245  402 272  501 293
"""

# Of the three pictures that the fit never sees.
UNSEEN = """
f0799 vault_se.plate  sw 679 778  ne 412 785  nw 465 817
f0799 vault_se.post   ne 417 784  nw 463 812
f0799 vault_se.skirt  sw 660 758
f0799 vault_se.top    sw 647 598  ne 417 602  nw 452 603
f0799 dark.top        sw 1161 633  nw 1021 673
f0799 plyo.foot       ne 1399 1062
f0799 plyo.top        ne 1416 766  sw 1607 724  nw 1646 779
f0799 tube_e.1        424 618
f0860 vault_se.plate  ne 1328 1021
f0860 vault_se.post   ne 1355 1046
f0860 vault_se.top    ne 1389 627  nw 1511 652
f0860 vault_ne.plate  sw 331 992  se 472 902  nw 62 894
f0860 vault_ne.post   sw 358 968
f0860 vault_ne.skirt  sw 343 928  nw 93 848
f0860 vault_ne.top    sw 337 590  nw 72 566
f0860 tube_e.1        1404 675
f0860 tube_e.2        358 625
f1983 vault_w.plate   ne 978 914
f1983 vault_w.skirt   ne 955 878
f1983 vault_w.top     se 548 654  ne 966 652
f1983 vault_nw.plate  se 1489 857  ne 1572 821
f1983 vault_nw.post   se 1502 844  ne 1559 815
f1983 vault_nw.skirt  sw 1288 756
f1983 vault_nw.top    sw 1297 652  se 1520 692  ne 1574 677
f1983 crates.top      sw 871 519  se 890 518  ne 1024 521
f1983 tube_nw.2       1334 677
f1983 rig.f1          1144 688
f1983 rig.f2          1252 721
f1983 rig.f3          1765 858
f0799 s7/5   105.6 952  215.2 934.1  318.3 915.6
f0799 s7/6   390.6 901.7  480.6 883.2  562.5 865.2
f0799 s8/5   95.6 863.5  181.6 853.2  263.9 842.3
f0799 s9/5   91.4 808.4  161.9 800.9  230 793.2
f0799 t5/6   64.9 1053.6  64 1005.3  64.1 967.8
f0799 t5/7   61.1 939.6  62.6 905.1  64.2 876.3
f0799 t6/5   458.9 1003.1  494.8 1038.7  535.6 1073.7
f0799 t6/6   388.6 932.4  420 967  457.5 1004.4
f0799 t7/6   596.5 856.9  650.9 879.7  700.9 902.1  742.5 921.7
f0860 s9/4   521.3 906.4  580.7 917.3  637.6 926.7
f0860 s9/5   710.5 937.3  831 948.5  956.8 956
f0860 t4/7   51.9 1054.6  124.1 1018.6
f0860 t5/8   559.9 1050.1  613.5 992.6  654.1 948.7
f0860 t6/8   1007.2 1052.5  1009 1010.1  1010.4 977.1
f0860 t6/9   1006.4 942.6  1006.5 898.5  1006.6 863.3
f1983 s4/1   1905.3 895.7  1892.5 918.1  1876.4 945.4
f1983 s4/2   1862 971.1  1838.5 1009.5  1807 1057.9
f1983 t1/2   1595.8 794.5  1632.2 803.6  1670.1 812.9
f1983 t2/2   1538.9 858.3  1569.6 868
f1983 t2/3   1625.9 885.7  1721.3 915  1826 946.3
f1983 t3/3   1467.5 972.7  1561.4 1013.4  1667.5 1057.9
"""

READINGS += readings(HAND) + readings(TUBE_LINES) + readings(SEAMS)
LOOSE += readings(PLACED)
CHECKS += readings(UNSEEN)
FINE = {word: SHARP for word in TUBES if "/" in word and not word.endswith("b")}
LAST_STAGE = True                                            # down to the minimum: views.py
