"""Readings for the 12 m Quad at World Chase Tag's World Championship WCT 7, June 2026, for views.py.

    python arena/measure/views.py arena/measure/wct2026_readings.py      # the fit again, two or three minutes

SOURCE.  One video on World Chase Tag's channel, "World #1 vs World #2, Hollywood Freerunners v Parkour59, WCT7 Open Semi-Final"
(youtu.be/6evVY388P6k), at 1920 x 1080 and 50 frames a second: the broadcast from Evry-Courcouronnes near Paris, 6 and 7 June 2026.
A picture is named by its second in the video: "s332.00" is the frame at 332.00 s, the sharpest within an eighth of a second.
Ten pictures are from a camera that hangs over the south side, 7 to 8 m up, and moves, pans and zooms (900 to 2200 px); two from a camera
behind the Starter Plate, 2.5 to 2.7 m up; ten from cameras at a man's height, 1.4 to 1.7 m, on the west side (4 pictures from 3 places), in
the north (1), in the north-east corner (2) and on the east side (3).  Two more pictures, s246.54 (high) and s508.56 (north-east corner), were
set aside before the first fit and check it (CHECKS).

HOW IT WAS READ.  Two ways, kept apart below.  BY_EYE: in enlargements with a grid, one by one.  BY_PROGRAM: once the first cameras stood,
find.py looked for the edges of every board and the middle line of every tube within some pixels of the place where the fit foretold them.
What it found in the low pictures, and every corner that missed, was looked at in enlargements; what lay on another edge or on another dark
band was thrown out (43 of 153 tubes).  PLACED: put where the cameras see it after the fit, without moving it.

FRAME.  Metres; origin at the middle of the floor inside the bank, x to the east along the bank's sides, y to the north (away from the Starter
Plate), z up.  "North" is the far side for the high camera; the hall's bearings are not known.  z = 0 is the floor; the middle of a foot's
fitting stands 0.03 m above it.

SCALE.  One length is taken from outside the pictures: the floor inside the bank is 12.10 m wide from west to east, World Chase Tag's
"12.1 x 12.1 m".  It is the longest length there is, so an error in reading it counts least.  That the 12.1 m mean the floor and not the bank's
outer edge follows from what else then comes out: the Lazy Boy a sheet of 1.22 m, the two middle tables 1.07 m as in the kit of 2021; with
the outer edge they would be 1.15 and 1.01 m.  The other lengths that the kit's drawings give are not used and test it:

    the places of 24 boards in the drawing, all at once   the drawing is 0.5 % larger (+- 1.2 %)
    the front line's boards, 2.50, 1.59, 2.44 m long      2.35, 1.56, 2.34 m: 6, 2 and 4 % shorter
    the T's table, 1.28 x 0.70 m                          1.30 x 0.66 m
    the Ridge, 2.19 x 0.33 m                              2.17 x 0.33 m
    the highest frames, 1.85 m                            1.77 to 1.83 m at the front line and the Sisters; but 1.98 to 2.05 m at the three cages
    the scaffold tube, 48.3 mm                            50 mm (21 tubes seen near)
    two players upright                                   1.93 m with cap and shoes, 1.78 m with shoes

They scatter by 3 per cent, and so good is the scale.  Were the front line's drawing right, every length here would be 4 per cent larger.

WHAT CHECKS IT.  The two pictures that the fit never saw are foretold to 1.5 and 2.1 cm (median, each reading without itself).  The floor's other
side, free in the fit, comes out 12.04 m.  Every picture alone, with the plan held, asks for the heights to be multiplied by 0.999 +- 0.003:
nothing is stretched upwards, and the high camera and the low ones agree (0.998 and 1.000).  Parts built alike, read apart, come out alike: the
two outer front boards 1.09 and 1.08 m high, the towers 2.34 and 2.37 m long and 1.73 and 1.72 m high, the two middle tables 1.07 m wide and
0.67 and 0.68 m high, the cages' high posts 1.96 to 2.03 m.
"""

SIZE, CAMERAS, READINGS, START, ROLL = {}, {}, [], {}, {}
PIXEL, GRAIN = 1.0, 0.008                                    # a corner found by the program is good to a pixel; the things themselves to 8 mm

# The boards, first guesses: middle x, y, turn of the long side from east, long, wide (seen from above), heights of the top.
# zn, zs, ze, zw: the height at the north, south, east or west end of a board that slopes.
GUESS = {
    "fl_L": (-2.01, -3.69, 0.00, 2.35, 0.35, {"top": 1.09}),                              # the front line, west board
    "fl_C": (-0.03, -3.69, 0.00, 1.56, 0.36, {"top": 0.94}),                              # its lower middle board
    "fl_R": (1.95, -3.66, 0.01, 2.34, 0.33, {"top": 1.08}),                               # its east board
    "lt": (-1.98, -1.30, 0.00, 1.30, 0.66, {"top": 0.87}),                                # the T: the table behind the front line in the west
    "lt_plank": (-2.05, -2.57, 1.57, 1.89, 0.33, {"zn": 0.87, "zs": 1.09}),               # the T: the plank from the front line down to that table
    "lzb": (-3.72, -3.38, 1.58, 1.22, 1.22, {"top": 0.64}),                               # the platform beside the front line's west end (E-VADR's print, red)
    "ss_N": (-4.94, 0.81, -0.02, 2.33, 0.33, {"top": 0.99}),                              # the north one of the two long parallel boards in the west (the Sisters)
    "ss_S": (-4.91, -0.83, -0.03, 2.36, 0.32, {"top": 0.98}),                             # the south one
    "tc": (-3.79, 3.42, 1.57, 1.94, 1.26, {"top": 0.63}),                                 # the platform in the north-west cage (Gorilla's print)
    "tcc": (-2.12, 4.12, 0.01, 1.84, 0.34, {"ze": 1.74, "zw": 1.36}),                     # the board from that cage up to the west tower
    "mt_W": (-1.06, 4.90, 1.58, 2.34, 0.32, {"top": 1.73}),                               # the west tower
    "mt_E": (1.13, 4.87, 1.58, 2.36, 0.33, {"top": 1.72}),                                # the east tower
    "mt_lad": (0.05, 2.80, -0.01, 1.92, 0.39, {"zn": 1.28, "zs": 1.02}),                  # the sloping board on the towers' ladders
    "bay_beam": (2.18, 3.68, -0.01, 1.56, 0.34, {"top": 1.34}),                           # the board from the east tower to the north-east cage
    "ramp": (2.48, 5.61, -0.01, 2.30, 0.53, {"ze": 0.48, "zw": 1.71}),                    # the wide ramp from the east tower down to the east (E-VADR's print)
    "lbay": (3.71, 2.85, 1.55, 1.89, 1.25, {"top": 0.63}),                                # the platform in the north-east cage (Gorilla's print)
    "ltb": (-1.45, 1.24, 1.54, 1.07, 1.07, {"top": 0.67}),                                # the west one of the two square tables (Seine-Essonne's print)
    "tcn": (0.03, 0.95, -0.02, 1.90, 0.34, {"top": 0.65}),                                # the board between them
    "rtb": (1.49, 1.17, 1.55, 1.07, 1.05, {"top": 0.68}),                                 # the east one (Les Arenes' print)
    "plank": (2.03, -0.14, 1.67, 1.14, 0.25, {"zn": 1.03, "zs": 1.0}),                    # the plank from the east table towards the Sled
    "sl_w": (2.21, -1.17, 1.54, 0.71, 0.25, {"top": 1.14}),                               # the Sled's high narrow board
    "sl": (2.96, -1.20, -0.02, 1.30, 0.71, {"top": 0.5}),                                 # the Sled's low deck
    "rg": (3.73, -1.52, 1.55, 2.17, 0.33, {"top": 1.72}),                                 # the Ridge, a high board on four legs with rails
    "bn": (5.24, -0.90, -0.01, 2.41, 0.31, {"top": 1.3}),                                 # the Bench, the board from the Ridge out over the border
    "rt": (3.58, -3.04, -0.01, 1.30, 0.65, {"top": 0.87}),                                # the table at the front line's east end (E-VADR's print, blue)
    "floor": (0.00, 0.00, 0.00, 12.10, 12.04, {}),                                        # the floor inside the bank: the border's foot on its four sides
    "bank": (0.00, 0.00, 0.00, 12.90, 12.85, {"top": 0.42}),                              # the bank's upper edge, all round (placed)
    "plate": (0.00, -6.90, 0.00, 1.07, 1.02, {"top": 0.45}),                              # the Starter Plate, outside the bank (placed)
}
NORTHWARD = {"lt_plank", "lzb", "tc", "mt_W", "mt_E", "lbay", "ltb", "rtb", "plank", "sl_w", "rg"}      # boards whose long side runs from south to north
BOARDS = {b: tuple(f"{b}.{n}" for n in ("x", "y", "turn", "long", "wide")) for b in GUESS}
for b, (*plan, tops) in GUESS.items():
    START.update({f"{b}.{n}": v for n, v in zip(("x", "y", "turn", "long", "wide"), plan)})
    START.update({f"{b}.{n}": v for n, v in tops.items()})

# What is held: the frame (the floor's middle and direction), the one length, the height of a foot's middle above the floor, and where some tubes end along themselves (below).
FIXED = {"floor.x": 0.0, "floor.y": 0.0, "floor.turn": 0.0, "floor.long": 12.10, "foot.z": 0.03, "low.z": 0.05}

# The tubes: two ends of three names each; a rail shares x and y with the posts that carry it.  "low.z" is a place just above the floor.
TUBES = {
    "tcg_nw": ("tcg_nw.x", "tcg_nw.y", "low.z", "tcg_nw.x", "tcg_nw.y", "tcg_nw.top"),
    "tcg_sw": ("tcg_sw.x", "tcg_sw.y", "low.z", "tcg_sw.x", "tcg_sw.y", "tcg_sw.top"),
    "tcg_se": ("tcg_se.x", "tcg_se.y", "low.z", "tcg_se.x", "tcg_se.y", "tcg_se.top"),
    "tcg_ne": ("tcg_ne.x", "tcg_ne.y", "low.z", "tcg_ne.x", "tcg_ne.y", "tcg_ne.top"),
    "tcg_top_s": ("tcg_sw.x", "tcg_es.y", "tcg_sw.top", "tcg_se.x", "tcg_es2.y", "tcg_se.top"),
    "tcg_mid_n": ("tcg_nw.x", "tcg_nw.y", "tcg_mid_n.a", "tcg_ne.x", "tcg_ne.y", "tcg_mid_n.b"),
    "tcg_mid_s": ("tcg_sw.x", "tcg_sw.y", "tcg_mid_s.a", "tcg_se.x", "tcg_se.y", "tcg_mid_s.b"),
    "lbg_se": ("lbg_se.x", "lbg_se.y", "low.z", "lbg_se.x", "lbg_se.y", "lbg_se.top"),
    "lbg_ne": ("lbg_ne.x", "lbg_ne.y", "low.z", "lbg_ne.x", "lbg_ne.y", "lbg_ne.top"),
    "lbg_sw": ("lbg_sw.x", "lbg_sw.y", "low.z", "lbg_sw.x", "lbg_sw.y", "lbg_sw.top"),
    "lbg_mid_e": ("lbg_se.x", "lbg_se.y", "lbg_mid_e.a", "lbg_ne.x", "lbg_ne.y", "lbg_mid_e.b"),
    "lbg_low_e": ("lbg_se.x", "lbg_se.y", "lbg_low_e.a", "lbg_ne.x", "lbg_ne.y", "lbg_low_e.b"),
    "lzg_nw": ("lzg_nw.x", "lzg_nw.y", "low.z", "lzg_nw.x", "lzg_nw.y", "lzg_nw.top"),
    "lzg_sw": ("lzg_sw.x", "lzg_sw.y", "low.z", "lzg_sw.x", "lzg_sw.y", "lzg_sw.top"),
    "lzg_ne": ("lzg_ne.x", "lzg_ne.y", "low.z", "lzg_ne.x", "lzg_ne.y", "lzg_ne.top"),
    "lzg_top_w": ("lzg_nw.x", "lzg_nw.y", "lzg_nw.top", "lzg_sw.x", "lzg_sw.y", "lzg_sw.top"),
    "lzg_r2": ("lzg_nw.x", "lzg_nw.y", "lzg_r2.a", "lzg_sw.x", "lzg_sw.y", "lzg_r2.b"),
    "lzg_r3": ("lzg_nw.x", "lzg_nw.y", "lzg_r3.a", "lzg_sw.x", "lzg_sw.y", "lzg_r3.b"),
    "lzg_n": ("lzg_nw.x", "lzg_nw.y", "lzg_n.a", "lzg_ne.x", "lzg_ne.y", "lzg_ne.top"),
    "lz_pl": ("lz_pl.x1", "lz_pl.y1", "lz_pl.z1", "lz_pl.x2", "lz_pl.y2", "lz_pl.z2"),
    "ssg_s": ("ssg_s.x", "ssg_s.y", "low.z", "ssg_s.x", "ssg_s.y", "ssg_s.top"),
    "ssg_n": ("ssg_n.x", "ssg_n.y", "low.z", "ssg_n.x", "ssg_n.y", "ssg_n.top"),
    "ssg_top": ("ssg_s.x", "ssg_s.y", "ssg_s.top", "ssg_n.x", "ssg_n.y", "ssg_n.top"),
    "ssg_r2": ("ssg_s.x", "ssg_s.y", "ssg_r2.a", "ssg_n.x", "ssg_n.y", "ssg_r2.b"),
    "ssg_r3": ("ssg_s.x", "ssg_s.y", "ssg_r3.a", "ssg_n.x", "ssg_n.y", "ssg_r3.b"),
    "ss_lt": ("ss_lt.x1", "ss_lt.y1", "ss_lt.z1", "ss_lt.x2", "ss_lt.y2", "ss_lt.z2"),
    "flw_s": ("flw_s.x", "flw_s.y", "low.z", "flw_s.x", "flw_s.y", "flw_s.top"),
    "fle_n": ("fle_n.x", "fle_n.y", "low.z", "fle_n.x", "fle_n.y", "fle_n.top"),
    "fle_s": ("fle_s.x", "fle_s.y", "low.z", "fle_s.x", "fle_s.y", "fle_s.top"),
    "fle_top": ("fle_s.x", "fle_s.y", "fle_s.top", "fle_n.x", "fle_n.y", "fle_n.top"),
    "br_w": ("br_w.x1", "br_w.y1", "br_w.z1", "br_w.x2", "br_w.y2", "br_w.z2"),
    "br_e": ("br_e.x1", "br_e.y1", "br_e.z1", "br_e.x2", "br_e.y2", "br_e.z2"),
    "tc_ltb": ("tc_ltb.x1", "tc_ltb.y1", "tc_ltb.z1", "tc_ltb.x2", "tc_ltb.y2", "tc_ltb.z2"),
    "lb_rtb": ("lb_rtb.x1", "lb_rtb.y1", "lb_rtb.z1", "lb_rtb.x2", "lb_rtb.y2", "lb_rtb.z2"),
    "lad_w": ("lad_w.x1", "lad_w.y1", "lad.z1", "lad_w.x2", "lad_w.y2", "lad.z2"),
    "lad_e": ("lad_e.x1", "lad_e.y1", "lad.z1", "lad_e.x2", "lad_e.y2", "lad.z2"),
    "mt_bar": ("mt_bar.x1", "mt_bar.y1", "mt_bar.z1", "mt_bar.x2", "mt_bar.y2", "mt_bar.z2"),
    "tcg_bar1": ("tcg_bar1.x1", "tcg_bar1.y1", "tcg_bar1.z1", "tcg_bar1.x2", "tcg_bar1.y2", "tcg_bar1.z2"),
    "tcg_bar2": ("tcg_bar2.x1", "tcg_bar2.y1", "tcg_bar2.z1", "tcg_bar2.x2", "tcg_bar2.y2", "tcg_bar2.z2"),
    "tcg_brace": ("tcg_nw.x", "tcg_nw.y", "tcg_brace.z1", "tcg_nw.x", "tcg_brace.y2", "tcg_nw.top"),
    "lbg_s": ("lbg_sw.x", "lbg_sw.y", "lbg_sw.top", "lbg_se.x", "lbg_se.y", "lbg_s.b"),
    "lbg_w": ("lbg_sw.x", "lbg_sw.y", "lbg_sw.top", "lbg_w.x2", "lbg_w.y2", "lbg_w.z2"),
    "lbg_st": ("lbg_st.x", "lbg_st.y", "lbay.top", "lbg_st.x", "lbg_st.y", "lbg_st.top"),
    "lbg_n": ("lbg_ne.x", "lbg_ne.y", "lbg_n.a", "lbg_st.x", "lbg_st.y", "lbg_st.top"),
    "lbg_up": ("lbg_se.x", "lbg_up.y", "lbg_mid_e.a", "lbg_se.x", "lbg_up.y", "lbg_se.top"),
    "lb_strut": ("lb_strut.x1", "lb_strut.y1", "lb_strut.z1", "lb_strut.x2", "lb_strut.y2", "lb_strut.z2"),
    "lzg_up": ("lzg_nw.x", "lzg_up.y", "lzg_r3.a", "lzg_nw.x", "lzg_up.y", "lzg_r2.a"),
    "mtw_c": ("mtw_c.x1", "mtw_c.y1", "mtw_c.z1", "mtw_c.x2", "mtw_c.y2", "mtw_c.z2"),
    "mte_c": ("mte_c.x1", "mte_c.y1", "mte_c.z1", "mte_c.x2", "mte_c.y2", "mte_c.z2"),
    "mte_r1": ("mte_r1.x1", "mte_r1.y1", "mte_r1.z1", "mte_r1.x2", "mte_r1.y2", "mte_r1.z2"),
    "mte_r2": ("mte_r2.x1", "mte_r2.y1", "mte_r2.z1", "mte_r2.x2", "mte_r2.y2", "mte_r2.z2"),
    "rtm": ("rtm.x", "rtm.y", "low.z", "rtm.x", "rtm.y", "rtm.top"),
    "rt_rail": ("rt_rail.x1", "rt_rail.y", "rt_rail.z", "rt_rail.x2", "rt_rail.y", "rt_rail.z"),
    "rt_rail_e": ("rt_rail.x2", "rt_rail.y", "0", "rt_rail.x2", "rt_rail.y", "rt_rail.z"),
    "rt_rail_w": ("rt_rail.x1", "rt_rail.y", "0", "rt_rail.x1", "rt_rail.y", "rt_rail.z"),
    "slm": ("slm.x", "slm.y", "slm.low", "slm.x", "slm.y", "slm.top"),
    "rgw1": ("rgw1.x1", "rgw1.y1", "rgw1.z1", "rgw1.x2", "rgw1.y2", "rgw1.z2"),
    "rgw2": ("rgw2.x1", "rgw2.y1", "rgw2.z1", "rgw2.x2", "rgw2.y2", "rgw2.z2"),
    "rgw3": ("rgw3.x1", "rgw3.y1", "rgw3.z1", "rgw3.x2", "rgw3.y2", "rgw3.z2"),
    "rge": ("rge.x1", "rge.y1", "rge.z1", "rge.x2", "rge.y2", "rge.z2"),
    "bnw_n": ("bnw.x", "bnw_n.y", "low.z", "bnw.x", "bnw_n.y", "bnleg.z"),
    "bnw_s": ("bnw.x", "bnw_s.y", "low.z", "bnw.x", "bnw_s.y", "bnleg.z"),
    "bne_n": ("bne.x", "bne_n.y", "low.z", "bne.x", "bne_n.y", "bnleg.z"),
    "bne_s": ("bne.x", "bne_s.y", "low.z", "bne.x", "bne_s.y", "bnleg.z"),
    "bne_c": ("bne.x", "bne_s.y", "bne_c.a", "bne.x", "bne_n.y", "bne_c.b"),
    "sl_foot": ("sl_foot.x1", "sl_foot.y1", "sl_foot.z1", "sl_foot.x2", "sl_foot.y2", "sl_foot.z2"),
    "bay_leg": ("bay_leg.x", "bay_leg.y", "foot.z", "bay_leg.x", "bay_leg.y", "bay_leg.z2"),      # these two are placed
    "ramp_leg": ("rl.x1", "rl.y", "rl.z1", "rl.x2", "rl.y", "foot.z"),
}
START.update({
    "bne.x": 6.04, "bne_c.a": 0.71, "bne_c.b": 0.71, "bne_n.y": -0.74, "bne_s.y": -1.03, "bnw.x": 4.14, "bnw_n.y": -0.57, "bnw_s.y": -0.88, "br_e.x1": 2.95,
    "br_e.x2": 2.98, "br_e.z1": 0.99, "br_e.z2": 0.05, "br_w.x1": -3.04, "br_w.x2": -2.99, "br_w.z1": 0.98, "br_w.z2": 0.05, "fle_n.top": 1.75, "fle_n.x": 3.14,
    "fle_n.y": -3.48, "fle_s.top": 1.78, "fle_s.x": 3.11, "fle_s.y": -3.80, "flw_n.top": 1.81, "flw_n.x": -3.15, "flw_n.y": -3.55, "flw_s.top": 1.81, "flw_s.x": -3.17,
    "flw_s.y": -3.83, "lad.z1": 1.61, "lad.z2": 0.50, "lad_e.x2": 0.97, "lad_w.x2": -0.91, "lb_rtb.y1": 1.94, "lb_rtb.y2": 1.67, "lb_rtb.z1": 0.85, "lb_rtb.z2": 0.09,
    "lb_strut.y1": 1.83, "lb_strut.y2": 1.94, "lb_strut.z1": 0.55, "lb_strut.z2": 0.15, "lbg_low_e.a": 0.98, "lbg_low_e.b": 0.99, "lbg_mid_e.a": 1.42, "lbg_mid_e.b": 1.44, "lbg_n.a": 1.55,
    "lbg_ne.top": 1.97, "lbg_ne.x": 4.49, "lbg_ne.y": 3.76, "lbg_s.b": 1.30, "lbg_se.top": 1.96, "lbg_se.x": 4.46, "lbg_se.y": 1.93, "lbg_st.top": 0.94, "lbg_st.x": 3.63,
    "lbg_sw.top": 1.29, "lbg_sw.x": 2.94, "lbg_sw.y": 1.94, "lbg_up.y": 3.13, "lbg_w.x2": 2.97, "lbg_w.z2": 1.30, "lz_pl.y1": -2.68, "lz_pl.y2": -3.08, "lz_pl.z1": 0.15,
    "lz_pl.z2": 0.99, "lzg_n.a": 1.17, "lzg_ne.top": 1.18, "lzg_ne.x": -3.13, "lzg_ne.y": -2.66, "lzg_nw.top": 2.02, "lzg_nw.x": -4.31, "lzg_nw.y": -2.67, "lzg_r2.a": 1.52,
    "lzg_r2.b": 1.54, "lzg_r3.a": 1.05, "lzg_r3.b": 1.08, "lzg_sw.top": 2.02, "lzg_sw.x": -4.29, "lzg_sw.y": -4.10, "lzg_up.y": -3.37, "mt_bar.z1": 1.01, "mt_bar.z2": 1.00,
    "mte_c.z1": 0.99, "mte_c.z2": 1.00, "mte_r1.z1": 1.00, "mte_r1.z2": 1.06, "mte_r2.z1": 0.78, "mte_r2.z2": 0.79, "mtw_c.z1": 0.82, "mtw_c.z2": 0.82, "rge.z1": 1.12,
    "rge.z2": 1.11, "rgw1.z1": 1.32, "rgw1.z2": 1.32, "rgw2.z1": 0.92, "rgw2.z2": 0.92, "rgw3.z1": 0.46, "rgw3.z2": 0.45, "rt_rail.x1": 0.97, "rt_rail.x2": 1.98,
    "rt_rail.y": 0.50, "rt_rail.z": 1.22, "rtm.top": 1.88, "rtm.x": 0.93, "rtm.y": 0.37, "sl_foot.y2": -1.56, "sl_foot.z1": 0.01, "sl_foot.z2": 0.03, "slm.top": 1.85,
    "slm.x": 2.07, "slm.y": -1.65, "ss_lt.y1": -0.99, "ss_lt.y2": -0.99, "ss_lt.z1": 0.69, "ss_lt.z2": 0.68, "ssg_n.top": 1.78, "ssg_n.x": -3.60, "ssg_n.y": 0.62,
    "ssg_r2.a": 1.17, "ssg_r2.b": 1.17, "ssg_r3.a": 0.65, "ssg_r3.b": 0.65, "ssg_s.top": 1.79, "ssg_s.x": -3.59, "ssg_s.y": -0.71, "tc_ltb.y1": 2.47, "tc_ltb.y2": 1.77,
    "tc_ltb.z1": 1.22, "tc_ltb.z2": 0.50, "tcg_bar1.x1": -4.14, "tcg_bar1.x2": -4.13, "tcg_bar1.z1": 1.84, "tcg_bar1.z2": 1.05, "tcg_bar2.x1": -3.68, "tcg_bar2.x2": -3.68, "tcg_bar2.z1": 1.64,
    "tcg_bar2.z2": 1.08, "tcg_brace.y2": 3.45, "tcg_brace.z1": 1.10, "tcg_en.y": 4.53, "tcg_en2.y": 4.50, "tcg_es.y": 2.32, "tcg_es2.y": 2.33, "tcg_mid_n.a": 1.08, "tcg_mid_n.b": 1.05,
    "tcg_mid_s.a": 1.06, "tcg_mid_s.b": 1.06, "tcg_ne.top": 1.31, "tcg_ne.x": -3.03, "tcg_ne.y": 4.37, "tcg_nw.top": 2.03, "tcg_nw.x": -4.56, "tcg_nw.y": 4.36, "tcg_se.top": 1.29,
    "tcg_se.x": -3.03, "tcg_se.y": 2.47, "tcg_sw.top": 2.01, "tcg_sw.x": -4.57, "tcg_sw.y": 2.48,
})
# No line says where a tube ends along itself: these ends are held at the leg or the post they reach (from the fit before this one).
FIXED.update({
    "bnleg.z": 1.230, "br_e.y1": -3.792, "br_e.y2": -6.020, "br_w.y1": -3.825, "br_w.y2": -6.020, "lad_e.x1": 0.989, "lad_e.y1": 3.714, "lad_e.y2": 1.693,
    "lad_w.x1": -0.909, "lad_w.y1": 3.765, "lad_w.y2": 1.736, "lb_rtb.x1": 2.944, "lb_rtb.x2": 2.000, "lb_strut.x1": 2.550, "lb_strut.x2": 2.944, "lbg_st.y": 3.780,
    "lbg_w.y2": 3.533, "lz_pl.x1": -3.123, "lz_pl.x2": -2.212, "mt_bar.x1": -1.218, "mt_bar.x2": 1.259, "mt_bar.y1": 6.056, "mt_bar.y2": 6.035, "mte_c.x1": 1.004,
    "mte_c.x2": 1.282, "mte_c.y1": 3.707, "mte_c.y2": 3.712, "mte_r1.x1": 1.281, "mte_r1.x2": 1.258, "mte_r1.y1": 3.716, "mte_r1.y2": 6.035, "mte_r2.x1": 1.292,
    "mte_r2.x2": 1.270, "mte_r2.y1": 3.717, "mte_r2.y2": 6.035, "mtw_c.x1": -1.188, "mtw_c.x2": -0.914, "mtw_c.y1": 3.761, "mtw_c.y2": 3.765, "rge.x1": 3.904,
    "rge.x2": 3.864, "rge.y1": -0.461, "rge.y2": -2.584, "rgw1.x1": 3.607, "rgw1.x2": 3.564, "rgw1.y1": -0.456, "rgw1.y2": -2.578, "rgw2.x1": 3.610,
    "rgw2.x2": 3.558, "rgw2.y1": -0.456, "rgw2.y2": -2.578, "rgw3.x1": 3.611, "rgw3.x2": 3.560, "rgw3.y1": -0.456, "rgw3.y2": -2.578, "sl_foot.x1": 2.301,
    "sl_foot.x2": 3.580, "sl_foot.y1": -1.508, "slm.low": 0.500, "ss_lt.x1": -3.759, "ss_lt.x2": -2.610, "tc_ltb.x1": -3.030, "tc_ltb.x2": -1.948, "tcg_bar1.y1": 4.538,
    "tcg_bar1.y2": 4.366, "tcg_bar2.y1": 4.538, "tcg_bar2.y2": 4.366,
})
# Names of the parts that are placed after the fit (PLACED, below).  hang.low: the lower end of all posts that hang on a platform; mark_w, mark_e: the ends of the red bar printed on the plate.
START.update({"flwl_s.x": -3.00, "flwl_s.y": -3.84, "flwl_n.x": -2.98, "flwl_n.y": -3.56, "flel_s.x": 2.97, "flel_s.y": -3.78, "flel_n.x": 2.96, "flel_n.y": -3.51, "flw.low": 0.65, "fle.low": 0.69, "hang.low": 0.13, "ssg.low": 0.10,
              "ssg.hold": 0.75, "slm.end": 0.59, "rtm.end": 0.30, "sll.x": 3.25, "sll_s.y": -1.52, "sll_n.y": -0.86, "rl.x1": 2.70, "rl.x2": 2.96, "rl.y": 5.42, "rb.x1": 2.80, "rb.z1": 0.47, "rb.x2": 3.18, "rb.z2": 0.55, "rgc_n.z": 0.76, "rgc_s.z": 0.81,
              "bay_leg.x": 3.03, "bay_leg.y": 3.92, "mark_w.x": -0.35, "mark_w.y": -6.90, "mark_e.x": 0.30, "mark_e.y": -6.90})
FIXED.update({"bay_leg.z2": 1.28, "rl.z1": 0.82, "bank.x": 0.0, "bank.y": 0.0, "bank.turn": 0.0})      # where these two end, under their boards; the bank lies evenly round the floor

# The pictures: place of the camera, yaw, pitch down, roll (radians), focal length in pixels, bend of the lens; first guesses.
PICTURES = {
    "s008.78": (-0.28, 6.41, 1.63, 3.137, 0.240, -0.003, 1327, -0.03),
    "s018.36": (-2.16, -7.67, 7.61, -0.268, 0.868, 0.034, 2050, 0.15),
    "s046.36": (-0.09, -9.00, 2.73, -0.110, 0.200, 0.001, 1520, 0.07),
    "s050.08": (-7.55, 2.92, 1.75, 2.259, 0.061, -0.005, 1332, -0.05),
    "s073.40": (-1.58, -8.08, 6.97, 0.087, 0.888, 0.021, 900, -0.09),
    "s098.86": (7.41, 0.02, 1.61, 4.463, 0.220, 0.019, 964, -0.03),
    "s128.52": (-7.09, 6.31, 1.50, 2.133, 0.080, -0.010, 1346, -0.05),
    "s205.66": (7.49, -0.76, 1.56, 4.659, 0.165, 0.019, 943, -0.03),
    "s206.72": (-1.53, -8.12, 6.96, 0.555, 0.892, 0.022, 937, -0.04),
    "s241.00": (-0.17, -9.47, 2.53, -0.125, 0.304, 0.005, 884, -0.07),
    "s248.26": (7.20, 2.55, 1.63, 5.120, 0.146, 0.012, 934, -0.04),
    "s285.44": (7.27, 2.57, 1.39, 4.784, 0.249, 0.023, 1037, -0.04),
    "s289.54": (-2.11, -7.65, 7.67, 0.276, 0.927, 0.023, 910, -0.09),
    "s290.48": (-2.08, -7.64, 7.66, 0.210, 0.896, 0.019, 908, -0.10),
    "s331.60": (-1.56, -6.35, 6.74, 0.022, 0.764, 0.024, 1021, -0.03),
    "s332.00": (-1.51, -6.59, 6.79, 0.088, 0.725, 0.021, 1115, -0.02),
    "s427.32": (-2.02, -7.85, 7.69, 0.627, 0.718, 0.027, 2195, 0.16),
    "s437.98": (6.90, -1.24, 1.64, 4.089, 0.272, 0.024, 945, -0.03),
    "s469.64": (-7.62, 5.72, 1.47, 2.452, 0.020, -0.000, 1318, -0.06),
    "s472.34": (-1.98, -7.73, 7.43, -0.091, 0.976, 0.025, 1038, -0.02),
    "s485.78": (-7.04, -2.93, 1.50, 1.825, 0.002, -0.003, 1314, -0.02),
    "s510.62": (-2.07, -7.56, 7.75, 0.166, 0.525, 0.013, 2121, 0.21),
    "s246.54": (-1.82, -7.59, 7.45, 0.497, 0.625, 0.027, 1363, 0.03),
    "s508.56": (7.22, 1.59, 1.54, 5.018, 0.268, 0.015, 940, -0.02),
}
# The high camera zooms, and each zoom bends the picture its own way; the floor cameras hardly do: those at the same zoom (within 7 per cent) share a bend.
LENS = {"s205.66": "lens_e", "s098.86": "lens_e", "s437.98": "lens_e", "s248.26": "lens_ne", "s508.56": "lens_ne", "s128.52": "lens_w", "s469.64": "lens_w", "s050.08": "lens_w", "s485.78": "lens_w", "s008.78": "lens_w"}
for s, guess in PICTURES.items():
    names = ("x", "y", "z", "yaw", "pitch", "roll", "focal")
    SIZE[s] = (1920, 1080)
    bend = f"{LENS[s]}.bend" if s in LENS else f"cam_{s}.bend"
    CAMERAS[s] = (*(f"cam_{s}.{n}" for n in names), bend)
    START.update({f"cam_{s}.{n}": v for n, v in zip(names, guess)})
    START.setdefault(bend, guess[7])
    ROLL[f"cam_{s}.roll"] = 0.2


def place(board, corner):
    """(a, b) on a board for a corner named by the compass, "sw"; for one letter, "s", a point somewhere on that edge."""
    ew = {"w": -1, "e": 1}.get(next((c for c in corner if c in "we"), ""), "?")
    ns = {"s": -1, "n": 1}.get(next((c for c in corner if c in "sn"), ""), "?")
    return (ns, ew if ew == "?" else -ew) if board in NORTHWARD else (ew, ns)


def height(board, corner):
    """The name of the top's height at a corner; on an edge of a board that slopes, the two names between which it runs."""
    tops = GUESS[board][5]
    if not tops:
        return "0"                                           # the floor
    if "top" in tops:
        return f"{board}.top"
    name = next((f"{board}.z{c}" for c in corner if f"z{c}" in tops), None)
    first, last = ("zs", "zn") if "zn" in tops else ("zw", "ze")
    return name or f"{board}.{first}{'~' if (board in NORTHWARD) == ('zn' in tops) else '~~'}{board}.{last}"


def read(picture, text):
    """The readings in a text: "corners: BOARD.CORNER u v; ..." or "corners: BOARD CORNER u v CORNER u v; ...", and so on."""
    out = []
    for line in text.split("\n"):
        kind, _, rest = line.strip().partition(": ")
        for item in filter(None, (i.split() for i in rest.split("; "))):
            name, values = item[0], item[1:]
            if kind == "corners" and "." not in name:
                out += [(picture, name, *place(name, c), height(name, c), float(u), float(v)) for c, u, v in zip(values[::3], values[1::3], values[2::3])]
                continue
            level = values.pop(0) if kind == "legs" else "foot.z"      # legs: a height on the leg under a corner
            for u, v in zip(map(float, values[::2]), map(float, values[1::2])):
                if kind in ("corners", "edges"):
                    board, corner = name.split(".")
                    out.append((picture, board, *place(board, corner), height(board, corner), u, v))
                elif kind in ("feet", "legs"):               # the middle of the leg where it stands: 2.4 cm inside the board's corner
                    board, corner = name.split(".")
                    long, wide = GUESS[board][3:5]
                    a, b = place(board, corner)
                    out.append((picture, board, a * (1 - 0.048 / long), b * (1 - 0.048 / wide), level, u, v))
                elif "," in name:
                    out.append((picture, *name.split(","), u, v))
                else:
                    out.append((picture, name, "?", u, v))
    return out



# READ BY EYE: every one in an enlargement of the frame.  corners and feet: board.corner; points: joints of the tubes; edges: a place on an edge whose corner is hidden.
BY_EYE = {
    "s008.78": """
        corners: mt_W.se 1276.5 164; rtb.nw 623.5 488.5
        feet: mt_E.se 274 942; mt_E.sw 405.5 940; rtb.nw 625.5 655; rtb.sw 688 583
        edges: tcn.n 1010 463.5; tcn.n 1090 463.5; tcn.s 1010 452; tcn.s 1090 452
        joints: rt_rail 506.2 312.8; rt_rail 639.5 313.4; rtm 692.1 240
        joints: rtm 692.1 265; slm.x,slm.y,slm.top 567.3 179.7
        """,
    "s018.36": """
        edges: fl_L.w 972.5 800; fl_L.w 966.5 822
        """,
    "s046.36": """
        corners: mt_lad.nw 1023.2 420; mt_lad.ne 1270.7 423; mt_lad.se 1272 461.4; mt_lad.sw 1020 457.7; bay_beam.nw 1311.4 401.5; bay_beam.sw 1312.6 408.9
        corners: bay_beam.se 1518 410; bay_beam.ne 1509.5 402.6; tcc.nw 790.2 390.5; tcc.sw 787.8 393.5; tcc.ne 999.4 347.4; plank.nw 1447.5 517.6
        corners: plank.sw 1511.4 559.7; sl_w.nw 1544.1 537.1; sl_w.se 1636.4 568.2; sl_w.sw 1578.9 565.5; sl.ne 1856.5 669.9; fl_L.ne 920.3 672.7
        corners: fl_L.se 912 703.8; fl_R.nw 1363.9 688.5; fl_R.sw 1375.5 719.1; fl_C.nw 930.1 711.8; fl_C.sw 916.7 742.9; fl_C.ne 1351 726.8
        corners: fl_C.se 1364.4 759.7; lt.nw 664.6 572.3; lt.ne 895.2 578.3; lt.se 876.5 608.3; lt.sw 626.8 603.2; lt_plank.nw 706.2 603.2
        corners: lt_plank.ne 769.5 606.8
        feet: fl_L.se 902.5 974.3; fl_R.sw 1368.4 1000.7; ltb.sw 840.8 640.8; ltb.se 992.3 647.5; rtb.sw 1288.5 658; rtb.se 1450.2 664.9
        feet: lt.se 874.8 764.5
        edges: sl.n 1592 659.6; lt_plank.w 573 661.2; lt_plank.w 640 632; lt_plank.e 662.5 664.5
        joints: rt_rail 1319.5 482; rt_rail 1386 482.3; rt_rail 1452.8 482.7
        joints: rtm.x,rtm.y,rtm.top 1300.3 374.6; slm.x,slm.y,slm.top 1601.5 424.5
        """,
    "s050.08": """
        corners: ltb.nw 276.7 737.9; ltb.ne 231.3 697.9; ltb.sw 542 709.5; ss_N.sw 1382 840.5; ss_S.nw 1658.6 748.8; ss_S.sw 1705.5 731
        corners: lt.nw 940.8 646.4; rt.nw 701.4 559.4; ss_N.nw 1282.4 870.2; ss_N.ne 688.1 700.1; ss_N.se 775.2 690.4; ss_S.ne 1055.2 656.6
        feet: ltb.nw 284.7 901; ltb.ne 237.7 840.8; ltb.sw 538.7 856.3; ss_S.ne 1063 887.3; ss_S.se 1115.2 875.4; lzb.nw 1462 818.6
        feet: lzb.ne 1261.5 775; rt.nw 703.2 652; ss_N.ne 695 994.3; ss_N.se 779.2 978
        joints: rt_rail 347 539.3; rt_rail 365.1 543.2; rt_rail 382 546.6
        joints: ssg_n.x,ssg_n.y,ssg_n.top 743.8 441.5; ssg_s.x,ssg_s.y,ssg_s.top 1027.8 443.2; ssg_n.x,ssg_n.y,ssg_r2.b 747.5 625
        joints: flw_n.x,flw_n.y,flw_n.top 1350.8 446.5; flw_s.x,flw_s.y,flw_s.top 1378.5 446.5; rtm.x,rtm.y,rtm.top 408.1 438.8
        joints: slm.x,slm.y,slm.top 628.9 445.7
        """,
    "s073.40": """
        corners: mt_lad.ne 1092.9 148; mt_lad.se 1094.8 181.1; mt_lad.sw 946.7 183.7
        feet: fl_L.se 992.6 655.2; fl_R.sw 1177.1 644.3; lt.se 928.1 475.5; lt.sw 807.5 482.2; ltb.se 952 336.5; ltb.sw 867.5 337.6
        feet: tc.se 778 261; tc.sw 688 264.6; lbay.se 1330.5 270.3; lbay.sw 1247.5 270.3; rt.se 1495 582.2; sl_w.nw 1232.5 416
        feet: sl_w.sw 1245 461.6; mt_W.se 940.2 205.6; mt_W.sw 921.2 206.2; mt_E.se 1093.6 206; mt_E.sw 1073.5 206.5; ss_S.se 705 445
        edges: fl_L.w 714.6 574.6; fl_L.w 713.5 588.5; mt_lad.n 954.6 149; ramp.n 1080.4 23.2; ramp.n 1208.6 103.2; ramp.s 1088.3 42.7
        joints: rtm.x,rtm.y,rtm.top 1132.1 212.8; slm.x,slm.y,slm.top 1293.6 332.8
        """,
    "s098.86": """
        corners: rg.se 555.9 293.2; rg.ne 1085.7 296.9; rtb.ne 1532 522.5; rtb.se 1318 511.5
        feet: rg.ne 1054 739.5; rtb.ne 1514 642.4; lbay.sw 1656.8 730
        joints: slm.x,slm.y,slm.top 912.1 281.7
        """,
    "s128.52": """
        corners: tc.ne 823.8 697.2; tc.nw 1050.4 779; tc.sw 1521.8 693; ltb.sw 1329.5 580.5; ss_N.ne 1603 547.5; lt.ne 1429.5 523
        feet: tc.ne 829.8 879.5; tc.nw 1046.4 1008.3; tc.sw 1513 871; ss_N.ne 1600 764; ss_N.se 1644 756
        joints: rt_rail 979 467; rt_rail 1008.4 468.4; rt_rail 1036.5 469.8
        joints: tcg_nw.x,tcg_nw.y,tcg_nw.top 1090.2 202.2; tcg_sw.x,tcg_sw.y,tcg_sw.top 1571.5 259.5; tcg_nw.x,tcg_nw.y,tcg_mid_n.a 1088.2 607.8
        joints: tcg_sw.x,tcg_sw.y,tcg_mid_s.a 1563.8 562.5; tcg_nw.x,tcg_en.y,tcg_nw.top 1030 195; tcg_sw.x,tcg_es.y,tcg_sw.top 1602 263
        joints: tcg_ne.x,tcg_en2.y,tcg_ne.top 768 492; tcg_se.x,tcg_es2.y,tcg_se.top 1250 480; tcg_se.x,tcg_se.y,tcg_se.top 1229 477
        joints: rtm.x,rtm.y,rtm.top 1060.9 378.6; slm.x,slm.y,slm.top 1168.9 390.5
        """,
    "s205.66": """
        corners: rt.se 308.5 559.5; rt.ne 472.8 568.5; bn.se 746.8 611.8; bn.ne 1012.5 615.5; bn.nw 1019.2 456.8; bn.sw 935.8 456.8
        corners: rg.se 534.5 333.2; rg.ne 1100.8 341.2; lbay.sw 1582.5 599.5; lbay.se 1789.5 683.5
        feet: rt.se 336.2 769.5; rt.ne 483.8 777.2; rt.nw 615.2 680.8; rg.ne 1077.8 773.5; lbay.sw 1572.8 719.2; lbay.se 1769.2 838.5
        joints: slm.x,slm.y,slm.top 857.5 327.9
        """,
    "s206.72": """
        feet: fl_L.se 752.8 684.1; fl_R.sw 927.6 601; lt.se 615 528.3; lt.sw 486.1 581.7; ltb.se 587.4 375; ltb.sw 494.8 405
        feet: lbay.se 943.3 191; lbay.sw 863 213.5; rt.se 1187.2 435; sl_w.nw 896.5 361.3; sl_w.sw 925 398.7; mt_W.se 521.7 239.1
        feet: mt_W.sw 501.5 245.2; mt_E.se 686.1 194.3; mt_E.sw 666.3 199.1; ss_S.se 346.7 584.8
        edges: fl_L.w 411.9 722.8; fl_L.w 415.8 735
        joints: slm.x,slm.y,slm.top 927.2 263.3
        """,
    "s241.00": """
        corners: fl_C.nw 973.8 498.8; fl_C.ne 1205 507.5; fl_C.se 1212.2 523.2; fl_C.sw 965.7 513.5; mt_W.nw 1010.2 312.5; mt_W.ne 1030.8 312.5
        corners: mt_W.se 1026.3 321.5; mt_E.nw 1143.3 315.5; mt_E.ne 1161.2 315.5; mt_E.se 1179 325.3; mt_E.sw 1153 325.2; ltb.sw 912.8 429.2
        corners: ltb.se 1005 430.8; rg.nw 1461.2 360.5; rg.ne 1495.2 361.5; rg.se 1615.8 392.3
        feet: fl_L.se 959.8 638.5
        joints: lzg_ne.x,lzg_ne.y,lzg_ne.top 709.5 435; slm.x,slm.y,slm.top 1337.5 354
        """,
    "s248.26": """
        corners: lbay.ne 953.8 696.8; rtb.se 119.8 610.5; ramp.sw 999.2 391.5; ramp.nw 1065.8 391.2
        feet: lbay.ne 950.2 854.5; rtb.se 137.8 741.8; tc.se 556.8 554.8; tc.ne 738 546.5
        edges: lbay.n 902.5 652.2; lbay.n 944.2 683.8
        joints: lbg_up 775 305; lbg_up 776.5 450; lbg_se.x,lbg_se.y,lbg_se.top 275.8 257.8
        joints: lbg_ne.x,lbg_ne.y,lbg_ne.top 974.2 290.2; tcg_se.x,tcg_es2.y,tcg_se.top 535.5 432.5; rtm.x,rtm.y,rtm.top 118.5 353
        """,
    "s285.44": """
        corners: lbay.nw 1187.3 468.9; lbay.ne 1293 543; ramp.se 1610.4 539.3; ramp.ne 1728.7 540.2; ramp.sw 1378.7 233.3; rtb.se 500 415.5
        feet: lbay.se 677 727; lbay.ne 1270 727; rtb.se 512 538.5; tc.se 879.5 413; tc.ne 1071 413.5; rg.nw 54 645.5
        edges: lbay.e 690 537; tc.e 923 352.5
        joints: rt_rail 479.5 303.8; rt_rail 502.6 303.1; rt_rail 527 301.6
        joints: lbg_ne.x,lbg_ne.y,lbg_ne.top 1356.5 58.5; rtm.x,rtm.y,rtm.top 506.5 183.2
        """,
    "s289.54": """
        corners: mt_lad.nw 831.5 176.6; mt_lad.ne 976.4 158.2; mt_lad.se 982.3 191.1; mt_lad.sw 838.4 211.3
        feet: fl_L.se 971.7 685; fl_R.sw 1138.9 645.2; lt.se 874.1 514.3; lt.sw 757.4 537.6; ltb.se 868.3 364.5; ltb.sw 786.5 378
        feet: tc.se 677.8 307; tc.sw 585.7 323; lbay.se 1216 248.5; lbay.sw 1139.4 258.5; rt.se 1409 541; sl_w.nw 1148.9 410.2
        feet: sl_w.sw 1170 450.4; mt_W.se 829.1 227.4; mt_W.sw 811.1 229.3; mt_E.se 980.2 210.4; mt_E.sw 961.7 211; ss_S.se 645.2 514.8
        edges: fl_L.w 696.2 660; fl_L.w 697.2 667.7; ramp.n 941.4 26.1; ramp.n 1074.6 89.5; ramp.s 953.3 45.9
        joints: lbg_up 1223.7 79.3; lbg_up 1216.9 108.2
        """,
    "s331.60": """
        joints: lbg_up 1538.7 239.8; lbg_up 1529.3 267
        """,
    "s332.00": """
        corners: mt_lad.ne 1136.3 306; mt_lad.se 1139.3 349.8; mt_lad.sw 941.9 355; lt_plank.sw 771.5 956.8; lt_plank.se 835.8 953.5
        feet: fl_R.sw 1290.7 1056.3; lt.se 917 777; lt.sw 745.2 787; ltb.se 950.4 564.5; ltb.sw 836 564.5; sl_w.nw 1343.3 676.7
        feet: sl_w.sw 1367.6 744.1; mt_E.se 1136 371; mt_E.sw 1109.6 372; ss_S.se 600.6 726.5
        edges: mt_lad.n 946.2 309.4; ramp.n 1115.7 141.3; ramp.n 1281.7 233.6; ramp.s 1126.3 165.2
        joints: lbg_up 1489.3 232.5; lbg_up 1475.7 271.6
        """,
    "s427.32": """
        feet: sl_w.nw 808.3 618.5; sl_w.sw 878.3 700
        joints: slm.x,slm.y,slm.top 883.5 426.6
        """,
    "s437.98": """
        corners: rt.se 912.6 489.5; rt.ne 1071.8 523.3; rt.nw 1217.2 465.7; rg.se 1163 254.5; bn.sw 1723.3 448
        feet: rt.se 921 699.5; rt.ne 1056.8 742.5; rt.nw 1195.5 642; rg.se 1128.7 718.7; rg.sw 1164.1 688.3
        joints: slm.x,slm.y,slm.top 1550.5 244.3
        """,
    "s469.64": """
        corners: tc.ne 110 792.6; tc.sw 846.3 756.2; ltb.sw 757.5 656.4; ltb.ne 489.5 656.2; ss_N.sw 1505.3 643.9; ss_N.ne 975.9 617.1
        corners: ss_S.sw 1607.9 615.6
        feet: tc.ne 117.5 988; tc.sw 841.6 934.5; ss_N.ne 977.6 823.8; ss_N.se 1020.4 811
        joints: tcg_nw.x,tcg_nw.y,tcg_nw.top 317 273.7; tcg_sw.x,tcg_sw.y,tcg_sw.top 877.5 353.8; ssg_n.x,ssg_n.y,ssg_n.top 986 446.2
        joints: ssg_s.x,ssg_s.y,ssg_s.top 1128.8 454.5; lzg_nw.x,lzg_nw.y,lzg_nw.top 1386 429.5; lzg_sw.x,lzg_sw.y,lzg_sw.top 1457 440.5
        joints: tcg_nw.x,tcg_en.y,tcg_nw.top 233 262; tcg_sw.x,tcg_es.y,tcg_sw.top 905 358; tcg_ne.x,tcg_en2.y,tcg_ne.top 46 567
        joints: slm.x,slm.y,slm.top 651.9 471.5
        """,
    "s485.78": """
        corners: lzb.ne 558 841; rg.nw 272 512.5; rg.sw 576.8 513.8; rt.nw 593.5 619; rt.sw 680 619; fl_L.ne 747.8 625.5
        feet: lt.sw 173.5 1022; lt.se 276 911.5; rt.nw 590 741.5
        joints: lzg_nw.x,lzg_nw.y,lzg_nw.top 483.8 276.5; lzg_sw.x,lzg_sw.y,lzg_sw.top 1155.8 308; flw_n.x,flw_n.y,flw_n.top 833 435
        joints: flw_s.x,flw_s.y,flw_s.top 926.5 436.5; slm.x,slm.y,slm.top 415.7 484.5
        """,
    "s510.62": """
        corners: mt_lad.nw 856.3 587.9; mt_lad.ne 1178.9 566.8; mt_lad.se 1190 637.6; mt_lad.sw 863.4 661.5
        edges: ramp.n 1410.8 430.7
        joints: mt_bar 786 401; mt_bar 1040 386.9; mt_bar 1098 384.2
        joints: tcg_ne.x,tcg_en2.y,tcg_ne.top 490.5 485; rtm.x,rtm.y,rtm.top 1304.7 734.5; tcg_se.x,tcg_es2.y,tcg_se.top 480 678.5
        """,
}

# FOUND BY THE PROGRAM near the place the fit foretold (see find.py), and looked at: corners where two seen edges of a board meet; places on an edge; places on the middle line of a tube.
BY_PROGRAM = {
    "s008.78": """
        tubes: tcg_se 1830.85 668.82 1848.01 556.17 1865.76 438.41; lbg_sw 65.96 627.37 48.35 514.19 36.1 434.68; lzg_ne 1378.26 433.07 1379.07 406.4 1381.6 324.24; ssg_n 1707.85 495.5 1711.51 449.66 1719.29 352.56
        tubes: ssg_r3 1589.05 406.85 1629.83 419.72 1661.95 429.83; ss_lt 1557.91 389.08 1485.6 388.77 1399.4 388.43; tc_ltb 1797.76 392.45 1613.18 465.17 1491.35 513.09; lb_rtb 80.63 480.67 203.79 550.5 328.79 621.17
        tubes: lb_strut 156.18 556.63 104.38 612.01 86.55 631.09; mte_c 330.27 530.6 291.71 530.56 253.24 530.51; mte_r2 202.46 652.82 138.08 688.66 42.06 742.38
        """,
    "s018.36": """
        corners: fl_C nw 1620.95 989.24; fl_L se 1615.91 1057.83 ne 1623.86 965.82
        corners: lt sw 1220.75 507.29 se 1523.98 575.66 ne 1543.21 465.34 nw 1252.41 402.22; lt_plank sw 1233.13 861.47 se 1321.04 883.1 ne 1392.19 544.03 nw 1318.11 527.89
        corners: ltb sw 1437.47 228.98 se 1654.67 273.41 ne 1683.21 138.33 nw 1475.34 101.09; lzb sw 655.73 884.63 se 959.81 962.46 ne 1043.12 709.63 nw 765.7 642.77
        corners: ss_S sw 546.51 223.62 se 1016.98 340.97 ne 1037.3 295.68 nw 576.38 180.97; tcn sw 1660.04 264.07 nw 1668.47 217.24
        tubes: tcg_sw 1038.85 22.3 1039.33 15.25 1039.55 12.09; tcg_se 1291.37 61.34 1294.84 41.94 1300.1 12.63; lzg_nw 780.21 633.67 775.3 561.11 766.58 434.48; lzg_sw 650.29 887.07 639.23 807.14 625.84 713.64
        tubes: lzg_ne 1042.37 752.25 1048.01 686.05 1052.89 629.57; lzg_top_w 744.14 440.79 690.78 550.78 635.54 664.01; lzg_r2 751.87 526.07 710.53 612.88 653.07 733.11; lzg_r3 758.02 599.36 708.52 705.52 663.08 802.82
        tubes: lzg_n 796.09 549.58 959.57 588.42 1034.46 606.24; lz_pl 1064.21 762.81 1143.56 770.11 1230.74 778.29; ssg_s 1052.58 409.05 1065.85 297.4 1078.52 188.47; ssg_n 1113.02 239.74 1134.08 100.76 1144.69 29.39
        tubes: ssg_top 1083.37 157.74 1118.03 70.95 1125.68 51.82; ssg_r3 1065.63 333.92 1088.07 274.63 1121.08 187.59; ss_lt 1041.01 387.31 1135.98 408.54 1223.02 427.9; flw_s 958.35 863.98 960.7 813.57 963.01 764.17
        tubes: br_w 985.01 906.24 952.89 1036.22 948.21 1055.19; tc_ltb 1397.07 18.5 1428.36 65.14 1459.78 111.72; lad_w 1709.02 23.68 1695.57 75.69 1682.18 127.88; lzg_up 712.97 700.08 709.75 667.24 706.37 633.05
        """,
    "s046.36": """
        corners: lbay sw 1583.35 539.07 se 1784.51 543.05 ne 1684.46 493.79 nw 1518.88 490.16; lt_plank sw 568.61 663.13 se 658.23 665.56
        corners: ltb sw 832.66 550.89 se 993.77 556.06 ne 1012.54 521.92 nw 866.66 518.77; lzb se 292.73 811.31 ne 443.23 707.79 nw 167.87 702.51
        corners: mt_E sw 1262.61 358.29 ne 1273.36 336.94 nw 1239.49 336.9; mt_W sw 994.69 354.53 se 1034.2 355.26 ne 1045.91 335.07 nw 1014.07 334.89
        corners: rtb sw 1290.51 564.68 se 1463.87 568.55; sl se 1915.89 707.76 nw 1578.86 659.15
        corners: sl_w ne 1595.3 537.55; ss_S sw 58.67 538.7
        corners: tc sw 574.67 503.31 se 731.3 506.11 ne 780.28 471.18; tcn sw 996.08 552.94 se 1289.42 563.21 ne 1288.98 547.72 nw 1002.38 540.17
        tubes: tcg_se 749.63 546.14 748.51 506.47 747.3 464.4; tcg_ne 800.61 518.87 800.03 495.87 799.09 459.01; lbg_se 1790.94 603.29 1795.46 571.98 1800.89 534.74; lbg_sw 1558.8 581.65 1565.33 501.81 1567.48 476.11
        tubes: lzg_ne 447.32 721.49 441.05 637.23 438.14 599.07; lzg_r3 134.76 622.83 92.29 639.23 33.81 661.74; lzg_n 204.12 582.42 300.82 584.05 417.32 586.05; lz_pl 469.9 788.95 508.61 752.51 549.06 714.51
        tubes: ssg_s 518.44 649.88 515.9 568.49 513.49 497.1; ssg_r2 525.3 502.14 564.26 483.81 573.46 479.46; ssg_r3 529.31 588.93 546.18 578.27 565.66 565.9; ss_lt 484.07 601.3 550.85 603.34 613.97 605.3
        tubes: flw_s 284.69 722.76 278.37 638.5 270.87 543.85; tc_ltb 778.86 461.51 832.34 509.32 851.31 526.3; lb_rtb 1544.73 521.21 1492.25 562.52 1473.61 577.21; rt_rail_e 1455.42 637.54 1458.85 602.26 1464.27 547.26
        tubes: slm 1580.2 679.3 1589.3 555.93 1594.56 488.31; rgw1 1872.79 512.58 1882.51 516.22 1906.97 525.39; rgw2 1838.8 578.77 1862.87 590.82 1903.22 611; sl_foot 1635.59 792.27 1717.27 797.07 1801.1 802.07
        """,
    "s050.08": """
        tubes: tcg_sw 197.01 969.37 186.28 794.91 174.05 571.42; tcg_mid_s 182.61 799.91 146.21 756.25 125.25 730.83; lzg_ne 1246.66 748.64 1247.11 711.42 1248.38 597.57; lz_pl 1235.16 728.61 1188.41 625.65 1175.64 597.35
        tubes: ssg_s 1037.57 840.39 1034.04 677.84 1032.08 587.98; ssg_n 755.03 903.31 751.3 775.59 746.03 584.5; ssg_r2 1012.78 603.79 961.24 608.32 834.17 619.6; ss_lt 1099.35 713.17 1020.76 698.36 991.82 692.9
        tubes: br_e 879.38 575.07 905.55 586.71 940.99 602.48; bne_n 366.31 616.2 366.16 605.03 365.74 570.72; sl_foot 595.74 675.42 580.33 670.38 565.66 665.6
        """,
    "s073.40": """
        corners: bay_beam sw 1114.86 125.01 se 1227.79 124.93 ne 1221.85 113.27 nw 1110.78 112.97; bn se 1644.51 334.14 ne 1629.54 316.08
        corners: fl_C sw 1008.43 602.38 se 1195.26 592.23 ne 1185.05 557.61 nw 1006.08 566.28; fl_L se 1005.18 586.51 ne 1000.68 555.69
        corners: fl_R sw 1201.51 576.59 ne 1447.24 532.65 nw 1192.66 546.48; lbay sw 1256.73 234.99 se 1347.56 235.51 ne 1303.47 163.19 nw 1221.2 161.96
        corners: lt sw 794.61 426.07 se 929.63 419.78 ne 926.73 375.77 nw 801.34 380.73; lt_plank sw 832.82 564.85 se 872.96 562.99 ne 873.07 422.58 nw 839.26 424.02
        corners: ltb sw 861.21 296.44 se 955.64 294.79 ne 953.27 243.76 nw 865.99 245.57; lzb sw 585.29 654.92 se 733.01 645.93 ne 740.5 532.77 nw 608.35 540.85
        corners: mt_E sw 1084.81 90.96 se 1108.63 90.86 ne 1078.32 22.13 nw 1057.82 22.64; mt_W sw 919.55 91.04 se 943.51 90.95 ne 932.28 22.81 nw 910.85 23.06
        corners: plank sw 1236.28 342.11 se 1258.71 341.32 ne 1221.13 275.99 nw 1200 277.77; rg sw 1480.76 409.05 se 1513.37 408.9
        corners: rt sw 1412.73 538.28 se 1541.11 532.34 ne 1510.49 480.77 nw 1387.13 485.33; rtb sw 1116.38 292.9 se 1201.8 291.87 ne 1183.18 239.11 nw 1099.82 238.43
        corners: sl sw 1276.84 429.21 se 1393.77 427.59 ne 1371.57 383.17 nw 1259.38 384.17; sl_w sw 1271.81 381.58 se 1296.86 381.95 ne 1277.18 336.32 nw 1253.83 337.02
        corners: ss_N sw 500 292.26 nw 508.11 274.68; ss_S sw 459.91 388.62 se 688.82 380.78 ne 693.58 360.67 nw 469.76 367.71
        corners: tc sw 676.46 227.95 nw 695.18 154.72; tcc sw 783.41 115.56 se 919.05 82.97 ne 917.55 72.18 nw 785.04 104.19
        corners: tcn sw 955.53 290.13 ne 1110.4 271.62 nw 954.28 273.57
        edges: floor.n 1300.17 132.33 1148.66 132.16 991.12 134.13 829.81 138.31 667.3 144.8; floor.s 454.19 932.17 771.21 919.08 1089.16 897.59 1388.22 870.01 1652.9 838.23
        edges: floor.e 1748.11 732.91 1615.93 521.46 1511.29 365.91 1429.21 249.47 1364.07 160.18; floor.w 606.38 175.14 568.92 271.73 521.1 400.45 458.84 577.72 377.51 829.6
        edges: ramp.n 1207.44 103.2 1153.91 69.88 1096.52 34.77; ramp.s 1102.62 49.91 1155.45 81.53 1205.02 111.63
        tubes: tcg_nw 689.41 169.7 681.61 138.54 675.43 113.54; tcg_sw 672.33 249.84 658.76 202.8 644.31 151.65; tcg_se 788.25 248.56 784 220.95 779.41 190.82; tcg_ne 796.18 179.23 793.16 158.8 788.89 129.56
        tubes: tcg_top_s 653.4 135.77 716.72 158.38 765.17 175.89; tcg_mid_n 686.52 126.09 728.15 124.63 769.78 123.33; tcg_mid_s 668.82 196.01 717.53 193.95 766.32 192.07; lbg_se 1348.16 256.22 1367.79 206.49 1388.86 152.25
        tubes: lbg_ne 1311.39 168.97 1318.66 147.03 1328.63 116.69; lbg_sw 1240.43 257.68 1251.32 216.48 1257.52 192.95; lbg_low_e 1359.7 200.07 1340.21 170.19 1325.18 147.38; lzg_nw 613.41 533.37 593.16 487.76 571.51 438.4
        tubes: lzg_sw 596.1 682.35 561.31 621.99 533.49 573.22; lzg_ne 748.43 553.87 740.53 523.31 733.05 494.33; lzg_top_w 559.35 439.91 545.62 490.97 530.68 547.4; lzg_r2 579.32 480.57 568.21 525.32 554.27 582.37
        tubes: lzg_r3 595.65 517.03 584.23 567.45 573.33 616.44; lzg_n 611.81 491.59 664.69 488.57 717.81 485.59; lz_pl 760.54 555.42 792.8 544.93 827.72 533.62; ssg_s 718.17 410.2 706.83 359.1 695.11 306.32
        tubes: ssg_n 729 338.63 720.07 289.09 711.33 240.84; ssg_top 694.2 283.55 697.73 269.74 709.66 224.31; ssg_r2 703.86 341.85 707.63 321.33 713.76 288.48; ssg_r3 713.78 374.89 717.19 353.57 722.98 318
        tubes: ss_lt 708.68 400.24 751.74 398.1 790.82 396.22; flw_s 718.02 614.63 707.74 583.91 697.23 552.39; fle_n 1447.72 532.08 1461.39 511.98 1475.7 490.79; fle_s 1450.51 573.49 1470.74 545.28 1492.42 514.76
        tubes: fle_top 1495.31 502.91 1490.85 495.13 1486.46 487.48; br_w 733.96 695.34 735.72 791.43 738.09 891.84; br_e 1447.17 612.24 1469.65 718.84 1491.8 830.94; tc_ltb 796.47 195.97 827.39 222.47 858.15 248.92
        tubes: lb_rtb 1241.61 225.94 1222.22 241.86 1195.47 263.83; lad_w 942.07 108.4 947.51 192.09 950.42 237.09; lad_e 1089.08 139.14 1096.04 213.76 1098.59 241.66; tcg_bar2 739.85 105.84 740.62 111.86 741.39 117.85
        tubes: lbg_s 1270.19 186.47 1313.54 186.91 1363.97 187.63; lbg_w 1256.27 181.04 1244.47 158.73 1233.33 137.81; lbg_st 1256.84 161.27 1259.38 153.04 1261.95 144.69; lbg_n 1313.21 113.95 1294.35 124.57 1267.19 139.92
        tubes: lb_strut 1222.49 248.76 1228.2 254.87 1233.79 260.87; lzg_up 584.67 564.27 577.61 550.93 571.33 539; mtw_c 924.01 154.73 931.06 154.76 938.11 154.79; mte_r1 1096.86 129.86 1092.86 119.77 1088.4 108.56
        tubes: rtm 1114.1 320.63 1125.64 258.94 1132.34 222.63; rt_rail 1135.12 260.05 1165.58 259.31 1199.77 258.54; rt_rail_w 1112.43 326.86 1121.97 279.28 1124.94 264.33; slm 1279.05 380.8 1286.23 359.69 1293.16 339.3
        tubes: rgw1 1389.94 312.97 1430.88 383.79 1455.56 427.16; rgw2 1382.84 352.71 1414.21 411.92 1437.63 456.67; rgw3 1360.46 371.25 1398.09 446.4 1413.58 477.76; rge 1411.16 331.15 1443.92 387.66 1474.28 440.89
        tubes: bnw_n 1390.73 390.27 1401.31 369.61 1414.83 343; bnw_s 1400.98 408.12 1414.03 382.65 1430.54 350.2; bne_n 1546.55 389.99 1560.52 369.23 1577.25 344.13; bne_s 1560.32 403.41 1576.96 380.37 1595.47 354.45
        tubes: sl_foot 1275.6 458.92 1307.14 458.54 1338.41 458.19
        """,
    "s098.86": """
        tubes: lbg_sw 1652.01 660.86 1668.92 571.31 1683.39 491.78; lb_rtb 1647.08 547.16 1585.06 586.54 1535.29 617.95; lad_e 1642.37 453.28 1588.38 474.68 1541.28 493.26; lb_strut 1605.93 590.47 1619.77 623.78 1634.07 658.52
        tubes: rgw1 1029.62 403.54 802.05 393.45 669.72 387.87; rgw2 1027.68 499.45 953.64 494.32 633.14 472.27; rgw3 1005.94 607.61 822.73 589.7 704.69 577.99; rge 1013.31 460.57 681.58 444.04 624.98 441.32
        tubes: sl_foot 904.4 622.07 879.64 639.21 866.61 648.32
        """,
    "s128.52": """
        tubes: tcg_nw 1083.39 930.06 1086.29 686.63 1087.98 520.44; tcg_sw 1554.76 805.29 1561.46 622.72 1566.92 446.9; tcg_se 1223.97 644.25 1224.28 591.76 1224.71 508.4; tcg_ne 809.35 806.39 807.08 679.18 804.63 533.71
        tubes: tcg_mid_s 1526.7 561.22 1369.23 548.51 1263.06 540; ssg_s 1755.2 680.47 1755.16 639.28 1755.06 595.55; ssg_r3 1730.1 595.23 1700.5 600.11 1626.69 612.18; br_e 1296.49 492.81 1359.93 528.62 1377.51 538.55
        tubes: tc_ltb 1223.75 506.47 1194.61 581.91 1179.37 621.45; lb_rtb 771.79 537.57 786.41 555.05 831.2 608.64; tcg_bar1 952.75 418.48 973.4 527.23 981.85 571.79; tcg_bar2 865.05 450.58 882.7 512.95 891.45 544.16
        tubes: lb_strut 784.54 561.12 771.59 581.08 765.54 590.41
        """,
    "s205.66": """
        tubes: lbg_se 1809.95 799.09 1834.57 671.04 1855.65 557.78; lbg_sw 1559.47 670.42 1568.92 590.51 1578.49 508.12; lbg_low_e 1871.95 591.59 1887.31 592.18 1898.86 592.62; br_e 350.63 515.06 265.7 551.72 183.48 587.33
        tubes: lb_rtb 1548.79 564.57 1488 603.14 1438.65 634.45; lb_strut 1509.34 601.88 1525.8 631.97 1542.95 663.36; rgw2 829.6 533.65 733.1 531.22 624.03 528.46; bne_n 1009.85 1035.66 1010.97 867.81 1012.11 716.18
        """,
    "s206.72": """
        corners: bay_beam sw 678.11 104.3 se 793.2 75.7 ne 783.58 65.15 nw 669.29 92.96; bn se 1229.57 173.42 ne 1212.44 160.9
        corners: fl_C sw 743.57 626.51 se 922.74 545.96 ne 901.13 516.12 nw 727.45 591.53; fl_L se 739.75 615.34 ne 720.61 581.74
        corners: fl_R sw 923.09 528.65 se 1153.14 426.68 nw 903.93 502.74; lbay sw 859.8 178.04 se 945.95 154.36 ne 880.72 94.88 nw 800.34 114.65
        corners: lt sw 443.64 528.36 se 594.48 469.66 ne 574.32 424.65 nw 432.03 476.76; lt_plank sw 543.74 659.74 se 586.65 641.07 ne 530.77 493.19 nw 494.08 509.28
        corners: ltb sw 470.48 362.74 se 569.95 331.38 ne 547.27 277.8 nw 451.91 306.55; lzb sw 285.16 875.01 se 460.22 791.73 ne 427.04 664.68 nw 262.78 735.69
        corners: mt_E sw 633.07 76.13 se 658.47 70.04; mt_W ne 432.83 37.3
        corners: plank sw 875.77 289.83 se 896.36 281.52 ne 838.52 229.06 nw 818.17 236.61; rg sw 1119.06 282.1 se 1146.87 273.06 ne 1023.95 166.34 nw 999.06 173.97
        corners: rt sw 1102.49 421.04 se 1208.8 376.71 ne 1167.89 338.95 nw 1062.8 379.89; rtb sw 739.82 277.24 se 825.09 250.3 ne 789.45 202.79 nw 704.4 226.17
        corners: sl sw 944.03 361.25 se 1050.39 323.81 ne 1016.48 289.12 nw 911.51 322.1; sl_w sw 922.62 317.43 se 946.02 309.84 ne 912.5 271.45 nw 890.17 279.34
        corners: ss_S se 293.14 521.52 ne 289.46 496.7; tc sw 203.13 349.44 se 329.9 311.39 ne 303.89 226.31
        corners: tcn sw 570.46 325.44 ne 725.67 257.62 nw 562.21 308.54
        edges: floor.n 867.74 67.68 723.33 103.09 562.42 143.67 383.33 190.25 184.72 243.75; floor.e 1352.94 418.5 1216.32 304.25 1105.53 212.15 1014.33 136.63 938.19 73.75
        edges: floor.w 72.06 309.66 68.5 421.06 65.49 563.7 64.08 751.68 66.82 1007.79; ramp.n 763.99 57.77 697.38 36.14 623.63 12.43
        edges: ramp.s 635.96 27.32 704.19 48.29 766.25 67.51
        tubes: tcg_nw 190.23 274.57 161.87 240.18 138.45 211.43; tcg_sw 209.25 376.47 167.38 329.75 121.63 277.68; tcg_se 360.88 336.54 343.99 309.94 322.92 276.56; tcg_ne 337.23 252.16 323.16 229.47 303.21 197.08
        tubes: tcg_top_s 117.07 245.77 223.72 254.27 294.09 260.09; tcg_mid_n 166.52 222.48 227.65 208.24 281.38 195.92; tcg_mid_s 176.35 313.63 242.33 295.42 306.25 277.98; lbg_se 953.63 173.3 954.69 120.2 955.84 59.94
        tubes: lbg_ne 890.29 97.79 889.54 74.61 888.55 44.5; lbg_sw 852.06 204.74 848.6 167.73 845.74 136.68; lbg_low_e 945.37 117.08 917.89 93.27 896.4 74.72; lzg_nw 265.57 724.22 213.16 683.44 156.68 638.6
        tubes: lzg_sw 312.13 898.26 234.66 853.44 169.64 814.82; lzg_ne 445.03 684.2 420.61 654.22 397.93 626.27; lzg_top_w 138.64 643.74 143.88 709.73 149.98 782.81; lzg_r2 190.27 683.08 196.18 738.74 204.47 814.16
        tubes: lzg_r3 232.65 716.62 241.01 779.5 249.28 840.02; lzg_n 241.29 679.87 309.18 652.13 374.95 625.34; lz_pl 458.98 680.8 491.08 655.88 525.1 629.55; ssg_s 346.89 542.93 303.38 486.16 262.9 433.11
        tubes: ssg_n 325.06 454.86 287.04 400.15 249.16 345.49; ssg_top 251.63 414.51 249.36 395.7 242.3 333.89; ssg_r2 292.41 464.45 288.27 443.34 280.47 403.13; ssg_r3 323.01 504.85 318.31 484.02 307.16 434.21
        tubes: ss_lt 327.71 534.32 380.74 514.55 426.94 497.38; flw_s 433.81 763.88 406.54 736.11 377.99 706.86; fle_n 1130.76 404.08 1135.56 381.89 1140.58 358.6; fle_s 1146.5 441.43 1154.37 408.52 1162.32 375.19
        tubes: fle_top 1161.01 364.03 1154.2 358.07 1146.53 351.37; br_w 486.17 838.15 530.73 939.55 577.56 1044.75; br_e 1155.94 476.84 1208.27 564.32 1262.49 655.26; tc_ltb 345.05 273.27 395.78 293.64 444.98 313.4
        tubes: lb_rtb 841.65 173.77 826.18 198.26 809.76 224.29; lad_w 521.76 220.61 533.33 246.75 545.03 273.12; lad_e 651.25 113.58 692.33 204.04 704.76 231.37; tcg_brace 150.99 225.36 146.4 220.93 141.68 216.4
        tubes: lbg_s 855.95 126.44 898.23 115.76 944.68 104.12; lbg_w 840.54 124.93 821.06 105.2 802.57 86.49; lbg_st 835.12 104.88 834.67 95.8 834.21 86.58; lbg_n 871.98 45 857.49 60.09 837.63 80.81
        tubes: lb_strut 830.06 200.47 838.12 205.11 845.98 209.63; lzg_up 232.44 770.38 220.33 761.7 207.84 752.71; mte_r1 659.71 112.12 651.32 102.05 641.12 89.82; rtm 743.27 271.65 736.1 234.21 729.68 200.57
        tubes: rt_rail 746.42 238.37 776.14 228.88 805.23 219.62; rt_rail_e 829.76 282.89 825.72 229.1 824.9 218.46; rt_rail_w 743.89 274.95 740.92 260.64 737.88 245.93; slm 928.8 314.51 928.15 293.25 927.48 271.07
        tubes: rgw1 1008.24 216.3 1066.96 271.36 1102.85 305.1; rgw2 1012.97 254.01 1062.46 302.98 1097.33 337.52; rgw3 1003.83 282.14 1060.65 340.49 1083.61 364.12; rge 1034.97 229.25 1082.46 273.77 1123.92 312.72
        tubes: bnw_n 1035.62 290.97 1038.37 267.13 1041.52 239.52; bnw_s 1050.57 304.92 1053.5 277.44 1057.47 240.23; bne_n 1169.72 246.71 1173.32 228.84 1178.02 205.54; bne_s 1185.06 255.5 1190.67 231.94 1198.44 199.24
        tubes: sl_foot 954.2 389.7 982.78 379.48 1010.78 369.48
        """,
    "s248.26": """
        tubes: tcg_se 557.05 550.05 556.24 536.19 552.27 466.56; lbg_se 317.63 748.6 303.4 611.39 285.1 423.67; lbg_ne 968.31 800.97 970.67 654.04 972.48 538.67; lbg_mid_e 378.72 479.14 525.67 476.28 672.14 473.56
        tubes: lbg_low_e 387.55 647.72 654.25 627.92 921.32 607.99; lad_e 667.49 447.54 543.09 516.54 427.4 580.92; lbg_s 360.53 504.97 339.31 514.41 313.71 526; lbg_w 538.22 479.3 627.37 477.58 724.27 475.85
        tubes: lbg_st 890.92 641.52 891.63 621.37 892.9 584.88; lbg_n 927.12 515.3 911.31 543.71 897.96 568.07; mte_r2 777.17 534.86 856.6 530.44 946.93 525.42
        """,
    "s285.44": """
        tubes: tcg_se 879.11 405.59 879.02 386.85 878.62 291.49; lbg_se 650.17 521.56 645.24 412.37 639.55 279.81; lbg_low_e 698.99 427.5 966.27 431.73 1252.28 436.84; br_w 113.86 356.83 78.54 372.14 36.54 390.42
        tubes: lbg_s 719.88 301.15 704.91 301.87 672.3 304.04; lbg_st 1223.88 495.33 1225.08 483.53 1226.08 473.64; mte_r2 1099.14 388.07 1202.48 389.78 1265.01 390.87
        """,
    "s289.54": """
        corners: bay_beam sw 993.31 130.25 se 1102.26 118.23 ne 1093.97 106.48 nw 986.93 117.73; bn se 1509.02 289.95 ne 1493.94 273.62
        corners: fl_C sw 983.12 639.63 se 1152.3 601.54 ne 1137.7 569.44 nw 971.01 605.47; fl_L se 982.59 630.58 ne 970.62 596.08
        corners: fl_R sw 1157.23 587.88 se 1385.32 535.4 ne 1368.87 509.09 nw 1143.89 558.78; lbay sw 1144.93 225.54 se 1228.94 215.7 ne 1175.63 144.41 nw 1098.28 152.21
        corners: lt sw 741.8 489.58 se 872.4 464.38 ne 860.37 418.65 nw 734.52 441.28; lt_plank sw 811.87 631.01 se 850.38 622.88 ne 817.57 475.05 nw 784.81 481.66
        corners: ltb sw 777.28 340.12 se 868.13 326.77 ne 854.08 272.12 nw 768.38 285.04; lzb sw 578.18 757.97 se 721.93 724.86 ne 706.77 607.09 nw 574.11 636.07
        corners: mt_E sw 960.01 100.39 se 983.41 97.71 ne 939.37 24.51 nw 918.98 26.59; mt_W sw 796.3 118.67 se 820.58 115.72 ne 793.12 39.16 nw 771.2 41.8
        corners: plank sw 1148.25 345.39 se 1166.07 338.18 ne 1121.94 277.2 nw 1101.91 281.19; rg sw 1383.75 390.1 se 1411.65 386.05 ne 1310.53 253.54 nw 1284.95 256.75
        corners: rt sw 1337.37 516.62 se 1447.62 493.32 ne 1413.93 446.87 nw 1306.74 467.76; rtb sw 1023.52 304.29 se 1104.04 292.53 ne 1078.1 242.22
        corners: sl sw 1195.89 422.52 se 1301.55 405.59 ne 1274.79 363.76 nw 1172.54 378.92; sl_w sw 1188.07 381.61 se 1210.89 379.29 ne 1185.29 334.93 nw 1163.84 338.44
        corners: ss_N sw 399.42 386.39 nw 403.52 365.93; ss_S sw 382.97 498.56 se 622.04 457.74 ne 622 435.29 nw 387.38 474.12
        corners: tc sw 568.53 288.1 se 668.12 270.79 ne 660.44 190.17 nw 569.94 203.78; tcc sw 659.23 156.44 se 794.06 109.37 ne 790.17 97.44 nw 657.78 143.63
        corners: tcn sw 866.98 321.65 se 1020.64 298.78 ne 1013.75 282.47 nw 862.05 303.66
        edges: floor.n 1164.09 107.43 1019.44 123.44 864.86 142.59 701.95 165.07 533.18 191; floor.s 575.24 1037.68 886.32 960.84 1173.23 881.49 1424.28 805.45 1635.36 735.75
        edges: floor.e 1595.67 579.49 1476.31 426.36 1378.06 305.34 1297.26 208.76 1230.33 130.65; floor.w 475.9 230.12 461.05 331.23 444.14 460.75 425.34 630.23 406.11 855.98
        edges: ramp.n 1073.59 89.58 1018.73 63.29 959.24 35.31; ramp.s 968.38 51.46 1029.03 79.33 1084.84 105.42
        tubes: tcg_nw 568.03 225.15 554.83 192.5 541.04 157.86; tcg_sw 566.46 309.27 545.58 262.89 523.15 211.9; tcg_se 686.47 293.8 680.37 272.86 671.76 243.04; tcg_ne 678.44 216.76 675.1 205.31 664.12 167.12
        tubes: tcg_top_s 533.61 200.83 600.13 214.95 654.26 226.69; tcg_mid_n 560.01 175.86 605.28 169.56 650.25 163.52; tcg_mid_s 556.54 257.68 607.98 249.49 659.07 241.58; lbg_se 1231.39 234.71 1243.84 191.66 1257.72 143.1
        tubes: lbg_ne 1184.48 146.65 1191.28 116.16 1199.26 80.09; lbg_sw 1131.43 248.83 1138.38 207.33 1141.84 186.66; lbg_low_e 1236.47 180.62 1213.34 151.22 1195.23 128.38; lzg_nw 577.98 628.02 554.14 590.69 529.88 552.15
        tubes: lzg_sw 588.47 775.95 548.38 727.35 524.24 697.64; lzg_ne 713.7 621.22 704.62 598.36 694.89 573.68; lzg_top_w 518.45 557.6 517.97 613.54 517.78 674.59; lzg_r2 541.58 589.17 541.62 637.67 542.01 700.45
        tubes: lzg_r3 560.86 618.05 561.8 677.92 562.95 732.58; lzg_n 570.88 590.49 625.21 579.12 679.25 567.83; lz_pl 726.54 623.55 760.04 611.18 795.96 597.92; ssg_s 652.33 479.42 635.27 431.66 618.32 384.06
        tubes: ssg_n 646 401.09 627.43 341.84 615.56 303.9; ssg_top 613.28 368.73 612.89 327.39 612.78 291.32; ssg_r2 630.24 416.24 629.01 390.19 626.81 339.05; ssg_r3 642.51 444.07 640.77 419.01 637.85 374.81
        tubes: ss_lt 639.95 473.27 685.89 464.56 727.55 456.73; flw_s 702.69 690 692.51 668.83 682.55 647.94; fle_n 1368.23 509.72 1379.22 491.06 1390.73 471.43; fle_s 1375.49 546.74 1391.14 521.66 1409.02 492.8
        tubes: fle_top 1410.41 482.4 1405.34 475.26 1400.34 468.22; br_w 733.89 756.45 754.62 856.96 776.68 960.37; br_e 1376.96 579.93 1409.48 675.63 1442.01 774.53; tc_ltb 683.01 238.1 722.14 263.67 760.72 288.96
        tubes: lb_rtb 1129.01 220.1 1105.5 244.73 1090.46 260.51; lad_w 822.16 136.29 840.96 223.01 849.87 264; lad_e 967.77 136.79 987.72 218.66 995.43 250.56; tcg_bar1 573.41 147.02 577.09 159.12 579.56 167.23
        tubes: tcg_bar2 608.56 142.55 611.21 152 613.84 161.38; lbg_s 1153.14 179.57 1194.12 175.16 1239.93 170.4; lbg_w 1138.63 174.91 1122.01 150.01 1106.34 126.66; lbg_st 1132.07 147.92 1133.61 139.95 1135.16 131.87
        tubes: lbg_n 1185.39 94.03 1161.92 110.7 1139.92 126.38; lb_strut 1112.9 241.65 1119.15 246.85 1125.27 251.93; lzg_up 561.53 669.02 552.46 657.49 544.38 647.14; mtw_c 807.49 179.85 814.56 179.01 821.62 178.19
        tubes: mte_r1 975.57 136.09 954.79 97.22 949.03 86.5; rtm 1028.02 298.85 1030.94 267.87 1033.61 239.3; rt_rail 1039.96 272.87 1070.08 268.16 1103.67 262.97; rt_rail_w 1027.72 301.1 1028.6 289.81 1029.5 278.25
        tubes: slm 1187.18 413.17 1199.66 366.14 1205.43 344.39; rgw1 1284.35 297.28 1331.12 363.24 1360.93 405.8; rgw2 1281.37 333.72 1316.53 386.52 1346.76 432.34; rgw3 1262.52 352.68 1309.57 425.91 1328.63 455.9
        tubes: rge 1306.64 313.52 1343.14 364.81 1378.04 414.45; bnw_n 1291.92 365.77 1299.97 346.1 1309.52 322.62; bnw_s 1303.51 382.6 1312.5 361.41 1325.9 329.59; bne_n 1429.13 346.02 1437.19 331.09 1447.38 312.12
        tubes: bne_s 1450.6 345.14 1458.13 332.33 1472.08 308.45; bne_c 1454.65 327 1451.63 323.58 1448.63 320.19; sl_foot 1197.15 448.34 1226.13 443.64 1254.7 439.01
        """,
    "s290.48": """
        corners: bay_beam sw 1045.18 165.97 se 1153.68 157.76 ne 1145.78 145.88 nw 1039.53 153.68; bn se 1559.95 342.58 ne 1544.55 325.59
        corners: fl_C sw 1011.23 671.99 se 1184.14 641.73 ne 1170.61 608.76 nw 1001.51 637.02; fl_L se 1008.84 663.32 ne 998.8 628.09
        corners: fl_R sw 1189.69 628.37 se 1424.51 585.85 ne 1407.75 558.49 nw 1177.28 598.37; lbay sw 1192.23 265.34 se 1276.97 258.5 ne 1226.38 186.15 nw 1148.34 191.12
        corners: lt sw 779.11 510.09 se 909.85 491.15 ne 899.94 445.19 nw 774.49 461.95; lt_plank sw 840.95 654.36 se 879.85 648.39 nw 821.9 504.05
        corners: ltb sw 821.8 363.98 se 912.05 354.53 ne 901.1 300.16 nw 815.94 309.52; lzb sw 602.55 768.79 se 746.45 743.54 ne 738.19 625.09 nw 605.96 647.01
        corners: mt_E sw 1013.55 135.75 se 1036.61 133.85 ne 996.29 61.47 nw 976.17 62.98; mt_W sw 851.57 148.23 se 875.17 145.89 ne 852.33 71.12 nw 831.02 73.2
        corners: plank sw 1190.61 384.45 se 1208.99 378.13 ne 1166.99 315.6 nw 1146.98 318.82; rg sw 1427.84 438.95 se 1456.47 435.87 ne 1357.63 298.82 nw 1331.94 301.38
        corners: rt sw 1375.65 564.74 se 1489.46 546.21 ne 1458.41 497.27 nw 1346.24 513.92; rtb sw 1067.25 338.63 se 1148.52 330.24 ne 1124.31 279.06
        corners: sl sw 1235.56 463.77 se 1343.25 450.99 ne 1317.63 408.01 nw 1213.89 419.13; sl_w sw 1229.36 422.47 se 1252.63 420.85 ne 1228.5 375.62 nw 1206.73 378.19
        corners: ss_N sw 452.58 393.31 nw 457.63 373.59; ss_S se 663.11 472.82 ne 664.21 450.73 nw 435.18 478.71
        corners: tc sw 620.72 304.71 se 718.4 291.5 ne 715.54 212.96 nw 626.83 222.98; tcc sw 716.06 180.23 se 849.89 138.99 ne 846.38 127.32 nw 715.88 167.55
        corners: tcn sw 911.42 349.54 se 1064.95 333.05 ne 1058.45 316.56 nw 907.1 331.59
        edges: floor.n 1216.32 149.26 1071.55 160.19 917.92 173.76 757.34 190.09 592.46 209.25; floor.s 616.74 1043.71 883.58 994.96 1137.23 941.12 1367.66 885.93 1569.17 831.89
        edges: floor.e 1688.61 713.49 1552.06 521.16 1441.04 374.35 1352.04 261.43 1280.23 173.1; floor.w 535.55 245.2 515.01 342.51 490.62 467.84 461.76 632.95 428.8 854.58
        edges: ramp.n 1124.27 127.73 1071.86 100.85 1015.39 72.37; ramp.s 1023.71 88.38 1082.68 117.43 1137.19 144.74
        tubes: tcg_nw 623.55 241.91 612.18 208.23 601.59 176.39; tcg_sw 618.24 326.79 600.26 279.36 580.97 227.26; tcg_se 735.29 315.09 730.52 294.63 723.73 265.23; tcg_ne 731.6 239.05 727.7 225.22 720.56 199.54
        tubes: tcg_top_s 591.6 218.76 653.61 234.36 707.47 248.11; tcg_mid_n 618.86 195.7 663 191.14 706.94 186.79; tcg_mid_s 610.94 274.64 661.25 268.58 711.34 262.73; lbg_se 1278.62 277.36 1292.12 236.92 1308.41 187.45
        tubes: lbg_ne 1234.48 189.9 1242.07 161.5 1252.05 123.76; lbg_sw 1177.62 287.74 1186.29 246.92 1190.59 226.61; lbg_low_e 1285.85 224.23 1263 193.42 1246.17 170.94; lzg_nw 611.06 640.41 589.7 601.74 567.99 561.9
        tubes: lzg_sw 602.56 774.59 578.3 740.5 554.01 706.03; lzg_ne 744.22 639.51 736.56 616.31 728.35 591.29; lzg_top_w 556.41 566.96 552.64 622.14 548.82 682.54; lzg_r2 576.98 599.14 574.19 647 570.86 709.32
        tubes: lzg_r3 594 629.91 591.52 685 589.46 736.5; lzg_n 607.23 601.3 660.24 593.01 713.12 584.74; lz_pl 756.86 642.63 790.54 632.07 826.72 620.72; ssg_s 691.21 494.41 676.76 445.25 663.63 400.46
        tubes: ssg_n 689.04 415.23 675.45 361.27 665.58 322.14; ssg_top 660.41 350.33 661.73 337.16 664.63 309.68; ssg_r2 673.44 432.74 673.73 406.49 674.49 357.01; ssg_r3 683.82 466.44 683.55 436.16 683.31 392.64
        tubes: ss_lt 681.77 488.86 726.45 482.61 766.99 476.97; flw_s 729.3 707.61 720.46 685.92 711.83 664.56; fle_n 1408.64 557.22 1419.75 540.33 1431.13 522.93; fle_s 1412.76 597.9 1430.83 571.78 1450.18 543.56
        tubes: fle_top 1452.11 534.16 1449.77 530.32 1442.86 518.97; br_w 756.92 779.02 771.67 879.86 787.62 984.11; br_e 1413.76 630.5 1444.08 729.65 1474.2 832.56; tc_ltb 735.04 260.46 771.9 286.96 808.36 313.24
        tubes: lb_rtb 1176.67 259.1 1152.71 281.98 1137.59 296.43; lad_w 876.13 166.43 890.33 251.33 897.16 292.07; lad_e 1019.61 171.78 1036.1 254.62 1042.03 284.71; tcg_bar1 633.97 168.94 636.99 181.24 639.02 189.47
        tubes: tcg_bar2 667.93 164.86 669.88 174.14 671.83 183.36; lbg_s 1202.14 220.04 1242.57 217.12 1287.98 213.99; lbg_w 1187.79 214.81 1171.72 188.98 1156.63 164.85; lbg_st 1182.31 188.04 1184.11 180.23 1185.94 172.31
        tubes: lbg_n 1234.95 138.64 1211.09 154.1 1190.84 167.25; lb_strut 1159.55 280.11 1165.6 285.52 1171.51 290.81; lzg_up 591.69 679.11 583.55 667.13 576.29 656.38; mtw_c 859.64 207.83 866.63 207.35 873.6 206.87
        tubes: mte_r1 1028.17 172.8 1009.18 134.1 1003.43 122.45; mte_r2 1029.24 190.42 1007.71 146.97 998.11 127.7; rtm 1072.21 334.3 1076.38 304.49 1080.46 275.05; rt_rail 1085.26 308.24 1115.55 304.72 1149.39 300.83
        tubes: rt_rail_w 1071.87 335.68 1073.27 324.53 1074.69 313.13; slm 1227.73 452.45 1241.84 406.77 1248.35 385.7; rgw1 1329.98 341.99 1374.36 408.71 1403.8 453.6; rgw2 1322.24 373.31 1360.22 434.19 1388.63 480.28
        tubes: rgw3 1306.62 397.86 1351.31 472.83 1369.18 503.16; rge 1351.55 358.49 1388.21 413.39 1421.29 463.64; bnw_n 1334.92 410.48 1343.84 391.12 1354.42 368.02; bnw_s 1346.28 427.53 1356.93 404.95 1370.65 375.64
        tubes: bne_n 1475.49 396.17 1484.73 380.84 1497.07 360.24; bne_s 1486.48 414.64 1500.47 392.33 1520.48 360.05; bne_c 1502.47 377.82 1499.52 374.24 1496.6 370.7; sl_foot 1235.91 489.59 1264.87 486.18 1293.46 482.81
        """,
    "s331.60": """
        corners: bay_beam sw 1223.63 269.58 se 1366.67 273.31 ne 1358.42 257.45 nw 1218.7 254.42; fl_C sw 1072.24 971.81 se 1338.45 968.53 ne 1323.55 912.06 nw 1067.99 914.6
        corners: fl_L se 1068.12 957.74 ne 1063.59 902.97; fl_R sw 1351.21 956.49 se 1747.73 949.95 ne 1714.48 893.59 nw 1335.37 899.23
        corners: lbay sw 1403.48 415.37 se 1522.71 418.51 ne 1459.58 318.67 nw 1354.22 314.87; lt sw 792.86 673.56 se 973.51 674.33 ne 972.77 607.6 nw 806.21 606.08
        corners: lt_plank sw 829.71 903.66 se 883.92 901.68 ne 897.7 673.73 nw 854.88 673.97; ltb sw 897.01 484.29 se 1014.42 487.62 ne 1014.35 415.71 nw 904.34 413.76
        corners: lzb sw 466.19 1015.7 se 674.96 1014.75 ne 707.56 826.34 nw 526.33 826.09; mt_E sw 1187.65 227.76 se 1217.69 228.6 ne 1179.37 139.22 nw 1154 138.91
        corners: mt_W sw 981.47 221.85 se 1011.45 222.47 ne 1001.07 134.28 nw 974.92 133.54; plank sw 1386.57 577.01 se 1415.08 573.53 ne 1363.54 478.64 nw 1335.23 480.25
        corners: rg sw 1757.36 711.26 se 1809.12 713.12 ne 1647.22 487.38 nw 1606.5 486.49; rt sw 1654.82 890.81 se 1858.29 892.59 ne 1795.94 801.87 nw 1608.34 801.02
        corners: rtb sw 1223.01 492.61 se 1335.4 494.94 ne 1309.81 423.62 nw 1203.21 421.58; sl sw 1439.99 696.81 se 1603.83 699.2 ne 1567.33 629.72 nw 1414.1 628.79
        corners: sl_w sw 1439.19 641.21 se 1474.09 642.24 ne 1443.42 572.57 nw 1411.14 571.98; ss_N sw 432.74 455.97 nw 446.54 432.71
        corners: ss_S sw 359.12 589.56 se 658.51 599.04 ne 667.99 569.46 nw 376.24 560.27; tc sw 669.23 376.07 se 790.23 376.05 ne 810.15 281.71 nw 702.06 280.69
        corners: tcc sw 812.41 242.35 se 981.18 211.01 ne 980.52 196.96 nw 815.05 227.79; tcn sw 1017.55 480.75 ne 1212.5 461.83 nw 1010.48 457.63
        edges: floor.n 1448.7 275.64 1270.33 270.46 1089.32 265.7 906.55 261.38 722.95 257.52; floor.e 1822.85 685.83 1728.63 560.06 1652.17 458.96 1589.06 376.13 1536.2 307.14
        edges: floor.w 594.24 293.09 549.32 383.41 492.33 499.2 417.77 652.47 316.57 863.65; ramp.n 1333.95 236.43 1269.22 196.34 1200.32 153.89
        edges: ramp.s 1208.21 173.23 1277.92 215.45 1343.35 255.26
        tubes: tcg_nw 693.78 296.05 686.35 259.5 679.38 224.88; tcg_sw 662.33 400.59 648.28 343.43 633.05 280.65; tcg_se 807.16 406.54 803.61 374.63 799.53 337.7; tcg_ne 823.79 313 821.58 290.3 818.33 256.7
        tubes: tcg_top_s 649.68 270.12 724.87 299.19 782.92 321.66; tcg_mid_n 695.39 247.82 749.65 248.44 799.95 249.06; tcg_mid_s 661.98 338.45 722.99 338.95 784.02 339.49; lbg_se 1520.73 444.46 1547.51 392.18 1580.42 327.53
        tubes: lbg_ne 1470.49 322.61 1485.14 288.08 1502.94 245.95; lbg_sw 1382.59 435.45 1398.13 392.29 1407.91 365.11; lbg_mid_e 1560.35 342.82 1540.55 315.86 1514.29 280.19; lbg_low_e 1541.07 376.48 1511.18 332.73 1490.25 302.23
        tubes: lzg_nw 535.67 816.39 508.59 763.9 478.8 705.81; lzg_sw 482.82 1047.32 434.13 988.24 387.78 931.73; lzg_ne 712.49 826.09 705.4 802.25 697.88 776.87; lzg_top_w 457.85 710.89 424.32 795.58 385.89 893.05
        tubes: lzg_r2 485.59 759.06 457.46 835.45 421.98 932.28; lzg_r3 508.27 799.58 479.94 882.68 450.67 969.01; lzg_n 533.95 767.61 606.31 768.11 678.91 768.54; lz_pl 731.01 851.32 775.53 848.49 824.53 845.28
        tubes: ssg_s 697.8 630.69 684.42 565.17 672.14 505.83; ssg_n 721.14 524.04 707.42 432.52 702.82 402.49; ssg_top 670.52 485.1 680.1 453.79 686.8 432; ssg_r2 682.61 544.69 693.11 509.99 709.57 456.55
        tubes: ssg_r3 694.85 582.49 700.62 558.72 715.02 499.69; ss_lt 682.91 622.49 740.33 622.98 791.87 623.41; flw_s 660.42 967.74 645.18 931.42 631.71 899.38; fle_n 1715.46 894.7 1742.75 870.83 1768.45 848.22
        tubes: fle_s 1719.55 960.19 1761.62 927.25 1800.83 896.25; fle_top 1807.73 877.61 1797.32 861.85 1787.15 846.51; br_w 675.92 1030.6 674.67 1046.29 673.56 1060.37; br_e 1713.48 983.65 1723.75 1019.55 1734.18 1056.27
        tubes: tc_ltb 820.37 346.46 858.07 382.36 895.73 418.24; lb_rtb 1383.06 405.6 1347.77 431.08 1322.51 449.32; lad_w 1008.75 238.89 1010.37 352.82 1011.1 404.62; lad_e 1189.81 275.49 1197.29 382.61 1199.82 419.53
        tubes: tcg_bar1 719.28 221.1 720.23 231.82 721.34 244.4; tcg_bar2 759.95 222.47 760.5 231.92 761.04 241.31; tcg_brace 682.45 242.39 671.22 229.31 667.34 224.77; lbg_s 1424.97 358.06 1482.7 359.65 1547.89 361.49
        tubes: lbg_w 1404.97 347.43 1387.07 313.97 1370.55 283.14; lbg_st 1399.98 315.3 1403.71 305.55 1407.48 295.65; lbg_n 1484.28 256.15 1446.77 274.47 1415.31 289.83; lb_strut 1357.66 430.42 1365.04 438.17 1372.26 445.75
        tubes: mtw_c 984.43 296.14 993.33 296.35 1002.23 296.55; mte_r1 1201.09 277.1 1183.59 228.04 1178.27 213.19; mte_r2 1192.22 281.24 1182.84 252.71 1172.51 221.21; rtm 1230.02 490.58 1241.98 446.61 1251.38 411.94
        tubes: rt_rail 1252.36 456.33 1295.86 456.46 1339.21 456.6; rt_rail_e 1326.86 534.04 1340.1 495.65 1350.77 464.76; rt_rail_w 1226.19 505.46 1233.23 477.1 1237.11 461.5; slm 1425.18 691.88 1457.03 630.57 1474.88 596.2
        tubes: rgw1 1598.46 543.39 1660.01 641.71 1711.89 725.3; rgw2 1585.13 591.88 1634.71 678.69 1681.08 760.32; rgw3 1551.46 613.09 1615.8 734.64 1644.21 788.65; rge 1622.57 560.11 1682.3 654.07 1731.31 731.94
        tubes: bnw_n 1592.54 636.51 1608.63 613.36 1623.64 591.69; bnw_s 1608.61 663.31 1629.22 635.53 1657.13 597.72; bne_n 1818.53 640.04 1837.33 620.66 1861.04 596.07; bne_s 1843.95 661.8 1868.97 638.32 1907.47 601.79
        tubes: bne_c 1871.33 625.3 1864.86 617.79 1857.14 608.83; sl_foot 1436.72 730.82 1479.61 731.75 1522.43 732.65
        """,
    "s332.00": """
        corners: bay_beam sw 1163.95 273.57 se 1314.03 271.43 ne 1305.11 255.77 nw 1157.59 257.09; fl_C sw 1034.33 1015.34 se 1318.01 994.12 ne 1299.92 935.69 nw 1026.9 954.89
        corners: fl_L se 1032.96 1002.07 ne 1024.9 941.82; fl_R sw 1330.78 979.98 ne 1701 892.28 nw 1310.85 920.69
        corners: lbay sw 1359.28 417.4 se 1482.88 415.08 ne 1412.74 314.87 nw 1303.82 315.82; lt sw 726.57 717.21 se 918.07 708.09 ne 914.14 638.21 nw 733.79 645.55
        corners: lt_plank nw 789.3 714.62; ltb sw 825.87 513.09 se 954.87 511.09 nw 832.09 438.29
        corners: lzb ne 638.11 886.87 nw 435.14 901.34; mt_E sw 1124.11 231.14 se 1157.02 230.9 ne 1112.55 139.44 nw 1085.93 140.04
        corners: mt_W sw 905.81 232.86 se 939.81 232.56 ne 925.05 140.04 nw 896.45 140.94; plank sw 1348.84 585.04 se 1376.04 577.11 ne 1319.14 483.92 nw 1289.92 486.82
        corners: rg sw 1731.81 699.48 se 1784.27 698.67 ne 1609.63 477.41 nw 1569.04 478.82; rt sw 1641.94 893.47 se 1849.15 883.67 ne 1780.88 793.93 nw 1589.38 803.87
        corners: rtb sw 1171.28 506.37 se 1291.45 502.75 ne 1262.4 430.8 nw 1150.28 431.45; sl sw 1411.19 706.96 se 1580.49 700.21 ne 1539.83 631.45 nw 1380.26 637.1
        corners: sl_w sw 1405.53 647.24 se 1440.64 646.49 ne 1406.4 576.31 nw 1373.28 577.57; ss_N sw 313.96 503.85 nw 329.3 477.75
        corners: ss_S sw 233.5 653.12 se 575.44 645.17 ne 584.69 613.99 nw 254.01 619.1; tc sw 577.34 408.84 se 708.7 403.86 ne 727.92 303.2 nw 609.54 306.06
        corners: tcc sw 726.09 260.99 se 907.28 221.35 ne 905.03 206.89 nw 729.7 245.15; tcn sw 954.78 503.76 se 1172.37 498.41 ne 1164.9 474.92 nw 952.61 479.1
        edges: floor.n 1400.68 268.79 1202.56 272.52 998.86 276.61 789.95 281.06 576.32 285.89; floor.e 1841.91 718.76 1723.65 576.81 1630.16 465.11 1554.51 375.05 1492.1 300.95
        edges: floor.w 492.1 324.65 448.11 414.97 393.19 529.39 322.53 678.75 228.14 881.26; ramp.n 1279.37 235.35 1209.59 195.78 1135.22 153.73
        edges: ramp.s 1144.07 173.75 1218.77 215.09 1288.84 253.96
        tubes: tcg_nw 601.48 322.56 593.98 293.9 581.73 246.62; tcg_sw 570.05 434.55 552.66 373.72 533.83 307.21; tcg_se 728.83 437.02 723.22 401.01 718.28 369.14; tcg_ne 742.46 335.1 739.63 314.75 734.22 275.69
        tubes: tcg_top_s 556.34 296.19 628.75 321.19 698.15 345.15; tcg_mid_n 601.1 270.48 657.76 269.46 714.08 268.46; tcg_mid_s 567.56 368.31 635.28 366.42 702.59 364.57; lbg_se 1482.71 442.42 1506.72 385.56 1536.78 313.96
        tubes: lbg_ne 1424.06 320.61 1435.78 287.02 1452.67 238.38; lbg_sw 1337.26 444.76 1352.04 393.31 1360.35 364.41; lbg_mid_e 1515.86 333.66 1493.88 305.97 1456.21 258.5; lbg_low_e 1498.52 369.78 1466.77 327.57 1442.3 295.14
        tubes: lzg_nw 446.12 890.7 411.51 826.26 379.27 766.05; lzg_sw 320.62 1068.45 293.98 1035.22 275.02 1011.62; lzg_ne 646.27 899.79 636.07 865.07 626.97 834.25; lzg_top_w 357.79 770.35 321.85 863.94 280.35 972.65
        tubes: lzg_r2 389.36 824 357.9 912.59 319.06 1022.78; lzg_r3 415.78 867.64 389.42 948.47 357.16 1048.12; lzg_n 441.53 833.68 522.43 828.98 602.91 824.25; lz_pl 663.57 914.36 712.19 906.53 765.28 897.92
        tubes: ssg_s 618.97 678.81 602.41 608.67 586.51 542.36; ssg_n 632.76 539.74 622.32 471.57 617.64 441.97; ssg_top 584.13 521.89 592.57 490.59 598.48 468.72; ssg_r2 600.55 585.09 608.07 553.44 615.27 523.3
        tubes: ssg_r3 614.23 625.78 619.91 601.18 632.63 546.61; ss_lt 598.72 670.56 662.49 667.61 721.03 664.89; flw_s 587.7 1035.11 573.42 1001.02 557.69 963.69; fle_n 1701.76 893.91 1726.87 865.57 1750.59 838.72
        tubes: fle_s 1713.1 961.24 1750.21 922.78 1782.94 888.69; fle_top 1791.12 866.3 1779.76 850.77 1768.68 835.66; br_e 1707.76 987.52 1719.78 1021.28 1732.04 1055.83; tc_ltb 740.24 370.65 781.8 406.62 823.27 442.5
        tubes: lb_rtb 1337.68 407.65 1303.85 435.07 1279.53 454.77; lad_w 937.93 281.69 943.43 368.46 947.14 427.15; lad_e 1131.42 305.06 1142.12 393.76 1146.41 429.56; tcg_bar2 669.64 242.4 670.68 251.92 671.72 261.39
        tubes: lbg_s 1377.4 356.25 1438.68 355.35 1503.33 354.41; lbg_w 1357.04 347.83 1336.72 313.23 1318.04 281.37; lbg_st 1351.16 314.27 1354.39 303.92 1357.65 293.44; lbg_n 1435.55 248.5 1399.15 268.33 1365.14 286.86
        tubes: lb_strut 1312.11 435.12 1319.9 442.55 1327.54 449.83; lzg_up 384.2 958.5 373.53 940.77 366.78 929.56; mtw_c 912.2 311.76 922.63 311.49 933.05 311.21; mte_c 1121.85 294.93 1126.59 294.79 1139.44 294.42
        tubes: rtm 1181.65 499.24 1191.23 452.62 1198.38 417.65; rt_rail 1201.94 465.84 1245.75 463.93 1295.13 461.77; rt_rail_e 1285.49 543.49 1298.9 493.63 1305.46 469.3; rt_rail_w 1180.79 503.6 1183.72 487.57 1186.73 471.15
        tubes: slm 1393.58 705.23 1424.38 629.66 1438.1 596.05; rgw1 1563.74 537.38 1632.38 636.32 1688.9 718.11; rgw2 1557.52 594.54 1610.03 676.85 1661.33 757.36; rgw3 1521.86 613.73 1595.15 736.64 1626.39 789.17
        tubes: rge 1591.21 555.59 1656.23 647.91 1717.76 735.71; bnw_n 1566.18 637.07 1580.05 612.49 1596.6 583.05; bnw_s 1584.09 664.08 1602.51 633.47 1628.23 590.54; bne_n 1797.12 629.14 1811.31 611.05 1828.42 589.18
        tubes: bne_s 1822.25 652.39 1838.32 633.2 1857.51 610.21; bne_c 1848.36 610.3 1841.41 603.01 1833.13 594.31; sl_foot 1410.6 743.77 1455.95 742.28 1501.12 740.78
        """,
    "s427.32": """
        corners: bn ne 1454.4 149.54; fl_C ne 864.22 988.7
        corners: fl_R sw 919.08 1019.52 se 1389.93 755.01 nw 870.53 959.55; lbay sw 691.25 214.99 se 875.24 155.02 ne 719.36 21.98 nw 545.4 69.54
        corners: lt se 134.2 926.36; plank sw 758.88 472.55 se 802.77 451.98 ne 665.88 338.17 nw 622.43 356.73
        corners: rg sw 1288.1 445.65 se 1345.95 421.32 ne 1060.37 196.62 nw 1007.19 216.14; rt se 1497.52 629.88 ne 1395.51 549.26 nw 1179.53 654.36
        corners: rtb sw 445.56 449.54 se 636.99 381.52 ne 547.67 281.4 nw 359.03 338.19; sl sw 914.43 619.52 se 1134.98 522.99 ne 1052.2 448.86 nw 837.99 536.1
        corners: sl_w sw 869.61 532.85 se 917.93 512.57 ne 839.31 432.22 nw 792.32 451.14; tcn se 439.56 437.4 ne 412.02 402.57
        edges: floor.e 1840.87 699.75 1530.27 480.01 1285.22 303.85 1083.78 157.03 913.22 31.32
        tubes: lbg_se 890.19 200.05 890.62 122.7 891.04 36.5; lbg_ne 739.43 34.72 738.63 23.77 737.82 12.73; lbg_sw 674.6 252.83 667.7 185.27 662.11 130.7; lbg_mid_e 881.36 18.9 876.65 14.9 870.72 9.87
        tubes: lbg_low_e 873.62 80.25 826.71 41.3 791.71 12.19; fle_n 1336.8 707.57 1345.78 661.86 1355.15 614.37; fle_s 1377.86 788 1393.68 714.89 1407.89 649.78; fle_top 1404.78 627.71 1389.02 614.37 1373.54 601.25
        tubes: br_e 1392.73 842.51 1463.24 939.86 1537.14 1041.67; lb_rtb 654.87 206.21 619.74 264.21 593.5 307.38; lad_e 252.08 157.65 322.32 284.07 353.81 341.15; lbg_s 683.28 108.58 774.33 81.17 868.82 52.41
        tubes: lbg_w 644.12 101.63 596.99 56.25 553.36 14.16; lbg_st 620.96 47.16 619.37 29.52 617.75 11.65; lb_strut 629.91 263.92 647.41 272.57 664.47 281; mte_r1 202.53 46.29 185.57 28.74 179.75 22.73
        tubes: mte_r2 161.07 24.78 156.17 18.89 152.46 14.42; rtm 459.2 441.87 442.19 344.35 432.63 290.25; rt_rail 469.37 367.09 538.62 342.4 614.37 315.24; rt_rail_e 650.76 446.33 639.18 346.63 636.28 321.72
        tubes: slm 887.97 601.65 885.69 494.01 884.6 441.09; rgw1 1032.54 302.43 1171.04 420.34 1255.7 492.05; rgw2 1048.07 381.39 1160.04 481.39 1245.36 557.23; rgw3 1022.26 432.63 1160.88 560.16 1222.3 616.55
        tubes: rge 1083.53 320.43 1199.8 418.62 1299.5 502.43; bnw_n 1091.51 445.05 1095.86 398 1101.55 336.32; bnw_s 1126.01 474.36 1131.43 420.65 1138.72 348.54; bne_n 1372.62 331.68 1383.4 254.13 1386.16 234.7
        tubes: bne_s 1405.21 348.18 1416.13 296.36 1430.98 226.24; bne_c 1410.25 280 1405.77 277.07 1383.91 262.76; sl_foot 933.12 675.65 983.9 653.43 1033.57 631.72
        """,
    "s437.98": """
        tubes: br_e 971.58 427.87 918.61 447.41 790.03 494.85; rgw1 1664.91 414.34 1584.9 407.16 1264.15 378.94; rgw2 1657.1 553.01 1423.1 516.22 1239.63 487.44; rgw3 1729.84 722.97 1424.86 653.5 1227.14 608.36
        tubes: rge 1676.21 506.53 1449.17 476.3 1205.77 443.79; sl_foot 1498.19 685.16 1492.96 694.56 1464.56 744.83
        """,
    "s469.64": """
        tubes: tcg_nw 317.59 849.04 316.45 728.04 315.64 532.32; tcg_sw 875.39 876.3 875.11 779.81 874.67 579.93; tcg_se 602.01 713.84 603.16 666.04 604.85 598.55; tcg_mid_s 852.92 635.4 742.03 625.81 632.15 616
        tubes: ssg_s 1135.37 727.37 1134.24 678.81 1130.44 519.62; ssg_n 994.8 769.39 993.07 703.77 989.81 580.51; ssg_r2 1120.69 565.67 1066.87 570.91 1010.47 576.16; ssg_r3 1121.98 660.83 1096.28 665.5 1005.89 681.71
        tubes: tcg_bar2 128.8 531.72 134.98 548.24 156.18 604.96
        """,
    "s472.34": """
        corners: bay_beam sw 1378.15 32.29 se 1525.01 43.68 ne 1520.03 26.31 nw 1375.3 15.14; fl_C sw 1172.88 622.06 se 1390.46 643.49 ne 1384.72 600.46 nw 1171.7 579.13
        corners: fl_L se 1172.36 610.76 ne 1171.52 567.84; fl_R sw 1401.89 628.2 se 1735.77 659.47 nw 1396.29 589.61
        corners: lbay sw 1534.33 194.11 se 1656.82 205.43 ne 1615.82 98.59 nw 1504.86 88.73; lt sw 955.19 374.56 se 1107.12 388.48 ne 1109.47 333.44 nw 963.88 319.71
        corners: lt_plank sw 983.05 550.06 se 1026.17 554.25 nw 1005.38 378.56; ltb sw 1045.22 221.38 se 1150.51 232.69 ne 1154.4 165.88 nw 1054.44 156.78
        corners: lzb sw 693.53 607.77 se 854.86 622.23 ne 877.9 491.2 nw 729.59 478.86; plank sw 1487.17 339.5 se 1514.51 338.17 ne 1481.59 249.47 nw 1454.23 248.59
        corners: rg sw 1800.19 472.9 se 1847.98 478.2 ne 1757.14 272.46 nw 1716.7 269.3; rt se 1852.33 635.36 ne 1821.65 562.16 nw 1650.02 545.16
        corners: rtb sw 1345.92 253.66 se 1452.51 264.29 ne 1439.57 195.25; sl sw 1518.03 451.38 se 1670.76 468.04 ne 1651.63 406.79 nw 1505.29 391.23
        corners: sl_w sw 1524.65 396.72 se 1556.42 400.99 ne 1541.16 338.76 nw 1510.87 335.94; ss_N sw 631.95 164.51 nw 642.05 144.13
        corners: ss_S sw 581.61 277.08 se 837.35 303.1 ne 844.9 278.8 nw 593.56 253.02; tc sw 835.05 105.46 se 948.32 113.24 ne 965.38 19.99 nw 863.62 12.54
        corners: tcn sw 1151.04 226.57 se 1344.77 246.44 ne 1342.4 224.83 nw 1151.54 205
        edges: floor.n 1616.42 52.22 1482.93 40.87 1350.44 29.82 1219.12 19.07 1089.1 8.64; floor.s 541.54 891.49 856.82 930.56 1182.09 969.91 1515.41 1009.21 1854.42 1048.11
        edges: floor.e 1899.93 487.33 1838.94 364.1 1786.86 259.85 1741.9 170.62 1702.7 93.43; floor.w 740.88 50.07 697.3 154.54 644.17 282.67 577.99 443.27 493.44 649.96
        tubes: tcg_nw 855.01 39.18 854.08 28.87 852.79 14.5; tcg_sw 826.93 132.03 819.9 78.71 812.35 20.08; tcg_se 960.67 145.93 960.83 118.47 961.08 81.31; tcg_ne 977.58 57.86 977.47 39.5 977.34 10.83
        tubes: tcg_top_s 863.83 15.05 906.35 36.58 949.43 58.4; tcg_mid_s 831.65 67.23 888.39 71.66 945.46 76.15; lbg_se 1649.71 232.32 1689.06 177.34 1736.47 110.78; lbg_ne 1625.4 104.81 1648.05 68.07 1677.66 19.87
        tubes: lbg_sw 1511.37 211.32 1532.89 170.31 1547.94 141.68; lbg_mid_e 1712.92 125.84 1701.61 100.31 1675.61 41.6; lbg_low_e 1684.31 160.55 1665.84 116.68 1651.53 82.8; lzg_nw 736.38 471.94 723.62 422.89 709.74 369.46
        tubes: lzg_sw 690.19 609.67 674.9 568.24 657.43 521.15; lzg_ne 881.56 512.24 878.89 480.09 876.36 449.36; lzg_top_w 696.4 372.53 678.04 430.64 658.07 493.83; lzg_r2 710.63 415.02 695.18 465.17 674.88 531.11
        tubes: lzg_r3 721.82 452.92 704.44 511.29 688.05 566.5; lzg_n 741.4 427.57 800.94 432.67 860.95 437.81; lz_pl 893.65 517.4 932.86 513.96 975.49 510.23; ssg_s 862.96 338.15 860.08 281.22 856.84 221.23
        tubes: ssg_n 881.93 248.4 880.81 181.18 879.8 132.13; ssg_top 856.56 201.8 863 176.41 868.7 154; ssg_r2 859.18 261.02 867.21 228.93 880.34 176.8; ssg_r3 862.04 303.56 869.49 271.41 881.3 220.68
        tubes: ss_lt 853.44 326.74 904.97 331.3 950.87 335.37; flw_s 844.57 575.56 840.88 548.26 837.18 520.95; fle_n 1719.2 621.93 1745.47 601.06 1773.52 578.74; fle_s 1713.29 671.79 1748.29 645.72 1790.23 614.43
        tubes: fle_top 1798.26 601.54 1794.43 590.73 1790.67 580.09; br_w 853.57 675.07 841.66 782.06 829.35 893.22; br_e 1702.56 714.71 1709.17 849.83 1715.68 991.52; tc_ltb 975.66 79.74 1010.5 120.03 1044.96 159.91
        tubes: lb_rtb 1517.69 181.13 1480.43 203.32 1455.78 218.01; lad_w 1164.6 40.77 1157.51 121.58 1154.27 158.5; lad_e 1343.12 36.76 1335.34 148.84 1332.9 183.71; lbg_s 1567.46 135.52 1626.87 140.6 1692.33 146.24
        tubes: lbg_w 1549.09 125.67 1537.83 89.38 1527.26 55.3; lbg_st 1552.66 91.61 1558.29 81.37 1564.01 70.95; lbg_n 1646.41 34.01 1610.16 49.26 1573.17 64.84; lb_strut 1485.94 206.26 1491.48 214.16 1496.92 221.92
        tubes: lzg_up 705.6 509.18 700.51 493.4 697.13 482.92; mtw_c 1137.31 45.98 1144.95 46.82 1152.59 47.65; mte_r1 1354.72 42.09 1352.81 33.36 1350.26 21.81; mte_r2 1350.16 65.53 1344.7 41.13 1342.87 32.99
        tubes: rtm 1353.59 248.97 1369.55 209.85 1384.26 173.81; rt_rail 1379.64 219.02 1418.48 222.12 1463.35 225.71; rt_rail_e 1431.84 299.98 1450.55 269.86 1471.46 235.79; rt_rail_w 1340.06 282.07 1357.4 238.99 1363.38 224.15
        tubes: slm 1517.43 424.7 1547.05 379.27 1564.15 353.18; rgw1 1697.07 323.94 1733.22 419.3 1758.94 487.46; rgw2 1674.38 368.32 1702.9 452.35 1725.29 518.44; rgw3 1640.04 390.37 1673.06 495.7 1686.55 538.94
        tubes: rge 1720.05 347.06 1752.7 432.24 1781.3 507.29; bnw_n 1675.64 415.95 1694.8 394.55 1718.97 367.51; bnw_s 1685.14 440.5 1710.76 413.03 1743.75 377.57; bne_n 1895.06 443.51 1902.76 436.3 1910.59 428.97
        tubes: sl_foot 1509.65 484.22 1549.37 489.01 1589.26 493.82
        """,
    "s485.78": """
        tubes: lzg_nw 485.03 1013.37 484.48 859.05 483.53 647.91; lzg_ne 524.86 968.93 523.3 839.49 521.63 707.83; lz_pl 604.89 827.37 622.88 783.68 656.98 701.18; br_w 975.26 726.54 1374.31 886.02 1481.4 928.93
        tubes: sl_foot 412.64 752.75 418.88 746.84 424.8 741.19
        """,
    "s510.62": """
        corners: bay_beam sw 1218.7 511.02 se 1465.15 493.81 ne 1446.73 467.61 nw 1206.14 484.38; lbay sw 1566.85 732.11 se 1785.36 718.22 ne 1641.72 551.34 nw 1455.23 562.53
        corners: ltb sw 692.57 947.71 se 904.42 930.06 ne 885.25 799.42 nw 689.76 814.98; mt_E sw 1148.91 447.42 se 1199.8 444.21 ne 1112.66 292.2 nw 1068.85 295.49
        corners: mt_W sw 793.41 463.98 se 845.69 460.84 ne 803.65 306.75 nw 757.96 309.44; plank sw 1586.02 1022.41 se 1640.11 1014.92 ne 1515.17 851.95 nw 1466.02 858.82
        corners: rtb sw 1271 901.27 se 1473 885.69; sl_w ne 1688.13 1007.22 nw 1629.55 1011.7
        corners: tc sw 221.76 791.39 se 466.38 767.67 ne 478.59 589.22 nw 267.05 603.2; tcc sw 486.71 522.5 se 790.24 448.08 ne 784.36 422.51 nw 487.45 495.3
        corners: tcn sw 905.46 917.18 se 1268.35 887.65 ne 1251.57 846.78 nw 898.39 874.18
        edges: floor.n 1611.33 469.55 1276.43 492.86 935.94 516.3 578.01 540.63 187.18 566.86; ramp.n 1399.78 428.39 1278.3 372.49 1151.51 313.61
        edges: ramp.s 1169.51 346.9 1300.1 405.89 1425.2 461.87
        tubes: tcg_nw 251.32 645.54 236.07 573.4 219.88 498.25; tcg_sw 205.99 840.37 180.98 731.71 153.68 616.32; tcg_se 498.81 822.11 493.14 776.93 485 712.94; tcg_ne 508.09 646.9 504.69 619.96 494.43 539.81
        tubes: tcg_top_s 179.98 596.02 329.62 636.75 448.38 669.44; tcg_mid_n 252.23 544.86 366.53 538.51 465.96 532.97; tcg_mid_s 209.89 721.23 332.66 711.68 451.31 702.58; lbg_se 1791.89 762.84 1818.11 667.35 1852.14 546.76
        tubes: lbg_ne 1661.41 557.81 1677 490.9 1695.34 413.46; lbg_sw 1539.9 764.29 1551.91 694.31 1560.39 645.92; lbg_low_e 1796.6 636.74 1731.72 566.53 1688.03 519.02; ssg_s 299.16 1062.99 296.92 1042.15 294.62 1021.1
        tubes: ssg_n 347.63 1007.09 338.31 911.16 330.5 836.35; ssg_top 294.27 1001.39 313.46 888.85 317.77 863.11; ssg_r2 317.69 1055 328.98 992.03 341.32 923.25; ssg_r3 346.25 1023.27 346.92 1015.02 347.59 1006.85
        tubes: tc_ltb 510.37 697.56 591.07 760 671.47 822.69; lb_rtb 1532.35 715.84 1477.36 766.83 1436.93 804.54; lad_w 846.64 502.93 870.37 698.34 880.37 781.52; lad_e 1159.94 515.1 1202.59 719.83 1213.92 773.61
        tubes: tcg_bar1 299.75 485.82 303.32 512.01 305.79 530.31; tcg_bar2 379.64 481.53 381.92 502.83 384.18 524.08; tcg_brace 216.54 525.14 208.79 515.11 193.76 495.69; lbg_s 1588.14 630.7 1693.44 623.9 1805.21 616.8
        tubes: lbg_w 1550.3 617.97 1508.22 558.33 1473.1 508.15; lbg_st 1534.59 556.97 1538.01 540.02 1541.48 522.92; lbg_n 1657.7 447.99 1595.1 485.77 1552.65 511.46; lb_strut 1492.79 765.46 1508.28 777.8 1523.56 789.97
        tubes: mtw_c 806.18 590.53 821.09 589.8 835.95 589.07; mte_c 1149.73 546.84 1156.58 546.17 1181.71 543.71; mte_r1 1179.17 522.27 1139.55 443.72 1124.36 413.52; mte_r2 1180.11 555.32 1132.64 461.79 1116.23 429.4
        tubes: rtm 1287.27 893.68 1298.62 800.61 1304.76 750.96; rt_rail 1318.23 830.77 1393.6 823.66 1468.84 816.71; rt_rail_e 1469.79 958.49 1474.53 926.85 1489.44 829.55; slm 1740.57 1065.39 1744.27 1049.19 1748.03 1032.86
        tubes: rgw3 1900.37 1055.75 1903.55 1060.65 1906.75 1065.59
        """,
}

# Two pictures that the fit does not see, read by eye only, without the model drawn in: with the arena held, their cameras are found from their other readings.
ASIDE = {
    "s246.54": """
        corners: lt.nw 304.7 880.6; lt.se 550.7 878.3; ltb.ne 502.7 581.2; ltb.sw 379.5 703.6; fl_R.nw 1009 956.4; rg.nw 1135.8 474
        corners: rg.se 1352.6 623.5; sl.se 1201.8 679.3; lbay.se 1053 430.6; mt_E.sw 642.7 319.2; mt_W.se 431 358; bn.ne 1427.3 453
        corners: rt.ne 1378 710; rt.se 1443.5 770
        feet: lt.sw 356.1 1045.7; ltb.sw 401.9 759.1; rtb.se 897 619.3; lbay.sw 937 509; mt_E.sw 666.7 472.1
        joints: lbg_ne.x,lbg_ne.y,lbg_ne.top 983.4 222.6; rtm.x,rtm.y,rtm.top 771.6 485.4; slm.x,slm.y,slm.top 1046 600.3
        joints: fle_s.x,fle_s.y,fle_s.top 1388.7 766
        """,
    "s508.56": """
        corners: lbay.ne 1297.1 543.5; rtb.se 476 453.1; ramp.sw 1230.7 264.5; lt.nw 372.4 351.7; lt.ne 327.5 367; plank.nw 428.8 383.6
        feet: lbay.ne 1274 683.5; rtb.se 490.5 571; rtb.ne 689.4 559; rg.nw 73.4 736; mt_W.se 917.3 453.6
        joints: tcg_se.x,tcg_es2.y,tcg_se.top 732 302.5; rtm.x,rtm.y,rtm.top 437 216; lbg_se.x,lbg_se.y,lbg_se.top 788 114.8
        joints: lbg_ne.x,lbg_ne.y,lbg_ne.top 1361.5 157; lzg_nw.x,lzg_nw.y,lzg_nw.top 217.4 228.2; lzg_sw.x,lzg_sw.y,lzg_sw.top 42.6 224.8
        joints: ssg_n.x,ssg_n.y,ssg_n.top 557.8 253.2; ssg_s.x,ssg_s.y,ssg_s.top 417.4 250.3; tcg_sw.x,tcg_es.y,tcg_sw.top 720.7 237.5
        joints: flw_s.x,flw_s.y,flw_s.top 7.5 243.7; lzg_ne.x,lzg_ne.y,lzg_ne.top 177.2 317.9
        """,
}

# PLACED after the fit, with the cameras held: what is seen less well, or from one side only (read by eye, but for the leg under the board to the north-east cage).
# hang.low-0.03 is the lowest point of a fitting whose middle is at hang.low.
PLACED = {
    "s018.36": """
        joints: ssg_s.x,ssg_s.y,ssg.low-0.03 1051.3 434.5; ssg_n.x,ssg_n.y,ssg.low-0.03 1110.3 263.5; flwl_s.x,flwl_s.y,foot.z 992.4 1018
        joints: flwl_n.x,flwl_n.y,foot.z 1013.2 954.7; flw_s.x,flw_s.y,flw.low-0.03 956 918; ssg_s.x,ssg_s.y,ssg.hold 1058 333
        """,
    "s046.36": """
        joints: rt_rail.x2,rt_rail.y,hang.low-0.03 1457.4 659.4
        """,
    "s050.08": """
        joints: lzg_ne.x,lzg_ne.y,hang.low-0.03 1246.7 766; ssg_s.x,ssg_s.y,ssg.low-0.03 1035 864.5; ssg_n.x,ssg_n.y,ssg.low-0.03 753 944
        joints: ssg_n.x,ssg_n.y,ssg.hold 752 748
        """,
    "s073.40": """
        corners: bank.sw 239.1 978; bank.nw 594.1 112.6; bank.ne 1370.3 101.8; plate.nw 1078.3 940.5
        joints: flwl_s.x,flwl_s.y,foot.z 755.3 668.8; flwl_n.x,flwl_n.y,foot.z 759.7 643.8; mark_w.x,mark_w.y,plate.top 1123.2 1014.6
        joints: mark_e.x,mark_e.y,plate.top 1211.5 1006.7; bay_leg.x,bay_leg.y,foot.z 1206 193.4; rt_rail.x2,rt_rail.y,hang.low-0.03 1193.5 337.5
        tubes: bay_leg 1206.74 186.67 1212.41 161.83 1217.42 139.78
        """,
    "s128.52": """
        edges: bank.n 110.9 759.5 102.7 1014
        joints: tcg_ne.x,tcg_ne.y,hang.low-0.03 806.5 843.7; tcg_sw.x,tcg_sw.y,hang.low-0.03 1553.6 858.6
        """,
    "s205.66": """
        joints: lbg_sw.x,lbg_sw.y,hang.low-0.03 1554.6 696.5
        """,
    "s206.72": """
        corners: plate.nw 944.8 920.7; plate.sw 1014.4 1060.3
        joints: lbg_se.x,lbg_se.y,hang.low-0.03 953.7 187.3; lbg_sw.x,lbg_sw.y,hang.low-0.03 853.7 215.8; flel_s.x,flel_s.y,foot.z 1117.4 507.1
        joints: flel_n.x,flel_n.y,foot.z 1101.2 490.3; sll.x,sll_s.y,foot.z 1019 366
        tubes: bay_leg 794.91 143.73 791.52 116.78 788.23 90.51
        """,
    "s241.00": """
        corners: plate.nw 958.6 803; plate.ne 1220 818.5; plate.sw 914 1000.4; plate.se 1270 1028.6
        joints: mark_w.x,mark_w.y,plate.top 1002.2 893.7; mark_e.x,mark_e.y,plate.top 1179 905.5
        """,
    "s248.26": """
        joints: lbg_se.x,lbg_se.y,hang.low-0.03 340 965; lbg_ne.x,lbg_ne.y,hang.low-0.03 971 857.3; rl.x2,rl.y,foot.z 1133 695
        joints: rt_rail.x2,rt_rail.y,hang.low-0.03 95.9 732.4
        tubes: ramp_leg 1110 545.8
        """,
    "s285.44": """
        joints: lbg_se.x,lbg_se.y,hang.low-0.03 658 728.5; lbg_ne.x,lbg_ne.y,hang.low-0.03 1293 728; rl.x2,rl.y,foot.z 1510 595
        joints: rb.x1,rl.y,rb.z1 1508 495; rb.x2,rl.y,rb.z2 1560.6 495
        tubes: ramp_leg 1503.6 450.2
        """,
    "s289.54": """
        joints: flwl_s.x,flwl_s.y,foot.z 745.9 738.5; flwl_n.x,flwl_n.y,foot.z 745.9 712; flw_s.x,flw_s.y,flw.low-0.03 714.1 710.6
        joints: rt_rail.x2,rt_rail.y,hang.low-0.03 1101.5 336.5
        tubes: bay_leg 1086.96 176.39 1090.09 151.34 1092.86 129.2
        """,
    "s290.48": """
        tubes: bay_leg 1136.15 214.62 1140.27 190.04 1143.9 168.33
        """,
    "s331.60": """
        tubes: bay_leg 1334.39 343.74 1343.56 313.76 1352.02 286.13
        """,
    "s332.00": """
        joints: rt_rail.x2,rt_rail.y,hang.low-0.03 1283.5 569.7; rtm.x,rtm.y,rtm.end-0.03 1175.6 549.7
        tubes: bay_leg 1285.14 345.25 1292.95 312.83 1299.7 284.77
        """,
    "s427.32": """
        legs: rg.nw rgc_n.z 1008.1 369.5; rg.ne rgc_n.z 1050.9 358.1; rg.sw rgc_s.z 1270.9 598.1; rg.se rgc_s.z 1322.4 572.4
        joints: lbg_se.x,lbg_se.y,hang.low-0.03 892 222.3; lbg_sw.x,lbg_sw.y,hang.low-0.03 678.7 295; flel_s.x,flel_s.y,foot.z 1325.5 935.5
        joints: flel_n.x,flel_n.y,foot.z 1279 894.5; flel_s.x,flel_s.y,fle.low 1343.7 834.4; slm.x,slm.y,slm.end 886.9 635.2
        tubes: bay_leg 521.24 43.58 518.96 27.94 516.63 12.08
        """,
    "s437.98": """
        joints: sll.x,sll_s.y,foot.z 1469 740; sll.x,sll_n.y,foot.z 1687.5 800
        """,
    "s469.64": """
        edges: bank.w 1304.5 1007.2 1424.9 931.3 1543.1 847.2 1634 792.7
        joints: tcg_ne.x,tcg_ne.y,hang.low-0.03 94 954.6; tcg_sw.x,tcg_sw.y,hang.low-0.03 875.9 911.5
        """,
    "s472.34": """
        corners: bank.sw 302.2 902.7
        tubes: bay_leg 1479.4 117.71 1494.51 85.37 1507.98 56.54
        """,
    "s510.62": """
        joints: tcg_ne.x,tcg_ne.y,hang.low-0.03 511 658; tcg_sw.x,tcg_sw.y,hang.low-0.03 209.6 867.7; tcg_se.x,tcg_se.y,hang.low-0.03 503.4 836.9
        joints: rt_rail.x2,rt_rail.y,hang.low-0.03 1470.3 987; rt_rail.x1,rt_rail.y,hang.low-0.03 1275.5 1000.5; rtm.x,rtm.y,rtm.end-0.03 1286.2 974.7
        tubes: bay_leg 1427.49 615.82 1435.48 562.15 1442.7 514.48
        """,
}

READINGS = [r for table in (BY_EYE, BY_PROGRAM) for s, text in table.items() for r in read(s, text)]
LOOSE = [r for s, text in PLACED.items() for r in read(s, text)]
CHECKS = [r for s, text in ASIDE.items() for r in read(s, text)]
LAST_STAGE = True                                            # down to the minimum: views.py
