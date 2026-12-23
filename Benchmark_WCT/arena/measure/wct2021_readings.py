"""Readings for the arena of World Chase Tag's Backyard Flight Club, 2021, for views.py.

    python arena/measure/views.py arena/measure/wct2021_readings.py      # the fit again, a minute or less

SOURCE.  One video on World Chase Tag's channel, "[BYFC] - 1v1 Parkour Tag Finals" (youtu.be/hYAtiX-8p80, September 2021),
at 3840 x 2160.  The arena stood in a garden: the Quad's kit (dark boards on black tubes with clamp fittings) in a layout
of its own.  A picture is named by its second in the video: "s504.9" is the frame at 504.9 s.  A small camera on a pole
follows the players on every side, a good 3 m above the ground (16 pictures); a camera on a stand outside the south-west
corner films along the ground (6 pictures); one picture, s445.2, is taken at a man's height in the south-east corner.
The sharpest moments were chosen.  Two more pictures, s190.6 and s410.7, are kept out of the fit and check it (CHECKS).

FRAME.  Metres; x to the east, y to the north, z up; origin at the middle of the west one of the two square tables, whose
sides give the directions.  "North" is the side of the house, "south" that of the hedge; the garden's bearings are not
known.  z = 0 is the grass where the legs stand.

SCALE.  One length is taken from outside the pictures: the square table is 1.07 m wide.  The kit is that of the 12 m Quad,
whose drawings give its parts, and with this length the parts come out as drawn: the towers 2.18 x 0.33, 1.61 high (the
Quad's ridge 2.19 x 0.33, 1.62), the two tables with the globe 1.30 x 0.67 and 1.33 x 0.65, 0.81 and 0.84 high (1.28 x
0.70, 0.81), the platforms 0.53 to 0.61 high (0.60); the tubes 50 mm (48), and four men standing about 1.66 to 1.88 m.
The scale is good to about 2 per cent.

WHAT CHECKS IT.  The table in the east is free in the fit and comes out as the one in the west (1.06 x 1.06, 0.61 high).
Every picture's camera is fitted on its own: the one on the stand is found within 0.35 m of one place in all six, and the
one on the pole between 3.2 and 3.4 m above the ground in 15 of 16.  Parts built alike, read apart, come out alike: the
cages' four high posts 1.88 to 1.90 m, the rails half way up the west cage 0.93 or 0.94 m, the hoops at the two ends of
the row 1.77 and 1.79 m.  Two pictures that the fit never saw are foretold to 2.6 and 5.9 cm (median; worst 17 cm).
"""
SIZE, CAMERAS, READINGS, START, ROLL = {}, {}, [], {}, {}
FIXED = {"table_w.x": 0.0, "table_w.y": 0.0, "table_w.turn": 0.0, "table_w.long": 1.07,
         "arm.long": 2.20}                                   # its west end is hidden everywhere: it is taken to lie against the high beam
PIXEL = 9.0                                                  # of a picture 3840 pixels wide

# The boards: middle x, y, turn of the long side from east (radians), long, wide, heights of the top; first guesses.
# zn, zs, ze, zw: the top's height at the north, south, east or west end of a board that slopes.
GUESS = {
    "table_w": (0.00, 0.00, 0.00, 1.07, 1.07, {"top": 0.60}),  # the west one of the two square tables (Vite Ramen's print)
    "table_e": (2.97, 0.02, 0.01, 1.06, 1.05, {"top": 0.60}),  # the east one (Teenage Cancer Trust's print)
    "plank": (1.50, -0.26, 0.01, 1.92, 0.27, {"top": 0.58}),  # the board between the two tables
    "board": (1.48, 1.59, 0.00, 1.93, 0.41, {"zn": 1.14, "zs": 0.90}),  # the sloping board that hangs on the two rails
    "tower_w": (0.36, 3.59, 1.57, 2.14, 0.31, {"top": 1.58}),  # the west tower
    "tower_e": (2.56, 3.58, 1.58, 2.12, 0.33, {"top": 1.58}),  # the east tower
    "ramp_w": (-0.69, 3.00, 0.06, 1.74, 0.39, {"ze": 1.55, "zw": 1.26}),  # the board from the west cage up to the west tower
    "ramp_e": (3.90, 4.25, -0.05, 2.34, 0.41, {"ze": 0.50, "zw": 1.51}),  # the board from the east tower down to the east
    "shelf": (3.62, 2.56, 0.05, 1.57, 0.26, {"top": 1.20}),  # the lower board beside the east tower
    "deck_w": (-2.37, 2.32, 1.55, 1.87, 1.21, {"top": 0.54}),  # the platform in the west cage (WCT's print)
    "deck_e": (5.13, 1.72, 1.60, 1.83, 1.28, {"top": 0.55}),  # the platform in the east cage
    "beam_s": (3.61, -1.28, 1.76, 1.21, 0.25, {"zn": 0.93, "zs": 0.94}),  # the beam from the east table to the south
    "stool": (3.89, -2.31, 1.66, 0.75, 0.25, {"top": 1.10}),  # the high short board south of it
    "deck_s": (4.67, -2.24, 0.09, 1.27, 0.72, {"top": 0.44}),  # the low platform under the high beam's ladder
    "high": (5.52, -2.61, 1.65, 2.27, 0.31, {"top": 1.68}),  # the high beam with rails under it
    "arm": (7.15, -1.98, 0.02, 1.58, 0.25, {"ze": 1.20, "zw": 1.24}),  # the board from the high beam to the east
    "table_s": (5.26, -4.13, 0.08, 1.29, 0.56, {"top": 0.84}),  # the table by the hedge (WCT's globe)
    "hedge_e": (3.57, -4.97, 0.08, 2.25, 0.32, {"top": 1.01}),  # the row along the hedge, east
    "hedge_m": (1.61, -5.11, 0.09, 1.59, 0.28, {"top": 0.86}),  # the row along the hedge, middle, lower
    "hedge_w": (-0.28, -5.22, 0.06, 2.16, 0.32, {"top": 1.03}),  # the row along the hedge, west
    "link": (-0.38, -4.11, 1.63, 1.88, 0.33, {"zn": 0.85, "zs": 1.05}),  # the board from the row to the middle table
    "table_m": (-0.44, -2.84, 0.06, 1.30, 0.67, {"top": 0.82}),  # the table in the south-west (WCT's globe)
    "deck_sw": (-2.10, -4.99, 0.10, 1.24, 1.21, {"top": 0.61}),  # the platform with the light tube frame
    "bar_s": (-3.43, -2.53, 0.05, 2.29, 0.30, {"ze": 0.93, "zw": 0.88}),  # the south one of the two parallel boards in the west
    "bar_n": (-3.57, -0.93, 0.05, 2.46, 0.29, {"ze": 0.86, "zw": 0.77}),  # the north one
}
NORTHWARD = {"tower_w", "tower_e", "deck_w", "deck_e", "beam_s", "stool", "high", "link"}      # boards whose long side runs from south to north
BOARDS = {b: tuple(f"{b}.{n}" for n in ("x", "y", "turn", "long", "wide")) for b in GUESS}
for b, (*plan, tops) in GUESS.items():
    START.update({f"{b}.{n}": v for n, v in zip(("x", "y", "turn", "long", "wide"), plan)})
    START.update({f"{b}.{n}": v for n, v in tops.items()})

# The pictures: place of the camera, yaw, pitch down, roll (radians), focal length in pixels; first guesses.
PICTURES = {
    "s49.7": (1.28, -0.82, 3.30, -0.95, 0.91, -0.02, 1224),
    "s105.6": (5.81, -1.76, 4.58, 0.30, 0.77, -0.50, 3323),
    "s185.0": (0.42, -1.04, 3.37, -1.93, 1.05, -0.05, 1178),
    "s187.4": (2.25, -0.47, 3.32, -2.47, 0.55, -0.01, 1610),
    "s189.0": (2.25, -0.58, 3.27, -2.50, 0.42, -0.02, 2407),
    "s269.8": (-3.02, -2.01, 3.39, -0.00, 0.63, -0.03, 2624),
    "s302.2": (-1.96, -1.55, 3.35, -0.12, 0.48, -0.02, 3057),
    "s305.8": (0.39, -0.45, 3.13, 0.07, 0.50, -0.03, 3101),
    "s444.0": (4.82, 0.42, 3.11, 0.25, 1.08, -0.02, 977),
    "s445.2": (6.80, -4.60, 1.65, -2.07, 0.18, -0.04, 1332),
    "s453.8": (2.77, -0.56, 3.28, -0.12, 0.73, -0.04, 1133),
    "s504.9": (-0.43, -1.19, 3.15, 0.46, 1.33, 0.05, 1081),
    "s545.0": (4.67, 0.27, 3.27, 2.93, 0.84, 0.00, 1389),
    "s545.5": (3.26, -0.09, 3.27, 2.84, 0.59, 0.00, 1895),
    "s546.2": (1.75, -0.46, 3.54, 2.73, 0.46, -0.01, 2992),
    "s581.4": (-0.62, -1.93, 3.97, -0.56, 0.56, 0.04, 3363),
    "s620.0": (-0.99, -1.24, 3.15, -0.02, 0.40, -0.01, 2942),
    "s6.0": (-4.26, -6.90, 2.73, 1.38, 0.26, 0.04, 7414),
    "s18.4": (-4.83, -7.19, 2.88, 0.75, 0.22, 0.01, 5200),
    "s20.0": (-4.56, -6.98, 2.73, 0.83, 0.43, 0.00, 3065),
    "s540.0": (-4.85, -7.14, 2.89, 1.29, 0.27, 0.02, 5076),
    "s549.0": (-4.65, -7.01, 2.75, 0.81, 0.44, -0.00, 3118),
    "s654.3": (-4.75, -7.09, 2.84, 0.69, 0.22, 0.01, 9858),
}
for s, guess in PICTURES.items():
    names = ("x", "y", "z", "yaw", "pitch", "roll", "focal")
    SIZE[s] = (3840, 2160)
    CAMERAS[s] = tuple(f"cam_{s}.{n}" for n in names)
    START.update({f"cam_{s}.{n}": v for n, v in zip(names, guess)})
    ROLL[f"cam_{s}.roll"] = 0.3 if guess[2] > 2.9 or guess[0] > -4 else 0.05      # a camera on a pole banks, one on a stand does not


def place(board, corner):
    """(a, b) on a board for a corner named by the compass, "sw"; for one letter, "s", a point somewhere on that edge."""
    ew = {"w": -1, "e": 1}.get(next((c for c in corner if c in "we"), ""), "?")
    ns = {"s": -1, "n": 1}.get(next((c for c in corner if c in "sn"), ""), "?")
    return (ns, ew if ew == "?" else -ew) if board in NORTHWARD else (ew, ns)


def on(picture, board, height, **pixels):
    """Corners and edge points of a board's top."""
    return [(picture, board, *place(board, c.rstrip("0123456789")), height, u, v) for c, (u, v) in pixels.items()]


def feet(picture, **pixels):
    """Where the middle of a leg meets the grass: the legs stand 3.5 cm inside the corners."""
    out = []
    for key, (u, v) in pixels.items():
        board, corner = key.rsplit("_", 1)
        long, wide = GUESS[board][3:5]
        a, b = place(board, corner)
        out.append((picture, board, a * (1 - 0.07 / long), b * (1 - 0.07 / wide), "0", u, v))
    return out


READINGS += [r for part in (
    on("s49.7", "table_w", "table_w.top", sw=(1601, 1236), se=(1836, 1560)),
    on("s49.7", "plank", "plank.top", s1=(1884, 1536), s2=(2328, 2148), n1=(1980, 1452), n2=(2532, 2148)),
    on("s49.7", "board", "board.zn", nw=(2616, 931), ne=(3576, 1548)),
    on("s49.7", "board", "board.zs", sw=(2453, 1068), se=(3360, 1740)),
    on("s49.7", "tower_w", "tower_w.top", sw=(2736, 600), se=(2844, 653), ne=(3216, 401), nw=(3120, 372)),
    on("s49.7", "ramp_w", "ramp_w.zw", nw=(2316, 413), sw=(2268, 456)),
    on("s49.7", "ramp_w", "ramp_w.ze", ne=(2856, 511), se=(2808, 547)),
    on("s49.7", "deck_w", "deck_w.top", se=(1932, 720), ne=(2273, 564), nw=(2088, 468)),
    on("s49.7", "bar_s", "bar_s.ze", se=(492, 1121), ne=(636, 1049)),
    on("s49.7", "bar_s", "bar_s.zw", sw=(456, 696), nw=(564, 672)),
    on("s49.7", "bar_n", "bar_n.ze", se=(1152, 852), ne=(1253, 809)),
    on("s49.7", "bar_n", "bar_n.zw", sw=(960, 564), nw=(1056, 533)),
    on("s49.7", "table_m", "table_m.top", nw=(588, 1488), sw=(180, 1716), ne=(696, 2112)),
) for r in part]

READINGS += [r for part in (
    on("s105.6", "deck_e", "deck_e.top", nw=(603, 1972), ne=(1215, 1447), e1=(1705, 1862), e2=(1750, 1901)),
    on("s105.6", "ramp_e", "ramp_e.ze", ne=(598, 1250), se=(672, 1337)),
    on("s105.6", "shelf", "shelf.top", ne=(86, 1998), se=(127, 2124)),
) for r in part]

READINGS += [r for part in (
    on("s185.0", "table_w", "table_w.top", sw=(2280, 1389), nw=(2784, 1524), ne=(2793, 2148), se=(2184, 1920)),
    on("s185.0", "deck_w", "deck_w.top", se=(3090, 1170), sw=(3036, 831), w1=(3600, 936), e1=(3600, 1293)),
    on("s185.0", "bar_s", "bar_s.ze", se=(1725, 624), ne=(1818, 630)),
    on("s185.0", "bar_s", "bar_s.zw", nw=(1974, 270), sw=(1923, 264)),
    on("s185.0", "bar_n", "bar_n.ze", se=(2253, 735), ne=(2343, 750)),
    on("s185.0", "bar_n", "bar_n.zw", nw=(2391, 324), sw=(2328, 315)),
    on("s185.0", "table_m", "table_m.top", sw=(1369, 889), nw=(1587, 936), ne=(1364, 1408), se=(1100, 1338)),
    on("s185.0", "link", "link.zs", sw=(625, 848), se=(517, 943)),
    on("s185.0", "link", "link.zn", nw=(1275, 1028), ne=(1208, 1137)),
    on("s185.0", "hedge_w", "hedge_w.top", sw=(767, 604), nw=(850, 617), se=(89, 1269), ne=(194, 1297)),
    on("s185.0", "hedge_m", "hedge_m.top", sw=(144, 1313), nw=(253, 1316)),
    on("s185.0", "deck_sw", "deck_sw.top", sw=(1083, 491), nw=(1350, 513), ne=(1180, 739), s1=(1010, 564), e1=(1056, 724)),
) for r in part]

READINGS += [r for part in (
    on("s187.4", "hedge_e", "hedge_e.top", sw=(745, 1133), nw=(773, 1176)),
    on("s187.4", "hedge_m", "hedge_m.top", se=(792, 1176), ne=(804, 1224), sw=(1344, 972), nw=(1368, 1008)),
    on("s187.4", "hedge_w", "hedge_w.top", se=(1308, 948), sw=(1848, 761), nw=(1896, 780)),
    on("s187.4", "link", "link.zs", sw=(1692, 845), se=(1639, 876)),
    on("s187.4", "link", "link.zn", nw=(2112, 1104), ne=(2023, 1145)),
    on("s187.4", "table_m", "table_m.top", se=(1896, 1231), sw=(2208, 1049), nw=(2400, 1140)),
    on("s187.4", "deck_sw", "deck_sw.top", sw=(2020, 780), nw=(2270, 852), ne=(2078, 946)),
    on("s187.4", "bar_s", "bar_s.ze", se=(2599, 967), ne=(2688, 996)),
    on("s187.4", "bar_n", "bar_n.ze", se=(3204, 1195), ne=(3343, 1272)),
    on("s187.4", "bar_n", "bar_n.zw", sw=(3396, 948), nw=(3492, 960)),
    on("s187.4", "table_w", "table_w.top", sw=(3091, 1817), w1=(3400, 2010), s1=(2950, 2010)),
) for r in part]

READINGS += [r for part in (
    on("s189.0", "hedge_e", "hedge_e.top", sw=(259, 1466), nw=(293, 1534)),
    on("s189.0", "hedge_m", "hedge_m.top", se=(317, 1534), ne=(331, 1594), sw=(1169, 1246), nw=(1200, 1289)),
    on("s189.0", "hedge_w", "hedge_w.top", se=(1152, 1166), ne=(1212, 1226)),
    on("s189.0", "link", "link.zn", nw=(2325, 1446), ne=(2205, 1518)),
    on("s189.0", "link", "link.zs", se=(1601, 1086)),
    on("s189.0", "table_m", "table_m.top", se=(1997, 1649), sw=(2484, 1370), nw=(2791, 1502), ne=(2292, 1862)),
    on("s189.0", "deck_sw", "deck_sw.top", ne=(2269, 1187), nw=(2553, 1054), sw=(2197, 947)),
    on("s189.0", "bar_s", "bar_s.ze", se=(3115, 1262), ne=(3245, 1306)),
    feet("s189.0", table_m_se=(2003, 2022), table_m_nw=(2720, 1879), hedge_w_se=(1226, 1588), hedge_w_ne=(1280, 1638), bar_s_se=(3050, 1606),
         bar_s_ne=(3146, 1712), deck_sw_nw=(2541, 1245)),
) for r in part]

READINGS += [r for part in (
    on("s269.8", "deck_w", "deck_w.top", nw=(1949, 732), ne=(2489, 720), se=(2676, 1253), sw=(1949, 1260)),
    on("s269.8", "ramp_w", "ramp_w.zw", sw=(2628, 511), nw=(2604, 444)),
    on("s269.8", "ramp_w", "ramp_w.ze", se=(3576, 341), ne=(3480, 264)),
    on("s269.8", "tower_w", "tower_w.top", sw=(3696, 384), nw=(3204, 60), ne=(3324, 43)),
    on("s269.8", "table_w", "table_w.top", nw=(3708, 1584)),
    feet("s269.8", tower_w_sw=(3420, 1080), tower_w_se=(3569, 1056), tower_w_nw=(3072, 648), tower_w_ne=(3168, 641)),
) for r in part]

READINGS += [r for part in (
    on("s302.2", "deck_w", "deck_w.top", nw=(1699, 1199), se=(2354, 1986), sw=(1421, 1889), e1=(2357, 1435)),
    on("s302.2", "ramp_w", "ramp_w.zw", sw=(2532, 989), nw=(2496, 883)),
    on("s302.2", "ramp_w", "ramp_w.ze", se=(3732, 792), ne=(3588, 715)),
    on("s302.2", "tower_w", "tower_w.top", nw=(3384, 451), ne=(3504, 439), sw=(3833, 895)),
) for r in part]

READINGS += [r for part in (
    on("s305.8", "tower_w", "tower_w.top", sw=(1548, 1025), se=(1836, 1025), nw=(1560, 434), ne=(1745, 430)),
    on("s305.8", "ramp_w", "ramp_w.zw", sw=(12, 1294), nw=(180, 1114)),
    on("s305.8", "ramp_w", "ramp_w.ze", se=(1536, 922), ne=(1536, 790)),
    on("s305.8", "board", "board.zn", nw=(1889, 1774), n1=(3700, 1640)),
    on("s305.8", "tower_e", "tower_e.top", sw=(3504, 910), se=(3797, 905)),
) for r in part]

READINGS += [r for part in (
    on("s444.0", "tower_e", "tower_e.top", sw=(552, 840), se=(720, 840), nw=(828, 336), ne=(907, 331)),
    on("s444.0", "shelf", "shelf.top", sw=(888, 948), nw=(972, 888), ne=(1548, 744), se=(1572, 792)),
    on("s444.0", "table_e", "table_e.top", nw=(787, 1896), ne=(1320, 1728)),
    on("s444.0", "board", "board.zn", ne=(701, 1236)),
    on("s444.0", "board", "board.zs", se=(756, 1452)),
    on("s444.0", "deck_e", "deck_e.top", sw=(1771, 1483), se=(2232, 1320), ne=(2028, 828)),
) for r in part]

READINGS += [r for part in (
    on("s445.2", "table_s", "table_s.top", sw=(2563, 1301), nw=(3020, 1335), ne=(3570, 1900), se=(2652, 1748)),
    on("s445.2", "table_m", "table_m.top", nw=(3082, 967), ne=(3180, 1004), se=(2952, 1006)),
    feet("s445.2", hedge_e_sw=(2357, 1320)),
) for r in part]

READINGS += [r for part in (
    on("s453.8", "table_w", "table_w.top", nw=(702, 1536), ne=(1079, 1570), sw=(214, 2094)),
    on("s453.8", "plank", "plank.top", nw=(886, 1898), ne=(1806, 1995), sw=(777, 2066)),
    on("s453.8", "table_e", "table_e.top", nw=(1855, 1629), ne=(2324, 1668)),
    on("s453.8", "board", "board.zn", nw=(1252, 1062), ne=(1908, 1081)),
    on("s453.8", "board", "board.zs", se=(1897, 1248), sw=(1215, 1224)),
    on("s453.8", "tower_w", "tower_w.top", sw=(1233, 783), se=(1327, 787), ne=(1554, 566), nw=(1489, 567)),
    on("s453.8", "tower_e", "tower_e.top", sw=(1918, 804), se=(2023, 805), ne=(2029, 573), n1=(1990, 574)),
    on("s453.8", "ramp_e", "ramp_e.zw", nw=(2032, 577), sw=(2032, 639)),
    on("s453.8", "ramp_e", "ramp_e.ze", ne=(2517, 816), se=(2543, 876)),
    on("s453.8", "shelf", "shelf.top", nw=(2048, 897), ne=(2543, 904), se=(2554, 951), sw=(2043, 946)),
    on("s453.8", "deck_e", "deck_e.top", nw=(2503, 1066), ne=(2876, 1098), se=(3312, 1646)),
    on("s453.8", "deck_w", "deck_w.top", nw=(766, 910), ne=(1020, 917), sw=(294, 1227)),
    on("s453.8", "ramp_w", "ramp_w.zw", nw=(896, 798), sw=(871, 827)),
    on("s453.8", "ramp_w", "ramp_w.ze", se=(1279, 742), ne=(1327, 700)),
    feet("s453.8", tower_w_nw=(1572, 878), tower_w_ne=(1623, 880), tower_e_se=(2001, 1177), tower_e_sw=(1917, 1173)),
) for r in part]

READINGS += [r for part in (
    on("s504.9", "table_w", "table_w.top", nw=(1610, 743), ne=(1981, 608), se=(2148, 939), sw=(1756, 1103)),
    on("s504.9", "plank", "plank.top", nw=(2089, 806), ne=(2696, 550), se=(2750, 627), sw=(2134, 891)),
    on("s504.9", "table_e", "table_e.top", nw=(2575, 378), ne=(2866, 274), se=(3077, 521), sw=(2777, 672)),
    on("s504.9", "deck_w", "deck_w.top", nw=(553, 298), se=(1071, 668), sw=(612, 832), n1=(800, 245)),
    on("s504.9", "board", "board.zn", nw=(1775, 82)),
    on("s504.9", "board", "board.zs", sw=(1845, 279), se=(2476, 63)),
    on("s504.9", "deck_s", "deck_s.top", n1=(3672, 804), n2=(3790, 734), w1=(3540, 984), sw=(3688, 1138)),
    on("s504.9", "deck_e", "deck_e.top", sw=(3057, 116), se=(3350, 40)),
    on("s504.9", "beam_s", "beam_s.zn", nw=(3232, 520), ne=(3312, 480)),
    on("s504.9", "beam_s", "beam_s.zs", w1=(3600, 856)),
) for r in part]

READINGS += [r for part in (
    on("s545.0", "arm", "arm.ze", se=(865, 743), ne=(805, 800)),
    on("s545.0", "arm", "arm.zw", s1=(1600, 821), n1=(1560, 893)),
    on("s545.0", "high", "high.top", se=(1843, 367), sw=(1958, 367), nw=(1795, 895), ne=(1615, 876)),
    on("s545.0", "table_s", "table_s.top", sw=(2208, 559), nw=(2208, 660), s1=(1990, 552)),
    on("s545.0", "deck_s", "deck_s.top", se=(1927, 986), ne=(1853, 1176), nw=(2376, 1241)),
    on("s545.0", "stool", "stool.top", se=(2417, 835), sw=(2525, 840), nw=(2575, 1068), ne=(2443, 1068)),
    on("s545.0", "beam_s", "beam_s.zs", se=(2508, 1147), sw=(2621, 1147)),
    on("s545.0", "beam_s", "beam_s.zn", nw=(2839, 1718), ne=(2683, 1733)),
    on("s545.0", "hedge_e", "hedge_e.top", se=(2220, 439), ne=(2220, 487), sw=(2856, 490), nw=(2873, 533)),
    on("s545.0", "hedge_m", "hedge_m.top", se=(2880, 533), sw=(3343, 552), nw=(3353, 600)),
    on("s545.0", "hedge_w", "hedge_w.top", se=(3360, 514), ne=(3372, 557)),
    on("s545.0", "table_e", "table_e.top", se=(2700, 1927), sw=(3396, 2069)),
) for r in part]

READINGS += [r for part in (
    on("s545.5", "high", "high.top", se=(1368, 641), sw=(1488, 648), ne=(588, 1212), nw=(785, 1284)),
    on("s545.5", "arm", "arm.ze", s1=(120, 1026), n1=(120, 1127)),
    on("s545.5", "deck_s", "deck_s.top", se=(1332, 1404), ne=(1141, 1674), n1=(1760, 1804)),
    on("s545.5", "stool", "stool.top", se=(1927, 1243), sw=(2071, 1265), nw=(1997, 1584), ne=(1831, 1543)),
    on("s545.5", "beam_s", "beam_s.zs", se=(1889, 1687), sw=(2064, 1697)),
    on("s545.5", "table_s", "table_s.top", sw=(1920, 881), nw=(1872, 996)),
    on("s545.5", "hedge_e", "hedge_e.top", se=(1956, 744), ne=(1939, 799), sw=(2777, 823), nw=(2791, 876)),
    on("s545.5", "hedge_m", "hedge_m.top", se=(2796, 888), nw=(3480, 991)),
    on("s545.5", "hedge_w", "hedge_w.top", se=(3463, 883), ne=(3492, 943)),
) for r in part]

READINGS += [r for part in (
    on("s546.2", "high", "high.top", se=(492, 850), sw=(648, 866)),
    on("s546.2", "table_s", "table_s.top", se=(763, 1133), sw=(1392, 1222), nw=(1200, 1378), ne=(607, 1274)),
    on("s546.2", "hedge_e", "hedge_e.top", se=(1476, 1030), ne=(1433, 1085), sw=(2628, 1210), nw=(2616, 1282)),
    on("s546.2", "hedge_m", "hedge_m.top", se=(2652, 1282), ne=(2616, 1361), sw=(3672, 1426), nw=(3677, 1517)),
    on("s546.2", "hedge_w", "hedge_w.top", se=(3696, 1344), ne=(3720, 1457)),
    on("s546.2", "stool", "stool.top", sw=(1128, 1822), se=(960, 1786)),
) for r in part]

READINGS += [r for part in (
    on("s581.4", "deck_w", "deck_w.top", nw=(2328, 1084), ne=(2891, 1253), se=(2427, 1878), sw=(1732, 1540)),
    on("s581.4", "ramp_w", "ramp_w.zw", nw=(3079, 962), sw=(3000, 1054)),
    on("s581.4", "ramp_w", "ramp_w.ze", s1=(3840, 1138), n1=(3840, 1006)),
) for r in part]

READINGS += [r for part in (
    on("s620.0", "tower_w", "tower_w.top", sw=(2838, 1050), se=(3054, 1050), nw=(2544, 636), ne=(2700, 636)),
    on("s620.0", "ramp_w", "ramp_w.ze", ne=(2652, 900), se=(2760, 978)),
    on("s620.0", "ramp_w", "ramp_w.zw", sw=(1602, 1194), nw=(1596, 1128)),
    on("s620.0", "board", "board.zn", nw=(3210, 1632)),
    on("s620.0", "board", "board.zs", sw=(3324, 2028)),
    on("s620.0", "deck_w", "deck_w.top", nw=(864, 1440), ne=(1524, 1440)),
    feet("s620.0", tower_w_sw=(2730, 1980), tower_w_se=(2910, 1962), tower_w_nw=(2502, 1362), tower_w_ne=(2622, 1344)),
) for r in part]

READINGS += [r for part in (
    on("s6.0", "table_s", "table_s.top", nw=(948, 588), ne=(1171, 413)),
    on("s6.0", "hedge_e", "hedge_e.top", nw=(1212, 900), sw=(1536, 931)),
    on("s6.0", "hedge_m", "hedge_m.top", ne=(1200, 1061), se=(1464, 1104)),
    on("s6.0", "hedge_w", "hedge_w.top", ne=(696, 1380), se=(1128, 1416)),
    on("s6.0", "deck_s", "deck_s.top", se=(204, 701)),
) for r in part]

READINGS += [r for part in (
    on("s18.4", "table_w", "table_w.top", nw=(669, 1279), ne=(1185, 1182), se=(1541, 1302), sw=(1027, 1417)),
    on("s18.4", "board", "board.zn", nw=(805, 812), ne=(1570, 720)),
    on("s18.4", "board", "board.zs", sw=(923, 955)),
    on("s18.4", "tower_w", "tower_w.top", nw=(45, 484), se=(620, 542)),
    on("s18.4", "tower_e", "tower_e.top", nw=(849, 434), sw=(1345, 484)),
    on("s18.4", "table_e", "table_e.top", nw=(1937, 1041), ne=(2283, 985), se=(2659, 1064), sw=(2295, 1141)),
    on("s18.4", "plank", "plank.top", s1=(1872, 1222), s2=(2200, 1153), n1=(1872, 1166), n2=(2112, 1109)),
    on("s18.4", "deck_e", "deck_e.top", sw=(2494, 938)),
    on("s18.4", "table_m", "table_m.top", nw=(1541, 1681), se=(2630, 1592), sw=(1948, 1825)),
    on("s18.4", "ramp_e", "ramp_e.ze", se=(1790, 766)),
    on("s18.4", "shelf", "shelf.top", nw=(1465, 632), sw=(1520, 648)),
    on("s18.4", "beam_s", "beam_s.zn", nw=(2703, 922), ne=(2760, 903)),
    on("s18.4", "beam_s", "beam_s.zs", se=(3325, 966), sw=(3290, 984)),
    on("s18.4", "stool", "stool.top", nw=(3346, 914), ne=(3396, 887)),
    feet("s18.4", table_w_nw=(692, 1616), table_w_sw=(1022, 1765), tower_w_sw=(525, 1325), tower_e_nw=(887, 1037), stool_nw=(3312, 1456)),
) for r in part]

READINGS += [r for part in (
    on("s20.0", "deck_sw", "deck_sw.top", nw=(1356, 1646), sw=(2244, 2086), ne=(1980, 1258), se=(2755, 1505)),
    on("s20.0", "hedge_w", "hedge_w.top", nw=(2537, 1138), sw=(2765, 1190), ne=(3144, 718), se=(3312, 766)),
    on("s20.0", "hedge_m", "hedge_m.top", ne=(3372, 610), se=(3504, 646)),
    on("s20.0", "table_m", "table_m.top", sw=(1699, 838), ne=(1908, 646), se=(2124, 706)),
    on("s20.0", "link", "link.zs", se=(2892, 854), sw=(2796, 922)),
    on("s20.0", "table_w", "table_w.top", nw=(869, 554), sw=(1111, 629)),
    on("s20.0", "bar_s", "bar_s.ze", ne=(780, 862), se=(900, 890)),
) for r in part]

READINGS += [r for part in (
    on("s540.0", "high", "high.top", nw=(746, 236), ne=(765, 226), sw=(1746, 250), se=(1739, 241)),
    on("s540.0", "arm", "arm.ze", ne=(1344, 318), se=(1422, 316)),
    on("s540.0", "stool", "stool.top", nw=(565, 611), ne=(625, 587), sw=(950, 620), se=(948, 598)),
    on("s540.0", "deck_s", "deck_s.top", nw=(656, 908), ne=(896, 780), se=(1199, 796), sw=(990, 942)),
    on("s540.0", "table_s", "table_s.top", nw=(1661, 732), ne=(1808, 625)),
    on("s540.0", "hedge_e", "hedge_e.top", nw=(1815, 941), sw=(2035, 946), se=(2232, 661)),
    on("s540.0", "hedge_m", "hedge_m.top", ne=(1800, 1028), se=(1997, 1056)),
    on("s540.0", "hedge_w", "hedge_w.top", ne=(1515, 1215), se=(1755, 1241), sw=(1092, 1982), n1=(1032, 1656)),
    on("s540.0", "link", "link.zs", se=(1224, 1458), sw=(1116, 1566)),
    feet("s540.0", hedge_w_ne=(1508, 2008), hedge_w_se=(1727, 2028), hedge_e_nw=(1804, 1556), hedge_e_sw=(1971, 1575),
         table_s_nw=(1663, 1132), high_sw=(1716, 1028), high_se=(1745, 990), deck_s_se=(1143, 1020)),
) for r in part]

READINGS += [r for part in (
    on("s549.0", "deck_sw", "deck_sw.top", ne=(2052, 1207), se=(2815, 1490), sw=(2304, 2004)),
    on("s549.0", "hedge_w", "hedge_w.top", nw=(2603, 1052), sw=(2808, 1128), ne=(3168, 677), se=(3372, 732)),
    on("s549.0", "hedge_m", "hedge_m.top", ne=(3408, 576), se=(3583, 605)),
    on("s549.0", "hedge_e", "hedge_e.top", nw=(3456, 497), sw=(3636, 533), se=(3826, 344)),
    on("s549.0", "table_s", "table_s.top", nw=(3369, 347), ne=(3478, 279), e1=(3560, 294)),
    on("s549.0", "link", "link.zs", se=(2979, 800), sw=(2886, 863)),
    on("s549.0", "table_m", "table_m.top", nw=(1493, 727), sw=(1750, 808), se=(2178, 650)),
    on("s549.0", "table_w", "table_w.top", nw=(924, 509), sw=(1164, 600), se=(1483, 499), ne=(1236, 432)),
    on("s549.0", "table_e", "table_e.top", nw=(1728, 324), sw=(1968, 372), se=(2196, 319), ne=(1932, 283)),
    on("s549.0", "board", "board.zn", nw=(996, 199), ne=(1493, 120)),
    on("s549.0", "board", "board.zs", sw=(1049, 295), se=(1560, 216)),
    on("s549.0", "deck_s", "deck_s.top", nw=(2628, 403), sw=(2868, 449), se=(3000, 384), ne=(2760, 343)),
    on("s549.0", "bar_s", "bar_s.ze", ne=(845, 812), se=(944, 846)),
    on("s549.0", "bar_n", "bar_n.ze", ne=(422, 660), se=(495, 693)),
    feet("s549.0", table_w_nw=(951, 724), table_w_sw=(1166, 797), table_w_se=(1488, 704), table_m_nw=(1526, 1120), table_m_sw=(1751, 1193),
         hedge_w_ne=(3102, 1192), hedge_w_se=(3252, 1233), hedge_e_nw=(3363, 935), hedge_e_sw=(3486, 959), table_s_nw=(3308, 625),
         stool_nw=(2582, 553), deck_s_se=(2953, 517), bar_s_ne=(910, 1295), bar_s_se=(1007, 1349), bar_n_ne=(497, 1091),
         bar_n_se=(568, 1132)),
) for r in part]

READINGS += [r for part in (
    on("s654.3", "table_w", "table_w.top", nw=(148, 1434), ne=(1137, 1257), w1=(708, 1670), s1=(915, 1668)),
    on("s654.3", "board", "board.zn", nw=(416, 548), ne=(1836, 375)),
    on("s654.3", "board", "board.zs", sw=(626, 820)),
    on("s654.3", "table_e", "table_e.top", nw=(2557, 1009), ne=(3223, 906), sw=(3278, 1193)),
    on("s654.3", "plank", "plank.top", n1=(2424, 1270), n2=(2940, 1126), s1=(2424, 1366), s2=(3228, 1174)),
    on("s654.3", "deck_e", "deck_e.top", nw=(2612, 609), ne=(3237, 539), sw=(3672, 810)),
    on("s654.3", "shelf", "shelf.top", nw=(1663, 226), ne=(2532, 130), se=(2676, 166), sw=(1812, 257)),
    on("s654.3", "ramp_e", "ramp_e.ze", se=(2285, 482)),
) for r in part]


# The tubes, read in the middle of the tube.  A joint has names of its own (at), or is a height on the leg of a board
# (above); a tube whose ends are hidden is read anywhere along it (along).
TUBES = {}


def at(x, y, z, start, **pixels):
    """A point of three names; s504_9 stands for the picture s504.9."""
    START.update({n: v for n, v in zip((x, y, z), start) if n != "0" and n not in FIXED})
    READINGS.extend((p.replace("_", "."), x, y, z, u, v) for p, (u, v) in pixels.items())


def above(board, corner, height, start, **pixels):
    """A height on a leg of a board."""
    START.setdefault(height, start)
    long, wide = GUESS[board][3:5]
    a, b = place(board, corner)
    READINGS.extend((p.replace("_", "."), board, a * (1 - 0.07 / long), b * (1 - 0.07 / wide), height, u, v)
                    for p, (u, v) in pixels.items())


def along(tube, first, last, hold, *pixels):
    """A tube from one point to another, of which some coordinates are given (hold: "x", or "xy" where it meets known legs),
    read at some places between them."""
    TUBES[tube] = tuple(f"{tube}.{n}{k}" for k in (1, 2) for n in "xyz")
    for k, end in ((1, first), (2, last)):
        for n, v in zip("xyz", end):
            (FIXED if n in hold else START)[f"{tube}.{n}{k}"] = v
    READINGS.extend((p, tube, "?", u, v) for p, u, v in pixels)


# The west cage: the corners of its top (ca south-west, cb north-west, cc north-east, cd south-east) and, a hand's breadth
# from them, its posts (cap ...), read where a rail half way up meets them, or anywhere on the post (.s) and at its foot.
at("ca.x", "ca.y", "ca.top", (-3.12, 1.3, 1.9), s302_2=(1135, 1030), s581_4=(1540, 750), s269_8=(1818, 585), s49_7=(1625, 207))
at("cap.x", "cap.y", "ca.mid", (-3.08, 1.25, 1.08), s302_2=(1283, 1627), s581_4=(1662, 1283), s269_8=(1850, 1060))
at("cb.x", "cb.y", "cb.top", (-3.1, 3.4, 1.87), s302_2=(1585, 483), s581_4=(2318, 405), s269_8=(1862, 118), s620_0=(655, 690),
   s49_7=(2108, 97))
at("cbp.x", "cbp.y", "cb.mid", (-3.1, 3.35, 0.85), s302_2=(1622, 1010), s581_4=(2277, 892), s269_8=(1880, 572), s620_0=(727, 1250))
at("cc.x", "cc.y", "cc.top", (-1.65, 3.35, 1.2), s269_8=(2577, 428), s581_4=(3085, 940))
at("ccp.x", "ccp.y", "cc.mid", (-1.7, 3.35, 0.85), s269_8=(2568, 558), s620_0=(1590, 1237))
at("ccp.x", "ccp.y", "ccp.s", (-1.7, 3.35, 0.9), s305_8=(215, 1350))
at("ccp.x", "ccp.y", "0", (-1.7, 3.35, 0), s620_0=(1642, 1697), s305_8=(355, 1885))
at("cd.x", "cd.y", "cd.top", (-1.65, 1.45, 1.04), s302_2=(2488, 1602), s581_4=(2522, 1563), s620_0=(1393, 1893), s453_8=(497, 1130),
   s49_7=(1925, 583))
at("cdp.x", "cdp.y", "cd.mid", (-1.6, 1.45, 0.92), s302_2=(2497, 1702), s581_4=(2540, 1660), s620_0=(1435, 1987), s453_8=(565, 1168),
   s49_7=(1936, 665))
# the lower ends of the pole from that cage and of the two rails from the towers, at the tables
at("pole.x", "pole.y", "pole.z", (-0.6, 0.6, 0.3), s504_9=(1622, 812), s269_8=(3576, 1764), s453_8=(773, 1541))
at("rail_w.x", "rail_w.y", "rail_w.z", (0.5, 0.6, 0.5), s504_9=(1962, 606), s453_8=(1135, 1572))
at("rail_e.x", "rail_e.y", "rail_e.z", (2.45, 0.6, 0.45), s504_9=(2535, 400), s453_8=(1867, 1618), s444_0=(864, 1860), s654_3=(2523, 1160))
# the towers' cross bars at the south and north ends, two rails on the east tower's east side (the lower one as high as the
# cross bars), the bar between the towers
above("tower_w", "sw", "tower_w.cs", 0.71, s620_0=(2775, 1590), s302_2=(3690, 1408), s305_8=(1625, 1690))
above("tower_w", "se", "tower_w.cs", 0.71, s620_0=(2955, 1590), s305_8=(1845, 1675))
above("tower_w", "nw", "tower_w.cn", 0.71, s453_8=(1540, 743))
above("tower_w", "ne", "tower_w.cn", 0.71, s453_8=(1592, 748))
above("tower_e", "sw", "tower_e.cs", 0.78, s444_0=(905, 1058), s305_8=(3435, 1540))
above("tower_e", "se", "tower_e.cs", 0.78, s444_0=(1012, 1030), s305_8=(3655, 1530))
above("tower_e", "nw", "tower_e.cn", 0.78, s444_0=(1015, 590))
above("tower_e", "ne", "tower_e.cn", 0.78, s444_0=(1100, 580))
above("tower_e", "se", "tower_e.rail", 0.98, s444_0=(972, 990), s305_8=(3675, 1400))
above("tower_w", "ne", "tie.w", 0.77, s453_8=(1587, 733))
above("tower_e", "nw", "tie.e", 0.80, s444_0=(1000, 576), s305_8=(2870, 826))
# the frame across the east ends of the two parallel boards: posts at the south (h1) and north (h2), three rails
at("h1.x", "h1.y", "h1.top", (-2.1, -2.2, 1.6), s49_7=(300, 845), s185_0=(1770, 411), s549_0=(869, 319), s18_4=(629, 989),
   s445_2=(3093, 768))
at("h1.x", "h1.y", "h1.mid", (-2.1, -2.2, 1.2), s185_0=(1800, 600), s549_0=(900, 629), s18_4=(636, 1498))
at("h1.x", "h1.y", "h1.low", (-2.1, -2.2, 0.6), s49_7=(768, 1140), s185_0=(1845, 750))
at("h2.x", "h2.y", "h2.top", (-2.3, -1.1, 1.6), s49_7=(1008, 636), s185_0=(2295, 495), s549_0=(516, 247), s18_4=(108, 874),
   s445_2=(3430, 773))
at("h2.x", "h2.y", "h2.mid", (-2.3, -1.1, 1.2), s49_7=(1109, 816), s185_0=(2235, 696), s549_0=(540, 540), s18_4=(108, 1282),
   s445_2=(3405, 888))
at("h2.x", "h2.y", "h2.low", (-2.3, -1.1, 0.5), s49_7=(1200, 972), s185_0=(2205, 825))
# the bar from the south board's leg to the middle table's
above("bar_s", "se", "low.w", 0.61, s549_0=(960, 1027), s189_0=(3097, 1388), s187_4=(2596, 1055), s49_7=(600, 1180))
above("table_m", "nw", "low.e", 0.62, s549_0=(1500, 829), s189_0=(2770, 1600), s187_4=(2380, 1195), s49_7=(648, 1520))
# the light frame on the west side of the south-west platform: posts in the north (f1) and south (f2), three rails; from f1 a
# rail to a post at the platform's north-east corner (f3), from whose foot a strut goes up to the west edge of the link
at("f1.x", "f1.y", "f1.top", (-2.75, -4.4, 2.0), s20_0=(1289, 466), s549_0=(1332, 437), s189_0=(2621, 542), s445_2=(2632, 722))
at("f1.x", "f1.y", "f1.mid", (-2.75, -4.4, 1.5), s20_0=(1303, 912), s549_0=(1355, 860), s189_0=(2640, 742), s445_2=(2632, 806))
at("f1.x", "f1.y", "f1.low", (-2.75, -4.4, 1.05), s20_0=(1312, 1300), s549_0=(1380, 1240), s189_0=(2600, 905), s445_2=(2630, 883))
at("f1.x", "f1.y", "f1.rail", (-2.75, -4.4, 1.13), s20_0=(1312, 1190), s549_0=(1385, 1125), s189_0=(2632, 885))
at("f2.x", "f2.y", "f2.top", (-2.6, -5.7, 2.0), s20_0=(2508, 730), s549_0=(2563, 672), s189_0=(2196, 482))
at("f2.x", "f2.y", "f2.mid", (-2.6, -5.7, 1.5), s20_0=(2448, 1294), s549_0=(2484, 1236), s189_0=(2195, 655))
at("f2.x", "f2.y", "f2.low", (-2.6, -5.7, 1.05), s20_0=(2364, 1742), s549_0=(2429, 1680), s189_0=(2200, 812))
at("f3.x", "f3.y", "f3.top", (-1.59, -4.27, 1.14), s20_0=(1935, 905), s549_0=(1995, 868), s189_0=(2298, 1000), s185_0=(1100, 607))
along("strut_m", (-1.59, -4.24, 0.13), (-0.47, -4.60, 0.97), "x", ("s185.0", 1200, 853), ("s185.0", 1030, 876), ("s185.0", 850, 900),
      ("s20.0", 2165, 1270), ("s20.0", 2300, 1120), ("s20.0", 2450, 985), ("s549.0", 2230, 1210), ("s549.0", 2520, 925))
# the hoops over the west end (g1 its north post, g2 its south one) and the east end (e1, e2) of the row by the hedge, a bar
# from the east one to the table beside it, and the struts from both to the ground
at("g.x", "g1.y", "g.top", (-1.42, -5.1, 1.7), s549_0=(2628, 533), s20_0=(2580, 574), s540_0=(619, 1123))
at("g.x", "g2.y", "g.top", (-1.42, -5.4, 1.7), s549_0=(2844, 569), s20_0=(2784, 605), s540_0=(989, 1147), s189_0=(1958, 643))
at("e.x", "e1.y", "e.top", (4.62, -4.74, 1.8), s540_0=(2105, 268), s445_2=(2468, 738))
at("e.x", "e2.y", "e.top", (4.62, -5.03, 1.8), s540_0=(2250, 281), s445_2=(2272, 746))
at("e.x", "e1.y", "e.bar", (4.62, -4.74, 0.6), s445_2=(2462, 1417))
at("e.x", "e2.y", "e.bar", (4.62, -5.03, 0.6), s445_2=(2290, 1402))
FIXED["strut_w.y"] = -5.45                                   # its clamp sits on the south side of the beam's leg; both its pictures are from one place
at("strut_w.x", "strut_w.y", "strut_w.z", (-1.28, -5.45, 0.87), s549_0=(2849, 1236), s20_0=(2784, 1282))
at("e.x", "e2.y", "strut_e.z", (4.62, -5.03, 0.9), s540_0=(2240, 722), s445_2=(2277, 1238))
TUBES["strut_e"] = ("e.x", "e2.y", "strut_e.z", "strut_e.x", "strut_e.y", "0")
START.update({"strut_e.x": 5.0, "strut_e.y": -6.6})
READINGS += [("s540.0", "strut_e", "?", 2600, 936), ("s540.0", "strut_e", "?", 2980, 1165), ("s445.2", "strut_e", "?", 1935, 1362), ("s445.2", "strut_e", "?", 2100, 1303)]
# the rails under the high beam: three on its west side (r1, r3, r4), one on its east side (r2); a cross bar at the north legs
above("high", "sw", "high.r1", 1.27, s540_0=(1700, 453), s445_2=(3500, 1208))
above("high", "nw", "high.r1", 1.27, s540_0=(765, 423), s545_0=(1815, 1020), s545_5=(915, 1460))
above("high", "se", "high.r2", 1.12, s540_0=(1750, 514), s445_2=(3688, 1500))
above("high", "ne", "high.r2", 1.12, s540_0=(830, 480), s545_0=(1675, 1080), s545_5=(790, 1500))
above("high", "sw", "high.r3", 0.89, s540_0=(1700, 629), s445_2=(3418, 1568))
above("high", "nw", "high.r3", 0.89, s540_0=(770, 592), s545_0=(1829, 1150), s545_5=(985, 1640))
above("high", "sw", "high.r4", 0.40, s540_0=(1700, 850))
above("high", "nw", "high.r4", 0.40, s545_0=(1842, 1270), s545_5=(1078, 1820))
above("high", "nw", "high.cn", 0.45, s540_0=(772, 793))
above("high", "ne", "high.cn", 0.45, s540_0=(845, 793))
# the post beside the short high board's south end
at("mast.x", "mast.y", "mast.top", (3.8, -2.8, 1.84), s545_0=(2621, 552), s545_5=(2103, 890), s546_2=(1109, 1236))
at("mast.x", "mast.y", "mast.s", (3.8, -2.8, 1.5), s540_0=(966, 700))
# the hand rail along the east table's south side, on two posts
at("k1.x", "k1.y", "k1.top", (2.5, -0.6, 1.15), s18_4=(2384, 866), s654_3=(3414, 682), s545_0=(3655, 1890))
at("k2.x", "k2.y", "k2.top", (3.45, -0.67, 1.15), s18_4=(2721, 807), s545_0=(2848, 1733), s504_9=(3332, 416))
at("k1.x", "k1.y", "0", (2.5, -0.6, 0), s18_4=(2352, 1402))
at("k2.x", "k2.y", "0", (3.45, -0.67, 0), s18_4=(2692, 1337))
# The east cage: a low post at its south-west (d1), high ones at its south-east (d2) and north-east (d3); between those two a
# rail at the top and two lower ones, a rail along its south side, and a white stub on the platform with a rail to d3.
at("d1.x", "d1.y", "d1.top", (4.4, 0.9, 1.07), s444_0=(1650, 1432), s453_8=(2836, 1442))
at("d2.x", "d2.y", "d2.top", (6.1, 1.0, 1.85), s444_0=(2575, 1025), s105_6=(1898, 1655))
at("d2.x", "d2.y", "d2.mid", (6.1, 1.0, 1.2), s444_0=(2415, 1150), s453_8=(3755, 1450), s105_6=(1885, 1790))
at("d2.x", "d2.y", "d2.rail", (6.1, 1.0, 1.07), s444_0=(2385, 1190), s453_8=(3665, 1512), s105_6=(1890, 1818))
at("d2.x", "d2.y", "d2.low", (6.1, 1.0, 0.7), s444_0=(2325, 1245), s453_8=(3500, 1565))
at("d3.x", "d3.y", "d3.top", (5.9, 2.5, 1.9), s105_6=(978, 985), s444_0=(2156, 424), s453_8=(3230, 745))
at("d3.x", "d3.y", "d3.mid", (5.9, 2.5, 1.2), s105_6=(1165, 1232), s444_0=(2095, 625), s453_8=(3070, 935))
at("d3.x", "d3.y", "d3.low", (5.9, 2.5, 0.9), s444_0=(2060, 738), s453_8=(2962, 1012))
at("stub.x", "stub.y", "stub.top", (5.0, 2.5, 0.9), s105_6=(845, 1700), s453_8=(2745, 1018))
# a bar from near the foot of the east table's north-east leg up to that cage's south-west post, and a brace from the east
# tower's south-west leg down to the rail beside it
along("bar_e", (3.48, 0.51, 0.17), (4.41, 0.81, 0.65), "xy", ("s453.8", 2360, 1713), ("s453.8", 2450, 1677), ("s453.8", 2550, 1640),
      ("s453.8", 2630, 1608), ("s444.0", 1660, 1508), ("s444.0", 1620, 1545), ("s444.0", 1560, 1596))

# Two pictures that the fit does not see: with the arena held, their cameras are found from their other readings.
PICTURES = {"s190.6": (0.78, -1.07, 3.27, -2.55, 0.43, -0.03, 3230), "s410.7": (-2.73, -2.08, 3.46, -0.52, 1.09, -0.03, 1282)}
for s, guess in PICTURES.items():
    names = ("x", "y", "z", "yaw", "pitch", "roll", "focal")
    SIZE[s] = (3840, 2160)
    CAMERAS[s] = tuple(f"cam_{s}.{n}" for n in names)
    START.update({f"cam_{s}.{n}": v for n, v in zip(names, guess)})
    ROLL[f"cam_{s}.roll"] = 0.3
CHECKS = [r for part in (
    on("s190.6", "hedge_w", "hedge_w.top", se=(82, 1580), ne=(133, 1690), sw=(1540, 1103), nw=(1640, 1155)),
    on("s190.6", "link", "link.zs", se=(902, 1432), sw=(1112, 1355)),
    on("s190.6", "deck_sw", "deck_sw.top", nw=(2577, 1325)),
    [("s190.6", "f3.x", "f3.y", "f3.top", 2078, 1268), ("s190.6", "f2.x", "f2.y", "f2.top", 2032, 383)],
    [("s190.6", "f1.x", "f1.y", f"f1.{z}", u, v) for z, u, v in (("top", 2638, 520), ("mid", 2625, 835), ("low", 2625, 1100))],
    on("s410.7", "bar_n", "bar_n.ze", ne=(2390, 1235), se=(2350, 1372)),
    on("s410.7", "bar_s", "bar_s.zw", nw=(1010, 1462), sw=(903, 1592)),
    on("s410.7", "deck_w", "deck_w.top", nw=(2553, 292), ne=(2893, 385), sw=(2368, 610), se=(2765, 768)),
    on("s410.7", "table_w", "table_w.top", nw=(3262, 1175), sw=(3235, 1592), ne=(3795, 1382)),
    [("s410.7", f"{n}.x", f"{n}.y", f"{n}.top", u, v) for n, u, v in (("h2", 2640, 1252), ("ca", 2430, 143), ("cd", 2935, 610), ("cc", 3065, 195))],
    [("s410.7", "pole.x", "pole.y", "pole.z", 3108, 1215)],
) for r in part]
