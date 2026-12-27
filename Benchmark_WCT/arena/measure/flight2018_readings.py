"""Blacklist Flight Club, 2018. See flight2018.md for the scale and landmarks.

https://www.youtube.com/watch?v=7OFLmqmeDPQ   A 151.5, B 4.5, C 15.5, D 7.5 s. Checks G 62.5 and N 38.5 s.
https://www.youtube.com/watch?v=Tjr6Ow0-TDg   E 69, F 71.5, J 74, K 76, L 67.5, M 72.3 s. Checks H 73 and P 68.2 s.
"""

PIXEL = 6
LAST_STAGE = True
SIZE, CAMERAS, START, ROLL = {}, {}, {}, {}
FIXED = {"spine.depth": 2.02}          # by the width of the tubes: see flight2018.md
BOARDS = {}
READINGS, CHECKS = [], []
HELD_OUT = {"G", "H", "N", "P"}


def camera(view, yaw, pitch, focal):
    low = view in "ABCDGN"
    SIZE[view] = (1920, 1080) if low else (1280, 720)
    # A, C and D agree on a camera position. B looks farther west from a different place.
    station = "bl"
    if view not in ("A", "C", "D"):
        station = view
    names = tuple(station + "." + k for k in ("x", "y", "z"))
    names += tuple(view + "." + k for k in ("yaw", "pitch", "roll", "focal"))
    CAMERAS[view] = names
    pos = (4.3, -3.2, 2.2) if low else (-0.9, -6, 3.3)
    START.update(zip(names, (*pos, yaw, pitch, 0, focal)))
    ROLL[view + ".roll"] = 0.12


camera("A", -0.94, 0.25, 1610)
camera("B", -1.32, 0.24, 1790)
camera("C", -0.63, 0.25, 1740)
camera("D", -0.84, 0.20, 2300)
camera("E", 0.21, 0.42, 1100)
camera("F", 0.42, 0.38, 1230)
camera("J", 0.37, 0.57, 1200)
camera("K", 0.02, 0.25, 1260)
camera("L", 0.15, 0.47, 1300)
camera("M", 0.48, 0.52, 1300)


def board(part, x, y, width, depth, top):
    names = tuple(part + "." + k for k in ("x", "y", "width", "depth", "top"))
    START.update(zip(names, (x, y, width, depth, top)))
    xy = ("0", "0") if part == "spine" else names[:2]
    BOARDS[part] = (*xy, "0", *names[2:4])


def corners(view, part, sw=None, se=None, ne=None, nw=None, *, feet=False):
    rows = CHECKS if view in HELD_OUT else READINGS
    for (a, b), pixel in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), (sw, se, ne, nw)):
        if pixel is not None:
            rows.append((view, part, a, b, "0" if feet else part + ".top", *pixel))


board("spine", 0, 0, 0.3, 2.44, 0.92)
corners("A", "spine", None, (419, 723), (1060, 560), (997, 542))
corners("A", "spine", nw=(995, 792), feet=True)
corners("B", "spine", (989, 802), (1040, 846), (1918, 688), (1810, 664))
corners("C", "spine", ne=(613, 575), nw=(551, 560))
corners("D", "spine", ne=(952, 706), nw=(864, 685))
corners("E", "spine", (897, 462), None, (850, 287), (789, 294))
corners("E", "spine", ne=(853, 458), nw=(797, 462), feet=True)
corners("F", "spine", ne=(662, 375), nw=(608, 382))
corners("J", "spine", (912, 294), (964, 281), (792, 116), (724, 125))
corners("J", "spine", (897, 443), None, (757, 254), (719, 261), feet=True)
corners("L", "spine", (1110, 347), (1216, 341), (1111, 182), (1041, 190))
corners("M", "spine", ne=(519, 344), nw=(461, 355))
corners("M", "spine", ne=(531, 498), nw=(479, 508), feet=True)

board("cross", -0.94, 0, 1.55, 0.28, 0.92)
corners("A", "cross", (469, 514), None, None, (547, 496))
corners("B", "cross", (1103, 582), (1360, 743), (1461, 720), (1189, 563))
corners("E", "cross", (513, 386), (848, 383), (828, 357), (533, 359))
corners("J", "cross", (552, 257), (840, 218), (811, 189), (545, 226))
corners("L", "cross", (714, 271), (1075, 271), (1063, 249), (733, 249))
corners("M", "cross", (250, 510), (560, 452), (539, 416), (252, 480))

board("east", 1.5, 0, 0.32, 2.44, 0.9)
corners("A", "east", (723, 888), (818, 945), (1502, 672), (1418, 644))
corners("A", "east", ne=(1481, 1001), nw=(1375, 959), feet=True)
corners("C", "east", ne=(1050, 650), nw=(985, 626))
corners("C", "east", ne=(1044, 958), nw=(978, 936), feet=True)
corners("D", "east", ne=(1720, 899), nw=(1570, 844))

# The south end appears above the television inset in J. The two dark
# pads at the far end sit below the board, inside the taller silver frame.
corners("J", "east", sw=(1175, 227), se=(1220, 216))
corners("J", "east", ne=(978, 200), nw=(941, 207), feet=True)
corners("M", "east", ne=(745, 429), nw=(702, 439), feet=True)

board("north", 0.65, 2.4, 1.7, 1.1, 0.55)
corners("A", "north", (1248, 560), (1706, 668), (1850, 613))
corners("A", "north", se=(1700, 846), ne=(1844, 751), feet=True)
corners("C", "north", (831, 551), (1237, 623), (1353, 561), None)
corners("C", "north", se=(1236, 779), ne=(1354, 693), feet=True)
corners("E", "north", (740, 292), (999, 267), None, None)
corners("E", "north", (753, 353), (996, 347), feet=True)
corners("F", "north", (536, 370), (778, 320), None, None)
corners("F", "north", (542, 445), (785, 394), (719, 342), (493, 389), feet=True)
corners("M", "north", (374, 338), (613, 288), None, None)
corners("M", "north", (389, 428), (627, 362), feet=True)

board("south", -1.45, -1.6, 1.7, 1.1, 0.55)
corners("A", "south", None, (205, 689), (544, 612), None)
corners("A", "south", se=(228, 854), feet=True)
corners("B", "south", (665, 643), (792, 770), (1189, 716), None)
corners("B", "south", None, (800, 979), (1187, 916), feet=True)
corners("J", "south", None, (642, 439), (543, 308), (179, 383))
corners("L", "south", (230, 471), (712, 465), (716, 346), (353, 358))

board("west", -2, 0.7, 2, 0.3, 1.8)
corners("A", "west", (628, 287), (865, 303), (911, 298), (689, 281))
corners("B", "west", (1335, 284), (1637, 319), (1712, 311), (1380, 276))
corners("C", "west", (122, 298), (396, 320), (451, 313), (183, 287))
corners("D", "west", (204, 230), (616, 272), (710, 263), (311, 218))
corners("E", "west", (90, 194), (488, 168), (477, 148), (86, 178))
corners("F", "west", se=(297, 284), ne=(284, 269))
corners("K", "west", (442, 331), (779, 274), (765, 257), (440, 306))
corners("L", "west", None, (697, 92), None, None)

corners("K", "north", (952, 325), (1174, 294), None, (869, 260))
corners("K", "north", nw=(874, 340), feet=True)
corners("E", "north", nw=(723, 317), feet=True)
corners("D", "north", (1327, 697))

board("bridge", 0.55, 2.65, 0.35, 1.6, 1.4)
corners("A", "bridge", (1174, 477), (1257, 485), (1450, 433), (1395, 423))
corners("C", "bridge", (728, 476), (802, 484), (999, 428), (933, 412))
corners("D", "bridge", (1152, 559), (1264, 573))


def joint(x, y, z, **pixels):
    for view, (u, v) in pixels.items():
        rows = CHECKS if view in HELD_OUT else READINGS
        rows.append((view, x, y, z, u, v))


# High back rail over ARCADES and the lower return above its front.
START.update({"cage.left": -0.25, "cage.right": 1.9, "cage.back": 4.3,
              "cage.front": 2.9, "cage.high": 2.15, "cage.low": 1.4})
joint("cage.left", "cage.back", "cage.high", A=(1462, 230), C=(1005, 219),
      F=(463, 143), K=(865, 115), M=(298, 110))
joint("cage.right", "cage.back", "cage.high", A=(1902, 244), C=(1390, 224),
      F=(699, 109), K=(1083, 84))
joint("cage.right", "cage.front", "cage.low", A=(1703, 485), C=(1233, 453),
      E=(987, 167), F=(793, 236), M=(618, 199))

# The sloping arm of the western T.
START.update({"ramp.left": -3.25, "ramp.right": -2.9, "ramp.foot": 0.45,
              "ramp.head": 2.1, "ramp.low": 1.4})
joint("ramp.left", "ramp.foot", "ramp.low", E=(305, 323), F=(165, 469),
      J=(357, 216), K=(742, 466), L=(518, 218))
joint("ramp.right", "ramp.foot", "ramp.low", E=(369, 322), F=(225, 456),
      J=(416, 206), K=(790, 452), L=(580, 212))
joint("ramp.left", "ramp.head", "west.top", A=(733, 301), B=(1460, 299),
      C=(258, 304), D=(385, 257), E=(345, 178), K=(667, 299), L=(570, 101))
joint("ramp.right", "ramp.head", "west.top", A=(789, 304), B=(1527, 309),
      C=(322, 309), D=(468, 268), E=(395, 173), K=(720, 290), L=(626, 96))
# The south end blends into the bright tube over the ARCADES deck in F.
corners("F", "bridge", ne=(672, 257), nw=(627, 265))
corners("K", "bridge", (1151, 307), (1191, 296), (1085, 231), (1037, 241))
corners("M", "bridge", (560, 289), (604, 282), (500, 214), (470, 233))
corners("E", "bridge", None, None, (898, 174), (842, 181))

# Back beam behind the T.
board("rear", -3.1, 3.6, 2.55, 0.31, 1.85)
corners("A", "rear", (889, 268), (1156, 287))
corners("B", "rear", (1661, 256))
corners("C", "rear", (445, 273), (716, 280), (750, 279))
corners("D", "rear", (673, 203), (1122, 229), (1196, 222))
corners("K", "rear", (420, 235), nw=(415, 216))
corners("E", "rear", (193, 144), (497, 125), (491, 109), (189, 123))
corners("F", "rear", se=(259, 222))

# Handrails above the narrow eastern run. The TV shots show the near
# horizontal bar, while A sees the long member nearly end on.
START.update({"high.left": 0.45, "high.right": 2.15, "high.front": -1.3,
              "high.back": 1.3, "high.z": 2.56})
joint("high.left", "high.front", "high.z", A=(294, 197), B=(928, 201),
      E=(1004, 124), F=(859, 265), J=(1019, 50), M=(719, 252))
joint("high.right", "high.front", "high.z", A=(592, 189), B=(1306, 202),
      F=(1140, 213), M=(988, 192))
joint("high.right", "high.back", "high.z", A=(1457, 170), C=(976, 162),
      E=(1093, 26), F=(847, 129), M=(680, 105))
joint("high.left", "high.back", "high.z", A=(1083, 178), C=(609, 172),
      E=(842, 49), F=(637, 159), M=(485, 138), K=(1100, 175))

# The bottom of the perimeter banners is indistinct and sometimes hidden.
# Place the floor outline only after freezing the camera solution.
board("floor", -1.3, 1.15, 8.6, 8.2, 0)
LOOSE = [
    ("B", "floor", -1, -1, "0", 300, 751),
    ("B", "floor", "?", -1, "0", 318, 860),
    ("B", "floor", -1, "?", "0", 623, 726),
    ("C", "floor", "?", 1, "0", 1462, 645),
    ("K", "floor", -1, 1, "0", 309, 370),
    ("K", "floor", -1, "?", "0", 321, 485),
    ("E", "floor", -1, 1, "0", 115, 308),
    ("E", "floor", "?", 1, "0", 520, 285),
    ("J", "floor", 1, "?", "0", 1139, 258),
    ("F", "floor", 1, "?", "0", 891, 400),
]

# The rail above the CHAT lettering and the lower rail carrying the ramp.
START.update({"chat.left": -4.1, "chat.right": -1.85, "chat.front": -1.35,
              "chat.high": 2.22, "chat.back": 0.1, "chat.low": 1.43})
joint("chat.left", "chat.front", "chat.high", B=(578, 266), J=(141, 280))
joint("chat.right", "chat.front", "chat.high", B=(687, 290), A=(88, 277),
      E=(473, 241), J=(635, 180))
joint("chat.left", "chat.back", "chat.low", E=(55, 350), J=(95, 281), L=(301, 230))
joint("chat.right", "chat.back", "chat.low", B=(1253, 505),
      E=(539, 310), J=(541, 181), L=(741, 197))

# Neither view contributes to the solution above. views.py fits a new
# camera on the other points of that frame for every prediction.
camera("G", -0.96, 0.20, 1720)
corners("G", "spine", ne=(1182, 694), nw=(1105, 675))
corners("G", "cross", (476, 641), nw=(552, 617))
corners("G", "east", ne=(1742, 845), nw=(1639, 799))
corners("G", "south", None, (154, 845), (575, 755))
corners("G", "north", (1421, 691))
corners("G", "bridge", (1334, 593), (1415, 604), (1687, 530))
corners("G", "west", (662, 356), (950, 380), (1010, 375), (732, 345))
corners("G", "rear", (1007, 337), (1302, 352), (1348, 350))
joint("high.left", "high.front", "high.z", G=(270, 281))
joint("high.right", "high.front", "high.z", G=(598, 281))
joint("high.right", "high.back", "high.z", G=(1660, 224))
joint("high.left", "high.back", "high.z", G=(1211, 236))
joint("chat.right", "chat.front", "chat.high", G=(43, 373))

camera("H", 0.53, 0.53, 1510)
corners("H", "spine", (638, 382), None, (494, 213), (445, 224))
corners("H", "spine", ne=(501, 354), nw=(456, 367), feet=True)
corners("H", "cross", (263, 375), (548, 314), (511, 284), (242, 344))
corners("H", "north", (347, 199), (584, 144))
corners("H", "north", (364, 279), (589, 218), None, (298, 226), feet=True)
corners("H", "west", se=(108, 133), ne=(96, 112))
corners("H", "bridge", (530, 146), (576, 133), (464, 78), (425, 89))
joint("high.left", "high.front", "high.z", H=(709, 121))
joint("high.right", "high.front", "high.z", H=(939, 66))
joint("chat.right", "chat.front", "chat.high", H=(318, 284))

# Two additional checks selected after freezing the reconstruction. These
# are new instants in the same recordings, not two new camera stations.
camera("N", -0.94, 0.25, 1610)
corners("N", "spine", se=(461, 628))
corners("N", "cross", sw=(494, 428), nw=(563, 413))
corners("N", "east", (776, 799), (880, 859), (1547, 590), (1446, 562))
corners("N", "east", ne=(1504, 917), nw=(1398, 872), feet=True)
corners("N", "north", (1280, 484), (1741, 591), (1879, 532))
corners("N", "north", se=(1716, 755), ne=(1861, 662), feet=True)
corners("N", "south", ne=(575, 533))
corners("N", "bridge", se=(1287, 405))
corners("N", "west", se=(895, 214), ne=(945, 210))
corners("N", "rear", sw=(909, 177))
joint("high.left", "high.front", "high.z", N=(331, 106))
joint("high.right", "high.front", "high.z", N=(648, 103))
joint("high.right", "high.back", "high.z", N=(1506, 86))
joint("cage.right", "cage.front", "cage.low", N=(1748, 405))
joint("chat.right", "chat.front", "chat.high", N=(111, 197))

# The TV panel covers the near ends of the spine and south deck.
camera("P", 0.15, 0.47, 1300)
corners("P", "spine", ne=(965, 235), nw=(900, 241))
corners("P", "cross", (602, 317), (942, 325), (927, 301), (606, 291))
corners("P", "south", ne=(618, 388), nw=(213, 401))
joint("ramp.left", "ramp.foot", "ramp.low", P=(400, 249))
joint("ramp.right", "ramp.foot", "ramp.low", P=(462, 246))
joint("chat.left", "chat.back", "chat.low", P=(159, 264))
joint("chat.right", "chat.back", "chat.low", P=(637, 244))
joint("chat.right", "chat.front", "chat.high", P=(544, 155))
