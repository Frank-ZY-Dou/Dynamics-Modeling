"""Readings for the arena of "The Storror Chase Off" (Trinity Buoy Wharf, London, 18 December 2016), the first Chase
Tag championship: pixels read one by one in seven frames of World Chase Tag's own videos, from which
arena/make_wct2016.py takes its numbers.

    python arena/measure/views.py arena/measure/wct2016_readings.py      # fits, prints, writes wct2016_readings.fit.json

World Chase Tag drew this arena itself, as a plan without measures, in "Explanation of Team Chase-Off rules"
(youtu.be/_xxfFsWpTuQ, November 2016): that drawing says what stands where.  The measures come from the event's
footage (1920 x 1080, read from enlargements with a 10-pixel grid; the frames are World Chase Tag's and are not
included):

  a22   "Chase Tag Championship Final: Evasion Compilation" (youtu.be/COJKU8s2pMw) at 22.00 s: the camera high behind
        the start, looking north, at its widest
  a04   the same video at 4.00 s: that camera turned to the west side
  a08   the same video at 8.00 s: that camera zoomed in on the west side
  a52   "Chase Tag Championships - Highlights 2" (youtu.be/syj1OCHD7jc) at 52.00 s: that camera turned to the east side
  b84   the compilation at 84.00 s: a hand-held camera low in the south-west, looking north-east
  c10   the highlights at 10.00 s: a hand-held camera low in the south-east, looking north-west
  d47   the compilation at 47.50 s: a hand-held camera in the south-west corner with a long lens, looking east-north-east
        across the arena: it sees from the side what the high camera sees end on

The a-pictures share a place (camA); a hand-held picture is a camera of its own.

WHAT CARRIES THE DEPTH.  The high camera looks through a long lens from 11 m away: fitted alone it can stand anywhere
from 10 to 20 m off, all within 2 pixels.  The three other cameras settle it: the low tables, the sloping board, the
towers, the yellow platform and its rails are read in them too, and d47 looks across the high camera's line of sight.  A check that uses no reading: a sponsor's print
lying flat on a table is foreshortened by the angle of view, and its true proportions are on the videos' end card
(BLOCKHEAD, 1.97 to 1); it gives 15.2 +- 1 degrees at the low tables, this fit 14.1.

Frame while measuring: x east (to the right from behind the start), y north, z up, metres; x = 0 at the west edge of
the east low table, y = 0 at that table's south edge.  Scale: that table is taken 1.05 m wide, as the low tables of
the same kit measured in the arena of 2017; the two long beams whose ends are both in view then come out 2.26 and
2.25 m (2.21 to 2.26 m in 2017).  A man walking in the middle comes out 1.88 m (a22: feet at 790, 745, head at 835,
290), so the scale may be a few per cent large.

Names: lt = the two low tables (L west, R east; their legs are taken to stand 0.03 m inside the corners), dm = the
sloping board of the high table ("THE OCHO"; zs, zn = heights of its south and north edges), tw = the two towers behind
it (long frames on posts; cp = the ends of the cap boards on them, which the high camera reads; tw.s, tw.n = the ends
of the frames, which the south-west camera reads: the two agree to 0.03 m), ye = the platform with the yellow board in
the north-east, yw and yr = the rails on its west and east sides.  The names of SURVEY are listed there.

What was tried and dropped is said where it stood: feet hidden by a nearer beam, the far edge of a table that the
frame does not show, the towers' ends in the south-east picture (clusters of fittings, not read to a corner).
"""
PICTURES = ("a22", "a04", "a08", "a52", "b84", "c10", "d47")
SIZE = {name: (1920, 1080) for name in PICTURES}
CAMERAS = {name: ("camA.x", "camA.y", "camA.z", f"{name}.yaw", f"{name}.pitch", f"{name}.roll", f"{name}.focal") for name in ("a22", "a04", "a08", "a52")}
CAMERAS.update({name: tuple(f"{name}.{k}" for k in ("x", "y", "z", "yaw", "pitch", "roll", "focal")) for name in ("b84", "c10", "d47")})
PIXEL = 3.0
FIXED = {"ltR.w": 0.0, "ltR.e": 1.05, "lt.s": 0.0,
         "nw.top": 0.57, "flC.top": 0.62}      # two heights nothing in view fixes: taken as the yellow platform's, and as the bars it hangs from
A22 = [
    # east low table: top, then feet
    ("a22", "ltR.w", "lt.n", "lt.top", 1124.4, 450.6), ("a22", "ltR.e", "lt.n", "lt.top", 1333.3, 449.9),
    ("a22", "ltR.e", "lt.s", "lt.top", 1376.7, 497.2), ("a22", "ltR.w", "lt.s", "lt.top", 1151.1, 498.8),
    ("a22", "ltR.w+0.03", "lt.s+0.03", "0", 1155.5, 621.0), ("a22", "ltR.e-0.03", "lt.s+0.03", "0", 1365.1, 621.7),
    ("a22", "ltR.w+0.03", "lt.n-0.03", "0", 1123.8, 567.2),
    # the sloping board
    ("a22", "dm.w", "dm.n", "dm.zn", 772.6, 288.1), ("a22", "dm.e", "dm.n", "dm.zn", 1118.9, 288.1),
    ("a22", "dm.w", "dm.s", "dm.zs", 767.0, 340.0), ("a22", "dm.e", "dm.s", "dm.zs", 1122.6, 340.0),
    # tower caps
    ("a22", "twL.w", "cp.n", "tw.top", 760.7, 170.4), ("a22", "twL.e", "cp.n", "tw.top", 804.1, 170.4),
    ("a22", "twL.w", "cp.s", "tw.top", 728.9, 210.4), ("a22", "twL.e", "cp.s", "tw.top", 791.1, 210.4),
    ("a22", "twR.w", "cp.n", "tw.top", 1081.9, 169.6), ("a22", "twR.e", "cp.n", "tw.top", 1124.4, 169.6),
    ("a22", "twR.w", "cp.s", "tw.top", 1098.5, 209.6), ("a22", "twR.e", "cp.s", "tw.top", 1161.5, 209.6),
    # yellow platform
    ("a22", "ye.w", "ye.n", "ye.top", 1455.9, 391.9), ("a22", "ye.e", "ye.n", "ye.top", 1668.9, 391.9),
    ("a22", "ye.e", "ye.s", "ye.top", 1778.1, 465.2), ("a22", "ye.w", "ye.s", "ye.top", 1518.9, 462.2),
    # its two rails: elbows at the ends of the bars
    ("a22", "yw.x", "yw.s", "yw.top", 1511.5, 336.3), ("a22", "yw.x", "yw.n", "yw.top", 1450.4, 301.1),
    ("a22", "yr.x", "yr.n", "yr.top", 1694.8, 286.3), ("a22", "yr.x", "yr.s", "yr.top", 1818.9, 337.0),
]
A04 = [
    ("a04", "ltL.w", "lt.s", "lt.top", 999.1, 483.0), ("a04", "ltL.e", "lt.s", "lt.top", 1229.6, 485.2),
    # the far edge of the west table is not clear in this frame: (1004.6, 432.0) and (1220.9, 433.0) were tried and left out
    ("a04", "ltL.w+0.03", "lt.s+0.03", "0", 1007.2, 616.7), ("a04", "ltL.e-0.03", "lt.s+0.03", "0", 1216.5, 614.6),
    ("a04", "ltR.w", "lt.n", "lt.top", 1589.1, 452.1), ("a04", "ltR.e", "lt.n", "lt.top", 1807.7, 454.4),
    ("a04", "ltR.e", "lt.s", "lt.top", 1850.7, 502.1), ("a04", "ltR.w", "lt.s", "lt.top", 1618.1, 500.9),
    ("a04", "ltR.w+0.03", "lt.s+0.03", "0", 1615.8, 627.7), ("a04", "ltR.e-0.03", "lt.s+0.03", "0", 1835.6, 632.3),
    ("a04", "ltR.w+0.03", "lt.n-0.03", "0", 1583.3, 567.2),
    ("a04", "dm.w", "dm.n", "dm.zn", 1238.4, 278.9), ("a04", "dm.e", "dm.n", "dm.zn", 1588.4, 278.9),
    ("a04", "dm.w", "dm.s", "dm.zs", 1233.2, 332.6), ("a04", "dm.e", "dm.s", "dm.zs", 1591.1, 332.6),
    ("a04", "twL.w", "cp.n", "tw.top", 1225.3, 156.3), ("a04", "twL.e", "cp.n", "tw.top", 1275.3, 156.3),
    ("a04", "twL.w", "cp.s", "tw.top", 1193.7, 195.8), ("a04", "twL.e", "cp.s", "tw.top", 1267.4, 195.8),
    ("a04", "twR.w", "cp.n", "tw.top", 1548.9, 162.6), ("a04", "twR.e", "cp.n", "tw.top", 1598.9, 162.6),
    ("a04", "twR.w", "cp.s", "tw.top", 1556.8, 198.4), ("a04", "twR.e", "cp.s", "tw.top", 1633.2, 198.4),
]
A08 = [
    ("a08", "ltL.w", "lt.s", "lt.top", 1317.1, 601.4), ("a08", "ltL.e", "lt.s", "lt.top", 1621.4, 605.7),
    ("a08", "ltL.w+0.03", "lt.s+0.03", "0", 1320.0, 774.3), ("a08", "ltL.e-0.03", "lt.s+0.03", "0", 1611.4, 771.4),
    ("a08", "twL.w", "cp.n", "tw.top", 1621.1, 169.7), ("a08", "twL.e", "cp.n", "tw.top", 1687.3, 168.4),
    ("a08", "twL.e", "cp.s", "tw.top", 1699.5, 213.0), ("a08", "twL.w", "cp.s", "tw.top", 1580.5, 217.0),
    ("a08", "dm.w", "dm.n", "dm.zn", 1644.1, 327.8), ("a08", "dm.w", "dm.s", "dm.zs", 1629.2, 400.8),
]
A52 = [
    ("a52", "ltR.w", "lt.n", "lt.top", 207.8, 421.1), ("a52", "ltR.e", "lt.n", "lt.top", 423.3, 408.9),
    ("a52", "ltR.e", "lt.s", "lt.top", 465.6, 455.6), ("a52", "ltR.w", "lt.s", "lt.top", 237.8, 472.2),
    ("a52", "ltR.w+0.03", "lt.s+0.03", "0", 246.7, 595.6), ("a52", "ltR.e-0.03", "lt.s+0.03", "0", 463.8, 582.2),
    ("a52", "ltR.w+0.03", "lt.n-0.03", "0", 214.4, 542.2),
    ("a52", "twR.w", "cp.n", "tw.top", 150.0, 136.0), ("a52", "twR.e", "cp.n", "tw.top", 200.0, 134.0),
    ("a52", "twR.e", "cp.s", "tw.top", 238.0, 176.0), ("a52", "twR.w", "cp.s", "tw.top", 154.0, 172.0),
    ("a52", "dm.e", "dm.n", "dm.zn", 196.0, 258.0), ("a52", "dm.e", "dm.s", "dm.zs", 200.0, 306.0),
    ("a52", "ye.w", "ye.n", "ye.top", 542.0, 348.0), ("a52", "ye.e", "ye.n", "ye.top", 752.0, 338.0),
    ("a52", "ye.e", "ye.s", "ye.top", 854.0, 400.0), ("a52", "ye.w", "ye.s", "ye.top", 634.0, 419.2),
    ("a52", "yw.x", "yw.s", "yw.top", 594.0, 290.0), ("a52", "yw.x", "yw.n", "yw.top", 510.0, 242.0),
    ("a52", "yr.x", "yr.s", "yr.top", 884.0, 276.0), ("a52", "yr.x", "yr.n", "yr.top", 774.0, 232.0),
]
B84 = [
    ("b84", "ltL.w", "lt.n", "lt.top", 1047.7, 676.4), ("b84", "ltL.e", "lt.n", "lt.top", 1272.7, 628.2),
    ("b84", "ltL.e", "lt.s", "lt.top", 1606.8, 646.4), ("b84", "ltL.w", "lt.s", "lt.top", 1400.9, 717.3),
    # its feet are behind the beam in the foreground
    ("b84", "ltR.w", "lt.n", "lt.top", 1621.2, 568.5),
    ("b84", "dm.w", "dm.n", "dm.zn", 927.1, 414.5), ("b84", "dm.e", "dm.n", "dm.zn", 1311.4, 379.2),
    ("b84", "dm.e", "dm.s", "dm.zs", 1391.8, 442.7), ("b84", "dm.w", "dm.s", "dm.zs", 1017.3, 481.2),
    # the towers' tops, seen from the side: each is a long frame, north end to the left; the ends are clusters of
    # fittings, read to 20 px.  (First tried as two overlapping bars: wrong; the caps projected from the high camera
    # at 1.5 m fall on these clusters, at 2.0 m they do not.)
    # (read again at 3.3x: the ends of each tower's west bar, the one nearer this camera)
    ("b84", "twL.w", "tw.n", "tw.top", 431.8, 321.5), ("b84", "twL.w", "tw.s", "tw.top", 743.9, 300.3),
    ("b84", "twR.w", "tw.n", "tw.top", 844.4, 306.9), ("b84", "twR.w", "tw.s", "tw.top", 1138.1, 291.3),
]
C10 = [
    ("c10", "ltR.e", "lt.s", "lt.top", 262.7, 827.5), ("c10", "ltR.e", "lt.n", "lt.top", 472.5, 770.6),
    ("c10", "ltR.w", "lt.n", "lt.top", 251.0, 747.8),
    ("c10", "dm.w", "dm.n", "dm.zn", 206.9, 528.3), ("c10", "dm.e", "dm.n", "dm.zn", 534.5, 526.9),
    ("c10", "dm.e", "dm.s", "dm.zs", 458.6, 602.1), ("c10", "dm.w", "dm.s", "dm.zs", 117.2, 586.9),
    ("c10", "ye.w", "ye.s", "ye.top", 746.7, 811.3), ("c10", "ye.e", "ye.s", "ye.top", 1193.3, 853.3),
    ("c10", "ye.e", "ye.n", "ye.top", 1406.7, 753.3),
    ("c10", "yw.x", "yw.s", "yw.top", 693.3, 570.0),
    ("c10", "yr.x", "yr.s", "yr.top", 1250.0, 570.0), ("c10", "yr.x", "yr.n", "yr.top", 1486.7, 516.7),
    # the towers' ends in this picture are clusters of fittings (W tower 242..333 and 533..644, E tower 667..722 and
    # about 933, all near y 425 to 403): not read to a corner, so not in the fit
]
D47 = [
    ("d47", "ltR.w", "lt.n", "lt.top", 341.7, 589.3), ("d47", "ltR.w", "lt.s", "lt.top", 590.7, 598.3),
    ("d47", "ltR.e", "lt.s", "lt.top", 715.0, 565.0), ("d47", "ltR.e", "lt.n", "lt.top", 478.3, 555.0),
    ("d47", "ltL.e", "lt.s", "lt.top", 252.9, 661.2),
    ("d47", "ye.w", "ye.n", "ye.top", 312.9, 533.3), ("d47", "ye.w", "ye.s", "ye.top", 639.4, 550.4),
    ("d47", "ye.e", "ye.s", "ye.top", 780.2, 526.3),
    ("d47", "yw.x", "yw.n", "yw.top", 296.5, 402.7), ("d47", "yw.x", "yw.s", "yw.top", 635.3, 404.7),
    ("d47", "yr.x", "yr.n", "yr.top", 480.2, 394.9), ("d47", "yr.x", "yr.s", "yr.top", 792.4, 392.4),
    ("d47", "dm.e", "dm.s", "dm.zs", 141.2, 475.9),
]
# The east side from two places: the high camera turned east (a52) and the long lens in the south-west corner (d47).
# e1 = the east beam; re = its ramp (w, e = its two edges, foot = where it meets the floor); er = the level rail from
# the beam's west end south to a post (n, s = its ends).  First placed from a52 alone, by a post's foot: 0.3 m too far
# north and 8 cm too low, the ramp 0.5 m too long, and the rail not seen at all; d47 showed it.
EAST = [
    ("a52", "e1.w", "e1.n", "e1.top", 977.5, 437.5), ("a52", "e1.w", "e1.s", "e1.top", 987.0, 455.0),
    ("a52", "e1.e", "e1.n", "e1.top", 1410.0, 425.0), ("d47", "e1.w", "e1.n", "e1.top", 1332.0, 438.0),
    ("a52", "re.w", "re.foot", "0", 1440.0, 795.0), ("a52", "re.e", "re.foot", "0", 1550.0, 780.0),
    ("d47", "re.w", "re.foot", "0", 1765.0, 659.0),
    ("a52", "re.w", "e1.s", "e1.top", 1250.0, 437.0), ("a52", "re.e", "e1.s", "e1.top", 1395.0, 427.0),
    ("d47", "re.w", "e1.s", "e1.top", 1460.0, 445.0),
    ("a52", "er.xn", "er.yn", "er.top", 1014.5, 518.4), ("d47", "er.xn", "er.yn", "er.top", 1418.0, 504.7),
    ("a52", "er.xs", "er.ys", "er.top", 1284.0, 650.0), ("d47", "er.xs", "er.ys", "er.top", 1848.4, 504.7),
    ("d47", "er.xs", "er.ys", "0", 1848.0, 700.0),
]
# Points read in one picture only (the high camera's): each has names of its own, so it is placed by that picture's
# fitted camera and moves nothing else.  A foot is a reading at height 0; a top read over a foot gives a height.
# The two elbows of the north-west rail (nws, nwn) are read in two pictures each: there two rays cross.
# w1, w2 = the two beams of the west side (a, b, c = feet of w1's legs); rw = the ramp from w1 (a, b = where its rails
# meet the floor, c, d = its upper edge); sw = the low platform of the south-west (f = a foot); nw = the north-west
# platform; flW, flE, flC = the front line's west and east beams and its centre board (f = a foot of the east beam);
# e1b = the foot of the pole from the east beam's west end.
SURVEY = [
    ("a08", "w1a.x", "w1a.y", "0", 609.8, 862.0), ("a08", "w1a.x", "w1a.y", "w1.top", 612.0, 612.0), ("a08", "w1b.x", "w1b.y", "0", 648.8, 862.9),
    ("a08", "w1c.x", "w1c.y", "0", 41.5, 843.4), ("a08", "w1ne.x", "w1ne.y", "w1.top", 630.0, 611.0), ("a08", "w1se.x", "w1se.y", "w1.top", 609.0, 632.0),
    ("a08", "rwa.x", "rwa.y", "0", 1053.8, 897.5), ("a08", "rwb.x", "rwb.y", "0", 1101.7, 830.8), ("a08", "rwc.x", "rwc.y", "w1.top", 678.7, 610.4),
    ("a08", "rwd.x", "rwd.y", "w1.top", 731.9, 580.6), ("a08", "w2ne.x", "w2ne.y", "w1.top", 795.7, 501.9), ("a08", "w2se.x", "w2se.y", "w1.top", 774.5, 522.1),
    ("a08", "w2nw.x", "w2nw.y", "w1.top", 209.0, 500.0), ("a08", "swf.x", "swf.y", "0", 655.0, 990.0), ("a08", "swf.x", "swf.y", "sw.top", 650.0, 872.0),
    ("a04", "swne.x", "swne.y", "sw.top", 500.0, 700.0), ("a04", "swse.x", "swse.y", "sw.top", 470.0, 780.0), ("a22", "nwnw.x", "nwnw.y", "nw.top", 239.3, 375.4),
    ("a22", "nwne.x", "nwne.y", "nw.top", 373.0, 374.0), ("a22", "nwse.x", "nwse.y", "nw.top", 360.7, 431.4), ("a22", "nwsw.x", "nwsw.y", "nw.top", 137.5, 434.3),
    ("a22", "nws.x", "nws.y", "nwrail.top", 371.4, 330.7), ("b84", "nws.x", "nws.y", "nwrail.top", 462.0, 462.0), ("a22", "nwn.x", "nwn.y", "nwrail.top", 455.0, 270.0),
    ("b84", "nwn.x", "nwn.y", "nwrail.top", 160.0, 458.0), ("a22", "flWne.x", "flWne.y", "fl.top", 608.0, 828.0), ("a22", "flWse.x", "flWse.y", "fl.top", 612.0, 868.0),
    ("a22", "flEnw.x", "flEnw.y", "fl.top", 1282.0, 822.0), ("a22", "flEsw.x", "flEsw.y", "fl.top", 1276.0, 868.0), ("a22", "flCnw.x", "flCnw.y", "flC.top", 693.3, 909.4),
    ("a22", "flCne.x", "flCne.y", "flC.top", 1198.9, 906.7), ("a22", "flCsw.x", "flCsw.y", "flC.top", 679.4, 984.4), ("a22", "flCse.x", "flCse.y", "flC.top", 1218.3, 981.7),
    ("a52", "flEf.x", "flEf.y", "0", 1361.5, 939.2), ("a52", "flEf.x", "flEf.y", "fl.top", 1391.0, 707.0), ("a52", "flEnw2.x", "flEnw2.y", "fl.top", 377.2, 789.6),
    ("a52", "flEsw2.x", "flEsw2.y", "fl.top", 389.0, 833.0), ("a52", "flEne.x", "flEne.y", "fl.top", 1385.1, 687.2), ("a52", "flEse.x", "flEse.y", "fl.top", 1396.9, 726.6),
    
    ("a22", "e1b.x", "e1b.y", "0", 1743.0, 789.0),
    
]
READINGS = A22 + A04 + A08 + A52 + B84 + C10 + D47
# Placed after the fit, with the cameras held: the east side (read in dark and blurred parts of two pictures) and what
# one picture alone shows.
LOOSE = EAST + SURVEY
START = {
    "camA.x": -1.6, "camA.y": -10.3, "camA.z": 3.5,
    "a22.yaw": 0.03, "a22.pitch": 0.30, "a22.roll": 0.0, "a22.focal": 2350.0,
    "a04.yaw": -0.14, "a04.pitch": 0.30, "a04.roll": 0.0, "a04.focal": 2350.0,
    "a08.yaw": -0.2, "a08.pitch": 0.29, "a08.roll": 0.0, "a08.focal": 3000.0,
    "a52.yaw": 0.36, "a52.pitch": 0.31, "a52.roll": 0.0, "a52.focal": 2350.0,
    "b84.x": -7.3, "b84.y": -2.7, "b84.z": 1.4, "b84.yaw": 0.87, "b84.pitch": 0.08, "b84.roll": 0.0, "b84.focal": 2700.0,
    "d47.x": -8.8, "d47.y": -5.0, "d47.z": 1.67, "d47.yaw": 1.18, "d47.pitch": 0.087, "d47.roll": 0.0, "d47.focal": 3070.0,
    "c10.x": 5.5, "c10.y": -3.3, "c10.z": 1.6, "c10.yaw": -0.58, "c10.pitch": 0.06, "c10.roll": 0.0, "c10.focal": 2000.0,
    "lt.n": 0.8, "lt.top": 0.62,
    "ltL.w": -2.8, "ltL.e": -1.75,
    "dm.w": -1.85, "dm.e": 0.0, "dm.s": 1.6, "dm.n": 2.0, "dm.zs": 1.1, "dm.zn": 1.4,
    "twL.w": -1.95, "twL.e": -1.55, "twR.w": 0.15, "twR.e": 0.5, "tw.s": 2.9, "tw.n": 4.9, "tw.top": 1.58, "cp.s": 3.0, "cp.n": 4.6,
    "ye.w": 1.9, "ye.e": 3.1, "ye.s": 0.8, "ye.n": 2.1, "ye.top": 0.57,
    "yw.x": 1.9, "yw.s": 0.8, "yw.n": 1.85, "yw.top": 1.2, "yr.x": 3.55, "yr.s": 0.8, "yr.n": 2.3, "yr.top": 1.2,
    # first guesses for the surveyed points
    "w1a.x": -4.95, "w1a.y": -1.32, "w1b.x": -4.82, "w1b.y": -1.3, "w1c.x": -6.94, "w1c.y": -1.45, "w1ne.x": -4.84, "w1ne.y": -1.29, "w1se.x": -4.82, "w1se.y": -1.55, "rwa.x": -3.44, "rwa.y": -1.41, "rwb.x": -3.42, "rwb.y": -0.75, "rwc.x": -4.69, "rwc.y": -1.27, "rwd.x": -4.63, "rwd.y": -0.87, "w2ne.x": -4.75, "w2ne.y": 0.27, "w2se.x": -4.74, "w2se.y": -0.05, "w2nw.x": -6.98, "w2nw.y": 0.03, "swf.x": -4.44, "swf.y": -2.37, "swne.x": -4.42, "swne.y": -2.49, "swse.x": -4.26, "swse.y": -3.29, "nwnw.x": -4.87, "nwnw.y": 2.88, "nwne.x": -4.12, "nwne.y": 2.93, "nwse.x": -3.92, "nwse.y": 1.51, "nwsw.x": -5.04, "nwsw.y": 1.43, "flWne.x": -2.06, "flWne.y": -4.52, "flWse.x": -2.02, "flWse.y": -4.79, "flEnw.x": -0.17, "flEnw.y": -4.5, "flEsw.x": -0.24, "flEsw.y": -4.82, "flCnw.x": -1.83, "flCnw.y": -4.49, "flCne.x": -0.4, "flCne.y": -4.5, "flCsw.x": -1.84, "flCsw.y": -4.96, "flCse.x": -0.41, "flCse.y": -4.97, "flEf.x": 3.02, "flEf.y": -4.66, "flEnw2.x": -0.24, "flEnw2.y": -4.51, "flEsw2.x": -0.27, "flEsw2.y": -4.81, "flEne.x": 3.06, "flEne.y": -4.59, "flEse.x": 2.88, "flEse.y": -4.91, "w1.top": 0.85, "sw.top": 0.38, "fl.top": 0.88, "e1.top": 1.0,
    "nws.x": -3.86, "nws.y": 1.62, "nwn.x": -3.67, "nwn.y": 3.23, "nwrail.top": 1.15,
    "e1b.x": 2.12, "e1b.y": -2.10,
    "e1.w": 2.8, "e1.e": 4.9, "e1.s": -2.23, "e1.n": -1.94, "re.w": 4.15, "re.e": 4.75, "re.foot": -3.58,
    "er.xn": 2.83, "er.yn": -2.23, "er.xs": 3.2, "er.ys": -3.92, "er.top": 0.79,
}
