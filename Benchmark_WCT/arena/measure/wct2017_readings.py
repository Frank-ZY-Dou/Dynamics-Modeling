"""Readings for the arena of World Chase Tag 2 (York Hall, London, July 2017): pixels read one by one in seven frames of
World Chase Tag's own videos, from which arena/make_wct2017.py takes its numbers.

    python arena/measure/views.py arena/measure/wct2017_readings.py      # fits, prints, writes wct2017_readings.fit.json

No drawing of this arena is public.  The frames (1280 x 720, read from enlargements with a 10-pixel grid; the frames
themselves are World Chase Tag's and are not included):

  v85   "WCT 2 - Match 4 - Super Hunters v PK Monsters" (youtu.be/D28gAjgfK3s) at 85.00 s: the camera behind the
        Starter Plate, looking north over the arena
  s15   the same video at 15.00 s: that camera turned to the east side and zoomed in
  s50   "WCT 2 - Match 3 - UGen v Fluidity" (youtu.be/NNWmfR43i_A) at 50.00 s: that camera, nobody on the plate
  sJ    "WCT 2 - Best Chase Compilation" (youtu.be/JQD8VCk1YMY) at 110.00 s: that camera at its widest
  o15   "WCT 2 - Match 2 - Blacklist v Super Hunters" (youtu.be/B7enw5abAxQ) at 15.00 s: the high camera on the north
        side, looking south and down; in it east is to the left
  o195  the same video at 195.00 s: that camera over the north half
  oJ    the compilation at 45.00 s: that camera at a wide zoom.  The high table is not in this frame and a table
        stands near the front line's east end: another day's set-up.  Only what the match frames confirm is read.

Each camera is taken as one camera on one stand: the four south pictures share a place (camS), the three north
pictures another (camN; fitted apart they come out within 2 m of one another).

Frame: x east (to the right from behind the Starter Plate), y north, z up, metres; x = 0 at the east end of the front
line's west beam, y = 0 at the south edge of the front line.  Scale: that west beam is taken as 2.44 m, one 8 ft board.

Names: fl = front line (L west beam, C centre beam, R east beam; p = its posts), E1 = the short beam beyond its east
end posts, sp = Starter Plate, tr = the tray, st = the plank from the tray to the west beam, sq = the table west of the
tray, bn = the low bench, w1 and w2 = the two beams by the west border, lr = the ramp up to the bar joining their east
ends (lr.g: where its rails meet the floor), rr = the ramp from the bench, E2 = the long beam on the east side,
lt = the two low tables (L, R), ht = the high table over the plank between them (ht.ban: lower edge of the banner on
its south face), pr = the platform with the green board, bB = the beam north-west of it, bA = the beam with a banner
north of the low tables, LN and LE = the two long beams of the L in the north-west, pl = the caged platform.
Heights nothing fixes are in FIXED: the beams of the north are seen from the north camera only.
"""
SIZE = {name: (1280, 720) for name in ("v85", "s15", "s50", "sJ", "o15", "o195", "oJ")}
CAMERAS = {**{name: ("camS.x", "camS.y", "camS.z", f"{name}.yaw", f"{name}.pitch", f"{name}.roll", f"{name}.focal") for name in ("v85", "s15", "s50", "sJ")},
           **{name: ("camN.x", "camN.y", "camN.z", f"{name}.yaw", f"{name}.pitch", f"{name}.roll", f"{name}.focal") for name in ("o15", "o195", "oJ")}}
PIXEL = 2.0
FIXED = {"flL.w": -2.44, "flL.e": 0.0, "fl.s": 0.0, "L.top": 0.95, "bA.top": 0.90}
# ---- v85 and o15
V85_O15 = [
    # front line, west beam: top face, then the feet of its end posts
    ("v85", "flL.w", "fl.n", "flL.top", 55.5, 208.0), ("v85", "flL.e", "fl.n", "flL.top", 486.4, 207.6),
    ("v85", "flL.w", "fl.s", "flL.top", 53.8, 222.0), ("v85", "flL.e", "fl.s", "flL.top", 489.0, 222.6),
    ("v85", "pL.x", "p.y", "0", 76.3, 407.5), ("v85", "pLC.x", "p.y", "0", 485.5, 410.0),
    # centre beam (lower, narrower)
    ("v85", "flC.w", "fl.n", "flC.top", 490.6, 250.6), ("v85", "flC.e", "fl.n", "flC.top", 783.6, 250.6),
    ("v85", "flC.w", "fl.s", "flC.top", 488.3, 268.6), ("v85", "flC.e", "fl.s", "flC.top", 786.4, 268.6),
    ("v85", "pCR.x", "p.y", "0", 786.0, 406.3),
    # east beam
    ("v85", "flR.w", "fl.n", "flR.top", 788.4, 206.8), ("v85", "flR.e", "fl.n", "flR.top", 1206.1, 203.9),
    ("v85", "flR.w", "fl.s", "flR.top", 785.9, 222.7), ("v85", "flR.e", "fl.s", "flR.top", 1220.0, 218.4),
    ("v85", "pR.x", "p.y", "0", 1191.6, 403.4),
    # low tables behind the middle
    ("v85", "ltL.w", "lt.n", "lt.top", 398.9, 121.1), ("v85", "ltL.e", "lt.n", "lt.top", 516.9, 121.1),
    ("v85", "ltL.w", "lt.s", "lt.top", 378.1, 146.9), ("v85", "ltL.e", "lt.s", "lt.top", 511.4, 146.9),
    ("v85", "ltR.w", "lt.n", "lt.top", 730.8, 121.1), ("v85", "ltR.e", "lt.n", "lt.top", 853.1, 121.1),
    ("v85", "ltR.w", "lt.s", "lt.top", 733.6, 146.9), ("v85", "ltR.e", "lt.s", "lt.top", 871.1, 146.9),
    ("v85", "ltL.e", "lt.s", "0", 510.0, 219.2), ("v85", "ltR.w", "lt.s", "0", 740.6, 220.0),
    # the tray behind the west beam, with its feet, and the plank from it to the beam
    ("v85", "tr.w", "tr.n", "tr.top", 267.0, 156.8), ("v85", "tr.e", "tr.n", "tr.top", 455.5, 157.5),
    ("v85", "tr.w", "tr.s", "tr.top", 250.5, 179.5),
    ("v85", "tr.w", "tr.s", "0", 262.5, 296.0), ("v85", "tr.w", "tr.n", "0", 285.0, 266.0),
    ("v85", "tr.e", "tr.s", "0", 453.8, 295.0), ("v85", "tr.e", "tr.n", "0", 462.5, 267.5),
    ("v85", "st.w", "tr.s", "tr.top", 355.0, 177.0), ("v85", "st.e", "tr.s", "tr.top", 405.5, 177.0),
    ("v85", "st.w", "fl.n", "flL.top", 296.3, 207.5), ("v85", "st.e", "fl.n", "flL.top", 358.0, 207.5),
    # the low bench behind the east beam, with three feet
    ("v85", "bn.w", "bn.n", "bn.top", 921.1, 233.7), ("v85", "bn.e", "bn.n", "bn.top", 992.9, 233.7),
    ("v85", "bn.w", "bn.s", "bn.top", 935.0, 265.3), ("v85", "bn.e", "bn.s", "bn.top", 1013.2, 265.3),
    ("v85", "bn.w", "bn.s", "0", 938.9, 308.7), ("v85", "bn.e", "bn.s", "0", 1006.1, 308.7),
    ("v85", "bn.w", "bn.n", "0", 915.3, 269.2),
    # the Starter Plate: top face, and the foot of its south face
    ("v85", "sp.w", "sp.n", "sp.top", 520.6, 566.1), ("v85", "sp.e", "sp.n", "sp.top", 762.8, 565.3),
    ("v85", "sp.e", "sp.s", "sp.top", 778.9, 666.1), ("v85", "sp.w", "sp.s", "sp.top", 507.8, 666.7),
    ("v85", "sp.w", "sp.s", "0", 502.2, 700.0), ("v85", "sp.e", "sp.s", "0", 784.4, 700.0),
    # the high platform: top edge of its south face, and the lower edge of the banner on it
    ("v85", "ht.w", "lt.s", "ht.top", 525.4, 31.7), ("v85", "ht.e", "lt.s", "ht.top", 727.5, 31.3),
    ("v85", "ht.w", "lt.s", "ht.ban", 522.3, 62.1), ("v85", "ht.e", "lt.s", "ht.ban", 730.0, 61.5),
    ("v85", "ltR.e", "lt.s", "0", 866.7, 203.1),
    # the platforms with yellow logos at the back
    ("v85", "pr.w", "pr.n", "pr.top", 927.5, 90.2), ("v85", "pr.w", "pr.s", "pr.top", 956.8, 123.3),
    ("v85", "pr.e", "pr.n", "pr.top", 1092.1, 89.5), ("v85", "pr.e", "pr.s", "pr.top", 1115.8, 122.1),
    ("v85", "pr.w", "pr.s", "0", 960.0, 181.0),
    # ---- overhead frame o15 (south is up, east is left) ----
    # centre beam: its four top corners and the feet of its two posts
    ("o15", "flC.e", "fl.s", "flC.top", 159.3, 104.0), ("o15", "flC.e", "fl.n", "flC.top", 150.7, 128.3),
    ("o15", "flC.w", "fl.s", "flC.top", 360.0, 107.3), ("o15", "flC.w", "fl.n", "flC.top", 361.7, 134.0),
    ("o15", "pCR.x", "p.y", "0", 175.0, 210.7), ("o15", "pLC.x", "p.y", "0", 381.7, 218.3),
    # west beam: its east end (the west end is behind a man)
    ("o15", "flL.e", "fl.s", "flL.top", 362.7, 81.3), ("o15", "flL.e", "fl.n", "flL.top", 362.0, 110.0),
    # the plank and the tray
    ("o15", "st.e", "fl.n", "flL.top", 454.0, 109.3), ("o15", "st.w", "fl.n", "flL.top", 500.7, 110.7),
    ("o15", "st.e", "tr.s", "tr.top", 406.7, 280.7), ("o15", "st.w", "tr.s", "tr.top", 458.3, 281.7),
    ("o15", "tr.e", "tr.s", "tr.top", 360.7, 280.7), ("o15", "tr.w", "tr.s", "tr.top", 565.0, 290.7),
    ("o15", "tr.e", "tr.n", "tr.top", 338.7, 349.3), ("o15", "tr.w", "tr.n", "tr.top", 560.7, 355.3),
    # the square table west of the tray, with two feet
    ("o15", "sq.e", "sq.s", "sq.top", 652.9, 177.1), ("o15", "sq.w", "sq.s", "sq.top", 821.7, 181.7),
    ("o15", "sq.w", "sq.n", "sq.top", 822.5, 278.3), ("o15", "sq.e", "sq.n", "sq.top", 640.4, 274.2),
    ("o15", "sq.e", "sq.n", "0", 646.7, 345.0), ("o15", "sq.w", "sq.n", "0", 813.3, 347.1),
    # the two long beams by the west border (taken as equally high), with the feet of the northern one's posts
    ("o15", "w1.e", "w1.s", "w.top", 742.5, 350.0), ("o15", "w1.w", "w1.s", "w.top", 1117.5, 363.8),
    ("o15", "w1.w", "w1.n", "w.top", 1119.6, 398.3), ("o15", "w1.e", "w1.n", "w.top", 735.0, 386.7),
    ("o15", "w2.e", "w2.s", "w.top", 730.0, 535.4), ("o15", "w2.w", "w2.s", "w.top", 1163.3, 563.8),
    ("o15", "w2.w", "w2.n", "w.top", 1169.6, 603.3), ("o15", "w2.e", "w2.n", "w.top", 723.8, 580.4),
    ("o15", "w2.e", "w2.n", "0", 730.0, 695.0), ("o15", "w2.w", "w2.n", "0", 1125.8, 699.2),
    # the Starter Plate
    ("o15", "sp.e", "sp.s", "sp.top", 308.3, 6.0), ("o15", "sp.w", "sp.s", "sp.top", 409.3, 6.0),
    ("o15", "sp.w", "sp.n", "sp.top", 414.0, 32.0), ("o15", "sp.e", "sp.n", "sp.top", 300.7, 32.0),
]
# ---- s50
S50 = [
    # front line: the west beam's two ends, the centre beam, the east beam's west end, the feet of the two middle posts
    ("s50", "flL.w", "fl.n", "flL.top", 84.7, 195.0), ("s50", "flL.w", "fl.s", "flL.top", 73.5, 211.5),
    ("s50", "flL.e", "fl.n", "flL.top", 512.0, 196.2), ("s50", "flL.e", "fl.s", "flL.top", 513.0, 208.5),
    ("s50", "flC.w", "fl.n", "flC.top", 513.5, 239.5), ("s50", "flC.e", "fl.n", "flC.top", 818.0, 239.5),
    ("s50", "flC.w", "fl.s", "flC.top", 512.0, 255.5), ("s50", "flC.e", "fl.s", "flC.top", 820.0, 255.5),
    ("s50", "pLC.x", "p.y", "0", 509.0, 401.0), ("s50", "pCR.x", "p.y", "0", 813.0, 400.0),
    ("s50", "flR.w", "fl.n", "flR.top", 818.5, 197.0), ("s50", "flR.w", "fl.s", "flR.top", 817.5, 209.6),
    # the row of low tables: its four outer corners, and two feet
    ("s50", "ltL.w", "lt.n", "lt.top", 422.9, 110.0), ("s50", "ltL.w", "lt.s", "lt.top", 402.1, 132.9),
    ("s50", "ltR.e", "lt.n", "lt.top", 891.4, 110.0), ("s50", "ltR.e", "lt.s", "lt.top", 905.0, 133.5),
    ("s50", "ltL.e", "lt.s", "0", 533.8, 207.3), ("s50", "ltR.w", "lt.s", "0", 769.2, 208.5),
    # the high table: the banner on its south face
    ("s50", "ht.w", "lt.s", "ht.top", 550.7, 17.9), ("s50", "ht.e", "lt.s", "ht.top", 755.7, 17.9),
    ("s50", "ht.w", "lt.s", "ht.ban", 547.9, 48.6), ("s50", "ht.e", "lt.s", "ht.ban", 759.3, 48.6),
    # the Starter Plate: its top face, and the foot of its south face
    ("s50", "sp.w", "sp.n", "sp.top", 543.6, 562.7), ("s50", "sp.e", "sp.n", "sp.top", 793.6, 562.7),
    ("s50", "sp.e", "sp.s", "sp.top", 805.0, 665.0), ("s50", "sp.w", "sp.s", "sp.top", 530.0, 665.0),
    ("s50", "sp.w", "sp.s", "0", 524.5, 696.5), ("s50", "sp.e", "sp.s", "0", 812.7, 696.5),
    # the tray: its top face
    ("s50", "tr.w", "tr.n", "tr.top", 298.5, 143.5), ("s50", "tr.w", "tr.s", "tr.top", 272.5, 164.7),
    ("s50", "tr.e", "tr.n", "tr.top", 482.0, 144.6), ("s50", "tr.e", "tr.s", "tr.top", 485.5, 163.0),
]
# ---- o195
O195 = [
    # the east low table: its four top corners and two feet under its north edge
    ("o195", "ltR.e", "lt.s", "lt.top", 419.6, 15.2), ("o195", "ltR.w", "lt.s", "lt.top", 515.2, 54.3),
    ("o195", "ltR.w", "lt.n", "lt.top", 439.1, 130.4), ("o195", "ltR.e", "lt.n", "lt.top", 347.8, 82.6),
    ("o195", "ltR.e", "lt.n", "0", 366.5, 132.6), ("o195", "ltR.w", "lt.n", "0", 456.5, 169.6),
    # the west low table: three top corners and two feet
    ("o195", "ltL.w", "lt.s", "lt.top", 820.5, 152.3), ("o195", "ltL.w", "lt.n", "lt.top", 759.1, 240.9),
    ("o195", "ltL.e", "lt.n", "lt.top", 645.5, 197.7),
    ("o195", "ltL.w", "lt.n", "0", 763.6, 288.6), ("o195", "ltL.e", "lt.n", "0", 647.7, 245.5),
    # the platform with the green logo: its two west corners
    ("o195", "pr.w", "pr.s", "pr.top", 256.5, 65.2), ("o195", "pr.w", "pr.n", "pr.top", 158.7, 163.0),
]
# ---- s15
S15 = [
    ("s15", "ltR.e", "lt.n", "lt.top", 200.0, 406.4), ("s15", "ltR.e", "lt.s", "lt.top", 234.1, 446.4),
    ("s15", "pr.w", "pr.s", "pr.top", 371.8, 400.9), ("s15", "pr.e", "pr.s", "pr.top", 621.8, 396.4),
    ("s15", "pr.e", "pr.n", "pr.top", 566.0, 350.0),
    ("s15", "pr.w", "pr.s", "0", 391.8, 498.2), ("s15", "pr.e", "pr.s", "0", 618.2, 492.7),
    ("s15", "flR.e", "fl.n", "flR.top", 778.6, 514.3), ("s15", "flR.e", "fl.s", "flR.top", 786.7, 546.2),
    ("s15", "bn.e", "bn.n", "bn.top", 447.7, 581.4), ("s15", "bn.e", "bn.s", "bn.top", 482.7, 631.4),
]
# ---- oJ
OJ = [
    ("oJ", "ltR.e", "lt.s", "lt.top", 325.5, 329.1), ("oJ", "ltR.w", "lt.s", "lt.top", 441.4, 366.4),
    ("oJ", "ltR.w", "lt.n", "lt.top", 364.1, 449.1), ("oJ", "ltR.e", "lt.n", "lt.top", 241.4, 411.8),
    ("oJ", "ltR.e", "lt.n", "0", 261.8, 466.4), ("oJ", "ltR.w", "lt.n", "0", 368.6, 505.0),
    ("oJ", "ltL.w", "lt.s", "lt.top", 800.5, 476.4), ("oJ", "ltL.w", "lt.n", "lt.top", 739.1, 580.0),
    ("oJ", "ltL.e", "lt.n", "lt.top", 591.4, 534.5),
    ("oJ", "ltL.e", "lt.n", "0", 595.9, 589.1), ("oJ", "ltL.w", "lt.n", "0", 741.4, 632.3),
    ("oJ", "pCR.x", "p.y", "0", 668.3, 173.9), ("oJ", "pLC.x", "p.y", "0", 820.4, 210.0),
    ("oJ", "flL.e", "fl.s", "flL.top", 827.8, 100.9), ("oJ", "flL.e", "fl.n", "flL.top", 831.3, 117.4),
    ("oJ", "st.e", "fl.n", "flL.top", 896.5, 134.8), ("oJ", "st.w", "fl.n", "flL.top", 937.8, 143.5),
    ("oJ", "st.e", "tr.s", "tr.top", 831.3, 256.5), ("oJ", "st.w", "tr.s", "tr.top", 877.0, 260.9),
    ("oJ", "tr.e", "tr.s", "tr.top", 796.5, 256.5), ("oJ", "tr.w", "tr.s", "tr.top", 957.4, 297.8),
    ("oJ", "tr.e", "tr.n", "tr.top", 770.4, 300.0), ("oJ", "tr.w", "tr.n", "tr.top", 927.0, 347.8),
    ("oJ", "sq.e", "sq.s", "sq.top", 1077.0, 222.6), ("oJ", "sq.w", "sq.s", "sq.top", 1196.5, 247.8),
    ("oJ", "sq.w", "sq.n", "sq.top", 1177.0, 332.6), ("oJ", "sq.e", "sq.n", "sq.top", 1018.3, 291.3),
    ("oJ", "sp.e", "sp.s", "sp.top", 807.4, 34.8), ("oJ", "sp.w", "sp.s", "sp.top", 894.3, 43.5),
    ("oJ", "sp.w", "sp.n", "sp.top", 874.8, 71.7), ("oJ", "sp.e", "sp.n", "sp.top", 787.8, 63.0),
]
# ---- sJ
SJ = [
    ("sJ", "flL.w", "fl.n", "flL.top", 232.0, 306.2), ("sJ", "flL.w", "fl.s", "flL.top", 224.0, 320.5),
    ("sJ", "flL.e", "fl.n", "flL.top", 582.0, 306.2), ("sJ", "flL.e", "fl.s", "flL.top", 583.5, 320.5),
    ("sJ", "flC.w", "fl.n", "flC.top", 582.0, 339.5), ("sJ", "flC.e", "fl.n", "flC.top", 834.0, 339.5),
    ("sJ", "flC.w", "fl.s", "flC.top", 581.0, 356.2), ("sJ", "flC.e", "fl.s", "flC.top", 836.0, 356.2),
    ("sJ", "pLC.x", "p.y", "0", 578.6, 472.9), ("sJ", "pCR.x", "p.y", "0", 835.7, 472.9),
    ("sJ", "pL.x", "p.y", "0", 242.9, 470.5), ("sJ", "flR.w", "fl.n", "flR.top", 835.7, 306.2),
]
# ---- parts read in several of these frames
NEW = [
    ("s15", "E2.w", "E2.n", "E2.top", 647.6, 372.4), ("s15", "E2.e", "E2.n", "E2.top", 1090.5, 355.7),
    ("oJ", "E2.e", "E2.s", "E2.top", 42.9, 120.0), ("oJ", "E2.e", "E2.n", "E2.top", 30.4, 137.1),
    ("oJ", "E2.w", "E2.s", "E2.top", 244.6, 165.7), ("oJ", "E2.w", "E2.n", "E2.top", 200.0, 179.3),
    ("oJ", "E2.w", "E2.n", "0", 241.1, 276.4),
    ("s15", "E1.w", "fl.n", "E1.top", 831.0, 512.0), ("s15", "E1.e", "fl.n", "E1.top", 997.6, 510.5),
    ("s15", "E1.e", "fl.s", "E1.top", 1050.0, 551.4), ("s15", "E1.w", "fl.s", "E1.top", 831.0, 555.7),
    ("oJ", "rr.hi", "rr.s", "rr.zhi", 314.3, 133.6), ("oJ", "rr.hi", "rr.n", "rr.zhi", 291.1, 153.2),
    ("oJ", "rr.lo", "rr.s", "rr.zlo", 425.0, 201.4), ("oJ", "rr.lo", "rr.n", "rr.zlo", 396.4, 224.6),
    ("s15", "rr.hi", "rr.n", "rr.zhi", 722.0, 459.0), ("s15", "rr.hi", "rr.s", "rr.zhi", 743.0, 483.0),
    ("s15", "rr.lo", "rr.n", "rr.zlo", 450.0, 583.6), ("s15", "rr.lo", "rr.s", "rr.zlo", 475.0, 611.8),
    ("oJ", "bn.e", "bn.s", "bn.top", 433.9, 190.7), ("oJ", "bn.w", "bn.s", "bn.top", 489.3, 206.8),
    ("oJ", "bn.w", "bn.n", "bn.top", 441.1, 247.9), ("oJ", "bn.e", "bn.n", "bn.top", 385.7, 240.7),
    ("oJ", "lr.hi", "lr.s", "lr.zhi", 1072.8, 438.4), ("oJ", "lr.hi", "lr.n", "lr.zhi", 1058.8, 504.1),
    ("oJ", "lr.lo", "lr.s", "lr.zlo", 944.7, 465.0), ("oJ", "lr.lo", "lr.n", "lr.zlo", 927.5, 518.1),
    ("oJ", "lr.g", "lr.s", "0", 885.3, 475.9), ("oJ", "lr.g", "lr.n", "0", 860.3, 535.3),
    ("o195", "lr.hi", "lr.s", "lr.zhi", 1050.0, 138.6), ("o195", "lr.hi", "lr.n", "lr.zhi", 1027.3, 195.5),
    ("o195", "lr.lo", "lr.s", "lr.zlo", 943.2, 152.3), ("o195", "lr.lo", "lr.n", "lr.zlo", 927.3, 200.0),
    ("o195", "lr.g", "lr.s", "0", 895.5, 159.1), ("o195", "lr.g", "lr.n", "0", 870.5, 209.1),
    ("oJ", "w1.e", "w1.s", "w.top", 1093.1, 372.8), ("oJ", "w1.e", "w1.n", "w.top", 1086.9, 399.4),
    ("oJ", "w2.e", "w2.s", "w.top", 1047.8, 522.8), ("oJ", "w2.e", "w2.n", "w.top", 1035.3, 558.8),
    ("s50", "bB.w", "bB.n", "bB.top", 815.2, 25.9), ("s50", "bB.e", "bB.n", "bB.top", 947.9, 25.9),
    ("s50", "bB.w", "bB.s", "bB.top", 815.2, 34.5), ("s50", "bB.e", "bB.s", "bB.top", 947.9, 34.5),
    ("s50", "bB.e", "bB.s", "0", 949.0, 130.0),
    ("s15", "bB.w", "bB.n", "bB.top", 75.0, 274.5), ("s15", "bB.e", "bB.n", "bB.top", 291.0, 281.4),
    ("s15", "bB.w", "bB.s", "bB.top", 75.0, 288.0), ("s15", "bB.e", "bB.s", "bB.top", 291.0, 290.0),
    ("o195", "bB.w", "bB.n", "bB.top", 250.0, 203.0), ("o195", "bB.e", "bB.n", "bB.top", 133.0, 152.0),
    ("o195", "bA.e", "bA.n", "bA.top", 323.9, 173.9), ("o195", "bA.e", "bA.s", "bA.top", 332.6, 161.7),
    ("o195", "bA.w", "bA.s", "bA.top", 576.0, 251.3),
    ("oJ", "bA.e", "bA.s", "bA.top", 250.5, 498.2), ("oJ", "bA.e", "bA.n", "bA.top", 205.0, 518.6),
    ("oJ", "bA.w", "bA.s", "bA.top", 516.4, 595.9), ("oJ", "bA.w", "bA.n", "bA.top", 475.5, 618.6),
    ("o195", "LN.e", "LN.s", "L.top", 485.0, 284.2), ("o195", "LN.w", "LN.s", "L.top", 532.9, 305.0),
    ("o195", "LE.w", "LE.s", "L.top", 778.8, 493.8), ("o195", "LE.w", "LE.n", "L.top", 749.6, 543.8),
    ("o195", "LN.w", "LE.s", "L.top", 532.9, 350.0), ("o195", "LN.w", "LE.n", "L.top", 468.3, 388.3),
    ("o195", "pl.e", "pl.s", "pr.top", 857.8, 416.1), ("o195", "pl.w", "pl.s", "pr.top", 1033.9, 481.3),
    ("o195", "pl.w", "pl.n", "pr.top", 960.0, 698.7), ("o195", "pl.e", "pl.n", "pr.top", 762.2, 620.4),
]
READINGS = V85_O15 + S50 + O195 + S15 + OJ + SJ + NEW
# First guesses: the numbers of the last fit, so that a fit from here settles at once.
START = {
    "E1.e": 5.0589, "E1.top": 1.0803, "E1.w": 4.3123, "E2.e": 6.8402, "E2.n": 3.5638, "E2.s": 3.2408,
    "E2.top": 1.051, "E2.w": 4.5766, "LE.n": 7.8724, "LE.s": 7.4343, "LE.w": -2.2701, "LN.e": 0.2131,
    "LN.s": 7.0213, "LN.w": -0.2583, "bA.e": 1.9349, "bA.n": 6.6842, "bA.s": 6.4189, "bA.w": -0.125,
    "bB.e": 3.4269, "bB.n": 7.1921, "bB.s": 6.9831, "bB.top": 0.9603, "bB.w": 2.2021, "bn.e": 3.4137,
    "bn.n": 2.7145, "bn.s": 1.8856, "bn.top": 0.3002, "bn.w": 2.8685, "camN.x": -3.0107, "camN.y": 10.3815,
    "camN.z": 6.5812, "camS.x": 0.8691, "camS.y": -9.5954, "camS.z": 3.6086, "fl.n": 0.324, "flC.e": 1.6947,
    "flC.top": 0.8524, "flC.w": 0.0027, "flL.top": 1.1046, "flR.e": 4.1265, "flR.top": 1.1095, "flR.w": 1.702,
    "ht.ban": 1.2548, "ht.e": 1.5637, "ht.top": 1.4921, "ht.w": -0.0525, "lr.g": -1.7087, "lr.hi": -2.9086,
    "lr.lo": -2.1319, "lr.n": 4.2212, "lr.s": 3.5859, "lr.zhi": 0.7985, "lr.zlo": 0.3103, "lt.n": 5.478,
    "lt.s": 4.4195, "lt.top": 0.5727, "ltL.e": -0.1978, "ltL.w": -1.2452, "ltR.e": 2.7312, "ltR.w": 1.6805,
    "o15.focal": 1547.29, "o15.pitch": 0.656, "o15.roll": -0.0183, "o15.yaw": 3.0488, "o195.focal": 1023.69, "o195.pitch": 0.9721,
    "o195.roll": -0.0402, "o195.yaw": 2.6092, "oJ.focal": 1225.39, "oJ.pitch": 0.6794, "oJ.roll": -0.0246, "oJ.yaw": 2.6799,
    "p.y": 0.0604, "pCR.x": 1.707, "pL.x": -2.4108, "pLC.x": -0.0301, "pR.x": 4.0798, "pl.e": -2.4771,
    "pl.n": 8.1022, "pl.s": 6.5007, "pl.w": -3.6786, "pr.e": 5.017, "pr.n": 6.9261, "pr.s": 5.6058,
    "pr.top": 0.5284, "pr.w": 3.6617, "rr.hi": 4.6083, "rr.lo": 3.4217, "rr.n": 2.5309, "rr.s": 2.1057,
    "rr.zhi": 0.8342, "rr.zlo": 0.3328, "s15.focal": 2946.84, "s15.pitch": 0.1814, "s15.roll": 0.0192, "s15.yaw": 0.2716,
    "s50.focal": 1801.87, "s50.pitch": 0.3377, "s50.roll": -0.0039, "s50.yaw": -0.017, "sJ.focal": 1494.3, "sJ.pitch": 0.2826,
    "sJ.roll": -0.0143, "sJ.yaw": -0.0499, "sp.e": 1.4135, "sp.n": -2.542, "sp.s": -3.3686, "sp.top": 0.1881,
    "sp.w": 0.325, "sq.e": -2.245, "sq.n": 1.6681, "sq.s": 0.3731, "sq.top": 0.591, "sq.w": -3.4389,
    "st.e": -0.7312, "st.w": -1.0865, "tr.e": -0.4341, "tr.n": 2.9403, "tr.s": 2.2153, "tr.top": 0.8397,
    "tr.w": -1.782, "v85.focal": 1768.38, "v85.pitch": 0.3333, "v85.roll": -0.0044, "v85.yaw": -0.0002, "w.top": 0.8367,
    "w1.e": -2.9225, "w1.n": 3.1422, "w1.s": 2.809, "w1.w": -5.1724, "w2.e": -2.9186, "w2.n": 4.762,
    "w2.s": 4.4679, "w2.w": -5.1252,
}
