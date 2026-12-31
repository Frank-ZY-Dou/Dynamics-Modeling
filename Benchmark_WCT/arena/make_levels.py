#!/usr/bin/env python3
"""The levels arena: World Chase Tag's 12 x 12 m with ground that goes up and down.  Writes arena/levels.xml.

    python arena/make_levels.py [--check]        --check: whether the file is what this writes

Everything whose name begins with `up_` is ground: a robot may run on it, and the floor map knows its height (humanoid/terrain.py).  Every part has the measures of
something that people build, so that the arena can be built:

    stairs     risers of 15 cm and treads of 30 cm, the common public stair
    ramps      15 degrees, the slope of the pitch and roll ramps with which NIST tests response robots (ASTM E2826)
    waves      three in a row, 1.6 m long and 21 cm high: slopes of 15 degrees up and down
    bumps      a field of 35 cm tiles, 2 to 8 cm high, no two neighbours more than 4 cm apart
    hill       three steps of 15 cm on all four sides, with treads of 45 cm
    ridge      a deck 75 cm high from west to east with a tower of 1.20 m in its middle; it parts the arena: over it by a stair, a ramp or an end, or round its ends

The arena is the same after half a turn, so no side is better than the other."""
import math
import sys
from pathlib import Path

import numpy as np

RISER, TREAD, DECK, HALF = 0.15, 0.30, 0.75, 6.0
SLOPE = math.radians(15)
RIDGE = (3.4, 1.0)                         # half its length and half its width
HILL, WAVES = (-3.5, -3.9), (-5.5, -4.0)   # the middle of a hill; the waves lie between these two values of y
OUT = Path(__file__).resolve().parent / "levels.xml"


class Writer:
    def __init__(self):
        self.lines = []

    def say(self, text):
        self.lines.append(f"    <!-- {text} -->")

    def box(self, name, low, high, material):
        """An upright box between two corners, and the same turned half a turn about the middle of the arena, if that is another place."""
        low, high = np.array(low, float), np.array(high, float)
        for tag, sign in (("a", 1), ("b", -1)):
            middle, size = 0.5 * (low + high), 0.5 * (high - low)
            if sign < 0 and np.allclose(middle[:2], 0):
                break
            x, y = sign * middle[0], sign * middle[1]
            self.lines.append(f'    <geom name="up_{name}_{tag}" type="box" pos="{x:.4f} {y:.4f} {middle[2]:.4f}" size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" material="{material}" />')

    def slope(self, name, foot, head, z0, z1, side, axis, material, thick, inside=0.0):
        """A block whose upper face goes from height z0 at `foot` to z1 at `head` along `axis` (0 x, 1 y), between the two values of `side` across it, less `inside`
        on both; as thick as it must be for its under side to lie below the floor."""
        run, rise = head - foot, z1 - z0
        length, angle = math.hypot(run, rise), math.atan2(rise, abs(run))
        way = math.copysign(1.0, run)
        along = 0.5 * (foot + head) + way * math.sin(angle) * thick / 2
        z = 0.5 * (z0 + z1) - math.cos(angle) * thick / 2
        across, half = 0.5 * (side[0] + side[1]), 0.5 * abs(side[1] - side[0]) - inside
        for tag, sign in (("a", 1), ("b", -1)):
            a, c, w = sign * along, sign * across, sign * way
            if axis == 0:
                pos, size, turn = (a, c, z), (length / 2, half, thick / 2), (0, -math.degrees(angle) * w, 0)
            else:
                pos, size, turn = (c, a, z), (half, length / 2, thick / 2), (math.degrees(angle) * w, 0, 0)
            self.lines.append(f'    <geom name="up_{name}_{tag}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" '
                              f'euler="{turn[0]:.4f} {turn[1]:.4f} {turn[2]:.4f}" material="{material}" />')


def heights(rows, columns, seed=5):
    """Tiles of 2 to 8 cm in steps of 2 cm, no two that share an edge alike or more than 4 cm apart."""
    rng = np.random.default_rng(seed)
    out = np.zeros((rows, columns))
    for i in range(rows):
        for j in range(columns):
            while True:
                h = 0.02 * rng.integers(1, 5)
                near = [out[a, b] for a, b in ((i - 1, j), (i, j - 1)) if a >= 0 and b >= 0]
                if all(0.015 < abs(h - n) < 0.0401 for n in near):
                    break
            out[i, j] = h
    return out


def main():
    w, (long, wide) = Writer(), RIDGE
    w.say("The ridge: a deck from west to east, 0.75 m high, and the tower on its middle, three risers more.")
    w.box("ridge", (-long, -wide, 0), (long, wide, DECK), "deck")
    for k in range(3):
        half = 1.5 - k * TREAD
        w.box(f"tower_{k + 1}", (-half, -wide, DECK + k * RISER), (half, wide, DECK + (k + 1) * RISER), "stair" if k < 2 else "deck")
    w.say("Up to it: a stair in the south-west (and the north-east), a ramp in the south-east (and the north-west), a stair at each end.")
    for k in range(4):
        z = (k + 1) * RISER
        near, far = (3 - k) * TREAD, (4 - k) * TREAD
        w.box(f"stair_{k + 1}", (-3.3, -wide - far, 0), (-1.7, -wide - near, z), "stair")
        w.box(f"end_{k + 1}", (long + near, -wide, 0), (long + far, wide, z), "stair")
    w.slope("ramp", -wide - DECK / math.tan(SLOPE), -wide, 0.0, DECK, (1.7, 3.3), 1, "ramp", 0.80)
    w.say("The hills: three steps on all four sides.")
    for k in range(3):
        half = 1.5 - 0.45 * k
        w.box(f"hill_{k + 1}", (HILL[0] - half, HILL[1] - half, k * RISER), (HILL[0] + half, HILL[1] + half, (k + 1) * RISER), "stair" if k < 2 else "deck")
    w.say("The waves: three in a row.")
    for k in range(3):
        x = 0.7 + 1.6 * k
        w.slope(f"wave_{k + 1}_up", x, x + 0.8, 0.0, 0.21, WAVES, 0, "ramp", 0.25)
        w.slope(f"wave_{k + 1}_down", x + 1.6, x + 0.8, 0.0, 0.21, WAVES, 0, "ramp", 0.25, inside=0.002)
    w.say("The bumps: a field of tiles.")
    tiles = heights(6, 8)
    for i in range(6):
        for j in range(8):
            x, y = -1.4 + 0.35 * j, -3.6 + 0.35 * i
            w.box(f"bump_{i}{j}", (x, y, 0), (x + 0.35, y + 0.35, tiles[i, j]), f"bump{int(round(tiles[i, j] / 0.02))}")
    lines = "\n".join(f'    <geom name="line_{n}" type="box" size="{sx} {sy} 0.001" pos="{x} {y} 0.001" material="line" group="2" contype="0" conaffinity="0" />'
                      for n, sx, sy, x, y in (("north", 6.025, 0.025, 0, 6), ("south", 6.025, 0.025, 0, -6), ("east", 0.025, 6.025, 6, 0), ("west", 0.025, 6.025, -6, 0)))
    bumps = "\n".join(f'    <material name="bump{k}" rgba="{0.95 - 0.09 * k:.2f} {0.93 - 0.07 * k:.2f} {0.86 - 0.05 * k:.2f} 1" specular="0.1" />' for k in range(1, 6))
    text = (f"""<mujoco model="levels">
  <!-- Generated by make_levels.py: the measures and what they stand for are told there. -->
  <compiler angle="degree" autolimits="true" />
  <option timestep="0.002" gravity="0 0 -9.81" />
  <visual>
    <global offwidth="1600" offheight="1200" />
    <headlight ambient=".4 .4 .4" diffuse=".5 .5 .5" specular=".1 .1 .1" />
  </visual>
  <asset>
    <material name="deck" rgba=".16 .36 .66 1" specular="0.1" />
    <material name="stair" rgba=".95 .75 .15 1" specular="0.1" />
    <material name="ramp" rgba=".12 .60 .58 1" specular="0.1" />
    <material name="line" rgba=".12 .33 .62 1" specular="0.1" />
{bumps}
  </asset>
  <default>
    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001" />
  </default>
  <worldbody>
    <light name="overhead" pos="0 0 14" dir="0 0 -1" cutoff="80" castshadow="false" diffuse=".55 .55 .55" />
    <camera name="top" pos="0 0 16" fovy="46" />
    <camera name="persp" pos="10 -10 8" xyaxes="1 1 0 -10.4 10.4 28" fovy="45" />
    <geom name="floor" type="plane" size="15 15 .1" rgba=".84 .84 .86 1" />
{lines}
{chr(10).join(w.lines)}
    <site name="spawn_chaser" pos="-0.75 -4.9 0" size=".1" rgba="1 .2 .2 0" />
  </worldbody>
</mujoco>
""")
    if "--check" in sys.argv[1:]:
        same = OUT.exists() and OUT.read_text() == text
        print(OUT.name, "is what this script writes" if same else "IS NOT what this script writes")
        return 0 if same else 1
    OUT.write_text(text)
    print(OUT, len(w.lines), "lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
