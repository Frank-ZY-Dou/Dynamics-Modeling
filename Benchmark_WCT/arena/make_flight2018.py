#!/usr/bin/env python3
"""Generate Blacklist Flight Club from the fit documented in measure/flight2018.md.

FIT uses multiple viewpoints. SECOND comes from another, separate measurement of the World Chase Tag recording alone
(measure/flight2018_second.json): the line, the narrow beam and the rails, ties and struts whose heights FIT does not have.
EST denotes construction details and simulator conventions.
"""
import argparse
import json
import math
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "measure" / "flight2018_readings.py"
FIT = json.loads(SOURCE.with_suffix(".fit.json").read_text())
V = {"0": 0, **FIT["values"], **FIT["fixed"]}
BOARDS = runpy.run_path(str(SOURCE))["BOARDS"]
# SECOND, in the axes of the fit: the foot of the banners, 48 points on all four sides in six frames
WEST, EAST, SOUTH, NORTH = -4.70, 2.42, -2.25, 4.96
HX, HY = (EAST - WEST) / 2, (NORTH - SOUTH) / 2
MIDDLE = (WEST + EAST) / 2, (SOUTH + NORTH) / 2
R, T = .024, .018  # EST tube radius, board thickness
COLOURS = {"steel": ".62 .63 .68 1", "beam": ".13 .10 .17 1", "deck": ".07 .07 .10 1", "chat": ".17 .25 .46 1",
           "blue": ".12 .33 .62 1", "red": ".50 .23 .24 1", "mat": ".10 .10 .12 1"}


def numbers(*values):
    return " ".join(f"{round(x, 5) or 0:g}" for x in values)


def tube(world, name, a, b):
    ET.SubElement(world, "geom", name=name, type="capsule", material="steel",
                  size=numbers(R), fromto=numbers(*a, *b))


def post(world, name, x, y, z):
    tube(world, name, (x, y, R), (x, y, z))


def board(world, name, x, y, width, depth, south, north):
    """Move the box centre along the normal so its upper face meets both ends."""
    rise = north - south
    pitch = math.atan2(rise, depth)
    centre = x, y + T / 2 * math.sin(pitch), (north + south - T * math.cos(pitch)) / 2
    ET.SubElement(world, "geom", name=name, type="box", pos=numbers(*centre),
                  size=numbers(width / 2, math.hypot(depth, rise) / 2, T / 2),
                  material={"north": "deck", "south": "chat"}.get(name, "beam"),
                  euler=numbers(math.degrees(pitch), 0, 0))


def structures(body):
    # The fit uses the middle T as origin. Only the simulator needs a centred floor.
    world = ET.SubElement(body, "body", name="equipment", pos=numbers(-MIDDLE[0], -MIDDLE[1], 0))
    world.append(ET.Comment(" FIT level boards. The eastern beam also has feet in J and M. EST thickness, rims and inset legs. "))
    for name, keys in BOARDS.items():
        if name == "floor":
            continue
        x, y, _, width, depth = (V[k] for k in keys)
        top = V[name + ".top"]
        board(world, name, x, y, width, depth, top, top)
        w, e = x - width / 2 + R, x + width / 2 - R
        s, n = y - depth / 2 + R, y + depth / 2 - R
        z = top - T - R
        for end, px in (("w", w), ("e", e)):
            tube(world, name + "_rim_" + end, (px, s, z), (px, n, z))
            # The crosspiece rests on the central spine and on a rail of the CHAT frame, the bridge on two rails.
            if name not in ("cross", "bridge"):
                post(world, name + "_s" + end, px, s, z)
                post(world, name + "_n" + end, px, n, z)
        for end, py in (("s", s), ("n", n)):
            tube(world, name + "_rim_" + end, (w, py, z), (e, py, z))

    world.append(ET.Comment(" FIT sloping arm. EST support tubes under its edges. "))
    w, e, s, n = (V["ramp." + k] for k in ("left", "right", "foot", "head"))
    low, high = V["ramp.low"], V["west.top"]
    board(world, "ramp", (w + e) / 2, (s + n) / 2, e - w, n - s, low, high)
    for end, x in (("w", w + R), ("e", e - R)):
        tube(world, "ramp_" + end, (x, s, low - T - R), (x, n, high - T - R))
        tube(world, "ramp_heel_" + end, (x, s, low - T - R), (x, V["chat.back"], V["chat.low"]))
        tube(world, "ramp_head_" + end, (x, n, high - T - R), (x, V["west.y"], high - T - R))

    world.append(ET.Comment(" FIT joints at the tops. SECOND heights of the rails between the posts. EST feet. "))
    P = {name: {end + side: (V[f"{name}.{'left' if end == 'w' else 'right'}"], V[f"{name}.{'front' if side == 's' else 'back'}"])
                for end in "we" for side in "sn"} for name in ("high", "cage", "chat")}

    def rail(name, a, za, b, zb=None):
        tube(world, name, (*a, za), (*b, za if zb is None else zb))

    high, cage, chat = P["high"], P["cage"], P["chat"]
    top, back, front = V["high.z"], V["cage.high"], V["cage.low"]
    for name, posts, z in (("high", high, dict.fromkeys(high, top)),
                           ("cage", cage, {"ws": front, "es": front, "wn": back, "en": back}),
                           ("chat", chat, {"ws": V["chat.high"], "es": V["chat.high"], "wn": V["chat.low"], "en": V["chat.low"]})):
        for corner, at in posts.items():
            post(world, f"{name}_{corner[::-1]}", *at, z[corner])
        rail(name + "_front", posts["ws"], z["ws"], posts["es"])
        rail(name + "_back", posts["wn"], z["wn"], posts["en"])
    for end in "we":                                   # the tall frame's long sides, the two tubes that fall from CHAT's posts
        rail("high_" + end, high[end + "s"], top, high[end + "n"])
        rail("chat_" + end, chat[end + "s"], V["chat.high"], chat[end + "n"], V["chat.low"])
    for i, (south, north) in enumerate(((.52, .45), (1.17, 1.18), (1.67, 1.64))):
        rail(f"high_front_{i}", high["ws"], south, high["es"])
        rail(f"high_back_{i}", high["wn"], north, high["en"])
    rail("cage_e", cage["es"], front, cage["en"])
    for i, z in enumerate((.87, 1.32)):
        rail(f"cage_back_{i}", cage["wn"], z, cage["en"])
    rail("chat_low_w", chat["ws"], .96, chat["wn"])
    rail("chat_low_n", chat["wn"], .93, chat["en"])
    rail("chat_low_e", chat["es"], V["cross.top"] - T, chat["en"])          # it carries the crosspiece

    for end, dx in (("w", -1), ("e", 1)):              # the tubes under the bridge reach from rail to rail
        x = V["bridge.x"] + dx * (V["bridge.width"] / 2 - R)
        rail("bridge_under_" + end, (x, high["wn"][1]), front - .02, (x, cage["ws"][1]))

    world.append(ET.Comment(" SECOND ties of the two high boards and the links between them. "))

    def leg(name, corner):
        x, y = V[name + ".x"], V[name + ".y"]
        dx, dy = V[name + ".width"] / 2 - R, V[name + ".depth"] / 2 - R
        return x + (dx if "e" in corner else -dx), y + (dy if "n" in corner else -dy)

    rail("west_tie_w", leg("west", "ws"), .72, leg("west", "wn"))
    rail("west_tie_e", leg("west", "es"), .75, leg("west", "en"))
    rail("west_tie_n", leg("west", "wn"), .79, leg("west", "en"))
    rail("rear_tie_w", leg("rear", "ws"), .79, leg("rear", "wn"))
    rail("rear_tie_n", leg("rear", "wn"), 1.11, leg("rear", "en"))
    for i, z in enumerate((.65, 1.04)):
        rail(f"west_to_rear_{i}", leg("west", "wn"), z, leg("rear", "ws"))

    world.append(ET.Comment(" SECOND narrow beam between the two high boards and the ARCADES frame, with the tubes that carry it. "))
    x0, x1, y0, y1, z = *NARROW, 1.07
    board(world, "narrow", (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, z, z)
    under = z - T - R
    rail("narrow_s", (x0, y0 + R), under, (cage["ws"][0], y0 + R))
    rail("narrow_n", (x0, y1 - R), under, (x1, y1 - R))
    rail("narrow_w", leg("west", "en"), under, leg("rear", "es"))

    if not BRACES:
        return
    world.append(ET.Comment(" SECOND braces to the floor. One ends out of sight: EST direction, as far as the line. "))
    x, y = high["ws"]
    rail("strut_high", (x, y), 1.52, (x - .21, y - .86), R)
    x, y = cage["wn"]
    rail("strut_cage", (x, y), 1.28, (x + .10, y + .87), .05)
    x, y = chat["ws"]
    far = (y - SOUTH - R) / .964                       # along the floor, to the line
    rail("strut_chat", (x, y), 1.53, (x - .265 * far, y - .964 * far), 1.53 - .488 * far)


def paint(body, name, x, y, length, width, turn, material):
    """Colour on the floor, without collision, unseen by the robots' depth cameras; x, y in the axes of the fit."""
    ET.SubElement(body, "geom", name="paint_" + name, type="box", size=numbers(length / 2, width / 2, .0005),
                  pos=numbers(x - MIDDLE[0], y - MIDDLE[1], .0005), euler=numbers(0, 0, turn), material=material,
                  group="2", contype="0", conaffinity="0")


def pattern(body):
    """SECOND: the red bands in the shopping centre's floor, a square of 3.55 m on its corner, and the dark plate in its middle."""
    (x, y), side, band, turn = (-1.70, .80), 3.55, .29, 46.5
    for i in range(4):
        a = math.radians(turn + 90 * i)
        far = (side + band) / 2
        paint(body, f"band_{i}", x + far * math.cos(a), y + far * math.sin(a), side + 2 * band, band, turn + 90 * i + 90, "red")
    corner = (side / 2 + band) * math.sqrt(2)
    for name, start, end, cx, cy, along in (("east", x + corner, EAST, None, y + .1, 0), ("west", WEST, x - corner, None, y - .1, 0),
                                            ("north", y + corner, NORTH, x - .05, None, 90), ("south", SOUTH, y - corner, x + .05, None, 90)):
        if end > start:
            middle = (start + end) / 2
            paint(body, "way_" + name, middle if cx is None else cx, middle if cy is None else cy, end - start, band, along, "red")
    paint(body, "plate", x + .08, y, .46, .46, turn, "mat")


def document(walls):
    root = ET.Element("mujoco", model="flight2018_walls" if walls else "flight2018")
    root.append(ET.Comment(" Generated by make_flight2018.py from measure/flight2018_readings.fit.json. "))
    if walls:
        ET.SubElement(root, "include", file="flight2018.xml")
        body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name="walls")
    else:
        ET.SubElement(root, "compiler", angle="degree", autolimits="true")
        ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81")
        visual = ET.SubElement(root, "visual")
        ET.SubElement(visual, "global", offwidth="1600", offheight="1200")
        ET.SubElement(visual, "headlight", ambient=".4 .4 .4", diffuse=".5 .5 .5", specular=".1 .1 .1")
        asset = ET.SubElement(root, "asset")
        for name, rgba in COLOURS.items():
            ET.SubElement(asset, "material", name=name, rgba=rgba, specular="0.1")
        ET.SubElement(ET.SubElement(root, "default"), "geom", friction="1.0 0.005 0.0001", condim="3",
                      contype="1", conaffinity="1", solref="0.005 1", solimp="0.95 0.99 0.001")
        body = ET.SubElement(root, "worldbody")
        ET.SubElement(body, "light", name="overhead", pos="0 0 14", dir="0 0 -1", cutoff="80", castshadow="false", diffuse=".55 .55 .55")
        ET.SubElement(body, "camera", name="top", pos="0 0 16", fovy="40")
        ET.SubElement(body, "camera", name="persp", pos="10 -10 8", xyaxes="1 1 0 -10.4 10.4 28", fovy="45")
        ET.SubElement(body, "geom", name="floor", type="plane", size="15 15 .1", rgba=".84 .82 .84 1")
        pattern(body)
    body.append(ET.Comment(" SECOND foot of the banners. EST standard lines and optional walls one metre beyond. "))
    for side, dx, dy in (("north", 0, 1), ("south", 0, -1), ("east", 1, 0), ("west", -1, 0)):
        if walls:
            size = (.05, HY + 1.15, 1) if dx else (HX + 1.15, .05, 1)
            ET.SubElement(body, "geom", name="wall_" + side[0], type="box", size=numbers(*size),
                          pos=numbers(dx * (HX + 1.05), dy * (HY + 1.05), 1), rgba=".5 .5 .5 0")
        else:
            size = (.025, HY + .025, .001) if dx else (HX + .025, .025, .001)
            ET.SubElement(body, "geom", name="line_" + side, type="box", size=numbers(*size),
                          pos=numbers(dx * HX, dy * HY, .001), material="blue", group="2", contype="0", conaffinity="0")
    if not walls:
        structures(body)
        body.append(ET.Comment(" The chaser starts where the event's start plate stands, just inside the line (SECOND).  EST evader starts, spread over the floor. "))
        ET.SubElement(body, "site", name="spawn_chaser", pos="3.15 0.35 0", size=".1", rgba="1 .2 .2 0")
        for i, (x, y) in enumerate(EVADERS):
            ET.SubElement(body, "site", name=f"evader_start_{i}", pos=numbers(x, y, 0), size=".1", rgba=".1 .2 1 0")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


# Three braces run from the frames to the floor beside the line.  Athletes step over them; for a robot that only walks they
# cut the way round the arena into pieces of 9.6, 6.4 and 2.8 m2.  They are left out (True builds them).
BRACES = False
NARROW = -1.70, -.12, 2.40, 2.59          # SECOND: west, east, south, north edge of the narrow beam
EVADERS = [(-2, -.1), (-3.2, .7), (.3, 2), (-.9, -3.2), (-3.2, 3.2), (2.6, 3.2), (2.3, -3.25), (-3.2, -2.1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify the two checked-in XML files")
    args = parser.parse_args()
    for walls in (False, True):
        path = HERE / ("flight2018_walls.xml" if walls else "flight2018.xml")
        text = document(walls)
        if args.check:
            if not path.is_file() or path.read_text() != text:
                raise SystemExit(f"Run make_flight2018.py to regenerate {path.name}")
            print(f"checked {path.name}")
        else:
            path.write_text(text)
            print(f"wrote {path.name}")
