#!/usr/bin/env python3
"""Generate Blacklist Flight Club from the fit documented in measure/flight2018.md.

FIT uses multiple viewpoints. ONE uses a single camera position.
LOOSE marks the perimeter placed
after the fit. EST denotes construction details and simulator conventions.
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
HX, HY = V["floor.width"] / 2, V["floor.depth"] / 2
R, T = .024, .018  # EST tube radius, board thickness
COLOURS = {"steel": ".55 .56 .60 1", "beam": ".12 .09 .16 1", "deck": ".07 .07 .10 1",
           "blue": ".12 .33 .62 1"}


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
                  material="deck" if name in ("north", "south") else "beam",
                  euler=numbers(math.degrees(pitch), 0, 0))


def structures(body):
    # The fit uses the middle T as origin. Only the simulator needs a centred floor.
    world = ET.SubElement(body, "body", name="equipment", pos=numbers(-V["floor.x"], -V["floor.y"], 0))
    world.append(ET.Comment(" FIT level boards except the ONE east beam, scaled from its feet. EST thickness, rims and inset legs. "))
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
            # The eastern end of the crosspiece rests on the central spine.
            if name != "cross" or end != "e":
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

    world.append(ET.Comment(" FIT rail joints. ONE back of east frame shares its height and width with the front. EST connections and feet. "))
    for name, front, back in (("chat", "high", "low"), ("cage", "low", "high"), ("high", "z", "z")):
        w, e, s, n, zs, zn = (V[name + "." + k] for k in ("left", "right", "front", "back", front, back))
        tube(world, name + "_front", (w, s, zs), (e, s, zs))
        tube(world, name + "_back", (w, n, zn), (e, n, zn))
        for end, x in (("w", w), ("e", e)):
            post(world, name + "_s" + end, x, s, zs)
            post(world, name + "_n" + end, x, n, zn)
            tube(world, name + "_" + end, (x, s, zs), (x, n, zn))
    world.append(ET.Comment(" EST lateral bracing and connections visible in A and C. "))
    for name, y, height in (("west", V["west.y"], 1.15), ("rear", V["rear.y"], .86)):
        x = V[name + ".x"]
        d = V[name + ".width"] / 2 - R
        edge = y - V[name + ".depth"] / 2 + R
        tube(world, name + "_tie", (x - d, edge, height), (x + d, edge, height))
    for end in ("left", "right"):
        def leg(name):
            sign = -1 if end == "left" else 1
            return (V[name + ".x"] + sign * (V[name + ".width"] / 2 - R),
                    V[name + ".y"] - sign * (V[name + ".depth"] / 2 - R), .8)
        tube(world, "west_to_rear_" + end, leg("west"), leg("rear"))
    for end in ("front", "back"):
        y = V["high." + end]
        for i, h in enumerate((.95, 1.85)):
            tube(world, f"high_{end}_{i}", (V["high.left"], y, h), (V["high.right"], y, h))
    tube(world, "bridge_link", (V["high.left"], V["high.back"], V["cage.low"]),
         (V["bridge.x"], V["bridge.y"] - V["bridge.depth"] / 2 + R, V["cage.low"]))
    tube(world, "cage_tie", (V["cage.left"], V["cage.back"], V["cage.low"]),
         (V["cage.right"], V["cage.back"], V["cage.low"]))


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
        ET.SubElement(body, "geom", name="floor", type="plane", size="15 15 .1", rgba=".86 .81 .74 1")
    body.append(ET.Comment(" LOOSE banner boundary. EST standard lines and optional walls one metre beyond. "))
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
        body.append(ET.Comment(" EST robot starts on free floor. "))
        ET.SubElement(body, "site", name="spawn_chaser", pos="-3.35 -2.65 0", size=".1", rgba="1 .2 .2 0")
        for i, (x, y) in enumerate(EVADERS):
            ET.SubElement(body, "site", name=f"evader_start_{i}", pos=numbers(x, y, 0), size=".1", rgba=".1 .2 1 0")
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


EVADERS = [(-1.5, 0), (-.5, 0), (.5, .5), (1, 1), (.5, 2), (.5, 3), (-1, 3.5), (-1.5, 3.5)]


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
