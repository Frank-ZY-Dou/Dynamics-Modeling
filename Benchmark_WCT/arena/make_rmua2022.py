#!/usr/bin/env python3
"""Write rmua_2022.xml and rmua_2022_walls.xml beside this script (standard library only).

    python arena/make_rmua2022.py
    python arena/make_rmua2022.py --check     verify both files and the geometry without writing

Sources and modelling choices are in HEADER below, also printed in the arena. Work in mm until
writing MJCF. For a dimensioned rectangle, (west, north) are offsets to its upper left corner from
the INSIDE of the perimeter, as in Fig. 2-3. World coordinates run east and north from the centre.
"""
import argparse
import math
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from xml.etree import ElementTree as ET

HEADER = """<!--
  RMUA 2022 Battlefield, Shenzhen, June 2022. Written by make_rmua2022.py.
  Metres, origin at the centre of the floor, x east along the long side, y north, z up.
  RoboMaster Organizing Committee, RoboMaster 2022 University AI Challenge Rules Manual V1.1,
  2022-01-11, chapter 2 (nominal mm, +/-5% per section 2.1).
  https://www.robomaster.com/en-US/resource/pages/announcement/1376
  https://terra-1-g.djicdn.com/b2a076471c6c4b72b574a977334d3e05/RoboMaster%E8%B5%9B%E5%8A%A1%E8%B5%84%E6%96%99%E6%96%87%E4%BB%B6%E5%A4%B9/RoboMaster%202022%20University%20AI%20Challenge%20Rules%20Manual%20%20V1.1%20(20220111).pdf
  Page 9 links the RMUA 2022 Battlefield 3D Model (STEP, 00-AI1702-ZONGZHUANG_ASM,
  2021-09-17). Both sources belong to DJI / RoboMaster.
  https://terra-1-g.djicdn.com/b2a076471c6c4b72b574a977334d3e05/RoboMaster%E8%B5%9B%E5%8A%A1%E8%B5%84%E6%96%99%E6%96%87%E4%BB%B6%E5%A4%B9/RM2022/RMUA%202022%E5%9C%BA%E5%9C%B0%E4%B8%89%E7%BB%B4%E6%A8%A1%E5%9E%8B-0917.stp

  All nine blocks agree with the manual's dimensions to 1 mm. The model confirms our
  reading of Figs. 2-2 and 2-3. B1/B9 sit flush with their starting squares and the wall.
  B3/B7 line up with the ends of B2/B8. B5 turns 45 degrees (250 * sqrt(2) = 353.6 mm).
  The starting squares sit flush in the corners.

  The model alone supplies the fence and the individual outpost members.
  Its plate tops are at 1768 mm, as in Figs. 2-9 and 2-6 (200 + 1568). Section 2.4
  gives 1786 mm for the mounted system.

  We keep the four closed door leaves and omit the four open ones and their frames.
  We cut the fence posts back from z = 30 mm to the wall top at z = 200 mm.
  The model gives 1 mm sheets without a material. We use 10 mm solid panels centred
  on those planes, invisible (alpha zero) so film and depth rays pass through.
  Each member is one box. Members of the fence and of an outpost overlap at their
  joints as in the model, and the panels reach 4.5 mm into their frames.
  Colours and chase starts are ours.
  We omit tags and logos. The 10 mm mat leaves the floor at z = 0. We lift only the
  painted mat and starting squares by 0.5 and 0.9 mm to separate the drawn faces.
  Lines, zones, tinted reflection patches and wooden top colours are drawing only.
-->
<mujoco model="rmua_2022">
  <!-- Simulation, sky, floor grid, contact and cameras from wct_quad.xml. -->
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1600" offheight="1200"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.30 0.36" rgb2="0.05 0.05 0.08" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.89 0.90" rgb2="0.82 0.83 0.85" width="512" height="512"/>
    <material name="floor" texture="grid" texuniform="true" texrepeat="0.5 0.5" reflectance="0.03"/>
    <!-- Illustrative colours. -->
    <material name="surface" rgba="0.42 0.46 0.54 1"/>
    <material name="line" rgba="0.84 0.87 0.92 1"/>
    <material name="red" rgba="0.94 0.08 0.08 1"/>
    <material name="blue" rgba="0.05 0.14 0.90 1"/>
    <material name="yellow" rgba="1 0.76 0.02 1"/>
    <material name="reflection" rgba="0.93 0.70 0.22 0.6"/>
    <material name="rim" rgba="0.58 0.65 0.72 1"/>
    <material name="frame" rgba="0.09 0.09 0.10 1"/>
    <material name="metal" rgba="0.78 0.81 0.84 1"/>
    <material name="clear" rgba="0.78 0.91 0.95 0.35"/>
    <material name="wood" rgba="0.70 0.62 0.49 1"/>
    <material name="block" rgba="0.72 0.73 0.74 1"/>
  </asset>
  <default>
    <geom friction="1.0 0.005 0.0001" condim="3" contype="1" conaffinity="1" solref="0.005 1" solimp="0.95 0.99 0.001"/>
    <default class="drawn"><geom contype="0" conaffinity="0" group="2"/></default>
  </default>
  <worldbody>
    <light name="overhead" pos="0 0 14" dir="0 0 -1" cutoff="80" castshadow="false" diffuse="0.6 0.6 0.6"/>
    <camera name="top" pos="0 -0.3 22" fovy="40"/>
    <camera name="persp" pos="14 -14 11" xyaxes="1 1 0 -10.4 10.4 28" fovy="45"/>
    <camera name="chaser_view" pos="0 -7.8 2.4" xyaxes="1 0 0 0 1.6 7.8" fovy="70"/>
    <geom name="floor" type="plane" size="15 15 0.1" material="floor"/>"""

X, Y = 8080 / 2, 4480 / 2                  # section 2.1 p.9, Fig. 2-3 p.10, inner half spans
OX, OY, HEIGHT = 8680 / 2, 5080 / 2, 200   # Fig. 2-9 p.16, outer half spans and elevation
START = 1000                               # Fig. 2-4 p.11, outside of each C
CORNERS = [(1, -1), (1, 1), (-1, 1), (-1, -1)]  # C1..4 and D1..4, Fig. 2-2 p.10
SIDE, LOW = 250, 150                       # B5 and height shared with B2/8, section 2.5 p.14
# Chase choices, not RMUA placements. C4, 600 mm from each wall for room to set off north.
# Spread the evader over the north-west, either side of the centre, and the east lanes.
# Use the 100 mm grid from -X on both axes (terrain.FloorMap), leaving at least 4 m
# of walking even without the higher cost of steps near obstacles.
# See humanoid/game.py (room > .5 m at the nearest cell, finite walking cost >= 4 m).
CHASER = (-X + 600, -Y + 600)
EVADERS = [(-1740, 1660), (-1040, 1460), (960, 560), (1260, -1340),
           (1660, 1360), (2360, -740), (3260, 1460), (3360, 60)]


def m(*mm):
    return " ".join(f"{value / 1000:.13g}" if value else "0" for value in mm)


def centre(west, north, width, depth):
    return west + width / 2 - X, Y - north - depth / 2


def box(name, material, x, y, width, depth, height, base=0, drawn=False, euler=None):
    style = ' class="drawn"' if drawn else ''
    if euler:
        style += ' euler="' + " ".join(map(str, euler)) + '"'
    colour = f'material="{material}"' if material else 'rgba="0 0 0 0"'  # invisible solid as in parkour_park.xml
    return (f'<geom name="{name}" type="box"{style} {colour} size="{m(width/2, depth/2, height/2)}" '
            f'pos="{m(x, y, base + height/2)}"/>')


def paint():
    def outline(name, colour, x, y, w, d, t, height=2, base=0):
        for sign, ns, ew in ((1, "n", "e"), (-1, "s", "w")):
            yield box(f"{name}_{ns}", colour, x, y + sign*(d-t)/2, w, t, height, base, drawn=True)
            yield box(f"{name}_{ew}", colour, x + sign*(w-t)/2, y, t, d-2*t, height, base, drawn=True)

    yield '<!-- Competition lines at the inner faces (Fig. 2-9 p.16). Paint layers as in kabaddi_court.xml. -->'
    # Lift only the painted faces clear of the floor and one another.
    yield box("mat", "surface", 0, 0, 2*OX, 2*OY, 10, -9.5, drawn=True)
    for sign, ns, ew in ((1, "north", "east"), (-1, "south", "west")):
        yield box("line_" + ns, "line", 0, sign*Y, 2*X, 50, 1.5, drawn=True)
        yield box("line_" + ew, "line", sign*X, 0, 50, 2*Y, 1.5, drawn=True)
    yield '<!-- Fig. 2-4 p.11: 1000 square outside, 920 inside. Blue C1/2 east, red C3/4 west (Fig. 2-2). -->'
    for i, (sx, sy) in enumerate(CORNERS, 1):
        yield from outline(f"C{i}", "blue" if sx > 0 else "red", sx*(X-START/2), sy*(Y-START/2),
                           START, START, (START-920)/2, height=1.1, base=-0.1)
    yield '<!-- Fig. 2-5 p.12: 540 x 480 outside, 460 x 400 inside. F1/2/3 offsets in Fig. 2-3 p.10. -->'
    w, d, t = 540, 480, (480-400)/2
    for i, (west, north) in enumerate(((7310, 2550), (5910, 1410), (3770, 3795)), 1):
        x, y = centre(west, north, w, d)
        yield from outline(f"F{i}", "yellow", x, y, w, d, t)
        yield from outline(f"F{7-i}", "yellow", -x, -y, w, d, t)
    yield '<!-- Fig. 2-10 p.16: 800 x 400, long side north. Fig. 2-3 gives G1 (5040,2440), G2 (2640,1240). -->'
    w, d = 400, 800
    x, y = centre(5040, 2440, w, d)
    yield box("G1", "reflection", x, y, w, d, 5, drawn=True)
    yield box("G2", "reflection", -x, -y, w, d, 5, drawn=True)


def blocks():
    yield '<!-- Section 2.5 and Fig. 2-7 p.14 give sizes. Offsets from Fig. 2-3 p.10, opposites by half turn. -->'
    length, width, high, short = 1000, 200, 400, 800
    # The model confirms B1 against C1 and B3 aligned with B2. B2 and B4 are dimensioned directly.
    for i, west, north, w, d, h in (
        (1, 2*X-length, 2*Y-START-width, length, width, high),
        (2, 5780, 2140, short, width, LOW),                 # B8 west = 1500
        (3, 5780+short-width, 0, width, length, high),       # B7 west = 1500
        (4, 3540, 3345, length, width, high),                # B6 north = 935
    ):
        x, y = centre(west, north, w, d)
        yield f'<!-- B{i} at west {west:g}, north {north:g} mm and B{10-i} opposite. -->'
        for number, sign in ((i, 1), (10-i, -1)):
            name = f"B{number}"
            yield f'<body name="{name}">'
            yield "  " + box(name, "clear" if i in (1, 3) else "block", sign*x, sign*y, w, d, h)
            if i in (1, 3):  # section 2.5, top colour only (HEADER)
                yield "  " + box(name + "_lid", "wood", sign*x, sign*y, w, d, 1, h-1, drawn=True)
            yield '</body>'

    yield '<!-- B5, Figs. 2-2/7 pp.10/14. Draw once, tile the 250 x 250 x 150 solid as in parkour_park.xml. -->'
    yield '<!-- 16 tiles per side (15.625 mm) keep the floor map error below 8 mm. Double the pitch inside. -->'
    yield '<body name="B5" euler="0 0 45">'
    yield "  " + box("B5", "block", 0, 0, SIDE, SIDE, LOW, drawn=True)
    # A turned square tile's world-axis envelope adds at most half its side normal to a face.
    # 16 across keeps that below 8 mm at the rim. The inner tiles can be twice as wide.
    n = 16
    step = SIDE/n
    for i in range(n):
        for j in range(n):
            edge = min(i, j, n-1-i, n-1-j) == 0
            if not edge and (i % 2 == 0 or j % 2 == 0):
                continue
            a = step if edge else 2*step
            x, y = i*step + a/2 - SIDE/2, j*step + a/2 - SIDE/2
            yield "  " + box(f"B5_{i}_{j}", None, x, y, a, a, LOW)
    yield '</body>'


def perimeter():
    yield '<!-- Fig. 2-9 p.16: 8680 x 5080 around 8080 x 4480, height 200. The long sides take the corners. -->'
    for sign, ns, ew in ((1, "north", "east"), (-1, "south", "west")):
        for label, x, y, w, d in ((ns, 0, sign*(Y+OY)/2, 2*OX, OY-Y), (ew, sign*(X+OX)/2, 0, OX-X, 2*Y)):
            name = "perimeter_" + label   # wall_ is reserved for the benchmark walls in humanoid/agents.py
            yield f'<body name="{name}">'
            yield "  " + box(name, "rim", x, y, w, d, HEIGHT)
            yield '</body>'


def span(centre, width):
    return centre - width/2, centre + width/2


def outposts():
    yield ('<!-- D1..4 from the 3D model, one box a member; the members of an outpost overlap at their joints, as in the '
           'model. A 30 mm bar at 45 degrees spans (length + 30) / sqrt(2) = 570.5 mm. -->')
    section, run = 30, 570.5
    length = run*math.sqrt(2) - section
    bite = 4.81                               # the model's brace reaches 4.81 mm into the foot and into the post
    for i, (sx, sy) in enumerate(CORNERS, 1):
        x, y = sx*(X+15), sy*(Y+15)
        yield f'<body name="D{i}">'
        yield "  " + box(f"D{i}_post", "frame", x, y, section, section, 1750 - HEIGHT, HEIGHT)
        # The 36 mm mount sleeves the last 32 mm of the post. Its offset of 0.75 mm turns with the corner.
        mx, my = x - sy*0.75, y + sx*0.75
        yield "  " + box(f"D{i}_mount", "frame", mx, my, 36, 36, 40, 1718)
        yield "  " + box(f"D{i}_plate", "frame", mx, my, 200, 200, 10, 1758)
        for axis, sign, line in (("x", sx, X), ("y", sy, Y)):
            u, v = sign*(line - 400), sign*(line + bite - run/2)       # the middles of the foot and of the brace
            foot = (u, y, 800, section) if axis == "x" else (x, u, section, 800)
            yield "  " + box(f"D{i}_foot_{axis}", "frame", *foot, section, HEIGHT)
            middle = HEIGHT + section - bite + run/2
            euler = (0, 45*sx, 0) if axis == "x" else (-45*sy, 0, 0)   # local z follows the bar uphill
            at = (v, y) if axis == "x" else (x, v)
            yield "  " + box(f"D{i}_brace_{axis}", "frame", *at, section, section, length, middle - length/2, euler=euler)
        yield '</body>'


def fence():
    yield ('<!-- The closed fence of the 3D model, one box a member. Each bay has two posts, two rails and a sheet; they '
           'overlap at their joints as in the model, and the 10 mm panels reach 4.5 mm into their frames. -->')
    for side, sign, short in (("east", 1, True), ("west", -1, True), ("north", 1, False), ("south", -1, False)):
        metal, sheets = {}, {}

        def bay(label, centre, width, door=False):
            # u runs along the wall, v outwards. Opposite sides differ by a half turn.
            def member(u, w, z, panel=False):
                v = (4225 if short else 2425) - (15.5 if panel else 0)
                along, across = span(sign*u, w), span(sign*v, 10 if panel else 30)
                return (across, along, z) if short else (along, across, z)

            for k, end in enumerate((-1, 1), 1):
                metal[f"{label}_post{k}"] = member(centre + end*(width-30)/2, 30, (HEIGHT, 2030))
            low = 230 if door else HEIGHT
            metal[label+"_rail1"] = member(centre, width-60, (low, low+30))
            # A door's top rail is set 30 mm into its first post in the assembly.
            metal[label+"_rail2"] = member(centre-(30 if door else 0), width-60, (2000, 2030))
            sheets[label+"_panel"] = member(centre, width, (230, 2030), panel=True)

        if short:
            bay("fixed1", -1879, 1060)
            bay("door1", -674, 1350, door=True)
            bay("door2", 676, 1350, door=True)        # the second leaf and the fixed bay share 2 mm at the jamb
            bay("fixed2", 1879, 1060)
        else:
            for k in range(8):
                bay(f"fixed{k+1}", (k-3.5)*1060, 1060)

        yield f'<body name="fence_{side}">'
        for material, members in (("metal", metal), (None, sheets)):
            for label, ((a, b), (c, d), (z, top)) in members.items():
                yield "  " + box(f"fence_{side}_{label}", material, (a+b)/2, (c+d)/2, b-a, d-c, top-z, z)
        yield '</body>'


def files():
    rows = [HEADER]
    for group in (paint(), blocks(), perimeter(), outposts(), fence()):
        rows.append("")
        rows.extend("    " + row for row in group)
    rows.append('    <!-- Chase starts chosen for walking distance, as in make_wct2017.py. Marker style from make_quad8.py. -->')
    rows.append(f'    <site name="spawn_chaser" pos="{m(*CHASER, 0)}" size="0.15" rgba="0.9 0.1 0.1 0.8"/>')
    for k, point in enumerate(EVADERS):
        rows.append(f'    <site name="evader_start_{k}" pos="{m(*point, 0)}" size="0.12" rgba="0.1 0.3 0.9 0.6"/>')
    rows += ["  </worldbody>", "</mujoco>", ""]
    walls = ['<mujoco model="rmua_2022_walls">',
             '  <!-- As in wct_quad_walls.xml, inner faces 1 m beyond the lines, height 2 m, thickness 0.1 m.',
             '       The long sides take the corners. The low protective perimeter is in both files. -->',
             '  <include file="rmua_2022.xml"/>', '  <worldbody>', '    <body name="walls">']
    x, y, t = X+1000, Y+1000, 100  # benchmark walls, arena/README.md and wct_quad_walls.xml
    for sign, ns, ew in ((1, "n", "e"), (-1, "s", "w")):
        walls.append("      " + box("wall_" + ns, None, 0, sign*(y+t/2), 2*(x+t), t, 2000))
        walls.append("      " + box("wall_" + ew, None, sign*(x+t/2), 0, t, 2*y, 2000))
    walls += ["    </body>", "  </worldbody>", "</mujoco>", ""]
    return {"rmua_2022.xml": "\n".join(rows), "rmua_2022_walls.xml": "\n".join(walls)}


def numbers(element, key):
    return tuple(map(float, element.get(key).split()))


def bounds(geom):
    """Project a box on x, y, z and the four diagonal face normals of the braces."""
    px, py, pz = numbers(geom, "pos")
    rx, ry, rz = numbers(geom, "euler") if "euler" in geom.attrib else (0, 0, 0)
    if geom.get("type") != "box" or rz or (rx and ry) or abs(rx+ry) not in (0, 45):
        raise ValueError(f"unsupported box or turn on {geom.get('name')}")
    corners = []
    for x, y, z in product(*[(-h, h) for h in numbers(geom, "size")]):
        if ry:
            x, z = (x + ry/45*z)/math.sqrt(2), (z - ry/45*x)/math.sqrt(2)
        if rx:
            y, z = (y - rx/45*z)/math.sqrt(2), (z + rx/45*y)/math.sqrt(2)
        x, y, z = px+x, py+y, pz+z
        corners.append((x, y, z, x+z, x-z, y+z, y-z))
    return tuple((min(axis), max(axis)) for axis in zip(*corners))


EPS = 1e-10  # roundoff in metres when reconstructing shared faces


def assembly(name):
    """The fence and each outpost are assemblies: their own members meet and overlap at joints, as in the model."""
    return "fence" if name.startswith("fence_") else name.split("_")[0] if name[:1] == "D" else None


def disjoint(boxes):
    # A separating direction proves two boxes are disjoint. The extra projections
    # separate inclined bars from what stands beside them even where their x/y/z bounds overlap.
    for (a, first), (b, second) in combinations(boxes.items(), 2):
        if assembly(a) is not None and assembly(a) == assembly(b):
            continue
        if all(min(q, s) - max(p, r) > EPS for (p, q), (r, s) in zip(first, second)):
            raise ValueError(f"overlap between {a} and {b}")


def check_fence(solids):
    members = {name: axes[:3] for name, axes in solids.items() if name.startswith("fence_")}
    counts = Counter(name.rsplit("_", 1)[1].rstrip("12") for name in members)
    if counts != {"post": 48, "rail": 48, "panel": 24}:
        raise ValueError(f"wrong fence counts: {counts}")
    for name, (xs, ys, zs) in members.items():
        if (xs[0] < X/1000-EPS and xs[1] > -X/1000+EPS and
                ys[0] < Y/1000-EPS and ys[1] > -Y/1000+EPS):
            raise ValueError(f"{name} inside the lines")
        if zs[0] < HEIGHT/1000-EPS:
            raise ValueError(f"{name} below the wall top")
        _, side, bay, part = name.split("_")
        kind, door, short = part.rstrip("12"), bay.startswith("door"), side in ("east", "west")
        width, depth, height = xs[1]-xs[0], ys[1]-ys[0], zs[1]-zs[0]
        expected = {"post": (.030, .030, 1.830),
                    "rail": (.030, 1.290 if door else 1., .030),
                    "panel": (.010, 1.350 if door else 1.060, 1.800)}[kind]
        dimensions = (width, depth, height) if short else (depth, width, height)
        if any(abs(a-b) > EPS for a, b in zip(dimensions, expected)):
            raise ValueError(f"wrong dimensions for {name}: {dimensions}")
        if kind == "post" and abs(zs[0] - HEIGHT/1000) > EPS:
            raise ValueError(f"{name} off wall top")
        if kind == "panel":
            centre = sum(xs if short else ys)/2
            if abs(abs(centre) - (4.2095 if short else 2.4095)) > EPS:
                raise ValueError(f"{name} off sheet plane")
    print(f"fence on wall: {counts['post']} posts, {counts['rail']} rails, {counts['panel']} panels")


def check(arena, walls):
    world = ET.fromstring(arena).find("worldbody")
    for name, x, y in (("north", 0, 2.24), ("south", 0, -2.24), ("east", 4.04, 0), ("west", -4.04, 0)):
        line = world.find(f"geom[@name='line_{name}']")
        half_size = (4.04, .025) if y else (.025, 2.24)  # Fig. 2-3 and 50 mm benchmark lines
        if numbers(line, "pos")[:2] != (x, y) or numbers(line, "size")[:2] != half_size:
            raise ValueError(f"wrong {name} line (Fig. 2-3)")
    # Only B5 has a local transform. Prove that its solids exactly partition the drawn square
    # there, then use the whole square's enclosing box for conservative world-space tests.
    solids = {}
    for body in world.findall("body"):
        name = body.get("name")
        parts = {}
        for g in body.findall("geom"):
            part = g.get("name")
            if name.startswith("fence_"):
                if (g.get("class") or g.get("group", "0") != "0" or "euler" in g.attrib or
                        g.get("contype", "1") != "1" or g.get("conaffinity", "1") != "1"):
                    raise ValueError(f"expected axis-aligned group 0 solid for {part}")
                if not part.endswith("_panel") and g.get("material") != "metal":
                    raise ValueError(f"fence member {part} is not drawn")
                if part.endswith("_panel") and (g.get("rgba") != "0 0 0 0" or g.get("material")):
                    raise ValueError(f"visible fence panel {part}")
            if g.get("class") != "drawn":
                if part in parts or part in solids:
                    raise ValueError(f"duplicate solid {part}")
                parts[part] = bounds(g)
        if name == "B5":
            disjoint(parts)
            half, h = SIDE/2000, LOW/1000
            if numbers(body, "euler") != (0, 0, 45) or not parts:
                raise ValueError("missing or unturned B5")
            area = 0
            for axes in parts.values():
                (a, b), (c, d), z = axes[:3]
                if max(abs(a), abs(b), abs(c), abs(d)) > half+EPS or z != (0, h):
                    raise ValueError("misplaced B5 tile")
                area += (b-a)*(d-c)
            if abs(area - (2*half)**2) > EPS:
                raise ValueError("incomplete B5")
            reach = math.sqrt(2)*half
            solids[name] = ((-reach, reach), (-reach, reach), (0, h))
        else:
            solids.update(parts)
    for name, axes in solids.items():
        xs, ys, zs = axes[:3]
        if max(map(abs, xs)) > OX/1000+EPS or max(map(abs, ys)) > OY/1000+EPS or zs[0] < -EPS:
            raise ValueError(f"{name} outside perimeter or below floor")
    # The benchmark walls are deliberately outside. Check their inner faces and intersections too.
    outer = ET.fromstring(walls).find("worldbody/body[@name='walls']")
    for side, axis, face, expected in (("n", 1, 0, 3.24), ("s", 1, 1, -3.24), ("e", 0, 0, 5.04), ("w", 0, 1, -5.04)):
        name = "wall_" + side
        solids[name] = bounds(outer.find(f"geom[@name='{name}']"))
        if abs(solids[name][axis][face] - expected) > EPS:
            raise ValueError(f"wrong offset for {name}")
    disjoint(solids)
    check_fence(solids)
    sites = world.findall("site")
    if [s.get("name") for s in sites] != ["spawn_chaser"] + [f"evader_start_{k}" for k in range(8)]:
        raise ValueError("expected one chaser and eight evader sites")
    minimum = math.inf
    for site in sites:
        x, y, z = numbers(site, "pos")
        if abs(x) > X/1000 or abs(y) > Y/1000 or z != 0:
            raise ValueError(f"{site.get('name')} off the floor")
        # Horizontal distance to every footprint, even the overhead plates.
        gap = min(math.hypot(max(a-x, x-b, 0), max(c-y, y-d, 0)) for (a, b), (c, d), *_ in solids.values())
        if gap < .5-EPS:
            raise ValueError(f"{site.get('name')} only {gap:g} m clear")
        minimum = min(minimum, gap)
    print(f"8.08 x 4.48 m, structures within perimeter, no overlaps, 9 sites, minimum clearance {minimum:.3f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    output = files()
    for name, text in output.items():
        path = here / name
        if args.check:
            if not path.is_file() or path.read_bytes() != text.encode():
                raise SystemExit(f"{name} differs from what this script writes")
        else:
            path.write_bytes(text.encode())
            print(f"wrote {name}")
    if args.check:
        check(output["rmua_2022.xml"], output["rmua_2022_walls.xml"])
        print("make_rmua2022 --check: PASS (both files match)")


if __name__ == "__main__":
    main()
