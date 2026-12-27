"""Render a recorded chase in an indoor sports hall, with Blender (Cycles).

    blender -b --factory-startup --python render/venue.py -- --scene scene/ --out frames/ --frames 0:471
    blender -b --factory-startup --python render/venue.py -- --scene scene/ --out still/ --frames 237 --size 3840x2160

--scene is a folder written by export_scene.py.  The arena (every board, tube and wall) and the pose of every robot link
come from the recording; frame k shows recorded state k and nothing is interpolated between states except the blur inside
the shutter time.  What is invented is the hall around them: floor, stands, lights, boards, and the materials.

The simulation has four boundary walls, 2 m high and 1 m outside the line.  Here three are clear panels; the one on the
side of the camera is left out, as a camera position would be.  The rings on the
floor are the points the two players named, the ribbons where each robot was in the last two seconds; both are graphics:
they cast no light and no shadow.  Texts on the picture are added afterwards by overlay.py.

Written for Blender 4.2 LTS to 4.5 LTS.  Needs nothing but Blender's own Python.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

RED, BLUE = (0.56, 0.012, 0.018), (0.008, 0.095, 0.50)              # liveries, linear
TEAM = {"chaser": RED, "evader": BLUE}
GLOW = {"chaser": (1.0, 0.10, 0.07), "evader": (0.05, 0.42, 1.0)}
# Shells painted in the livery; the other light shells stay bare metal, the dark ones plastic or rubber.
PAINTED = ("torso_link", "pelvis_contour_link", "hip_yaw_link", "knee_link", "shoulder_yaw_link", "wrist_roll_link", "hip_roll_link",
           "shoulder_roll_link")
RUBBER = ("ankle_roll_link", "rubber_hand")
TITLE = "RobotWCT"
ORIGINAL_VIEW = {"eye": (0.0, -13.5, 10.5), "target": (0.0, -0.4, 0.2), "fovy": 43.0}      # the camera of the plain replay
CAMERA_AT = (1.1, -14.8, 8.4)                  # a high camera position on the south stand


# ---- small helpers ----------------------------------------------------------------------------------------------------
def link(obj, collection=None):
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def mesh_object(name, vertices, faces, materials=(), smooth=None, collection=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, v)) for v in vertices], [], [tuple(map(int, f)) for f in faces])
    for m in materials:
        mesh.materials.append(m)
    if smooth is not None:
        smooth_by_angle(mesh, smooth)
    mesh.update()
    return link(bpy.data.objects.new(name, mesh), collection)


def smooth_by_angle(mesh, degrees):
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
    mesh.set_sharp_from_angle(angle=math.radians(degrees))


BOX_V = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
BOX_F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]      # -x +x -y +y -z +z


def box(name, half, at=(0, 0, 0), turn=None, materials=(), bevel=0.0, collection=None):
    obj = mesh_object(name, BOX_V * np.asarray(half, float), BOX_F, materials, collection=collection)
    obj.matrix_world = Matrix.Translation(at) @ (Matrix(np.asarray(turn, float).reshape(3, 3).tolist()).to_4x4() if turn is not None else Matrix())
    if bevel:
        mod = obj.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments, mod.limit_method = min(bevel, 0.45 * 2 * min(half)), 2, "NONE"
        obj.data.polygons.foreach_set("use_smooth", np.ones(len(obj.data.polygons), dtype=bool))
        mod.harden_normals = True
    return obj


def capsule_arrays(radius, half, segments=20, rings=5):
    """Vertices and faces of a capsule along z."""
    profile = [(radius * math.sin(a), -half - radius * math.cos(a)) for a in np.linspace(0.0, math.pi / 2, rings + 1)]
    profile += [(r, -z) for r, z in reversed(profile)]
    v, f = [], []
    for r, z in profile:
        v += [(r * math.cos(t), r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, segments, endpoint=False)]
    for i in range(len(profile) - 1):
        for j in range(segments):
            k = (j + 1) % segments
            f.append((i * segments + j, i * segments + k, (i + 1) * segments + k, (i + 1) * segments + j))
    return np.array(v), f


def ball_arrays(radius, segments=24, rings=12):
    """Vertices and faces of a ball."""
    v = [(0.0, 0.0, -radius)]
    for i in range(1, rings):
        a = math.pi * i / rings
        v += [(radius * math.sin(a) * math.cos(t), radius * math.sin(a) * math.sin(t), -radius * math.cos(a))
              for t in np.linspace(0, 2 * math.pi, segments, endpoint=False)]
    v.append((0.0, 0.0, radius))
    f = [(0, 1 + (j + 1) % segments, 1 + j) for j in range(segments)]
    for i in range(rings - 2):
        for j in range(segments):
            k = (j + 1) % segments
            f.append((1 + i * segments + j, 1 + i * segments + k, 1 + (i + 1) * segments + k, 1 + (i + 1) * segments + j))
    last = 1 + (rings - 2) * segments
    f += [(last + j, last + (j + 1) % segments, len(v) - 1) for j in range(segments)]
    return np.array(v), f


def disc_arrays(radius, half, segments=48):
    """Vertices and faces of a flat cylinder along z."""
    ring = [(radius * math.cos(t), radius * math.sin(t)) for t in np.linspace(0, 2 * math.pi, segments, endpoint=False)]
    v = np.array([(x, y, z) for z in (-half, half) for x, y in ring])
    f = [(j, (j + 1) % segments, segments + (j + 1) % segments, segments + j) for j in range(segments)]
    return v, f + [tuple(range(segments))[::-1], tuple(range(segments, 2 * segments))]


def joined(name, pieces, materials, smooth=40, collection=None):
    """One object from many (vertices, faces) pieces."""
    v, f, base = [], [], 0
    for pv, pf in pieces:
        v.append(pv)
        f += [tuple(i + base for i in face) for face in pf]
        base += len(pv)
    return mesh_object(name, np.concatenate(v), f, materials, smooth, collection)


def placed(vertices, at, turn):
    return vertices @ np.asarray(turn, float).reshape(3, 3).T + np.asarray(at, float)


def rod(a, b, radius, segments=10):
    """Vertices and faces of a straight rod from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    z = (b - a) / np.linalg.norm(b - a)
    x = np.cross(z, (0.0, 0.0, 1.0) if abs(z[2]) < 0.9 else (1.0, 0.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    ring = [(math.cos(t), math.sin(t)) for t in np.linspace(0, 2 * math.pi, segments, endpoint=False)]
    v = np.array([end + radius * (c * x + s * y) for end in (a, b) for c, s in ring])
    f = [(j, (j + 1) % segments, segments + (j + 1) % segments, segments + j) for j in range(segments)]
    return v, f + [tuple(range(segments))[::-1], tuple(range(segments, 2 * segments))]


# ---- materials --------------------------------------------------------------------------------------------------------
class Shader:
    """A principled material with a few procedural textures in object or world coordinates."""

    def __init__(self, name, colour, roughness=0.5, metallic=0.0, specular=0.5, coat=0.0, coat_roughness=0.08):
        self.material = bpy.data.materials.new(name)
        self.material.use_nodes = True
        self.tree = self.material.node_tree
        self.bsdf = self.tree.nodes["Principled BSDF"]
        self.set("Base Color", (*colour, 1.0))
        for key, value in (("Roughness", roughness), ("Metallic", metallic), ("Specular IOR Level", specular), ("Coat Weight", coat),
                           ("Coat Roughness", coat_roughness)):
            self.set(key, value)
        self.colour, self.rough = colour, roughness

    def set(self, key, value):
        self.bsdf.inputs[key].default_value = value

    def node(self, kind, **settings):
        n = self.tree.nodes.new(kind)
        for key, value in settings.items():
            setattr(n, key, value)
        return n

    def wire(self, a, b):
        self.tree.links.new(a, b)

    def coordinates(self, scale=(1, 1, 1), turn=0.0, world=True):
        source = self.node("ShaderNodeNewGeometry").outputs["Position"] if world else self.node("ShaderNodeTexCoord").outputs["Object"]
        m = self.node("ShaderNodeMapping")
        m.inputs["Scale"].default_value, m.inputs["Rotation"].default_value = scale, (0.0, 0.0, turn)
        self.wire(source, m.inputs["Vector"])
        return m.outputs["Vector"]

    def noise(self, vector, scale, detail=4.0, roughness=0.55):
        n = self.node("ShaderNodeTexNoise")
        for key, value in (("Scale", scale), ("Detail", detail), ("Roughness", roughness)):
            n.inputs[key].default_value = value
        self.wire(vector, n.inputs["Vector"])
        return n.outputs["Fac"] if "Fac" in n.outputs else n.outputs[0]

    def spread(self, value, low, high, to_low, to_high):
        r = self.node("ShaderNodeMapRange")
        r.clamp = True
        self.wire(value, r.inputs["Value"])
        for key, v in (("From Min", low), ("From Max", high), ("To Min", to_low), ("To Max", to_high)):
            r.inputs[key].default_value = v
        return r.outputs["Result"]

    def maths(self, operation, a, b=None):
        n = self.node("ShaderNodeMath", operation=operation)
        for socket, v in zip(n.inputs, (a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                socket.default_value = v
            else:
                self.wire(v, socket)
        return n.outputs["Value"]

    def shade(self, factor):
        """Base colour times a factor."""
        n = self.node("ShaderNodeVectorMath", operation="SCALE")
        n.inputs[0].default_value = self.colour
        self.wire(factor, n.inputs["Scale"])
        self.wire(n.outputs["Vector"], self.bsdf.inputs["Base Color"])

    def bump(self, height, strength, distance=0.002):
        n = self.node("ShaderNodeBump")
        n.inputs["Strength"].default_value, n.inputs["Distance"].default_value = strength, distance
        self.wire(height, n.inputs["Height"])
        self.wire(n.outputs["Normal"], self.bsdf.inputs["Normal"])

    def worn(self, scale=6.0, shade=0.10, rough=0.12):
        """Uneven colour and gloss, as on anything that has been used."""
        cloud = self.noise(self.coordinates(world=False), scale, 6.0, 0.62)
        self.shade(self.spread(cloud, 0.3, 0.7, 1.0 - shade, 1.0 + shade))
        self.wire(self.spread(cloud, 0.3, 0.7, self.rough - rough / 2, self.rough + rough / 2), self.bsdf.inputs["Roughness"])
        return self


def glow(name, colour, strength, alpha=1.0, fade=None):
    """Light of its own.  alpha below 1 lets the surface behind through; fade: a point attribute that scales it."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    out, emit = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value, emit.inputs["Strength"].default_value = (*colour, 1.0), strength
    if alpha >= 1.0 and fade is None:
        t.links.new(emit.outputs[0], out.inputs["Surface"])
        return m
    mix, clear = t.nodes.new("ShaderNodeMixShader"), t.nodes.new("ShaderNodeBsdfTransparent")
    mix.inputs["Fac"].default_value = alpha
    if fade is not None:
        a, times = t.nodes.new("ShaderNodeAttribute"), t.nodes.new("ShaderNodeMath")
        a.attribute_name, times.operation = fade, "MULTIPLY"
        times.inputs[1].default_value = alpha
        t.links.new(a.outputs["Fac"], times.inputs[0])
        t.links.new(times.outputs[0], mix.inputs["Fac"])
    t.links.new(clear.outputs[0], mix.inputs[1])
    t.links.new(emit.outputs[0], mix.inputs[2])
    t.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def clear_panel():
    """A thin sheet of polycarbonate: nearly all light goes straight through, a little is reflected."""
    m = bpy.data.materials.new("clear panel")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    out, mix = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeMixShader")
    clear, gloss, fresnel = t.nodes.new("ShaderNodeBsdfTransparent"), t.nodes.new("ShaderNodeBsdfGlossy"), t.nodes.new("ShaderNodeFresnel")
    clear.inputs["Color"].default_value = (0.965, 0.985, 0.975, 1.0)
    gloss.inputs["Roughness"].default_value, fresnel.inputs["IOR"].default_value = 0.07, 1.16
    weak = t.nodes.new("ShaderNodeMath")
    weak.operation, weak.inputs[1].default_value = "MULTIPLY", 0.35          # a coated sheet: little glare at grazing angles
    for a, b in ((fresnel.outputs[0], weak.inputs[0]), (weak.outputs[0], mix.inputs["Fac"]), (clear.outputs[0], mix.inputs[1]),
                 (gloss.outputs[0], mix.inputs[2]), (mix.outputs[0], out.inputs["Surface"])):
        t.links.new(a, b)
    return m


def floor_material(name, colour, seams):
    s = Shader(name, colour, roughness=0.30, specular=0.45)
    where = s.coordinates()
    cloud = s.noise(where, 0.55, 5.0, 0.6)
    scuffs = s.noise(s.coordinates((1.0, 9.0, 1.0), 0.6), 1.7, 7.0, 0.68)
    more = s.noise(s.coordinates((8.0, 1.1, 1.0), -0.35), 1.3, 7.0, 0.68)
    marks = s.maths("MAXIMUM", s.spread(scuffs, 0.60, 0.74, 0.0, 1.0), s.spread(more, 0.62, 0.76, 0.0, 1.0))
    tone = s.maths("MULTIPLY", s.spread(cloud, 0.3, 0.7, 0.93, 1.05), s.spread(marks, 0.0, 1.0, 1.0, 0.88))
    if seams:                                                # welds between the 2 m rolls of the covering
        split = s.node("ShaderNodeSeparateXYZ")
        s.wire(where, split.inputs[0])
        off = s.maths("ABSOLUTE", s.maths("SUBTRACT", s.maths("FRACT", s.maths("ADD", s.maths("DIVIDE", split.outputs[0], 2.0), 0.5)), 0.5))
        tone = s.maths("MULTIPLY", tone, s.spread(off, 0.0012, 0.0035, 0.74, 1.0))
    s.shade(tone)
    s.wire(s.maths("ADD", s.spread(cloud, 0.3, 0.7, 0.25, 0.36), s.maths("MULTIPLY", marks, 0.10)), s.bsdf.inputs["Roughness"])
    s.bump(s.noise(where, 160.0, 2.0), 0.10, 0.0006)
    return s.material


def lay_lawn(x0, x1, y0, y1, seed=2021, blades=14000):
    """A mown lawn over a rectangle: earth, and on it a few square metres of grass laid out again and again, each time
    turned another way.  Its colour changes from place to place, green to straw, and from blade to blade."""
    rng = np.random.default_rng(seed)
    earth = Shader("earth", (0.050, 0.046, 0.020), 0.95, specular=0.1)
    earth.shade(earth.spread(earth.noise(earth.coordinates(), 0.9, 6.0, 0.6), 0.35, 0.65, 0.60, 1.25))
    earth.bump(earth.noise(earth.coordinates(), 45.0, 6.0, 0.7), 0.5, 0.010)
    mesh_object("lawn", [(x0, y0, 0.0006), (x1, y0, 0.0006), (x1, y1, 0.0006), (x0, y1, 0.0006)], [(0, 1, 2, 3)], (earth.material,))
    grass = Shader("grass", (0.050, 0.100, 0.018), 0.58, specular=0.30)
    where = grass.coordinates()
    dry = grass.maths("ADD", grass.maths("MULTIPLY", grass.noise(where, 0.42, 6.0, 0.62), 0.65),
                      grass.maths("MULTIPLY", grass.noise(where, 3.1, 4.0, 0.60), 0.35))
    tint = grass.node("ShaderNodeMixRGB")
    tint.inputs["Color1"].default_value, tint.inputs["Color2"].default_value = (0.066, 0.145, 0.025, 1.0), (0.215, 0.195, 0.065, 1.0)
    grass.wire(grass.spread(dry, 0.44, 0.66, 0.0, 0.8), tint.inputs["Fac"])
    each = grass.node("ShaderNodeVectorMath", operation="SCALE")
    grass.wire(tint.outputs["Color"], each.inputs[0])
    grass.wire(grass.spread(grass.node("ShaderNodeNewGeometry").outputs["Random Per Island"], 0.0, 1.0, 0.65, 1.40), each.inputs["Scale"])
    grass.wire(each.outputs["Vector"], grass.bsdf.inputs["Base Color"])
    up = grass.node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")          # blades stand; a lawn is lit as what lies
    grass.wire(grass.node("ShaderNodeNewGeometry").outputs["Normal"], up.inputs[0])
    up.inputs[1].default_value, up.inputs[2].default_value = (0.45, 0.45, 0.45), (0.0, 0.0, 0.8)
    level = grass.node("ShaderNodeVectorMath", operation="NORMALIZE")
    grass.wire(up.outputs["Vector"], level.inputs[0])
    grass.wire(level.outputs["Vector"], grass.bsdf.inputs["Normal"])
    pieces = []
    for k in range(4):
        at, turn = rng.uniform(-0.5, 0.5, (blades, 2)), rng.uniform(0, 2 * math.pi, blades)
        side = np.column_stack([np.cos(turn), np.sin(turn), np.zeros(blades)]) * rng.uniform(0.0012, 0.0022, blades)[:, None]
        tall, bend = rng.uniform(0.016, 0.036, blades), rng.uniform(0, 2 * math.pi, blades)
        lean = np.column_stack([np.cos(bend), np.sin(bend), np.zeros(blades)]) * (tall * rng.uniform(0.1, 0.9, blades))[:, None]
        foot, rise = np.column_stack([at, np.zeros(blades)]), np.column_stack([np.zeros((blades, 2)), tall])
        knee, tip = foot + 0.35 * lean + 0.62 * rise, foot + lean + rise
        v = np.stack([foot - side, foot + side, knee - 0.8 * side, knee + 0.8 * side, tip], axis=1).reshape(-1, 3)
        first = 5 * np.arange(blades)[:, None]
        f = np.concatenate([first + np.array(t) for t in ((0, 1, 3), (0, 3, 2), (2, 3, 4))]).tolist()
        mesh = bpy.data.meshes.new(f"grass {k}")
        mesh.from_pydata(v.tolist(), [], f)
        mesh.materials.append(grass.material)
        mesh.update()
        pieces.append(mesh)
    for i in range(int(math.ceil(x1 - x0))):
        for j in range(int(math.ceil(y1 - y0))):
            patch = link(bpy.data.objects.new(f"grass {i} {j}", pieces[int(rng.integers(4))]))
            patch.location = (min(x0 + i, x1 - 1) + 0.5, min(y0 + j, y1 - 1) + 0.5, 0.0)
            patch.rotation_euler = (0.0, 0.0, math.pi / 2 * int(rng.integers(4)))


# ---- the arena, from the recording --------------------------------------------------------------------------------------
# materials drawn in the arena file's own colour: the painted boards and the banner of the 2017 arena, and the blocks,
# the wall, the fence and the outposts of the RoboMaster Battlefield
OWN_COLOUR = ("painted", "banner", "block", "clear", "rim", "metal", "frame")
# Arenas whose files give every part the colour that it has in the video, and the colour of their floor
COLOURED = {"wct_2026": (0.62, 0.62, 0.64), "wct_2015": (0.155, 0.152, 0.150), "wct_meetup13": (0.046, 0.055, 0.060),
            "flight2018": (0.66, 0.63, 0.66)}


def own_floor(field):
    """The colour of the floor inside the lines, for an arena that has one of its own; None for the others."""
    return COLOURED.get(field.removesuffix("_walls"))


def build_arena(parts, field=""):
    coloured = own_floor(field) is not None
    deck = Shader("deck", (0.026, 0.027, 0.030), 0.46, specular=0.45).worn(5.0, 0.35, 0.20).material
    panel = Shader("panel", (0.040, 0.043, 0.050), 0.42, specular=0.5).worn(4.0, 0.25, 0.18).material
    beam = Shader("beam", (0.018, 0.018, 0.020), 0.40, specular=0.5).worn(6.0, 0.30, 0.20).material
    plate = Shader("plate", (0.42, 0.018, 0.016), 0.38, specular=0.5).worn(5.0, 0.15, 0.15).material
    ply = Shader("plywood edge", (0.50, 0.34, 0.19), 0.6).worn(40.0, 0.25, 0.1).material
    steel = Shader("tube", (0.052, 0.055, 0.062), 0.30, metallic=0.55, specular=0.6).worn(9.0, 0.2, 0.14).material
    tape = Shader("line", (0.80, 0.80, 0.78), 0.45).worn(3.0, 0.08, 0.1).material
    kinds, tubes, posts, paints = {"wood": deck, "panel": panel, "beam": beam, "plate": plate, "line": tape}, [], [], {}
    bright, balls = [], {}                                   # galvanized tubes; balls by material

    def own(p):
        """A board in the arena file's own colour: the painted boards and the banner of the 2017 arena."""
        key = (p["material"], "own")
        if key not in paints:
            colour = tuple(c ** 2.2 for c in p["rgba"][:3])          # the file's colours are for the screen
            paints[key] = Shader(f"board {p['material']}", colour, 0.5, specular=0.4).worn(6.0, 0.12, 0.14).material
        return paints[key]

    def paint(p, mat):
        """The colour of a court's mat or of a painted lane, as the arena file gives it."""
        key = (p["material"], mat)
        if key not in paints:
            colour = tuple(c ** 2.2 for c in p["rgba"][:3])          # the file's colours are for the screen
            paints[key] = floor_material(f"mat {p['material']}", colour, False) if mat else \
                Shader(f"paint {p['material']}", colour, 0.45).worn(3.0, 0.08, 0.1).material
        return paints[key]
    painted = 0
    for p in parts:
        if p["role"] == "wall" or coloured and p["rgba"] and p["rgba"][3] < 0.3:      # the walls of a hall and what stands behind them: see-through
            continue
        if p["kind"] == "capsule":
            v, f = capsule_arrays(p["size"][0], p["size"][1])
            if coloured and p["material"] == "hazard":       # a tube with coloured tape round it
                balls.setdefault(p["material"], [p["rgba"], []])[1].append((placed(v, p["at"], p["turn"]), f))
                continue
            zinc_ = p["material"] == "galvanized" or coloured and p["material"] in ("bright", "steel")
            (posts if p["material"] == "post" else bright if zinc_ else tubes).append((placed(v, p["at"], p["turn"]), f))
            continue
        if p["kind"] == "sphere":
            v, f = ball_arrays(p["size"][0])
            balls.setdefault(p["material"], [p["rgba"], []])[1].append((placed(v, p["at"], p["turn"]), f))
            continue
        if p["kind"] == "cylinder":                         # a painted disc: a hair above the lines before it, as they are
            painted += 1
            v, f = disc_arrays(p["size"][0], p["size"][1])
            v = placed(v, [p["at"][0], p["at"][1], p["at"][2] + 0.00004 * painted], p["turn"])
            mesh_object(p["name"], v, f, (paint(p, False),))
            continue
        if p["role"] == "line":                             # painted lines and lanes cross one another at one height:
            painted += 1                                    # each lies a hair above the one before, or the crossings
            p = dict(p, at=[p["at"][0], p["at"][1], p["at"][2] + 0.00004 * painted])     # render black
        if p["role"] in ("mat", "line") and p["material"] != "line":      # a court's own colours: its mat, its lanes
            box(p["name"], p["size"], p["at"], p["turn"], (paint(p, p["role"] == "mat"),))
            continue
        thin = int(np.argmin(p["size"]))
        board = p["role"] == "part" and p["size"][thin] < 0.012
        look = own(p) if coloured or p["material"] in OWN_COLOUR else kinds.get(p["material"], panel)
        obj = box(p["name"], p["size"], p["at"], p["turn"], (look, ply) if board else (look,),
                  bevel=0.0022 if board else 0.0 if p["role"] == "line" else 0.005)
        if board:                                            # the 18 mm sides of a board show the plywood
            for face in obj.data.polygons:
                face.material_index = 0 if face.index // 2 == thin else 1
    if tubes:
        joined("tubes", tubes, (steel,), smooth=50)
    if posts:                                                # the posts of a kho-kho field: white, as the rules prefer
        white = Shader("post", (0.80, 0.80, 0.78), 0.35, specular=0.5).worn(6.0, 0.08, 0.1).material
        joined("posts", posts, (white,), smooth=50)
    if bright:                                               # the tubes of a parkour park: galvanized steel
        zinc = Shader("galvanized", (0.36, 0.37, 0.39), 0.36, metallic=0.85, specular=0.5).worn(14.0, 0.14, 0.16).material
        joined("galvanized tubes", bright, (zinc,), smooth=50)
    for material, (rgba, pieces) in balls.items():           # and its balls: matt plastic in the arena file's colour
        colour = tuple(c ** 2.2 for c in rgba[:3]) if rgba else (0.012, 0.012, 0.014)
        plastic = Shader(f"ball {material}", colour, 0.48, specular=0.4).worn(7.0, 0.10, 0.14).material
        joined(f"balls {material}", pieces, (plastic,), smooth=50)


def build_boundary(parts):
    """The simulation's walls as clear panels on slim posts, but for the one between the camera and the court."""
    walls = [p for p in parts if p["role"] == "wall"]
    if not walls:
        return
    clear, rail = clear_panel(), Shader("rail", (0.34, 0.35, 0.37), 0.32, metallic=0.9).worn(8.0, 0.1, 0.1).material
    edge = Shader("panel edge", (0.55, 0.68, 0.66), 0.25, specular=0.6).material
    for p in walls:
        along = 0 if p["size"][0] > p["size"][1] else 1
        across, sign = 1 - along, math.copysign(1.0, p["at"][1 - along])
        if across == 1 and sign < 0:
            continue
        face, height, reach = p["at"][across] - sign * p["size"][across], 2 * p["size"][2], p["size"][along] - 2 * p["size"][across]
        count = 6
        for i in range(count):
            a, b = (-reach + 2 * reach * i / count + 0.006, -reach + 2 * reach * (i + 1) / count - 0.006)
            corner = lambda s, z: tuple(s if k == along else face if k == across else z for k in range(3))
            sheet = mesh_object(f"{p['name']} {i}", [corner(a, 0.05), corner(b, 0.05), corner(b, height), corner(a, height)], [(0, 1, 2, 3)], (clear,))
            sheet.visible_shadow = False
            half, at = [0.0] * 3, [0.0] * 3
            half[along], half[across], half[2] = (b - a) / 2, 0.005, 0.004
            at[along], at[across], at[2] = (a + b) / 2, face, height + 0.004
            box(f"{p['name']} top {i}", half, at, materials=(edge,))
        half, at = [0.0] * 3, [0.0] * 3
        half[along], half[across], half[2] = reach, 0.03, 0.03
        at[across], at[2] = face + sign * 0.03, 0.03
        box(f"{p['name']} foot", half, at, materials=(rail,), bevel=0.004)
        for i in range(count + 1):
            half, at = [0.022, 0.022, height / 2 + 0.02], [0.0, 0.0, height / 2 + 0.02]
            at[along], at[across] = -reach + 2 * reach * i / count, face + sign * 0.045
            box(f"{p['name']} post {i}", half, at, materials=(rail,), bevel=0.003)


# ---- the robots ---------------------------------------------------------------------------------------------------------
def robot_materials(robot):
    paint = Shader(f"{robot} paint", TEAM[robot], 0.34, specular=0.5, coat=0.75, coat_roughness=0.09).worn(14.0, 0.05, 0.10).material
    metal = Shader(f"{robot} metal", (0.42, 0.43, 0.45), 0.30, metallic=0.95).worn(18.0, 0.08, 0.14).material
    plastic = Shader(f"{robot} plastic", (0.016, 0.017, 0.019), 0.28, specular=0.5, coat=0.3, coat_roughness=0.12).worn(16.0, 0.2, 0.12).material
    rubber = Shader(f"{robot} rubber", (0.012, 0.012, 0.013), 0.62, specular=0.4).worn(20.0, 0.25, 0.15).material
    visor = Shader(f"{robot} visor", (0.006, 0.007, 0.009), 0.07, specular=0.7, coat=1.0, coat_roughness=0.03).material
    return paint, metal, plastic, rubber, visor


def build_robots(folder, scene):
    """The shells of both robots, each an object that is animated by the pose of its link."""
    recorded, arrays = np.load(folder / "poses.npz"), np.load(folder / "shells.npz")
    poses, links, robots = recorded["poses"], [str(n) for n in recorded["links"]], [str(n) for n in recorded["robots"]]
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    meshes = []
    for i, shell in enumerate(scene["shells"]):
        mesh = bpy.data.meshes.new(shell["mesh"])
        mesh.from_pydata(arrays[f"v{i}"].tolist(), [], arrays[f"f{i}"].tolist())
        mesh.materials.append(None)
        smooth_by_angle(mesh, 32)
        mesh.update()
        meshes.append(mesh)
    shells = list(scene["shells"])
    head = next((i for i, s in enumerate(shells) if s["mesh"] == "head_link"), None)
    if head is not None:               # the head of the G1 model is open at the visor: close it with a dark shell inside
        v = arrays[f"v{head}"]
        low, high = v.min(axis=0), v.max(axis=0)
        middle, half = (low + high) / 2, (high - low) / 2 * 0.93
        turn = np.linspace(0, 2 * math.pi, 32, endpoint=False)
        rings = np.linspace(-math.pi / 2, math.pi / 2, 18)
        points = [(math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b)) for b in rings for a in turn]
        faces = [(i * 32 + j, i * 32 + (j + 1) % 32, (i + 1) * 32 + (j + 1) % 32, (i + 1) * 32 + j) for i in range(17) for j in range(32)]
        mesh = bpy.data.meshes.new("visor backing")
        mesh.from_pydata([tuple(middle + half * np.array(p)) for p in points], [], faces)
        mesh.materials.append(None)
        smooth_by_angle(mesh, 80)
        mesh.update()
        meshes.append(mesh)
        shells.append({"mesh": "visor backing", "link": shells[head]["link"], "material": "black"})
    for r, robot in enumerate(robots):
        paint, metal, plastic, rubber, visor = robot_materials(robot)
        for mesh, shell in zip(meshes, shells):
            name = shell["mesh"]
            look = visor if name in ("head_link", "visor backing") else rubber if any(k in name for k in RUBBER) else \
                paint if any(k in name for k in PAINTED) and shell["material"] != "black" else \
                plastic if shell["material"] == "black" else metal
            obj = link(bpy.data.objects.new(f"{robot} {name}", mesh))
            obj.material_slots[0].link, obj.material_slots[0].material = "OBJECT", look
            obj.rotation_mode = "QUATERNION"
            track = poses[:, r, links.index(shell["link"])]
            obj.location, obj.rotation_quaternion = track[0, :3].tolist(), track[0, 3:].tolist()
            obj.keyframe_insert("location", frame=0)
            obj.keyframe_insert("rotation_quaternion", frame=0)
            frames = np.arange(len(track), dtype=np.float64)
            for curve in obj.animation_data.action.fcurves:
                values = track[:, curve.array_index + (0 if curve.data_path == "location" else 3)]
                curve.keyframe_points.add(len(track) - 1)
                curve.keyframe_points.foreach_set("co", np.column_stack([frames, values]).ravel())
                curve.keyframe_points.foreach_set("interpolation", np.full(len(track), linear))
                curve.update()


# ---- the hall -----------------------------------------------------------------------------------------------------------
def text(words, size, at, turn=(0, 0, 0), material=None, font=None, spacing=1.0, collection=None):
    curve = bpy.data.curves.new(words, "FONT")
    curve.body, curve.size, curve.align_x, curve.align_y, curve.space_character = words, size, "CENTER", "CENTER", spacing
    if font:
        curve.font = font
    obj = link(bpy.data.objects.new(words, curve), collection)
    obj.location, obj.rotation_euler = at, turn
    if material:
        curve.materials.append(material)
    return obj


def led_board(name, centre, width, height, yaw, words, font):
    """A perimeter board: a dark frame, a blue screen that is brighter in its middle, and lettering."""
    base = Matrix.Translation(centre) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(math.radians(-9), 4, "X")
    frame = box(f"{name} frame", (width / 2, 0.05, height / 2 + 0.03), materials=(Shader(f"{name} frame", (0.01, 0.01, 0.012), 0.5).material,), bevel=0.01)
    frame.matrix_world = base
    m = bpy.data.materials.new(f"{name} screen")
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    out, emit, ramp = t.nodes.new("ShaderNodeOutputMaterial"), t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeValToRGB")
    where, split, wave = t.nodes.new("ShaderNodeTexCoord"), t.nodes.new("ShaderNodeSeparateXYZ"), t.nodes.new("ShaderNodeMath")
    wave.operation, wave.inputs[1].default_value = "PINGPONG", 2.6
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (0.002, 0.012, 0.05, 1), (0.004, 0.10, 0.42, 1)
    ramp.color_ramp.elements[1].position = 1.0
    scale = t.nodes.new("ShaderNodeMath")
    scale.operation, scale.inputs[1].default_value = "DIVIDE", 2.6
    for a, b in ((where.outputs["Object"], split.inputs[0]), (split.outputs[0], wave.inputs[0]), (wave.outputs[0], scale.inputs[0]),
                 (scale.outputs[0], ramp.inputs[0]), (ramp.outputs[0], emit.inputs["Color"]), (emit.outputs[0], out.inputs["Surface"])):
        t.links.new(a, b)
    emit.inputs["Strength"].default_value = 2.0
    w, h = width / 2 - 0.03, height / 2
    screen = mesh_object(f"{name} screen", [(-w, -0.052, -h), (w, -0.052, -h), (w, -0.052, h), (-w, -0.052, h)], [(0, 1, 2, 3)], (m,))
    screen.matrix_world = base
    letters, count = glow(f"{name} letters", (0.92, 0.96, 1.0), 3.2), max(1, round(width / 5.2))
    for i in range(count):
        t = text(words, height * 0.56, (0, 0, 0), material=letters, font=font)
        t.matrix_world = base @ Matrix.Translation((-width / 2 + width * (i + 0.5) / count, -0.058, 0.0)) @ Matrix.Rotation(math.pi / 2, 4, "X")


def seat_mesh():
    """A moulded seat, 0.46 m wide, its front towards -y."""
    profile = [(-0.02, 0.405), (0.02, 0.425), (0.20, 0.405), (0.36, 0.405), (0.42, 0.45), (0.455, 0.60), (0.485, 0.80), (0.495, 0.835)]
    across = np.linspace(-0.225, 0.225, 7)
    v = [(x, y + 0.35 * x * x, z + 0.45 * x * x) for y, z in profile for x in across]
    n = len(across)
    f = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(len(profile) - 1) for j in range(n - 1)]
    obj = mesh_object("seat", v, f, smooth=60)
    solid, round_ = obj.modifiers.new("solid", "SOLIDIFY"), obj.modifiers.new("round", "SUBSURF")
    solid.thickness, round_.levels, round_.render_levels = 0.016, 1, 1
    bpy.context.view_layer.update()
    baked = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(obj)
    baked.materials.clear()
    baked.materials.append(None)
    return baked


def stand(name, centre, yaw, width, rows, seat, colours, grey, rail):
    """Stepped rows of seats; the first row is nearest to the court."""
    base = Matrix.Translation(centre) @ Matrix.Rotation(yaw, 4, "Z")
    depth, rise, kerb = 0.86, 0.38, 0.32
    for i in range(rows):
        top = kerb + i * rise
        step = box(f"{name} step {i}", (width / 2, depth / 2, top / 2), materials=(grey,), bevel=0.01)
        step.matrix_world = base @ Matrix.Translation((0.0, depth * (i + 0.5), top / 2))
        count = int(width / 0.52)
        for j in range(count):
            if j % 14 in (6, 7):                                                   # aisles
                continue
            s = link(bpy.data.objects.new(f"{name} seat", seat))
            s.material_slots[0].link, s.material_slots[0].material = "OBJECT", colours[(j // 7 + i // 3) % len(colours)]
            s.matrix_world = base @ Matrix.Translation(((j - (count - 1) / 2) * 0.52, depth * i + 0.30, top))
    pieces = [rod((-width / 2, -0.12, 0.0 + h), (width / 2, -0.12, h), 0.022) for h in (0.55, 1.05)]
    pieces += [rod((x, -0.12, 0.0), (x, -0.12, 1.05), 0.022) for x in np.linspace(-width / 2, width / 2, max(2, int(width / 1.8)))]
    joined(f"{name} rail", pieces, (rail,), smooth=60).matrix_world = base


def truss(a, b, width=0.36):
    """Pieces of a four-chord lighting truss from a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    along = (b - a) / np.linalg.norm(b - a)
    side = np.cross(along, (0, 0, 1.0))
    up, h, pieces = np.array((0, 0, 1.0)), width / 2, []
    corners = [h * (s * side + u * up) for s, u in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pieces += [rod(a + c, b + c, 0.024, 8) for c in corners]
    bays = max(2, int(np.linalg.norm(b - a) / 0.5))
    for i in range(bays):
        p, q = a + (b - a) * i / bays, a + (b - a) * (i + 1) / bays
        for k in range(4):
            c, d = corners[k], corners[(k + 1) % 4]
            pieces.append(rod(p + (c if i % 2 else d), q + (d if i % 2 else c), 0.010, 6))
    return pieces


def area_light(name, at, target, size, watts, colour=(1.0, 0.965, 0.92), size_y=None):
    data = bpy.data.lights.new(name, "AREA")
    data.shape, data.size, data.size_y, data.energy, data.color = "RECTANGLE", size, size_y or size, watts, colour
    obj = link(bpy.data.objects.new(name, data))
    obj.matrix_world = Matrix.Translation(at) @ (Vector(target) - Vector(at)).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    return obj


def build_hall(fonts, power=1.0, half=(6.0, 6.0), court=(0.300, 0.318, 0.335), lawn=False):
    """The hall round the arena.  half: half the length east to west and half the width south to north of the
    competition area; the hall was drawn for the 12 m square (6, 6) and grows with a larger area: everything east of the
    arena moves east by dx, everything north of it north by dy, and what spans it gets longer.  court: the colour of
    the floor inside the lines (the 2017 arena stood on a dark stage).  lawn: grass instead, to 2.6 m beyond the lines
    and further on the side of the camera (the 2021 arena stood in a garden)."""
    dx, dy = half[0] - 6.0, half[1] - 6.0
    court = floor_material("court", tuple(court), True)
    surround = floor_material("surround", (0.010, 0.028, 0.072), False)
    concrete = Shader("concrete", (0.050, 0.052, 0.056), 0.75).worn(1.5, 0.2, 0.1).material
    wall = Shader("wall", (0.030, 0.034, 0.042), 0.70).worn(0.8, 0.2, 0.1).material
    aluminium = Shader("aluminium", (0.55, 0.56, 0.58), 0.34, metallic=0.95).worn(6.0, 0.08, 0.12).material
    heavy = bpy.data.fonts.load(str(fonts / "Lato-Black.ttf")) if fonts else None

    def slab(name, x0, x1, y0, y1, z, material):
        return mesh_object(name, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2, 3)], (material,))
    west, east, south, north = -20 - dx, 20 + dx, -22 - dy, 21 + dy
    slab("surround", west, east, south, north, 0.0, surround)
    if lawn:
        lay_lawn(-half[0] - 2.6, half[0] + 2.6, -half[1] - 9.0, half[1] + 2.6)
    else:
        slab("court", -half[0] - 0.05, half[0] + 0.05, -half[1] - 0.05, half[1] + 0.05, 0.0006, court)
    for name, pts in (("north", [(west, north, 0), (east, north, 0), (east, north, 10.5), (west, north, 10.5)]),
                      ("south", [(east, south, 0), (west, south, 0), (west, south, 10.5), (east, south, 10.5)]),
                      ("west", [(west, south, 0), (west, north, 0), (west, north, 10.5), (west, south, 10.5)]),
                      ("east", [(east, north, 0), (east, south, 0), (east, south, 10.5), (east, north, 10.5)]),
                      ("ceiling", [(west, south, 10.5), (west, north, 10.5), (east, north, 10.5), (east, south, 10.5)])):
        mesh_object(f"{name} wall", pts, [(0, 1, 2, 3)], (wall,))
    # Vertical battens break up the north wall.
    battens = [placed(BOX_V * (0.06, 0.05, 3.4), (x, north - 0.1, 6.2), np.eye(3)) for x in np.arange(west + 0.4, east - 0.3, 0.8)]
    joined("battens", [(v, BOX_F) for v in battens], (Shader("batten", (0.055, 0.060, 0.072), 0.6).material,), smooth=None)
    # Lettering on the floor in front of the Starter Plate.
    paint = Shader("floor lettering", (0.72, 0.74, 0.76), 0.42).worn(2.0, 0.08, 0.1).material
    if not lawn:
        text(TITLE, 0.92, (0.0, -8.35 - dy, 0.002), material=paint, font=heavy, spacing=1.04)
    # Stands on three sides.
    seat = seat_mesh()
    colours = [Shader(f"seat {i}", c, 0.36, specular=0.5).material for i, c in enumerate(((0.010, 0.040, 0.16), (0.020, 0.022, 0.028), (0.008, 0.075, 0.26)))]
    stand("north stand", (0.0, 11.2 + dy, 0.0), 0.0, 30.0 + 2 * dx, 9, seat, colours, concrete, aluminium)
    stand("west stand", (-11.6 - dx, 1.0, 0.0), math.pi / 2, 17.0 + 2 * dy, 7, seat, colours, concrete, aluminium)
    stand("east stand", (11.6 + dx, 1.0, 0.0), -math.pi / 2, 17.0 + 2 * dy, 7, seat, colours, concrete, aluminium)
    # Screens along the court.
    led_board("north board", (0.0, 9.1 + dy, 0.50), 15.6 + 2 * dx, 0.86, 0.0, TITLE, heavy)
    led_board("west board", (-9.3 - dx, 1.4, 0.50), 10.4 + 2 * dy, 0.86, math.pi / 2, TITLE, heavy)
    led_board("east board", (9.3 + dx, 1.4, 0.50), 10.4 + 2 * dy, 0.86, -math.pi / 2, TITLE, heavy)
    # Lighting truss, flood lights on it, and the hall's own ceiling lights.
    pieces = []
    tx, ty = 8 + dx, 8 + dy
    for a, b in (((-tx, -ty, 7.8), (tx, -ty, 7.8)), ((-tx, ty, 7.8), (tx, ty, 7.8)), ((-tx, -ty, 7.8), (-tx, ty, 7.8)), ((tx, -ty, 7.8), (tx, ty, 7.8)),
                 ((-tx, 0, 7.8), (tx, 0, 7.8))):
        pieces += truss(a, b)
    joined("truss", pieces, (aluminium,), smooth=60).name = "truss"
    sx, sy = half[0] / 6.0, half[1] / 6.0                    # the same twelve ceiling lights spread over the area, and
    more = sx * sy                                           # as much brighter as the area is larger
    for x in (-6.0, -2.0, 2.0, 6.0):
        for y in (-5.0, 0.0, 5.0):
            area_light(f"ceiling {x:g} {y:g}", (x * sx, y * sy, 9.4), (x * sx, y * sy, 0.0), 2.2, 78 * power * more, (1.0, 0.975, 0.945), 0.9)
    reach = max(sx, sy) ** 2                                 # the four far lights stand further off: as much stronger
    area_light("key west", (-8.6 - dx, -9.6 - dy, 8.2), (-1.0, -1.4, 0.5), 1.1, 1350 * power * reach, (1.0, 0.95, 0.89))
    area_light("key east", (9.2 + dx, -8.6 - dy, 8.4), (1.4, -1.0, 0.5), 1.1, 640 * power * reach, (0.96, 0.975, 1.0))
    area_light("rim west", (-7.4 - dx, 10.4 + dy, 7.6), (-1.0, -1.0, 0.6), 1.1, 520 * power * reach, (0.93, 0.965, 1.0))
    area_light("rim east", (7.8 + dx, 10.2 + dy, 7.6), (1.0, -1.5, 0.6), 1.1, 520 * power * reach, (0.93, 0.965, 1.0))
    area_light("stand wash", (0.0, 9.2 + dy, 8.6), (0.0, 16.0 + dy, 2.0), 10.0 + 2 * dx, 210 * power * (1 + dx / 10.0), (0.62, 0.76, 1.0), 0.5)
    world = bpy.data.worlds.new("hall")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.025, 0.035, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6


# ---- graphics on the floor ----------------------------------------------------------------------------------------------
class FloorGraphics:
    """The point each player named (a ring) and where its robot was in the last two seconds (a ribbon that fades)."""

    def __init__(self, scene):
        self.scene, self.rings, self.ribbons = scene, {}, {}
        for robot in ("chaser", "evader"):
            ring = self.annulus(f"{robot} ring", 0.215, 0.262, glow(f"{robot} ring", GLOW[robot], 2.6, 0.95))
            disc = self.annulus(f"{robot} disc", 0.0, 0.215, glow(f"{robot} disc", GLOW[robot], 1.4, 0.16))
            disc.parent = ring
            self.rings[robot] = ring
            ribbon = link(bpy.data.objects.new(f"{robot} ribbon", bpy.data.meshes.new(f"{robot} ribbon")))
            ribbon.data.materials.append(glow(f"{robot} ribbon", GLOW[robot], 1.7, 0.75, "fade"))
            self.unlit(ribbon)
            self.ribbons[robot] = ribbon

    @staticmethod
    def unlit(obj):
        obj.visible_diffuse = obj.visible_glossy = obj.visible_transmission = obj.visible_shadow = False

    def annulus(self, name, inner, outer, material, segments=72):
        turn = np.linspace(0, 2 * math.pi, segments, endpoint=False)
        v = [(r * math.cos(t), r * math.sin(t), 0.0) for r in (inner, outer) for t in turn]
        obj = mesh_object(name, v, [(j, (j + 1) % segments, segments + (j + 1) % segments, segments + j) for j in range(segments)], (material,))
        self.unlit(obj)
        return obj

    def show(self, k):
        rows, t = self.scene["screen"], self.scene["screen"][k]["t"]
        back = 2 * self.scene["fps"]
        for i, robot in enumerate(("chaser", "evader")):
            named = [n["point"] for n in self.scene["named"] if n["robot"] == robot and n["t"] <= t + 1e-6]
            point = named[-1] if named else None
            self.rings[robot].location = (*point, 0.011) if point else (0.0, 0.0, -5.0)
            path = np.array([rows[j]["at"][i] for j in range(max(0, k - back), k + 1)])
            mesh = self.ribbons[robot].data
            mesh.clear_geometry()
            if len(path) < 3 or np.linalg.norm(path[-1] - path[0]) < 0.05:
                continue
            smooth = np.array([path[max(0, j - 4): j + 5].mean(axis=0) for j in range(len(path))])      # without the sway of each step
            heading = np.gradient(smooth, axis=0)
            heading /= np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1e-6)
            side = np.column_stack([-heading[:, 1], heading[:, 0]]) * 0.028
            v = [(x, y, 0.009) for a, b in zip(smooth - side, smooth + side) for x, y in (a, b)]
            mesh.from_pydata([tuple(map(float, p)) for p in v], [], [(2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2) for j in range(len(smooth) - 1)])
            fade = mesh.attributes.new("fade", "FLOAT", "POINT")
            fade.data.foreach_set("value", np.repeat(np.linspace(0.0, 1.0, len(smooth)), 2))
            mesh.update()


# ---- the camera ---------------------------------------------------------------------------------------------------------
def camera_path(scene, eye=CAMERA_AT, settle=1.1, follow=None, least=12.5, around=False):
    """Aim and focal length for every state: an operator on a platform who keeps both robots in the picture, or only
    the one named by `follow` (0 the chaser, 1 the evader) with a long lens.  `around`: the camera may stand anywhere
    round the robots, so room is left for them on every side, not only east and west.

    Returns rows (azimuth, elevation, focal length in mm for a 36 mm wide sensor)."""
    fps, rows = scene["fps"], []
    sides = ((-0.55, 0.0), (0.55, 0.0), (0.0, -0.55), (0.0, 0.55)) if around else ((-0.55, 0.0), (0.55, 0.0))
    for r in scene["screen"]:
        az, el = [], []
        for x, y in (r["at"] if follow is None else [r["at"][follow]]):
            for dx, dy in sides:
                for z in (0.0, 1.45):
                    d = Vector((x + dx, y + dy, z)) - Vector(eye)
                    az.append(math.atan2(d.x, d.y))
                    el.append(math.atan2(d.z, math.hypot(d.x, d.y)))
        middle = math.atan2(sum(math.sin(a) for a in az), sum(math.cos(a) for a in az))      # the robots may stand either side of south
        az = [middle + (a - middle + math.pi) % (2 * math.pi) - math.pi for a in az]
        wide, tall = max(az) - min(az), max(el) - min(el)
        half = max(0.5 * wide / 0.76, 0.5 * tall * (16 / 9) / 0.58, math.radians(least))      # shares of the picture they may fill
        rows.append((0.5 * (max(az) + min(az)), 0.5 * (max(el) + min(el)) + 0.10 * half, math.log(18.0 / math.tan(min(half, math.radians(33))))))
    rows, spread = np.array(rows), settle * fps
    rows[:, 0] = np.unwrap(rows[:, 0])
    weight = np.exp(-0.5 * (np.arange(-int(3 * spread), int(3 * spread) + 1) / spread) ** 2)
    padded = np.pad(rows, ((len(weight) // 2, len(weight) // 2), (0, 0)), mode="edge")
    smooth = np.column_stack([np.convolve(padded[:, i], weight / weight.sum(), mode="valid") for i in range(3)])
    # Zooming in lags behind zooming out: never closer than what the next second needs.
    need = np.array([rows[max(0, k - fps // 2): k + fps, 2].min() for k in range(len(rows))])
    padded = np.pad(np.minimum(smooth[:, 2], need), len(weight) // 2, mode="edge")
    smooth[:, 2] = np.convolve(padded, weight / weight.sum(), mode="valid")
    return np.column_stack([smooth[:, :2], np.exp(smooth[:, 2])])


def focus_path(scene, eye, settle=0.6, only=None):
    """Focus distance for every state: between the two robots, a little nearer to the closer one; or on one of them."""
    apart = np.array([[math.dist((*xy, 0.8), eye) for xy in r["at"]] for r in scene["screen"]])
    distance = 0.6 * apart.min(axis=1) + 0.4 * apart.max(axis=1) if only is None else apart[:, only]
    spread = settle * scene["fps"]
    weight = np.exp(-0.5 * (np.arange(-int(3 * spread), int(3 * spread) + 1) / spread) ** 2)
    return np.convolve(np.pad(distance, len(weight) // 2, mode="edge"), weight / weight.sum(), mode="valid")


def aim(camera, eye, azimuth, elevation, focal):
    forward = Vector((math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation), math.sin(elevation)))
    camera.matrix_world = Matrix.Translation(eye) @ forward.to_track_quat("-Z", "Y").to_matrix().to_4x4()
    camera.data.lens = focal


# ---- rendering ----------------------------------------------------------------------------------------------------------
def set_up_render(args):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    c, width_height = s.cycles, args.size.split("x")
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = int(width_height[0]), int(width_height[1]), 100
    s.render.fps, s.render.use_persistent_data = args.fps, True
    c.samples, c.use_adaptive_sampling, c.adaptive_threshold, c.adaptive_min_samples = args.samples, True, args.noise, 24
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 8, 4, 4, 4, 24
    c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect, c.use_light_tree, c.blur_glossy = 5.0, True, 0.6
    c.use_denoising, c.denoiser, c.denoising_input_passes, c.denoising_prefilter = True, "OPENIMAGEDENOISE", "RGB_ALBEDO_NORMAL", "ACCURATE"
    s.render.use_motion_blur, s.render.motion_blur_shutter = args.shutter > 0, max(args.shutter, 0.01)
    s.render.film_transparent = False
    s.view_settings.view_transform, s.view_settings.look, s.view_settings.exposure = "AgX", "AgX - Medium High Contrast", args.exposure
    s.render.image_settings.file_format, s.render.image_settings.color_mode, s.render.image_settings.color_depth = "PNG", "RGB", "8"
    s.render.dither_intensity = 1.0
    if args.device == "CPU":
        c.device = "CPU"
        return "CPU"
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for kind in (args.device,) if args.device != "GPU" else ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            preferences.compute_device_type = kind
        except TypeError:
            continue
        preferences.get_devices()
        cards = [d for d in preferences.devices if d.type == kind]
        if cards:
            for d in preferences.devices:
                d.use = d.type == kind
            c.device = "GPU"
            if hasattr(c, "denoising_use_gpu"):
                c.denoising_use_gpu = True
            return f"{kind}: {', '.join(d.name for d in cards)}"
    raise SystemExit("no GPU that Cycles can use; try --device CPU")


def numbers(words, count):
    """'237', '0:471', '0:471:10' or a comma list of them."""
    out = []
    for word in words.split(","):
        parts = [int(p) if p else None for p in word.split(":")]
        out += [parts[0]] if len(parts) == 1 else list(range(*slice(*parts).indices(count)))
    return [k for k in out if 0 <= k < count]


def main():
    parser = argparse.ArgumentParser(prog="venue.py", description=__doc__.split("\n")[0])
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", default="0:")
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--noise", type=float, default=0.012, help="adaptive sampling stops at this noise level")
    parser.add_argument("--shutter", type=float, default=0.28, help="shutter time in frames; 0: no motion blur")
    parser.add_argument("--exposure", type=float, default=0.0)
    parser.add_argument("--fstop", type=float, default=2.8, help="aperture of the broadcast camera; 0: everything sharp")
    parser.add_argument("--power", type=float, default=1.0, help="all lights times this")
    parser.add_argument("--device", default="GPU", help="GPU (any), OPTIX, CUDA, HIP, METAL, ONEAPI or CPU")
    parser.add_argument("--camera", choices=("broadcast", "close-both", "close-chaser", "close-evader", "original"), default="broadcast",
                        help="broadcast: both robots; close-*: both or one of them with a long lens; original: the plain replay's view")
    parser.add_argument("--eye", help="x,y,z of the broadcast camera")
    parser.add_argument("--shots", type=Path, help="a cut from several cameras: a JSON file with \"shots\", each {\"from\", \"to\" (states), \"eye\": [x, y, z]} "
                        "and, if wished, \"settle\" (s), \"least\" (degrees) and \"follow\" (0 the chaser, 1 the evader); states of no shot keep --camera")
    parser.add_argument("--fonts", type=Path, help="folder with Lato-Black.ttf for the lettering in the hall")
    parser.add_argument("--no-graphics", action="store_true", help="without rings and ribbons on the floor")
    parser.add_argument("--no-panels", action="store_true", help="without the clear boundary panels")
    parser.add_argument("--save", type=Path, help="also write the scene as a .blend file")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    scene = json.loads((args.scene / "scene.json").read_text())
    args.fps = scene["fps"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    used = set_up_render(args)
    half = tuple(scene.get("half", (6.0, 6.0)))
    floor = own_floor(scene.get("field", ""))
    build_hall(args.fonts, args.power, half, **({"court": floor} if floor else {}))
    build_arena(scene["arena"], scene.get("field", ""))
    if not args.no_panels:
        build_boundary(scene["arena"])
    build_robots(args.scene, scene)
    graphics = None if args.no_graphics else FloorGraphics(scene)
    camera = link(bpy.data.objects.new("camera", bpy.data.cameras.new("camera")))
    s = bpy.context.scene
    s.camera, camera.data.sensor_width, camera.data.clip_end = camera, 36.0, 200.0
    eye = tuple(float(v) for v in args.eye.split(",")) if args.eye else (CAMERA_AT[0], CAMERA_AT[1] - (half[1] - 6.0), CAMERA_AT[2])
    follow = {"close-chaser": 0, "close-evader": 1}.get(args.camera)
    path = camera_path(scene, eye, follow=follow, least=3.4 if follow is not None or args.camera == "close-both" else 12.5)
    focus = focus_path(scene, eye) if follow is None else focus_path(scene, eye, only=follow)
    if args.camera == "original":
        bpy.data.objects["truss"].visible_camera = False      # from this high view the truss would hang across the court
        d = Vector(ORIGINAL_VIEW["target"]) - Vector(ORIGINAL_VIEW["eye"])
        eye, half = ORIGINAL_VIEW["eye"], math.tan(math.radians(ORIGINAL_VIEW["fovy"]) / 2)
        path = np.tile([math.atan2(d.x, d.y), math.atan2(d.z, math.hypot(d.x, d.y)), 18.0 / (half * s.render.resolution_x / s.render.resolution_y)], (len(path), 1))
    elif args.fstop > 0:
        camera.data.dof.use_dof, camera.data.dof.aperture_fstop, camera.data.dof.aperture_blades = True, args.fstop, 9
    eyes, focus = [tuple(eye)] * len(path), np.array(focus, float)
    if args.shots:
        for shot in json.loads(args.shots.read_text())["shots"]:
            a, b, at = shot["from"], shot["to"], tuple(float(v) for v in shot["eye"])
            only = shot.get("follow")
            path[a:b] = camera_path(scene, at, settle=shot.get("settle", 1.1), follow=only, least=shot.get("least", 3.4), around=True)[a:b]
            focus[a:b] = focus_path(scene, at, only=only)[a:b]
            eyes[a:b] = [at] * len(eyes[a:b])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "camera.json").write_text(json.dumps({"eye": list(eye), "eyes": [list(e) for e in eyes], "sensor": 36.0, "views": np.round(path, 6).tolist()}))   # for overlay.py
    frames = numbers(args.frames, scene["states"])
    print(f"rendering {len(frames)} frames at {args.size} on {used}", flush=True)
    for k in frames:
        target = args.out / f"{k:04d}.png"
        if target.exists():
            continue
        s.frame_set(k)
        if graphics:
            graphics.show(k)
        aim(camera, eyes[k], *path[k])
        camera.data.dof.focus_distance = float(focus[k])
        part = args.out / f".{k:04d}.part.png"
        s.render.filepath = str(part)
        bpy.ops.render.render(write_still=True)
        part.replace(target)
        print(f"frame {k} done", flush=True)
    if args.save:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()))


if __name__ == "__main__":
    main()
