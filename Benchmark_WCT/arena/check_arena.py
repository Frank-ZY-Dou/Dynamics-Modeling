#!/usr/bin/env python3
"""Static checks for the 12 m WCT arena (wct_quad.xml, wct_quad_v4.xml) using only the Python standard library (no
MuJoCo, no numpy).

Reads the MJCF, computes an axis-aligned bounding box (AABB) per geom and per element, and checks:
  - all expected elements, spawn sites and cameras exist; every geom/body/site/camera is named, names unique;
  - every geom type is explicit; bodies are translated only (no body rotation);
  - equipment inside the 12.1 m envelope (the Starter Plate may reach y = -7.05 on the south side only);
  - no geom (tube caps and inclined-board corners included) above 1.85 m, none far below the floor;
  - every box of a board class is 18 mm thick;
  - the chaser stands on the Starter Plate tread; the evader start is valid (inside the area, standing on the
    floor or on a flat horizontal tread that holds the whole footprint, clear of obstacles);
  - in a file with starts for a robot that only walks (sites evader_start_*: version 4), instead: the chaser stands
    on the floor inside the area, clear of obstacles, and so does every evader_start_* site.

Usage:  python check_arena.py [path/to/arena.xml] [--evader X Y]     exit code 0 = pass, 1 = fail.
verify_arena.py imports this module and cross-checks these AABBs against the compiled MuJoCo model.
"""
import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

DEFAULT_XML = Path(__file__).resolve().parent / "wct_quad.xml"

QUAD_HALF = 6.0            # competition area 12 x 12 m [SPEC]
ENVELOPE_HALF = 6.05       # equipment envelope 12.1 m [SPEC]
STARTER_Y_MIN = -7.05      # the Starter Plate sits outside the south line
MAX_HEIGHT = 1.85          # tallest obstacle [SPEC]
BOARD_HALF = 0.009         # 18 mm boards [SPEC]
BOARD_CLASSES = ("board", "panel", "beam", "plate")
TREAD_CLASSES = ("board", "beam", "plate")
TOL_TOP = 1e-3             # numeric rounding only
TOL_FLOOR = 1e-3           # posts start with their cap centre at z = r, so nothing goes below the floor
SUPPORT_TOL = 1e-3
AGENT_RADIUS = 0.25        # placeholder agent footprint (square of side 2 r) and clearance box
AGENT_HEIGHT = 1.7

EXPECTED_BODIES = (
    "starter_plate", "frontline_L", "frontline_C", "frontline_R", "left_tray", "lazy_boy", "sisters",
    "tilted_cube", "tilted_cube_connector", "mountain", "loading_bay", "left_table", "right_table",
    "table_connector", "sled", "ridge", "bench", "right_tray",
)
SPAWNS = ("spawn_chaser", "spawn_evader")
CAMERAS = ("top", "persp", "chaser_view")


# ---------------------------------------------------------------- small linear algebra
def vec(text, n=3):
    vals = [float(v) for v in text.split()]
    if len(vals) != n:
        raise ValueError(f"expected {n} numbers, got {text!r}")
    return vals


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def matvec(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def euler_xyz(deg):
    """MuJoCo default eulerseq 'xyz' (intrinsic): R = Rx(a) @ Ry(b) @ Rz(c)."""
    a, b, c = (math.radians(x) for x in deg)
    rx = [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    ry = [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
    rz = [[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]]
    return matmul(matmul(rx, ry), rz)


def xyaxes_rot(vals):
    """MuJoCo xyaxes: normalise x, make y orthogonal to x (Gram-Schmidt), z = x cross y. Columns = axes."""
    x, y = vals[:3], vals[3:]
    nx = math.sqrt(sum(c * c for c in x))
    x = [c / nx for c in x]
    d = sum(x[i] * y[i] for i in range(3))
    y = [y[i] - d * x[i] for i in range(3)]
    ny = math.sqrt(sum(c * c for c in y))
    y = [c / ny for c in y]
    z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
    return [[x[i], y[i], z[i]] for i in range(3)]


def is_identity(rot, eps=1e-9):
    return all(abs(rot[i][j] - (1.0 if i == j else 0.0)) <= eps for i in range(3) for j in range(3))


def aabb_union(boxes):
    lo = [min(b[0][i] for b in boxes) for i in range(3)]
    hi = [max(b[1][i] for b in boxes) for i in range(3)]
    return lo, hi


def aabb_overlap(a, b, eps=1e-6):
    return all(a[0][i] < b[1][i] - eps and b[0][i] < a[1][i] - eps for i in range(3))


# ---------------------------------------------------------------- MJCF reading
class Arena:
    def __init__(self, xml_path=DEFAULT_XML):
        self.path = Path(xml_path)
        self.root = ET.parse(self.path).getroot()
        self.errors = []
        self.defaults = self._read_defaults()
        self.geoms = []       # dicts: name, body, type, cls, collide, size, aabb, rot, pos
        self.sites = {}
        self.cameras = []
        self.body_names = []
        self._walk(self.root.find("worldbody"), [0.0, 0.0, 0.0], "world")

    def _read_defaults(self):
        root_default = self.root.find("default")
        out = {"__root__": {}}
        if root_default is None:
            return out
        g = root_default.find("geom")
        out["__root__"] = dict(g.attrib) if g is not None else {}
        for d in root_default.findall("default"):
            g = d.find("geom")
            out[d.get("class")] = dict(g.attrib) if g is not None else {}
        return out

    def _attr(self, geom, key, fallback=None):
        if key in geom.attrib:
            return geom.get(key)
        cls = geom.get("class")
        if cls and key in self.defaults.get(cls, {}):
            return self.defaults[cls][key]
        return self.defaults["__root__"].get(key, fallback)

    def _walk(self, elem, offset, body_name):
        for child in elem:
            if child.tag == "body":
                name = child.get("name")
                if any(k in child.attrib for k in ("euler", "quat", "axisangle", "xyaxes", "zaxis")):
                    self.errors.append(f"body {name}: rotation not supported by this checker")
                pos = vec(child.get("pos", "0 0 0"))
                self.body_names.append(name)
                self._walk(child, [offset[i] + pos[i] for i in range(3)], name)
            elif child.tag == "geom":
                self._add_geom(child, offset, body_name)
            elif child.tag == "site":
                pos = vec(child.get("pos", "0 0 0"))
                self.sites[child.get("name")] = [offset[i] + pos[i] for i in range(3)]
            elif child.tag == "camera":
                self.cameras.append(child.get("name"))

    def _add_geom(self, g, offset, body):
        name = g.get("name")
        gtype = g.get("type")
        if gtype is None:
            self.errors.append(f"geom {name}: type must be explicit")
            return
        size = [float(v) for v in g.get("size", "0").split()]
        collide = not (self._attr(g, "contype", "1") == "0" and self._attr(g, "conaffinity", "1") == "0")
        rec = {"name": name, "body": body, "type": gtype, "cls": g.get("class"), "collide": collide,
               "size": size, "aabb": None, "rot": None, "pos": None}
        if gtype == "plane":
            self.geoms.append(rec)
            return
        if "fromto" in g.attrib:
            ft = [float(v) for v in g.get("fromto").split()]
            a = [offset[i] + ft[i] for i in range(3)]
            b = [offset[i] + ft[3 + i] for i in range(3)]
            r = size[0]
            rec["aabb"] = ([min(a[i], b[i]) - r for i in range(3)], [max(a[i], b[i]) + r for i in range(3)])
            rec["fromto"] = (a, b)
            self.geoms.append(rec)
            return
        if any(k in g.attrib for k in ("quat", "axisangle", "zaxis")):
            self.errors.append(f"geom {name}: only euler or xyaxes rotations are supported by this checker")
        if "xyaxes" in g.attrib:
            rot = xyaxes_rot(vec(g.get("xyaxes"), 6))
        else:
            rot = euler_xyz(vec(g.get("euler", "0 0 0")))
        pos = [offset[i] + v for i, v in enumerate(vec(g.get("pos", "0 0 0")))]
        rec["rot"], rec["pos"] = rot, pos
        if gtype == "box":
            ext = [sum(abs(rot[i][j]) * size[j] for j in range(3)) for i in range(3)]
        elif gtype == "sphere":
            ext = [size[0]] * 3
        elif gtype in ("capsule", "cylinder"):
            ext = [abs(rot[i][2]) * size[1] + size[0] for i in range(3)]
        else:
            self.errors.append(f"geom {name}: unsupported type {gtype}")
            return
        rec["aabb"] = ([pos[i] - ext[i] for i in range(3)], [pos[i] + ext[i] for i in range(3)])
        self.geoms.append(rec)

    # ------------------------------------------------------------ queries
    def solid(self):
        return [g for g in self.geoms if g["collide"] and g["aabb"] is not None]

    def treads(self):
        """Flat, horizontal, unrotated boards that a placeholder may stand on."""
        return [g for g in self.solid()
                if g["type"] == "box" and g["cls"] in TREAD_CLASSES and g["rot"] is not None
                and is_identity(g["rot"]) and abs(g["size"][2] - BOARD_HALF) < 1e-9]

    def element_aabbs(self):
        out = {}
        for b in self.body_names:
            boxes = [g["aabb"] for g in self.solid() if g["body"] == b]
            if boxes:
                out[b] = aabb_union(boxes)
        return out

    def support_at(self, x, y, z, radius=AGENT_RADIUS):
        """'floor', or the name of a tread whose top is at z and holds the whole square footprint; else None."""
        if abs(z) <= SUPPORT_TOL:
            return "floor"
        for g in self.treads():
            lo, hi = g["aabb"]
            if (abs(hi[2] - z) <= SUPPORT_TOL and lo[0] <= x - radius and x + radius <= hi[0]
                    and lo[1] <= y - radius and y + radius <= hi[1]):
                return g["name"]
        return None

    def clearance_hits(self, x, y, z, radius=AGENT_RADIUS, height=AGENT_HEIGHT):
        box = ([x - radius, y - radius, z + 0.02], [x + radius, y + radius, z + height])
        return [g["name"] for g in self.solid() if aabb_overlap(box, g["aabb"])]


def evader_start_ok(arena, x, y, z=None):
    """The evader chooses its own start (rulebook 1.3.1).  Returns (ok, z, message).
    Candidates are the floor and the tops of flat treads holding the whole footprint; with z=None the
    highest clear candidate is chosen."""
    vals = [x, y] + ([] if z is None else [z])
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        return False, z, f"non-finite or non-numeric start {vals}"
    r = AGENT_RADIUS
    if abs(x) > QUAD_HALF - r or abs(y) > QUAD_HALF - r:
        return False, z, f"({x:.2f}, {y:.2f}) is not inside the 12 x 12 m area"
    if z is not None:
        candidates = [z]
    else:
        tops = {g["aabb"][1][2] for g in arena.treads()
                if g["aabb"][0][0] <= x - r and x + r <= g["aabb"][1][0]
                and g["aabb"][0][1] <= y - r and y + r <= g["aabb"][1][1]}
        candidates = sorted(tops | {0.0})
    msg = "no supported, obstacle-free height"
    for zc in reversed(candidates):
        support = arena.support_at(x, y, zc)
        hits = arena.clearance_hits(x, y, zc)
        if support and not hits:
            return True, zc, f"on {support} at z={zc:.3f}"
        msg = f"z={zc:.3f}: support={support}, blocked by {hits}"
    return False, z, msg


# ---------------------------------------------------------------- checks
def run_checks(xml_path=DEFAULT_XML, evader=None, verbose=True):
    """Returns (ok, arena, lines).  evader: optional (x, y) to validate instead of spawn_evader."""
    arena = Arena(xml_path)
    errors = list(arena.errors)
    warnings = []
    lines = []

    names = [g["name"] for g in arena.geoms] + arena.body_names + list(arena.sites) + arena.cameras
    unnamed = sum(1 for n in names if not n)
    dup = sorted({n for n in names if n and names.count(n) > 1})
    if unnamed:
        errors.append(f"{unnamed} unnamed geoms/bodies/sites/cameras")
    if dup:
        errors.append(f"duplicate names: {dup}")
    for b in EXPECTED_BODIES:
        if b not in arena.body_names:
            errors.append(f"missing element body {b}")
    for s in SPAWNS:
        if s not in arena.sites:
            errors.append(f"missing site {s}")
    for c in CAMERAS:
        if c not in arena.cameras:
            errors.append(f"missing camera {c}")

    for g in arena.solid():
        if g["cls"] in BOARD_CLASSES and g["type"] == "box" and abs(min(g["size"]) - BOARD_HALF) > 1e-9:
            errors.append(f"board {g['name']} is not 18 mm thick (half sizes {g['size']})")
        lo, hi = g["aabb"]
        if hi[2] > MAX_HEIGHT + TOL_TOP:
            errors.append(f"geom {g['name']} top {hi[2]:.4f} m exceeds {MAX_HEIGHT} m")
        if lo[2] < -TOL_FLOOR:
            errors.append(f"geom {g['name']} reaches {lo[2]:.4f} m below the floor")

    elems = arena.element_aabbs()
    lines.append(f"{'element':<22} {'x range [m]':>16} {'y range [m]':>16} {'top [m]':>8}")
    for b, (lo, hi) in elems.items():
        lines.append(f"{b:<22} {lo[0]:7.2f} .. {hi[0]:5.2f}  {lo[1]:7.2f} .. {hi[1]:5.2f}  {hi[2]:7.3f}")
        y_min = STARTER_Y_MIN if b == "starter_plate" else -ENVELOPE_HALF
        if (lo[0] < -ENVELOPE_HALF - 1e-9 or hi[0] > ENVELOPE_HALF + 1e-9
                or lo[1] < y_min - 1e-9 or hi[1] > ENVELOPE_HALF + 1e-9):
            errors.append(f"{b} extends beyond its allowed footprint")

    names_e = list(elems)
    for i, a in enumerate(names_e):
        for b in names_e[i + 1:]:
            if aabb_overlap(elems[a], elems[b]):
                warnings.append(f"bounding boxes of {a} and {b} overlap (expected where parts are joined)")

    walker = sorted(s for s in arena.sites if s.startswith("evader_start"))      # starts for a robot that only walks
    if "spawn_chaser" in arena.sites:
        x, y, z = arena.sites["spawn_chaser"]
        support = arena.support_at(x, y, z)
        hits = arena.clearance_hits(x, y, z)
        if walker:
            ok, _, msg = evader_start_ok(arena, x, y, z)
            if not ok or z != 0.0:
                errors.append(f"spawn_chaser is not a free place on the floor inside the area ({msg})")
        else:
            if support is None or not support.startswith("sp_"):
                errors.append(f"spawn_chaser is not on the Starter Plate tread (support={support})")
            if y > -QUAD_HALF:
                errors.append("spawn_chaser must be south of the competition area (rulebook 1.2.4)")
        if hits:
            errors.append(f"spawn_chaser blocked by {hits}")
        lines.append(f"spawn_chaser ({x:.2f}, {y:.2f}, {z:.3f}) on {support}")
    for name in walker:
        x, y, z = arena.sites[name]
        ok, _, msg = evader_start_ok(arena, x, y, z)
        lines.append(f"{name} ({x:.2f}, {y:.2f}, {z:.3f}): {msg}")
        if not ok or z != 0.0:
            errors.append(f"{name} invalid: {msg}")
    label = ""
    if evader is not None:
        ok, _, msg = evader_start_ok(arena, evader[0], evader[1])
        label = f"evader start ({evader[0]}, {evader[1]})"
    elif "spawn_evader" in arena.sites:
        x, y, z = arena.sites["spawn_evader"]
        ok, _, msg = evader_start_ok(arena, x, y, z)
        label = f"spawn_evader ({x:.2f}, {y:.2f}, {z:.3f})"
    if label:
        lines.append(f"{label}: {msg}")
        if not ok:
            errors.append(f"{label} invalid: {msg}")

    lines.append(f"{len(arena.geoms)} geoms, {len(arena.solid())} collidable, {len(arena.treads())} treads, "
                 f"{len(elems)} elements")
    lines += ["WARN  " + w for w in warnings]
    lines += ["FAIL  " + e for e in errors]
    ok_all = not errors
    lines.append("STATIC CHECK: " + ("PASS" if ok_all else "FAIL"))
    if verbose:
        print("\n".join(lines))
    return ok_all, arena, lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("xml", nargs="?", default=str(DEFAULT_XML))
    ap.add_argument("--evader", nargs=2, type=float, metavar=("X", "Y"),
                    help="validate this evader start instead of the spawn_evader site")
    args = ap.parse_args(argv)
    ok, _, _ = run_checks(args.xml, evader=args.evader)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
