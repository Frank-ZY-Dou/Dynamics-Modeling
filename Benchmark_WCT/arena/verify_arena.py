#!/usr/bin/env python3
"""One-command acceptance for the WCT Quad arena (wct_quad.xml).

    python arena/verify_arena.py --out arena/renders_final

Steps (exit code 0 only if every check passes):
  1. static check (check_arena.py, standard library only);
  2. MuJoCo load of the bare arena, and a cross-check of the stdlib AABBs against the compiled geometry;
  3. two separate simulations, so the evader start can never interfere with the probes:
     A. agents: two placeholder agents (upright capsules on x/y/z slide joints) at spawn_chaser and the
        evader start (spawn_evader or --evader X Y), N steps;
     B. probes: box probes dropped onto every flat tread, sphere probes in the open gaps, and a sphere thrown at
        3 m/s into a table panel, N steps; the target contact is required, and its solref/solimp, the geoms'
        solref and the deepest penetration are printed.
     Every added geom is created without a class and must inherit the arena's root default contact parameters.
  4. renders without OpenGL (matplotlib): top view and three oblique views, each oblique view read back with
     PIL to confirm both placeholders are visible; --gl adds MuJoCo's own camera
     renders if an offscreen GL context exists (failure there is reported, not fatal).
Needs numpy, mujoco and matplotlib.
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_arena as ca  # noqa: E402

AG_R, AG_HALF = 0.2, 0.6          # placeholder capsule: radius, half length of the cylinder part
AG_HALF_TOTAL = AG_R + AG_HALF    # centre height above its support
PROBE_H = 0.08                    # half size of the box probes / radius of the sphere probes
DROP = 0.2                        # drop height above the support
WALL_TOL = 0.01                   # the thrown sphere may press at most 1 cm into the panel

# Box probes dropped onto flat treads: (name, x, y).  Expected rest height = highest tread under it + PROBE_H.
SURFACE_PROBES = (
    ("starter_plate", -0.15, -6.0), ("frontline_L", -1.6, -3.6), ("frontline_C", 0.08, -3.6),
    ("frontline_R", 2.4, -3.6), ("left_tray", -1.6, -0.95), ("lazy_boy", -4.04, -3.08),
    ("sisters_N", -4.56, -0.3), ("sisters_S", -4.5, -1.53), ("tilted_cube", -3.98, 3.95),
    ("mountain_W", -0.86, 4.9), ("mountain_E", 0.975, 4.9), ("mountain_bay_beam", 2.14, 4.015),
    ("loading_bay", 3.76, 3.4), ("left_table", -1.35, 1.48), ("right_table", 1.46, 1.48),
    ("table_connector", 0.065, 1.06), ("sled", 3.4, -0.83), ("sled_west", 2.525, -0.7),
    ("ridge", 4.265, -1.2), ("bench", 5.2, -0.875), ("right_tray", 4.0, -2.73),
)
# Sphere probes that must start free and fall to the floor: open gaps stay open.  (name, x, y, z0)
GAP_PROBES = (
    ("under_left_tray", -1.6, -1.06, 0.4), ("under_frontline_L", -1.97, -3.6, 0.4),
    ("under_frontline_C", 0.08, -3.6, 0.4), ("under_sisters", -4.5, -1.53, 0.4),
    ("between_sisters", -4.56, -0.92, 0.4), ("in_the_mountain", 0.06, 4.9, 0.4), ("under_ladder", 0.06, 3.37, 0.4),
    ("under_bay_beam", 2.14, 4.0, 0.4), ("under_ramp", 2.0, 5.38, 0.4), ("under_table_connector", 0.065, 1.06, 0.3),
    ("under_sled", 3.4, -0.83, 0.15), ("inside_ridge", 4.265, -1.2, 0.4), ("under_bench", 5.1, -0.875, 0.4),
)
# Sphere thrown north at 3 m/s into the Left Table's south panel: (body, x, y, z0, speed, target geom).
WALL_PROBE = ("wall_left_table", -1.35, 0.1, 0.45, 3.0, "ltb_south")


class Report:
    def __init__(self):
        self.rows = []

    def add(self, ok, name, detail=""):
        self.rows.append((bool(ok), name, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)

    @property
    def ok(self):
        return all(r[0] for r in self.rows)


def tread_top(arena, x, y, half):
    tops = [g["aabb"][1][2] for g in arena.treads()
            if g["aabb"][0][0] <= x - half and x + half <= g["aabb"][1][0]
            and g["aabb"][0][1] <= y - half and y + half <= g["aabb"][1][1]]
    return max(tops) if tops else None


def fmt(v):
    return "[" + " ".join(f"{float(x):.4g}" for x in v) + "]"


# ---------------------------------------------------------------- MuJoCo helpers
def geom_aabb(m, d, gid, np, mujoco):
    t, size = m.geom_type[gid], m.geom_size[gid]
    p, R = d.geom_xpos[gid], d.geom_xmat[gid].reshape(3, 3)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        ext = np.abs(R) @ size
    elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        ext = np.abs(R[:, 2]) * size[1] + size[0]
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        ext = np.full(3, size[0])
    else:
        return None
    return p - ext, p + ext


def contact_arrays(d, np):
    """(pairs[n,2], dist[n], solref[n,2], solimp[n,5]) of the active contacts."""
    n = d.ncon
    if n == 0:
        return np.zeros((0, 2), int), np.zeros(0), np.zeros((0, 2)), np.zeros((0, 5))
    c = d.contact
    g = getattr(c, "geom", None)
    pairs = (np.asarray(g).reshape(-1, 2)[:n] if g is not None
             else np.stack([np.asarray(c.geom1)[:n], np.asarray(c.geom2)[:n]], 1))
    return (pairs, np.asarray(c.dist)[:n], np.asarray(c.solref).reshape(-1, 2)[:n],
            np.asarray(c.solimp).reshape(-1, 5)[:n])


class Builder:
    """Adds bodies to an MjSpec of the arena.  Geoms get no class of their own, so they inherit the root default."""

    def __init__(self, xml, mujoco):
        self.mujoco = mujoco
        self.spec = mujoco.MjSpec.from_file(str(xml))

    def body(self, name, pos):
        b = self.spec.worldbody.add_body()
        b.name, b.pos = name, list(pos)
        return b

    def geom(self, b, name, gtype, size, rgba):
        g = b.add_geom()
        g.name, g.type, g.size, g.rgba = name, gtype, list(size) + [0.0] * (3 - len(size)), list(rgba)
        return g

    def free(self, b):
        j = b.add_joint()
        j.type = self.mujoco.mjtJoint.mjJNT_FREE

    def compile(self, timestep):
        m = self.spec.compile()
        if timestep:
            m.opt.timestep = timestep
        return m


def check_inherited_contact(m, n_static_geom, ref_gid, report, label, np):
    """Every added geom must carry the same solref/solimp as the arena's geoms (root default)."""
    ref_ref, ref_imp = m.geom_solref[ref_gid], m.geom_solimp[ref_gid]
    bad = [m.geom(g).name for g in range(n_static_geom, m.ngeom)
           if not (np.allclose(m.geom_solref[g], ref_ref) and np.allclose(m.geom_solimp[g], ref_imp))]
    report.add(not bad, f"{label}: added geoms inherit the root default contact parameters",
               f"arena solref {fmt(ref_ref)} solimp {fmt(ref_imp)}" + (f"; differing: {bad[:5]}" if bad else ""))


def start_free(m, d, n_static_body, report, label, np, mujoco):
    mujoco.mj_forward(m, d)
    pairs = contact_arrays(d, np)[0]
    hits = sorted({m.body(int(m.geom_bodyid[g])).name for p in pairs for g in p
                   if m.geom_bodyid[g] >= n_static_body})
    report.add(not hits, f"{label}: everything starts free of contact", "touching: " + ", ".join(hits) if hits else "")


def run_agents(args, arena, m0, chaser, evader, report, np, mujoco):
    b = Builder(args.xml, mujoco)
    for name, (x, y, z), rgba in (("agent_chaser", chaser, (0.9, 0.1, 0.1, 1)),
                                  ("agent_evader", evader, (0.1, 0.4, 1.0, 1))):
        body = b.body(name, (x, y, z + AG_HALF_TOTAL + 0.005))
        for axis, tag in (((1, 0, 0), "x"), ((0, 1, 0), "y"), ((0, 0, 1), "z")):
            j = body.add_joint()
            j.name, j.type, j.axis = f"{name}_{tag}", mujoco.mjtJoint.mjJNT_SLIDE, list(axis)
        b.geom(body, name + "_geom", mujoco.mjtGeom.mjGEOM_CAPSULE, (AG_R, AG_HALF), rgba)
    m = b.compile(args.timestep)
    d = mujoco.MjData(m)
    check_inherited_contact(m, m0.ngeom, m.geom("ltb_south").id, report, "A agents", np)
    start_free(m, d, m0.nbody, report, "A agents", np, mujoco)
    min_dist = 0.0
    for _ in range(args.steps):
        mujoco.mj_step(m, d)
        if d.ncon:
            min_dist = min(min_dist, float(np.min(contact_arrays(d, np)[1])))
    report.add(bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))), f"A agents: {args.steps} steps finite",
               f"timestep {m.opt.timestep}, min contact distance {min_dist:.4f} m")
    touching = {int(m.geom_bodyid[g]) for p in contact_arrays(d, np)[0] for g in p}
    for name, start in (("agent_chaser", chaser), ("agent_evader", evader)):
        bid = m.body(name).id
        pos = d.xpos[bid]
        dz = float(pos[2] - (start[2] + AG_HALF_TOTAL))
        dxy = math.hypot(pos[0] - start[0], pos[1] - start[1])
        report.add(abs(dz) <= 0.02 and dxy <= 0.05 and bid in touching, f"A {name} stands on its support",
                   f"start ({start[0]:.2f}, {start[1]:.2f}, {start[2]:.3f}), height error {dz:+.4f} m, "
                   f"drift {dxy:.4f} m, in contact {bid in touching}")
    return m, d


def run_probes(args, arena, m0, report, np, mujoco):
    surface = []
    for name, x, y in SURFACE_PROBES:
        top = tread_top(arena, x, y, PROBE_H)
        if top is None:
            report.add(False, f"B probe {name} has a tread under it", f"({x}, {y})")
        else:
            surface.append((name, x, y, top))
    b = Builder(args.xml, mujoco)
    for name, x, y, top in surface:
        body = b.body("probe_" + name, (x, y, top + PROBE_H + DROP))
        b.free(body)
        b.geom(body, "probe_" + name + "_geom", mujoco.mjtGeom.mjGEOM_BOX, (PROBE_H,) * 3, (1, 0.8, 0, 1))
    for name, x, y, z0 in GAP_PROBES:
        body = b.body("gap_" + name, (x, y, z0))
        b.free(body)
        b.geom(body, "gap_" + name + "_geom", mujoco.mjtGeom.mjGEOM_SPHERE, (PROBE_H,), (0, 0.9, 0.9, 1))
    wname, x, y, z0, speed, target = WALL_PROBE
    body = b.body(wname, (x, y, z0))
    b.free(body)
    b.geom(body, wname + "_geom", mujoco.mjtGeom.mjGEOM_SPHERE, (PROBE_H,), (1, 0, 1, 1))
    m = b.compile(args.timestep)
    d = mujoco.MjData(m)
    tgid, wgid, wbid = m.geom(target).id, m.geom(wname + "_geom").id, m.body(wname).id
    check_inherited_contact(m, m0.ngeom, tgid, report, "B probes", np)
    start_free(m, d, m0.nbody, report, "B probes", np, mujoco)
    d.qvel[m.jnt_dofadr[m.body_jntadr[wbid]] + 1] = speed

    wall_max_y, min_dist, hit = -1e9, 0.0, None   # hit: (deepest dist, step, solref, solimp)
    t0 = time.time()
    for step in range(args.steps):
        mujoco.mj_step(m, d)
        wall_max_y = max(wall_max_y, float(d.xpos[wbid][1]))
        if not d.ncon:
            continue
        pairs, dist, sref, simp = contact_arrays(d, np)
        min_dist = min(min_dist, float(dist.min()))
        for i, p in enumerate(pairs):
            if {int(p[0]), int(p[1])} == {tgid, wgid} and (hit is None or dist[i] < hit[0]):
                hit = (float(dist[i]), step, sref[i].copy(), simp[i].copy())
    report.add(bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))), f"B probes: {args.steps} steps finite",
               f"timestep {m.opt.timestep}, {time.time() - t0:.1f} s wall time, min contact distance {min_dist:.4f} m")
    report.add(min_dist >= -0.02, "B no contact deeper than 2 cm", f"min contact distance {min_dist:.4f} m")

    for name, x, y, top in surface:
        z = float(d.xpos[m.body("probe_" + name).id][2])
        report.add(abs(z - (top + PROBE_H)) <= 0.02, f"B tread {name} holds a dropped box",
                   f"rest z {z:.3f}, expected {top + PROBE_H:.3f}")
    for name, x, y, z0 in GAP_PROBES:
        z = float(d.xpos[m.body("gap_" + name).id][2])
        report.add(abs(z - PROBE_H) <= 0.02, f"B gap {name} is open to the floor", f"rest z {z:.3f}")

    print(f"INFO  geom_solref {target} {fmt(m.geom_solref[tgid])}, {wname}_geom {fmt(m.geom_solref[wgid])}; "
          f"geom_solimp {target} {fmt(m.geom_solimp[tgid])}, {wname}_geom {fmt(m.geom_solimp[wgid])}")
    if hit is None:
        report.add(False, f"B thrown sphere touches {target}", "no contact with the target panel was observed")
    else:
        depth, step, sref, simp = hit
        print(f"INFO  {target} contact: deepest at step {step} (t = {step * m.opt.timestep:.3f} s), "
              f"dist {depth:.4f} m, contact solref {fmt(sref)}, solimp {fmt(simp)}")
        report.add(True, f"B thrown sphere touches {target}", f"max penetration {-depth * 1000:.1f} mm")
    face = next(g["aabb"][0][1] for g in arena.geoms if g["name"] == target)
    limit = face - PROBE_H
    report.add(limit - 0.08 <= wall_max_y <= limit + WALL_TOL, f"B thrown sphere stopped by {target}",
               f"max centre y {wall_max_y:.4f}, panel face {face:.3f}, overshoot {(wall_max_y - limit) * 1000:+.1f} mm "
               f"(limit +{WALL_TOL * 1000:.0f} mm)")


# ---------------------------------------------------------------- CPU rendering (no OpenGL)
def geom_faces(m, d, gid, np, mujoco, n=10):
    t, size = m.geom_type[gid], m.geom_size[gid]
    p, R = d.geom_xpos[gid], d.geom_xmat[gid].reshape(3, 3)
    if t in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE):
        s = size if t == mujoco.mjtGeom.mjGEOM_BOX else np.full(3, size[0])
        c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * s
        v = c @ R.T + p
        idx = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
        return [v[list(f)] for f in idx], v
    if t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
        r = size[0]
        h = size[1] + (r if t == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1)
        bot = (ring + [0, 0, -h]) @ R.T + p
        top = (ring + [0, 0, h]) @ R.T + p
        faces = [np.array([bot[i], bot[(i + 1) % n], top[(i + 1) % n], top[i]]) for i in range(n)]
        return faces + [bot, top], np.vstack([bot, top])
    return [], None


def hull2d(pts):
    pts = sorted(set(map(tuple, pts)))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def geom_color(m, gid):
    mat = m.geom_matid[gid]
    return tuple(m.mat_rgba[mat]) if mat >= 0 else tuple(m.geom_rgba[gid])


def shaded(rgba, face, np):
    """Simple Lambert shading so that the matte-black parts still show their form."""
    v = np.asarray(face)
    nrm = np.cross(v[1] - v[0], v[2] - v[0])
    ln = np.linalg.norm(nrm)
    lam = abs(float(nrm @ np.array([0.35, -0.45, 0.82]))) / ln if ln > 1e-12 else 0.5
    k = 0.55 + 0.45 * lam
    return tuple(min(1.0, c * k + 0.16 * lam) for c in rgba[:3]) + (1.0,)


# Fixed label anchors (x, y, short name) for the top view; elements not listed fall back to their AABB centre.
LABELS = {
    "starter_plate": (1.6, -6.25, "starter plate"),
    "frontline_L": (-1.95, -3.6, "frontline L"),
    "frontline_C": (0.08, -3.6, "frontline C"),
    "frontline_R": (2.1, -3.6, "frontline R"),
    "left_tray": (-1.96, -1.06, "left tray"),
    "lazy_boy": (-4.04, -3.08, "lazy boy"),
    "sisters": (-4.56, -0.92, "sisters"),
    "tilted_cube": (-3.98, 3.6, "tilted cube"),
    "tilted_cube_connector": (-2.2, 4.26, "TC connector"),
    "mountain": (0.06, 4.9, "mountain"),
    "loading_bay": (3.76, 3.34, "loading bay"),
    "left_table": (-1.35, 1.6, "left table"),
    "right_table": (1.46, 1.6, "right table"),
    "table_connector": (0.065, 1.0, "table connector"),
    "sled": (3.3, -0.83, "sled"),
    "ridge": (4.27, -1.5, "ridge"),
    "bench": (5.3, -0.4, "bench"),
    "right_tray": (4.0, -2.73, "right tray"),
}
LABEL_MIN_DX, LABEL_MIN_DY = 1.1, 0.45
# Placeholder colours in the oblique views: unshaded and saturated, so they can be counted in the saved PNG.
AGENT_RGBA = {"agent_chaser": (1.0, 0.05, 0.05, 1.0), "agent_evader": (0.05, 0.2, 1.0, 1.0)}
MIN_AGENT_PIXELS = 200


def count_agent_pixels(path):
    """(red, blue) pixel counts of the placeholder colours in a saved PNG."""
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    red = int(np.count_nonzero((r >= 200) & (g <= 60) & (b <= 60)))
    blue = int(np.count_nonzero((b >= 200) & (r <= 60) & (g <= 110)))
    return red, blue


def render_cpu(m, d, arena, chaser, evader, out, np, mujoco, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    show = [g for g in range(m.ngeom)
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and m.geom_group[g] != 2]
    written = []

    # ---- top view, coloured by height
    fig, ax = plt.subplots(figsize=(12, 12.5), dpi=130)
    ax.set_facecolor((0.95, 0.95, 0.96))
    cmap, norm = plt.get_cmap("viridis"), matplotlib.colors.Normalize(0, ca.MAX_HEIGHT)
    items = []
    for g in show:
        _, v = geom_faces(m, d, g, np, mujoco)
        if v is not None:
            items.append((float(v[:, 2].max()), g, v))
    for zmax, g, v in sorted(items, key=lambda it: it[0]):
        name = m.geom(g).name or ""
        color = geom_color(m, g) if name.startswith("agent_") else cmap(norm(zmax))
        ax.add_patch(Polygon(hull2d(v[:, :2].round(5)), closed=True, facecolor=color, edgecolor="k", lw=0.3,
                             alpha=0.6 if name.startswith("agent_") else 1.0, zorder=2))
    ax.add_patch(Rectangle((-6, -6), 12, 12, fill=False, ec="k", lw=1.2, label="12 m area", zorder=3))
    ax.add_patch(Rectangle((-6.05, -6.05), 12.1, 12.1, fill=False, ec="0.4", lw=0.8, ls="--",
                           label="12.1 m envelope", zorder=3))
    placed = []
    for b, (lo, hi) in arena.element_aabbs().items():
        x, y, short = LABELS.get(b, ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, b))
        for pb, px, py in placed:
            if abs(x - px) < LABEL_MIN_DX and abs(y - py) < LABEL_MIN_DY:
                print(f"WARN  top-view labels of {pb} and {b} are close: ({px}, {py}) vs ({x}, {y})")
        placed.append((b, x, y))
        ax.text(x, y, f"{short}\nmax {hi[2]:.2f} m", fontsize=7.5, ha="center", va="center", zorder=5,
                linespacing=1.1, bbox=dict(fc="w", ec="0.6", lw=0.4, alpha=0.85, pad=1.2))
    for (x, y, _), c, lab in ((chaser, "red", "chaser start"), (evader, "blue", "evader start")):
        ax.plot(x, y, marker="*", ms=20, color=c, mec="w", mew=1.2, label=lab, zorder=10, ls="none")
    ax.set_xlim(-7, 7)
    ax.set_ylim(-7.4, 7)
    ax.set_aspect("equal")
    ax.set_xticks(range(-7, 8))
    ax.set_yticks(range(-7, 8))
    ax.grid(True, lw=0.3, alpha=0.5, zorder=0)
    ax.set_xlabel("x east [m]")
    ax.set_ylabel("y north [m]")
    ax.set_title("WCT Quad arena, top view (colour and label = highest point of each part)", fontsize=11)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.55, pad=0.02,
                 label="highest point [m]")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.05), ncol=4, fontsize=8, frameon=False)
    path = out / "top.png"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    written.append(path)

    # ---- oblique views: parts only (no filled floor, no axis cube), area outline as lines
    polys, colors = [], []
    for g in show:
        faces, _ = geom_faces(m, d, g, np, mujoco)
        name = m.geom(g).name or ""
        base = geom_color(m, g)
        for f in faces:
            polys.append(f)
            colors.append(AGENT_RGBA[name[:-5]] if name[:-5] in AGENT_RGBA else shaded(base, f, np))
    views = (("persp_se.png", 28, -45, "from the south-east"), ("persp_sw.png", 28, -135, "from the south-west"),
             ("view_south.png", 12, -90, "from the Starter Plate side"))
    for fname, elev, azim, label in views:
        fig = plt.figure(figsize=(12, 7.5), dpi=130)
        ax = fig.add_axes([0, 0, 1, 0.94], projection="3d")
        sq = np.array([[-6, -6, 0], [6, -6, 0], [6, 6, 0], [-6, 6, 0], [-6, -6, 0]], float)
        ax.plot(sq[:, 0], sq[:, 1], sq[:, 2], color="k", lw=1.0)
        ax.add_collection3d(Poly3DCollection(polys, facecolors=colors, edgecolors=(0, 0, 0, 0.25), linewidths=0.15))
        ax.set_xlim(-7.5, 7.5)
        ax.set_ylim(-7.5, 7.5)
        ax.set_zlim(0, 2.5)
        ax.set_box_aspect((15, 15, 2.5))
        try:
            ax.set_proj_type("persp", focal_length=0.4)
        except TypeError:
            ax.set_proj_type("persp")
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        fig.suptitle(f"WCT Quad arena {label} (true metric aspect; red = chaser, blue = evader placeholder)",
                     fontsize=10, y=0.98)
        path = out / fname
        fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        written.append(path)
        red, blue = count_agent_pixels(path)
        report.add(red >= MIN_AGENT_PIXELS and blue >= MIN_AGENT_PIXELS, f"render {fname} shows both placeholders",
                   f"red {red} px, blue {blue} px, need >= {MIN_AGENT_PIXELS} each")
    return written


def render_gl(m, d, out, mujoco):
    import numpy as np
    from PIL import Image
    written = []
    with mujoco.Renderer(m, height=900, width=1200) as r:
        for cam in ca.CAMERAS:
            r.update_scene(d, camera=cam)
            path = out / f"gl_{cam}.png"
            Image.fromarray(np.asarray(r.render())).save(path)
            written.append(path)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="WCT Quad arena acceptance: static, MuJoCo, renders")
    ap.add_argument("--xml", type=Path, default=ca.DEFAULT_XML)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--timestep", type=float, default=None,
                    help="override the MJCF timestep (0.002); solref 0.005 needs timestep <= 0.0025")
    ap.add_argument("--evader", nargs=2, type=float, metavar=("X", "Y"), help="evader start instead of spawn_evader")
    ap.add_argument("--out", type=Path, default=HERE / "renders_final")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--gl", action="store_true", help="also try MuJoCo OpenGL renders (MUJOCO_GL=egl by default)")
    args = ap.parse_args(argv)
    if args.gl:
        os.environ.setdefault("MUJOCO_GL", "egl")

    report = Report()
    print("== 1. static check")
    ok, arena, _ = ca.run_checks(args.xml, evader=args.evader)
    report.add(ok, "static check")

    print("== 2. MuJoCo load and AABB cross-check")
    import numpy as np
    import mujoco
    m0 = mujoco.MjModel.from_xml_path(str(args.xml))
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    report.add(True, "MuJoCo load", f"mujoco {mujoco.__version__}, {m0.ngeom} geoms, {m0.nbody} bodies, "
               f"timestep {m0.opt.timestep}")
    worst = 0.0
    for g in arena.solid():
        bb = geom_aabb(m0, d0, m0.geom(g["name"]).id, np, mujoco)
        if bb is not None:
            worst = max(worst, float(np.max(np.abs(bb[0] - g["aabb"][0]))),
                        float(np.max(np.abs(bb[1] - g["aabb"][1]))))
    report.add(worst <= 1e-4, "stdlib AABB == compiled MuJoCo AABB", f"max diff {worst:.2e} m")

    chaser = arena.sites["spawn_chaser"]
    evader = arena.sites["spawn_evader"]
    if args.evader:
        ok, z, msg = ca.evader_start_ok(arena, args.evader[0], args.evader[1])
        report.add(ok, "evader start valid", msg)
        evader = (args.evader[0], args.evader[1], z) if ok else None

    ma = da = None
    if evader is not None:
        print("== 3A. placeholder agents")
        ma, da = run_agents(args, arena, m0, chaser, evader, report, np, mujoco)
    print("== 3B. probes")
    run_probes(args, arena, m0, report, np, mujoco)

    if not args.no_render and ma is not None:
        print("== 4. renders ->", args.out)
        args.out.mkdir(parents=True, exist_ok=True)
        try:
            for p in render_cpu(ma, da, arena, chaser, evader, args.out, np, mujoco, report):
                print("wrote", p)
            report.add(True, "CPU renders")
        except Exception as exc:  # report, keep the exit code meaningful
            report.add(False, "CPU renders", repr(exc))
        if args.gl:
            try:
                for p in render_gl(ma, da, args.out, mujoco):
                    print("wrote", p)
            except Exception as exc:
                print(f"SKIP  MuJoCo GL renders unavailable: {exc!r}")

    n_fail = sum(1 for r in report.rows if not r[0])
    print(f"== RESULT: {'PASS' if report.ok else 'FAIL'} ({len(report.rows) - n_fail}/{len(report.rows)} checks passed)")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
