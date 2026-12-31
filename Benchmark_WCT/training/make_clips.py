#!/usr/bin/env python3
"""Rebuild the terrain of SVM's training clips so that it looks and feels like the WCT arena.

    python training/make_clips.py --source DATA/parkour16 --out DATA/wct [--seed 0] [--workers 16]
    python training/make_clips.py --moves DATA/moves --base DATA/wct --out DATA/wct_moves
    python training/make_clips.py --moves DATA/runups --base DATA/wct_moves --out DATA/wct_runups [--low-decks]
    python training/make_clips.py --moves DATA/sprints --base DATA/SET --out DATA/wct_sprints --sprints
    python training/make_clips.py --moves DATA/crossings --base DATA/SET --out DATA/NEW_SET --sprints
    python training/make_clips.py --check DATA/wct/report.json

The released policy was trained on free-standing solid blocks.  Measured with humanoid/diagnose.py (job 2272672):
  - with the rest of the arena in its depth image it climbs the closed platforms in 18 of 48 walks, with the rest
    hidden in 32 of 48: it is not used to clutter;
  - it cannot climb a board that is open underneath (0 of 36), whether it looks open or solid, because it pushes
    itself up against the front of the block.  A front panel is enough.
The arena has both (heights measured with arena/measure/heights.py): closed platforms of about 0.6 to 0.7 m, which
the policy's climbs and vaults suit, and beams and decks on tubes of about 0.35, 0.85 and 1.0 to 1.15 m.

Every clip of SVM holds one motion and ten versions of its terrain, of which training draws the first eight.  The
motion stays; the versions become:

    0      the original
    1      the original among clutter
    2      solid blocks up to 4 cm lower and up to twice as wide, among clutter
    3      open decks
    4      open decks among clutter
    5      the same, up to 4 cm lower
    6      the same, of any thickness from 18 to 100 mm, with or without posts, as narrow along the way as the motion
           allows
    7      the same, lower and wider
    8      the original, untouched: never trained on, the score that compares with the paper
    9      like 4, never trained on: the score on terrain like the arena

An open deck is a 66 mm slab (an 18 mm board on 48 mm tubes) on posts; a hurdle becomes a rail, up to 30 cm lower in
the versions that are lower.  Two sets are made:
  <out>        what the robot climbs onto, higher than 0.45 m, stays closed; what it vaults, jumps or steps onto is open
  <out>_open   everything at least 0.3 m high is open: can the robot learn to climb without a front to push against?

Clutter is posts, rails, frames, beams, decks, blocks and tunnels modelled on the arena; the reference never comes
closer to it than 0.12 m.

Two kinds of clip are also copied to heights of the arena's open parts: climbs of 0.94 m to 1.00 m, dash vaults of
0.76 m to 0.84 m.
The root rises by the difference from just before the robot first reaches over the box until just after it has left
it, so nothing sinks into anything.  For training the copies join the sets; held out they make a set of their own,
<out>_raised and <out>_open_raised, so that the held-out parts of the sets hold the paper's clips.

With --moves, the motions of training/php_moves.py (turns on the spot, stops, stops on platforms) are rebuilt the same
way into a set of their own, next to links to the clips of --base; every tenth motion of a group is held out.  PHP's
matcher did not step back (job 2272698: 0.08 m in a median piece), so those pieces are relabelled "stand".  In the
group `block`, versions 1 to 7 and 9 also get a block in front of the robot wherever it stops, 0.3 to 0.6 m ahead
of the pelvis and never nearer than 6 cm to the reference: facing a wall, the command decides between standing and
turning away.

The run-ups of training/php_runups.py go the same way.  In their groups, `near...`, a platform stands near the lane of the
run-up and has one width, so that where it is seen says where to go; steps of 0.35 m come down to 0.30 m, and climbs are
also copied 1 to 9 cm higher.  With --low-decks the low steps of these groups are also deeper along the way, up to
0.92 m, and stand as boards of 18 to 30 mm on legs, some with bars on the floor, in versions 1, 3 to 7 and 9.

The motions of training/php_crossings.py go the same way, most of them also copied within a band of heights.  In the groups
near58frun* of training/board_expert.py the robot runs over a board: that board is 18 mm thick wherever it is open, and four in five
are drawn 0.66 to 1.15 m wide, as the arena's tables are, wider where the motion needs it.

--check repeats only the sinking check on the report of an earlier run.

Reads the robot from third_party/svm/assets.  MuJoCo 3.16.0 and numpy only.
"""
import argparse
import json
import math
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "humanoid"))
import processes  # noqa: E402

ASSETS = Path(__file__).resolve().parent.parent / "third_party" / "svm" / "assets"
POOL, VERSIONS = 16, 10
BOARD, TUBE, INSET = 0.018, 0.048, 0.05
DECK = BOARD + TUBE
TALL, CLIMBED = 0.30, 0.45                          # least tops of a box that is made open, and that needs a front
# Copies at other heights: new group, metres up, least top of the boxes it concerns.
RAISED = {"high_climb_94": ("high_climb_100", 1.00 - 0.938, 0.85), "low_climb_94": ("low_climb_100", 1.00 - 0.938, 0.85),
          "dash_vault": ("dash_vault_84", 0.84 - 0.76, 0.70),
          "near58w": ("near58wup", (0.01, 0.09), 0.50), "near58r": ("near58rup", (0.01, 0.09), 0.50),
          "near76r": ("near76rup", (0.01, 0.08), 0.70),          # a band of heights, drawn per clip
          "near58f200": ("near58f200up", (0.01, 0.09), 0.50), "near94r": ("near94rup", (0.01, 0.06), 0.85),
          "near58fdeep170": ("near58fdeep170up", (-0.04, 0.09), 0.50), "near58fdeep200": ("near58fdeep200up", (-0.04, 0.09), 0.50),
          "nearvaultd": ("nearvaultdlow", (-0.20, -0.08), 0.65), "nearvaultt": ("nearvaulttband", (-0.06, 0.08), 0.50),
          "nearvaultc": ("nearvaultcup", (0.02, 0.17), 0.40)}
RUN_OVER = "near58frun"                            # groups in which the robot runs over a board
RAMP = 20                                          # frames over which a raised root goes up and down
SINK = 0.01                                        # metres by which a new terrain may let the reference sink deeper
PARKED = np.array([0.0, 0.0, -1000.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.1])
STAND, BACK = 0, 14                                # SVM's command for standing; php_moves.py's for stepping back

_model, _data, _points = None, None, None


# ------------------------------------------------------------------------------------------- geometry
def box(x, y, z, yaw, sx, sy, sz):
    return np.array([x, y, z, math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2), sx, sy, sz])


def yaw_of(b):
    return 2.0 * math.atan2(b[6], b[3])


def top_of(b):
    return b[2] + b[9] / 2


def real(boxes):
    return boxes[boxes[:, 2] > -100.0]


def local(points, b):
    c, s = math.cos(yaw_of(b)), math.sin(yaw_of(b))
    d = points - b[:3]
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)


def clearance(points, radii, b):
    """Least distance between the spheres and a box; negative where they overlap."""
    q = np.abs(local(points, b)) - 0.5 * b[7:10]
    return float((np.linalg.norm(q.clip(min=0.0), axis=1) + q.max(axis=1).clip(max=0.0) - radii).min())


def leaning(swept, radii, boxes, near=0.015):
    """Frames in which the robot touches the side of a tall box, more than 5 cm below its top: support that a board
    does not give."""
    frames = np.zeros(len(swept), dtype=bool)
    for b in boxes:
        if top_of(b) < TALL:
            continue
        where = local(swept.reshape(-1, 3), b)
        q = np.abs(where[:, :2]) - 0.5 * b[7:9]
        gap = np.linalg.norm(q.clip(min=0.0), axis=1) + q.max(axis=1).clip(max=0.0) - np.tile(radii, len(swept))
        low = where[:, 2] + b[2] < top_of(b) - 0.05
        frames |= ((np.abs(gap) < near) & low).reshape(swept.shape[:2]).any(axis=1)
    return int(frames.sum())


def over(points, b, margin=0.0):
    q = np.abs(local(points, b)[:, :2]) - 0.5 * b[7:9]
    return (q <= margin).all(axis=1)


# ------------------------------------------------------------------------------------------- the robot
def start_worker(low_decks=False, sprints=False):
    """Spheres that fill the robot's collision geoms: (body, position in its frame, radius)."""
    global _model, _data, _points, _low_decks, _sprints
    _low_decks, _sprints = low_decks, sprints
    meta = json.loads((ASSETS / "meta.json").read_text())
    _model = mujoco.MjModel.from_binary_path(str(ASSETS / "model.mjb"))
    _data = mujoco.MjData(_model)
    bodies, places, radii = [], [], []
    for g in range(_model.ngeom):
        b = int(_model.geom_bodyid[g])
        if _model.body_rootid[b] != meta["root_body"]:
            continue
        turn = np.empty(9)
        mujoco.mju_quat2Mat(turn, _model.geom_quat[g])
        half = _model.geom_size[g][1] if _model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
        for k in (-1.0, 0.0, 1.0) if half else (0.0,):
            bodies.append(b)
            places.append(_model.geom_pos[g] + k * half * turn.reshape(3, 3)[:, 2])
            radii.append(_model.geom_size[g][0])
    _points = (np.array(bodies), np.array(places), np.array(radii), meta)


def sweep(clip):
    """World positions (frames, spheres, 3) of the robot along a clip's reference."""
    bodies, places, radii, meta = _points
    if [str(n).split("/")[-1] for n in clip["joint_names"]] != [n.split("/")[-1] for n in meta["joint_names"]]:
        raise ValueError("the clip's joints are not the model's")
    out = np.empty((len(clip["joint_pos"]), len(bodies), 3))
    joints = np.array(meta["joint_qpos_adr"])
    for t in range(len(out)):
        _data.qpos[:3], _data.qpos[3:7] = clip["root_pos_w"][t], clip["root_quat_w"][t]
        _data.qpos[joints] = clip["joint_pos"][t]
        mujoco.mj_kinematics(_model, _data)
        turn = _data.xmat[bodies].reshape(-1, 3, 3)
        out[t] = _data.xpos[bodies] + np.einsum("pij,pj->pi", turn, places)
    return out


# ------------------------------------------------------------------------------------------- terrain
def climbed(b, pelvis):
    """Whether the reference stands on a box that is too high to step onto."""
    above = over(pelvis, b) & (pelvis[:, 2] > top_of(b) + 0.55)
    return top_of(b) >= CLIMBED and int(above.sum()) >= 5


def opened(boxes, thickness, posts, slots, keep):
    """Tall boxes as slabs at the same height, on posts as far as `slots` go; those in `keep` (by index) and low ones
    stay.  What is too narrow to touch becomes a rail."""
    out, slabs = [], []
    for i, b in enumerate(boxes):
        if i in keep or top_of(b) < TALL or b[2] - b[9] / 2 > 0.05:
            out.append(b)
            continue
        slab = b.copy()
        if b[8] <= 0.15:
            slab[8], thick = TUBE, TUBE
        else:
            thick = thickness
        slab[2], slab[9] = top_of(b) - thick / 2, thick
        out.append(slab)
        slabs.append(slab)
    for b in slabs if posts else ():
        c, s, rest = math.cos(yaw_of(b)), math.sin(yaw_of(b)), b[2] - b[9] / 2
        ex, ey = max(b[7] / 2 - INSET, 0.0), max(b[8] / 2 - INSET, 0.0)
        corners = [(i * ex, j * ey) for i in (-1, 1) for j in ((-1, 1) if ey > TUBE else (0,))]
        if len(out) + len(corners) > slots:
            break
        out += [box(b[0] + c * x - s * y, b[1] + s * x + c * y, rest / 2, yaw_of(b), TUBE, TUBE, rest)
                for x, y in corners]
    return out


def narrowed(boxes, points, radii, rng, keep):
    """Tall boxes shorter along the way, down to what the reference touches of their tops; not those in `keep`, whose
    fronts the robot pushes against."""
    out = []
    for i, b in enumerate(boxes):
        if i in keep:
            out.append(b)
            continue
        where = local(points, b)
        touch = (np.abs(where[:, 2] - b[9] / 2 - radii) < 0.03) & (np.abs(where[:, :2]) <= 0.5 * b[7:9]).all(axis=1)
        if top_of(b) >= TALL and b[8] > 0.15 and touch.any():
            low = max(float(where[touch, 1].min()) - 0.05, -b[8] / 2)
            high = min(float(where[touch, 1].max()) + 0.05, b[8] / 2)
            share = rng.uniform(0.0, 1.0)
            low, high = share * -b[8] / 2 + (1 - share) * low, share * b[8] / 2 + (1 - share) * high
            if high - low >= 0.15:
                middle, c, s = 0.5 * (low + high), math.cos(yaw_of(b)), math.sin(yaw_of(b))
                b = b.copy()
                b[0], b[1], b[8] = b[0] - s * middle, b[1] + c * middle, high - low
        out.append(b)
    return out


def lowered(boxes, rng):
    """Tall boxes up to 4 cm lower, all by the same; hurdles, which the reference does not touch, up to 30 cm."""
    out, drop, hurdle = [], rng.uniform(0.0, 0.04), rng.uniform(0.0, 0.30)
    for b in boxes:
        b = b.copy()
        if top_of(b) >= 0.55:
            less = hurdle if b[8] <= 0.15 else drop
            b[2], b[9] = b[2] - less / 2, b[9] - less
        out.append(b)
    return out


def widened(boxes, points, radii, rng):
    """Tall boxes up to twice as wide across the way, as far as the reference leaves room."""
    out = []
    for b in boxes:
        if top_of(b) >= TALL:
            before = clearance(points, radii, b)
            for factor in (rng.uniform(1.4, 2.0), rng.uniform(1.1, 1.4)):
                wide = b.copy()
                wide[7] *= factor
                if clearance(points, radii, wide) >= min(before, 0.0) - 0.003:
                    b = wide
                    break
        out.append(b)
    return out


def centred(boxes, points, radii, pelvis, rng):
    """Boxes that the reference crosses, with their middle near its lane and one width: where a platform is seen then says
    where to go.  PHP draws each side on its own, which moves the middle while the motion stays."""
    shift, width, out = rng.uniform(-0.10, 0.10), rng.uniform(0.75, 1.5), []
    for b in boxes:
        inside = over(pelvis, b) if top_of(b) >= 0.28 else np.zeros(1, dtype=bool)
        if inside.any():
            new, c, s = b.copy(), math.cos(yaw_of(b)), math.sin(yaw_of(b))
            move = float(np.median(local(pelvis, b)[inside, 0])) + shift
            new[0], new[1], new[7] = b[0] + c * move, b[1] + s * move, width
            if clearance(points, radii, new) >= min(clearance(points, radii, b), 0.0) - 0.003:
                b = new
        out.append(b)
    return out


def run_over(boxes, points, radii, pelvis, rng):
    """Boards that the reference runs over, with their middle near its lane and mostly narrow, so that a run-up that drifts aside
    misses them; never narrower than what the motion treads on."""
    shift = rng.uniform(-0.08, 0.08)
    width, out = rng.uniform(0.66, 1.15) if rng.random() < 0.8 else rng.uniform(1.15, 1.8), []
    for b in boxes:
        inside = over(pelvis, b) if top_of(b) >= 0.28 else np.zeros(1, dtype=bool)
        if inside.any():
            where = local(points, b)
            touch = (np.abs(where[:, 2] - b[9] / 2 - radii) < 0.045) & (np.abs(where[:, 1]) <= 0.5 * b[8])
            middle = float(np.median(local(pelvis, b)[inside, 0])) + shift
            tread = float((np.abs(where[touch, 0] - middle) + radii[touch]).max()) + 0.02 if touch.any() else 0.0
            new, c, s = b.copy(), math.cos(yaw_of(b)), math.sin(yaw_of(b))
            new[0], new[1], new[7] = b[0] + c * middle, b[1] + s * middle, max(width, 2 * tread)
            if clearance(points, radii, new) >= min(clearance(points, radii, b), 0.0) - 0.003:
                b = new
        out.append(b)
    return out


def deepened(boxes, points, radii, pelvis, rng):
    """Low boxes that the reference steps over, up to 0.92 m along the way (the arena's are 0.78 m and 0.82 m, PHP's
    0.75 m), as far as the motion leaves room on either side."""
    out = []
    for b in boxes:
        if 0.28 <= top_of(b) < 0.45 and over(pelvis, b).any():
            limit = min(clearance(points, radii, b), 0.0) - 0.003
            for _ in range(16):
                more, share = rng.uniform(0.0, 0.92 - b[8]) if b[8] < 0.92 else 0.0, rng.uniform(0.0, 1.0)
                new, c, s, move = b.copy(), math.cos(yaw_of(b)), math.sin(yaw_of(b)), (share - 0.5) * more
                new[0], new[1], new[8] = b[0] - s * move, b[1] + c * move, b[8] + more
                if clearance(points, radii, new) >= limit:
                    b = new
                    break
        out.append(b)
    return out


def footed(boxes, points, radii, slots, rng):
    """Bars on the floor under the ends of low slabs, across or along the way, as the arena's tables have them."""
    out = []
    for b in boxes:
        if not (0.28 <= top_of(b) < 0.45 and b[9] < 0.11 and b[8] > 0.5):
            continue
        along, c, s = rng.random() < 0.5, math.cos(yaw_of(b)), math.sin(yaw_of(b))
        for k in (-1, 1):
            x, y = (k * (b[7] / 2 - TUBE / 2), 0.0) if along else (0.0, k * (b[8] / 2 - TUBE / 2))
            bar = box(b[0] + c * x - s * y, b[1] + s * x + c * y, TUBE / 2, yaw_of(b), *((TUBE, b[8]) if along else (b[7], TUBE)), TUBE)
            if len(boxes) + len(out) < slots and rng.random() < 0.6 and clearance(points, radii, bar) >= -0.003:
                out.append(bar)
    return boxes + out


def thing(rng):
    """A piece of clutter around the origin, its long side along x: a list of (x, y, z, sx, sy, sz)."""
    kind = rng.choice(["post", "rail", "frame", "beam", "deck", "block", "tunnel"],
                      p=[0.26, 0.10, 0.16, 0.12, 0.14, 0.14, 0.08])
    if kind == "post":
        h = rng.uniform(0.5, 1.85)
        return [(0.0, 0.0, h / 2, TUBE, TUBE, h)]
    if kind == "rail":
        return [(0.0, 0.0, rng.uniform(0.45, 1.85), rng.uniform(0.6, 2.5), TUBE, TUBE)]
    if kind in ("frame", "beam"):
        length, h = rng.uniform(0.9, 2.5), rng.uniform(0.45, 1.85) if kind == "frame" else rng.uniform(1.2, 1.85)
        deep, thick = (TUBE, TUBE) if kind == "frame" else (rng.uniform(0.30, 0.40), BOARD)
        ends = [(k * (length / 2 - INSET), 0.0, (h - thick) / 2, TUBE, TUBE, h - thick) for k in (-1, 1)]
        return [(0.0, 0.0, h - thick / 2, length, deep, thick), *ends]
    long, deep = rng.uniform(0.6, 1.9), rng.uniform(0.36, 1.4)
    if kind == "deck":
        h = rng.choice([rng.uniform(0.28, 0.45), rng.uniform(0.75, 1.15)])
        legs = [(i * (long / 2 - INSET), j * (deep / 2 - INSET), (h - BOARD) / 2, TUBE, TUBE, h - BOARD)
                for i in (-1, 1) for j in (-1, 1)]
        return [(0.0, 0.0, h - BOARD / 2, long, deep, BOARD), *legs]
    if kind == "block":
        h = rng.uniform(0.45, 1.05)
        return [(0.0, 0.0, h / 2, long, deep, h)]
    h = rng.uniform(0.85, 1.05)
    sides = [(0.0, j * (deep - BOARD) / 2, (h - BOARD) / 2, long, BOARD, h - BOARD) for j in (-1, 1)]
    return [(0.0, 0.0, h - BOARD / 2, long, deep, BOARD), *sides]


def clutter(points, radii, path, slots, rng, beside=False):
    """Pieces that the reference never comes near, within 2.6 m of its way.

    beside: also keep them off the way in the plan view; scoring counts whatever the reference passes over or under
    as an obstacle to cross."""
    out = []
    for _ in range(60):
        if len(out) >= slots:
            break
        piece = thing(rng)
        if len(out) + len(piece) > slots:
            continue
        t = int(rng.integers(len(path)))
        ahead = path[min(t + 15, len(path) - 1)] - path[max(t - 15, 0)]
        heading = math.atan2(ahead[1], ahead[0]) if np.linalg.norm(ahead) > 0.05 else rng.uniform(-math.pi, math.pi)
        yaw = heading + (rng.integers(4) * math.pi / 2 if rng.random() < 0.7 else rng.uniform(-math.pi, math.pi))
        aside, reach, room = rng.uniform(-math.pi, math.pi), rng.uniform(0.3, 2.6), rng.uniform(0.12, 0.35)
        x0, y0 = path[t] + reach * np.array([math.cos(aside), math.sin(aside)])
        c, s = math.cos(yaw), math.sin(yaw)
        parts = [box(x0 + c * x - s * y, y0 + s * x + c * y, z, yaw, sx, sy, sz) for x, y, z, sx, sy, sz in piece]
        if beside and any(over(np.column_stack([path, np.zeros(len(path))]), b, 0.05).any() for b in parts):
            continue
        if all(clearance(points, radii, b) >= room for b in parts):
            out += parts
    return out


def stops(commands, quats, pelvis, fps):
    """(frame, pelvis x, y, heading) wherever the reference comes to a halt after walking or running."""
    going = (commands >= 1) & (commands <= 10)
    speed = np.r_[0.0, np.linalg.norm(np.diff(pelvis[:, :2], axis=0), axis=1) * fps]
    out = []
    for t in np.flatnonzero(going[:-1] & ~going[1:]) + 1:
        halted = np.flatnonzero(speed[t: t + round(fps)] < 0.15)
        if len(halted):
            s = t + int(halted[0])
            w, x, y, z = quats[s]
            out.append((s, *pelvis[s, :2], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    return out


def blocks(points, radii, halts, rng, slots):
    """A block in front of the robot at each halt, as far as the reference leaves room and the slots go."""
    out = []
    for _, x0, y0, yaw in halts:
        for _ in range(12):
            if len(out) >= slots:
                return out
            gap, depth, width = rng.uniform(0.30, 0.60), rng.uniform(0.4, 1.3), rng.uniform(0.8, 1.8)
            height = rng.choice([rng.uniform(0.55, 0.70), rng.uniform(0.85, 1.15), rng.uniform(1.3, 1.8)])
            reach = gap + depth / 2
            b = box(x0 + reach * math.cos(yaw), y0 + reach * math.sin(yaw), height / 2, yaw, depth, width, height)
            if clearance(points, radii, b) >= 0.06:
                out.append(b)
                break
    return out


def versions(name, boxes, swept, seed, open_climbs, halts=()):
    """The ten terrains of a clip, (POOL, VERSIONS, 10), and what is in them.  halts: where blocks go, see `blocks`."""
    points = swept[::2].reshape(-1, 3)
    radii = np.tile(_points[2], len(swept[::2]))
    pelvis = swept[:, 0]                                            # the first sphere is the pelvis
    runs_over = name.startswith(RUN_OVER)
    out, notes = np.tile(PARKED, (POOL, VERSIONS, 1)), []
    for v in range(VERSIONS):
        rng = np.random.default_rng([seed, zlib.crc32(name.encode()), v])
        here = list(real(boxes[:, v]))
        before, sank = len(here), max([-clearance(points, radii, b) for b in here], default=-1.0)
        if name.startswith("near") and v != 8:
            if runs_over:                                          # every frame: a step on the board may last for one or two
                here = run_over(here, swept.reshape(-1, 3), np.tile(_points[2], len(swept)), pelvis, rng)
            else:
                here = centred(here, points, radii, pelvis, rng)
            if name.startswith("nearstep"):                         # 0.35 m steps down to 0.30 m; the motion stays
                less = rng.uniform(0.0, 0.05)
                for b in here:
                    if 0.30 <= top_of(b) < 0.55:
                        b[2], b[9] = b[2] - less / 2, b[9] - less
                if _low_decks:
                    here = deepened(here, points, radii, pelvis, rng)
        if halts and v not in (0, 8):
            here += blocks(points, radii, halts, rng, POOL - 6 - len(here))
        closed = {i for i, b in enumerate(here) if climbed(b, pelvis)}
        keep = set() if open_climbs else closed
        if v in (2, 5, 7):
            here = lowered(here, rng)
        if v in (2, 7) and not runs_over:
            here = widened(here, points, radii, rng)
        if v in (6, 7):
            here = narrowed(here, points, radii, rng, closed)
        if _low_decks and name.startswith("nearstep") and v in (1, 3, 4, 5, 6, 7, 9):
            here = footed(opened(here, rng.uniform(BOARD, 0.03), True, POOL - 2, keep), points, radii, POOL - 2, rng)
        elif v in (3, 4, 5, 9):
            here = opened(here, BOARD if runs_over else DECK, True, POOL if v == 3 else POOL - 2, keep)
        elif v in (6, 7):
            thickness = BOARD if runs_over else rng.choice([BOARD, rng.uniform(BOARD, 0.10)])
            here = opened(here, thickness, rng.random() < 0.7, POOL - 2, keep)
        added = []
        if v not in (0, 3, 8):
            free = POOL - len(here)
            added = clutter(points, radii, pelvis[:, :2], min(free, int(rng.integers(3, 13))), rng, beside=v == 9)
        everything = here + added
        if len(everything) > POOL:
            raise ValueError(f"{name}: {len(everything)} boxes in version {v}")
        if everything:
            out[: len(everything), v] = np.stack(everything)
        notes.append({"obstacle": len(here), "was": before, "climbed": len(closed), "clutter": len(added),
                      "blocks": len(here) - before if v in (1, 2) else None,
                      "sank": sank, "sinks": max([-clearance(points, radii, b) for b in here], default=-1.0),
                      "clear": min([clearance(points, radii, b) for b in added], default=None)})
    return out.astype(np.float32), notes


def raised(clip, swept, rise_by, least):
    """The clip with its boxes of top `least` or more and, while the robot is over them, its root `rise_by` higher."""
    boxes = clip["terrain_boxes"].astype(np.float64)
    reaching = np.zeros(len(swept), dtype=bool)
    for v in range(boxes.shape[1]):
        for b in real(boxes[:, v]):
            if top_of(b) >= least:
                reaching |= over(swept.reshape(-1, 3), b, 0.03).reshape(swept.shape[:2]).any(axis=1)
    when = np.flatnonzero(reaching)
    if not len(when):
        raise ValueError("the reference never reaches over a tall box")
    t = np.arange(len(swept))
    share = np.clip(np.minimum((t - when[0] + RAMP) / RAMP, (when[-1] + RAMP - t) / RAMP), 0.0, 1.0)
    rise = rise_by * share * share * (3.0 - 2.0 * share)
    clip = dict(clip)
    clip["root_pos_w"] = clip["root_pos_w"].copy()
    clip["root_pos_w"][:, 2] += rise.astype(np.float32)
    clip["root_lin_vel_w"] = clip["root_lin_vel_w"].copy()
    clip["root_lin_vel_w"][:, 2] += (np.gradient(rise) * float(clip["fps"][0])).astype(np.float32)
    tall = (boxes[..., 2] > -100.0) & (boxes[..., 2] + boxes[..., 9] / 2 >= least)
    boxes[..., 2] += np.where(tall, rise_by / 2, 0.0)
    boxes[..., 9] += np.where(tall, rise_by, 0.0)
    clip["terrain_boxes"] = boxes.astype(np.float32)
    swept = swept.copy()
    swept[..., 2] += rise[:, None]
    return clip, swept


# ------------------------------------------------------------------------------------------- the set
def rebuild(job):
    source, targets, seed = job
    try:
        with np.load(source, allow_pickle=False) as file:
            clip = {k: file[k] for k in file.files}
        if clip["terrain_boxes"].ndim != 3 or clip["terrain_boxes"].shape[1:] != (VERSIONS, 10):
            raise ValueError(f"terrain of shape {clip['terrain_boxes'].shape}")
        swept, rows = sweep(clip), []
        group, rest = source.stem.split("__", 1)
        if not _sprints and "vel_cmd" in clip and clip["vel_cmd"].shape[1] > BACK and clip["vel_cmd"][:, BACK].any():
            commands = clip["vel_cmd"].copy()
            commands[:, STAND] += commands[:, BACK]
            commands[:, BACK] = 0.0
            clip["vel_cmd"] = commands
        halts = ()
        if group == "block":
            halts = stops(clip["vel_cmd"].argmax(axis=1), clip["root_quat_w"].astype(np.float64), swept[:, 0],
                          float(clip["fps"][0]))
        for copied, open_climbs, target in targets:
            this, where, name = clip, swept, source.stem
            if copied:
                new, rise_by, least = RAISED[group]
                if isinstance(rise_by, tuple):
                    rise_by = float(np.random.default_rng([seed, zlib.crc32(source.stem.encode()), 77]).uniform(*rise_by))
                this, where = raised(clip, swept, rise_by, least)
                name = f"{new}__{rest}"
            terrain, notes = versions(name, this["terrain_boxes"].astype(np.float64), where, seed, open_climbs, halts)
            original = real(this["terrain_boxes"][:, 8]).astype(np.float32)
            if not np.array_equal(real(terrain[:, 8]), original):
                raise ValueError("version 8 is not the original")
            np.savez(target / f"{name}.npz", **{**this, "terrain_boxes": terrain})
            rows.append({"name": name, "set": f"{target.parent.name}/{target.name}", "frames": len(where),
                         "leans": leaning(where, _points[2], real(this["terrain_boxes"][:, 0].astype(np.float64))),
                         "notes": notes})
        return rows
    except Exception:
        return [{"name": source.stem, "error": traceback.format_exc()}]


def deeper(note):
    """Metres by which a new terrain lets the reference sink deeper than the old one.  Only penetration counts: a box
    that comes nearer without touching does not (job 2272706 compared signed distances and failed on boxes that came
    from 0.42 to 0.16 m away)."""
    return max(note["sinks"], 0.0) - max(note["sank"], 0.0)


def check(report):
    """The sinking check on the report of an earlier run.  Returns 0 when it passes."""
    rows = json.loads(Path(report).read_text())
    worst = max((deeper(n), r["set"], r["name"], v) for r in rows for v, n in enumerate(r["notes"]))
    print(f"{len(rows)} clips; deepest any new terrain lets the reference sink beyond the old one: {1e3 * worst[0]:.0f} mm "
          f"({worst[1]} {worst[2]} version {worst[3]}), limit {1e3 * SINK:.0f}")
    good = worst[0] <= SINK
    print(f"== CLIPS: {'PASS' if good else 'FAIL'} (checked again)")
    return 0 if good else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, help="only check the report.json of an earlier run, which made the sets")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--moves", type=Path, help="motions of php_moves.py, to rebuild next to links to --base")
    parser.add_argument("--base", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--low-decks", action="store_true", help="deeper, thinner low steps in the groups near...")
    parser.add_argument("--sprints", action="store_true", help="command 14 is the fast run of php_sprints.py, not a step back")
    args = parser.parse_args()
    if args.check:
        return check(args.check)
    if args.moves is not None:
        if args.base is None or args.out is None:
            parser.error("--moves needs --base and --out")
        return add_moves(args)
    if args.source is None or args.out is None:
        parser.error("--source and --out, --moves, or --check")
    sets = {open_climbs: args.out.with_name(args.out.name + ("_open" if open_climbs else "")) for open_climbs in (False, True)}
    folders = [f for s in sets.values() for f in (s / "train", s / "test", s.with_name(s.name + "_raised") / "test")]
    for folder in folders:
        if folder.parent.exists():
            print(f"== CLIPS: FAIL ({folder.parent} exists; remove it by hand)")
            return 1
    for folder in folders:
        folder.mkdir(parents=True)
    jobs = []
    for part in ("train", "test"):
        for path in sorted((args.source / part).glob("*.npz")):
            targets = []
            for open_climbs, base in sets.items():
                targets.append((False, open_climbs, base / part))
                if path.stem.split("__")[0] in RAISED:
                    targets.append((True, open_climbs, (base if part == "train" else base.with_name(base.name + "_raised")) / part))
            jobs.append((path, targets, args.seed))
    if not jobs:
        print(f"== CLIPS: FAIL (no clips in {args.source})")
        return 1
    return run(jobs, args)


def add_moves(args):
    """The set --out: links to the clips of --base, and the motions of --moves rebuilt as --base was."""
    if args.out.exists():
        print(f"== CLIPS: FAIL ({args.out} exists; remove it by hand)")
        return 1
    linked = 0
    for part in ("train", "test"):
        folder = args.out / part
        folder.mkdir(parents=True)
        for clip in sorted((args.base / part).glob("*.npz")):
            (folder / clip.name).symlink_to(os.path.relpath(clip.resolve(), folder.resolve()))
            linked += 1
    groups = {}
    for path in sorted(args.moves.glob("*.npz")):
        groups.setdefault(path.stem.split("__")[0], []).append(path)
    jobs = [(path, [(up, False, args.out / ("test" if i % 10 == 4 else "train"))
                    for up in ((False, True) if path.stem.split("__")[0] in RAISED else (False,))], args.seed)
            for paths in groups.values() for i, path in enumerate(paths)]
    print(f"{linked} clips of {args.base} linked; {len(jobs)} motions in groups {', '.join(groups)}")
    if not jobs:
        print(f"== CLIPS: FAIL (no motions in {args.moves})")
        return 1
    return run(jobs, args)


def run(jobs, args):
    """Rebuild the clips of `jobs` on a pool, write the report and check it."""
    began = time.perf_counter()
    with processes.pool(args.workers, start_worker, (args.low_decks, args.sprints)) as pool:
        rows = [row for group in pool.map(rebuild, jobs, chunksize=4) for row in group]
    print(f"{len(jobs)} clips read, {len(rows)} written in {time.perf_counter() - began:.0f} s")
    failed = [r for r in rows if "error" in r]
    for r in failed[:3]:
        print(r["name"], r["error"])
    rows = sorted((r for r in rows if "error" not in r), key=lambda r: (r["set"], r["name"]))
    (args.out / "report.json").write_text(json.dumps(rows))
    tables = {}
    for r in rows:
        tables.setdefault((r["set"], r["name"].split("__")[0]), []).append(r)
    print(f"{'set':<24}{'group':<16}{'clips':>6}{'frames':>8}   boxes of the obstacle + clutter, mean, by version"
          f"{'sinks mm':>28}{'clutter clear mm':>18}{'leans on a side, frames':>25}")
    worst = 0.0
    for (name, group), members in tables.items():
        notes = [r["notes"] for r in members]
        cells = " ".join(f"{np.mean([n[v]['obstacle'] for n in notes]):.1f}+{np.mean([n[v]['clutter'] for n in notes]):.1f}"
                         for v in range(VERSIONS))
        sinks = [max(n[v]["sinks"] for n in notes) for v in (0, 2, 3, 7, 9)]
        worst = max(worst, *(deeper(n[v]) for v in range(VERSIONS) for n in notes))
        clear = min((n[v]["clear"] for n in notes for v in range(VERSIONS) if n[v]["clear"] is not None), default=0.0)
        print(f"{name:<24}{group:<16}{len(members):>6}{sum(r['frames'] for r in members):>8}   {cells}   "
              + "/".join(f"{1e3 * s:.0f}" for s in sinks) + f"{1e3 * clear:>10.0f}"
              + f"{np.mean([r['leans'] for r in members]):>12.1f} in {sum(r['leans'] > 0 for r in members)} clips"
              + f"{np.mean([n[0]['climbed'] for n in notes]):>8.1f} climbed"
              + (f", {np.mean([n[1]['blocks'] for n in notes]):.1f} blocks" if group == "block" else ""))
    print(f"deepest any new terrain lets the reference sink beyond the old one: {1e3 * worst:.0f} mm, limit {1e3 * SINK:.0f}")
    good = not failed and worst <= SINK
    print(f"== CLIPS: {'PASS' if good else 'FAIL'} ({len(rows)} written, {len(failed)} failed)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
