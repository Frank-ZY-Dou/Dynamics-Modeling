#!/usr/bin/env python3
"""A clip set with walls: the set `wct_moves`, its floor motions inside rooms with 2 m walls.

    python training/make_walls.py --base DATA/wct_moves --out DATA/wct_walls [--seed 0] [--workers 16]

Why: the arena has walls round it, and no policy so far has seen one.  With walls 0.3 m and 1.0 m beyond the line
the released policy fell in 51 and 45 of 64 chases, against 4 without walls, 13 of the 45 without touching anything
(jobs 2273466, 2273470).  Its training terrain has blocks up to 1.8 m (make_clips.py) but nothing long and tall beside
the way of a robot that is only told to walk, run, turn or stop.

What changes: the clips of the groups that stay on the floor (locomotion, go, spot, block).  In versions 2, 4, 5, 6, 7
(trained on) and 9 (held out) one to four walls of a room are added: 2 m high, 0.1 m thick, along and across the
direction of travel at a random moment, each beyond everything the reference reaches in that direction, with a gap to
the nearest part of the robot, arms included, of 4 to 35 cm (three in five) or 35 to 120 cm.  Versions 0, 1 and 3 keep
no walls, so the policy also goes on seeing open floor; 8 is the original.  A terrain holds at most 16 boxes: where the
walls need room, the last pieces of clutter go.  All other clips are links to the base set.

Reads the robot from third_party/svm/assets.  MuJoCo and numpy only; the geometry comes from make_clips.py.
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_clips as mc  # noqa: E402

GROUPS = ("locomotion", "go", "spot", "block")
WALLED = (2, 4, 5, 6, 7, 9)
HEIGHT, THICK = 2.0, 0.10


def travel(path, quats, t):
    """Direction of travel at frame t, or where the robot faces when it stands."""
    step = path[min(t + 15, len(path) - 1)] - path[max(t - 15, 0)]
    if np.linalg.norm(step) > 0.10:
        return math.atan2(step[1], step[0])
    w, x, y, z = quats[t]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def room(points, radii, path, quats, rng):
    """One to four walls round everything the reference reaches."""
    heading = travel(path, quats, int(rng.integers(len(path))))
    out = []
    for side in rng.permutation(4)[: int(rng.integers(1, 5))]:
        yaw = heading + side * math.pi / 2
        out_of, along = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        reach = points[:, :2] @ out_of + radii
        nearest = int(reach.argmax())
        gap = rng.uniform(0.04, 0.35) if rng.random() < 0.6 else rng.uniform(0.35, 1.20)
        way = path @ along
        if rng.random() < 0.5:                                   # a wall along the whole way
            length = min(float(np.ptp(way)) + rng.uniform(1.0, 3.0), 12.0)
            middle = 0.5 * float(way.min() + way.max())
            middle += np.clip(float(points[nearest, :2] @ along) - middle, -0.4 * length, 0.4 * length) * 0.5
        else:                                                    # a piece of wall where the robot comes nearest
            length = rng.uniform(2.5, 6.0)
            middle = float(points[nearest, :2] @ along) + rng.uniform(-0.3, 0.3) * length
        centre = out_of * (float(reach.max()) + gap + THICK / 2) + along * middle
        out.append(mc.box(centre[0], centre[1], HEIGHT / 2, yaw, THICK, length, HEIGHT))
    return out


def rebuild(job):
    source, target, seed = job
    try:
        with np.load(source, allow_pickle=False) as file:
            clip = {k: file[k] for k in file.files}
        swept = mc.sweep(clip)
        points, radii = swept.reshape(-1, 3), np.tile(mc._points[2], len(swept))
        path, quats = swept[:, 0, :2], clip["root_quat_w"].astype(np.float64)
        terrain, notes = clip["terrain_boxes"].astype(np.float64), []
        for v in WALLED:
            rng = np.random.default_rng([seed, zlib.crc32(source.stem.encode()), 77, v])
            walls = room(points, radii, path, quats, rng)
            here = list(mc.real(terrain[:, v]))[: mc.POOL - len(walls)]
            clear = [mc.clearance(points, radii, b) for b in walls]
            terrain[:, v] = mc.PARKED
            terrain[: len(here) + len(walls), v] = np.stack(here + walls)
            # Share of the frames in which some part of the robot is within half a metre of a wall.
            near = np.zeros(len(swept), dtype=bool)
            for b in walls:
                q = np.abs(mc.local(points, b)) - 0.5 * b[7:10]
                far = np.linalg.norm(q.clip(min=0.0), axis=1) - radii
                near |= (far.reshape(swept.shape[:2]) < 0.5).any(axis=1)
            notes.append({"version": v, "walls": len(walls), "boxes": len(here) + len(walls), "clear": min(clear),
                          "near": float(near.mean())})
        if not np.array_equal(terrain[:, 8].astype(np.float32), clip["terrain_boxes"][:, 8].astype(np.float32)):
            raise ValueError("version 8 has changed")
        np.savez(target / source.name, **{**clip, "terrain_boxes": terrain.astype(np.float32)})
        return {"name": source.stem, "set": f"{target.parent.name}/{target.name}", "frames": len(swept), "notes": notes}
    except Exception:
        return {"name": source.stem, "error": traceback.format_exc()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        print(f"== WALLS: FAIL ({args.out} exists; remove it by hand)")
        return 1
    jobs, linked = [], 0
    for part in ("train", "test"):
        folder = args.out / part
        folder.mkdir(parents=True)
        for clip in sorted((args.base / part).glob("*.npz")):
            if clip.stem.split("__")[0] in GROUPS:
                jobs.append((clip, folder, args.seed))
            else:
                (folder / clip.name).symlink_to(os.path.relpath(clip.resolve(), folder.resolve()))
                linked += 1
    began = time.perf_counter()
    with multiprocessing.get_context("spawn").Pool(args.workers, mc.start_worker) as pool:
        rows = list(pool.imap_unordered(rebuild, jobs, chunksize=4))
    failed = [r for r in rows if "error" in r]
    for r in failed[:3]:
        print(r["name"], r["error"])
    rows = sorted((r for r in rows if "error" not in r), key=lambda r: (r["set"], r["name"]))
    print(f"{linked} clips linked, {len(rows)} written with walls in {time.perf_counter() - began:.0f} s, {len(failed)} failed")
    tables = {}
    for r in rows:
        tables.setdefault((r["set"], r["name"].split("__")[0]), []).append(r)
    print(f"{'set':<20}{'group':<14}{'clips':>6}{'frames':>9}{'walls':>7}{'boxes, most':>13}{'least gap mm':>14}"
          f"{'frames within 0.5 m of a wall':>32}")
    least = math.inf
    for (name, group), members in tables.items():
        notes = [n for r in members for n in r["notes"]]
        gap = min(n["clear"] for n in notes)
        least = min(least, gap)
        print(f"{name:<20}{group:<14}{len(members):>6}{sum(r['frames'] for r in members):>9}"
              f"{np.mean([n['walls'] for n in notes]):>7.1f}{max(n['boxes'] for n in notes):>13}{1e3 * gap:>14.0f}"
              f"{100 * np.mean([n['near'] for n in notes]):>30.0f} %")
    (args.out / "report.json").write_text(json.dumps(rows))
    good = not failed and bool(rows) and least > 0.03
    print(f"== WALLS: {'PASS' if good else 'FAIL'} (no wall nearer than {1e3 * least:.0f} mm to the reference, limit 30)")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
