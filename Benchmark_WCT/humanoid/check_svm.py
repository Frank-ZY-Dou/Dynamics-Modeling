#!/usr/bin/env python3
"""Accept the SVM policy in our own runner, then measure what it can do in our arenas.

    python humanoid/check_svm.py --out DIR [--workers 16] [--parts parity,rebuild,clips,boards,flat,mounts]

Accepted or not (limits fixed before the first run):
  parity    our observation, depth image, network and physics on the authors' five recorded states:
            observation and depth within 1e-3, action within 1e-2, positions after one control step within 1e-3
  rebuild   the robot written back from the compiled scene, put into a scene of ours: derived inertias within 1e-6
            (relative), positions after one control step within 1e-3 of the authors', and the depth image there
            within 1e-3 of the authors' on all but 0.1 % of the pixels (one on an outline may fall on either side)
  clips     the 83 held-out single-obstacle clips on CPU MuJoCo.  The paper reports 80.3 of 83 (three repeats, with
            camera noise; we run without, as the authors' web demo does).  Pass: at least 75 of 83 per repeat, for the
            authors' scene and for the rebuilt robot

Measured, with no limit:
  boards    the 94 cm climb with its boxes as solid blocks, panelled boxes, boards with a front panel, boards on
            posts and bare 18 mm boards, at several heights
  flat      speed, turning and stopping on the empty field
  mounts    every platform of the arena that has a straight run-up, walking and running
"""
import argparse
import itertools
import json
import math
import multiprocessing
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

import svm
import terrain

HERE = Path(__file__).resolve().parent
ARENAS = HERE.parent / "arena"
FLAT, WCT = ARENAS / "flat_12.xml", ARENAS / "wct_quad.xml"
BOARD, POST = 0.018, 0.048
SHAPES = ("solid", "panelled", "front", "posts", "board")
HEIGHTS = (0.76, 0.85, 0.90, 0.938, 0.97, 1.00, 1.05)
STANDING = 0.75                    # least uprightness that counts as standing

_release, _cache = None, {}


def start_worker(assets, policy=None):
    global _release
    _release = svm.Release(assets, policy)


def cached(key, make):
    if key not in _cache:
        _cache[key] = make()
    return _cache[key]


def world_in(arena, robots, surface, timestep=None):
    """A world of this process, built once per arena and reused."""
    world, _ = cached((str(arena), robots, surface, timestep),
                      lambda: svm.build(_release, arena, robots, surface, timestep))
    world.clear()
    return world


# ------------------------------------------------------------------------------------------- accepted or not
def check_parity():
    cases = json.loads((_release.dir / "parity.json").read_text())["cases"]
    scene, by_geoms = svm.OfficialScene(_release), svm.OfficialScene(_release, closed_form=False)
    worst = dict.fromkeys(("observation", "depth", "depth_by_geoms", "action", "physics"), 0.0)
    off = 0

    def note(key, got, want):
        worst[key] = max(worst[key], float(np.max(np.abs(np.asarray(got, float) - np.asarray(want, float)))))

    for case in cases:
        boxes = np.array(case["boxes"], float)
        for s in (scene, by_geoms):
            s.set_state(case["qpos"], case["qvel"], boxes)
        pilot = scene.pilots["g1"]
        sensed = 6 + 2 * len(pilot.default)                      # all but the last action, which the state lacks
        note("observation", pilot.observe(scene.data)[:sensed], case["obs"][:sensed])
        note("depth", pilot.look(scene.data), case["depth"])
        gap = np.abs(by_geoms.pilots["g1"].look(by_geoms.data) - np.array(case["depth"]))
        off += int((gap > 1e-3).sum())
        worst["depth_by_geoms"] = max(worst["depth_by_geoms"], float(gap.max()))
        note("action", pilot.policy(np.array(case["history"]), np.array(case["depth_seen"]), case["command"]),
             case["action"])
        scene.data.ctrl[pilot.at.actuator] = pilot.targets(np.array(case["action"]))
        for _ in range(scene.substeps):
            mujoco.mj_step(scene.model, scene.data)
        note("physics", scene.data.qpos, case["next_qpos"])
    limits = {"observation": 1e-3, "depth": 1e-3, "depth_by_geoms": 1e-3, "action": 1e-2, "physics": 1e-3}
    for key, value in worst.items():
        print(f"  {key:<16} largest difference {value:.2e}   limit {limits[key]:.0e}")
    print(f"  depth read from the model's geoms: {off} of {len(cases) * 5046} pixels differ by more than 1e-3")
    return all(worst[k] <= limits[k] for k in worst), worst


def check_rebuild():
    cases = json.loads((_release.dir / "parity.json").read_text())["cases"]
    joints = np.array(_release.meta["joint_qpos_adr"])
    dofs = np.array(_release.meta["joint_dof_adr"])
    worst, derived, restored, off, pixels = 0.0, {}, {}, 0, 0
    for case in cases:
        world, report = svm.build(_release, svm.boxes_spec(np.array(case["boxes"], float)), ["g1"])
        restored.update(report["restored"]["g1"])
        for key, value in report["derived"]["g1"].items():
            derived[key] = max(derived.get(key, 0.0), value)
        pilot, data = world.pilots["g1"], world.data
        at, qpos, qvel = pilot.at, np.array(case["qpos"]), np.array(case["qvel"])
        data.qpos[at.root_qpos: at.root_qpos + 7], data.qpos[at.qpos] = qpos[:7], qpos[joints]
        data.qvel[at.root_dof: at.root_dof + 6], data.qvel[at.dof] = qvel[:6], qvel[dofs]
        world.settle()
        gap = np.abs(pilot.look(data) - np.array(case["depth"]))
        off, pixels = off + int((gap > 1e-3).sum()), pixels + len(gap)
        data.ctrl[at.actuator] = pilot.targets(np.array(case["action"]))
        for _ in range(world.substeps):
            mujoco.mj_step(world.model, data)
        want = np.array(case["next_qpos"])
        worst = max(worst, float(np.max(np.abs(data.qpos[at.qpos] - want[joints]))),
                    float(np.max(np.abs(data.qpos[at.root_qpos: at.root_qpos + 7] - want[:7]))))
    template = _release.template
    print(f"  robot: {len(template.bodies)} bodies, {len(template.joints)} joints, {len(template.geoms)} geoms, "
          f"{template.model.nu} actuators, {sum(template.model.body_mass[template.bodies]):.2f} kg")
    print("  parameters the compiler changed and we restored: "
          + (", ".join(f"{k} {v:.1e}" for k, v in restored.items()) or "none"))
    for key, value in derived.items():
        print(f"  {key:<18} largest relative difference {value:.2e}   limit 1e-06")
    print(f"  positions after one control step: {worst:.2e}   limit 1e-03")
    print(f"  depth image: {off} of {pixels} pixels differ by more than 1e-03   limit {pixels // 1000}")
    good = worst <= 1e-3 and off <= pixels // 1000 and all(v <= 1e-6 for v in derived.values())
    return good, {"physics": worst, "derived": derived, "restored": restored, "depth_pixels_off": off}


# ------------------------------------------------------------------------------------------- jobs of the workers
class Crossings:
    """The authors' rule: over an obstacle's boxes, over them no longer, and 0.5 m past where the clip left them."""

    def __init__(self, course):
        self.course = course
        self.entered = [False] * len(course.obstacles)
        self.crossed = [False] * len(course.obstacles)

    def update(self, x, y):
        for i, obstacle in enumerate(self.course.obstacles):
            over = any(over_box(x, y, self.course.boxes[k]) for k in obstacle["boxes"])
            past = ((x - obstacle["exit"][0]) * obstacle["heading"][0]
                    + (y - obstacle["exit"][1]) * obstacle["heading"][1]) >= 0.5
            self.entered[i] |= over
            self.crossed[i] |= self.entered[i] and not over and past


def over_box(x, y, box):
    cos, sin = box[3] ** 2 - box[6] ** 2, 2 * box[3] * box[6]
    dx, dy = x - box[0], y - box[1]
    return abs(cos * dx + sin * dy) <= box[7] / 2 and abs(-sin * dx + cos * dy) <= box[8] / 2


def reshape_boxes(boxes, heading, shape, height, thickness=BOARD):
    """The boxes of a climb with their top at `height`, built in one of SHAPES."""
    out = []
    for box in boxes:
        cos, sin = box[3] ** 2 - box[6] ** 2, 2 * box[3] * box[6]
        sx, sy, rest = box[7], box[8], height - thickness

        def part(dx, dy, z, size):
            out.append([box[0] + cos * dx - sin * dy, box[1] + sin * dx + cos * dy, z, *box[3:7], *size])

        def panel(ex, ey):
            part(ex * (sx - BOARD) / 2, ey * (sy - BOARD) / 2, rest / 2,
                 (BOARD, sy, rest) if ex else (sx, BOARD, rest))

        if shape == "solid":
            part(0.0, 0.0, height / 2, (sx, sy, height))
            continue
        part(0.0, 0.0, height - thickness / 2, (sx, sy, thickness))
        sides = ((1, 0), (-1, 0), (0, 1), (0, -1))
        if shape == "panelled":
            for side in sides:
                panel(*side)
        elif shape == "front":
            panel(*min(sides, key=lambda s: (cos * s[0] - sin * s[1]) * heading[0]
                       + (sin * s[0] + cos * s[1]) * heading[1]))
        elif shape == "posts":
            for i, j in itertools.product((-1, 1), (-1, 1)):
                part(i * (sx - POST) / 2, j * (sy - POST) / 2, rest / 2, (POST, POST, rest))
        elif shape != "board":
            raise ValueError(shape)
    return np.array(out)


def play_clip(name, seed, scene="authors", shape=None, height=None):
    """Play a clip of the release by the clock, perhaps with its boxes rebuilt."""
    course = _release.courses[name]
    boxes = course.boxes
    if shape is not None:
        boxes = reshape_boxes(boxes, course.obstacles[0]["heading"], shape, height)
    if scene == "authors":
        world = cached("authors", lambda: svm.OfficialScene(_release))
        world.set_state(course.qpos, course.qvel, boxes, seed)
    else:
        world, _ = svm.build(_release, svm.boxes_spec(boxes), ["g1"])
        x, y = course.qpos[:2]
        world.place("g1", x, y, heading_of(course.qpos[3:7]), seed=seed)
        world.settle()
    crossings, top, mounted = Crossings(course), max(b[2] + b[9] / 2 for b in boxes), False
    began = time.perf_counter()
    for command in course.commands[:-1]:
        world.step({"g1": command})
        x, y, z, _, upright = world.pose("g1")
        crossings.update(x, y)
        mounted |= bool(z > top + 0.5 and upright > STANDING and any(over_box(x, y, b) for b in course.boxes))
    elapsed = time.perf_counter() - began
    standing = bool(abs(z - course.end[2]) < 0.25 and upright > STANDING)
    return {"crossed": all(crossings.crossed), "standing": standing, "mounted": mounted,
            "success": all(crossings.crossed) and standing, "ms_per_step": 1e3 * elapsed / (len(course.commands) - 1)}


def heading_of(quat):
    w, i, j, k = quat
    return math.atan2(2 * (w * k + i * j), 1 - 2 * (j * j + k * k))


def follow(command, seed, surface, timestep=None):
    """Stand 1 s, follow a command for 5 s, stand for 2.5 s, on the empty field."""
    world = world_in(FLAT, ("g1",), surface, timestep)
    world.place("g1", -5.5 if command in (svm.WALK, svm.RUN) else 0.0, 0.0, 0.0, seed=seed)
    world.settle()
    track = []
    for step in range(425):
        world.step({"g1": command if 50 <= step < 300 else svm.STAND})
        track.append((*world.pose("g1"), world.speed("g1")))
    track = np.array(track)
    lengths = np.hypot(*np.diff(track[:, :2], axis=0).T)
    yaw = np.unwrap(track[:, 3])
    steady = slice(200, 299)                                     # the last two seconds of the command
    speed = float(lengths[steady].sum() / (99 * world.dt))
    turn = float((yaw[299] - yaw[200]) / (99 * world.dt))
    smooth = np.convolve(lengths / world.dt, np.ones(10) / 10, mode="same")
    still = np.flatnonzero(track[300:, 5] < 0.15)
    stop = int(still[0]) if len(still) else 125
    return {"speed": speed, "turn_deg": math.degrees(turn),
            "radius": speed / abs(turn) if abs(turn) > 0.15 else None,
            "rise_s": float((np.argmax(smooth[50:299] > 0.9 * speed)) * world.dt),
            "stop_m": float(lengths[299: 299 + stop].sum()), "stop_s": stop * world.dt,
            "fell": bool(track[:, 2].min() < 0.45)}


def mount(way, gait, seed, surface):
    """Run up to a platform of the arena and stop on top of it."""
    world = world_in(WCT, ("g1",), surface)
    low, high = cached("parts", lambda: terrain.solid_parts(world.model))[way["platform"]]
    return climb(world, low, high, way["start"], way["heading"], way["run_up"], gait, seed)


def climb(world, low, high, start, heading, run_up, gait, seed):
    """Run `run_up` metres from `start` to a platform with corners `low` and `high`, and stop on top of it."""
    (x0, y0), top = start, float(high[2])
    world.place("g1", x0, y0, math.atan2(heading[1], heading[0]), seed=seed)
    world.settle()
    on_top, down, peak, held = 0, 0, 0.0, None
    for step in range(30 + 400):
        command = svm.STAND if step < 30 or held is not None else gait
        world.step({"g1": command})
        x, y, z, _, upright = world.pose("g1")
        peak = max(peak, z)
        above = low[0] <= x <= high[0] and low[1] <= y <= high[1]
        on_top = on_top + 1 if above and z > top + 0.5 and upright > STANDING else 0
        down = down + 1 if z < 0.45 else 0
        if held is None and on_top >= 8:
            held = step
        if down > 50 or (held is not None and step >= held + 100):
            break
    along = (x - x0) * heading[0] + (y - y0) * heading[1]
    depth = abs((high - low)[0] * heading[0] + (high - low)[1] * heading[1])
    if held is not None and on_top:
        result = "on top"
    elif down > 50:
        result = "fell"
    elif held is not None:
        result = "came off"
    elif along > run_up + depth and upright > STANDING:
        result = "went over"
    else:
        result = "blocked"
    return {"result": result, "success": result == "on top", "peak_z": float(peak),
            "seconds": None if held is None else (held - 30) * world.dt}


JOBS = {"clip": play_clip, "follow": follow, "mount": mount}


def work(job):
    kind, args = job
    try:
        return {**args, **JOBS[kind](**args)}
    except Exception:
        return {**args, "error": traceback.format_exc()}


def run_jobs(pool, kind, jobs):
    began = time.perf_counter()
    rows = pool.map(work, [(kind, job) for job in jobs], chunksize=1)
    failed = [row for row in rows if "error" in row]
    print(f"  {len(rows)} runs in {time.perf_counter() - began:.0f} s, {len(failed)} errors")
    if failed:
        print(failed[0]["error"])
    return [row for row in rows if "error" not in row], len(failed)


# ------------------------------------------------------------------------------------------- parts on the pool
def part_clips(pool, args):
    single = [n for n in sorted(_release.courses) if not n.startswith(("course__", "locomotion"))]
    repeats = range(args.seeds)
    jobs = [dict(name=n, seed=s, scene=scene) for scene in ("authors", "rebuilt") for n in single for s in repeats]
    rows, errors = run_jobs(pool, "clip", jobs)
    kinds = sorted({n.split("__")[0] for n in single})
    print(f"  {'obstacle':<16}{'clips':>6}" + "".join(f"{s + ' scene':>18}" for s in ("authors", "rebuilt")))
    for kind in kinds:
        cells = [[r["success"] for r in rows if r["scene"] == s and r["name"].split("__")[0] == kind]
                 for s in ("authors", "rebuilt")]
        print(f"  {kind:<16}{sum(n.split('__')[0] == kind for n in single):>6}"
              + "".join(f"{f'{sum(c)}/{len(c)}':>18}" for c in cells))
    totals = {s: [sum(r["success"] for r in rows if r["scene"] == s and r["seed"] == k) for k in repeats]
              for s in ("authors", "rebuilt")}
    for scene, counts in totals.items():
        print(f"  {scene} scene: {counts} of {len(single)} per repeat (paper: 80.3)")
    print(f"  {np.median([r['ms_per_step'] for r in rows]):.1f} ms of one CPU core per 20 ms control step")
    return errors == 0 and all(c >= 75 for counts in totals.values() for c in counts), rows


def part_boards(pool, args):
    clips = [n for n in sorted(_release.courses) if n.startswith(("high_climb_94", "low_climb_94"))]
    jobs = [dict(name=n, seed=s, shape=shape, height=h) for shape in SHAPES for h in HEIGHTS for n in clips
            for s in range(args.seeds)]
    rows, errors = run_jobs(pool, "clip", jobs)
    for key, title in (("success", "crossed and standing at the end"), ("mounted", "stood on top at some point")):
        print(f"  {title}; {len(clips)} clips of the 94 cm climb x {args.seeds} seeds")
        print("  " + f"{'top [m]':<12}" + "".join(f"{h:>8.3f}" for h in HEIGHTS))
        for shape in SHAPES:
            cells = [[r[key] for r in rows if r["shape"] == shape and r["height"] == h] for h in HEIGHTS]
            print("  " + f"{shape:<12}" + "".join(f"{f'{sum(c)}/{len(c)}':>8}" for c in cells))
    return errors == 0, rows


def part_flat(pool, args):
    names = _release.meta["commands"]
    variants = [("training", None), ("arena", None), ("training", 0.002)]
    jobs = [dict(command=c, seed=s, surface=surface, timestep=step) for surface, step in variants
            for c in range(1, 11) for s in range(args.seeds)]
    rows, errors = run_jobs(pool, "follow", jobs)
    for surface, step in variants:
        print(f"  surface {surface}, physics step {step or 0.005} s")
        print(f"  {'command':<16}{'m/s':>7}{'deg/s':>8}{'radius m':>10}{'rise s':>8}{'stop m':>8}{'stop s':>8}{'falls':>7}")
        for c in range(1, 11):
            group = [r for r in rows if r["command"] == c and r["surface"] == surface and r["timestep"] == step]
            if not group:
                continue

            def mean(key):
                values = [r[key] for r in group if r[key] is not None]
                return f"{np.mean(values):.2f}" if values else "-"

            print(f"  {names[c]:<16}{mean('speed'):>7}{mean('turn_deg'):>8}{mean('radius'):>10}{mean('rise_s'):>8}"
                  f"{mean('stop_m'):>8}{mean('stop_s'):>8}{sum(r['fell'] for r in group):>5}/{len(group)}")
    return errors == 0, rows


def part_mounts(pool, args):
    model = mujoco.MjModel.from_xml_path(str(WCT))
    parts = terrain.solid_parts(model)
    ways = [w for name in terrain.platforms(model, parts) for w in terrain.approaches(parts, name)]
    usable = [w for w in ways if w["run_up"] >= 0.8]
    print(f"  {len(usable)} of {len(ways)} platform sides have a straight, 0.7 m wide run-up of at least 0.8 m")
    jobs = [dict(way=w, gait=g, seed=s, surface=surface) for w in usable for surface in ("training", "arena")
            for g in (svm.WALK, svm.RUN) for s in range(args.seeds)]
    rows, errors = run_jobs(pool, "mount", jobs)
    print(f"  {'platform':<13}{'side':>5}{'top':>7}{'run-up':>8}{'face':>8}{'headroom':>10}"
          f"{'walk':>8}{'run':>7}{'walk*':>8}{'run*':>7}   other outcomes   (* arena surface)")
    for way in usable:
        cells, other = [], {}
        for surface, gait in itertools.product(("training", "arena"), (svm.WALK, svm.RUN)):
            group = [r for r in rows if r["way"] == way and r["surface"] == surface and r["gait"] == gait]
            cells.append(f"{sum(r['success'] for r in group)}/{len(group)}")
            for r in group:
                if not r["success"]:
                    other[r["result"]] = other.get(r["result"], 0) + 1
        roof = "open" if way["headroom"] is None else f"{way['headroom']:.2f}"
        print(f"  {way['platform']:<13}{way['side']:>5}{way['top']:>7.2f}{way['run_up']:>8.2f}"
              f"{'closed' if way['closed'] else 'open':>8}{roof:>10}{cells[0]:>8}{cells[1]:>7}{cells[2]:>8}{cells[3]:>7}"
              f"   {', '.join(f'{k} {v}' for k, v in sorted(other.items()))}")
    return errors == 0, rows


ALONE = {"parity": check_parity, "rebuild": check_rebuild}
POOLED = {"clips": part_clips, "boards": part_boards, "flat": part_flat, "mounts": part_mounts}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--policy", help="directory of `svm export`, in place of the released policy")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--parts", default=",".join([*ALONE, *POOLED]))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start_worker(args.assets, args.policy)
    wanted, verdicts = args.parts.split(","), {}
    with multiprocessing.get_context("spawn").Pool(args.workers, start_worker, (args.assets, args.policy)) as pool:
        for part in wanted:
            print(f"\n== {part}", flush=True)
            try:
                ok, rows = ALONE[part]() if part in ALONE else POOLED[part](pool, args)
                (out / f"{part}.json").write_text(json.dumps(rows, indent=1, default=float))
                verdicts[part] = "PASS" if ok else "FAIL"
            except Exception:
                traceback.print_exc(file=sys.stdout)
                verdicts[part] = "ERROR"
            print(f"== {part}: {verdicts[part]}", flush=True)
    print("\n== RESULT: " + ", ".join(f"{k} {v}" for k, v in verdicts.items()))
    return 0 if set(verdicts.values()) == {"PASS"} else 1


if __name__ == "__main__":
    sys.exit(main())
