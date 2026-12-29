#!/usr/bin/env python3
"""Does a cerebellum get up after a fall?  One robot in the 12 m Quad with walls, on floor with at least 1 m of room.

    python training/evaluate_getup.py --policy DIR --out NAME.json [--first 9000 --count 64] [--workers 16]

  lying      random orientation and joint angles, dropped from 5 to 25 cm.  The motors hold that pose until the robot has lain
             still for 1.5 s; then the policy is switched on with a fresh history and the command to stand
  pushed     the policy runs from the start.  Standing or walking (half each), the robot gets a push, and harder ones, up to
             six, while it stays up.  The clock starts when the pelvis comes below the height at which a game counts a robot
             as down (match.DOWN); robots that never fell are counted apart.  From then on the command is to stand
  standing   control: placed on its feet, otherwise the same; all should be up
  held       control: as lying, but the motors go on holding the pose; none should get up

A robot is up when its trunk is upright (cosine of the tilt above 0.94) and its pelvis above 90 % of the standing height over
the lower foot, for 1 s without a break.  The time is when that second begins, and it must begin within 10 s.  `kept` says
whether the pelvis stayed above match.DOWN for the 3 s that follow.  The controls play at most 16 seeds.

The same seed gives the same trial on the same kind of processor; on another kind the network rounds differently, and pushed
trials drift apart.  CPU only: 64 seeds take about one minute on 32 cores.
"""
import argparse
import hashlib
import json
import math
import multiprocessing
import statistics
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "humanoid"), str(ROOT / "benchmark")]

import svm  # noqa: E402
import terrain  # noqa: E402
from match import DOWN  # noqa: E402

ARENA = ROOT.parent / "arena" / "wct_quad_v4_walls.xml"
ME = "chaser"
KINDS = ("lying", "pushed", "standing", "held")
LIMIT, KEEP = 10.0, 3.0           # seconds: to get up, and to stay up afterwards
UPRIGHT, HIGH = 0.94, 0.9         # cosine of the trunk's tilt; share of the standing height
ROOM, EDGE = 1.0, 0.7             # metres: free floor round a start, and its distance from the end of the area
CONTROLS, PUSHES = 16, 6

bench = None                      # the Bench of this process


class Bench:
    """The arena with one robot, built once per process.  Every trial starts from cleared data."""

    def __init__(self, policy):
        self.world, _ = svm.build(svm.Release(str(svm.ASSETS), policy), str(ARENA), (ME,), "training")
        self.model, self.data = self.world.model, self.world.data
        self.pilot = self.world.pilots[ME]
        self.at = self.pilot.at
        parts, pipes = terrain.arena(self.model, (ME,))
        self.floor = terrain.FloorMap(parts, radius=0.30, tubes=pipes, bounds=terrain.extent(self.model))
        x, y = np.abs(self.floor.centre)[:, None], np.abs(self.floor.centre)[None, :]
        roomy = self.floor.main & (self.floor.room >= ROOM) & (self.floor.bar >= ROOM)
        inside = (x <= self.floor.bounds[0] - EDGE) & (y <= self.floor.bounds[1] - EDGE)
        self.places = self.floor.centre[np.argwhere(roomy & inside)]
        self.limits = np.array([self.model.jnt_range[self.model.actuator_trnid[a, 0]] for a in self.at.actuator]).T
        self.geoms = np.flatnonzero(self.model.geom_group == svm.FIRST_ROBOT_GROUP)
        self.feet = [self.model.body(f"{ME}/{side}_ankle_roll_link").id for side in ("left", "right")]
        self.put(0.0, 0.0, 0.0, 0)
        self.world.settle()
        self.standing_height, self.ankle_height = float(self.world.stance[2]), self.lower_ankle()

    def put(self, x, y, yaw, seed):
        """The robot on its feet at (x, y), and nothing left of the trial before.  world.settle() has to follow."""
        self.world.clear()
        self.world.place(ME, x, y, yaw, seed=seed)

    def pelvis(self):
        return float(self.world.pose(ME)[2])

    def lower_ankle(self):
        return float(min(self.data.xpos[foot][2] for foot in self.feet))

    def is_up(self):
        pose = self.world.pose(ME)
        height = pose[2] - max(0.0, self.lower_ankle() - self.ankle_height)
        return bool(pose[4] > UPRIGHT and height > HIGH * self.standing_height)

    def lies(self):
        """How the pelvis lies: on its back is `face-up`; `sitting` is a trunk within 45 degrees of upright."""
        x, y, z = svm.rotation(self.data.qpos[self.at.root_qpos + 3:self.at.root_qpos + 7])[2]
        if z > 0.7:
            return "sitting"
        return "side" if abs(y) > abs(x) else "face-up" if x > 0 else "face-down"

    def lowest(self):
        """Height of the lowest point of the robot."""
        kinds, heights = mujoco.mjtGeom, []
        for g in self.geoms:
            z, size, axes = self.data.geom_xpos[g][2], self.model.geom_size[g], np.abs(self.data.geom_xmat[g].reshape(3, 3)[2])
            kind = self.model.geom_type[g]
            if kind == kinds.mjGEOM_SPHERE:
                reach = size[0]
            elif kind == kinds.mjGEOM_CAPSULE:
                reach = size[0] + size[1] * axes[2]
            elif kind == kinds.mjGEOM_BOX:
                reach = float(size @ axes)
            else:
                reach = self.model.geom_rbound[g]
            heights.append(z - reach)
        return float(min(heights))

    def hold(self, pose):
        """One control step in which the motors hold these joint angles; the policy is not asked."""
        self.data.ctrl[self.at.actuator] = pose
        for _ in range(self.world.substeps):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def random_place(self, rng):
        return self.places[rng.integers(len(self.places))]

    def lay_down(self, rng, seed):
        """Drop the robot in a random pose until it lies still, drawn again if it does not.  Returns the pose held."""
        x, y = self.random_place(rng)
        low, high = self.limits
        root, joints = self.at.root_qpos, self.at.qpos
        for _ in range(10):
            quat = rng.normal(size=4)
            pose = np.clip(self.pilot.default + rng.uniform(-0.7, 0.7, len(low)), low + 0.02, high - 0.02)
            self.put(x, y, 0.0, seed)
            self.data.qpos[root + 3:root + 7] = quat / np.linalg.norm(quat)
            self.data.qpos[joints] = pose
            self.data.qpos[root + 2] = 1.5
            self.world.settle()
            self.data.qpos[root + 2] += rng.uniform(0.05, 0.25) - self.lowest()
            self.world.settle()
            still = 0
            for _ in range(500):
                self.hold(pose)
                v = self.data.qvel[self.at.root_dof:self.at.root_dof + 6]
                calm = np.linalg.norm(v[:3]) < 0.05 and np.linalg.norm(v[3:]) < 0.2 and np.abs(self.data.qvel[self.at.dof]).max() < 0.5
                still = still + 1 if calm else 0
                if still >= 75:
                    break
            if still >= 75 and self.pelvis() < DOWN:
                return pose
        raise RuntimeError(f"seed {seed}: the robot did not come to rest in ten draws")

    def push_over(self, rng, seed):
        """Push the robot, standing or walking, until its pelvis is below DOWN.  Returns (fell, was it walking, the pushes)."""
        x, y = self.random_place(rng)
        walking = bool(rng.random() < 0.5)
        ways = rng.uniform(-math.pi, math.pi, 24)

        def free(angle):
            return min(self.floor.room_at(x + s * math.cos(angle), y + s * math.sin(angle)) for s in (0.5, 1.0, 1.5))
        yaw = float(ways[int(np.argmax([min(free(a), 0.8) for a in ways]))])
        self.put(x, y, yaw, seed)
        self.world.settle()
        first, wait, pushes, root = int(rng.integers(50, 90)), 0, [], self.at.root_dof
        for t in range(1500):
            if t >= first and wait <= 0 and self.is_up():
                if len(pushes) == PUSHES:
                    break
                angle = rng.uniform(-math.pi, math.pi)
                speed = rng.uniform(1.8, 2.8) + 0.6 * len(pushes)
                self.data.qvel[root:root + 2] += [speed * math.cos(angle), speed * math.sin(angle)]
                self.data.qvel[root + 3:root + 6] += rng.uniform(-1.5, 1.5, 3)
                self.world.settle()
                pushes.append([round(speed, 2), round(math.degrees(angle - self.world.pose(ME)[3]) % 360)])
                wait = 75
            wait -= 1
            self.world.step({ME: svm.WALK if walking and t >= 25 and len(pushes) < 2 else svm.STAND})
            if self.pelvis() < DOWN:
                return True, walking, pushes
        return False, walking, pushes

    def trial(self, kind, seed):
        row = {"kind": kind, "seed": seed}
        name = "lying" if kind == "held" else kind                       # the control lies as the trial does
        rng, pose = np.random.default_rng([seed, zlib.crc32(name.encode())]), None
        if kind == "pushed":
            row["fell"], row["walking"], row["pushes"] = self.push_over(rng, seed)
            if not row["fell"]:
                return row
        elif kind == "standing":
            x, y = self.random_place(rng)
            self.put(x, y, rng.uniform(-math.pi, math.pi), seed)
            self.world.settle()
        else:
            pose = self.lay_down(rng, seed)
            self.pilot.reset(seed)
        row["lies"] = "upright" if kind == "standing" else self.lies()
        row.update(self.watch(kind, pose))
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError(f"{kind}, seed {seed}: the simulation became unstable")
        return row

    def watch(self, kind, pose):
        """The clock runs: command STAND (or hold the pose) until the robot has got up and kept it, or time is over."""
        dt = self.world.dt
        second, told = round(1 / dt), {}
        run, began, kept, path, low, longest = 0, None, None, [], 0, 0      # run, low: steps on end that it is up, or down
        for t in range(round((LIMIT + 4) / dt)):
            if began is None:
                run = run + 1 if self.is_up() else 0
                if run > second:
                    began = t - second
                elif (t - run) * dt > LIMIT:                            # a second that began now would begin too late
                    break
            if kind == "pushed" and t == second:
                told["lies_after_1s"] = self.lies()
            if began is not None and t - began >= second:
                path.append([float(v) for v in self.world.pose(ME)[:2]])
            z = self.pelvis()
            low = low + 1 if z < DOWN else 0
            longest = max(longest, low)
            if began is not None and (z < DOWN or t - began >= KEEP / dt):
                kept = bool(z >= DOWN)
                break
            self.hold(pose) if kind == "held" else self.world.step({ME: svm.STAND})
        told.update(seconds=None if began is None else round(began * dt, 2), kept=kept, longest_down=round(longest * dt, 2))
        if len(path) >= second:                                          # once up it is told to stand: does it stay there?
            path = np.array(path)
            told["speed"] = round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).mean() / dt), 3)
            told["drift"] = round(float(np.linalg.norm(path[-1] - path[0]) / ((len(path) - 1) * dt)), 3)
        return told


def start(policy):
    global bench
    bench = Bench(policy)


def play(job):
    return bench.trial(*job)


def line(name, rows):
    """One line of the table: how many got up, how fast, and how many of those stayed up."""
    times = [r["seconds"] for r in rows if r["seconds"] is not None]
    if not rows:
        return f"{name:28s}      0"
    kept = f"{sum(bool(r['kept']) for r in rows)}/{len(times)}" if times else "-"
    return (f"{name:28s} {len(rows):6d} {100 * sum(t <= 5 for t in times) / len(rows):8.1f} % {100 * len(times) / len(rows):8.1f} %"
            f" {f'{statistics.median(times):.2f} s' if times else '-':>9s} {kept:>9s}")


def report(rows):
    print(f"{'':28s} {'trials':>6s} {'up in 5 s':>10s} {'in 10 s':>10s} {'median':>9s} {'kept 3 s':>9s}")
    of = {kind: [r for r in rows if r["kind"] == kind and r.get("fell", True)] for kind in KINDS}
    for kind in KINDS:
        print(line(kind, of[kind]))
        if kind not in ("lying", "pushed"):
            continue
        for key, label in (("lies", "{}"), ("lies_after_1s", "1 s later {}"), ("walking", "was {}")):
            for value in sorted({r[key] for r in of[kind] if key in r}):
                name = {True: "walking", False: "standing"}.get(value, value)
                print(line("    " + label.format(name), [r for r in of[kind] if r.get(key) == value]))
    pushed = sum(r["kind"] == "pushed" for r in rows)
    print(f"{pushed - len(of['pushed'])} of {pushed} pushed robots never fell; {sum(r['longest_down'] > 0.5 for r in of['pushed'])} of the "
          f"{len(of['pushed'])} falls would end a game (more than 0.5 s down)")
    for kind in KINDS[:3]:
        drift = [r["drift"] for r in of[kind] if "drift" in r]
        if drift:
            print(f"once up, told to stand, {kind}: median drift {statistics.median(drift):.3f} m/s")
    good = all(r["kept"] and r["seconds"] <= 5 for r in of["standing"]) and all(r["seconds"] is None for r in of["held"])
    print("controls", "as expected" if good else "NOT AS EXPECTED")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, help="directory with policy.onnx and meta.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--first", type=int, default=9000)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    policy = str(Path(args.policy).resolve())
    jobs = [(kind, seed) for kind in KINDS
            for seed in range(args.first, args.first + (args.count if kind in ("lying", "pushed") else min(args.count, CONTROLS)))]
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn"), start, (policy,)) as pool:
        rows = list(pool.map(play, jobs))
    digest = hashlib.sha256((Path(policy) / "policy.onnx").read_bytes()).hexdigest()
    lines = ",\n".join("  " + json.dumps(row) for row in rows)
    Path(args.out).write_text(f'{{\n "policy_sha256": "{digest}",\n "arena": "{ARENA.stem}",\n "trials": [\n{lines}\n ]\n}}\n')
    report(rows)


if __name__ == "__main__":
    main()
