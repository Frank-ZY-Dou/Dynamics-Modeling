#!/usr/bin/env python3
"""Clips of a policy's own crossings of high platforms that are short along the way.

    python training/record_crossings.py --policy DIR --out DATA/NAME [--runs 400] [--count 160] [--workers 16]

PHP has no motion for such a platform: its climb of 0.94 m needs a long top.  A trained policy crosses some of them, not always and
not equally fast.  Here one robot runs or walks up to a platform with its top at 0.85 to 1.03 m and 0.30 to 0.60 m deep, in the
simulator of the game.  A run is kept if the robot never falls and stays near the middle; of those, the fastest 70 % without
violent joint speeds become clips near94rthin__*, up to --count.  So a policy that is trained on them learns from an earlier one.
`make_clips.py --sprints` gives them their terrains.  CPU only.
"""
import argparse
import multiprocessing
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "humanoid"))
import svm  # noqa: E402

FIRST, RATE = 9500000, 50                          # the first seed; control steps per second
STAND, WALK, RUN, FAST = 0, 1, 6, 14
SETTLE, FASTEST = 20, 30.0                         # control steps left out at the start; joint speed in radians per second


def cross(job):
    """One robot and one platform.  Returns, for a good run, the seconds from 1 m before it to 0.5 m behind it and the clip."""
    policy, seed = job
    rng = np.random.default_rng([seed, 1])
    high, deep = rng.uniform(0.85, 1.03), rng.uniform(0.30, 0.60)
    command = int(rng.choice([RUN, WALK, FAST], p=[0.6, 0.25, 0.15]))
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[60, 60, 0.1], name="floor")
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[deep / 2, 1.5, high / 2], pos=[deep / 2, 0, high / 2], name="box")
    release = svm.Release(policy=policy)
    world = svm.build(release, spec, ["a"], seed=0)[0]
    at, data = world.pilots["a"].at, world.data
    world.place("a", -rng.uniform(1.5, 3.8), rng.uniform(-0.3, 0.3), rng.uniform(-0.12, 0.12), seed=seed)
    places, speeds, commands = [], [], []
    wait, down, past = int(rng.integers(30, 60)), 0, 0
    for step in range(700):
        now = STAND if step < wait else command
        world.step({"a": now})
        if step >= SETTLE:
            places.append(np.r_[data.qpos[at.root_qpos:at.root_qpos + 7], data.qpos[at.qpos]])
            speeds.append(np.r_[data.qvel[at.root_dof:at.root_dof + 6], data.qvel[at.dof]])
            commands.append(now)
        x, _, z = world.pose("a")[:3]
        down = down + 1 if z < 0.45 else 0
        past += x > deep + 1.2
        if down > 5 or past > 25:
            break
    places, speeds = np.array(places, np.float32), np.array(speeds, np.float32)
    if past <= 25 or places[:, 2].min() <= 0.5:
        return None
    on = (places[:, 0] > -0.2) & (places[:, 0] < deep + 0.2)
    middle, width = float(places[on, 1].mean()), float(rng.uniform(1.0, 1.4))
    if np.abs(places[on, 1] - middle).max() > width / 2 - 0.25:
        return None
    seconds = (np.argmax(places[:, 0] > deep + 0.5) - np.argmax(places[:, 0] > -1.0)) / RATE
    turning, matrix = np.empty((len(places), 3)), np.empty(9)                          # MuJoCo has it in the robot's frame
    for t in range(len(places)):
        mujoco.mju_quat2Mat(matrix, places[t, 3:7].astype(float))
        turning[t] = matrix.reshape(3, 3) @ speeds[t, 3:6]
    directions = np.zeros((len(places), 15), np.float32)
    directions[np.arange(len(places)), commands] = 1
    half = 2 ** -0.5                                                                    # a box is long along its own x: across the way
    box = np.array([deep / 2, middle, high / 2, half, 0, 0, half, width, deep, high], np.float32)
    return seconds, dict(fps=np.array([float(RATE)]), joint_names=np.array([n.split("/")[-1] for n in release.meta["joint_names"]]),
                         root_pos_w=places[:, :3], root_quat_w=places[:, 3:7], root_lin_vel_w=speeds[:, :3],
                         root_ang_vel_w=turning.astype(np.float32), joint_pos=places[:, 7:], joint_vel=speeds[:, 6:],
                         vel_cmd=directions, terrain_boxes=np.tile(box, (1, 10, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, help="a folder with policy.onnx and meta.json, as svm export writes it")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=400)
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        made = [m for m in pool.map(cross, [(args.policy, FIRST + k) for k in range(args.runs)], chunksize=4) if m is not None]
    if not made:
        raise SystemExit("no good crossing")
    limit = np.quantile([seconds for seconds, _ in made], 0.7)
    clips = [clip for seconds, clip in made if seconds <= limit and np.abs(clip["joint_vel"]).max() < FASTEST][:args.count]
    for k, clip in enumerate(clips):
        np.savez(args.out / f"near94rthin__{k:03d}.npz", **clip)
    print(f"{args.runs} runs, {len(made)} good, {len(clips)} clips; {limit:.2f} s or less from 1 m before the platform to 0.5 m behind it")


if __name__ == "__main__":
    main()
