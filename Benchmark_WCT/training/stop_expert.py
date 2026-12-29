#!/usr/bin/env python3
"""An expert that stops from a run or a walk in as short a distance as it can, and the clips of its motions.

    python training/stop_expert.py train  --data DATA --out DIR --init SNAPSHOT [--seed N] [--iterations N] [--distance 1]
    python training/stop_expert.py record SNAPSHOT --data DATA --base getup_still --out SET [--count 900]

It is trained like the expert of getup_expert.py, from which it goes on, with these differences: an episode lasts 3 s and begins
in a frame of the walking and running clips, with the speed of that frame; there is no reward against speed as such; and it pays
for the speed over the floor, for the distance from its start and for not being upright.  --distance scales the first two.

record   Every robot stops once.  A motion is kept if the robot is upright and still during the last second and the motion is not
         violent, and at most a quarter of the clips begin slower than 1.8 m/s.  A clip is up to 1 s of the walking or running clip
         under its own command, then the stop under the command to stand.  DATA/SET then holds links to the clips of DATA/<base>
         and the new ones, stop__*.npz, every tenth of them held out; three in five get boxes to look at, 1.5 m away or more

Runs in the environment of Super Visual Mimic's repository, on a GPU.
"""
import argparse
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from mjlab.managers.reward_manager import RewardTermCfg

import getup_expert as getup

STAGE = replace(getup.STAGES["still"], entropy=0.012)
STEPS, RUNNING = 150, 1.8         # control steps of an episode; metres per second from which a start counts as a run
OLD = "wct_runups_low"            # the set that gives the starts, and the boxes to look at
KEYS = {"root_pos_w": "root", "root_quat_w": "quat", "root_lin_vel_w": "linear", "root_ang_vel_w": "angular",
        "joint_pos": "joints", "joint_vel": "joint_speeds"}


# ------------------------------------------------------------------------------------------- the task
class Starts:
    """Frames of the walking and running clips.  Running frames are drawn more often than walking and standing ones."""

    def __init__(self, folder, names, device):
        frames, self.source, weights = {key: [] for key in KEYS}, [], []
        for file in sorted(folder.glob("locomotion__*.npz")):
            clip = np.load(file)
            command, z = clip["vel_cmd"].argmax(1), clip["root_pos_w"][:, 2]
            speed = np.linalg.norm(clip["root_lin_vel_w"][:, :2], axis=1)
            fits = (z > 0.62) & (z < 0.9) & (command <= 10) & ~((command == 0) & (speed > 0.15))
            fits[:5] = False
            chosen = np.flatnonzero(fits)[::3]
            for key in KEYS:
                frames[key].append(clip[key][chosen])
            self.source += [(file, int(t)) for t in chosen]
            gait = np.where(command[chosen] >= 6, 1.0, np.where(command[chosen] > 0, 0.25, 0.03))
            weights.append(gait * (1 + (speed[chosen] > 2)))
        self.frames = {key: torch.tensor(np.concatenate(v), dtype=torch.float, device=device) for key, v in frames.items()}
        self.weights = torch.tensor(np.concatenate(weights), dtype=torch.float, device=device)
        self.names = names


def start(env, env_ids):
    e = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    pick = torch.multinomial(env.starts.weights, len(e), replacement=True)
    now = {key: values[pick] for key, values in env.starts.frames.items()}
    order = [env.starts.names.index(n) for n in env.robot.joint_names]
    place = now["root_pos_w"].clone()
    place[:, :2] = env.scene.env_origins[e][:, :2]
    env.picked[e], env.began[e] = pick, place[:, :2]
    env.robot.write_root_link_pose_to_sim(torch.cat([place, now["root_quat_w"]], 1), env_ids=e)
    env.robot.write_root_link_velocity_to_sim(torch.cat([now["root_lin_vel_w"], now["root_ang_vel_w"]], 1), env_ids=e)
    env.robot.write_joint_state_to_sim(now["joint_pos"][:, order], now["joint_vel"][:, order], env_ids=e)


class Stop(getup.GetUp):
    def __init__(self, cfg, device, stood, starts):
        self.starts = starts
        self.picked = torch.zeros(cfg.scene.num_envs, dtype=torch.long, device=device)      # the start of each robot
        self.began = torch.zeros(cfg.scene.num_envs, 2, device=device)                      # and where that was
        super().__init__(cfg, device, STAGE, stood)


def cost_speed(env):
    return env.robot.data.root_link_lin_vel_w[:, :2].norm(dim=1)


def cost_distance(env):
    return (env.robot.data.root_link_pos_w[:, :2] - env.began).norm(dim=1).clamp(max=2.0)


def cost_not_up(env):
    return 1 - getup.nearly_up(env)


def settings(robots, varied, distance, seed):
    cfg = getup.settings(STAGE, robots, varied)
    cfg.seed, cfg.episode_length_s = seed, 3.02
    cfg.events["start"].func = start
    cfg.rewards.pop("fast")
    cfg.rewards["speed"] = RewardTermCfg(func=cost_speed, weight=-3.0 * distance)
    cfg.rewards["distance"] = RewardTermCfg(func=cost_distance, weight=-3.0 * distance)
    cfg.rewards["not_up"] = RewardTermCfg(func=cost_not_up, weight=-6.0)
    return cfg


# ------------------------------------------------------------------------------------------- the test
def stop_once(wrapped, policy):
    """Every robot stops once.  Returns the motions, which of them end upright and still, and when each came to rest."""
    env, reset, drawn = wrapped.unwrapped, wrapped.reset, []

    def noted(*args, **kwargs):
        out = reset(*args, **kwargs)
        drawn.append(env.picked.clone().cpu())                 # before a robot that is done draws another start
        return out
    wrapped.reset = noted
    try:
        rolled = getup.roll_out(wrapped, policy, STEPS)
    finally:
        wrapped.reset = reset
    _, still, _ = getup.judge(rolled)
    speed = rolled["linear"][..., :2].norm(dim=2)
    rest = ((speed > 0.1).float() * torch.arange(1, speed.shape[1] + 1)).amax(1)                # the last frame that moves
    way = (rolled["root"][:, -1, :2] - rolled["root"][:, 0, :2]).norm(dim=1)
    ran = speed[:, 0] > RUNNING
    if (still & ran).any():
        good = way[still & ran]
        print(f"STOP from a run of {speed[ran, 0].median():.2f} m/s: upright and still {still[ran].float().mean():.3f}, "
              f"metres to stop: median {good.median():.2f}, 90 % {good.quantile(0.9):.2f}", flush=True)
    return {**rolled, "drawn": drawn[0]}, still, rest


# ------------------------------------------------------------------------------------------- the clips
def violent(rolled, k, frames, limits):
    joints = rolled["joints"][k, frames]
    beyond = torch.maximum(limits[:, 0] - joints, joints - limits[:, 1]).max()
    return bool(rolled["joint_speeds"][k, frames].abs().max() > 24 or rolled["angular"][k, frames].norm(dim=1).max() > 10 or beyond > 0.3)


def write_clips(rolled, still, rest, starts, limits, old_clips, base, out, count):
    rng, order = np.random.default_rng(0), [rolled["joint_names"].index(n) for n in starts.names]
    furniture = [str(f) for f in sorted((old_clips / "train").glob("*.npz"))]
    for part in ("train", "test"):
        (out / part).mkdir(parents=True)
        for file in sorted((base / part).glob("*.npz")):
            (out / part / file.name).symlink_to(file.resolve())
    made = slow = dropped = with_boxes = 0
    for k in torch.nonzero(still)[:, 0].tolist():
        if made >= count:
            break
        walked = bool(rolled["linear"][k, 0, :2].norm() < RUNNING)
        if walked and slow >= 0.25 * count:
            continue
        frames = slice(0, min(int(rest[k]) + 60, STEPS - 1))
        if violent(rolled, k, frames, limits):
            dropped += 1
            continue
        file, t = starts.source[int(rolled["drawn"][k])]
        old = np.load(file)
        first, clip = max(0, t - getup.RATE), {}
        for key, name in KEYS.items():
            values = rolled[name][k, frames].numpy().copy()
            if name in ("joints", "joint_speeds"):
                values = values[:, order]
            if name == "root":
                values[:, :2] += old[key][t, :2]
            clip[key] = np.concatenate([old[key][first:t], values]).astype(np.float32)
        command = np.zeros((len(clip["joint_pos"]), 15), np.float32)
        command[:t - first] = old["vel_cmd"][first:t]
        command[t - first:, 0] = 1
        clip["root_pos_w"][:, :2] -= clip["root_pos_w"][0, :2].copy()
        boxes = getup.boxes_around(rng, furniture, clip["root_pos_w"][:, :2]) if rng.random() < 0.6 else None
        with_boxes += boxes is not None
        np.savez(out / ("test" if made % 10 == 9 else "train") / f"stop__{made:04d}.npz", fps=np.array([float(getup.RATE)]),
                 joint_names=np.array(starts.names), vel_cmd=command, **clip, **({} if boxes is None else {"terrain_boxes": boxes}))
        made += 1
        slow += walked
    print(f"CLIPS {made} written, {slow} from a walk or from standing, {with_boxes} with boxes, {dropped} left out as too violent")


# ------------------------------------------------------------------------------------------- the two commands
def prepare(args, robots, varied, exact=False):
    stood = getup.standing(args.data)
    cfg = settings(robots, varied, args.distance, args.seed)
    if exact:
        cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations = 100, 50      # as in getup_expert.py: these are references
    return Stop(cfg, args.device, stood, Starts(args.data / OLD / "train", stood[0], args.device))


def train(args):
    env = prepare(args, args.robots, varied=True)
    os.makedirs(args.out, exist_ok=True)
    wrapped, runner = getup.learner(env, STAGE, args.seed, args.iterations, str(args.out))
    runner.load(str(args.init), map_location=args.device)
    runner.current_learning_iteration = 0
    for done in range(0, args.iterations, STAGE.test_every):
        runner.learn(num_learning_iterations=min(STAGE.test_every, args.iterations - done), init_at_random_ep_len=done == 0)
        stop_once(wrapped, runner.get_inference_policy(device=args.device))
        runner.save(str(args.out / f"at_{done + STAGE.test_every}.pt"))


def record(args):
    out = args.data / args.out
    if out.exists():
        raise SystemExit(f"{out} exists")
    env = prepare(args, args.robots, varied=False, exact=True)
    wrapped, runner = getup.learner(env, STAGE, 0, 1, None)
    runner.load(str(args.snapshot), map_location=args.device)
    rolled, still, rest = stop_once(wrapped, runner.get_inference_policy(device=args.device))
    limits = env.robot.data.soft_joint_pos_limits[0].cpu()
    write_clips(rolled, still, rest, env.starts, limits, args.data / OLD, args.data / args.base, out, args.count)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("train", "record"))
    parser.add_argument("snapshot", nargs="?", type=Path, help="for record")
    parser.add_argument("--data", type=Path, required=True, help="the folder of the clip sets")
    parser.add_argument("--out", type=Path, required=True, help="train: a folder for snapshots; record: the name of the new set")
    parser.add_argument("--robots", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--init", type=Path, help="train: a snapshot of getup_expert.py's stage still, or of this script")
    parser.add_argument("--distance", type=float, default=1.0, help="train: scale of what speed and distance cost")
    parser.add_argument("--base", help="record: the set that the clips are added to")
    parser.add_argument("--count", type=int, default=900, help="record: the most clips to write")
    args = parser.parse_args()
    if args.what == "record" and not (args.snapshot and args.base):
        parser.error("record needs a snapshot and --base")
    if args.what == "train" and not args.init:
        parser.error("train goes on from a snapshot: --init")
    {"train": train, "record": record}[args.what](args)


if __name__ == "__main__":
    main()
