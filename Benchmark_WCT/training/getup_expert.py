#!/usr/bin/env python3
"""An expert that gets up from any pose on the floor, and the clips of its motions that a policy is then trained on.

    python training/getup_expert.py train  STAGE --data DATA --out DIR [--seed N] [--iterations N] [--init SNAPSHOT]
    python training/getup_expert.py record STAGE SNAPSHOT --data DATA --base wct_runups_low --out SET [--count 900] [--beside S]

The expert is a policy of its own.  It is trained with PPO, without a reference motion and without a camera; it reads the
true state of the robot, such as the height and the velocity of the pelvis.  Robot, simulator, joint scales and control rate
are those of Super Visual Mimic's training, so its motions can be tracked there.  It is trained in two stages:

  rise    from scratch.  An upward force on the trunk helps at first and falls to zero over the first 35 % of the iterations
  still   goes on from a snapshot of `rise`: a larger reward for standing still, harder drops, random friction and motor gains

train    DATA/wct_moves gives the standing pose.  Every few hundred iterations the expert is tested without help and saved as
         DIR/at_<iterations>.pt
record   2,048 robots get up once.  A motion is kept if the robot is upright during the whole last second.  For `still` it must
         also stand still in that second, and the motion must not be violent: limits on the speeds of the pelvis and of the
         joints and on how far a joint goes beyond its soft limit.  A clip ends 1.5 s after the robot is upright for good.
         DATA/SET then holds links to the clips of DATA/<base> and the new ones, getup__*.npz, every tenth of them held out.
         Three in five clips get boxes of an old clip at least 1.5 m from the pelvis, so that the camera has something to see.
         With --beside S this share of the clips instead gets them 10 to 35 cm from the nearest body: getting up beside furniture

Runs in the environment of Super Visual Mimic's repository, on a GPU.
"""
import argparse
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz
from supervisualmimic.terrain.obstacles import parkour_g1_robot_cfg

RATE = 50                         # control steps per second
HOLD = 75                         # control steps for which some robots first hold a random pose, so that they lie still
STEPS_PER_ITERATION = 24
SECOND, TAIL = RATE, 75           # control steps: the last second of a test; what a clip keeps after the robot is upright
OTHER_COMMANDS = (1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13)          # Super Visual Mimic's directions, without 0 (stand), 6 and 11


@dataclass(frozen=True)
class Stage:
    drop: tuple                   # height of the pelvis at the start, middle and half width in metres
    held: float                   # share of the lying robots that first hold their pose for 1.5 s
    still: float                  # weights of rewards
    fast: float
    limits: float
    entropy: float                # coefficient of PPO's entropy bonus
    help: float                   # newtons that pull the trunk up at first
    varied: bool                  # random foot friction and motor gains
    test_every: int               # iterations


STAGES = {
    "rise": Stage(drop=(0.75, 0.15), held=0.5, still=1.0, fast=-1.0, limits=-3.0, entropy=0.005, help=350.0, varied=False, test_every=500),
    "still": Stage(drop=(1.0, 0.1), held=0.7, still=4.0, fast=-1.5, limits=-6.0, entropy=0.002, help=0.0, varied=True, test_every=250),
}


# ------------------------------------------------------------------------------------------- the task
def standing(data):
    """Joint names, median joint angles and median pelvis height of the standing frames of the clips the policy knows."""
    angles, heights = [], []
    for file in sorted((data / "wct_moves" / "train").glob("*.npz"))[::25]:
        clip = np.load(file)
        z = clip["root_pos_w"][:, 2]
        calm = (np.abs(clip["joint_vel"]).max(1) < 0.3) & (np.linalg.norm(clip["root_lin_vel_w"], axis=1) < 0.05)
        frames = (clip["vel_cmd"][:, 0] > 0.5) & calm & (z > 0.6) & (z < 0.85)
        angles.append(clip["joint_pos"][frames])
        heights.append(z[frames])
        names = [str(n) for n in clip["joint_names"]]
    return names, np.median(np.concatenate(angles), 0), float(np.median(np.concatenate(heights)))


class GetUp(ManagerBasedRlEnv):
    """The robot lies on a plane, or is thrown off balance, and has to stand up."""

    def __init__(self, cfg, device, stage, stood, help_until=1):
        names, angles, self.stand_height = stood
        self.stage, self.helping, self.help_until = stage, stage.help > 0, help_until
        self.stand_pose = dict(zip(names, angles.tolist()))
        self.holds = torch.zeros(cfg.scene.num_envs, dtype=torch.bool, device=device)      # holds its pose at the start
        self.held = self.holds.clone()                                                     # and does so at this step
        self.held_action = torch.zeros(cfg.scene.num_envs, len(names), device=device)
        super().__init__(cfg=cfg, device=device)

    @property
    def robot(self):
        return self.scene["robot"]

    def step(self, action):
        self.held = self.holds & (self.episode_length_buf < HOLD)
        action = torch.where(self.held[:, None], self.held_action, action)
        if self.helping:
            left = max(0.0, 1 - self.common_step_counter / self.help_until)
            force = torch.zeros(self.num_envs, 1, 3, device=self.device)
            force[:, 0, 2] = self.stage.help * left * (upright(self) > -0.2) * (height(self) < 0.9) * (~self.held)
            self.robot.write_external_wrench_to_sim(force, 0 * force, body_ids=self.robot.find_bodies("torso_link")[0])
        return super().step(action)


def start(env, env_ids):
    """Four in five robots are dropped in a random pose; the others stand and are thrown off balance."""
    e = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    n, robot = len(e), env.robot

    def draw(*shape):
        return 2 * torch.rand(*shape, device=env.device) - 1
    quat = torch.randn(n, 4, device=env.device)
    quat = quat / quat.norm(dim=1, keepdim=True)
    stands = torch.rand(n, device=env.device) < 0.2
    quat = torch.where(stands[:, None], quat_from_euler_xyz(0.2 * draw(n), 0.2 * draw(n), math.pi * draw(n)), quat)
    pos = env.scene.env_origins[e].clone()
    middle, half = env.stage.drop
    pos[:, 2] += torch.where(stands, env.stand_height + 0.03, middle + half * draw(n))
    velocity = torch.cat([draw(n, 3) * torch.where(stands, 2.0, 0.6)[:, None], draw(n, 3) * 1.5], 1)
    robot.write_root_link_pose_to_sim(torch.cat([pos, quat], 1), env_ids=e)
    robot.write_root_link_velocity_to_sim(velocity, env_ids=e)
    limits, default = robot.data.soft_joint_pos_limits[e], robot.data.default_joint_pos[e]
    joints = default + draw(n, default.shape[1]) * torch.where(stands, 0.1, 0.7)[:, None]
    joints = joints.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(joints, 0 * joints, env_ids=e)
    env.holds[e] = (torch.rand(n, device=env.device) < env.stage.held) & ~stands
    env.held[e] = env.holds[e]
    env.held_action[e] = (joints - default) / env.action_manager.get_term("joint_pos")._scale[e]


def upright(env):
    """1 upright, -1 upside down."""
    return -env.robot.data.projected_gravity_b[:, 2]


def height(env):
    """Of the pelvis, as a share of the standing height, at most 1."""
    return (env.robot.data.root_link_pos_w[:, 2] / env.stand_height).clamp(0, 1)


def nearly_up(env):
    return ((upright(env) > 0.8) & (height(env) > 0.8)).float()


def reward_upright(env):
    return (upright(env) + 1) / 2


def reward_height(env):
    return height(env) * (0.3 + 0.7 * upright(env).clamp(min=0))


def reward_pose(env):
    goal = torch.tensor([env.stand_pose[n] for n in env.robot.joint_names], device=env.device, dtype=torch.float)
    return nearly_up(env) * torch.exp(-((env.robot.data.joint_pos - goal) ** 2).mean(1) / 0.06)


def reward_still_rise(env):
    d = env.robot.data
    return nearly_up(env) * torch.exp(-(d.root_link_lin_vel_w ** 2).sum(1) / 0.05 - (d.root_link_ang_vel_w ** 2).sum(1) / 0.5)


def reward_still(env):
    """Three terms from coarse to fine: with one narrow term alone the expert went on shuffling after it had got up."""
    d = env.robot.data
    v, w, joints = (d.root_link_lin_vel_w ** 2).sum(1), (d.root_link_ang_vel_w ** 2).sum(1), (d.joint_vel ** 2).mean(1)
    return nearly_up(env) * (0.4 * torch.exp(-v / 0.4) + 0.3 * torch.exp(-v / 0.02 - w / 0.3) + 0.3 * torch.exp(-joints / 0.5))


def cost_fast(env):
    d = env.robot.data
    linear, angular = d.root_link_lin_vel_w.norm(dim=1), d.root_link_ang_vel_w.norm(dim=1)
    return (linear - 1.0).clamp(min=0) ** 2 + 0.1 * (angular - 2.5).clamp(min=0) ** 2


def cost_joint_speed(env):
    return ((env.robot.data.joint_vel.abs() - 6.0).clamp(min=0) ** 2).sum(1).clamp(max=400)


def cost_self_contact(env):
    return (env.scene["self_collision"].data.found > 0).float().sum(1).clamp(max=3)


def observe(env):
    d = env.robot.data
    return torch.cat([d.root_link_pos_w[:, 2:3], d.projected_gravity_b, d.root_link_lin_vel_b * 0.5, d.root_link_ang_vel_b * 0.25,
                      d.joint_pos - d.default_joint_pos, d.joint_vel * 0.05, env.action_manager.action, env.held[:, None].float()], 1)


def settings(stage, robots, varied):
    """mjlab's flat G1 task with our robot, starts, observations and rewards."""
    cfg = unitree_g1_flat_env_cfg()
    cfg.scene.num_envs = robots
    cfg.scene.entities = {"robot": parkour_g1_robot_cfg()}
    cfg.scene.sensors = tuple(s for s in cfg.scene.sensors if s.name == "self_collision")
    cfg.commands, cfg.curriculum, cfg.metrics = {}, {}, {}
    cfg.episode_length_s = 8.0
    cfg.sim.nconmax, cfg.sim.njmax = 160, 600
    cfg.observations = {group: ObservationGroupCfg(terms={"state": ObservationTermCfg(func=observe)}, concatenate_terms=True,
                                                   enable_corruption=False) for group in ("actor", "critic")}
    cfg.events = {"start": EventTermCfg(func=start, mode="reset")}
    if varied:
        feet = SceneEntityCfg("robot", geom_names=(r"^(left|right)_foot[1-7]_collision$",))
        cfg.events["foot_friction"] = EventTermCfg(mode="startup", func=dr.geom_friction, params={
            "asset_cfg": feet, "operation": "abs", "ranges": (0.3, 1.2), "shared_random": True})
        cfg.events["pd_gains"] = EventTermCfg(mode="startup", func=dr.pd_gains, params={
            "asset_cfg": SceneEntityCfg("robot"), "kp_range": (0.8, 1.2), "kd_range": (0.8, 1.2), "operation": "scale"})
    cfg.terminations = {"time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
                        "nan": TerminationTermCfg(func=mdp.nan_detection)}
    rewards = {
        "upright": (reward_upright, 1.0),
        "height": (reward_height, 3.0),
        "pose": (reward_pose, 3.0),
        "still": (reward_still_rise if stage is STAGES["rise"] else reward_still, stage.still),
        "fast": (cost_fast, stage.fast),
        "joint_speed": (cost_joint_speed, -0.004),
        "self_contact": (cost_self_contact, -0.1),
        "action_rate": (mdp.action_rate_l2, -0.01),
        "action_acceleration": (mdp.action_acc_l2, -0.005),
        "torque": (mdp.joint_torques_l2, -1e-5),
        "joint_limits": (mdp.joint_pos_limits, stage.limits),
    }
    cfg.rewards = {name: RewardTermCfg(func=func, weight=weight) for name, (func, weight) in rewards.items()}
    return cfg


def learner(env, stage, seed, iterations, log):
    cfg = unitree_g1_ppo_runner_cfg()
    cfg.seed, cfg.max_iterations, cfg.save_interval, cfg.logger = seed, iterations, 500, "tensorboard"
    cfg.algorithm.entropy_coef = stage.entropy
    wrapped = RslRlVecEnvWrapper(env, clip_actions=cfg.clip_actions)
    return wrapped, MjlabOnPolicyRunner(wrapped, asdict(cfg), log, env.device)


# ------------------------------------------------------------------------------------------- the test
@torch.inference_mode()
def roll_out(wrapped, policy, steps=400):
    """Every robot starts anew and gets up once.  Returns what a clip needs, per robot and control step, on the CPU."""
    env = wrapped.unwrapped
    wrapped.reset()
    seen, holds = wrapped.get_observations(), env.holds.clone().cpu()
    broken = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    kept = {key: [] for key in ("root", "bodies", "quat", "linear", "angular", "joints", "joint_speeds", "up")}
    for _ in range(steps - 1):
        d, origins = env.robot.data, env.scene.env_origins
        now = {"root": d.root_link_pos_w - origins, "bodies": d.body_link_pos_w[..., :2] - origins[:, None, :2],
               "quat": d.root_link_quat_w, "linear": d.root_link_lin_vel_w, "angular": d.root_link_ang_vel_w,
               "joints": d.joint_pos, "joint_speeds": d.joint_vel,
               "up": (upright(env) > 0.94) & (d.root_link_pos_w[:, 2] > 0.9 * env.stand_height)}
        for key, value in now.items():
            kept[key].append(value.clone().cpu())
        seen, _, done, _ = wrapped.step(policy(seen))
        broken |= done.bool()
    rolled = {key: torch.stack(values, 1) for key, values in kept.items()}
    rolled["up"][broken.cpu()] = False
    return {**rolled, "holds": holds, "joint_names": list(env.robot.joint_names)}


def judge(rolled):
    """Per robot: upright through the last second; also still in it; the last frame at which it was not upright."""
    up = rolled["up"]
    calm = ((rolled["linear"].norm(dim=2) < 0.15) & (rolled["angular"].norm(dim=2) < 0.5)
            & (rolled["joint_speeds"].abs().amax(2) < 1.0))[:, -SECOND:].all(1)
    stands = up[:, -SECOND:].all(1)
    last = up.shape[1] - 1 - (~up).float().flip(1).argmax(1)
    last = torch.where(up.all(1), -1, last)
    free = torch.where(rolled["holds"], HOLD, 0)                        # the frame from which it may move
    rose = stands & (last >= free)
    seconds = (last - free)[rose].float() / RATE
    print(f"TEST stands {stands.float().mean():.3f}, still too {(stands & calm).float().mean():.3f}"
          + (f", seconds to get up: median {seconds.median():.2f}, 90 % {seconds.quantile(0.9):.2f}" if len(seconds) else ""), flush=True)
    return stands, stands & calm, last


# ------------------------------------------------------------------------------------------- the clips
def gaps(points, boxes):
    """Plan distance of points (N, 2) to the outlines of boxes (K, versions, 10): (N, K, versions)."""
    d = points[:, None, None] - boxes[None, ..., :2]
    yaw = 2 * np.arctan2(boxes[..., 6], boxes[..., 3])
    c, s = np.cos(yaw), np.sin(yaw)
    q = np.abs(np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)) - boxes[..., 7:9] / 2
    return np.linalg.norm(q.clip(min=0), axis=-1)


def boxes_of(rng, files):
    boxes = np.load(files[rng.integers(len(files))])["terrain_boxes"].copy()
    return boxes if len(boxes) and boxes.shape[1] == 10 else None


def boxes_around(rng, files, path):
    """Boxes of an old clip, moved so that each keeps 1.5 m from the pelvis: the motion stays valid."""
    for _ in range(60):
        boxes = boxes_of(rng, files)
        if boxes is None:
            continue
        angle = rng.uniform(-np.pi, np.pi)
        place = path.mean(0) + rng.uniform(1.8, 3.5) * np.array([np.cos(angle), np.sin(angle)])
        boxes[..., :2] += place - boxes[rng.integers(len(boxes)), 0, :2]
        if gaps(path[::10], boxes).min() > 1.5:
            return boxes.astype(np.float32)
    return None


def boxes_beside(rng, files, bodies):
    """Boxes of an old clip, slid along a random direction until the nearest is 10 to 35 cm from the nearest body of the robot,
    over the whole motion and in every version of the terrain.  Returns the boxes and that distance."""
    points = bodies[::5].reshape(-1, 2)
    for _ in range(40):
        boxes = boxes_of(rng, files)
        if boxes is None:
            continue
        angle = rng.uniform(-np.pi, np.pi)
        way = np.array([np.cos(angle), np.sin(angle)])
        boxes[..., :2] += points.mean(0) - boxes[rng.integers(len(boxes)), 0, :2]
        for far in np.arange(0.3, 3.0, 0.1):
            moved = boxes.copy()
            moved[..., :2] += far * way
            gap = gaps(points, moved).min()
            if 0.10 <= gap <= 0.35:
                return moved.astype(np.float32), float(gap)
    return None, None


def violent(rolled, k, frames, limits):
    """Whether a motion is too fast, or too far beyond the soft joint limits, to be a reference."""
    joints = rolled["joints"][k, frames]
    beyond = torch.maximum(limits[:, 0] - joints, joints - limits[:, 1]).max()
    return bool(rolled["joint_speeds"][k, frames].abs().max() > 20 or rolled["linear"][k, frames].norm(dim=1).max() > 4
                or rolled["angular"][k, frames].norm(dim=1).max() > 10 or beyond > 0.25)


def write_clips(rolled, names, limits, stage, base, out, count, beside):
    """Cut the good motions and write them next to links to the clips of `base`."""
    stands, still, last = judge(rolled)
    rng, order = np.random.default_rng(0), [rolled["joint_names"].index(n) for n in names]
    furniture = [str(f) for f in sorted((base / "train").glob("*.npz"))]
    for part in ("train", "test"):
        (out / part).mkdir(parents=True)
        for file in sorted((base / part).glob("*.npz")):
            (out / part / file.name).symlink_to(file.resolve())
    made, dropped, with_boxes, distances = 0, 0, 0, []
    checked = stage is STAGES["still"]
    for k in torch.nonzero(still if checked else stands)[:, 0].tolist():
        begin = HOLD if rolled["holds"][k] else 20
        rising = int(last[k]) - begin                                   # frames until it is upright for good
        if made >= count or not 25 <= rising <= 225:
            continue
        frames = slice(begin, min(int(last[k]) + TAIL, rolled["up"].shape[1]))
        if checked and violent(rolled, k, frames, limits):
            dropped += 1
            continue
        root = rolled["root"][k, frames].numpy().copy()
        root[:, :2] -= root[0, :2]
        # Mostly told to stand; sometimes another direction while it rises, as the driver of a game may be asking for one.
        command = np.zeros((len(root), 15), np.float32)
        command[:rising, 0 if rng.random() < 0.7 else int(rng.choice(OTHER_COMMANDS))] = 1
        command[rising:, 0] = 1
        if beside and rng.random() < beside:
            boxes, gap = boxes_beside(rng, furniture, rolled["bodies"][k, frames].numpy() - rolled["root"][k, begin, :2].numpy())
            distances += [gap] if boxes is not None else []
        else:
            boxes = boxes_around(rng, furniture, root[:, :2]) if rng.random() < 0.6 else None
        with_boxes += boxes is not None
        np.savez(out / ("test" if made % 10 == 9 else "train") / f"getup__{made:04d}.npz",
                 fps=np.array([float(RATE)]), joint_names=np.array(names), root_pos_w=root,
                 root_quat_w=rolled["quat"][k, frames].numpy(), root_lin_vel_w=rolled["linear"][k, frames].numpy(),
                 root_ang_vel_w=rolled["angular"][k, frames].numpy(), joint_pos=rolled["joints"][k, frames][:, order].numpy(),
                 joint_vel=rolled["joint_speeds"][k, frames][:, order].numpy(), vel_cmd=command,
                 **({} if boxes is None else {"terrain_boxes": boxes}))
        made += 1
    print(f"CLIPS {made} written, {with_boxes} with boxes, {dropped} left out as too violent"
          + (f"; {len(distances)} beside furniture, median distance {np.median(distances):.2f} m" if distances else ""))


# ------------------------------------------------------------------------------------------- the two commands
def train(args, stage):
    stood = standing(args.data)
    cfg = settings(stage, args.robots, stage.varied)
    cfg.seed = args.seed
    env = GetUp(cfg, args.device, stage, stood, help_until=0.35 * args.iterations * STEPS_PER_ITERATION)
    os.makedirs(args.out, exist_ok=True)
    wrapped, runner = learner(env, stage, args.seed, args.iterations, str(args.out))
    if args.init:
        runner.load(str(args.init), map_location=args.device)
        runner.current_learning_iteration = 0
    for done in range(0, args.iterations, stage.test_every):
        runner.learn(num_learning_iterations=min(stage.test_every, args.iterations - done), init_at_random_ep_len=done == 0)
        env.helping = False
        judge(roll_out(wrapped, runner.get_inference_policy(device=args.device)))
        env.helping = stage.help > 0
        runner.save(str(args.out / f"at_{done + stage.test_every}.pt"))


def record(args, stage):
    out = args.data / args.out
    if out.exists():
        raise SystemExit(f"{out} exists")
    stood = standing(args.data)
    cfg = settings(stage, min(args.robots, 2048), varied=False)
    cfg.seed = args.seed
    cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations = 100, 50   # more exact than in training: these are references
    env = GetUp(cfg, args.device, stage, stood)
    env.helping = False
    wrapped, runner = learner(env, stage, 0, 1, None)
    runner.load(str(args.snapshot), map_location=args.device)
    rolled = roll_out(wrapped, runner.get_inference_policy(device=args.device))
    write_clips(rolled, stood[0], env.robot.data.soft_joint_pos_limits[0].cpu(), stage, args.data / args.base, out, args.count, args.beside)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("train", "record"))
    parser.add_argument("stage", choices=tuple(STAGES))
    parser.add_argument("snapshot", nargs="?", type=Path, help="for record")
    parser.add_argument("--data", type=Path, required=True, help="the folder of the clip sets")
    parser.add_argument("--out", type=Path, required=True, help="train: a folder for snapshots; record: the name of the new set")
    parser.add_argument("--robots", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--init", type=Path, help="train: a snapshot to go on from")
    parser.add_argument("--base", help="record: the set that the clips are added to")
    parser.add_argument("--count", type=int, default=900, help="record: the most clips to write")
    parser.add_argument("--beside", type=float, default=0.0, help="record: share of the clips beside furniture")
    args = parser.parse_args()
    if args.what == "record" and not (args.snapshot and args.base):
        parser.error("record needs a snapshot and --base")
    if args.what == "train" and args.stage == "still" and not args.init:
        parser.error("still goes on from a snapshot of rise: --init")
    {"train": train, "record": record}[args.what](args, STAGES[args.stage])


if __name__ == "__main__":
    main()
