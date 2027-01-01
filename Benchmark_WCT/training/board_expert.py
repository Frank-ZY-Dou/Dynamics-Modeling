#!/usr/bin/env python3
"""An expert that runs over a wide platform without stopping, and the clips of its motions.

    python training/board_expert.py train STAGE --data DATA --base SET --out DIR [--init SNAPSHOT] [--iterations N]
    python training/board_expert.py record SNAPSHOT --data DATA --base SET --out NAME [--count 800] [--closed]

PHP's climbs end in a crouch on top, and the fastest of them takes seconds on a platform of 1 m.  This expert is trained with PPO
without a reference motion, like that of getup_expert.py, on which it is built.  It knows the true state of the robot and of the
platform, so it is no policy for the game: only its motions are used.

The platform begins at x = 0 and the robot comes from -x.  An episode of 4 s begins in one of four ways: running up to the platform,
on the way up, running on it, or running off it; the first and the last two in frames of the running clips of SET, the second in
frames of its clips near58f200*.  Nothing tells the robot how to get up.  The reward is for speed along the way until it is past the
platform and for standing upright and still from then on, which is worth more per second, so a short time pays.

train    The stages, each of which goes on from a snapshot of the one before:

    begin     platforms of 0.50 to 0.68 m, 0.9 to 1.7 m deep and 10 cm thick
    grow      those that it runs up to begin at 0.12 m and grow by 2 cm whenever it gets over 70 % of them.  In every stage they
              do so, and shrink when it gets over less than 35 %, but the others begin near full height
    motors    at full height again
    high      up to 0.82 m, and from 0.35 m deep
    slow      a cost above 2.8 m/s and on sudden pushes along the way
    slower    the same above 2.4 m/s, four times as strong, and half the cost of time
    thin      boards of 18 mm.  Until here they are thicker, because a foot that lands fast goes through a thin one
    calm      a cost on turning faster than 6 rad/s, and stronger ones on fast joints and on joints near their limits

record   Every robot runs up once, from a frame of a run-up in SET.  A motion is kept if the robot gets over, stands still, and stays
         within the limits listed at `too_much`, with a bound on the clips from one source and on those of one height and length of
         run-up.  A clip is: standing and the start of the run from the source clip, the rest as it was simulated.  It is written to
         DATA/NAME, as near58frun__*, or with --closed near58frunc__* over platforms closed down to the floor, for
         `make_clips.py --moves DATA/NAME --sprints`

DATA also has to hold the set wct_moves, for the standing pose, and SET the clips locomotion__* and near58f200__*.
Runs in the environment of Super Visual Mimic's repository, on a GPU.
"""
import argparse
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from supervisualmimic.terrain.obstacles import box_entity_cfgs, place_boxes, prepare_box_fields

import getup_expert as getup

STEPS, RUN = 200, 6                                # control steps of an episode; SVM's command to run
LOWEST, DEEPEST, WIDTH, BOARD = 0.50, 1.7, 3.0, 0.018       # metres
RUN_UP, WAY_UP, ON_TOP, WAY_OFF, NOT_COUNTED = 0, 1, 2, 3, 9          # how an episode begins
SHARES = (0.45, 0.25, 0.15, 0.15)
KEYS = {"root_pos_w": "root", "root_quat_w": "quat", "root_lin_vel_w": "linear", "root_ang_vel_w": "angular",
        "joint_pos": "joints", "joint_vel": "joint_speeds"}
# Groups of SET with a run-up from standing, for `record`.
SOURCES = ("near58f200", "near58fdeep200", "near58fdeep170", "near94r", "near76r", "go", "near58w", "nearhurdle", "nearstepr", "locomotion")


@dataclass(frozen=True)
class Stage:
    seed: int
    level: float                  # metres: the height of the platforms that it runs up to at first, at most
    highest: float = 0.68         # metres
    shallowest: float = 0.9
    thickness: float = 0.10
    time: float = 4.0             # weights of costs: of every second until it is past the platform
    fastest: float = 9.0          # metres per second that cost nothing
    gentle: float = 0.0           # of what is beyond that, and of sudden pushes
    turning: float = 0.0
    joint_speed: float = 0.1
    joint_limits: float = 6.0
    test_every: int = 250


GROW = Stage(seed=2, level=0.12, test_every=100)
HIGH = Stage(seed=4, level=0.68, highest=0.82, shallowest=0.35)
SLOWER = replace(HIGH, seed=6, level=0.82, fastest=2.4, gentle=4.0, time=2.0)
THIN = replace(SLOWER, seed=8, thickness=BOARD)
STAGES = {"begin": Stage(seed=1, level=0.68, test_every=500), "grow": GROW, "motors": Stage(seed=3, level=0.68), "high": HIGH,
          "slow": replace(HIGH, seed=5, level=0.82, fastest=2.8, gentle=1.0), "slower": SLOWER, "thin": THIN,
          "calm": replace(THIN, seed=11, turning=6.0, joint_speed=0.2, joint_limits=20.0)}


# ------------------------------------------------------------------------------------------- frames to begin in
def turn_quat(quat, angle):
    """Quaternions (N, 4) turned about the vertical by angles (N)."""
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    w, x, y, z = quat.T
    return np.stack([c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w], 1)


def turn(vectors, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * vectors[:, 0] - s * vectors[:, 1], s * vectors[:, 0] + c * vectors[:, 1], vectors[:, 2]], 1)


def heading(quat):
    w, x, y, z = quat.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y ** 2 + z ** 2))


def turned(clip, frames, angle):
    """These frames of a clip, turned about the vertical by angles, one per frame."""
    out = {}
    for key in KEYS:
        values = clip[key][frames]
        out[key] = turn_quat(values, angle) if key == "root_quat_w" else turn(values, angle) if key.startswith("root") else values
    return out


def upright_run(clip):
    """Frames of a steady run: fast, at the height of a run, and hardly turning."""
    speed, z = np.linalg.norm(clip["root_lin_vel_w"][:, :2], axis=1), clip["root_pos_w"][:, 2]
    return (speed > 1.5) & (z > 0.62) & (z < 0.9) & (np.abs(clip["root_ang_vel_w"][:, 2]) < 1.5)


def straight(clip, frames):
    """Those frames, turned so that each runs along +x."""
    velocity = clip["root_lin_vel_w"][frames]
    return turned(clip, frames, -np.arctan2(velocity[:, 1], velocity[:, 0]))


def running(folder):
    parts = []
    for file in sorted(folder.glob("locomotion__*.npz")):
        clip = np.load(file)
        frames = np.flatnonzero((clip["vel_cmd"].argmax(1) == RUN) & upright_run(clip))[::3]
        if len(frames):
            parts.append(straight(clip, frames))
    return parts


def way_up(folder):
    """Frames of climbing up, seen from the front edge of the platform, and the height of its top."""
    parts, tops = [], []
    for file in sorted(folder.glob("near58f200__*.npz")):
        clip = np.load(file)
        boxes, root = clip["terrain_boxes"][:, 0], clip["root_pos_w"]
        top = boxes[:, 2] + boxes[:, 9] / 2
        boxes = boxes[(boxes[:, 2] > -100) & (boxes[:, 7:9].min(1) > 0.3) & (np.abs(top - 0.585) < 0.04)]
        if not len(boxes):
            continue
        box = boxes[0]
        away, yaw = root - np.array([*box[:2], 0]), 2 * math.atan2(box[6], box[3])
        seen = turn(away, np.full(len(root), -yaw))
        inside = (np.abs(seen[:, :2]) < box[7:9] / 2).all(1)
        if not inside.any():
            continue
        t = int(np.argmax(inside))
        way = seen[min(t + 50, len(root) - 1), :2] - seen[max(t - 25, 0), :2]
        axis = int(np.abs(way).argmax())                                        # it crosses along this axis of the box
        side = (0 if way[0] > 0 else math.pi) if axis == 0 else math.pi / 2 * np.sign(way[1])
        angle = -yaw - side
        seen, front = turn(away, np.full(len(root), angle)), -box[7 + axis] / 2
        frames = np.arange(max(t - 20, 0), min(t + 70, len(root)))
        frames = frames[(seen[frames, 0] - front > -0.6) & (seen[frames, 0] - front < 0.8)]
        frames = frames[turn(clip["root_lin_vel_w"][frames], np.full(len(frames), angle))[:, 0] > 0.3][::2]
        if len(frames) < 5:
            continue
        part = turned(clip, frames, np.full(len(frames), angle))
        part["root_pos_w"] = seen[frames] - np.array([front, 0, 0])
        part["root_pos_w"][:, 1] -= part["root_pos_w"][0, 1]
        parts.append(part)
        tops += [box[2] + box[9] / 2] * len(frames)
    return parts, tops


def run_ups(folder):
    """Frames of a run from standing, before the robot is within 0.5 m of a box; for each its clip, the frame at which that run
    begins, its own number and the metres run so far."""
    parts, sources, metres = [], [], []
    for group in SOURCES:
        for file in sorted(folder.glob(f"{group}__*.npz")):
            clip = np.load(file)
            command, root = clip["vel_cmd"].argmax(1), clip["root_pos_w"]
            starts = np.flatnonzero((command[1:] == RUN) & (command[:-1] == 0)) + 1
            if not len(starts):
                continue
            begin = int(starts[0])
            end = begin + int(np.argmax(np.r_[command[begin:] != RUN, True]))
            frames = np.arange(begin, min(end, len(root)))
            far = np.linalg.norm(root[frames, :2] - root[begin, :2], axis=1)
            good = (far > 0.2) & (far < 3.0) & upright_run(clip)[frames]
            if "terrain_boxes" in clip.files:
                boxes = clip["terrain_boxes"][:, 8]
                boxes = boxes[boxes[:, 2] > -100]
                if len(boxes):
                    near = getup.gaps(root[frames, :2], boxes[:, None])[..., 0].min(1) < 0.5
                    good &= np.cumsum(near) == 0
            frames, far = frames[good][::2], far[good][::2]
            if len(frames):
                parts.append(straight(clip, frames))
                sources += [(file, begin, int(t)) for t in frames]
                metres += far.tolist()
    return parts, sources, np.array(metres)


class Starts:
    def __init__(self, folder, names, device):
        self.names, self.device = names, device
        up, tops = way_up(folder)
        self.run, self.up = self.tensors(running(folder)), self.tensors(up)
        self.tops = torch.tensor(tops, dtype=torch.float, device=device)
        print(f"frames to begin in: {len(self.run['joint_pos'])} running, {len(tops)} on the way up", flush=True)

    def tensors(self, parts):
        return {key: torch.tensor(np.concatenate([p[key] for p in parts]), dtype=torch.float, device=self.device) for key in KEYS}

    def from_run_ups(self, folder, draws=20000):
        """Begin in run-ups instead, all lengths alike, those shorter than 1 m four times as often."""
        parts, sources, metres = run_ups(folder)
        length = np.clip(((metres - 0.2) / 0.4).astype(int), 0, 6)
        weight = 1 / np.bincount(length, minlength=7)[length] * np.where(metres < 1.0, 4.0, 1.0)
        drawn = np.random.default_rng(1).choice(len(metres), draws, p=weight / weight.sum())
        self.run = {key: values[torch.tensor(drawn, device=self.device)] for key, values in self.tensors(parts).items()}
        self.sources, self.metres = [sources[i] for i in drawn], metres[drawn]
        print(f"{len(metres)} frames of run-ups from {len({s[0] for s in sources})} clips", flush=True)


# ------------------------------------------------------------------------------------------- the task
class RunOver(getup.GetUp):
    def __init__(self, cfg, device, stage, stood, starts, closed=False):
        n = cfg.scene.num_envs
        self.course, self.starts, self.closed = stage, starts, closed
        self.shares, self.level, self.growing = SHARES, stage.level, True
        self.tried = self.crossed = 0
        self.platform = torch.zeros(n, 2, device=device)                        # depth and height of the top
        self.kind = torch.full((n,), NOT_COUNTED, device=device)
        self.arrived = torch.zeros(n, dtype=torch.bool, device=device)          # it is past the platform, upright
        self.picked = torch.zeros(n, dtype=torch.long, device=device)           # the frame of starts.run in which it began
        super().__init__(cfg, device, getup.STAGES["still"], stood)
        self.motor_speeds = motor_speeds(self.robot.joint_names).to(device)

    def place(self):
        """Of the pelvis, from the middle of the front edge."""
        return self.robot.data.root_link_pos_w - self.scene.env_origins

    def past(self):
        return self.place()[:, 0] > self.platform[:, 0] + 0.35

    def ground(self):
        x = self.place()[:, 0]
        return torch.where((x > -0.02) & (x < self.platform[:, 0] + 0.02), self.platform[:, 1], 0.0)

    def grow(self, e):
        """Higher platforms for the run-ups once it gets over most of them, lower ones if it hardly does."""
        counted = (self.kind[e] == RUN_UP) & (self.episode_length_buf[e] > 0)
        self.tried += int(counted.sum())
        self.crossed += int((counted & self.arrived[e]).sum())
        if self.tried < 6000:
            return
        share = self.crossed / self.tried
        if share > 0.7:
            self.level = min(self.course.highest, self.level + 0.02)
        elif share < 0.35:
            self.level = max(0.10, self.level - 0.02)
        print(f"LEVEL {self.level:.2f} m, over {share:.2f}", flush=True)
        self.tried = self.crossed = 0


def start(env, env_ids):
    e = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    n, stage, starts = len(e), env.course, env.starts

    def draw(least, most):
        return least + (most - least) * torch.rand(n, device=env.device)
    if env.growing:
        env.grow(e)
    kind = torch.multinomial(torch.tensor(env.shares, device=env.device), n, replacement=True)
    depth, height = draw(stage.shallowest, DEEPEST), draw(LOWEST, stage.highest)
    if env.growing:
        height = torch.where(kind == RUN_UP, draw(min(0.5, max(0.08, env.level - 0.2)), env.level), height)
    i = torch.randint(len(starts.run["joint_pos"]), (n,), device=env.device)
    j = torch.randint(len(starts.tops), (n,), device=env.device)
    up = kind == WAY_UP
    now = {key: torch.where(up[:, None], starts.up[key][j], starts.run[key][i]) for key in KEYS}
    height = torch.where(up, starts.tops[j], height)
    pos = now["root_pos_w"].clone()
    before, on_top = draw(-1.5, -0.45), 0.25 + (depth - 0.35) * torch.rand(n, device=env.device)
    x = torch.where(kind == RUN_UP, before, torch.where(kind == ON_TOP, on_top, depth + draw(-0.1, 0.15)))
    pos[:, 0] = torch.where(up, pos[:, 0], x)
    pos[:, 1] = torch.where(up, pos[:, 1], 0.0) + draw(-0.3, 0.3)
    pos[:, 2] += torch.where(kind >= ON_TOP, height, 0.0) + 0.01
    yaw = torch.where(up, 0.0, draw(-0.15, 0.15))
    c, s, ch, sh = yaw.cos(), yaw.sin(), (yaw / 2).cos(), (yaw / 2).sin()

    def turned_by_yaw(v):
        return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)
    qw, qx, qy, qz = now["root_quat_w"].T
    quat = torch.stack([ch * qw - sh * qz, ch * qx - sh * qy, ch * qy + sh * qx, ch * qz + sh * qw], 1)
    env.platform[e] = torch.stack([depth, height], 1)
    env.kind[e], env.arrived[e], env.picked[e] = kind, False, i
    thickness = height if env.closed else torch.full_like(height, stage.thickness)
    box = torch.zeros(n, 1, 10, device=env.device)
    box[:, 0, 0], box[:, 0, 2], box[:, 0, 3] = depth / 2, height - thickness / 2, 1
    box[:, 0, 7], box[:, 0, 8], box[:, 0, 9] = depth, WIDTH, thickness
    place_boxes(env, [env.scene["box_00"]], e, box)
    order = [starts.names.index(name) for name in env.robot.joint_names]
    env.robot.write_root_link_pose_to_sim(torch.cat([pos + env.scene.env_origins[e], quat], 1), env_ids=e)
    velocity = torch.cat([turned_by_yaw(now["root_lin_vel_w"]), turned_by_yaw(now["root_ang_vel_w"])], 1)
    env.robot.write_root_link_velocity_to_sim(velocity, env_ids=e)
    env.robot.write_joint_state_to_sim(now["joint_pos"][:, order], now["joint_vel"][:, order], env_ids=e)


def motor_speeds(names):
    """The speed limits of the robot's motors, in radians per second (mjlab's g1_constants.py)."""
    def limit(name):
        if "knee" in name or "hip_roll" in name:
            return 20.0
        if "hip" in name or name == "waist_yaw_joint":
            return 32.0
        return 22.0 if "wrist_pitch" in name or "wrist_yaw" in name else 37.0
    return torch.tensor([limit(name) for name in names])


def ahead(env):
    """1 if the robot faces along the way."""
    quat = env.robot.data.root_link_quat_w
    return 1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2)


def reward_way(env):
    return torch.where(env.past(), 1.0, (env.robot.data.root_link_lin_vel_w[:, 0] / 2.5).clamp(-1, 1))


def reward_there(env):
    past = env.past()
    env.arrived = past & (getup.upright(env) > 0.8)                             # noted here: at a reset the state is gone
    return past.float() * (0.4 * getup.reward_upright(env) + 0.6 * (getup.reward_pose(env) + getup.reward_still(env)))


def cost_time(env):
    return ((env.place()[:, 0] > -0.45) & ~env.past()).float()


def cost_speed(env):
    return ((env.robot.data.root_link_lin_vel_w[:, 0] - env.course.fastest).clamp(min=0) ** 2).clamp(max=4)


def cost_push(env):
    """Of changing the speed along the way by more than 6 m/s2, about as much as a run does within a step."""
    speed = env.robot.data.root_link_lin_vel_w[:, 0].clone()
    before = getattr(env, "speed_before", speed)
    env.speed_before = speed
    change = torch.where(env.episode_length_buf <= 1, 0.0, ((speed - before) * getup.RATE).abs())
    return ((change - 6.0).clamp(min=0) / 10).clamp(max=3)


def cost_turning(env):
    return ((env.robot.data.root_link_ang_vel_w.norm(dim=1) - 6.0).clamp(min=0) ** 2 / 10).clamp(max=12)


def cost_aside(env):
    return env.place()[:, 1].abs().clamp(max=1.0)


def cost_beyond(env):
    return (env.place()[:, 0] - env.platform[:, 0] - 1.3).clamp(0, 2)


def cost_joint_speed(env):
    return ((env.robot.data.joint_vel.abs() - 0.85 * env.motor_speeds).clamp(min=0) ** 2).sum(1).clamp(max=1500)


def fallen(env):
    place, up = env.place(), getup.upright(env)
    over = (place[:, 0] > 0.05) & (place[:, 0] < env.platform[:, 0] - 0.05)
    down = torch.where(over, (place[:, 2] - env.ground() < 0.16) | (up < -0.3), (place[:, 2] < 0.38) | (up < -0.1))
    return down | (place[:, 1].abs() > 1.45)


def observe_platform(env):
    place, quat = env.place(), env.robot.data.root_link_quat_w
    sideways = 2 * (quat[:, 1] * quat[:, 2] + quat[:, 0] * quat[:, 3])
    return torch.stack([place[:, 0].clamp(-2, 3), (env.platform[:, 0] - place[:, 0]).clamp(-2, 3), place[:, 1], env.platform[:, 1],
                        place[:, 2] - env.ground(), ahead(env), sideways, env.past().float()], 1)


def settings(stage, robots, varied, seed):
    cfg = getup.settings(getup.STAGES["still"], robots, varied)
    cfg.seed, cfg.episode_length_s = seed, STEPS / getup.RATE + 0.02
    cfg.scene.entities = {"robot": cfg.scene.entities["robot"], **box_entity_cfgs(1)}
    terms = {"state": ObservationTermCfg(func=getup.observe), "platform": ObservationTermCfg(func=observe_platform)}
    cfg.observations = {group: ObservationGroupCfg(terms=dict(terms), concatenate_terms=True, enable_corruption=False)
                        for group in ("actor", "critic")}
    cfg.events = {"boxes": EventTermCfg(func=prepare_box_fields, mode="startup"), **cfg.events}
    cfg.events["start"].func = start
    cfg.terminations["fallen"] = TerminationTermCfg(func=fallen)
    rewards = {
        "way": (reward_way, 4.0),
        "there": (reward_there, 6.0),
        "ahead": (ahead, 0.5),
        "time": (cost_time, -stage.time),
        "speed": (cost_speed, -4 * stage.gentle),
        "turning": (cost_turning, -stage.turning),
        "push": (cost_push, -2 * stage.gentle),
        "aside": (cost_aside, -1.0),
        "beyond": (cost_beyond, -2.0),
        "fallen": (mdp.is_terminated, -250.0),
        "joint_speed": (cost_joint_speed, -stage.joint_speed),
        "self_contact": (getup.cost_self_contact, -0.1),
        "action_rate": (mdp.action_rate_l2, -0.01),
        "action_acceleration": (mdp.action_acc_l2, -0.005),
        "torque": (mdp.joint_torques_l2, -1e-5),
        "joint_limits": (mdp.joint_pos_limits, -stage.joint_limits),
    }
    cfg.rewards = {name: RewardTermCfg(func=func, weight=weight) for name, (func, weight) in rewards.items()}
    return cfg


def learner(env, seed, iterations, log):
    return getup.learner(env, replace(getup.STAGES["still"], entropy=0.005), seed, iterations, log)


# ------------------------------------------------------------------------------------------- the test
@torch.inference_mode()
def run_once(wrapped, policy):
    """Every robot runs up to its platform once.  Returns the motions, on the CPU."""
    env = wrapped.unwrapped
    env.shares, env.growing = (1.0, 0.0, 0.0, 0.0), False
    wrapped.reset()
    env.shares = SHARES
    seen, broken = wrapped.get_observations(), torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    platform, picked, feet = env.platform.clone().cpu(), env.picked.clone().cpu(), env.robot.find_bodies(".*ankle_roll_link")[0]
    kept = {key: [] for key in (*KEYS.values(), "up", "feet")}
    for _ in range(STEPS - 2):
        d = env.robot.data
        now = {"root": env.place(), "quat": d.root_link_quat_w, "linear": d.root_link_lin_vel_w, "angular": d.root_link_ang_vel_w,
               "joints": d.joint_pos, "joint_speeds": d.joint_vel, "up": getup.upright(env),
               "feet": d.body_link_pos_w[:, feet] - env.scene.env_origins[:, None]}
        for key, value in now.items():
            kept[key].append(value.clone().cpu())
        seen, _, done, _ = wrapped.step(policy(seen))
        broken |= done.bool()
    env.growing = True
    env.kind[:] = NOT_COUNTED
    wrapped.reset()
    return {**{key: torch.stack(values, 1) for key, values in kept.items()}, "broken": broken.cpu(), "platform": platform,
            "picked": picked, "joint_names": list(env.robot.joint_names), "stand_height": env.stand_height}


def judge(rolled):
    """Per robot: over the platform and upright through the last half second; also still in it.  Prints how fast."""
    x, z, up = rolled["root"][..., 0], rolled["root"][..., 2], rolled["up"]
    depth, height = rolled["platform"].T
    over = (~rolled["broken"] & (x[:, -25:].amin(1) > depth + 0.25) & (up[:, -25:].amin(1) > 0.85)
            & (z[:, -25:].amin(1) > 0.88 * rolled["stand_height"]))
    still = over & (rolled["linear"][:, -25:].norm(dim=2).amax(1) < 0.3)

    def first(condition):
        return condition.float().argmax(1)
    rolled["left"] = first(x > depth[:, None] + 0.06)                           # the frame at which it is off the platform
    seconds = (rolled["left"] - first(x > -0.06)).float() / getup.RATE
    share = (rolled["joint_speeds"].abs() / motor_speeds(rolled["joint_names"])).amax(2).amax(1)
    text = f"TEST over and upright {over.float().mean():.3f}, still too {still.float().mean():.3f}"
    if over.any():
        text += (f"; seconds over the platform: median {seconds[over].median():.2f}, 90 % {seconds[over].quantile(0.9):.2f}; "
                 f"joints within their motors' speed: {(share[over] <= 1).float().mean():.2f}; by height")
        for low in np.arange(LOWEST, float(height.max()), 0.06):
            these = (height >= low) & (height < low + 0.06)
            text += f" {low:.2f}: {over[these].float().mean():.2f}"
    print(text, flush=True)
    return over, still


# ------------------------------------------------------------------------------------------- the clips
def too_much(rolled, k, frames, limits, width):
    """Why a motion is no reference, or None."""
    depth, height = (float(v) for v in rolled["platform"][k])
    x, y, z = rolled["root"][k].numpy().T
    speed, joints = rolled["linear"][k, :, 0].numpy(), rolled["joints"][k, frames]
    above, near = (x > 0.05) & (x < depth - 0.05), (x[frames] > -0.3) & (x[frames] < depth + 0.3)
    feet = rolled["feet"][k]
    under = (feet[..., 0] > 0.03) & (feet[..., 0] < depth - 0.03) & (feet[..., 2] < height - 0.03)
    if bool(under.any()) or not above.any() or (z[above] - height).max() < 0.42:
        return "through the platform"
    if (rolled["joint_speeds"][k, frames].abs() / motor_speeds(rolled["joint_names"])).max() > 1:
        return "faster than a motor"
    edge = max(int((x > 0).argmax()), 12)
    gained = max(speed[edge - b] - speed[max(edge - b - 10, 0)] for b in range(0, min(20, edge), 2))
    if gained > 1.1 or speed[edge] > 2.95:                                      # metres per second, within 0.2 s and at the edge
        return "a leap"
    if torch.maximum(limits[:, 0] - joints, joints - limits[:, 1]).max() > 0.25:
        return "beyond a joint's range"
    if np.abs(y[frames][near]).max() > width / 2 - 0.3:
        return "aside"
    return None


def write_clip(path, rolled, k, frames, source, names, width, before, closed):
    """The source clip from `before` frames before its run begins, turned and moved to meet the simulated motion, and that motion."""
    file, begin, met = source
    old, order = np.load(file), [rolled["joint_names"].index(n) for n in names]
    first = max(0, begin - before)
    angle = heading(rolled["quat"][k, :1].numpy()) - heading(old["root_quat_w"][met:met + 1])
    part = turned(old, np.arange(first, met), np.repeat(angle, met - first))
    here = (old["root_pos_w"][first:met] - old["root_pos_w"][met] * np.array([1, 1, 0])).astype(float)
    part["root_pos_w"] = turn(here, np.repeat(angle, met - first)) + np.array([*rolled["root"][k, 0, :2].numpy(), 0])
    last = np.arange(met - first) - (met - first) + 16                         # the simulated motion begins 1 cm higher
    part["root_pos_w"][:, 2] += 0.01 * np.clip(last / 15, 0, 1)
    part["root_lin_vel_w"] = part["root_lin_vel_w"] + np.array([0, 0, 1.0]) * (0.01 * getup.RATE / 15 * (last >= 1))[:, None]
    clip = {}
    for key, name in KEYS.items():
        values = rolled[name][k, frames].numpy()
        clip[key] = np.concatenate([part[key], values[:, order] if name in ("joints", "joint_speeds") else values]).astype(np.float32)
    depth, height = (float(v) for v in rolled["platform"][k])
    off = int(rolled["left"][k])
    slow = ((rolled["root"][k, off:frames.stop, 0] > depth + 0.5) | (rolled["linear"][k, off:frames.stop, 0] < 0.8)).numpy()
    stop = met - first + off + (int(slow.argmax()) if slow.any() else len(slow) - 1)
    command = np.zeros((len(clip["joint_pos"]), 15), np.float32)
    command[:begin - first, 0], command[begin - first:stop, RUN], command[stop:, 0] = 1, 1, 1
    half = 2 ** -0.5                                                            # a box is long along its own x: across the way
    box = np.array([depth / 2, 0, height / 2, half, 0, 0, half, width, depth, height], np.float32)
    np.savez(path, fps=np.array([float(getup.RATE)]), joint_names=np.array(names), vel_cmd=command,
             terrain_boxes=np.tile(box, (1, 10, 1)), **clip)


def write_clips(rolled, still, starts, limits, out, count, closed):
    rng, made, dropped, by_source, by_class = np.random.default_rng(0), 0, {}, {}, {}
    out.mkdir(parents=True)
    for k in rng.permutation(np.flatnonzero(still.numpy())):
        if made >= count:
            break
        depth, height = (float(v) for v in rolled["platform"][k])
        frames = slice(0, min(int(rolled["left"][k]) + 75, rolled["root"].shape[1]))
        x, y = rolled["root"][k, frames, :2].numpy().T
        near = (x > -0.3) & (x < depth + 0.3)
        width = max(float(rng.uniform(0.75, 2.8)), min(2 * (np.abs(y[near]).max() + 0.31), 1.6))
        source, run_up = starts.sources[int(rolled["picked"][k])], starts.metres[int(rolled["picked"][k])] - x[0]
        kind = (min(3, int((height - LOWEST) / 0.08)), int(np.digitize(run_up, (1.3, 1.9, 2.8))))
        why = too_much(rolled, k, frames, limits, width)
        if why is None and by_source.get(source[0], 0) >= max(2, count // 8):
            why = "enough of its source"
        if why is None and rolled["angular"][k, frames].norm(dim=1).max() > 10:
            why = "turns too fast"
        if why is None and run_up > 3.9:
            why = "a long run-up"
        if why is None and by_class.get(kind, 0) >= max(1, count // 16):
            why = "enough of its height and run-up"
        if why is not None:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        by_source[source[0]], by_class[kind] = by_source.get(source[0], 0) + 1, by_class.get(kind, 0) + 1
        name = f"near58frun{'c' if closed else ''}__{made:03d}.npz"
        write_clip(out / name, rolled, k, frames, source, starts.names, width, int(rng.integers(20, 45)), closed)
        made += 1
    print(f"CLIPS {made} written, from {len(by_source)} source clips; left out: {dropped}")


# ------------------------------------------------------------------------------------------- the two commands
def prepare(args, stage, robots, varied, seed, exact=False, closed=False):
    folder, stood = args.data / args.base / "train", getup.standing(args.data)
    cfg = settings(stage, robots, varied, seed)
    if exact:
        cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations = 100, 50      # as in getup_expert.py: these are references
    starts = Starts(folder, stood[0], args.device)
    return RunOver(cfg, args.device, stage, stood, starts, closed), folder


def train(args):
    stage = STAGES[args.what_from]
    seed = stage.seed if args.seed is None else args.seed
    env, _ = prepare(args, stage, args.robots, varied=True, seed=seed)
    os.makedirs(args.out, exist_ok=True)
    wrapped, runner = learner(env, seed, args.iterations, str(args.out))
    if args.init:
        runner.load(str(args.init), map_location=args.device)
        runner.current_learning_iteration = 0
    for done in range(0, args.iterations, stage.test_every):
        # Random episode lengths every time: after a test the robots must not all be in step.
        runner.learn(num_learning_iterations=min(stage.test_every, args.iterations - done), init_at_random_ep_len=True)
        judge(run_once(wrapped, runner.get_inference_policy(device=args.device)))
        runner.save(str(args.out / f"at_{min(done + stage.test_every, args.iterations)}.pt"))


def record(args):
    out = args.data / args.out
    if out.exists():
        raise SystemExit(f"{out} exists")
    env, folder = prepare(args, STAGES["calm"], args.robots, varied=False, seed=args.seed or 0, exact=True, closed=args.closed)
    env.starts.from_run_ups(folder)
    wrapped, runner = learner(env, 0, 1, None)
    runner.load(str(args.what_from), map_location=args.device)
    rolled = run_once(wrapped, runner.get_inference_policy(device=args.device))
    _, still = judge(rolled)
    write_clips(rolled, still, env.starts, env.robot.data.soft_joint_pos_limits[0].cpu(), out, args.count, args.closed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("train", "record"))
    parser.add_argument("what_from", metavar="STAGE or SNAPSHOT", help=f"train: {', '.join(STAGES)}; record: a snapshot")
    parser.add_argument("--data", type=Path, required=True, help="the folder of the clip sets")
    parser.add_argument("--base", required=True, help="the set with the clips to begin in")
    parser.add_argument("--out", type=Path, required=True, help="train: a folder for snapshots; record: the name of the new folder")
    parser.add_argument("--robots", type=int, default=4096)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, help="train: instead of the stage's own")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--init", type=Path, help="train: a snapshot of the stage before")
    parser.add_argument("--count", type=int, default=800, help="record: the most clips to write")
    parser.add_argument("--closed", action="store_true", help="record: platforms closed down to the floor")
    args = parser.parse_args()
    if args.what == "train" and args.what_from not in STAGES:
        parser.error(f"the stages are {', '.join(STAGES)}")
    if args.what == "train" and args.what_from != "begin" and not args.init:
        parser.error(f"{args.what_from} goes on from a snapshot of the stage before: --init")
    {"train": train, "record": record}[args.what](args)


if __name__ == "__main__":
    main()
