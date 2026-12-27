#!/usr/bin/env python3
"""`train_wct.py robust` with more practice of the run-up to a platform.

    python training/train_runups.py [--starts] [--share S] [--thin S] [--low-share S] [--ema D] [flags of svm train]

  --starts       resets on a floor run-up are displaced by what the driver of a game leaves: up to 0.15 m along the
                 way, 0.35 m aside and 0.3 rad (humanoid/navigate.py: AT_MARK, OFF_MARK, TRUE)
  --share S      at least this share of all resets, and at most 0.40, goes to run-up frames
  --thin S       this share of the low decks (top at 0.25 to 0.40 m) of all clips becomes an open board of 18 mm, as the
                 arena has them; the top stays where it was
  --low-share S  at least this share of all resets, before --share is applied, goes to frames within 0.6 m of a low deck
  --ema D        keep a running mean of the policy's weights with decay D per update; snapshots hold it as actor.pt and
                 the last weights as actor_raw.pt

The method, the networks, the rewards and the learning rates are Super Visual Mimic's.  Runs in the environment of its
repository and changes nothing there.
"""

import sys
from dataclasses import dataclass, fields
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from supervisualmimic.scripts import train
from supervisualmimic.terrain.command import TerrainMotionCommand, TerrainMotionCommandCfg
import train_wct

NEAR, STAND_FRAMES = 0.9, 25  # metres to the box where a run-up ends; frames of standing before it that count
ORIGINAL = 8  # the version of a clip's terrain that make_clips.py leaves as it was


def gap(xy, b):
    """Plan distance (..., boxes) of points (..., 2) to the outlines of boxes (..., boxes, 10)."""
    d = xy[..., None, :] - b[..., :2]
    yaw = 2 * torch.atan2(b[..., 6], b[..., 3])
    c, s = yaw.cos(), yaw.sin()
    q = torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1).abs() - b[..., 7:9] / 2
    return q.clamp(min=0).norm(dim=-1)


class RunupCommand(TerrainMotionCommand):
    """SVM's motion command, which also knows the run-up frames and the low decks of the clips."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.low_decks()
        n, ends = self.motion.time_step_total, self.motion.motion_ends.tolist()
        self.left = torch.zeros(n, device=self.device)  # metres to the box; 0: not a run-up frame
        self.way = torch.zeros(n, 2, device=self.device)  # unit vector of the run-up
        table, clips = self.terrain_table.view(len(ends), self.num_variants, -1, 10), 0
        for k, (lo, hi) in enumerate(zip([0, *ends[:-1]], ends)):
            b = table[k, min(ORIGINAL, self.num_variants - 1)]
            b = b[(b[:, 2] > -100) & (b[:, 2] + b[:, 9] / 2 >= 0.25)]
            if not len(b):
                continue
            xy, cmd = self.motion.root_pos_w[lo:hi, :2], self.direction[lo:hi].argmax(1)
            g = gap(xy, b.expand(hi - lo, -1, -1))
            hit = (g < 0.30).any(1).nonzero()
            if not len(hit):
                continue
            t = int(hit[0])
            d = g[:t, int(g[t].argmin())]
            straight = (cmd[:t] == 1) | (cmd[:t] == 6)
            other = (~straight).nonzero()
            go = int(other[-1]) + 1 if len(other) else 0  # the last straight leg before the box
            if t - go < 10:
                continue
            f = max(go - STAND_FRAMES, 0)
            f = f if bool((cmd[f:go] == 0).all()) else go
            w = xy[t] - xy[go]
            keep = torch.arange(f, t, device=self.device)
            keep = keep[d[f:t] >= NEAR]
            if not len(keep) or w.norm() < 0.3:
                continue
            self.left[lo + keep] = d[keep]
            self.way[lo + keep] = w / w.norm()
            clips += 1
        on = (self.left > 0).float()
        frames = torch.arange(n, device=self.device)
        self.practice = torch.zeros(self.bin_count, device=self.device).scatter_add_(0, frames * self.bin_count // n, on)
        self.practice /= self.practice.sum().clamp(min=1)
        print(
            f"[RUNUP] {clips} of {len(ends)} clips, {int(on.sum())} of {n} frames, {int((self.practice > 0).sum())} of {self.bin_count} bins"
        )

    def low_decks(self):
        """Make low decks thin, and find the frames beside one."""
        t = self.terrain_table
        top = t[..., 2] + t[..., 9] / 2  # the camera and the features read this same tensor
        low = (t[..., 2] > -100) & (top > 0.25) & (top < 0.40) & (t[..., 7] > 0.4) & (t[..., 8] > 0.4)
        thick = low & (t[..., 9] > 0.021)
        before = float((low & ~thick).sum() / low.sum().clamp(min=1))
        if self.cfg.thin > 0:
            pick = torch.rand(thick.shape, device=t.device, generator=torch.Generator(t.device).manual_seed(18)) < self.cfg.thin
            pick &= thick
            t[..., 2] = torch.where(pick, top - 0.009, t[..., 2])
            t[..., 9] = torch.where(pick, torch.full_like(top, 0.018), t[..., 9])
            self.boxes[:] = t[self.terrain_ids]
            assert torch.allclose(t[..., 2] + t[..., 9] / 2, top, atol=1e-4)
        n, ends = self.motion.time_step_total, self.motion.motion_ends.tolist()
        near = torch.zeros(n, device=self.device)
        rows, lows = t.view(len(ends), self.num_variants, -1, 10), low.view(len(ends), self.num_variants, -1)
        v = min(ORIGINAL, self.num_variants - 1)
        for k, (lo, hi) in enumerate(zip([0, *ends[:-1]], ends)):
            b = rows[k, v][lows[k, v]]
            if len(b):
                near[lo:hi] = (gap(self.motion.root_pos_w[lo:hi, :2], b.expand(hi - lo, -1, -1)) < 0.6).any(1).float()
        self.near_low = torch.zeros(self.bin_count, device=self.device).scatter_add_(
            0, torch.arange(n, device=self.device) * self.bin_count // n, near
        )
        self.near_low /= self.near_low.sum().clamp(min=1)
        print(
            f"[LOW] {int(low.sum())} low decks, thin {before:.2f} -> {float((low & (t[..., 9] < .021)).sum() / low.sum().clamp(min=1)):.2f}; {int(near.sum())} of {n} frames beside one, {int((self.near_low > 0).sum())} of {self.bin_count} bins"
        )

    def set_sampling_distribution(self, weights):
        """SVM's weights of the start frames, with the shares asked for."""
        if self.cfg.low_share > 0:
            p = weights.detach().to(self.device, dtype=torch.float).clamp_min(0)
            p = p / p.sum()
            on = self.near_low > 0
            m = p[on].sum()
            g = m.clamp(min=self.cfg.low_share)
            weights = torch.where(on, p * g / m if m > 0 else self.near_low * g, p * (1 - g) / (1 - m))
            self.low_calls = getattr(self, "low_calls", 0) + 1
            if self.low_calls % 200 == 1:
                print(f"[LOW] share asked {float(m):.3f}, given {float(g):.3f}", flush=True)
        if self.cfg.runup_share <= 0:
            return super().set_sampling_distribution(weights)
        p = weights.detach().to(self.device, dtype=torch.float).clamp_min(0)
        p = p / p.sum()
        on = self.practice > 0
        m = p[on].sum()
        g = m.clamp(self.cfg.runup_share, 0.40)  # bounded both ways: hard run-ups must not starve the rest
        inside = p * g / m if m > 0 else self.practice * g
        super().set_sampling_distribution(torch.where(on, inside, p * (1 - g) / (1 - m)))
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls % 200 == 1:
            print(f"[RUNUP] share asked {float(m):.3f}, given {float(g):.3f}", flush=True)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)  # the usual start, and the boxes
        if not self.cfg.runup_starts:
            return
        t = self.time_steps[env_ids]
        pick = (self.left[t] > 0) & (torch.rand(len(t), device=self.device) < 0.7)
        e, t = env_ids[pick], t[pick]
        if not len(e):
            return
        u = 2 * torch.rand(len(e), 6, device=self.device) - 1
        way = self.way[t]
        side = torch.stack([-way[:, 1], way[:, 0]], 1)
        pos = self.motion.root_pos_w[t].clone()
        pos[:, :2] += 0.15 * u[:, :1] * way + (0.2 * self.left[t]).clamp(max=0.35)[:, None] * u[:, 1:2] * side
        pos[:, 2] += 0.01 * u[:, 2]
        free = (gap(pos[:, :2], self.boxes[e]) + 1e3 * (self.boxes[e][..., 2] < -100)).amin(1) > 0.35
        quat = quat_mul(quat_from_euler_xyz(0.1 * u[:, 3], 0.1 * u[:, 4], 0.30 * u[:, 5]), self.motion.root_quat_w[t])
        pose = torch.cat([pos + self._env.scene.env_origins[e], quat], 1)
        self.robot.write_root_link_pose_to_sim(pose[free], env_ids=e[free])
        turn = 0.30 * u[:, 5]
        c, s = turn.cos(), turn.sin()
        v = self.motion.root_lin_vel_w[t]
        v = torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)  # it moves where it faces
        self.robot.write_root_link_velocity_to_sim(torch.cat([v, self.motion.root_ang_vel_w[t]], 1)[free], env_ids=e[free])


@dataclass(kw_only=True)
class RunupCfg(TerrainMotionCommandCfg):
    runup_starts: bool = False
    runup_share: float = 0.0
    thin: float = 0.0
    low_share: float = 0.0

    def build(self, env):
        return RunupCommand(self, env)


def keep_mean(decay):
    """The policy learner also keeps the running mean of the actor; checkpoints hold it as actor.pt."""
    from supervisualmimic.learners.policy_learner import BpttPolicyLearner
    from supervisualmimic.runners import runner

    update = BpttPolicyLearner.update

    def step(self, *a, **k):
        logs = update(self, *a, **k)
        now = self.actor.state_dict()
        with torch.no_grad():
            if not hasattr(self, "mean_actor"):
                self.mean_actor = {n: v.detach().clone() for n, v in now.items()}
            for n, m in self.mean_actor.items():
                if m.is_floating_point():
                    m.lerp_(now[n].detach(), 1 - decay)
                else:
                    m.copy_(now[n])
        return logs

    BpttPolicyLearner.update = step
    done = 0
    for cls in {c for c in vars(runner).values() if isinstance(c, type) and "_save_weights" in vars(c)}:
        save = cls._save_weights
        done += 1

        def both(self, directory, save=save):
            files = save(self, directory)
            mean = getattr(self.policy_learner, "mean_actor", None)
            if mean is not None:
                (directory / "actor.pt").replace(directory / "actor_raw.pt")
                torch.save(type(self.policy_learner.actor.state_dict())(mean), directory / "actor.pt")
            return files

        cls._save_weights = both
        print(f"[MEAN] {cls.__name__} saves the running mean, decay {decay}")
    assert done == 1


def number(argv, flag):
    """Take `flag VALUE` out of argv; 0 if it is not there."""
    if flag not in argv:
        return 0.0
    i = argv.index(flag)
    value = float(argv[i + 1])
    del argv[i : i + 2]
    return value


def main():
    argv = sys.argv[1:]
    starts = "--starts" in argv
    argv = [a for a in argv if a != "--starts"]
    share, thin, low_share, decay = (number(argv, flag) for flag in ("--share", "--thin", "--low-share", "--ema"))
    if decay:
        keep_mean(decay)
    usual = train_wct.settings

    def settings(kind, args):
        usual(kind, args)
        old = args.env.commands["motion"]
        args.env.commands["motion"] = RunupCfg(
            **{f.name: getattr(old, f.name) for f in fields(old) if f.init},
            runup_starts=starts,
            runup_share=share,
            thin=thin,
            low_share=low_share,
        )

    train_wct.settings = settings
    sys.argv = [sys.argv[0], "robust", *argv]
    train_wct.main()


if __name__ == "__main__":
    main()
