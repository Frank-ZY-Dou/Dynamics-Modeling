#!/usr/bin/env python3
"""`train_wct.py robust` with more practice of the run-up to a platform, with clips of getting up, of a fast run and of platforms
crossed without stopping, and with hard pushes.

    python training/train_runups.py [--starts] [--share S] [--thin S] [--low-share S] [--getup-share S] [--sprint-share S]
                                    [--crossing-share S] [--run-over-share S] [--plain-share S] [--thin-high S] [--lane W]
                                    [--limit G] [--shove V] [--hold N] [--ema D] [--actor-lr LR] [--cool-from I --cool-to I]
                                    [flags of svm train]

  --starts       resets on a floor run-up are displaced by what the driver of a game leaves: up to 0.15 m along the
                 way, 0.35 m aside and 0.3 rad (humanoid/navigate.py: AT_MARK, OFF_MARK, TRUE)
  --share S      at least this share of all resets, and at most 0.40, goes to run-up frames
  --thin S       this share of the low decks (top at 0.25 to 0.40 m) of all clips becomes an open board of 18 mm, as the
                 arena has them; the top stays where it was
  --low-share S  at least this share of all resets, before --share is applied, goes to frames within 0.6 m of a low deck
  --getup-share S  at least this share of all resets, and at most 0.45, goes to the clips getup__* (getup_expert.py), and the
                 other two shares are raised to hold beside it.  On these clips an episode ends at a height error of 0.45 m
                 instead of 0.25 m and at a tilt error of 1.3 instead of 0.8, in the simulator and in the learned model of
                 the dynamics
  --sprint-share S  at least this share of all resets, and at most 0.35, goes to frames with command 14, the fast run of
                 php_sprints.py, from 0.3 s before it to 1 s after it
  --crossing-share S  at least this share of all resets, and at most 0.40, goes to frames within 0.6 m of a platform with its top
                 at 0.28 to 1.05 m, in the clips that cross one without stopping (php_crossings.py and the two below)
  --run-over-share S  this share of all resets, and at most 1.1 times as much, goes to the clips near58frun*, in which a robot
                 runs over a board (board_expert.py)
  --plain-share S  at least this share of all resets, and at most 0.30, goes to the clips runplain*, straight runs over empty floor
                 (php_sprints.py --plain): where a run nearly always leads to a platform, the policy learns to leap from nothing
  --thin-high S  of the terrains on which a platform of 0.40 to 0.80 m is climbed, this share has it as an open board of 18 mm;
                 the top stays where it was.  No start has a foot inside such a board
  --lane W       in the rollouts through the learned model, on the run-up to a board that is run over, W per second and metre is
                 taken off the reward where the robot is more than 0.08 m further aside of the middle of the board than the
                 reference.  The usual reward for the place is flat beyond half a metre
  --limit G      in those rollouts the gradient of the loss with respect to one robot's action has at most the norm G / robots, so
                 that no single rollout decides an update
  --shove V      besides the recipe's pushes of up to 0.3 m/s, a hard one every 2 to 5 s: the velocity of the pelvis jumps by up
                 to V m/s along x and along y, and its rate of turn by up to 0.6 V rad/s about each axis
  --hold N       the policy stays as it is for the first N updates, 0.4 per iteration, while the model of the dynamics learns
                 the new states
  --ema D        keep a running mean of the policy's weights with decay D per update; snapshots hold it as actor.pt and
                 the last weights as actor_raw.pt
  --actor-lr LR  the learning rate of the policy learner, 2e-4 in the recipe; that of the model of the dynamics stays
  --cool-from I --cool-to I  between these two iterations the steps of the policy shrink evenly from their full length to 5 % of
                 it, and stay there.  Counted from the start of this run; the critic and the model of the dynamics keep theirs

The shares are set one after the other, each at the cost of the rest, and their clips overlap in part, so what a run gets differs by
a few hundredths from what was asked: it prints [SHARE].

Clips of running over a board keep the board that they were recorded on, 18 mm or, near58frunc*, closed down to the floor.
Without these options the method, the networks, the rewards and the learning rates are Super Visual Mimic's.  Runs in the
environment of its repository and changes nothing there.
"""

import copy
import sys
from dataclasses import dataclass, fields
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from supervisualmimic.scripts import train
from supervisualmimic.terrain.command import TerrainMotionCommand, TerrainMotionCommandCfg, _resolve_motion_file
import train_wct

NEAR, STAND_FRAMES = 0.9, 25  # metres to the box where a run-up ends; frames of standing before it that count
SPRINT, BEFORE, AFTER = 14, 15, 50  # the command of the fast run; frames before and after it that are practised with it
ORIGINAL = 8  # the version of a clip's terrain that make_clips.py leaves as it was
USUAL, RISING = {"height": 0.25, "tilt": 0.8}, {"height": 0.45, "tilt": 1.3}  # errors that end an episode: metres, and gravity's z
limits = {}  # the same per frame of the clips, filled by RunupCommand.getups
IN_STRIDE = ("near58f", "nearvault", "near94r", "nearhurdle")  # groups of clips that cross a platform without stopping
RUN_OVER, ON_CLOSED, THIN = "near58frun", "near58frunc", 0.018  # those that run over a board, over a closed one; metres
PLAIN = "runplain"  # those that run straight on over empty floor
FREE, FURTHEST = 0.08, 1.0  # --lane: metres aside that cost nothing, and beyond which it costs no more
lane = {}  # --lane: per frame of the clips and per terrain, filled by RunupCommand.boards_run_over


def gap(xy, b):
    """Plan distance (..., boxes) of points (..., 2) to the outlines of boxes (..., boxes, 10)."""
    d = xy[..., None, :] - b[..., :2]
    yaw = 2 * torch.atan2(b[..., 6], b[..., 3])
    c, s = yaw.cos(), yaw.sin()
    q = torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1).abs() - b[..., 7:9] / 2
    return q.clamp(min=0).norm(dim=-1)


class RunupCommand(TerrainMotionCommand):
    """SVM's motion command, which also knows the run-up frames, the low decks, the get-up clips, the fast runs and the
    platforms that are crossed without stopping."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        files = _resolve_motion_file(self.cfg.motion_file)
        assert len(files) == len(self.motion.motion_ends)
        self.groups = [str(file).rsplit("/", 1)[-1].split("__")[0] for file in files]
        self.crossings()
        self.low_decks()
        self.getups()
        self.sprints()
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
        self.boards_run_over()  # these two read the run-ups found above
        if self.cfg.thin_high > 0:
            self.thin_boards()
        on = (self.left > 0).float()
        frames = torch.arange(n, device=self.device)
        self.practice = torch.zeros(self.bin_count, device=self.device).scatter_add_(0, frames * self.bin_count // n, on)
        self.practice /= self.practice.sum().clamp(min=1)
        print(
            f"[RUNUP] {clips} of {len(ends)} clips, {int(on.sum())} of {n} frames, {int((self.practice > 0).sum())} of {self.bin_count} bins"
        )

    def per_bin(self, on):
        """The share of each bin in the frames that are on."""
        n = len(on)
        bins = torch.zeros(self.bin_count, device=self.device)
        bins.scatter_add_(0, torch.arange(n, device=self.device) * self.bin_count // n, on.float())
        return bins / bins.sum().clamp(min=1)

    def crossings(self):
        """Find the frames beside a platform that is crossed without stopping, and the clips that run over a board."""
        t = self.terrain_table
        top = t[..., 2] + t[..., 9] / 2
        high = (t[..., 2] > -100) & (top > 0.28) & (top < 1.05) & (t[..., 7] > 0.4)
        ends = self.motion.motion_ends.tolist()
        rows, high = t.view(len(ends), self.num_variants, -1, 10), high.view(len(ends), self.num_variants, -1)
        near = torch.zeros(self.motion.time_step_total, dtype=torch.bool, device=self.device)
        over, plain, v = near.clone(), near.clone(), min(ORIGINAL, self.num_variants - 1)
        for k, (lo, hi) in enumerate(zip([0, *ends[:-1]], ends)):
            b = rows[k, v][high[k, v]]
            if len(b) and self.groups[k].startswith(IN_STRIDE):
                near[lo:hi] = (gap(self.motion.root_pos_w[lo:hi, :2], b.expand(hi - lo, -1, -1)) < 0.6).any(1)
            over[lo:hi] = self.groups[k].startswith(RUN_OVER)
            plain[lo:hi] = self.groups[k].startswith(PLAIN)
        if self.cfg.crossing_share > 0 and not near.any():
            raise SystemExit("--crossing-share needs a clip set with platforms crossed without stopping (php_crossings.py)")
        if self.cfg.run_over_share > 0 and not over.any():
            raise SystemExit(f"--run-over-share needs a clip set with {RUN_OVER}* (board_expert.py)")
        if self.cfg.plain_share > 0 and not plain.any():
            raise SystemExit(f"--plain-share needs a clip set with {PLAIN}* (php_sprints.py --plain)")
        self.near_high, self.over, self.plain = self.per_bin(near), self.per_bin(over), self.per_bin(plain)
        print(f"[CROSSING] {int(near.sum())} of {len(near)} frames beside a platform, {int(over.sum())} of running over a board, {int(plain.sum())} of plain runs")

    def boards_run_over(self):
        """Give each clip of running over a board the one it was recorded on, the first box of its terrains; note its run-ups."""
        t, versions = self.terrain_table, self.num_variants
        over, closed = (
            torch.tensor([g.startswith(name) for g in self.groups], device=self.device).repeat_interleave(versions)
            for name in (RUN_OVER, ON_CLOSED)
        )
        self.is_run_over = over
        if not over.any():
            if self.cfg.lane:
                raise SystemExit(f"--lane needs a clip set with {RUN_OVER}* (board_expert.py)")
            return
        top = t[:, 0, 2] + t[:, 0, 9] / 2
        assert bool(((top[over] > 0.40) & (top[over] < 0.90)).all())
        thickness = torch.where(closed, top, torch.full_like(top, THIN))
        t[:, 0, 2] = torch.where(over, top - thickness / 2, t[:, 0, 2])
        t[:, 0, 9] = torch.where(over, thickness, t[:, 0, 9])
        self.boxes[:] = t[self.terrain_ids]
        ends = self.motion.motion_ends.tolist()
        on = torch.zeros(self.motion.time_step_total, device=self.device)
        for k, (lo, hi) in enumerate(zip([0, *ends[:-1]], ends)):
            if bool(over[k * versions]):
                on[lo:hi] = (self.left[lo:hi] > 0).float()
        lane.update(on=on, way=self.way, middle=t[:, 0, :2].clone())
        print(f"[RUN OVER] {int(over.sum())} terrains, {int((over & closed).sum())} with a closed board; {int(on.sum())} run-up frames")

    def thin_boards(self):
        """Make a share of the platforms that are climbed thin boards, open underneath."""
        t, versions = self.terrain_table, self.num_variants
        top = t[..., 2] + t[..., 9] / 2
        level = (t[..., 2] > -100) & (t[..., 4:6].abs().amax(-1) < 0.02) & (top > 0.40) & (top < 0.80)
        wide = (t[..., 7] > 0.4) & (t[..., 8] > 0.4)
        possible = (level & wide).any(1).tolist()
        board = torch.zeros_like(level)  # the boxes that make up a climbed platform
        ends = self.motion.motion_ends.tolist()
        grid = torch.linspace(-0.48, 0.48, 9, device=self.device)
        grid = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1).view(-1, 2)
        for k, (lo, hi) in enumerate(zip([0, *ends[:-1]], ends)):
            root = self.motion.root_pos_w[lo:hi]
            for i in range(k * versions, (k + 1) * versions):
                if not possible[i]:
                    continue
                b = t[i]
                above = root[:, 2:] - top[i]
                on = (gap(root[:, :2], b.expand(hi - lo, -1, -1)) <= 0) & (above > 0.3) & (above < 1.1) & level[i] & wide[i]
                climbed = on.any(0)
                if not bool(climbed.any()):
                    continue
                # Boxes at the same height that overlap a climbed one in the plan view go with it.
                yaw = 2 * torch.atan2(b[:, 6], b[:, 3])
                c, s = yaw.cos()[:, None], yaw.sin()[:, None]
                q = grid[None] * b[:, None, 7:9]
                points = b[:, None, :2] + torch.stack([c * q[..., 0] - s * q[..., 1], s * q[..., 0] + c * q[..., 1]], -1)
                boxes, each = points.shape[:2]
                inside = (gap(points.reshape(-1, 2), b.expand(boxes * each, -1, -1)) <= 0).view(boxes, each, -1).any(1)
                same = (top[i][:, None] - top[i][None]).abs() < 0.10
                board[i] = level[i] & ((inside | inside.T) & climbed[None] & same).any(1)
        board[self.is_run_over] = False  # what else stands there are posts
        board[self.is_run_over, 0] = True
        rows = board.any(1)
        draw = torch.rand(len(rows), device=self.device, generator=torch.Generator(self.device).manual_seed(58))
        change = board & (rows & (draw < self.cfg.thin_high) & ~self.is_run_over)[:, None] & (t[..., 9] > 0.021)
        t[..., 2] = torch.where(change, top - THIN / 2, t[..., 2])
        t[..., 9] = torch.where(change, torch.full_like(top, THIN), t[..., 9])
        self.boxes[:] = t[self.terrain_ids]
        assert torch.allclose(t[..., 2] + t[..., 9] / 2, top, atol=1e-4)
        thin = rows & ((t[..., 9] < 0.021) | ~board).all(1)
        self.thin_board = board & thin[:, None]
        self.feet = [list(self.cfg.body_names).index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        print(f"[THIN] {int(rows.sum())} terrains with a climbed platform of 0.4 to 0.8 m, {int(thin.sum())} with it as a thin board")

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

    def getups(self):
        """Find the frames of the get-up clips, and set the errors that end an episode on every frame."""
        files, ends, n = _resolve_motion_file(self.cfg.motion_file), self.motion.motion_ends.tolist(), self.motion.time_step_total
        assert len(files) == len(ends)
        self.rising = torch.zeros(n, dtype=torch.bool, device=self.device)
        clips = 0
        for file, lo, hi in zip(files, [0, *ends[:-1]], ends):
            if str(file).rsplit("/", 1)[-1].startswith("getup__"):
                self.rising[lo:hi] = True
                clips += 1
        if self.cfg.getup_share > 0 and not clips:
            raise SystemExit("--getup-share needs a clip set with getup__* (getup_expert.py record)")
        limits.update({key: torch.where(self.rising, RISING[key], USUAL[key]) for key in USUAL})
        self.rise = torch.zeros(self.bin_count, device=self.device).scatter_add_(
            0, torch.arange(n, device=self.device) * self.bin_count // n, self.rising.float()
        )
        self.rise /= self.rise.sum().clamp(min=1)
        print(f"[GETUP] {clips} clips, {int(self.rising.sum())} of {n} frames, {int((self.rise > 0).sum())} of {self.bin_count} bins")

    def sprints(self):
        """Find the frames of the fast run, with the change into it and out of it."""
        n, ends = self.motion.time_step_total, self.motion.motion_ends.tolist()
        fast = self.direction.argmax(1) == SPRINT
        if self.cfg.sprint_share > 0 and not fast.any():
            raise SystemExit("--sprint-share needs a clip set with command 14 (php_sprints.py)")
        practised = fast.clone()
        for lo, hi in zip([0, *ends[:-1]], ends):
            k = fast[lo:hi].nonzero()
            if len(k):
                practised[lo + max(0, int(k[0]) - BEFORE) : min(hi, lo + int(k[-1]) + AFTER)] = True
        self.fast = torch.zeros(self.bin_count, device=self.device).scatter_add_(
            0, torch.arange(n, device=self.device) * self.bin_count // n, practised.float()
        )
        self.fast /= self.fast.sum().clamp(min=1)
        print(
            f"[SPRINT] {int(fast.sum())} frames, {int(practised.sum())} with the changes, of {n}; {int((self.fast > 0).sum())} of {self.bin_count} bins"
        )

    def set_sampling_distribution(self, weights):
        """SVM's weights of the start frames, with the shares asked for."""
        p = weights.detach().to(self.device, dtype=torch.float).clamp_min(0)
        p = p / p.sum()
        asked, sprint_asked = float(p[self.rise > 0].sum()), float(p[self.fast > 0].sum())

        def give(p, bins, least, most=1.0):
            """Scale the weights so that the share of these bins lies between least and most."""
            on = bins > 0
            m = p[on].sum()
            g = m.clamp(least, most)
            return torch.where(on, p * g / m if m > 0 else bins * g, p * (1 - g) / (1 - m))

        # The fast runs and the get-up clips come last and shrink the others, so with them the others ask for more at first.
        rest = 1 - self.cfg.getup_share - self.cfg.sprint_share
        runup, low = self.cfg.runup_share / rest, self.cfg.low_share / rest
        if self.cfg.crossing_share > 0:
            least = self.cfg.crossing_share / rest / (1 - runup)
            p = give(p, self.near_high, least, max(least, 0.40))
        if self.cfg.run_over_share > 0:
            least = self.cfg.run_over_share / rest / (1 - runup) / (1 - low if low < 1 else 1)
            p = give(p, self.over, least, max(least, 0.30))
        if low > 0:
            p = give(p, self.near_low, low / (1 - runup) if rest < 1 else low)
        if runup > 0:
            p = give(p, self.practice, runup, max(runup, 0.40))  # bounded both ways: hard run-ups must not starve the rest
        if self.cfg.sprint_share > 0:
            least = self.cfg.sprint_share / (1 - self.cfg.getup_share)
            share = min(max(sprint_asked, least), max(least, 0.35))
            p = give(p, self.fast, share, share)
        if self.cfg.run_over_share > 0:  # the steps above push this share up: set it again, then the two that it does not overlap with
            p = give(p, self.over, self.cfg.run_over_share, 1.1 * self.cfg.run_over_share)
            if self.cfg.sprint_share > 0:
                share = min(max(sprint_asked, self.cfg.sprint_share), max(self.cfg.sprint_share, 0.35))
                p = give(p, self.fast, share, share)
        if self.cfg.plain_share > 0:
            least = self.cfg.plain_share / (1 - self.cfg.getup_share)
            p = give(p, self.plain, least, max(least, 0.30))
        if self.cfg.getup_share > 0:
            share = min(max(asked, self.cfg.getup_share), max(self.cfg.getup_share, 0.45))
            p = give(p, self.rise, share, share)
        super().set_sampling_distribution(p)
        self.calls = getattr(self, "calls", 0) + 1
        if self.calls % 200 == 1:
            kinds = (self.practice, self.near_low, self.fast, self.rise, self.near_high, self.over, self.plain)
            shares = [float(p[bins > 0].sum()) for bins in kinds]
            print(
                "[SHARE] run-ups {:.3f}, low decks {:.3f}, fast runs {:.3f}, get-up {:.3f}".format(*shares[:4])
                + ", crossings {:.3f}, run over {:.3f}, plain runs {:.3f}".format(*shares[4:])
                + f" (asked {sprint_asked:.3f} and {asked:.3f})",
                flush=True,
            )

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)  # the usual start, and the boxes
        if self.cfg.thin_high > 0:
            self.step_onto_board(env_ids)
        self.lie_down(env_ids[self.rising[self.time_steps[env_ids]]])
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

    def step_onto_board(self, env_ids):
        """Lift the starts in which an ankle is between 4 cm above the top of a thin board and 2 cm below it: the foot would be caught."""
        boxes, board = self.boxes[env_ids], self.thin_board[self.terrain_ids[env_ids]]
        lift = torch.zeros(len(env_ids), device=self.device)
        for foot in self.feet:
            place = self._body_pos_w[env_ids, foot]
            deep = boxes[..., 2] + boxes[..., 9] / 2 + 0.040 - place[:, 2:]
            caught = board & (gap(place[:, :2], boxes) <= 0) & (deep > 0) & (deep < 0.06)
            lift = torch.maximum(lift, torch.where(caught, deep, 0.0).amax(1))
        e = env_ids[lift > 0]
        if not len(e):
            return
        t, m = self.time_steps[e], self.motion
        u = 2 * torch.rand(len(e), 5, device=self.device) - 1
        pos = m.root_pos_w[t] + self._env.scene.env_origins[e]
        pos[:, :2] += 0.03 * u[:, :2]
        pos[:, 2] += lift[lift > 0]
        quat = quat_mul(quat_from_euler_xyz(0.05 * u[:, 2], 0.05 * u[:, 3], 0.1 * u[:, 4]), m.root_quat_w[t])
        joints = self.joint_pos[e] + 0.05 * (2 * torch.rand_like(self.joint_pos[e]) - 1)
        self._write_reference_state_to_sim(e, pos, quat, m.root_lin_vel_w[t], m.root_ang_vel_w[t], joints, self.joint_vel[e])

    def lie_down(self, e):
        """Less noise at the start of a get-up clip: with the usual noise a lying robot starts inside the floor."""
        if not len(e):
            return
        t, m = self.time_steps[e], self.motion
        u = 2 * torch.rand(len(e), 3, device=self.device) - 1
        quat = quat_mul(quat_from_euler_xyz(0.03 * u[:, 0], 0.03 * u[:, 1], 0.2 * u[:, 2]), m.root_quat_w[t])
        joints = self.joint_pos[e] + 0.05 * (2 * torch.rand_like(self.joint_pos[e]) - 1)
        self._write_reference_state_to_sim(
            e, m.root_pos_w[t] + self._env.scene.env_origins[e], quat, m.root_lin_vel_w[t], m.root_ang_vel_w[t], joints, self.joint_vel[e]
        )


@dataclass(kw_only=True)
class RunupCfg(TerrainMotionCommandCfg):
    runup_starts: bool = False
    runup_share: float = 0.0
    thin: float = 0.0
    low_share: float = 0.0
    getup_share: float = 0.0
    sprint_share: float = 0.0
    crossing_share: float = 0.0
    run_over_share: float = 0.0
    plain_share: float = 0.0
    thin_high: float = 0.0
    lane: float = 0.0

    def build(self, env):
        return RunupCommand(self, env)


def widen_limits(args):
    """End an episode by the errors in `limits`, in the simulator and in the rollouts through the learned dynamics alike."""
    from supervisualmimic.envs.world_model_env import WorldModelEnv

    def height(env, command_name, **_):
        c = env.command_manager.get_term(command_name)
        return (c.anchor_pos_w[:, 2] - c.robot_anchor_pos_w[:, 2]).abs() > limits["height"][c.time_steps]

    def gravity_z(quat):
        return 2 * (quat[:, 1:3] ** 2).sum(1) - 1

    def tilt(env, command_name, **_):
        c = env.command_manager.get_term(command_name)
        return (gravity_z(c.anchor_quat_w) - gravity_z(c.robot_anchor_quat_w)).abs() > limits["tilt"][c.time_steps]

    args.env.terminations["anchor_pos"].func = height
    args.env.terminations["anchor_ori"].func = tilt
    usual = WorldModelEnv._compute_term_prob

    def per_frame(self, *a):
        t = self.motion_times.clamp(max=len(limits["height"]) - 1)
        self._anchor_pos_threshold, self._anchor_ori_threshold = limits["height"][t], limits["tilt"][t]
        return usual(self, *a)

    WorldModelEnv._compute_term_prob = per_frame


def keep_lane(weight):
    """In the rollouts through the learned dynamics, a run-up to a board that is run over pays for every metre aside of its middle."""
    from supervisualmimic.envs.world_model_env import WorldModelEnv

    usual = WorldModelEnv._wm_step

    def step(self, *a, **k):
        middle = lane["middle"][self.terrain_ids]
        reference = self._ref_body_state[0][:, self._anchor_index, :2] - middle  # before the step moves it on
        aux, rep, joint, term, reward = usual(self, *a, **k)
        t = self.motion_times.clamp(max=len(lane["on"]) - 1)
        way = lane["way"][t]

        def aside(d):
            return (d[..., 1] * way[..., 0] - d[..., 0] * way[..., 1]).abs()

        more = (aside(aux[..., :2] - middle) - aside(reference) - FREE).clamp(0, FURTHEST)
        return aux, rep, joint, term, reward - self.representation.dt * weight * lane["on"][t] * more

    WorldModelEnv._wm_step = step
    print(f"[LANE] {weight} per second and metre")


def limit_rollouts(most):
    """No rollout through the learned dynamics moves the policy by more than its share."""
    from supervisualmimic.learners.policy_learner import BpttPolicyLearner

    first = BpttPolicyLearner.__init__

    def init(self, *a, **k):
        first(self, *a, **k)
        actor = self._rollout_actor

        def cut(gradient):
            size = gradient.norm(dim=1, keepdim=True) * len(gradient)
            return gradient * (most / (size + 1e-9)).clamp(max=1)

        def rollout(obs):
            action = actor(obs)
            if action.requires_grad:
                action.register_hook(cut)
            return action

        self._rollout_actor = rollout

    BpttPolicyLearner.__init__ = init
    print(f"[LIMIT] gradient of one robot's action at most {most} / robots")


def shove(args, speed):
    """Hard pushes beside those of the recipe."""
    push = copy.deepcopy(args.env.events["push_robot"])
    push.interval_range_s = (2.0, 5.0)
    reach = {"x": speed, "y": speed, "z": 0.1, "roll": 0.6 * speed, "pitch": 0.6 * speed, "yaw": 0.6 * speed}
    push.params = {**push.params, "velocity_range": {axis: (-v, v) for axis, v in reach.items()}}
    args.env.events["shove"] = push
    print(f"[SHOVE] every {push.interval_range_s} s, {push.params['velocity_range']}")


def hold_policy(updates):
    """Undo what the first updates do to the policy; the model of the dynamics goes on learning."""
    from supervisualmimic.learners.policy_learner import BpttPolicyLearner

    update = BpttPolicyLearner.update

    def step(self, *a, **k):
        self.updates = getattr(self, "updates", 0) + 1
        self.held = self.updates <= updates
        if not self.held:
            return update(self, *a, **k)
        before = [p.detach().clone() for p in self.actor.parameters()]
        logs = update(self, *a, **k)
        with torch.no_grad():
            for p, b in zip(self.actor.parameters(), before):
                p.copy_(b)
        return logs

    BpttPolicyLearner.update = step


def cool_policy(first, last):
    """Shorten the steps of the policy between two iterations.  Done on the weights after each update, because the compiled update
    keeps the learning rate that it began with."""
    from supervisualmimic.learners.policy_learner import BpttPolicyLearner

    update = BpttPolicyLearner.update

    def step(self, *a, **k):
        self.cooled = getattr(self, "cooled", 0) + 1
        iteration = self.cooled / 0.4  # 0.4 updates per iteration
        length = 1 - 0.95 * min(max((iteration - first) / (last - first), 0), 1)
        if self.cooled % 200 == 0:
            print(f"[COOL] iteration {iteration:.0f}, steps x {length:.3f}", flush=True)
        if length == 1:
            return update(self, *a, **k)
        before = [p.detach().clone() for p in self.actor.parameters()]
        logs = update(self, *a, **k)
        with torch.no_grad():
            for p, b in zip(self.actor.parameters(), before):
                p.lerp_(b, 1 - length)
        return logs

    BpttPolicyLearner.update = step


def keep_mean(decay):
    """The policy learner also keeps the running mean of the actor; checkpoints hold it as actor.pt."""
    from supervisualmimic.learners.policy_learner import BpttPolicyLearner
    from supervisualmimic.runners import runner

    update = BpttPolicyLearner.update

    def step(self, *a, **k):
        logs = update(self, *a, **k)
        if getattr(self, "held", False):  # --hold: the mean begins when the policy begins to move
            return logs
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
    """Take every `flag VALUE` out of argv; the last value counts, 0 if there is none."""
    value = 0.0
    while flag in argv:
        i = argv.index(flag)
        value = float(argv[i + 1])
        del argv[i : i + 2]
    if value < 0 or value > 1 and ("share" in flag or "thin" in flag):
        raise SystemExit(f"{flag} {value} is out of range")
    return value


def main():
    argv = sys.argv[1:]
    starts = "--starts" in argv
    argv = [a for a in argv if a != "--starts"]
    share, thin, low_share, decay = (number(argv, flag) for flag in ("--share", "--thin", "--low-share", "--ema"))
    getup_share, hold = number(argv, "--getup-share"), int(number(argv, "--hold"))
    sprint_share, hardest = number(argv, "--sprint-share"), number(argv, "--shove")
    crossing_share, run_over_share, plain_share = (number(argv, flag) for flag in ("--crossing-share", "--run-over-share", "--plain-share"))
    thin_high, aside, most, actor_lr = (number(argv, flag) for flag in ("--thin-high", "--lane", "--limit", "--actor-lr"))
    cool_from, cool_to = number(argv, "--cool-from"), number(argv, "--cool-to")
    if most:
        limit_rollouts(most)
    if aside:
        keep_lane(aside)
    if hold:
        hold_policy(hold)
    if cool_to:
        if cool_to <= cool_from:
            raise SystemExit("--cool-to has to be later than --cool-from")
        cool_policy(cool_from, cool_to)
    if decay:
        keep_mean(decay)  # last, so that the mean is that of the weights after the two above
    usual = train_wct.settings

    def settings(kind, args):
        usual(kind, args)
        if actor_lr:
            args.runner.policy.lr = actor_lr
        if getup_share:
            widen_limits(args)
        if hardest:
            shove(args, hardest)
        old = args.env.commands["motion"]
        args.env.commands["motion"] = RunupCfg(
            **{f.name: getattr(old, f.name) for f in fields(old) if f.init},
            runup_starts=starts,
            runup_share=share,
            thin=thin,
            low_share=low_share,
            getup_share=getup_share,
            sprint_share=sprint_share,
            crossing_share=crossing_share,
            run_over_share=run_over_share,
            plain_share=plain_share,
            thin_high=thin_high,
            lane=aside,
        )

    train_wct.settings = settings
    sys.argv = [sys.argv[0], "robust", *argv]
    train_wct.main()


if __name__ == "__main__":
    main()
