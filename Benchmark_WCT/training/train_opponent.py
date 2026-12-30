#!/usr/bin/env python3
"""`train_wct.py robust` with another robot in the depth image that is not in the world.

    python training/train_opponent.py [--share 0.5] [flags of svm train]

A controller that learned on terrain alone takes an opponent for an obstacle and steps round it (docs/RESULTS.md).  Here another robot stands before
the camera, and nothing else changes: it has no body to touch, and the motion that is to be followed goes on as if it were not there.  So the shape of
a robot in the picture comes to mean nothing, while boards and tables still do.

The other robot stands as the learner does at this moment, turned about its hips by an angle that belongs to the terrain, with its feet on the floor.
How far away it is, and how far to the side, wanders with the learner's place on the floor: smoothly as the learner runs, and in the same way in the
simulator and in the motion that the world model imagines, for the camera images both by the same code.  A share of the terrains has one, always the same.

Runs in the environment of SVM's repository and changes nothing there: it puts its own `DepthCamera.forward` in the place of SVM's.
"""
import math
import sys
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_from_euler_xyz

from supervisualmimic.terrain import depth
from supervisualmimic.terrain.body_shape import fit_body_capsules
from supervisualmimic.terrain.depth_noise import image_offset

NEAR, FAR, SIDE = 0.45, 2.7, 0.55            # metres from hips to hips, radians to either side
Camera = depth.DepthCamera
plain_init = Camera.__init__
share = 0.5


def init(self, env, terrain_table, cfg=None):
    plain_init(self, env, terrain_table, cfg)
    if not self.cfg.sees_robot:
        raise SystemExit("the other robot is made of the capsules that show a robot its own limbs: the recipe has to have them (sees_robot)")
    model, device = env.sim.mj_model, terrain_table.device
    torso = [int(b) for b in env.scene["robot"].indexing.body_ids if model.body(int(b)).name.split("/")[-1] == self.cfg.body]
    chest = fit_body_capsules(model, torso)                              # the camera's own body, which a robot does not see of itself
    if len(chest.radius) != 1:                                           # so that the whole robot is one row of bodies, the camera's first
        raise SystemExit("the camera's body has to be one capsule")
    for name, value, limbs in (("_whole_start", chest.start, self._capsule_start), ("_whole_end", chest.end, self._capsule_end),
                               ("_whole_radius", chest.radius, self._capsule_radius)):
        whole = torch.cat([torch.tensor(value, dtype=torch.float32, device=device), limbs.to(device)])
        self.register_buffer(name, whole, persistent=False)


def chance(ids, k):
    """A number in [0, 1) for every terrain, always the same."""
    return torch.frac(torch.sin(ids.double() * (12.9898 + k) + k * 37.719) * 43758.5453).abs().float()


def placed(aux_state, ids):
    """(where the hips of the other robot are on the floor (B, 2), whether there is one (B,))."""
    x, y, turn = aux_state[:, 0], aux_state[:, 1], 2 * math.pi
    there = chance(ids, 1) < share
    away = NEAR + (FAR - NEAR) * 0.5 * (1 + torch.sin(turn * (0.31 * x + 0.23 * y + chance(ids, 2))))
    side = SIDE * torch.sin(turn * (0.21 * x - 0.27 * y + chance(ids, 3)))
    w, qx, qy, z = aux_state[:, 3:7].unbind(-1)
    heading = torch.atan2(2 * (w * z + qx * qy), 1 - 2 * (qy * qy + z * z)) + side
    return aux_state[:, :2] + away[:, None] * torch.stack([heading.cos(), heading.sin()], -1), there


@torch.no_grad()
def forward(self, aux_state, joint_pos, terrain_ids, episode_noise=None):
    """DepthCamera.forward (terrain/depth.py of Super Visual Mimic) with the other robot beside the learner's own limbs.  The trainer records
    what calls it as one graph for the card: nothing here may count or remember."""
    body_pos, body_quat = self._body_poses(aux_state, joint_pos)
    rotation = matrix_from_quat(body_quat[:, 0])
    mount_pos, rays = self._mount_pos, self._rays
    if self._noise is not None:
        if episode_noise is None:
            raise ValueError("a noisy camera needs the episode's noise")
        mount_pos = mount_pos + episode_noise[:, 0:3] * self.cfg.noise.mount_shift
        tilt = (episode_noise[:, 3:6] * self._mount_tilt).unbind(-1)
        rays = rays @ matrix_from_quat(quat_from_euler_xyz(*tilt)).transpose(1, 2)
    origin = body_pos[:, 0] + (rotation @ mount_pos.unsqueeze(-1)).squeeze(-1)
    directions = rays @ rotation.transpose(1, 2)
    distance = depth._cast(origin, directions, self.table[terrain_ids])
    own = self._cast_at_robot(origin, directions, body_pos[:, 1:], body_quat[:, 1:], aux_state, joint_pos)      # its own limbs, as ever
    distance = torch.minimum(distance, own)
    # The other robot's limbs are worked out in one matrix product, which the compiler keeps as a table.  What is put together elementwise (a cat, a
    # roll or a flip over the batch) it writes out anew for every ray, and does not come to an end.
    first = body_pos + quat_apply(body_quat, self._whole_start.expand_as(body_pos))
    last = body_pos + quat_apply(body_quat, self._whole_end.expand_as(body_pos))
    spot, there = placed(aux_state, terrain_ids)
    angle = 2 * math.pi * chance(terrain_ids, 4)
    c, s, x, y = angle.cos(), angle.sin(), aux_state[:, 0], aux_state[:, 1]
    zero, one = torch.zeros_like(angle), torch.ones_like(angle)
    floor = (torch.minimum(first[..., 2], last[..., 2]) - self._whole_radius).amin(1)
    turn = torch.stack([c, s, zero, -s, c, zero, zero, zero, one], -1).view(-1, 3, 3)      # of row vectors
    height = torch.where(there, -floor, -100.0 - floor)                                    # 100 m under the floor: not in the picture
    put = torch.stack([spot[:, 0] - (c * x - s * y), spot[:, 1] - (s * x + c * y), height], -1)[:, None]
    seen = depth._cast_at_capsules(origin, directions, torch.baddbmm(put, first, turn), torch.baddbmm(put, last, turn), self._whole_radius)
    metres = (torch.minimum(distance, seen) * self._ray_cos).clamp(self.cfg.near, self.cfg.far)
    if self._noise is not None and episode_noise is not None:
        image = metres.view(-1, self.cfg.height, self.cfg.width)
        metres = self._noise(image, image_offset(episode_noise)).flatten(1)
    return (metres - self.cfg.near) / (self.cfg.far - self.cfg.near) - 0.5


def patch(part=0.5):
    global share
    share = part
    Camera.__init__, Camera.forward = init, forward
    # The compiler does not come to an end with the step of the learned world and this camera in it.  So that step runs as it is written: its ray
    # casts are compiled on their own (depth.py), and the trainer records the whole as one graph for the card anyway.
    plain = torch.compile

    def some(model=None, *more, **options):
        name = getattr(model, "__qualname__", "")
        return model if "Env." in name and name.rsplit(".", 1)[-1] in ("step", "reset") else plain(model, *more, **options)
    torch.compile = some


def main():
    flags = sys.argv[1:]
    part = 0.5
    if "--share" in flags:
        k = flags.index("--share")
        part, flags = float(flags[k + 1]), flags[:k] + flags[k + 2:]
    patch(part)
    print(f"another robot in the picture on {part:.0%} of the terrains, {NEAR} to {FAR} m away", flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import train_wct
    sys.argv = [sys.argv[0], "robust", *flags]
    train_wct.main()


if __name__ == "__main__":
    main()
