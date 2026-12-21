#!/usr/bin/env python3
"""Pictures of rebuilt clips: each version from outside and through the robot's own camera.

    python training/show_clips.py --set DATA/wct/train --out DIR [--groups high_climb_94,...] [--versions 0,3,4,6,7,9]

One sheet per group: a row per version, and for three moments before the first tall box the scene and the depth image
the policy would get there (near is bright).  A second sheet, <group>_motion.png, follows the reference over that box
from the side, or from the first turn on the spot or step back on, where a clip has one; --motion-only draws nothing
else.  Needs the packages of requirements.txt; no OpenGL.
"""
import argparse
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "humanoid"))
import render  # noqa: E402
import svm  # noqa: E402

GROUPS = ("high_climb_94", "low_climb_94", "low_climb_100", "dash_vault", "dash_vault_84", "hurdle", "high_roll_134",
          "locomotion", "course")
BEFORE = (1.2, 0.6, 0.2)                         # seconds before the robot is over the first tall box
WIDE, HIGH = 320, 208


def first_over(path, boxes):
    """The frame at which the reference comes over its first box at least 0.3 m high, else its middle frame."""
    best = len(path) // 2
    for b in boxes[(boxes[:, 2] > -100.0) & (boxes[:, 2] + boxes[:, 9] / 2 >= 0.3)]:
        yaw = 2.0 * math.atan2(b[6], b[3])
        d = path - b[:2]
        x, y = math.cos(yaw) * d[:, 0] + math.sin(yaw) * d[:, 1], -math.sin(yaw) * d[:, 0] + math.cos(yaw) * d[:, 1]
        hit = np.flatnonzero((np.abs(x) <= b[7] / 2) & (np.abs(y) <= b[8] / 2))
        if len(hit):
            best = min(best, int(hit[0]))
    return best


def moment(clip, way, fps):
    """The frame a picture is about: 0.5 s into the first turn on the spot, else the first tall box."""
    if "vel_cmd" in clip and (clip["vel_cmd"].argmax(axis=1) >= 12).any():
        return int(np.flatnonzero(clip["vel_cmd"].argmax(axis=1) >= 12)[0]) + round(0.5 * fps)
    return first_over(way, clip["terrain_boxes"][:, 0].astype(float))


def sheet(release, path, versions):
    with np.load(path, allow_pickle=False) as file:
        clip = {k: file[k] for k in file.files}
    way, fps = clip["root_pos_w"][:, :2].astype(float), float(clip["fps"][0])
    when = moment(clip, way, fps)
    page = Image.new("RGB", (2 * len(BEFORE) * WIDE, len(versions) * HIGH), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    for row, v in enumerate(versions):
        world, _ = svm.build(release, svm.boxes_spec(clip["terrain_boxes"][:, v].astype(float)), ["g1"])
        pilot, data = world.pilots["g1"], world.data
        at = pilot.at
        for k, seconds in enumerate(BEFORE):
            t = max(0, when - round(seconds * fps))
            data.qpos[at.root_qpos: at.root_qpos + 3] = clip["root_pos_w"][t]
            data.qpos[at.root_qpos + 3: at.root_qpos + 7] = clip["root_quat_w"][t]
            data.qpos[at.qpos] = clip["joint_pos"][t]
            mujoco.mj_forward(world.model, data)
            x, y, _, yaw, _ = world.pose("g1")
            ahead, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
            eye, target = np.array([x, y]) - 2.6 * ahead + 1.9 * left, np.array([x, y]) + 0.9 * ahead
            outside = render.picture(world.model, data, (*eye, 2.3), (*target, 0.5), 52.0, WIDE, HIGH)
            depth = pilot.look(data).reshape(58, 87)
            seen = Image.fromarray((255 * (0.5 - depth)).clip(0, 255).astype(np.uint8)).resize((WIDE - 8, HIGH - 8),
                                                                                              Image.Resampling.NEAREST)
            page.paste(Image.fromarray(outside), (2 * k * WIDE, row * HIGH))
            page.paste(seen, ((2 * k + 1) * WIDE + 4, row * HIGH + 4))
            draw.text((2 * k * WIDE + 6, row * HIGH + 4), f"version {v}, {seconds:.1f} s before", fill=(200, 30, 30))
    return page


def motion(release, path, version):
    """Sixteen moments of the reference from 0.6 s before it comes over the first tall box, seen from the side."""
    with np.load(path, allow_pickle=False) as file:
        clip = {k: file[k] for k in file.files}
    way, fps = clip["root_pos_w"][:, :2].astype(float), float(clip["fps"][0])
    when = moment(clip, way, fps)
    world, _ = svm.build(release, svm.boxes_spec(clip["terrain_boxes"][:, version].astype(float)), ["g1"])
    at, data = world.pilots["g1"].at, world.data
    ahead = way[min(when + 10, len(way) - 1)] - way[max(when - 10, 0)]
    if np.linalg.norm(ahead) < 0.1:
        w, x, y, z = clip["root_quat_w"][max(when - 25, 0)].astype(float)
        ahead = np.array([1 - 2 * (y * y + z * z), 2 * (w * z + x * y)])
    ahead = ahead / np.linalg.norm(ahead)
    page = Image.new("RGB", (4 * WIDE, 4 * HIGH), (255, 255, 255))
    draw = ImageDraw.Draw(page)
    for k in range(16):
        t = min(max(0, when + round((0.12 * k - 0.6) * fps)), len(way) - 1)
        data.qpos[at.root_qpos: at.root_qpos + 3] = clip["root_pos_w"][t]
        data.qpos[at.root_qpos + 3: at.root_qpos + 7] = clip["root_quat_w"][t]
        data.qpos[at.qpos] = clip["joint_pos"][t]
        mujoco.mj_forward(world.model, data)
        eye = way[when] + 3.2 * np.array([-ahead[1], ahead[0]]) - 0.5 * ahead
        view = render.picture(world.model, data, (*eye, 1.2), (*way[when], 0.9), 40.0, WIDE, HIGH)
        place = ((k % 4) * WIDE, (k // 4) * HIGH)
        page.paste(Image.fromarray(view), place)
        draw.text((place[0] + 6, place[1] + 4), f"{(t - when) / fps:+.2f} s", fill=(200, 30, 30))
    return page


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", default=",".join(GROUPS))
    parser.add_argument("--versions", default="0,2,3,4,6,7,9")
    parser.add_argument("--motion-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    release, versions = svm.Release(), [int(v) for v in args.versions.split(",")]
    for group in args.groups.split(","):
        clips = sorted(args.set.glob(f"{group}__*.npz"))
        if not clips:
            print(f"  no clips of {group}")
            continue
        path = clips[len(clips) // 2]
        if not args.motion_only:
            sheet(release, path, versions).save(args.out / f"{group}.png")
        motion(release, path, versions[0]).save(args.out / f"{group}_motion.png")
        print(f"  {group}: {path.stem}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
