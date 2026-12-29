#!/usr/bin/env python3
"""A sheet of pictures of a recorded chase, the camera following one robot: to see why it fell or got stuck.

    python humanoid/replay.py --model DIR/LABEL.mjb --states DIR/LABEL_seedN.npz --follow chaser [--last 2.0] --out X.png

The states are those match.py saves at 25 Hz.  Twelve frames over the last `--last` seconds (or from `--at` seconds),
seen from behind and above the robot.  Ray-cast on the CPU like render.py; no OpenGL.
"""
import argparse
import math
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import render

WIDE, HIGH, FRAMES = 400, 260, 12


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--states", required=True)
    parser.add_argument("--follow", default="chaser")
    parser.add_argument("--last", type=float, default=2.0)
    parser.add_argument("--at", type=float, help="first second to show, in place of the last ones")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    model = mujoco.MjModel.from_binary_path(args.model)
    data = mujoco.MjData(model)
    states = np.load(args.states)["qpos"].astype(np.float64)
    fps = float(np.load(args.states)["fps"])
    root = model.body(args.follow + "/pelvis").id
    first = int(args.at * fps) if args.at is not None else max(0, len(states) - int(args.last * fps))
    span = int(args.last * fps)
    picks = np.linspace(first, min(first + span, len(states) - 1), FRAMES).astype(int)
    page = Image.new("RGB", (4 * WIDE, 3 * HIGH), "white")
    for k, t in enumerate(picks):
        data.qpos[:] = states[t]
        mujoco.mj_forward(model, data)
        x, y, z = data.xpos[root]
        heading = data.xmat[root].reshape(3, 3)[:, 0]
        yaw = math.atan2(heading[1], heading[0])
        eye = (x - 2.4 * math.cos(yaw) + 1.2 * math.sin(yaw), y - 2.4 * math.sin(yaw) - 1.2 * math.cos(yaw), z + 1.4)
        image = Image.fromarray(render.picture(model, data, eye, (x, y, 0.6), 60.0, WIDE, HIGH))
        ImageDraw.Draw(image).text((6, 4), f"{t / fps:.2f} s  ({x:.2f}, {y:.2f}) pelvis {z:.2f} m", fill=(200, 20, 20))
        page.paste(image, ((k % 4) * WIDE, (k // 4) * HIGH))
    page.save(args.out)
    print(f"wrote {args.out}: frames {picks[0]}..{picks[-1]} of {len(states)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
