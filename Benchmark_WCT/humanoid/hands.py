#!/usr/bin/env python3
"""A strong hand, for a controller that wants one.

    python humanoid/hands.py [--bend 90]          hangs the robot from a tube by both hands, lets go, and says what its arms had to do

An athlete grabs a tube and swings below it, pulls up onto a board, turns round a post, and so goes through a structure where our robots go round it.  The robot's own hand is a ball of 4 cm here, which touches and does not hold, and none of
the controllers of the board has tried.  So that the grip of a real hand is no excuse, the game has one that is strong enough: it closes on a structure within REACH of it, holds it whatever hangs on it, and opens when it is told to.  It holds
a point, about which the hand may turn, as round a tube.  It holds what the arena is made of, but not the floor, nor the other robot.  The arms stay those of the robot, with the motors that they have.

A controller asks for it in its meta.json, "hands": true, and answers with two numbers more than there are joints, for the left hand and the right: above zero is closed.  For all others nothing changes, to the last bit of a game."""
import argparse
import math
import sys

import mujoco
import numpy as np

SIDES = ("left", "right")
REACH = 0.02                     # metres between a hand and a structure within which it closes


def add(spec, robot):
    """Give a robot of an MjSpec two hands that can hold.  They are open."""
    for side in SIDES:
        hold = spec.add_equality(name=f"{robot}/{side}_hold", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=f"{robot}/{side}_wrist_yaw_link", name2="world")
        hold.active, hold.solref = False, [0.01, 1.0]


class Hands:
    """The two hands of a robot in a world."""

    def __init__(self, model, robot):
        self.hold = [model.equality(f"{robot}/{side}_hold").id for side in SIDES]
        self.ball = [model.geom(f"{robot}/{side}_hand_collision").id for side in SIDES]
        self.things = [g for g in range(model.ngeom) if "/" not in model.body(int(model.geom_bodyid[g])).name]      # no body of a robot
        self.things = [g for g in self.things if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.steps = [0, 0]                                  # control steps for which each has held

    def set(self, model, data, closed):
        """Close or open them; one that is to close and has nothing to hold tries again next time."""
        for k, wanted in enumerate(closed):
            hold, ball = self.hold[k], self.ball[k]
            if not wanted:
                data.eq_active[hold] = 0
            elif not data.eq_active[hold] and self.touches(model, data, ball):
                body, at = int(model.geom_bodyid[ball]), data.geom_xpos[ball]
                model.eq_data[hold, 0:3] = data.xmat[body].reshape(3, 3).T @ (at - data.xpos[body])      # the point, seen from the hand
                model.eq_data[hold, 3:6] = at                                                              # and where it stays
                data.eq_active[hold] = 1
            self.steps[k] += int(data.eq_active[hold])

    def touches(self, model, data, ball):
        far = np.linalg.norm(data.geom_xpos[self.things] - data.geom_xpos[ball], axis=1) - model.geom_rbound[self.things] - model.geom_rbound[ball]
        return any(mujoco.mj_geomDistance(model, data, ball, g, 2 * REACH, None) <= REACH for g, d in zip(self.things, far) if d <= REACH)


def main():
    import svm
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--assets", default=str(svm.ASSETS))
    parser.add_argument("--bend", type=float, default=0.0, help="degrees by which the elbows are bent")
    args = parser.parse_args()
    release = svm.Release(args.assets)
    joints = list(release.meta["joint_names"])

    def world_with(height):
        spec = svm.boxes_spec([])
        spec.worldbody.add_geom(name="tube", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[0.024, 0.0, 0.0], fromto=[0.0, -1.0, height, 0.0, 1.0, height])
        return svm.build(release, spec, ("g1",), hands=("g1",))[0]
    # the arms up: shoulders and elbows such that the hands are as high as they can be, then bent
    world = world_with(3.0)
    at, data, model = world.pilots["g1"].at, world.data, world.model
    world.place("g1", 0.0, 0.0, 0.0)
    pose = data.qpos[at.qpos].copy()
    balls = [model.geom(f"g1/{side}_hand_collision").id for side in SIDES]

    def hands_at(shoulder, elbow):
        q = pose.copy()
        for side in SIDES:
            q[joints.index(f"{side}_shoulder_pitch_joint")], q[joints.index(f"{side}_elbow_joint")] = shoulder, elbow
            q[joints.index(f"{side}_shoulder_roll_joint")] = 0.12 if side == "left" else -0.12
            for name in ("shoulder_yaw", "wrist_roll", "wrist_pitch", "wrist_yaw"):
                q[joints.index(f"{side}_{name}_joint")] = 0.0
        data.qpos[at.qpos] = q
        mujoco.mj_forward(model, data)
        return q, data.geom_xpos[balls].mean(axis=0) - data.qpos[at.root_qpos: at.root_qpos + 3]
    limits = {name: model.jnt_range[model.joint(f"g1/{name}").id] for name in joints}
    grid = [(s, e) for s in np.linspace(*limits["left_shoulder_pitch_joint"], 60) for e in np.linspace(*limits["left_elbow_joint"], 40)]
    straight = max(grid, key=lambda g: hands_at(*g)[1][2])
    elbow = straight[1] - math.radians(args.bend) if straight[1] - math.radians(args.bend) > limits["left_elbow_joint"][0] else straight[1] + math.radians(args.bend)
    shoulder = min((s for s, _ in grid[::40]), key=lambda s: abs(hands_at(s, elbow)[1][0]) + 5.0 * (hands_at(s, elbow)[1][2] < 0.2))      # the hands above the hips, so that it hangs still
    q, up = hands_at(shoulder, elbow)
    height = release.stance[2] + 0.25 + up[2]                 # the feet are a quarter of a metre above the floor
    world = world_with(height)
    at, data, model = world.pilots["g1"].at, world.data, world.model
    world.place("g1", -up[0], 0.0, 0.0, z=0.25)
    data.qpos[at.qpos] = q
    data.ctrl[at.actuator] = q
    world.settle()
    hands, arms = Hands(model, "g1"), [k for k, name in enumerate(joints) if "shoulder" in name or "elbow" in name]
    began, most, z = data.qpos[at.root_qpos + 2], 0.0, []
    for step in range(400):                                   # five seconds closed, three open
        hands.set(model, data, (step < 250,) * 2)
        for _ in range(world.substeps):
            mujoco.mj_step(model, data)
        z.append(float(data.qpos[at.root_qpos + 2]))
        if 100 <= step < 250:
            most = max(most, float(np.abs(data.actuator_force[at.actuator][arms]).max()))
    held = max(abs(v - began) for v in z[:250])
    limit = float(np.abs(model.actuator_forcerange[at.actuator][arms]).max())
    print(f"tube at {height:.2f} m, elbows bent by {args.bend:.0f} degrees: for five seconds the hips stay within {100 * held:.0f} cm of where they were, {hands.steps[0]} and {hands.steps[1]} steps held; the busiest motor of the arms gives {most:.1f} of "
          f"{limit:.0f} N m; the hands open, and after {next((k - 249 for k in range(250, 400) if z[k] < z[249] - 0.2), 0) / 50:.2f} s the hips have fallen by 20 cm")
    good = hands.steps == [250, 250] and held < 0.25 and min(z[250:]) < z[249] - 0.2
    print("== HANDS:", "PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
