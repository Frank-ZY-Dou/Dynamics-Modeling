"""The onboard RGB camera track: a brain that is given only the picture from its robot's own camera.

It is not told where it is, where the other robot is, or what the arena looks like.  Every 0.5 s of simulated time it
gets one picture (humanoid/camera.py) with the time, its speed and what became of its last answer, and it answers in
its robot's own frame:

    {"go": [ahead, left]}                    metres ahead of the robot and to its left, at this moment
    {"go": [ahead, left], "gait": "walk"}    the same without running
    {"stand": true}                          stand where it is

The answer is turned into a point of the arena here, and from there on the game is the game of the global
information track: the same driver plans the way and the same controller moves the body.

A brain is anything `reply(system, messages, picture) -> str`: picture is the PNG of this turn; messages are the last
turns as text, without their pictures (a brain that wants to remember pictures keeps them itself).
"""
from __future__ import annotations

import hashlib
import io
import json
import math

from PIL import Image

import agents
import camera
import llm
import players

RULES = """You steer one humanoid robot in a game of chase tag (World Chase Tag rules, adapted to robots).

- Two robots, the same model and the same controller, in a 12 x 12 m arena full of platforms, beams and tube frames,
  with a line on the floor round it. The chaser is red, the evader is blue.
- The chaser wins by touching the evader within {seconds:g} s; the evader wins by not being touched. A robot that falls
  loses, and so does one whose hips cross the line round the arena. {start}
- You are not told where the robots are. Every 0.5 s you get one picture from the camera on your robot's chest,
  {width} x {height} pixels. The camera is about {above:.1f} m above the floor and looks ahead and {pitch:.0f} degrees
  down. The picture spans {across:.0f} degrees from left to right and {updown:.0f} degrees from top to bottom, so the
  horizon lies along its top edge. Your robot's own arms and legs can be in it. The floor is tiled in squares of 1 m.
- You answer where your robot should go, as a point in its own frame at this moment: metres ahead of it and metres to
  its left (negative: behind it, to its right). The controller plans the way there round the obstacles, runs when it
  can, and turns by itself. To look round, name a point beside or behind the robot.
- A point too close to an obstacle or to the line is moved to the nearest free place. The controller keeps its ways inside
  the line and brakes before it, but a robot that runs at the line slides on.
- With each picture you get: role, time and time_left in seconds, your speed in m/s, and last: what has
  happened since: start, going, arrived, standing, crossing or crossed (a platform), missed (a move over a platform failed), stuck.

Answer with one JSON object and nothing else, one of:
  {{"go": [ahead, left]}}                    go to that point
  {{"go": [ahead, left], "gait": "walk"}}    the same, at a walk
  {{"stand": true}}                          stay where you are
"""


# Where the chaser starts, by the arena's file: on the Starter Plate in version 3 of the 12 m arena, whose words these are
# and stay (its records were played with them); on the floor behind the Frontline in version 4.
PLATE = "The chaser starts on a red plate just outside the arena; the evader starts on open floor."
START = {"wct_quad_v4": "The chaser starts on the floor inside the arena, behind the long line of beams in its south; the evader "
                        "starts on open floor."}


def to_png(picture):
    data = io.BytesIO()
    Image.fromarray(picture).save(data, "PNG")
    return data.getvalue()


def to_arena(answer, me):
    """An answer in the robot's own frame as an answer in the arena's frame (agents.read); None if it is not one."""
    if not isinstance(answer, dict):
        return None
    go, stand = answer.get("go"), answer.get("stand")
    if stand is True and "go" not in answer:
        return {"stand": True}
    if stand not in (None, False) or not isinstance(go, (list, tuple)) or len(go) != 2 or not all(map(agents.number, go)):
        return None
    ahead, left = map(float, go)
    turn = math.radians(me["heading"])
    out = {"go": [round(me["x"] + ahead * math.cos(turn) - left * math.sin(turn), 3),
                  round(me["y"] + ahead * math.sin(turn) + left * math.cos(turn), 3)]}
    if "gait" in answer:
        out["gait"] = answer["gait"]
    return out


class RgbPlayer:
    """A player that asks `reply(system, messages, picture)` for every answer.  Keeps the last `memory` turns as text.
    shown: for every turn what the brain was given, with the SHA-256 of the picture's pixels in place of the picture."""

    def __init__(self, reply, role, seconds, world, lens, memory=6, size=camera.SIZE, keep=None, arena="wct_quad"):
        self.reply, self.role, self.seconds, self.memory, self.keep = reply, role, seconds, memory, keep
        self.start = START.get(arena.removesuffix("_walls"), PLATE)
        self.eye = camera.Eye(world, role, lens, size)
        self.system, self.messages, self.replies, self.shown = None, [], [], []

    def given(self, observation):
        """(what the brain is told beside the picture, the picture)."""
        picture = self.eye.picture()
        if self.system is None:                              # now the camera's height is known
            self.system = RULES.format(seconds=self.seconds, start=self.start, above=float(self.eye.place()[0][2]), **self.eye.facts) \
                + f"\nYou are the {self.role}.\n"
        told = {"role": observation["role"], "time": observation["time"], "time_left": observation["time_left"],
                "speed": observation["me"]["speed"], "last": observation["last"]}
        self.shown.append({**told, "picture": hashlib.sha256(picture.tobytes()).hexdigest()})
        if self.keep:
            self.keep.mkdir(parents=True, exist_ok=True)
            Image.fromarray(picture).save(self.keep / f"{self.role}_t{len(self.shown):03d}.png")
        return told, picture

    def act(self, observation):
        told, picture = self.given(observation)
        self.messages.append({"role": "user", "content": json.dumps(told, separators=(",", ":"))})
        text = self.reply(self.system, self.messages[-(2 * self.memory - 1):], to_png(picture))
        self.replies.append(text)
        self.messages.append({"role": "assistant", "content": text if isinstance(text, str) else ""})
        return to_arena(llm.parse(text), observation["me"]) or {"invalid": text}


class ReplayedRgb(RgbPlayer):
    """An RgbPlayer that gives the recorded replies and checks that it sees what was seen."""

    def __init__(self, rows, role, seconds, world, lens, arena="wct_quad"):
        super().__init__(players.Recorded(rows), role, seconds, world, lens, arena=arena)

    def act(self, observation):
        self.reply.check(observation)
        row = self.reply.rows[self.reply.turn]
        answer = super().act(observation)
        if self.shown[-1] != row["shown"]:
            raise players.Diverged(f"decision {self.reply.turn} at {row['observation']['time']} s: the brain is given "
                                   f"{players.first_difference(self.shown[-1], row['shown'], 'shown')}")
        if answer != row["answer"]:
            raise players.Diverged(f"decision {self.reply.turn}: the reply reads as {answer}, the record has {row['answer']}")
        return answer
