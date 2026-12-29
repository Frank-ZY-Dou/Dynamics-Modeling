"""The text a language model gets as a player of a chase, and how its reply becomes an answer (agents.py).

No model is called here: `TextPlayer` runs any `reply(system, messages) -> str`, and `Echo` is a stand-in that answers
like the fixed rules but through the same text, to test the prompt and the parsing without paying for a model.

The system text holds the rules and the map, which stay the same for a whole chase (a provider can cache them); each
turn adds one observation and asks for one JSON answer.  A reply that holds no valid answer counts as standing.
"""
from __future__ import annotations

import json
import re

import agents

RULES = """You steer one humanoid robot in a game of chase tag (World Chase Tag rules, adapted to robots).

- Two robots, the same model and the same controller, in a 12 x 12 m arena full of platforms, beams and tube frames.
- The chaser wins by touching the evader within {seconds:g} s; the evader wins by not being touched. A robot that falls, or
  whose hips cross the line round the arena, loses. The evader starts on open floor.
- Every 0.5 s you see where both robots are and answer where yours should go. The controller plans the way around
  obstacles and runs when it can; it climbs over a platform only along the measured moves listed in the map.
- A point closer than {goal_room:g} m to an obstacle, or than {goal_chest:g} m to a beam or board at chest height, is
  moved to the nearest point that far from all of them, unless the other robot stands there. Near a wall the controller
  brakes early and will not turn round for a point just behind the robot.
- Coordinates are metres: x east, y north, the arena from -6 to 6 on both. Headings are degrees, 0 = east, 90 = north.

Answer with one JSON object and nothing else, one of:
  {{"go": [x, y]}}                      go to that point on the floor
  {{"go": [x, y], "gait": "walk"}}      the same, never running
  {{"stand": true}}                     stay where you are
"""


def system_text(role, seconds, arena_map):
    return (RULES.format(seconds=seconds, goal_room=agents.GOAL_ROOM, goal_chest=agents.GOAL_CHEST) + f"\nYou are the {role}.\n\nThe arena (fixed for the whole chase):\n"
            + json.dumps(arena_map, separators=(",", ":")))


def turn_text(observation):
    return json.dumps(observation, separators=(",", ":"))


def parse(reply):
    """The first JSON object in a reply, with whatever is in it, or None."""
    if not isinstance(reply, str):
        return None
    for match in re.finditer(r"\{", reply):
        try:
            return json.JSONDecoder().raw_decode(reply, match.start())[0]
        except (json.JSONDecodeError, RecursionError):
            continue
    return None


class TextPlayer:
    """A player that asks `reply(system, messages)` for every answer.  Keeps the last `memory` turns."""

    def __init__(self, reply, role, seconds, arena_map, memory=6):
        self.reply, self.memory = reply, memory
        self.system = system_text(role, seconds, arena_map)
        self.messages, self.replies = [], []

    def act(self, observation):
        self.messages.append({"role": "user", "content": turn_text(observation)})
        text = self.reply(self.system, self.messages[-(2 * self.memory - 1):])
        self.replies.append(text)
        self.messages.append({"role": "assistant", "content": text if isinstance(text, str) else ""})
        return parse(text) or {"invalid": text}


class Echo:
    """A stand-in for a model: reads the observation back out of the text and answers like the fixed rules."""

    def __init__(self, role, floor=None, rng=None):
        self.player = agents.RuleChaser() if role == "chaser" else agents.RuleEvader(floor, rng)

    def __call__(self, system, messages):
        return "Thinking it over.\n" + json.dumps(self.player.act(json.loads(messages[-1]["content"])))
