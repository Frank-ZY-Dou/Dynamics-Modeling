#!/usr/bin/env python3
"""A brain for the onboard RGB camera track without a model: it looks for the other robot's colour in the picture.

As a chaser it goes for what it sees of the evader, and turns left to look for it when it sees nothing.  As an evader
it turns its back on the chaser and runs, and stands and watches when it has seen nothing for a while.  It knows what
every brain of the track is told (rgb.RULES): the two colours and where the camera looks.  It is the line to beat, and
an example of a brain: `play.py --track rgb --match seeker,rules`, or as a program of its own,

    python benchmark/play.py --track rgb --match mine,rules --player "mine=command:python benchmark/seeker.py" ...
"""
import base64
import io
import json
import math
import sys

import numpy as np
from PIL import Image

ACROSS, UPDOWN, PITCH, ABOVE = 85.0, 57.0, 27.0, 1.2      # the picture's angles, how far down the camera looks, metres up
LEAST = 14                                       # pixels of the other robot's colour that count as seeing it


def other_robot(rgb, role):
    """Where the other robot's colour is in a picture: the chaser is red, the evader blue."""
    r, g, b = (rgb[..., i].astype(np.float32) for i in range(3))
    if role == "chaser":
        return (b > 80) & (b > 1.5 * r) & (b > 1.25 * g)
    return (r > 80) & (r > 2.2 * b) & (g > 1.15 * b) & (r > 2.2 * g)       # red, but not the red of the Starter Plate


class Seeker:
    """reply(system, messages, picture) -> str."""

    def __init__(self, role):
        self.role, self.run = role, 0

    def __call__(self, system, messages, picture):
        rgb = np.asarray(Image.open(io.BytesIO(picture)).convert("RGB"))
        tall, wide = rgb.shape[:2]
        found = other_robot(rgb, self.role)
        if found.sum() < LEAST:
            if self.role == "chaser":
                return json.dumps({"go": [0.3, 1.5]})                     # turn left and look
            self.run -= 1
            return json.dumps({"go": [3.0, 0.0]} if self.run >= 0 else {"stand": True})
        focal = 0.5 * wide / math.tan(math.radians(ACROSS / 2))           # pixels, across
        down = 0.5 * tall / math.tan(math.radians(UPDOWN / 2))            # pixels, up and down; the horizon is the top row
        rows, columns = np.nonzero(found)
        bearing = math.atan((0.5 * wide - columns.mean()) / focal)        # to the left is positive
        below = math.radians(PITCH) + math.atan((rows.max() + 0.5 - down * math.tan(math.radians(PITCH))) / down)
        away = min(max(ABOVE / math.tan(max(below, math.radians(3.0))), 0.5), 12.0)     # where its feet touch the floor
        if self.role == "chaser":
            return json.dumps({"go": [round((away + 0.6) * math.cos(bearing), 2), round((away + 0.6) * math.sin(bearing), 2)]})
        self.run = 6                                                       # three seconds straight on after this
        return json.dumps({"go": [round(-3.0 * math.cos(bearing), 2), round(-3.0 * math.sin(bearing), 2)]})


def main():
    brain = None
    for line in sys.stdin:
        turn = json.loads(line)
        brain = brain or Seeker(turn["role"])
        reply = brain(turn["system"], turn["messages"], base64.b64decode(turn["image"]))
        print(json.dumps({"reply": reply}), flush=True)


if __name__ == "__main__":
    main()
