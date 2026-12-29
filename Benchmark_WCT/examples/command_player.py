#!/usr/bin/env python3
"""A player program for `benchmark/play.py --player NAME=command:...`, with no model behind it.

It reads one JSON line per turn on standard input, {"role", "system", "messages"}, and writes one JSON line,
{"reply": "..."}.  `system` holds the rules and the map of the arena; the last message holds the newest observation,
as a JSON object (see benchmark/brief.py).  A program that asks a language model sends `system` and `messages` to it
and passes on the text it gets back: the game reads the first JSON object in that text as the answer.

This one answers by itself: as the chaser it goes for the other robot; as the evader it runs to the point of the floor
that lies farthest from the chaser, of a few.
"""
import json
import math
import sys
import time

CORNERS = [(-4.5, -4.5), (-4.5, 4.5), (4.5, 4.5), (4.5, -4.5), (0.0, 4.8), (-4.8, 0.0), (4.8, 0.0)]


def answer(role, observation):
    me, other = observation["me"], observation["other"]
    if role == "chaser":
        return {"go": [other["x"], other["y"]]}
    far = max(CORNERS, key=lambda p: math.dist(p, (other["x"], other["y"])) - 0.5 * math.dist(p, (me["x"], me["y"])))
    return {"go": list(far)}


def main():
    for line in sys.stdin:
        turn = json.loads(line)
        observation = json.loads(turn["messages"][-1]["content"])
        began = time.process_time()
        reply = json.dumps(answer(turn["role"], observation))
        # for a game on the thinking clock: the tokens that a model wrote for this reply, or 0 and the processor time that a program took
        print(json.dumps({"reply": reply, "tokens": 0, "seconds": round(time.process_time() - began, 3)}), flush=True)


if __name__ == "__main__":
    main()
