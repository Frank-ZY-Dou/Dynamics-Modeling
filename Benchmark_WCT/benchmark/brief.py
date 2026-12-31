"""The second version of what a language model is told as a player (the first is humanoid/llm.py and agents.observe).

Why (job 2273609, Haiku 5.5 as the chaser, never nearer than 6.8 m): its first answer was (1.09, -6.23), the end of
the first move in the list of moves over platforms, on the far side of the plate it stood on.  The robot ran east, had
to turn back west in a wide arc, and came to face the frontline board, where the released policy does not obey turns
(the reflex of diagnose.py) and crept along the board for some 20 s.  Every later point it named had its way round the
west end, so changing its mind did not matter.  The policy's part is not for this file.  The text's part is: the list
of moves read like a list of places to go, nothing said which way or how far the controller would go, `apart` and
`last` were never explained, and `apart` was a cost and not metres.

What is new, the same for every model and both roles, facts and no advice on tactics:
  - every field of the observation is explained;
  - `goal`: where the last answer really sends the robot, after it was moved clear of obstacles;
  - `way_to_goal` and `chaser_way`: metres along the planned way, and a point about 2 m along it;
  - the rules say that the way to a near point can be long, and that the moves over platforms are no places to go.
"""
from __future__ import annotations

import json
import math

import agents
import llm
import terrain

RULES = """You steer one humanoid robot in a game of chase tag (World Chase Tag rules, adapted to robots).

- Two robots, {robots}, {arena}.
- The chaser wins by touching the evader within {seconds:g} s; the evader wins by not being touched. A robot that falls
  loses, and so does one whose hips cross the line round the arena. {start}
- {turns} You name a point; the controller plans the
  way there round the obstacles, runs when it can, and turns and brakes by itself.
- {ways}
- The controller keeps its ways inside the line and brakes before it, but a robot that runs at the line slides on.
- A point closer than {goal_room:g} m to an obstacle, than {goal_chest:g} m to a beam or board at chest height, or than {goal_line:g} m to
  the line, is moved to the nearest point that far from all of them. Only a point within {at_it:g} m of the other robot is
  not: yours goes as near to that one as it can. Near a wall the controller brakes early and will not turn round
  for a point just behind the robot.
- Where its way leads over a platform, the controller may climb it, only by the measured moves in the map. It chooses
  them by itself; they are not places to go to or to stop at: a robot told to stand there goes on over it.
- Coordinates are metres: x east, y north, {span}. Headings are degrees, 0 = east, 90 = north.

Each observation holds:
  role, time, time_left    seconds
  me, other                position, height z of the hips, heading, speed in m/s, what the robot is on, whether it is down
  goal                     the point your robot is going to now, after your last answer (null: standing)
  way_to_goal              m: metres still to go along the planned way; via: a point about 2 m along it
  chaser_way               the shortest way from the chaser to the evader: m, metres along it; via: a point about 2 m
                           along it from the chaser
  last                     what has happened since you were asked last: start, going, arrived, standing, crossing or crossed (a
                           platform), missed (a move over a platform failed), stuck{thought}

Answer with one JSON object and nothing else, one of:
  {{"go": [x, y]}}                      go to that point on the floor
  {{"go": [x, y], "gait": "walk"}}      the same, at a walk
  {{"stand": true}}                     stay where you are
"""


# What the rules say of each arena: how it is filled, and what that means for the way to a point.  The words for the
# full arena, and for two robots under one controller, are those the models of matches 1 and 2 were given.
SETTING = {
    "levels": {"arena": "in a 12 x 12 m arena whose ground goes up and down: a ridge, stairs, ramps, stepped hills, waves and a field of uneven tiles",
               "start": "The chaser starts on the floor in the south; the evader starts on level ground.",
               "ways": "A ridge 0.75 m high lies from west to east across the middle, with a tower of 1.2 m on it. It is crossed by a stair\n  or a ramp on either side, run along from the stairs at its two ends, or rounded at the ends. The controller runs up and down\n"
                       "  stairs and ramps by itself, slower than on the floor, and takes stairs straight. Where the ground breaks off by more\n  than 0.17 m it can neither go up nor down. A point on a stair is moved to the nearest level place. In the map, `ground` tells\n"
                       "  the parts and the heights; in an observation, `ground` is the height of what a robot stands on, and z that of its hips above it.",
               "span": "the arena from -6 to 6 on both"},
    "wct_quad": {"arena": "in a 12 x 12 m arena full of platforms, beams and tube frames",
                 "start": "The chaser starts on the Starter Plate south of the arena; the evader starts on open floor.",
                 "ways": "The arena is divided by long structures, so the way to a point close by can be long.",
                 "span": "the arena from -6 to 6 on both"},
    "wct_quad_v4": {"arena": "in a 12 x 12 m arena full of platforms, beams and tube frames",
                    "start": "The chaser starts on the floor behind the Frontline, the long line of beams in the south of the arena; "
                             "the evader starts on open floor.",
                    "ways": "The arena is divided by long structures, so the way to a point close by can be long, and the floor "
                            "south of the Frontline cannot be reached on foot.",
                    "span": "the arena from -6 to 6 on both"},
    "kabaddi_court": {"arena": "on a kabaddi court, 10 m wide and 13 m long, with nothing standing on it",
                      "start": "The chaser starts at the middle of the south end line; the evader starts somewhere on the court.",
                      "ways": "Nothing stands in the way, so the way to a point is a straight line.",
                      "span": "the court from -5 to 5 in x and from -6.5 to 6.5 in y"},
    "khokho_court": {"arena": "on a kho-kho field, 16 m wide and 22 m long, with two posts on its long axis and nothing else "
                              "standing on it",
                     "start": "The chaser starts beside the south post; the evader starts somewhere on the field.",
                     "ways": "Only the two posts stand in the way, so the way to a point is nearly always a straight line.",
                     "span": "the field from -8 to 8 in x and from -11 to 11 in y"},
    "parkour_park": {"arena": "in a parkour park, 13 m wide and 10 m long: a climbing frame, a cube on its corner, monkey bars, "
                              "rails, balance bars, balls and a sign stand on its floor",
                     "start": "The chaser starts near the middle of the south edge; the evader starts on open floor.",
                     "ways": "Nothing here is climbed: the way to a point leads round the frames, and it may pass under the "
                             "monkey bars.",
                     "span": "the park from -6.5 to 6.5 in x and from -5 to 5 in y"},
    "rmua_2022": {"arena": "on the RoboMaster 2022 University AI Challenge field, 8.08 by 4.48 m, with nine fixed blocks "
                           "and, around the edge, a low wall with a fence on it",
                  "start": "The chaser starts facing north in the south-west starting square and the evader on open floor.",
                  "ways": "The ways round the blocks narrow near the walls and pass on either side of a small central block.",
                  "span": "the field from -4.04 to 4.04 in x and from -2.24 to 2.24 in y"},
    "wct_2017": {"arena": "in the arena of World Chase Tag 2 of 2017, 12.4 m square: beams, tables, two ramps and a caged "
                          "platform stand on its floor",
                 "start": "The chaser starts on the floor in front of the Starter Plate at the south edge; the evader starts on "
                          "open floor.",
                 "ways": "No structure here is walked under or climbed: the way to a point leads round them. A line of beams "
                         "lies across the south of the arena, and the ways round it are at its two ends.",
                 "span": "the arena from -6.2 to 6.2 in x and in y"},
    "wct_2026": {"arena": "in the 12 m arena of World Chase Tag's championship of 2026, full of platforms, beams and tube "
                          "frames inside a low sloping bank",
                 "start": "The chaser starts on the floor behind the front line, the long line of beams in the south; the "
                          "evader starts on open floor.",
                 "ways": "The floor that can be reached on foot is one long way: from the middle to the west side, north "
                         "round a platform and under a high beam to the floor between two towers. The south, the east and "
                         "the north-east cannot be reached.",
                 "span": "the arena from -6 to 6 on both"},
    "wct_meetup13": {"arena": "in the arena of World Chase Tag's Meetup 13 of 2016, 11.1 m wide and 9.6 m long: vault "
                              "boxes joined by single tubes, a six-sided box, benches and a tractor's tyre on the rubber "
                              "floor of a gym",
                     "start": "The chaser starts on open floor in the south; the evader starts on open floor.",
                     "ways": "Nothing here is climbed or walked under, and the tubes between the boxes close the way. The "
                             "east and the west of the floor meet only in the middle, in two narrow gaps on either side "
                             "of the six-sided box.",
                     "span": "the floor from -5.6 to 5.6 in x and from -4.8 to 4.8 in y"},
    "wct_2015": {"arena": "in the parkour gym of World Chase Tag's Ultimate Tag at The Chainstore of 2015, 20.8 m wide "
                          "and 11.9 m long: an open floor in the west with boxes, bars and a rail frame, blocks, "
                          "platforms and decks in the east",
                 "start": "The chaser starts on open floor in the south-west, facing north; the evader starts on open "
                          "floor.",
                 "ways": "Nothing here is climbed or walked under: the way to a point leads round the parts. In the east "
                         "one long way runs round the light blocks and the platform.",
                 "span": "the hall from -10.4 to 10.4 in x and from -5.95 to 5.95 in y"},
    "flight2018": {"arena": "in the Blacklist Flight Club arena of 2018, about 7.1 by 7.2 m, with two large decks, two "
                            "T-shaped structures, a narrow beam and a high tube frame over two benches",
                   "start": "The chaser starts on the floor in the east, beside the line, facing north; the evader starts on "
                            "open floor.",
                   "ways": "Nothing here is climbed or walked under: the floor that can be reached is a ring round the "
                           "structures, with a short dead end on each of the four sides.",
                   "span": "the arena from -3.56 to 3.56 in x and from -3.6 to 3.6 in y"},
    "wct_2021": {"arena": "in the garden arena of World Chase Tag's Backyard Flight Club of 2021, 13 m wide and 11.6 m long: "
                          "tables, beams, two towers and platforms in cages of tubes stand on its lawn",
                 "start": "The chaser starts on open lawn in the south; the evader starts on open lawn.",
                 "ways": "No structure here is climbed, and only the west one of the two towers in the north is walked under. "
                         "From the south the way to the rest of the lawn leads out to the west and round the north side. The "
                         "corners in the south-west and south-east are closed off.",
                 "span": "the arena from -6.5 to 6.5 in x and from -5.8 to 5.8 in y"},
    "wct_2016": {"arena": "in the arena of the first Chase Tag championship of 2016, 13.5 m wide and 13 m long: beams, tables, "
                          "two ramps, two towers and three platforms stand on its floor",
                 "start": "The chaser starts on the floor in front of the Starter Plate at the south edge; the evader starts on "
                          "open floor.",
                 "ways": "No structure here is walked under or climbed: the way to a point leads round them. A line of beams "
                         "lies across the south of the arena, and the ways round it are at its two ends.",
                 "span": "the arena from -6.75 to 6.75 in x and from -6.5 to 6.5 in y"},
    "wct_quad8": {"arena": "in World Chase Tag's small arena, 8.1 m square: two caged platforms, two frames of long boards and "
                           "the beams that join them stand in a ring round its middle",
                  "start": "The chaser starts in front of the Starter Plate at the south edge; the evader starts on the floor "
                           "outside the ring, on its west side.",
                  "ways": "The ring is closed to a walking robot, and two planks reach from it over the edge, so the ways are "
                          "narrow and lead round the outside of the ring; some end blind.",
                  "span": "the arena from -4.05 to 4.05 in x and in y"},
}
GENERATED = {"arena": "in a 12 x 12 m arena whose ground goes up and down: stairs, ramps, decks and blocks to climb onto, and tunnels or gates to run through",
             "start": "The chaser starts on the floor in the south; the evader starts on level ground.",
             "ways": "The arena is the same after half a turn. The controller runs up and down stairs and ramps by itself, slower than on the floor,\n  climbs onto decks and blocks of up to 0.8 m and drops off them, which takes it two to five seconds, and runs through tunnels and\n"
                     "  gates. A point on a stair is moved to the nearest level place. In the map, `ground` tells the parts and the heights; in an\n  observation, `ground` is the height of what a robot stands on, and z that of its hips above it.",
             "span": "the arena from -6 to 6 on both"}
LOW = (" Low passages, 0.8 m high,\n  lead through a wall or under a bridge: whoever's controller can crawls through them on hands and knees, which takes it six to ten\n  seconds from standing to standing"
       " (`through` in the list of moves), and has not fallen there.")
ROBOTS = {True: "the same model and the same controller", False: "the same model, each under a controller of its own"}
# ... and of an opponent that stands in for a person (humanoid/person.py): what it can do that a robot cannot
PERSON = ("yours under a controller, the other a stand-in for a person",
          """- The other one moves as a person does: it turns at once, never falls, and crosses platforms, boards and frames
  anywhere, at half its speed, but does not stop on them. It may be slower or faster than your robot: `other` gives its
  speed. The chaser_way of an observation is a robot's way: a person's can be shorter, and it is null where no robot's way
  joins the two.""")


# what a turn is while the world waits for the brains, and under a clock (humanoid/game.py play)
TURNS = {False: "Every 0.5 s you see where both robots are and answer where yours should go.",
         True: "You see where both robots are and answer where yours should go. The game does not wait while you think: every\n"
               "  {clock:g} tokens that you write, thinking included, take 1 s of the game (rounded up to a tenth). Until your answer is there your robot goes\n"
               "  on to your last point (before your first answer it stands), and the other robot moves on as well. Then your new\n"
               "  answer counts, and you are asked again at once, but not more than twice a second."}
THOUGHT = "\n  thought                  seconds of the game that your last answer took (null before the first)"


def rules(seconds, arena="wct_quad_v4", same_controller=True, person=False, clock=None, crossings=False):
    """The rules as a model gets them, for one arena (the name of its file).  person: whether the other robot is a stand-in for a
    person.  clock: tokens per second if the game does not wait for the brains.  crossings: whether this robot has proven moves over platforms."""
    setting = dict(SETTING[arena] if arena in SETTING else GENERATED)
    if arena.startswith("map_") and int(arena[4:]) >= 200:                    # arena/generate.py, BURROWS
        setting["ways"] += LOW
    if crossings and "climbed" in setting["ways"]:
        setting["ways"] += " The only exceptions are the moves in the map."
    if person:
        setting["start"] += "\n" + PERSON[1]
    return RULES.format(seconds=seconds, goal_room=agents.GOAL_ROOM, goal_chest=agents.GOAL_CHEST, goal_line=terrain.GOAL_LINE, at_it=agents.AT_IT,
                        turns=TURNS[bool(clock)].format(clock=clock or 0), thought=THOUGHT if clock else "",
                        robots=PERSON[0] if person else ROBOTS[same_controller], **setting)


def way_between(floor, start, goal, ahead=2.0):
    """{"m": metres along the quickest way, "via": a point about `ahead` metres along it}, or None without a way."""
    cost = floor.reach(*goal, towards=True)
    if not math.isfinite(cost[floor.index(*start)]):
        return None
    here, points, extra = tuple(start), [], 0.0
    for _ in range(4):                                            # a way may lead over a few platforms
        part, door = floor.way(cost, *here, longest=1e9)
        points += [tuple(float(v) for v in p) for p in part]
        if door is None:
            break
        here = tuple(float(v) for v in floor.doors[door].end)
        points.append(here)
    length, via = extra, None
    for a, b in zip(points, points[1:]):
        length += math.dist(a, b)
        if via is None and length >= ahead:
            via = b
    via = via or (points[-1] if points else tuple(goal))
    return {"m": round(length, 1), "via": [round(via[0], 1), round(via[1], 1)]}


class BriefPlayer(llm.TextPlayer):
    """llm.TextPlayer with the rules above and the ways added to every observation."""

    def __init__(self, reply, role, seconds, arena_map, floor, memory=6, arena="wct_quad_v4", same_controller=True, person=False,
                 clock=None):
        super().__init__(reply, role, seconds, arena_map, memory)
        self.floor, self.goal, self.clock, self.tokens, self.computed, self.thought = floor, None, clock, None, None, None
        self.system = (rules(seconds, arena, same_controller, person, clock, bool(floor.doors))
                       + f"\nYou are the {role}.\n\nThe arena (fixed for the whole chase):\n"
                       + json.dumps(arena_map, separators=(",", ":")))

    def seen(self, obs):
        me, other = (obs["me"]["x"], obs["me"]["y"]), (obs["other"]["x"], obs["other"]["y"])
        chaser, evader = (me, other) if obs["role"] == "chaser" else (other, me)
        return {"role": obs["role"], "time": obs["time"], "time_left": obs["time_left"], "me": obs["me"],
                "other": obs["other"], "goal": None if self.goal is None else [round(float(v), 2) for v in self.goal],
                "way_to_goal": None if self.goal is None else way_between(self.floor, me, self.goal),
                "chaser_way": way_between(self.floor, chaser, evader), "last": obs["last"],
                **({"thought": self.thought} if self.clock else {})}

    def act(self, observation):
        answer = super().act(self.seen(observation))
        self.goal = agents.read(answer, self.floor, observation)[0]
        self.tokens = getattr(self.reply, "tokens", 0)       # what it wrote for this answer, for a game under a clock
        self.computed = getattr(self.reply, "seconds", None if self.tokens else 0.0)     # and how long a program computed that writes nothing
        if self.clock and self.tokens is not None:
            self.thought = round(self.tokens / self.clock + (self.computed or 0.0), 2)
        return answer
