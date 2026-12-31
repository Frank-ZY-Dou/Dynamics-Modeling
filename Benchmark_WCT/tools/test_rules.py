#!/usr/bin/env python3
"""The rules of the game, tried case by case: what the referee says, how an answer is read, what thinking costs, what a folder must hold to be counted.

    python tools/test_rules.py          no simulation, a few seconds; needs numpy and mujoco to be installed

Each case is a situation in which version 1 of the game, or a careless change to this one, gave the wrong verdict (docs/SCORING.md)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "humanoid"), str(ROOT / "benchmark")]
import agents            # noqa: E402
import course            # noqa: E402
import game              # noqa: E402
import leaderboard       # noqa: E402
import llm               # noqa: E402
import referee           # noqa: E402
import rgb               # noqa: E402
import scoring           # noqa: E402
import terrain           # noqa: E402

LINE = 6.0 + terrain.LINE, 6.0 + terrain.LINE
up, lying, low = (0.0, 0.0, 0.75, 0.0, 1.0), (0.0, 0.0, 0.90, 0.0, 0.1), (0.0, 0.0, 0.30, 0.0, 0.9)
bad = []


def case(what, got, wanted):
    if got != wanted:
        bad.append(what)
        print(f"FAIL  {what}: {got!r} and not {wanted!r}")


def fallen_at(poses):
    """(step at which Footing says that the robot has fallen, step from which the fall counts), or None."""
    feet = referee.Footing()
    for step, pose in enumerate(poses):
        if feet.look(step, pose):
            return step, feet.since
    return None


# ---- the referee
v = referee.verdict
case("a touch ends the chase", v(True, {}, {}), ("tag", None))
case("a touch in the step in which the evader leaves counts first", v(True, {"evader": 9}, {}), ("tag", None))
case("an evader that leaves is out", v(False, {"evader": 9}, {}), ("evader out", 9))
case("both leave: the chaser had something to do", v(False, {"evader": 9, "chaser": 9}, {}), ("chaser out", 9))
case("the one that went down first has fallen", v(False, {}, {"chaser": 80, "evader": 75}), ("evader fell", 75))
case("both fall at once: the chaser has lost the chase", v(False, {}, {"evader": 75, "chaser": 75}), ("chaser fell", 75))
case("the chaser was down before the evader left", v(False, {"evader": 80}, {"chaser": 70}), ("chaser fell", 70))
case("the evader was down before the chaser left", v(False, {"chaser": 80}, {"evader": 70}), ("evader fell", 70))
case("the evader leaves as the chaser goes down: the chaser had something to do", v(False, {"evader": 80}, {"chaser": 80}), ("chaser fell", 80))
case("nothing has happened", v(False, {}, {}), None)
case("feet over the line, hips on it", referee.hips_out((6.02, 0.0), LINE), False)
case("hips over the line", referee.hips_out((0.0, -6.03), LINE), True)
case("a robot that stands is not down", referee.is_down(up), False)
case("hips low", referee.is_down(low), True)
case("a robot that climbs over a board on its belly is not", referee.is_down(lying), False)
case("... nor has it fallen after almost five seconds of that", fallen_at([up] * 10 + [lying] * 240 + [up] * 60), None)
case("one that stays there has, from when it lay down", fallen_at([up] * 10 + [lying] * 300), (10 + referee.LIES, 10))
case("one that climbs and then falls to the floor: from when it lay low", fallen_at([up] * 10 + [lying] * 60 + [low[:4] + (0.1,)] * 40), (70 + referee.FALLEN, 70))
case("a fall counts from its beginning", fallen_at([up] * 10 + [low] * 40), (10 + referee.FALLEN, 10))
case("a stumble is no fall", fallen_at([up] * 5 + [low] * 20 + [up] * 60), None)
case("a bounce does not start the count again", fallen_at([up] * 5 + [low] * 20 + [up] * referee.BOUNCE + [low] * 30), (5 + referee.FALLEN, 5))
case("who has got up starts anew", fallen_at([up] * 5 + [low] * 20 + [up] * (referee.BOUNCE + 1) + [low] * 30), (26 + referee.BOUNCE + referee.FALLEN, 26 + referee.BOUNCE))


def down_since(poses):
    """The step since which a robot is down after some poses, or None if it is not."""
    feet = referee.Footing()
    for step, pose in enumerate(poses):
        feet.look(step, pose)
    return feet.since if feet.down else None


case("down at the end, after a stumble long over", down_since([low] * 20 + [up] * 19 + [low]), 39)

# ---- the same in the loop of the game, with robots that do what a script says
import mujoco            # noqa: E402

import svm               # noqa: E402


class Scripted:
    """A world whose robots stand where a script puts them: script(robot, ms) -> (x, y, hips, upright), touch(ms) -> None, or whether an arm touches."""
    dt, substeps, hands, lift, below = 0.02, 4, {}, None, None

    def __init__(self, script, touch):
        self.model = mujoco.MjModel.from_xml_path(str(referee.ARENA))
        self.data, self.pilots, self.script, self.touch, self.ms = mujoco.MjData(self.model), dict.fromkeys(("chaser", "evader")), script, touch, 0
        self.asked = 0

    def pose(self, name):
        x, y, z, upright = self.script(name, self.ms)
        return x, y, z, 0.0, upright

    hips = pose                                                                          # all on one floor

    def velocity(self, name):
        return 0.0, 0.0

    def speed(self, name):
        return 0.0

    def step(self, commands, judge=None):
        said = []
        for k in range(self.substeps):
            if k:
                self.ms += 5
                said.append((5 * k / 1000, judge(self)))
        self.ms += 5
        return [(at, what) for at, what in said if what is not None]

    hand_over = place = lambda self, *a, **k: None
    settle = lambda self: None                                                           # noqa: E731


def chase(script, touch=lambda ms: None, seconds=1.0, arena=referee.ARENA, world=Scripted):
    """(outcome, seconds) of a chase in which the robots do what the script says."""
    world = world(script, touch)
    kept = svm.build, game.touching, game.touched, game.over_line
    svm.build = lambda *a, **k: (world, None)
    game.touching, game.touched, game.over_line = lambda w: w.touch(w.ms), lambda *a: set(), lambda *a: False
    one = type("Release", (), {"policy": None, "meta": {}})()
    with tempfile.TemporaryDirectory() as there:
        moves = Path(there) / "moves.json"
        moves.write_text('{"trials": {"up": [], "over": []}}')
        try:
            told, *_ = game.play(one, moves, 0, {"chaser": "still", "evader": "still"}, "plate", 0.30, seconds, arena=arena)
        finally:
            svm.build, game.touching, game.touched, game.over_line = kept
    return told["outcome"], told["seconds"]


STANDS, LIES = (0.75, 1.0), (0.20, 0.1)
where = {"chaser": (0.0, -4.0), "evader": (3.0, 4.0)}


def script(chaser=lambda ms: False, evader=lambda ms: False, out=lambda name, ms: False):
    """Robots that stand still, but lie where chaser(ms) or evader(ms) says so, and are over the line where out(name, ms) does."""
    lies = {"chaser": chaser, "evader": evader}
    return lambda name, ms: (*((6.2, 0.0) if out(name, ms) else where[name]), *(LIES if lies[name](ms) else STANDS))


never = lambda ms: False                                                                 # noqa: E731
case("nothing happens: the evader has got away", chase(script()), ("evaded", 1.0))
case("a touch between two control steps", chase(script(), lambda ms: True if ms == 405 else None), ("tag", 0.405))
case("a touch in the last control step", chase(script(), lambda ms: False if ms == 995 else None), ("tag", 0.995))
case("a chaser that falls into the evader has not caught it", chase(script(lambda ms: ms >= 300), lambda ms: True if ms >= 300 else None), ("chaser fell", 0.3))
case("a chaser that touches and then falls has", chase(script(lambda ms: ms >= 310), lambda ms: True if ms >= 305 else None), ("tag", 0.305))
case("one that falls and gets up may touch again", chase(script(lambda ms: 200 <= ms < 400), lambda ms: True if ms >= 405 else None), ("tag", 0.405))
case("a fall counts from its beginning in the game", chase(script(evader=lambda ms: ms >= 300)), ("evader fell", 0.3))
case("down when the time is up is fallen", chase(script(evader=lambda ms: ms >= 900)), ("evader fell", 0.9))
case("down once and up again when the time is up is not", chase(script(evader=lambda ms: 700 <= ms < 900)), ("evaded", 1.0))
case("an evader that runs off is caught", chase(script(out=lambda name, ms: name == "evader" and ms >= 500)), ("evader out", 0.5))
case("a touch in the step in which it runs off", chase(script(out=lambda name, ms: name == "evader" and ms >= 500), lambda ms: True if ms == 490 else None), ("tag", 0.49))
case("both run off at once", chase(script(out=lambda name, ms: ms >= 500)), ("chaser out", 0.5))
case("the chaser lies as the evader runs off", chase(script(lambda ms: ms >= 400, out=lambda name, ms: name == "evader" and ms >= 500)), ("chaser fell", 0.4))
case("the evader lies as the chaser runs off", chase(script(evader=lambda ms: ms >= 400, out=lambda name, ms: name == "chaser" and ms >= 500)), ("evader fell", 0.4))
case("the evader lies as the chaser touches it: who can still be touched is still in the chase", chase(script(evader=lambda ms: ms >= 400), lambda ms: True if ms >= 450 else None), ("tag", 0.45))
case("one goes down before the other, and both stay there", chase(script(lambda ms: ms >= 320, lambda ms: ms >= 300)), ("evader fell", 0.3))

# ---- the arenas: the line that is judged is the line that is painted, and whoever starts, starts on the floor
for key, entry in json.loads((ROOT / "leaderboard.json").read_text())["arenas"].items():
    field = mujoco.MjModel.from_xml_path(str(ROOT / "arena" / f"{entry['file']}.xml"))
    case(f"{key}: hips are out where the painted line ends", {float(min(field.geom(f"line_{side}").size[:2])) for side in ("east", "west", "north", "south")}, {terrain.LINE})


def start_of(arena):
    """{robot: (x, y, z)} as a game places them."""
    placed = {}

    class Placing(Scripted):
        def __init__(self, *a):
            super().__init__(*a)
            self.model = mujoco.MjModel.from_xml_path(str(ROOT / "arena" / f"{arena}.xml"))
            self.data = mujoco.MjData(self.model)

        def place(self, name, x, y, yaw, z=0.0, seed=0):
            placed[name] = z
    chase(script(), arena=ROOT / "arena" / f"{arena}.xml", world=Placing)
    return placed


for key, entry in json.loads((ROOT / "leaderboard.json").read_text())["arenas"].items():
    case(f"{key}: both robots start on the floor", start_of(entry["file"]), {"chaser": 0.0, "evader": 0.0})

# ---- answers
half = 6.0
parts = {"block_top": (np.array([-1.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.0]))}
floor = terrain.FloorMap(parts, radius=0.30, bounds=(half, half))
at = lambda x, y, on="floor": {"other": {"x": x, "y": y, "on": on}}                     # noqa: E731
read = lambda answer, seen=at(4.0, 4.0): agents.read(answer, floor, seen)               # noqa: E731
case("an open point stays where it is", read({"go": [3.0, -3.0]})[0], floor.point(floor._cell(3.0, -3.0)))
goal = read({"go": [1.2, 0.0]})[0]
case("a point beside a block moves out", goal is not None and floor.gear[floor._cell(*goal)] >= agents.GOAL_ROOM - 1e-9, True)
goal, _, valid, after = read({"go": [1.4, 0.0]}, at(1.45, 0.0))
case("a point at the other robot stays with it, however narrow", valid and after == (1.45, 0.0) and np.hypot(goal[0] - 1.45, goal[1]) < 0.15, True)
case("... but not if that one stands on a structure", read({"go": [1.4, 0.0]}, at(1.45, 0.0, "block_top"))[3], None)
goal = read({"go": [-300.0, 0.0]})[0]
case("a point far outside leads to a roomy place inside the line", floor.gear[floor._cell(*goal)] >= agents.GOAL_ROOM - 1e-9 and floor.edge[floor._cell(*goal)] >= terrain.GOAL_LINE - 1e-9, True)
for name, answer in (("no object", "go"), ("a word for a number", {"go": ["1", 2]}), ("true for a number", {"go": [True, 2]}), ("one number", {"go": [1]}), ("nan", {"go": [float("nan"), 1]}),
                     ("a number of three hundred digits", {"go": [10 ** 300, 1]}), ("go and stand at once", {"go": [1, 1], "stand": True}), ("an unknown gait", {"go": [1, 1], "gait": "fly"})):
    case(f"{name} is no answer", read(answer)[2], False)
case("stand", read({"stand": True})[:3], (None, None, True))
case("run is taken for no gait", read({"go": [3.0, -3.0], "gait": "run"})[1:3], (None, True))
case("the first object of a reply counts, with what is in it", llm.parse('I go. {"why": {"gap": 3}, "go": [1, 2]} {"go": [3, 4]}'), {"why": {"gap": 3}, "go": [1, 2]})
case("a reply without one", llm.parse("{go: [1, 2]}"), None)
me = {"x": 1.0, "y": 2.0, "heading": 90}
case("a point in the robot's own frame", rgb.to_arena({"go": [2, 1]}, me), {"go": [0.0, 4.0]})
for name, answer in (("a word for a number", {"go": ["1", 2]}), ("true for a number", {"go": [True, 2]}), ("go and stand at once", {"go": [1, 1], "stand": True})):
    case(f"{name} is no answer there either", rgb.to_arena(answer, me), None)


# ---- the measurements: every controller has been asked in the same way how much room it needs, and is steered with what came of it
for key, entry in json.loads((ROOT / "leaderboard.json").read_text())["cerebellums"].items():
    table = json.loads((ROOT / entry["data"] / "motion.json").read_text())
    tried, said = table.get("course", {}), lambda some: [(t["room"], t["late"], len(t["longer"])) for t in some]
    case(f"{key}: the same trials for its room as for all, in every arena of the league", {a: said(t["first"]) for a, t in tried.items()}, {a: [(*way, len(course.FIRST)) for way in course.WAYS] for a in course.ARENAS})
    case(f"{key}: who led there played again, and nobody else", {a: said(t["again"]) for a, t in tried.items() if "again" in t},
         {a: [(*course.WAYS[n], len(course.AGAIN)) for n in (0, k)] for a, t in tried.items() if (k := course.rival(t["first"])) is not None})
    case(f"{key}: the driver keeps the room that they chose", table.get("room"), {a: course.chosen(t) for a, t in tried.items()})


# ---- the thinking clock
class Says:
    reply = True

    def __init__(self, tokens, computed=None):
        self.tokens, self.computed = tokens, computed


def steps(*told):
    try:
        return game.thinking_steps("chaser", Says(*told), 1000.0, 0.02)[2]
    except ValueError:
        return "refused"


case("1,000 tokens take a second", steps(1000), 50)
case("one token takes a tenth of a second, the beat of the driver", steps(1), 5)
case("a hundred tokens take no more", steps(100), 5)
case("a program pays the time it computes, in tenths of a second", steps(0, 0.13), 10)
case("a program that computes no time answers at once", steps(0, 0.0), 0)
case("a program that does not say how long it computed", steps(0), "refused")
for name, told in (("no number", (None,)), ("less than nothing", (-5,)), ("half a token", (0.5,)), ("true", (True,)), ("less than no time", (0, -1.0)), ("endless time", (0, float("inf")))):
    case(f"{name} is no count", steps(*told), "refused")
case("the fixed rules take no time", game.thinking_steps("chaser", object(), 1000.0, 0.02)[2], 0)
planner = type("Planner", (), {"takes_time": True, "tokens": 0, "computed": 0.13})()
case("the planner pays like anybody else's program", game.thinking_steps("chaser", planner, 1000.0, 0.02)[2], 10)
case("a brain is asked and answers on the driver's beat", (agents.DECIDE_EVERY % game.BEAT, game.BEAT), (0, 5))

# ---- the clock of a chase
end = lambda how, t: {"outcome": how, "seconds": t}                                     # noqa: E731
case("a tag", scoring.free(end("tag", 7.0)), 7.0)
case("an evader that falls is caught there", scoring.free(end("evader fell", 7.0)), 7.0)
case("an evader that runs off is caught there", scoring.free(end("evader out", 7.0)), 7.0)
case("a chaser that falls has lost the chase", scoring.free(end("chaser fell", 7.0)), 30.0)
case("a chaser that runs off has lost the chase", scoring.free(end("chaser out", 7.0)), 30.0)

# ---- what is counted
with tempfile.TemporaryDirectory() as there:
    there = Path(there)

    def put(index, chaser, evader, seed, **more):
        label = f"g{index:02d}_{chaser}_vs_{evader}_seed{seed}"
        (there / f"{label}.result.json").write_text(json.dumps({"label": label, "index": index, "chaser": chaser, "evader": evader, "seed": seed, "game": 2, "limit": 30.0, "states_sha256": "0", "summary": end("tag", 9.0), **more}))
        (there / f"{label}.decisions.jsonl").write_text('{"player": "chaser"}\n{"player": "evader"}\n')

    def whole(**more):
        try:
            return len(scoring.whole(there, **more))
        except ValueError:
            return "refused"
    put(0, "a", "b", 0), put(1, "b", "a", 0)
    case("a whole match", whole(pairs=[("a", "b")], seeds=[0], game=2, limit=30.0), 2)
    case("a match of another version", whole(game=1), "refused")
    case("a match that lacks a start", whole(seeds=[0, 1]), "refused")
    put(1, "b", "a", 0, error="the disk was full")
    case("a game with a fault", whole(), "refused")
    put(1, "b", "a", 0)
    (there / "g01_b_vs_a_seed0.decisions.jsonl").write_text('{"player": "chaser"}\n')
    case("a game without the answers of one robot", whole(), "refused")
    put(1, "b", "a", 0), put(2, "a", "b", 1)
    case("a start played in one role only", whole(), "refused")
    put(3, "b", "a", 1), put(9, "a", "b", 1)
    case("a chase played twice", whole(), "refused")

body = leaderboard.reference()


def fair(track="global", clock=None, chaser="q", evader="rules", brain=None, **side):
    """Whether the board takes a game whose evader runs under the reference with something else about it."""
    g = {"label": "g", "chaser": chaser, "evader": evader, "brain": brain or {"chaser": chaser, "evader": evader}, "cerebellum": {"chaser": body, "evader": {**body, **side}}}
    try:
        leaderboard.fair({0: g}, track, clock)
        return True
    except ValueError:
        return False


case("an exam as it should be", (fair(), fair(clock=scoring.CLOCK), fair("rgb")), (True, True, True))
case("the opponent sees what it should not", fair(sees_robots=True), False)
case("the opponent is a stand-in with a pace of its own", fair(pace=0.0), False)
case("the opponent has other crossings", fair(doors="runs/doors.json"), False)
case("another brain than the name says", fair(brain={"chaser": "search", "evader": "rules"}), False)
case("a faster clock", fair(clock=2000.0), False)
case("a program that knows all in the camera track", fair("rgb", chaser="search"), False)

draw = "6770124:5c122574c3c9343616606f9a70b9e61af9ad751a9198b2f212f398f6f34fad82"
seeds = scoring.exam_seeds(draw)
case("the starts of a draw", (len(set(seeds)), seeds[:8], min(seeds[8:]) >= scoring.DRAWS), (16, list(range(8)), True))
case("a draw gives no start twice", all(len(set(scoring.drawn(f"{k}:{'0' * 64}", 64))) == 64 for k in range(1, 40)), True)
for name, told in (("a word", "yes"), ("the name of a commit", "0" * 40), ("a value without its round", "0" * 64)):
    try:
        scoring.drawn(told, 8)
        case(f"{name} is no draw", "taken", "refused")
    except ValueError:
        pass

# ---- ground that goes up and down
import navigate          # noqa: E402

hills = mujoco.MjModel.from_xml_path(str(ROOT / "arena/levels.xml"))
ground, (parts, pipes) = terrain.Levels(hills), terrain.arena(hills)
case("the height of the ground: floor, deck, tower, second step, half way up a ramp",
     [round(float(ground.height(*at)), 2) for at in ((0.0, -5.5), (3.0, 0.0), (0.0, 0.0), (-2.5, -1.75), (2.5, -2.4))], [0.0, 0.75, 1.2, 0.3, 0.37])
case("ground is no obstacle", parts, {})
floor = navigate.ArenaMap(parts, [], radius=0.30, tubes=pipes, bounds=terrain.extent(hills), levels=ground, climb={"up": 0.0, "down": 0.0})
free = lambda x, y: bool(floor.free[floor._cell(x, y)])                                          # noqa: E731
case("a robot stands on a deck, not at its edge, and on a stair", (free(3.0, 0.0), free(3.0, -0.9), free(-2.5, -1.6)), (True, False, True))
case("nobody stops on a stair", bool(floor.fit(0.0)[floor._cell(-2.5, -1.6)]), False)
case("a stair is dearer across than straight", (floor.askew(*floor._cell(-2.5, -1.6), 0, 1) < 1.2, floor.askew(*floor._cell(-2.5, -1.6), 1, 0) > 3.0), (True, True))
case("no ledge without a controller that has shown it", len(floor.doors), 0)
case("who lies on the edge of a deck while climbing it is not down", (round(ground.footing(0.0, 0.9), 2), ground.below(0.0, 0.9) < 0.1), (1.2, True))
town = mujoco.MjModel.from_xml_path(str(ROOT / "arena/generated/map_108.xml"))
walls, rails = terrain.arena(town)
for able, sides in (({"up": 0.8, "down": 0.4}, {"up"}), ({"up": 0.4, "down": 0.8}, {"down"}), ({}, set())):
    lanes = navigate.ArenaMap(walls, [], radius=0.30, tubes=rails, bounds=terrain.extent(town), levels=terrain.Levels(town), climb=able)
    case(f"ledges of 0.45 to 0.75 m for a controller that has shown {able}", {d.side for d in lanes.doors}, sides)
quad = mujoco.MjModel.from_xml_path(str(ROOT / "arena/wct_quad_v4.xml"))
case("the other arenas have no such ground", len(terrain.Levels(quad)), 0)

# ---- low passages: on hands and knees, for a controller that can
wall = mujoco.MjModel.from_xml_path(str(ROOT / "arena/generated/map_216.xml"))
holes, (walls, rails), rises = terrain.burrows(wall), terrain.arena(wall), terrain.Levels(wall)
near = terrain.crouching(holes)
case("a wall with low holes: they are found, along y", sorted({(axis, round(float(high[2] - low[2]), 2)) for _, axis, low, high in holes}), [(1, 0.8)])
middle = 0.5 * (holes[0][2] + holes[0][3])
case("in a hole and 1 m before it a robot may be low", (near(*middle[:2]), near(middle[0], middle[1] - 1.0)), (True, True))
case("2 m before it, or 1 m beside it, it may not", (near(middle[0], middle[1] - 2.0), near(middle[0] + 1.0, middle[1] - 1.0)), (False, False))
for able, lanes in (((0.80, 0.90), 2 * len(holes)), ((0.90, 1.00), 0), (None, 0)):
    seen = navigate.ArenaMap(walls, [], radius=0.30, tubes=rails, bounds=terrain.extent(wall), levels=rises, climb={"up": 0.8, "down": 0.6, **({"under": able} if able else {})}, passages=holes)
    case(f"ways through the holes for a controller that crawls under a roof of {able or 'none'}", sum(d.gait == svm.CRAWL for d in seen.doors), lanes)
    ends = seen.free[seen._cell(float(middle[0]), float(middle[1]) - 1.5)], bool(np.isfinite(seen.reach(float(middle[0]), float(middle[1]) - 1.5)[seen.index(float(middle[0]), float(middle[1]) + 1.5)]))
    case("and whether it reaches the other half", ends, (True, lanes > 0))
case("a controller that knows no crawling has no such ways in the arenas without holes", terrain.burrows(quad), [])
high = mujoco.MjModel.from_xml_path(str(ROOT / "arena/generated/map_300.xml"))
(walls, rails), holes = terrain.arena(high), terrain.burrows(high)
seen, middle = navigate.ArenaMap(walls, [], radius=0.30, tubes=rails, bounds=terrain.extent(high), levels=terrain.Levels(high), climb={"up": 0.8, "down": 0.6}, passages=holes), 0.5 * (holes[0][2] + holes[0][3])
case("a hole of 0.80 m on a terrace of 0.90 m is no way on foot either", (round(float(holes[0][2][2]), 2), bool(seen.free[seen._cell(*middle[:2])])), (0.9, False))

kin = {"q": "q", "q-low": "q", "q-off": "q"}
case("one's own variants are no opponents", scoring.rated({"q": {"q-low", "q-off", "rules"}, "q-low": {"q", "q-off", "rules"}, "q-off": {"q", "q-low", "rules"}, "rules": {"q", "q-low", "q-off"}, "x": {"rules"}}, 3, kin), set())
case("equal ones share the first place", {n: round(s[2], 6) for n, s in scoring.spread({("a", "b"): {0: 0.0, 1: 0.0}}).items()}, {"a": 0.5, "b": 0.5})

print(f"{len(bad)} cases failed" if bad else "the rules hold in every case")
sys.exit(1 if bad else 0)
