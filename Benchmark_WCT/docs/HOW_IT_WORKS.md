# How it works

[RobotWCT](../README.md) &nbsp;·&nbsp; [Results](RESULTS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Usage](USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: what is measured, the two layers and the two tracks, and what happens in a game. It describes version 2 of the game, played since 29 December 2026; version 1 is in [`version1/`](../version1).

## What it measures

A game puts two copies of the same robot in a 12 x 12 m arena of platforms, beams and tube frames, the layout of World
Chase Tag ([World Chase Tag, 2026b](REFERENCES.md#wct2026b)). There an athlete starts on the Starter Plate and vaults the Frontline. A robot that only walks cannot, so
here the chaser starts on the floor behind the Frontline; it has 30 s to touch the evader.

Each robot is run by two controllers, and either one can be what is tested. Its **brain**, the high-level controller,
is shown the game every 0.5 s of simulated time and answers with one point to go to: a language model, an agent, or any
program. Its **cerebellum**, the low-level controller, takes it there: a learned policy that moves the
body, with the platform crossings it has been proven to make. Between them stands one driver, the same for everyone: it plans the way round
the obstacles and looks 1.6 s ahead, with a model of how this controller answers its commands.

- **Benchmark a brain.** Give both robots the same cerebellum and different brains: a difference in results is a
  difference in the decisions. Every pair plays both roles on the same starts.
- **Benchmark a cerebellum.** Give both robots the same brain and each its own cerebellum
  (`--match rules@moves-robust-s2,rules@walls-clean-s4`): [the league](SCORING.md#the-league-of-the-cerebellums) does it for all of them in nine arenas. Alone it is measured for how it answers
  its commands and which crossings it can be trusted with.
- **Exact replays.** A game is deterministic: the same seed and the same answers give the same game, state for state.
  The records here replay exactly, offline, with no model, on x86-64 processors without AVX-512; on those that have it
  they do not ([which were tried](USAGE.md#quick-start)).
- **Thinking time is free, unless a match is played on [the thinking clock](SCORING.md#the-thinking-clock)** (`--clock`). The simulation waits for both answers; how long a model thinks changes only what it
  decides.
- **Every chase is one number, and none is left out.** How long the evader stayed free: a robot that falls or runs over the line has lost its chase ([Scoring](SCORING.md)). With the reference
  cerebellum that is rare: in 576 chases of the fixed rules in nine arenas 2 of 1,152 robots fell and 7 ran off.
- **CPU only.** Games, replays, tables and the plain film need no GPU.

<p align="center">
  <img src="../media/still_g34_t09.48s.jpg" width="880" alt="Still of the rendered replay at 9.48 s: Sonnet 5.5 runs at 0.9 m/s, Opus 5.5 stands 7.39 m away">
</p>
<p align="center"><sub>The same game at 9.48 s. Each ring is the point a model named; each ribbon, where a robot was in the last 2 s.</sub></p>

## Two layers, two tracks

Every entry on the [leaderboard](../LEADERBOARD.md) names two things.

| | what it is | what it does |
|---|---|---|
| **Brain** | the high-level controller | decides, every 0.5 s, where its robot goes: a language model, an agent, any program |
| **Cerebellum** | the low-level controller | moves the body there: a learned policy, with the crossings its driver has proven |

There are two tracks, by what a brain is given:

| track | what the brain is given | status |
|---|---|---|
| **Global information** | where both robots are, the map of the arena, the planned ways | open: every result on this page |
| **Onboard RGB camera** | the picture from the robot's own camera, with the time, its speed and what has happened since its last answer: no positions, no map; the world waits | open: one brain without a model so far, the line to beat |

<p align="center">
  <img src="../media/onboard_camera.png" width="880" alt="Four pictures from the robots' own cameras: the arena from the Starter Plate with the blue evader far off, the plate from the court, the red chaser arriving beside the evader, and the arena after it turned away">
</p>
<p align="center"><sub>All that a brain of the camera track is given: the picture from its robot's chest, 384 x 256, looking ahead and down. The chaser is red, the evader blue. These four are from a game in version 3 of the arena, where the chaser started on the Starter Plate.</sub></p>

Every brain and every cerebellum is listed with its source: who makes the model and how it was called, who trained the
policy and with what ([what was entered](../LEADERBOARD.md#what-was-entered)).

[`LEADERBOARD.md`](../LEADERBOARD.md) keeps the board of both layers. Brains are ordered by one exam against the fixed rules, 32 chases, in a world that waits for them and on the thinking clock; cerebellums by a
league in which everyone meets everyone. Its tables are counted from the records by [`benchmark/leaderboard.py`](../benchmark/leaderboard.py), and an entry stays only as long as its records replay.

**Pull requests are welcome**, with a new brain ([how to enter](../CONTRIBUTING.md#enter-a-brain)) or a new cerebellum
([how to enter](../CONTRIBUTING.md#enter-a-cerebellum)).

## How a game works

| layer | what it does | code |
|---|---|---|
| **brain** (the player) | reads the rules and the map once, then one observation every 0.5 s; answers `{"go": [x, y]}`, `{"go": [x, y], "gait": "walk"}` or `{"stand": true}` | [`benchmark/brief.py`](../benchmark/brief.py), [`humanoid/agents.py`](../humanoid/agents.py) |
| driver | plans the way round the obstacles on a floor map; ten times a second it works out where every command would take the robot in the next 1.6 s, as far as that can be foretold, and gives the one that brings it farthest without touching anything or leaving the arena; it climbs only where it has proven a crossing. How a controller answers its commands and how much room it needs are measured for each in the same way | [`humanoid/navigate.py`](../humanoid/navigate.py), [`humanoid/motion.py`](../humanoid/motion.py), [`humanoid/course.py`](../humanoid/course.py), [`humanoid/doors.py`](../humanoid/doors.py) |
| **cerebellum** (the controller) | a whole-body policy, one for each robot ([`policy/`](../policy/MODEL_CARD.md) unless another is named), turns a direction command into 29 joint targets at 50 Hz; if it has a depth camera, that shows it the arena | [`humanoid/svm.py`](../humanoid/svm.py) |
| simulation | both robots in one MuJoCo world ([Todorov, Erez and Tassa, 2012](REFERENCES.md#todorov2012)), which touch and push each other. The other robot is blanked out of a controller's depth image unless the controller asks for it: one that was trained on terrain alone holds back from a robot as from an obstacle | [`humanoid/svm.py`](../humanoid/svm.py), [`arena/`](../arena) |
| referee | a touch by a chaser that is not down is a tag; 30 s without one is an escape; a robot that falls, or whose hips cross the line, has lost ([Scoring](SCORING.md#one-chase-one-number)) | [`humanoid/referee.py`](../humanoid/referee.py), [`humanoid/game.py`](../humanoid/game.py) |

A model sees, every turn: the time, both robots' positions, headings, speeds and footing, where its last answer is
taking it, the distance along the way to it, and the way from the chaser to the evader. It never sees the depth image
or joint states. A point too close to an obstacle, or to the line, is moved clear of it, and the observation says where to; only with a point at the other robot does its own go as near to that one as it can.

### Why the controller had to be retrained

Super Visual Mimic's released policy never learned to turn on the spot, so its robot has to walk round every corner, and between the boundary walls that the arena had at first it fell in 50 of 64 games. A benchmark of
decisions cannot be decided by falls. So the policy was retrained on clips made for the arena, with turns on the spot added by motion matching ([Wu et al., 2026](REFERENCES.md#wu2026)). In version 2 of the game, without walls and
with a driver that looks ahead, the released policy keeps its feet too:

| the fixed rules on both sides, 12 m arena | chases | caught | time free | robots that fell | robots that ran off |
|---|---|---|---|---|---|
| released policy | 96 | 91 % | 13.2 s | 7 | 0 |
| [`policy/`](../policy/MODEL_CARD.md) (`wct_moves_robust_s2`) | 192 | 99 % | 9.6 s | 1 | 1 |
| [`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4/MODEL_CARD.md) | 96 | 98 % | 10.3 s | 1 | 1 |
