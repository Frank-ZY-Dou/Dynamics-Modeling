# How it works (version 1 of the game)

[RobotWCT](../README.md) &nbsp;·&nbsp; [Results](RESULTS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](../../docs/ARENAS.md) &nbsp;·&nbsp; [Usage](../../docs/USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: what is measured, the two layers and the two tracks, and what happens in a game.

## What it measures

A game puts two copies of the same robot in a 12 x 12 m arena of platforms, beams and tube frames, the layout of World
Chase Tag ([World Chase Tag, 2026b](../../docs/REFERENCES.md#wct2026b)). There an athlete starts on the Starter Plate and vaults the Frontline. A robot that only walks cannot, so
here the chaser starts on the floor behind the Frontline; it has 30 s to touch the evader.

Each robot is run by two controllers, and either one can be what is tested. Its **brain**, the high-level controller,
is shown the game every 0.5 s of simulated time and answers with one point to go to: a language model, an agent, or any
program. Its **cerebellum**, the low-level controller, takes it there: a learned depth-sensing policy that moves the
legs, with the platform crossings it has been proven to make. One driver, the same for everyone, plans the way round
the obstacles.

- **Benchmark a brain.** Give both robots the same cerebellum and different brains: a difference in results is a
  difference in the decisions. Every pair plays both roles on the same starts.
- **Benchmark a cerebellum.** Give both robots the same brain and each its own cerebellum
  (`--match rules@moves-robust-s2,rules@walls-clean-s4`), and measure each one alone under the reference brain: how
  often it tags, how often it falls, which crossings it can be trusted with.
- **Exact replays.** A game is deterministic: the same seed and the same answers give the same game, state for state.
  The records here replay exactly, offline, with no model, on x86-64 processors without AVX-512; on those that have it
  they do not ([which were tried](../../docs/USAGE.md#quick-start)).
- **Thinking time is free, unless a match is played on [the thinking clock](SCORING.md#the-thinking-clock)** (`--clock`). The simulation waits for both answers; how long a model thinks changes only what it
  decides.
- **Every chase is one number, and none is left out.** How long the evader stayed free: a fall ends an evader's run, and a
  chaser that fell tags no one ([Scoring](SCORING.md)). The first two cerebellums trained
  for this arena fell in 1 and 0 of 64 games of the fixed rules with walls, and once in each match of 48 games.
- **CPU only.** Games, replays, tables and the plain film need no GPU.

<p align="center">
  <img src="../../media/still_g34_t09.48s.jpg" width="880" alt="Still of the rendered replay at 9.48 s: Sonnet 5.5 runs at 0.9 m/s, Opus 5.5 stands 7.39 m away">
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
| **Onboard RGB camera** | only the picture from the robot's own camera: no positions, no map | open: one brain without a model so far, the line to beat |

<p align="center">
  <img src="../../media/onboard_camera.png" width="880" alt="Four pictures from the robots' own cameras: the arena from the Starter Plate with the blue evader far off, the plate from the court, the red chaser arriving beside the evader, and the arena after it turned away">
</p>
<p align="center"><sub>All that a brain of the camera track is given: the picture from its robot's chest, 384 x 256, looking ahead and down. The chaser is red, the evader blue. These four are from a game in version 3 of the arena, where the chaser started on the Starter Plate.</sub></p>

Every brain and every cerebellum is listed with its source: who makes the model and how it was called, who trained the
policy and with what ([entries and their sources](../LEADERBOARD.md#entries-and-their-sources)). So far the brains are
three Claude models ([Anthropic, 2026a](../../docs/REFERENCES.md#anthropic2026a), [2026b](../../docs/REFERENCES.md#anthropic2026b), [2026c](../../docs/REFERENCES.md#anthropic2026c)), Gemini 4 Neon ([Google DeepMind, 2026](../../docs/REFERENCES.md#google2026)), the open weights gpt-oss-20b ([OpenAI, 2025](../../docs/REFERENCES.md#openai2025))
and two Qwen models ([Qwen Team, 2026a](../../docs/REFERENCES.md#qwen2026a), [2026b](../../docs/REFERENCES.md#qwen2026b)), and two programs of this repository; the cerebellums are four policies trained here with the training code
of Super Visual Mimic ([Liu et al., 2026](../../docs/REFERENCES.md#liu2026)), the policy its authors released, and GR00T decoupled, SONIC, PHP student and Holosoma FastSAC as their makers released them.

[`LEADERBOARD.md`](../LEADERBOARD.md) keeps the board of both layers. For brains: the matches between them under each
cerebellum, and a reference match against the fixed rules that any brain can play offline. For cerebellums: each one
measured under the same reference brain, and the matches between them, each robot under its own. Its tables are counted
from the records by [`benchmark/leaderboard.py`](../benchmark/leaderboard.py), and an entry stays only as long as its
records replay.

**Pull requests are welcome**, with a new brain ([how to enter](../../CONTRIBUTING.md#enter-a-brain)) or a new cerebellum
([how to enter](../../CONTRIBUTING.md#enter-a-cerebellum)).

## How a game works

| layer | what it does | code |
|---|---|---|
| **brain** (the player) | reads the rules and the map once, then one observation every 0.5 s; answers `{"go": [x, y]}`, `{"go": [x, y], "gait": "walk"}` or `{"stand": true}` | [`benchmark/brief.py`](../benchmark/brief.py), [`humanoid/agents.py`](../humanoid/agents.py) |
| driver | plans the way round the obstacles on a floor map, chooses walking or running, and climbs only where it has proven a crossing | [`humanoid/navigate.py`](../humanoid/navigate.py), [`humanoid/doors.py`](../humanoid/doors.py) |
| **cerebellum** (the controller) | a depth-sensing policy, one for each robot ([`policy/`](../../policy/MODEL_CARD.md) unless another is named), turns a direction command into 29 joint targets at 50 Hz | [`humanoid/svm.py`](../humanoid/svm.py) |
| simulation | both robots in one MuJoCo world ([Todorov, Erez and Tassa, 2012](../../docs/REFERENCES.md#todorov2012)), each seeing the other in its depth image | [`humanoid/svm.py`](../humanoid/svm.py), [`arena/`](../../arena) |
| referee | a touch is a tag; 30 s without one is an escape; a robot that falls loses; the line is not judged ([Scoring](SCORING.md)) | [`humanoid/game.py`](../humanoid/game.py) |

A model sees, every turn: the time, both robots' positions, headings, speeds and footing, where its last answer is
taking it, the distance along the way to it, and the way from the chaser to the evader. It never sees the depth image
or joint states. A point too close to an obstacle is moved clear of it, and the observation says where to.

### Why the controller had to be retrained

With Super Visual Mimic's released policy, 50 of 64 games between the fixed rules ended in a fall once the arena, then
in its version 3, had its boundary walls. A benchmark of decisions cannot be decided by falls. So the policy was
retrained on clips made for the arena, with turns on the spot added by motion matching ([Wu et al., 2026](../../docs/REFERENCES.md#wu2026)), and the driver crosses a platform only where it
succeeded at least 90 % of the time in 24 trials from anywhere. In version 4 of the arena (the same games in version 3
are in the two model cards):

| 64 games of the fixed rules | tags, no walls | falls, no walls | tags, walls | falls, walls |
|---|---|---|---|---|
| released policy | 16 | 5 | 7 | 56 |
| [`policy/`](../../policy/MODEL_CARD.md) (`wct_moves_robust_s2`) | 32 | 3 | 39 | 1 |
| [`policies/wct_walls_clean_s4/`](../../policies/wct_walls_clean_s4/MODEL_CARD.md), trained with walls in its clips | 41 | 0 | 32 | 0 |
