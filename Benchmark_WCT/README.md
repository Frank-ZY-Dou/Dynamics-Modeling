<h1 align="center">Benchmark_WCT</h1>

<p align="center">
  <b>Chase tag between humanoid robots, steered by language models.</b><br>
  Two Unitree G1 robots play World Chase Tag in simulation. One controller drives both;
  a language model decides, every half second, where each one goes.
</p>

<p align="center">
  <a href="media/benchmark_wct_g34.mp4?raw=1"><img src="media/preview_g34.webp" width="880" alt="Rendered replay: Sonnet 5.5 (red) chases and tags Opus 5.5 (blue) in the WCT arena"></a>
</p>
<p align="center">
  <sub>Game 34 of match 1: Sonnet 5.5 (red, chasing) tags Opus 5.5 (blue) after 18.82 s. A rendered replay of the
  recorded simulation, every frame one recorded state. <a href="media/benchmark_wct_g34.mp4?raw=1">Full-quality film</a>
  (1920 x 1080, 25 fps, real time).</sub>
</p>

## What it measures

A game puts two copies of the same robot in a 12 x 12 m arena of platforms, beams and tube frames, the layout of World
Chase Tag. The chaser starts on the Starter Plate and has 30 s to touch the evader. Every 0.5 s of simulated time each
player sees where both robots are and answers with one point to go to. A driver plans the way round the obstacles and a
learned depth-sensing policy moves the legs. Both are the same for both robots, so a difference in results is a
difference in the decisions.

- **Only the player differs.** The same controller, the same driver and the same observations for every player. Every
  pair plays both roles on the same starting positions.
- **Exact replays.** A game is deterministic: the same seed and the same answers give the same game, state for state.
  The records here replay exactly, offline, with no model (tested on x86-64 Linux with the versions of
  `requirements.txt`).
- **Thinking time is free.** The simulation waits for both answers; how long a model thinks changes only what it
  decides.
- **Falls are rare and counted apart.** The controller was trained for this arena. It fell in 1 of 64 games of the fixed
  rules with walls, and in 1 of the 48 games of match 1. A fall loses the game, and the tables report falls separately.
- **CPU only.** Games, replays, tables and the plain film need no GPU.

<p align="center">
  <img src="media/still_g34_t09.48s.jpg" width="880" alt="Still of the rendered replay at 9.48 s: Sonnet 5.5 runs at 0.9 m/s, Opus 5.5 stands 7.39 m away">
</p>
<p align="center"><sub>The same game at 9.48 s. Each ring is the point a model named; each ribbon, where a robot was in the last 2 s.</sub></p>

## Results: match 1

Haiku 5.5, Sonnet 5.5 and Opus 5.5 as brains, every model at medium effort, in a round robin on one cerebellum, the
controller in [`policy/`](policy). Every pair plays both roles on 8 starting positions: 48 games, 30 s each, 5,410
answers, none invalid.

| brain | tags as chaser | not tagged as evader | wins |
|---|---|---|---|
| Haiku 5.5 | 7 of 15 | 13 of 16 | 20 of 31 |
| Opus 5.5 | 5 of 16 | 13 of 16 | 18 of 32 |
| Sonnet 5.5 | 2 of 16 | 7 of 15 | 9 of 31 |

A win is a tag as chaser or an escape as evader. One game ended in a fall: Haiku fell while chasing Sonnet. It counts
toward neither player's wins and is left out of both players' totals, so 47 games are scored and the wins add up to 47.

The three models differ (exact permutation test over the starting positions, p = 0.026), mainly as evaders
(p = 0.005); as chasers the difference is not significant (p = 0.26). The full tables, with 95 % intervals, pairwise
sign tests and the fixed rules on the same seeds, are [`records/tables/match1_wct_arena.md`](records/tables/match1_wct_arena.md).

> [!IMPORTANT]
> A first result, not a ranking.
> - At "medium" effort Sonnet 5.5 used 124 thinking tokens per answer, Haiku 410 and Opus 417. Medium is below Sonnet
>   5.5's default effort.
> - The driver does much of the work: different answers often lead along the same route.
> - Eight starting positions are few.

<p align="center">
  <a href="media/benchmark_wct_g34.mp4?raw=1"><img src="media/tag_g34_t18.80s.jpg" width="880" alt="Close view of the tag: the red robot reaches the blue robot"></a>
</p>

## Leaderboard: brain and cerebellum

Every entry names two things.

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
  <img src="media/onboard_camera.png" width="880" alt="Four pictures from the robots' own cameras: the arena from the Starter Plate with the blue evader far off, the plate from the court, the red chaser arriving beside the evader, and the arena after it turned away">
</p>
<p align="center"><sub>All that a brain of the camera track is given: the picture from its robot's chest, 384 x 256, looking ahead and down. The chaser is red, the evader blue.</sub></p>

[`LEADERBOARD.md`](LEADERBOARD.md) keeps the board: the matches between brains, a reference match against the fixed
rules that any brain can play offline, and every cerebellum measured under the same reference brain. Its tables are
counted from the records by [`benchmark/leaderboard.py`](benchmark/leaderboard.py), and an entry stays only as long as
its records replay.

**Pull requests are welcome**, with a new brain or a new cerebellum: [how to enter](LEADERBOARD.md#enter-a-brain).

## Quick start

Python 3.11; tested on x86-64 Linux. `fetch_svm.py` needs git and the network once.

```bash
pip install -r requirements.txt
python humanoid/fetch_svm.py          # the robot model and released policy of Super Visual Mimic (Apache-2.0), pinned
bash tools/check.sh                   # policy hash, syntax, arena model, tables from the records: seconds, no download
```

**Replay match 1, offline.** The 48 games again from the models' recorded replies, with every observation, outcome and
state compared with the record (about 4 minutes on 16 cores). After `fetch_svm.py`, the replay is exact on x86-64 Linux
with the versions of `requirements.txt`; elsewhere floating point can differ, and the replay reports the first decision
where it does. Each run needs a new `--out` folder:

```bash
python benchmark/play.py --replay records/match1_wct_arena --out runs/replay --workers 16
python benchmark/play.py --replay records/match1_wct_arena --out runs/replay34 --games g34_sonnet_vs_opus_seed5
```

**Play games, offline.** The fixed rules against the same rules read through the text a model gets:

```bash
python benchmark/play.py --match rules,echo --seeds 2 --out runs/first
```

**Play from the camera only.** The same game, but a brain gets one picture every 0.5 s and nothing else, and answers
in its robot's own frame ([`benchmark/README.md`](benchmark/README.md#the-onboard-rgb-camera-track)). `seeker` is a
brain without a model that looks for the other robot's colour:

```bash
python benchmark/play.py --track rgb --match seeker,rules --seeds 2 --keep-pictures --out runs/camera
```

**Put your own model in.** Any program that reads a turn as one JSON line on its input and writes one JSON line back
can play ([`benchmark/players.py`](benchmark/players.py)). [`examples/command_player.py`](examples/command_player.py) is
such a program without a model behind it. A program that calls a model gives it `system` as the system prompt and
`input` as the one message, as in match 1, and passes on the reply ([`benchmark/README.md`](benchmark/README.md)):

```bash
python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 8 --out runs/mine
```

Every run writes, for every game, its result, every observation and answer, and the states at 25 Hz, then `match.md`
with the tables. **Film a game** on the CPU, for any recorded game:

```bash
python benchmark/film.py records/match1_wct_arena g34_sonnet_vs_opus_seed5 --out runs/films
```

## How a game works

| layer | what it does | code |
|---|---|---|
| **brain** (the player) | reads the rules and the map once, then one observation every 0.5 s; answers `{"go": [x, y]}`, `{"go": [x, y], "gait": "walk"}` or `{"stand": true}` | [`benchmark/brief.py`](benchmark/brief.py), [`humanoid/agents.py`](humanoid/agents.py) |
| driver | plans the way round the obstacles on a floor map, chooses walking or running, and climbs only where it has proven a crossing | [`humanoid/navigate.py`](humanoid/navigate.py), [`humanoid/doors.py`](humanoid/doors.py) |
| **cerebellum** (the controller) | the depth-sensing policy of [`policy/`](policy/MODEL_CARD.md) turns a direction command into 29 joint targets at 50 Hz | [`humanoid/svm.py`](humanoid/svm.py) |
| simulation | both robots in one MuJoCo world, each seeing the other in its depth image | [`humanoid/svm.py`](humanoid/svm.py), [`arena/`](arena) |
| referee | a touch is a tag; 30 s without one is an escape; a robot that falls loses | [`humanoid/game.py`](humanoid/game.py) |

A model sees, every turn: the time, both robots' positions, headings, speeds and footing, where its last answer is
taking it, the distance along the way to it, and the way from the chaser to the evader. It never sees the depth image
or joint states. A point too close to an obstacle is moved clear of it, and the observation says where to.

### Why the controller had to be retrained

With Super Visual Mimic's released policy, 50 of 64 games between the fixed rules ended in a fall once the arena had its
boundary walls. A benchmark of decisions cannot be decided by falls. So the policy was retrained on clips of
this arena, with turns on the spot added, and the driver crosses a platform only where it succeeded at least 90 % of
the time in 24 trials from anywhere.

| 64 games of the fixed rules | tags, no walls | falls, no walls | tags, walls | falls, walls |
|---|---|---|---|---|
| released policy | 19 | 11 | 7 | 50 |
| [`policy/`](policy/MODEL_CARD.md) | 26 | 0 | 31 | 1 |

## Another policy

`--policy released` runs Super Visual Mimic's own policy, with its measured moves and crossings of
[`data/released_policy`](data/released_policy) and without turns on the spot, which it never learned:

```bash
python benchmark/play.py --match rules,echo --policy released --seeds 2 --out runs/released
```

`--policy DIR` runs a policy exported by Super Visual Mimic's training code for the same robot and camera
(`policy.onnx` and `meta.json`) that turns on the spot, as the one in `policy/` does. It needs its moves and proven
crossings, measured once, as they were for `policy/`:

```bash
python humanoid/moves.py --out runs/moves_mine --policy DIR --seeds 4 --workers 16
python humanoid/doors.py --moves runs/moves_mine/moves.json --out runs/doors_mine --policy DIR --spot-turns --workers 16
python benchmark/play.py --match rules,echo --policy DIR --moves runs/moves_mine/moves.json --doors runs/doors_mine/doors.json --out runs/mine
```

The recipe that made [`policy/`](policy) is in [`training/`](training).

## Rendering

The film and the pictures above come from [`render/`](render): the recorded states, the arena as it was simulated, and
the visual meshes of the Unitree G1, in Blender's path tracer with physical materials and lights. Every frame is one
recorded state. Only the hall around the arena and the materials are invented. See [`render/README.md`](render/README.md).

<p align="center">
  <img src="media/plain_vs_rendered_t09.48s.jpg" width="880" alt="The plain replay and the rendered one at 9.48 s, from the same camera">
</p>
<p align="center"><sub>9.48 s from the camera of the plain replay: as simulated (left, MuJoCo's own ray casting, <code>benchmark/film.py</code>) and rendered (right).</sub></p>

## Layout

| path | contents |
|---|---|
| [`arena/`](arena) | the arena in MuJoCo (version 3, measured from drawings and broadcast stills), its boundary walls, its checks |
| [`humanoid/`](humanoid) | the robot in MuJoCo, the policy at its controls, floor map, driver, crossings, the game and its referee |
| [`benchmark/`](benchmark) | players, matches and replays, the briefing a model gets, the tables, the plain film |
| [`LEADERBOARD.md`](LEADERBOARD.md), [`leaderboard.json`](leaderboard.json) | the board of brains and cerebellums, and the list of what is entered |
| [`policy/`](policy) | the controller of match 1, with its [model card](policy/MODEL_CARD.md) |
| [`data/`](data) | the moves and proven crossings of both policies, and their games between the fixed rules |
| [`records/`](records) | match 1: every observation, answer, reply and state of the 48 games |
| [`render/`](render) | the photographic replay |
| [`training/`](training) | how the policy was trained |
| [`examples/`](examples) | a player program for the command protocol, without a model |
| [`media/`](media) | the film and the pictures |
| [`tools/check.sh`](tools/check.sh) | a check of this folder that needs no download |
| [`LICENSES/`](LICENSES), [`NOTICE`](NOTICE) | the licence texts and notices of the parts that come from others |

## Not included

| what | why | where to get it |
|---|---|---|
| Super Visual Mimic's robot model, released policy and source | its own repository and licence | `python humanoid/fetch_svm.py`, at pinned commits |
| the model calls behind match 1 | each was one run of the Claude Code command-line client in a sandbox, by a runner that is not part of this release; every reply they gave is in `records/` | |
| training snapshots and clip sets | large; the recipe in `training/` makes them | |
| the visual meshes of the G1 | Unitree's description (BSD-3-Clause), in MuJoCo Menagerie or mjlab | see `render/README.md` |

## Licence

No licence has been chosen yet for the original work in this folder, the policy weights included: its authors keep all
rights. The parts that come from others keep their own terms. The two files adapted from Super Visual Mimic stay under
the Apache License 2.0, and the robot model inside `records/match1_wct_arena/wct.mjb` is under Unitree's BSD 3-Clause
licence. Both texts are in [`LICENSES/`](LICENSES), and every notice is in [`NOTICE`](NOTICE). World Chase Tag is a
trademark of its owners; this benchmark is not affiliated with it.
