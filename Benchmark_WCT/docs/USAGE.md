# Usage

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Results](RESULTS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: replays, matches, the camera track, a model or a policy of your own, and the rendering.

## Quick start

Python 3.11; tested on x86-64 Linux. `fetch_svm.py` needs git and the network once. `requirements.txt` pins MuJoCo
([Todorov, Erez and Tassa, 2012](REFERENCES.md#todorov2012)), ONNX Runtime, NumPy ([Harris et al., 2020](REFERENCES.md#harris2020)) and Pillow.

```bash
pip install -r requirements.txt
python humanoid/fetch_svm.py          # the robot model and released policy of Super Visual Mimic (Apache-2.0), pinned
bash tools/check.sh                   # policy hashes, syntax, arena models, the rules case by case, tables from the records
```

**Replay a match, offline.** The games again from the recorded replies, with every observation, outcome and
state compared with the record. After `fetch_svm.py`, and with the versions of
`requirements.txt`, the replay is exact on the x86-64 processors tried that have no AVX-512: AMD EPYC 7402, 7513 and 7J13.
**It is not on those that have it**: on EPYC 9J14 and 9J45 games part from the record after some seconds, in the last digits of a speed first
([#4](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/4)), probably because the policy's network is computed by other kernels there. The replay reports the first decision where a game parts.
`grep avx512 /proc/cpuinfo` says which kind yours is. Each run needs a new `--out` folder:

```bash
python benchmark/play.py --replay version1/records/match3_qwen_quad12 --out runs/replay --workers 16
```

Every record names its version of the game, its arena and the cerebellum of each robot, and is replayed there, whatever `--arena` says: those of version 1 by the code in [`version1/`](../version1). Our own players, the
fixed rules among them, are asked again in a replay and must answer as they did.

**Play games, offline.** The fixed rules against the same rules read through the text a model gets:

```bash
python benchmark/play.py --match rules,echo --seeds 2 --out runs/first
```

**Match two cerebellums, offline.** After `@` a competitor names the low-level controller its robot runs under, so the
two robots of a game can run under different ones. Here the same brain, the fixed rules, steers both:

```bash
python benchmark/play.py --match rules@moves-robust-s2,rules@walls-clean-s4 --seeds 8 --out runs/cerebellums
```

**Play from the camera only.** The same game, but a brain gets one picture every 0.5 s and nothing else, and answers
in its robot's own frame ([`benchmark/README.md`](../benchmark/README.md#the-onboard-rgb-camera-track)). `seeker` is a
brain without a model that looks for the other robot's colour:

```bash
python benchmark/play.py --track rgb --match seeker,rules --seeds 2 --keep-pictures --out runs/camera
```

**Put your own model in.** Any program that reads a turn as one JSON line on its input and writes one JSON line back
can play ([`benchmark/players.py`](../benchmark/players.py)). [`examples/command_player.py`](../examples/command_player.py) is
such a program without a model behind it, and [`examples/openai_player.py`](../examples/openai_player.py) is one for a
model behind an OpenAI-compatible chat API (vLLM, llama.cpp, a hosted service). A program that calls a model gives it `system` as the system prompt and
`input` as the one message, and passes on the reply ([`benchmark/README.md`](../benchmark/README.md)):

```bash
python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 8 --from-seed 1000 --out runs/mine
python benchmark/play.py --exam mine --draw ROUND:VALUE --player "mine=command:python examples/command_player.py" --out runs/exam      # the exam of the board
```

A match that was cut goes on with the same command and `--resume`. With `--clock 1000`, [the thinking clock](SCORING.md#the-thinking-clock), the game no longer waits: every 1,000 tokens that a brain writes, thinking included, take a second of
it, for both sides alike, and its robot goes on to the last point until the new answer is there.

**Play yourself.** `python examples/human_brain.py` opens a page that asks for your name and draws the arena, both robots and their ways;
you point at the floor, with a mouse or a finger, and your robot goes there. Practise first, then play the 32 games of the exam: they go to
`records/exam/YOUR_NAME` and are scored like everybody's. To try the controls without installing anything, open
[`examples/human_brain.html`](../examples/human_brain.html) in a browser: a demonstration with a simple model of motion, in which nothing counts.

**Ask whose fault it was.** What the decisions and the motion of each robot were worth in a recorded chase, in seconds, found by playing it again and letting a reference take over
([how](SCORING.md#whose-seconds-the-brains-or-the-bodys)); a chase takes one core a few minutes:

```bash
python benchmark/gained.py runs/mine --out runs/mine_gained.json --workers 16
```

Every run writes, for every game, its result, every observation and answer, and the states at 25 Hz, then `match.md`
with the tables. **Film a game** on the CPU, for any recorded game:

```bash
python benchmark/film.py version1/records/match1_wct_arena g34_sonnet_vs_opus_seed5 --out runs/films
```

## Another cerebellum

Twelve low-level controllers come with this folder. Each has a name to play under:

| name | what | where |
|---|---|---|
| `moves-robust-s2` | the default, on which brains are examined | [`policy/`](../policy), [`data/wct_moves_robust_s2`](../data/wct_moves_robust_s2) |
| `walls-clean-s4` | trained with walls in its clips | [`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4), [`data/wct_walls_clean_s4`](../data/wct_walls_clean_s4) |
| `platforms` | trained for the run-ups that a chase leaves and for low, thin decks: it crosses platforms more reliably | [`policies/wct_platforms/`](../policies/wct_platforms), [`data/wct_platforms`](../data/wct_platforms) |
| `platforms-getup` | the network of `platforms` trained further: it also gets up after a fall, with the command to stand | [`policies/wct_platforms_getup/`](../policies/wct_platforms_getup), [`data/wct_platforms_getup`](../data/wct_platforms_getup) |
| `moves-opponent` | the network of `moves-robust-s2` trained further with another robot in its depth image, which it has learned to look past | [`policies/wct_moves_opponent/`](../policies/wct_moves_opponent), [`data/wct_moves_opponent`](../data/wct_moves_opponent) |
| `platforms-sprint` | the network of `platforms-getup` trained further: it crosses platforms in stride, withstands harder pushes, and has a fast run under command 14, which the driver does not use yet | [`policies/wct_platforms_sprint/`](../policies/wct_platforms_sprint), [`data/wct_platforms_sprint`](../data/wct_platforms_sprint) |
| `heuristic-program` | a program without a neural network: rules, a map of the ground made from the depth image, and tables of numbers ([`humanoid/heuristic.py`](../humanoid/heuristic.py)). NumPy alone, one core | [`policies/heuristic_program/`](../policies/heuristic_program), [`data/heuristic_program`](../data/heuristic_program) |
| `released` | Super Visual Mimic's own policy; it never learned to turn on the spot | fetched by `fetch_svm.py`, [`data/released_policy`](../data/released_policy) |
| `groot-decoupled` | the decoupled whole-body control of GR00T N1.5 and N1.6 for legs and waist, blind, with the arms held still | [`policies/groot_decoupled/`](../policies/groot_decoupled), [`data/groot_decoupled`](../data/groot_decoupled) |
| `sonic` | NVIDIA's motion tracker with its planner: the planner draws a motion from a speed and a direction, the tracker follows it; blind | [`policies/sonic/`](../policies/sonic), [`data/sonic`](../data/sonic); its networks are fetched by [`humanoid/fetch_sonic.py`](../humanoid/fetch_sonic.py) |
| `php-student` | the depth student of Perceptive Humanoid Parkour, as its authors released it: steps, climbs and runs; it does not turn on the spot | [`policies/php_student/`](../policies/php_student), [`data/php_student`](../data/php_student) |
| `holosoma-fastsac` | Amazon FAR's walking policy for the G1, told a speed and a turning rate, blind | [`policies/holosoma_fastsac/`](../policies/holosoma_fastsac), [`data/holosoma_fastsac`](../data/holosoma_fastsac) |

`--policy NAME` puts every competitor under that controller; `BRAIN@NAME` in `--match` puts one competitor under it:

```bash
python benchmark/play.py --match rules,echo --policy walls-clean-s4 --seeds 2 --out runs/walls
python benchmark/play.py --match rules@walls-clean-s4,rules@released --seeds 2 --out runs/two
```

A policy of your own must be exported by Super Visual Mimic's training code for the same robot and camera
(`policy.onnx` and `meta.json`) and turn on the spot, as the one in `policy/` does. It is measured once, as the ones here were: how it answers its commands, its moves, and the crossings that the driver can prove. Then it can meet the others
(for the league the driver also tries how much room it needs beside structures, [in all nine arenas](../CONTRIBUTING.md#enter-a-cerebellum)):

```bash
python humanoid/motion.py --policy DIR --spot-turns --out runs/mine --workers 16
python humanoid/moves.py --policy DIR --seeds 4 --arena arena/wct_quad_v4.xml --out runs/mine --workers 16
python humanoid/doors.py --policy DIR --spot-turns --moves runs/mine/moves.json --motion runs/mine/motion.json --arena arena/wct_quad_v4.xml --out runs/mine --workers 16
python benchmark/play.py --match rules@mine,rules@moves-robust-s2 --cerebellum mine=DIR,runs/mine/moves.json,runs/mine/doors.json,runs/mine/motion.json --seeds 8 --out runs/mine_vs_s2
```

The recipes of the policies trained here are in [`training/`](../training), and how to enter one on the board in
[`CONTRIBUTING.md`](../CONTRIBUTING.md#enter-a-cerebellum).

## Rendering

The film and the pictures above come from [`render/`](../render): the recorded states, the arena as it was simulated, and
the visual meshes of the Unitree G1, in Blender's path tracer with physical materials and lights. Every frame is one
recorded state. Only the hall around the arena and the materials are invented. The film of the front page is cut from six
cameras that stand close to the robots; [`render/director.py`](../render/director.py) chose where. See [`render/README.md`](../render/README.md).

<p align="center">
  <img src="../media/plain_vs_rendered_t09.48s.jpg" width="880" alt="The plain replay and the rendered one at 9.48 s, from the same camera">
</p>
<p align="center"><sub>9.48 s from the camera of the plain replay: as simulated (left, MuJoCo's own ray casting, <code>benchmark/film.py</code>) and rendered (right).</sub></p>

## Not included

| what | why | where to get it |
|---|---|---|
| Super Visual Mimic's robot model, released policy and source | its own repository and licence | `python humanoid/fetch_svm.py`, at pinned commits |
| the model calls behind the matches of the closed models | each was one run of the maker's command-line client in a sandbox or an empty home, by a runner that is not part of this release; every reply they gave is in the records | |
| training snapshots and clip sets | large; the recipe in `training/` makes them | |
| the visual meshes of the G1 | Unitree's description (BSD-3-Clause), in MuJoCo Menagerie or mjlab | see `render/README.md` |
