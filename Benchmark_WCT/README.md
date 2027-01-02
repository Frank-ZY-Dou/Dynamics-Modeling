<h1 align="center">RobotWCT</h1>

<p align="center"><b>A World Chase Tag Benchmark for Humanoid Agents and Whole-Body Controllers</b></p>

<p align="center">
  <a href="#contributors">RobotWCT Contributors</a>
</p>

<p align="center">
  <a href="https://frank-zy-dou.github.io/projects/RobotWCT/"><b>Project page</b></a> &nbsp;·&nbsp;
  <a href="LEADERBOARD.md"><b>Leaderboard</b></a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#documentation">Documentation</a> &nbsp;·&nbsp;
  <a href="CONTRIBUTING.md"><b>Contribute</b></a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://frank-zy-dou.github.io/projects/RobotWCT/#film"><img src="media/hand_tags.webp" width="800" alt="A red Unitree G1 chases a blue G1 through six reconstructed venues and six generated courses. Both have articulated WUJI hands."></a>
</p>
<p align="center">
  <sub><a href="https://frank-zy-dou.github.io/projects/RobotWCT/media/levels_1080.mp4?v=d336aecf9f3b"><b>Watch in 1080p</b></a> ·
  <a href="https://frank-zy-dou.github.io/projects/RobotWCT/#levels">Inspect all 12 chases in 3D</a> ·
  <a href="docs/HAND_TAGS.md">Hand contacts and 672 trials</a> · <a href="media/robotwct_levels.mp4?raw=1">Original V2 film</a> ·
  <a href="media/robotwct_v2_qwen38.mp4?raw=1">A language model in the exam</a></sub>
</p>

Two Unitree G1 humanoids ([Unitree Robotics, 2024](docs/REFERENCES.md#unitree2024)) play tag in simulation ([Todorov, Erez and Tassa, 2012](docs/REFERENCES.md#todorov2012)): one chases, one runs, for 30 seconds, in arenas rebuilt from World Chase
Tag's own, and in arenas of stairs, ledges and gates that a number draws. Each robot has a **brain**, the high-level controller that decides where to go, and a **cerebellum**, the
low-level controller that moves its body. RobotWCT holds one fixed and measures the other.

> **Version 2 of the game, 29 December 2026.** The line counts now, a robot that only stands is caught at each of the 204 places that we tried in the 12 m arena, a brain is examined from starts that nobody could know, and more:
> [what it mends, and how the holes were found](docs/SCORING.md#what-version-2-mends). The cerebellums have played their league, and the brains are taking the exam. Everything that was played before is kept, and replays, in [`version1/`](version1).

## Highlights

- **Up, down, over, through and under.** [Arenas without a flat way](docs/ARENAS.md#arenas-whose-ground-goes-up-and-down): stairs, ramps, ledges to climb and drop off, gates to run through, holes to crawl through. `python arena/generate.py 117` draws one
  from a number, and there is always a next one that nobody has seen.
- **Brain and cerebellum, tested apart.** A brain is any program that names a point every 0.5 s: a language model, an agent,
  a planner. A cerebellum is a whole-body policy. Same cerebellum and different brains compares decisions; same brain
  and different cerebellums compares control.
- **One exam for every brain.** 32 chases against the same opponent, in both roles, half of them from starts that a public lottery draws after the entry was handed in: nobody can prepare for them, or choose them.
- **A league for the cerebellums.** Everyone against everyone in nine arenas, more than 10,000 chases, and again in twelve towns of stairs and ledges, where [the blind ones fall behind](docs/RESULTS.md#stairs-ask-for-sight).
- **Two abilities, by the clock.** A chaser is better the sooner it catches, an evader the longer it stays free, and no chase is left out.
- **Thinking takes time.** A brain takes the exam twice: in a world that waits while it thinks, and in one that does not. There both
  brains think in the time of the game, and every 1,000 tokens take a second of it, for both alike: [the thinking clock](docs/SCORING.md#the-thinking-clock).
- **Arenas that exist.** Nine of World Chase Tag's own arenas and four other grounds, built from public drawings, rule
  books and footage, each with its source.
- **Exact replays, offline.** A game is deterministic and needs no GPU. Every recorded game replays state for state,
  with no model, so every number on the board can be checked.
- **Whose fault was it?** [Seconds gained](docs/SCORING.md#whose-seconds-the-brains-or-the-bodys) splits a recorded chase and lets a reference take over the brain, or the body: what each was worth, in seconds.
- **Three findings.** Controllers that were trained on terrain hold back from the robot they chase, as from an obstacle. On flat floors the body makes the chaser and the brain the evader.
  On stairs the body decides both: the blind controllers fall in more than half of their chases, and a better brain gains nothing there yet. [All, in numbers](docs/RESULTS.md).
- **Played against itself.** Players that look for holes in the rules, and one that only stands, are part of the benchmark ([`humanoid/exploits.py`](humanoid/exploits.py)).
- **Two tracks.** A brain is given the positions and the map, or only the picture from its robot's own camera.
- **Open to everyone.** A model behind any OpenAI-compatible API plays as it is. [Bring yours](CONTRIBUTING.md).

## Leaderboard

<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->

| | brain | margin | catches, on average after | stays free |
|---|---|---|---|---|
| 1 | **Qwen3.5-2B, fine-tuned for this game** | +20.4 s | 8.2 s | 28.6 s |
| 2 | **Gemini 4 Carbon (Antigravity)** | +14.5 s | 8.3 s | 22.8 s |
| 3 | **Gemini 4 Neon (Antigravity)** | +13.8 s | 9.5 s | 23.2 s |
| 4 | **GPT-6.3 Astra (Codex)** | +12.9 s | 8.6 s | 21.5 s |
| 5 | *Map-based MPC brain* | +12.3 s | 8.5 s | 20.8 s |

| | cerebellum | rating | as chaser | as evader |
|---|---|---|---|---|
| 1 | **`heuristic_program`** | +4.8 s | +4.2 | +0.6 |
| 2 | **`wct_platforms`** | +1.5 s | +0.4 | +1.1 |
| 3 | **`wct_platforms_sprint`** | +1.1 s | +0.2 | +0.9 |
| 4 | **`wct_platforms_getup`** | +0.7 s | −0.2 | +0.9 |
| 5 | **`wct_moves_robust_s2`** | 0 s | 0 | 0 |

<!-- end of tables -->

**About the leader.** Fine-tuned Qwen3.5-2B leads both exams. Its two teacher policies trained against the same fixed rules used as the exam opponent.
The [replays](records/exam/qwen35-2b-sft) and [the weights](https://huggingface.co/RobotWCT/Qwen3.5-2B-RobotWCT-v2) are public. Away from the arena of the exam it does not lead: in the
eight other arenas of the league the map-based MPC brain catches sooner than it does in every one and stays free longer in seven
([what we measured](docs/RESULTS.md#a-brain-trained-for-the-exam-away-from-the-exam)).

**Version 2 entries.** [Linzhan Mou](https://github.com/Friedrich-M) entered Claude Opus 5.6 ([#30](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/30)), which has been in the camera track, too ([#39](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/39)), Claude Fable 5.2 ([#46](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/46)), Kimi K3.1 Pro ([#31](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/31)),
DeepSeek-V4.1-Flash-1214 ([#32](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/32)) and fine-tuned Qwen3.5-2B ([#33](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/33)), which has met three programs since ([#38](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/38)). Linzhan also ran the camera exam with [Fable 5.2](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/47), [Sonnet 5.6](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/48) and [Qwen4-35B-A3B](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/49), and paired [fine-tuned Qwen3.5-2B with Opus 5.6](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/50).
[Xiaoyan Cong](https://oliver-cong02.github.io/) played by hand ([#35](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/35)) and entered Gemini 4 Neon ([#36](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/36)), Gemini 4 Hydrogen ([#42](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/42)), Gemini Helium ([#43](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/43)) and Gemini 4 Carbon ([#41](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/41)) with the Antigravity client,
Claude Sonnet 5.6 ([#40](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/40)), GPT-6.1 Terra ([#45](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/45)) and GPT-6.2 Sol ([#44](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/44)).

All entries, the thinking clock, pair by pair, arena by arena, and every entry's source: [`LEADERBOARD.md`](LEADERBOARD.md). How a chase becomes a number: [`docs/SCORING.md`](docs/SCORING.md).

**In version 1** nineteen brains, a person among them, and nine cerebellums played: [who beat whom](version1/README.md#who-beat-whom), [the whole board](version1/LEADERBOARD.md), [what came of it](version1/docs/RESULTS.md).

<p align="center">
  <a href="version1/LEADERBOARD.md#the-brains-cards"><img src="media/cards.webp" width="880" alt="The brains' cards of version 1: for each its overall score and its scores for chase, run, thinking speed, valid answers and staying on its feet"></a>
</p>
<p align="center"><sub>The brains of version 1. They are invited to the new exam.</sub></p>

## Quick start

Python 3.11 on x86-64 Linux, no GPU.

```bash
git clone https://github.com/Frank-ZY-Dou/Dynamics-Modeling
cd Dynamics-Modeling/Benchmark_WCT
pip install -r requirements.txt
python humanoid/fetch_svm.py     # the robot model and the reference policy of Super Visual Mimic, pinned; needs git once
bash tools/check.sh              # hashes, syntax, arena models, the rules case by case, tables from the records
```

```bash
python benchmark/play.py --match rules,echo --seeds 2 --out runs/first                           # play a first match
python benchmark/play.py --replay version1/records/match3_qwen_quad12 --out runs/replay --workers 16           # replay a recorded match
python benchmark/film.py version1/records/match1_wct_arena g34_sonnet_vs_opus_seed5 --out runs/films           # film a recorded game on the CPU
```

A replay is exact on processors without AVX-512 ([which were tried](docs/USAGE.md#quick-start)). Other arenas, the camera track, matches between cerebellums and the
rendering: [`docs/USAGE.md`](docs/USAGE.md).

## Call for contributions

**Bring a brain, a cerebellum or an arena.** Anyone can enter, no GPU is needed for the games, and your name goes on the board.
[**CONTRIBUTING.md**](CONTRIBUTING.md) says how, step by step, what we check, and what we want most: more arenas of World Chase Tag's class, more and newer brains and cerebellums,
all under [the same setting](CONTRIBUTING.md#the-same-setting-for-everybody). [Look first](CONTRIBUTING.md#before-you-start) whether somebody has done it already.

| you bring | what it is | start here |
|---|---|---|
| a **brain** | a program that reads one JSON line a turn and answers `{"go": [x, y]}`; [`examples/openai_player.py`](examples/openai_player.py) does it for a model behind any OpenAI-compatible API, and with [`examples/human_brain.py`](examples/human_brain.py) you play yourself, in the browser | [enter a brain](CONTRIBUTING.md#enter-a-brain) |
| a **cerebellum** | a whole-body policy for the same robot and camera, with its moves measured once | [enter a cerebellum](CONTRIBUTING.md#enter-a-cerebellum) |
| an **arena** | a real arena of World Chase Tag, or one of its class, measured from its video with [our method](arena/measure/README.md) | [enter an arena](CONTRIBUTING.md#enter-an-arena) |

```bash
python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 4 --from-seed 1000 --out runs/mine      # try it
python benchmark/play.py --exam mine --draw ROUND:VALUE --player "mine=command:python examples/my_brain.py" --out records/exam/mine               # the exam
```

An entry stays on the board as long as its records replay, and puts its author among the [contributors](#contributors).

## Arenas

<p align="center">
  <img src="media/levels_under.jpg" width="288" alt="The chaser is under the wall on hands and knees, the evader turns to run">
  <img src="media/levels_stairs.jpg" width="288" alt="The evader runs up a stair onto a terrace, the chaser takes the step onto the first one">
  <img src="media/levels_drop.jpg" width="288" alt="The evader drops off a terrace of 0.90 m, the chaser runs along its edge">
  <img src="media/levels_climb.jpg" width="288" alt="The chaser comes up a stair onto a deck, the evader is up there already">
  <img src="media/levels_gate.jpg" width="288" alt="Both run through a gate and onto the next terrace">
  <img src="media/levels_down.jpg" width="288" alt="Both run down the stairs of a terrace">
</p>

**With stairs, ledges, gates and holes to crawl through**, none of them flat: each is drawn from a number, `map_101` to `map_124` and more in [`arena/generated/`](arena/generated), and `levels` is laid out by hand.
Above, moments of recorded chases, with paler copies of both robots as they were up to a second before.

**Try a new map.** Run `python arena/generate.py 151`, then `python benchmark/play.py --match search,rules --arena map_151 --policy platforms --seeds 2 --from-seed 87100 --out runs/151-v2`. The [hand-tag study](docs/HAND_TAGS.md) uses the same generator and a separate scoring rule. On the official V2 board any qualifying body contact still counts.

<p align="center">
  <img src="media/arena_quad12.jpg" width="288" alt="The 12 m arena of World Chase Tag in a sports hall">
  <img src="media/arena_wct2026.jpg" width="288" alt="The 12 m arena as it stood at the championship of 2026, on a white floor inside its bank">
  <img src="media/arena_wct2021.jpg" width="288" alt="The garden arena of 2021 on a lawn">
  <img src="media/arena_flight2018.jpg" width="288" alt="The Blacklist Flight Club of 2018: boards and two platforms in frames of tubes">
  <img src="media/arena_wct2017.jpg" width="288" alt="The arena of 2017 on a dark stage">
  <img src="media/arena_wct2016.jpg" width="288" alt="The arena of 2016">
  <img src="media/arena_quad8.jpg" width="288" alt="World Chase Tag's 8 m arena">
  <img src="media/arena_meetup13.jpg" width="288" alt="The arena of Meetup 13 of 2016: boxes with orange corners joined by tubes">
  <img src="media/arena_wct2015.jpg" width="288" alt="The gym of 2015: boxes, blocks, stairs and decks">
</p>

**World Chase Tag's own**, rebuilt: `quad12`, `wct2026`, `quad8`, `wct2021`, `flight2018`, `wct2017`, `wct2016`, `meetup13`, `wct2015`. Other grounds: `kabaddi`, `khokho`,
`parkour`, `rmua2022`. What each one is, its size and its source:
[`docs/ARENAS.md`](docs/ARENAS.md).

## Documentation

| read | for |
|---|---|
| [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) | what is measured, the two layers and the two tracks, what happens in a game |
| [`docs/SCORING.md`](docs/SCORING.md) | how a chase becomes a number, the exam, the clock, what version 2 mends, where the game is looser than World Chase Tag |
| [`docs/RESULTS.md`](docs/RESULTS.md) | what version 2 has shown so far: controllers that hold back from what they chase, what crossing a platform is worth |
| [`version1/`](version1/README.md) | version 1 of the game: its board, its records, its results and the code that replays them |
| [`docs/ARENAS.md`](docs/ARENAS.md) | every arena and where its measures come from |
| [`docs/MATERIALS.md`](docs/MATERIALS.md) | every video, drawing and page the arenas were made from, with its link and its owner |
| [`docs/USAGE.md`](docs/USAGE.md) | replays, matches, the camera track, your own model or policy, rendering |
| [`LEADERBOARD.md`](LEADERBOARD.md) | the board, and every entry's source |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | the papers, reports, rules and drawings it all rests on, in full |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | how to enter a brain, a cerebellum or an arena, the rules, and what happens to a pull request |
| [`benchmark/README.md`](benchmark/README.md) | what a brain is told, the player protocol, the camera track |
| [`records/README.md`](records/README.md) · [`arena/README.md`](arena/README.md) · [`render/README.md`](render/README.md) · [`training/README.md`](training/README.md) | the recorded games, the arena models, the films, the training |

<details>
<summary>Layout of this folder</summary>

| path | contents |
|---|---|
| [`arena/`](arena) | the arenas in MuJoCo: the WCT Quad (version 4, measured from drawings and broadcast frames; version 3 beside it for its records), World Chase Tag's 8 m Quad, its arenas of 2021, 2017 and 2016 (measured from its videos), a kabaddi court, a kho-kho field and a parkour park; the Quad's checks; the generator of arenas whose ground goes up and down |
| [`humanoid/`](humanoid) | the robot in MuJoCo, the policy at its controls, floor map, driver, crossings, the game and its referee, and players that look for holes in the rules |
| [`benchmark/`](benchmark) | players, matches, exams, the league and replays, the briefing a model gets, the tables, the plain film |
| [`LEADERBOARD.md`](LEADERBOARD.md), [`leaderboard.json`](leaderboard.json) | the board of brains and cerebellums, and the list of what is entered |
| [`policy/`](policy) | the default cerebellum, the controller of match 1, with its [model card](policy/MODEL_CARD.md) |
| [`policies/`](policies) | further cerebellums, each with its model card and licence: five trained here, a program without a network, a relay of two, the others as their makers released them |
| [`data/`](data) | how every cerebellum answers its commands, its moves and its proven crossings |
| [`records/`](records) | every observation, answer, reply and state of the recorded games |
| [`version1/`](version1) | version 1 of the game, whole |
| [`render/`](render) | the photographic replay |
| [`training/`](training) | how the policies were trained |
| [`examples/`](examples) | brains to start from: a program without a model, one for any model behind an API, the two MPC brains, and the page on which a person plays |
| [`docs/`](docs) | how it works, the scoring, the arenas, and how to use every part |
| [`media/`](media) | the film and the pictures |
| [`tools/check.sh`](tools/check.sh) | a check of this folder that needs no download |
| [`LICENSE`](LICENSE), [`LICENSES/`](LICENSES), [`NOTICE`](NOTICE) | [the licences](#licence), and the notices of the parts that come from others |

</details>

## Hardware limits

A 33.34 kg G1 model puts about **164 N on each hand** when hanging evenly from a bar. If it catches the same bar at 1 m/s with both arms extended, the peak on the more heavily loaded hand reaches **1.46 kN** in the default simulation. The highest 20 ms average is **1.03 kN**. No player in the measured games made this catch. In 192 replays, hands hit obstacles in 21 games, with a maximum sampled force of **514 N**.

![Hand contacts during play and simulated loads when catching a bar](docs/hand_loads/loads.webp)

Arm posture changes both the timing and the peak of a catch. The model cannot establish the breaking strength of a finger, gearbox or wrist mount. Hardware tests need the complete load history, including delayed peaks, grip slip and repeated loads.

[Experiments, limitations and hardware guidance](docs/HARDWARE.md) · [Reproduction code](tools/hand_loads.py) · [Force curves](https://frank-zy-dou.github.io/projects/RobotWCT/#hardware)

## Contributors

- [Frank Zhiyang Dou](https://frank-zy-dou.github.io/): the benchmark itself, with its game, arenas, cerebellums, human
  scale and records.
- [Dechen Gao](https://github.com/gaodechen): the MPC brain, a planner with a learned critic, and its match against Qwen4-35B-A3B
  ([#8](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/8)); the Map-based MPC brain, which plans on the floor map of any arena ([#10](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/10)); the cerebellum
  `wct_platforms`, trained to cross platforms ([#19](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/19)), and `wct_platforms_getup`, trained
  further to get up after a fall ([#20](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/20)), and `wct_platforms_sprint`, which crosses platforms in stride, runs faster and withstands harder pushes ([#28](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/28)); the option that keeps robots off the boundary line ([#22](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/22)); and the page on which a
  person is the brain ([#25](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/25)).
- [Linzhan Mou](https://github.com/Friedrich-M): a match goes on, and says so, when the system kills the process of one of its games
  ([#11](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/11)), and so do the other scripts ([#23](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/23)); Claude Opus 5.6 and the player program for the Claude Code client
  ([#27](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/27)), and the same model in both exams of version 2 ([#30](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/30)) and in the camera track ([#39](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/39)); Claude Fable 5.2 ([#46](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/46)), Kimi K3.1 Pro ([#31](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/31)) and DeepSeek-V4.1-Flash ([#32](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/32)) in both exams;
  a Qwen3.5-2B trained for the game, which leads both boards ([#33](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/33)), and its chases against three programs ([#38](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/38)); and tables that stand a player with one role only ([#37](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/37)).
  He tested Fable 5.2, Sonnet 5.6 and Qwen4 with camera input ([#47](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/47), [#48](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/48), [#49](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/49)), paired the fine-tuned Qwen3.5-2B with Opus 5.6 ([#50](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/50)),
  and supplied six Human Scale runs with replay records, including an independent repeat for Qwen4 ([#51](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/51)); `heuristic_program`, a cerebellum without a neural network ([#53](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/53)).
- [Jingdong Zhang](https://github.com/Evergreen0929): the brains Qwen4-35B-A3B and Qwen3.8-27B and their human scale, the RoboMaster 2022
  Battlefield, the player program for OpenAI-compatible APIs, and the finding that a replay depends on the processor
  ([#4](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/4), [#7](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/7)); GPT-6.3 Astra and the player program for the Codex client
  ([#12](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/12)); and the first person who took the exam, Jingdong Zhang in person ([#26](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/26)).
- [Zhengming Yu](https://github.com/Yzmblog): the Blacklist Flight Club arena of 2018, measured from two recordings
  ([#14](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/14)), and the tool that says which point to measure next ([#21](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/21)).
- [Xiaoyan Cong](https://oliver-cong02.github.io/): Gemini 4 Neon in both exams of version 2, with the player program for the Antigravity client ([#36](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/36)); Claude Sonnet 5.6 ([#40](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/40)),
  Gemini 4 Carbon ([#41](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/41)), Gemini 4 Hydrogen ([#42](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/42)), Gemini Helium ([#43](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/43)), GPT-6.2 Sol ([#44](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/44)) and GPT-6.1 Terra ([#45](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/45)) in both exams; and the exam taken in person ([#35](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/35)).
- [Jionghao Wang](https://github.com/shanemankiw): GPT-6.3 Astra in both exams of version 2 ([#29](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/29)).
- [Jiawei Fang](https://github.com/fangjw-0722): the Planner measured from starts that the board does not use and on the human scale
  ([#9](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/9)).
- [Wojciech Matusik](https://people.csail.mit.edu/wojciech/).

An entry that is accepted puts its author on this list: [how to contribute](CONTRIBUTING.md).

## Citation

What we build on is cited in the text and listed in full in [References](docs/REFERENCES.md). If RobotWCT helps your work:

```bibtex
@misc{robotwct2026,
  title        = {{RobotWCT}: A World Chase Tag Benchmark for Humanoid Agents and Whole-Body Controllers},
  author       = {{RobotWCT Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/main/Benchmark_WCT}}
}
```

## Licence

| what | licence |
|---|---|
| code, arena models, documentation, and the weights of Moves-robust S2, Walls-clean S4, Platforms and Platforms Get-up | [Apache License 2.0](LICENSE) |
| game records, tables, pictures and films | [CC BY 4.0](LICENSES/CC-BY-4.0.txt): use them freely, and [say where they come from](#citation) |

Parts that come from others keep their own terms: the two files adapted from Super Visual Mimic and the policies of Holosoma and
Perceptive Humanoid Parkour (Apache License 2.0), the policies of GR00T decoupled ([NVIDIA Open Model License](policies/groot_decoupled/LICENSE)), and
the robot model inside the `wct.mjb` files of `records/` (Unitree, BSD 3-Clause). Every notice, and who contributed what,
is in [`NOTICE`](NOTICE). World Chase Tag is a trademark of its owners; this benchmark is not affiliated with it.
