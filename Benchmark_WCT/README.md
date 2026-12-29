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
  <a href="media/benchmark_wct_qwen_g07.mp4?raw=1"><img src="media/preview_qwen_g07.webp" width="880" alt="Rendered replay from cameras close to the robots: Qwen3.8-27B (red) chases Qwen4-35B-A3B (blue) round the 12 m arena and tags it"></a>
</p>
<p align="center">
  <sub>A recorded game, rendered: Qwen3.8-27B (red) chases Qwen4-35B-A3B (blue) and tags it after 26 s. Every frame is one
  recorded state. <a href="media/benchmark_wct_qwen_g07.mp4?raw=1">Full-quality film</a></sub>
</p>

Two Unitree G1 humanoids ([Unitree Robotics, 2024](docs/REFERENCES.md#unitree2024)) play tag in simulation ([Todorov, Erez and Tassa, 2012](docs/REFERENCES.md#todorov2012)): one chases, one runs, for 30 seconds, in arenas rebuilt from World Chase
Tag's own. Each robot has a **brain**, the high-level controller that decides where to go, and a **cerebellum**, the
low-level controller that moves its body. RobotWCT holds one fixed and measures the other.

## Highlights

- **Brain and cerebellum, tested apart.** A brain is any program that names a point every 0.5 s: a language model, an agent,
  a planner. A cerebellum is a whole-body policy. Same cerebellum and different brains compares decisions; same brain
  and different cerebellums compares control.
- **Everyone against everyone.** One table for the models of all makers, 16 chases a pair: [who beats whom](#who-beats-whom).
- **Two abilities, by the clock.** Every entrant chases and runs from the same starts. A chaser is better the sooner it
  catches, an evader the longer it stays free, and no chase is left out.
- **Thinking takes time.** A brain takes the exam twice: in a world that waits while it thinks, and in one that does not. There both
  brains think in the time of the game, and every 1,000 tokens take a second of it, for both alike: [the thinking clock](docs/SCORING.md#the-thinking-clock).
- **A human scale.** Entrants also play the same stand-in for an athlete, from standing still (0 %) to full pace (100 %). The
  best cerebellum so far is at 12 %, a person who only walks at 36 %.
- **Arenas that exist.** Nine of World Chase Tag's own arenas and four other grounds, built from public drawings, rule
  books and footage, each with its source. They ask for different things: in seven of the nine the same cerebellum comes
  first again when everybody starts elsewhere ([how](docs/RESULTS.md#results-cerebellums)).
- **Exact replays, offline.** A game is deterministic and needs no GPU. Every recorded game replays state for state,
  with no model, so every number on the board can be checked.
- **Checked for luck.** Every clear gap between the cerebellums came out again from starts nobody had seen, a score measured
  twice, by different people, moved by a point or two, and a robot that only stands still gets 21 of 100: [how the board is
  checked](docs/SCORING.md#how-the-board-is-checked).
- **Two tracks.** A brain is given the positions and the map, or only the picture from its robot's own camera ([first results](docs/RESULTS.md#from-the-robots-own-camera)).
- **Open to everyone.** A model behind any OpenAI-compatible API plays as it is. [Bring yours](CONTRIBUTING.md).

## Leaderboard

### Who beats whom

<!-- who beats whom: written by benchmark/leaderboard.py; do not edit by hand -->

| | brain | NEO | PLN | OPU | MPC | AST | MAP | SOL | SON | Q38 | TER | QW4 | GEM | HAI | RUL | OSS | MIN | NEM | INK | O56 | JDZ | won | rating |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|---|
| NEO | **Gemini 4 Neon** |  | · | 🟩 +0.6 | · | · | · | · | 🟩 +1.3 | 🟩 +6.5 | · | 🟩 +4.9 | · | 🟩 +2.3 | 🟩 +3.0 | 🟩 **+8.9** | · | · | · | · | · | 7 of 7 | **+6.4 s**<br><sub>+2.7 to +10.6</sub> |
| PLN | **Planner** | · |  | · | 🟥 −0.1 | · | 🟩 +1.4 | · | · | · | · | · | 🟩 +3.9 | · | 🟩 +1.9 | 🟩 **+9.1** | 🟩 **+10.2** | 🟩 +8.5 | 🟩 **+10.5** | · | · | 7 of 8 | **+5.4 s**<br><sub>+2.0 to +9.2</sub> |
| OPU | **Claude Opus 5.5** | 🟥 −0.6 | · |  | · | · | · | · | 🟩 +1.1 | 🟩 +4.1 | · | 🟩 +1.7 | · | 🟩 +1.3 | 🟩 +1.7 | 🟩 **+9.1** | · | · | · | · | · | 6 of 7 | **+5.3 s**<br><sub>+2.3 to +8.2</sub> |
| MPC | **MPC brain** | · | 🟩 +0.1 | · |  | · | 🟩 +0.4 | · | · | · | · | · | 🟩 +4.8 | · | 🟩 **+10.9** | 🟥 −1.3 | · | 🟩 **+12.8** | 🟩 **+6.8** | · | · | 6 of 7 | **+5.3 s**<br><sub>+1.8 to +8.7</sub> |
| AST | **GPT-6.3 Astra (Codex)** | · | · | · | · |  | · | 🟩 +0.8 | · | · | 🟩 +0.4 | · | · | · | 🟩 +5.5 | · | · | · | · | · | · | 3 of 3 | **+4.9 s**<br><sub>−0.8 to +10.4</sub> |
| MAP | **Map-based MPC brain** | · | 🟥 −1.4 | · | 🟥 −0.4 | · |  | · | · | · | · | · | · | · | 🟩 +4.6 | · | · | · | · | · | · | 1 of 3 | **+4.5 s**<br><sub>+0.5 to +8.4</sub> |
| SOL | **GPT-6.2 Sol (Codex)** | · | · | · | · | 🟥 −0.8 | · |  | · | · | 🟩 +1.4 | · | · | · | 🟩 +4.2 | · | · | · | · | · | · | 2 of 3 | **+4.4 s**<br><sub>−1.9 to +10.5</sub> |
| SON | **Claude Sonnet 5.5** | 🟥 −1.3 | · | 🟥 −1.1 | · | · | · | · |  | 🟩 +2.3 | · | 🟩 +0.1 | · | 🟩 +1.9 | 🟩 +4.2 | 🟩 +1.6 | · | · | · | · | · | 5 of 7 | **+4.0 s**<br><sub>−0.3 to +8.7</sub> |
| Q38 | **Qwen3.8-27B** | 🟥 −6.5 | · | 🟥 −4.1 | · | · | · | · | 🟥 −2.3 |  | · | 🟩 +1.4 | · | 🟩 +1.9 | 🟩 +7.1 | 🟩 +7.0 | · | · | · | · | · | 4 of 7 | **+3.6 s**<br><sub>+1.0 to +6.3</sub> |
| TER | **GPT-6.1 Terra (Codex)** | · | · | · | · | 🟥 −0.4 | · | 🟥 −1.4 | · | · |  | · | · | · | 🟩 +3.2 | · | · | · | · | · | · | 1 of 3 | **+3.6 s**<br><sub>−1.4 to +8.4</sub> |
| QW4 | **Qwen4-35B-A3B** | 🟥 −4.9 | · | 🟥 −1.7 | · | · | · | · | 🟥 −0.1 | 🟥 −1.4 | · |  | · | 🟩 +1.5 | 🟩 +5.5 | 🟩 +1.1 | · | · | 🟩 +6.4 | · | · | 4 of 8 | **+2.8 s**<br><sub>−1.1 to +6.9</sub> |
| GEM | **Gemma 4 26B A4B** | · | 🟥 −3.9 | · | 🟥 −4.8 | · | · | · | · | · | · | · |  | · | 🟩 +3.4 | 🟩 +2.4 | · | 🟩 +7.8 | 🟩 **+10.5** | · | · | 4 of 6 | **+2.7 s**<br><sub>−0.8 to +6.5</sub> |
| HAI | **Claude Haiku 5.5** | 🟥 −2.3 | · | 🟥 −1.3 | · | · | · | · | 🟥 −1.9 | 🟥 −1.9 | · | 🟥 −1.5 | · |  | 🟩 +3.3 | 🟥 −2.6 | · | · | · | · | · | 1 of 7 | **+2.0 s**<br><sub>−1.4 to +5.3</sub> |
| RUL | **Fixed rules** | 🟥 −3.0 | 🟥 −1.9 | 🟥 −1.7 | 🟥 **−10.9** | 🟥 −5.5 | 🟥 −4.6 | 🟥 −4.2 | 🟥 −4.2 | 🟥 −7.1 | 🟥 −3.2 | 🟥 −5.5 | 🟥 −3.4 | 🟥 −3.3 |  | 🟩 +5.4 | 🟩 +3.1 | 🟩 +7.5 | 🟩 +2.6 | 🟥 −6.9 | 🟩 **+9.4** | 5 of 19 | 0 |
| OSS | **gpt-oss-20b** | 🟥 **−8.9** | 🟥 **−9.1** | 🟥 **−9.1** | 🟩 +1.3 | · | · | · | 🟥 −1.6 | 🟥 −7.0 | · | 🟥 −1.1 | 🟥 −2.4 | 🟩 +2.6 | 🟥 −5.4 |  | 🟩 +6.2 | 🟩 +7.2 | 🟩 +4.4 | · | · | 5 of 13 | **+0.0 s**<br><sub>−2.6 to +2.9</sub> |
| MIN | **Ministral 3 14B Reasoning** | · | 🟥 **−10.2** | · | · | · | · | · | · | · | · | · | · | · | 🟥 −3.1 | 🟥 −6.2 |  | · | · | · | · | 0 of 3 | **−4.7 s**<br><sub>−7.0 to −2.2</sub> |
| NEM | **Nemotron 3 Nano 30B A3B** | · | 🟥 −8.5 | · | 🟥 **−12.8** | · | · | · | · | · | · | · | 🟥 −7.8 | · | 🟥 −7.5 | 🟥 −7.2 | · |  | 🟩 +6.4 | · | · | 1 of 6 | **−4.9 s**<br><sub>−8.6 to −1.0</sub> |
| INK | **Inkling 2 Mini** | · | 🟥 **−10.5** | · | 🟥 **−6.8** | · | · | · | · | · | · | 🟥 −6.4 | 🟥 **−10.5** | · | 🟥 −2.6 | 🟥 −4.4 | · | 🟥 −6.4 |  | · | · | 0 of 7 | **−5.2 s**<br><sub>−8.5 to −1.6</sub> |
| O56 | **Claude Opus 5.6 (Claude Code)** | · | · | · | · | · | · | · | · | · | · | · | · | · | 🟩 +6.9 | · | · | · | · |  | · | 1 of 1 | not yet |
| JDZ | **Jingdong Zhang (a person)** | · | · | · | · | · | · | · | · | · | · | · | · | · | 🟥 **−9.4** | · | · | · | · | · |  | 0 of 1 | not yet |

Row against column: how many seconds longer the brain of the row stayed free than it let the other, on average over 8 starts with the roles exchanged, 16 chases a pair. 🟩 the row won, 🟥 it lost; **bold**: p ≤ 0.05, which chance alone gives one pair in twenty; ·: not played yet; not yet: rated once it has met 3 others. Both robots run on Moves-robust S2, in the arena WCT Quad, so only the decisions differ. Rating: how many seconds stronger a brain is than the fixed rules, from all pairs at once ([Scoring](docs/SCORING.md#everyone-against-everyone)); under it the middle 95 % of what it would be if the 8 starts were drawn again. Of such draws Gemini 4 Neon leads 51 %, GPT-6.3 Astra (Codex) leads 20 %, Map-based MPC brain leads 8 %. 63 of 190 pairs played.

Ahead of the fixed rules at chasing: Gemini 4 Neon (+2.7 s), Planner (+1.5 s), GPT-6.2 Sol (+0.9 s) and 5 more. At evading: Map-based MPC brain (+5.1 s), Claude Sonnet 5.5 (+5.0 s), MPC brain (+4.8 s) and 12 more. [Each role in its own table](LEADERBOARD.md#chasing-and-evading-apart).

<!-- end of who beats whom -->

### How good are they?

An entrant has two abilities, in the numbers World Chase Tag gives for its athletes ([World Chase Tag, 2026a](docs/REFERENCES.md#wct2026a)): how often and how fast it catches, how
often it escapes and how long it stays free ([Scoring](docs/SCORING.md)). Everybody in this table has met the same opponents, a stand-in for
an athlete at 15 speeds from standing still to full pace, 1,200 games each in five arenas under the same fixed rules. A chase
lasts 30 s at most. The human scale sets both abilities between somebody who never moves (0 %) and the athlete at full pace (100 %):

| cerebellum | human scale | caught, as chaser | average chase time | escaped, as evader | average time free |
|---|---|---|---|---|---|
| *a jogger, 2.7 m/s* | **72 % (71 to 74)** | 86 % | 8.6 s | 84 % | 26.6 s |
| *a person who only walks, 1.4 m/s* | **36 % (35 to 37)** | 58 % | 17.9 s | 68 % | 22.8 s |
| GR00T decoupled ([`policies/groot_decoupled/`](policies/groot_decoupled/MODEL_CARD.md)) | **12 % (11 to 14)** | 25 % | 25.9 s | 38 % | 16.9 s |
| SONIC ([`policies/sonic/`](policies/sonic/MODEL_CARD.md)) | **10 % (9 to 12)** | 22 % | 26.4 s | 37 % | 17.1 s |
| `wct_moves_robust_s2` ([`policy/`](policy/MODEL_CARD.md)) | **10 % (9 to 11)** | 16 % | 27.3 s | 40 % | 17.3 s |
| `wct_platforms` ([`policies/wct_platforms/`](policies/wct_platforms/MODEL_CARD.md)) | **9 % (8 to 10)** | 14 % | 27.6 s | 39 % | 17.4 s |
| `wct_platforms_getup` ([`policies/wct_platforms_getup/`](policies/wct_platforms_getup/MODEL_CARD.md)) | **9 % (8 to 10)** | 14 % | 27.6 s | 39 % | 17.2 s |
| `wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](policies/wct_walls_clean_s4/MODEL_CARD.md)) | **8 % (7 to 10)** | 16 % | 27.4 s | 36 % | 16.9 s |
| Holosoma FastSAC ([`policies/holosoma_fastsac/`](policies/holosoma_fastsac/MODEL_CARD.md)) | **8 % (6 to 9)** | 16 % | 28.0 s | 34 % | 15.8 s |
| PHP student ([`policies/php_student/`](policies/php_student/MODEL_CARD.md)) | **7 % (6 to 8)** | 12 % | 28.1 s | 35 % | 16.7 s |
| Super Visual Mimic's released policy ([Liu et al., 2026](docs/REFERENCES.md#liu2026)) | **0 % (-1 to 1)** | 5 % | 29.3 s | 15 % | 11.6 s |

Swap the brain on the same robot and it moves a little: GPT-6.3 Astra (Codex), the best so far, takes it to 17.4 % (13.5 to 21.4) where the fixed rules reach 11.1 % (9.6 to 12.6).
Of the language models it leads them the most, and two programs lead them too, the Map-based MPC brain (16.9 %) and the MPC brain (13.7 %); with four starts none of these leads is proven: [brains on the human scale](LEADERBOARD.md#brains-on-the-human-scale).

<p align="center">
  <a href="LEADERBOARD.md#the-brains-cards"><img src="media/cards.webp" width="880" alt="The brains' cards: for each its overall score and its scores for chase, run, thinking speed, valid answers and staying on its feet"></a>
</p>
<p align="center"><sub>Every brain takes the same exam, 16 chases against the fixed rules, which have 50 by construction. <a href="docs/SCORING.md#the-card">What the scores mean</a>. Eight starts are few: <a href="docs/SCORING.md#how-the-board-is-checked">from 16 others</a> five open models scored 41 to 52.</sub></p>
<p align="center">
  <a href="LEADERBOARD.md#the-cerebellums-cards"><img src="media/cards_cerebellums.webp" width="640" alt="The cerebellums' cards: Platforms 54, GR00T decoupled 53, Walls-clean S4 51, SONIC 50, Moves-robust S2 50, Platforms Get-up 41, Holosoma FastSAC 40, PHP student 30, Super Visual Mimic 23"></a>
</p>
<p align="center"><sub>The same exam for the cerebellums, under one brain: 16 chases against Moves-robust S2. Moves-robust S2, Walls-clean S4 and the two Platforms policies were trained for it, the others run as their makers released them. <a href="LEADERBOARD.md#who-beats-whom-cerebellum-against-cerebellum">Everyone against everyone, in nine arenas</a>.</sub></p>

**Language models entered so far:** Claude Haiku 5.5, Claude Opus 5.5 and Claude Sonnet 5.5 ([Anthropic, 2026a](docs/REFERENCES.md#anthropic2026a), [2026b](docs/REFERENCES.md#anthropic2026b), [2026c](docs/REFERENCES.md#anthropic2026c)), Claude Opus 5.6 through the Claude Code client ([Anthropic, 2026d](docs/REFERENCES.md#anthropic2026d)), Gemini 4 Neon ([Google DeepMind, 2026](docs/REFERENCES.md#google2026)), GPT-6.3 Astra, GPT-6.2 Sol and GPT-6.1 Terra through the Codex client ([OpenAI, 2026c](docs/REFERENCES.md#openai2026c), [2026b](docs/REFERENCES.md#openai2026b), [2026a](docs/REFERENCES.md#openai2026a)), and the open weights gpt-oss-20b ([OpenAI, 2025](docs/REFERENCES.md#openai2025)), Qwen3.8-27B and Qwen4-35B-A3B ([Qwen Team, 2026a](docs/REFERENCES.md#qwen2026a), [2026b](docs/REFERENCES.md#qwen2026b)), Gemma 4 26B A4B ([Gemma Team, 2026](docs/REFERENCES.md#gemma2026)), Nemotron 3 Nano 30B A3B ([NVIDIA, 2025](docs/REFERENCES.md#nvidia2025)), Inkling 2 Mini ([Thinking Machines Lab, 2026](docs/REFERENCES.md#thinkingmachines2026)) and Ministral 3 14B Reasoning ([Liu, A.H. et al., 2026](docs/REFERENCES.md#liu2026ministral)). GPT-6.2 Sol (Codex) and GPT-6.1 Terra (Codex) are not on the human scale yet. Three programs without a language model play too: the fixed rules, a planner that solves the pursuit game on the floor map ([both](benchmark/README.md)), and the MPC brain, which plans with a critic learned from games ([`examples/mpc_brain.py`](examples/mpc_brain.py)). And a person has played: Jingdong Zhang, pointing at the floor on the page of [`examples/human_brain.py`](examples/human_brain.py).

Every match, every entry's source and the numbers behind them are in
[`LEADERBOARD.md`](LEADERBOARD.md); what the results mean, and what limits them, in [`docs/RESULTS.md`](docs/RESULTS.md).

## Quick start

Python 3.11 on x86-64 Linux, no GPU.

```bash
git clone https://github.com/Frank-ZY-Dou/Dynamics-Modeling
cd Dynamics-Modeling/Benchmark_WCT
pip install -r requirements.txt
python humanoid/fetch_svm.py     # the robot model and the reference policy of Super Visual Mimic, pinned; needs git once
bash tools/check.sh              # seconds: hashes, syntax, arena models, tables from the records
```

```bash
python benchmark/play.py --match rules,echo --seeds 2 --out runs/first                           # play a first match
python benchmark/play.py --replay records/match3_qwen_quad12 --out runs/replay --workers 16     # replay a recorded match
python benchmark/film.py records/match1_wct_arena g34_sonnet_vs_opus_seed5 --out runs/films     # film a recorded game on the CPU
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
python benchmark/play.py --match mine,rules --player "mine=command:python examples/command_player.py" --seeds 8 --out runs/mine
```

An entry stays on the board as long as its records replay, and puts its author among the [contributors](#contributors).

## Arenas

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

World Chase Tag's own: `quad12`, `wct2026`, `quad8`, `wct2021`, `flight2018`, `wct2017`, `wct2016`, `meetup13`, `wct2015`. Other grounds: `kabaddi`, `khokho`,
`parkour`, `rmua2022`. What each one is, its size and its source: [`docs/ARENAS.md`](docs/ARENAS.md).

## Documentation

| read | for |
|---|---|
| [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) | what is measured, the two layers and the two tracks, what happens in a game |
| [`docs/SCORING.md`](docs/SCORING.md) | how a chase becomes a number, how the board is checked, where the game is looser than World Chase Tag |
| [`docs/RESULTS.md`](docs/RESULTS.md) | the results so far and their limits |
| [`docs/ARENAS.md`](docs/ARENAS.md) | every arena and where its measures come from |
| [`docs/MATERIALS.md`](docs/MATERIALS.md) | every video, drawing and page the arenas were made from, with its link and its owner |
| [`docs/USAGE.md`](docs/USAGE.md) | replays, matches, the camera track, your own model or policy, rendering |
| [`LEADERBOARD.md`](LEADERBOARD.md) | the board, and every entry's source |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | the papers, reports, rules and drawings it all rests on, in full |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | how to enter a brain, a cerebellum or an arena, the rules, and what happens to a pull request |
| [`benchmark/README.md`](benchmark/README.md) | what a brain is told, the player protocol, the human scale and its limits |
| [`records/README.md`](records/README.md) · [`arena/README.md`](arena/README.md) · [`render/README.md`](render/README.md) · [`training/README.md`](training/README.md) | the recorded games, the arena models, the films, the training |

<details>
<summary>Layout of this folder</summary>

| path | contents |
|---|---|
| [`arena/`](arena) | the arenas in MuJoCo: the WCT Quad (version 4, measured from drawings and broadcast frames; version 3 beside it for its records), World Chase Tag's 8 m Quad, its arenas of 2021, 2017 and 2016 (measured from its videos), a kabaddi court, a kho-kho field and a parkour park, each with boundary walls; the Quad's checks |
| [`humanoid/`](humanoid) | the robot in MuJoCo, the policy at its controls, floor map, driver, crossings, the game and its referee |
| [`benchmark/`](benchmark) | players, matches and replays, the briefing a model gets, the tables, the plain film |
| [`LEADERBOARD.md`](LEADERBOARD.md), [`leaderboard.json`](leaderboard.json) | the board of brains and cerebellums, and the list of what is entered |
| [`policy/`](policy) | the default cerebellum, the controller of match 1, with its [model card](policy/MODEL_CARD.md) |
| [`policies/`](policies) | further cerebellums, each with its model card and licence: three trained here, the others as their makers released them |
| [`data/`](data) | the moves and proven crossings of every cerebellum, and its games between the fixed rules |
| [`records/`](records) | every observation, answer, reply and state of the recorded matches, between brains and between cerebellums |
| [`render/`](render) | the photographic replay |
| [`training/`](training) | how the policies were trained |
| [`examples/`](examples) | brains to start from: a program without a model, one for any model behind an API, the two MPC brains, and the page on which a person plays |
| [`docs/`](docs) | how it works, the scoring, the results, the arenas, and how to use every part |
| [`media/`](media) | the film and the pictures |
| [`tools/check.sh`](tools/check.sh) | a check of this folder that needs no download |
| [`LICENSE`](LICENSE), [`LICENSES/`](LICENSES), [`NOTICE`](NOTICE) | [the licences](#licence), and the notices of the parts that come from others |

</details>

## Contributors

- [Frank Zhiyang Dou](https://frank-zy-dou.github.io/): the benchmark itself, with its game, arenas, cerebellums, human
  scale and records.
- [Jingdong Zhang](https://github.com/Evergreen0929): the brains Qwen4-35B-A3B and Qwen3.8-27B and their human scale, the RoboMaster 2022
  Battlefield, the player program for OpenAI-compatible APIs, and the finding that a replay depends on the processor
  ([#4](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/4), [#7](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/7)); GPT-6.3 Astra and the player program for the Codex client
  ([#12](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/12)).
- [Dechen Gao](https://github.com/gaodechen): the MPC brain, a planner with a learned critic, and its match against Qwen4-35B-A3B
  ([#8](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/8)); the Map-based MPC brain, which plans on the floor map of any arena ([#10](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/10)); the cerebellum
  `wct_platforms`, trained to cross platforms ([#19](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/19)), and `wct_platforms_getup`, trained
  further to get up after a fall ([#20](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/20)); the option that keeps robots off the boundary line ([#22](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/22)); and the page on which a
  person is the brain ([#25](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/25)).
- [Jiawei Fang](https://github.com/fangjw-0722): the Planner measured from starts that the board does not use and on the human scale
  ([#9](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/9)).
- [Zhengming Yu](https://github.com/Yzmblog): the Blacklist Flight Club arena of 2018, measured from two recordings
  ([#14](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/14)), and the tool that says which point to measure next ([#21](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/21)).
- [Linzhan Mou](https://github.com/Friedrich-M): a match goes on, and says so, when the system kills the process of one of its games
  ([#11](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/11)), and so do the other scripts ([#23](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/23)).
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
