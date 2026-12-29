> This is the board of **version 1 of the game**, in which everything up to 28 December 2026 was played. The present board is [here](../LEADERBOARD.md), and [what version 2 mends](../docs/SCORING.md#what-version-2-mends) says why there is a second one.

# Leaderboard

RobotWCT has two layers, and every entry names both. The [project page](https://frank-zy-dou.github.io/projects/RobotWCT/#leaderboard)
shows at a glance who beats whom in World Chase Tag's arenas, and replays each of those games from above.

| | what it is | what it does | examples |
|---|---|---|---|
| **Brain** | the high-level controller | reads where both robots are every 0.5 s and answers where its robot should go | a language model, an agent, any program |
| **Cerebellum** | the low-level controller | turns "go there" into 29 joint targets at 50 Hz, and brings the crossings its driver has proven | [`policy/`](../policy), [`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4), Super Visual Mimic's released policy |

Either layer can be what is tested. A brain is compared with other brains on the same cerebellum and in the same track:
a track says what a brain is given. A cerebellum is compared with other cerebellums under the same brain, each robot
running its own, it is measured alone under the reference brain, and it is measured by people, on
[the human scale](#the-human-scale). Both kinds of entry are welcome as pull requests: see
[Enter a brain](#enter-a-brain) and [Enter a cerebellum](#enter-a-cerebellum).

<!-- tables: written by benchmark/leaderboard.py; do not edit by hand -->

## Who beats whom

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

### Chasing and evading, apart

The same chases in two tables, one for each role, 8 chases a cell. A chase without a tag counts with its 30 s. 🟩 better for the row than the average chase, 26.1 s, by more than 1 s, 🟥 worse by more than that, ⬜ in between. The last column is the part of the [rating](docs/SCORING.md#everyone-against-everyone) that comes from this role, counted from the fixed rules too: the two add up to it. Unlike the averages beside it, which are over whomever a brain has met, it allows for how strong they were.

**Chasing.** How many seconds the brain of the row takes to catch that of the column, on average. Less is better.

| | brain | NEO | PLN | SOL | OPU | MPC | TER | QW4 | AST | RUL | Q38 | NEM | MAP | OSS | SON | GEM | HAI | INK | MIN | O56 | JDZ | caught | average chase time | chase |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|---|---|
| NEO | **Gemini 4 Neon** |  | · | · | 🟥 27.1 | · | · | 🟩 20.1 | · | 🟩 20.3 | 🟩 23.1 | · | · | 🟩 19.7 | ⬜ 26.2 | · | ⬜ 25.3 | · | · | · | · | 38 of 56 | 23.1 s | **+2.7 s** |
| PLN | **Planner** | · |  | · | · | 🟥 28.6 | · | · | · | ⬜ 25.8 | · | 🟩 15.1 | ⬜ 26.3 | 🟩 20.9 | · | 🟩 24.8 | · | 🟩 19.5 | 🟩 19.7 | · | · | 45 of 64 | 22.6 s | **+1.5 s** |
| SOL | **GPT-6.2 Sol (Codex)** | · | · |  | · | · | 🟩 24.8 | · | 🟥 27.3 | 🟩 21.8 | · | · | · | · | · | · | · | · | · | · | · | 16 of 24 | 24.6 s | **+0.9 s** |
| OPU | **Claude Opus 5.5** | 🟥 27.7 | · | · |  | · | · | 🟩 23.3 | · | 🟩 24.0 | 🟩 24.9 | · | · | 🟩 20.9 | 🟥 27.3 | · | 🟥 27.4 | · | · | · | · | 38 of 56 | 25.1 s | **+0.6 s** |
| MPC | **MPC brain** | · | 🟥 28.5 | · | · |  | · | · | · | 🟩 17.9 | · | 🟩 16.8 | 🟥 27.7 | 🟥 27.1 | · | 🟩 24.7 | · | 🟩 22.8 | · | · | · | 38 of 56 | 23.6 s | **+0.4 s** |
| TER | **GPT-6.1 Terra (Codex)** | · | · | ⬜ 26.2 | · | · |  | · | 🟥 28.1 | 🟩 21.6 | · | · | · | · | · | · | · | · | · | · | · | 14 of 24 | 25.3 s | **+0.4 s** |
| QW4 | **Qwen4-35B-A3B** | 🟩 25.0 | · | · | ⬜ 25.1 | · | · |  | · | 🟩 21.2 | 🟥 29.2 | · | · | ⬜ 26.0 | ⬜ 26.3 | · | 🟥 28.3 | 🟩 21.2 | · | · | · | 35 of 64 | 25.3 s | **+0.2 s** |
| AST | **GPT-6.3 Astra (Codex)** | · | · | ⬜ 26.5 | · | · | 🟥 27.6 | · |  | 🟩 20.7 | · | · | · | · | · | · | · | · | · | · | · | 18 of 24 | 24.9 s | **+0.2 s** |
| RUL | **Fixed rules** | 🟩 23.3 | 🟥 27.7 | ⬜ 26.0 | ⬜ 25.8 | 🟥 28.8 | 🟩 24.8 | ⬜ 26.7 | ⬜ 26.1 |  | 🟥 28.5 | 🟩 18.5 | 🟥 28.2 | 🟩 19.7 | 🟥 28.1 | 🟥 29.3 | ⬜ 26.5 | 🟩 23.4 | ⬜ 26.9 | 🟥 28.0 | 🟩 17.7 | 93 of 152 | 25.5 s | **+0.0 s** |
| Q38 | **Qwen3.8-27B** | 🟥 29.6 | · | · | 🟥 29.0 | · | · | 🟥 27.8 | · | 🟩 21.4 |  | · | · | 🟩 20.7 | 🟥 28.6 | · | ⬜ 26.8 | · | · | · | · | 27 of 56 | 26.3 s | **−0.4 s** |
| NEM | **Nemotron 3 Nano 30B A3B** | · | 🟩 23.7 | · | · | 🟥 29.6 | · | · | · | ⬜ 26.0 | · |  | · | 🟩 23.8 | · | 🟥 27.9 | · | 🟩 21.9 | · | · | · | 15 of 48 | 25.5 s | **−0.5 s** |
| MAP | **Map-based MPC brain** | · | 🟥 27.7 | · | · | 🟥 28.1 | · | · | · | 🟩 23.6 | · | · |  | · | · | · | · | · | · | · | · | 15 of 24 | 26.5 s | **−0.6 s** |
| OSS | **gpt-oss-20b** | 🟥 28.6 | 🟥 30.0 | · | 🟥 29.9 | ⬜ 25.8 | · | 🟥 27.1 | · | ⬜ 25.2 | 🟥 27.7 | 🟩 16.6 | · |  | 🟥 28.9 | 🟥 27.2 | 🟩 23.4 | 🟩 25.0 | 🟩 23.1 | · | · | 44 of 104 | 26.0 s | **−0.7 s** |
| SON | **Claude Sonnet 5.5** | 🟥 27.6 | · | · | 🟥 28.4 | · | · | ⬜ 26.2 | · | 🟩 23.9 | ⬜ 26.3 | · | · | 🟥 27.3 |  | · | 🟥 27.4 | · | · | · | · | 20 of 56 | 26.7 s | **−1.0 s** |
| GEM | **Gemma 4 26B A4B** | · | 🟥 28.7 | · | · | 🟥 29.5 | · | · | · | ⬜ 25.9 | · | 🟩 20.1 | · | 🟩 24.8 | · |  | · | 🟩 19.5 | · | · | · | 23 of 48 | 24.7 s | **−1.1 s** |
| HAI | **Claude Haiku 5.5** | 🟥 27.6 | · | · | 🟥 28.7 | · | · | 🟥 29.8 | · | 🟩 23.1 | 🟥 28.7 | · | · | ⬜ 26.1 | 🟥 29.3 | · |  | · | · | · | · | 23 of 56 | 27.6 s | **−1.7 s** |
| INK | **Inkling 2 Mini** | · | 🟥 30.0 | · | · | 🟥 29.6 | · | 🟥 27.5 | · | ⬜ 26.0 | · | 🟥 28.3 | · | 🟥 29.4 | · | 🟥 30.0 | · |  | · | · | · | 10 of 56 | 28.7 s | **−4.1 s** |
| MIN | **Ministral 3 14B Reasoning** | · | 🟥 29.9 | · | · | · | · | · | · | 🟥 30.0 | · | · | · | 🟥 29.3 | · | · | · | · |  | · | · | 2 of 24 | 29.7 s | **−5.3 s** |
| O56 | **Claude Opus 5.6 (Claude Code)** | · | · | · | · | · | · | · | · | 🟩 21.1 | · | · | · | · | · | · | · | · | · |  | · | 7 of 8 | 21.1 s | not yet |
| JDZ | **Jingdong Zhang (a person)** | · | · | · | · | · | · | · | · | ⬜ 27.0 | · | · | · | · | · | · | · | · | · | · |  | 4 of 8 | 27.0 s | not yet |

**Evading.** How many seconds the brain of the row stays free from that of the column, on average. More is better.

| | brain | MAP | SON | MPC | OPU | AST | Q38 | PLN | GEM | HAI | NEO | SOL | TER | QW4 | OSS | MIN | RUL | INK | NEM | O56 | JDZ | escaped | average time free | run |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|---|---|
| MAP | **Map-based MPC brain** |  | · | 🟩 27.7 | · | · | · | ⬜ 26.3 | · | · | · | · | · | · | · | · | 🟩 28.2 | · | · | · | · | 11 of 24 | 27.4 s | **+5.1 s** |
| SON | **Claude Sonnet 5.5** | · |  | · | 🟩 27.3 | · | 🟩 28.6 | · | · | 🟩 29.3 | ⬜ 26.2 | · | · | ⬜ 26.3 | 🟩 28.9 | · | 🟩 28.1 | · | · | · | · | 30 of 56 | 27.8 s | **+5.0 s** |
| MPC | **MPC brain** | 🟩 28.1 | · |  | · | · | · | 🟩 28.6 | 🟩 29.5 | · | · | · | · | · | ⬜ 25.8 | · | 🟩 28.8 | 🟩 29.6 | 🟩 29.6 | · | · | 34 of 56 | 28.6 s | **+4.8 s** |
| OPU | **Claude Opus 5.5** | · | 🟩 28.4 | · |  | · | 🟩 29.0 | · | · | 🟩 28.7 | 🟩 27.1 | · | · | ⬜ 25.1 | 🟩 29.9 | · | ⬜ 25.8 | · | · | · | · | 31 of 56 | 27.7 s | **+4.7 s** |
| AST | **GPT-6.3 Astra (Codex)** | · | · | · | · |  | · | · | · | · | · | 🟩 27.3 | 🟩 28.1 | · | · | · | ⬜ 26.1 | · | · | · | · | 9 of 24 | 27.2 s | **+4.7 s** |
| Q38 | **Qwen3.8-27B** | · | ⬜ 26.3 | · | 🟥 24.9 | · |  | · | · | 🟩 28.7 | 🟥 23.1 | · | · | 🟩 29.2 | 🟩 27.7 | · | 🟩 28.5 | · | · | · | · | 30 of 56 | 26.9 s | **+4.0 s** |
| PLN | **Planner** | 🟩 27.7 | · | 🟩 28.5 | · | · | · |  | 🟩 28.7 | · | · | · | · | · | 🟩 30.0 | 🟩 29.9 | 🟩 27.7 | 🟩 30.0 | 🟥 23.7 | · | · | 40 of 64 | 28.3 s | **+3.8 s** |
| GEM | **Gemma 4 26B A4B** | · | · | 🟥 24.7 | · | · | · | 🟥 24.8 |  | · | · | · | · | · | 🟩 27.2 | · | 🟩 29.3 | 🟩 30.0 | 🟩 27.9 | · | · | 31 of 48 | 27.3 s | **+3.8 s** |
| HAI | **Claude Haiku 5.5** | · | 🟩 27.4 | · | 🟩 27.4 | · | ⬜ 26.8 | · | · |  | ⬜ 25.3 | · | · | 🟩 28.3 | 🟥 23.4 | · | ⬜ 26.5 | · | · | · | · | 28 of 56 | 26.4 s | **+3.7 s** |
| NEO | **Gemini 4 Neon** | · | 🟩 27.6 | · | 🟩 27.7 | · | 🟩 29.6 | · | · | 🟩 27.6 |  | · | · | 🟥 25.0 | 🟩 28.6 | · | 🟥 23.3 | · | · | · | · | 30 of 56 | 27.1 s | **+3.7 s** |
| SOL | **GPT-6.2 Sol (Codex)** | · | · | · | · | ⬜ 26.5 | · | · | · | · | · |  | ⬜ 26.2 | · | · | · | ⬜ 26.0 | · | · | · | · | 8 of 24 | 26.2 s | **+3.5 s** |
| TER | **GPT-6.1 Terra (Codex)** | · | · | · | · | 🟩 27.6 | · | · | · | · | · | 🟥 24.8 |  | · | · | · | 🟥 24.8 | · | · | · | · | 11 of 24 | 25.7 s | **+3.2 s** |
| QW4 | **Qwen4-35B-A3B** | · | ⬜ 26.2 | · | 🟥 23.3 | · | 🟩 27.8 | · | · | 🟩 29.8 | 🟥 20.1 | · | · |  | 🟩 27.1 | · | ⬜ 26.7 | 🟩 27.5 | · | · | · | 32 of 64 | 26.1 s | **+2.6 s** |
| OSS | **gpt-oss-20b** | · | 🟩 27.3 | 🟩 27.1 | 🟥 20.9 | · | 🟥 20.7 | 🟥 20.9 | 🟥 24.8 | ⬜ 26.1 | 🟥 19.7 | · | · | ⬜ 26.0 |  | 🟩 29.3 | 🟥 19.7 | 🟩 29.4 | 🟥 23.8 | · | · | 47 of 104 | 24.3 s | **+0.7 s** |
| MIN | **Ministral 3 14B Reasoning** | · | · | · | · | · | · | 🟥 19.7 | · | · | · | · | · | · | 🟥 23.1 |  | ⬜ 26.9 | · | · | · | · | 9 of 24 | 23.2 s | **+0.6 s** |
| RUL | **Fixed rules** | 🟥 23.6 | 🟥 23.9 | 🟥 17.9 | 🟥 24.0 | 🟥 20.7 | 🟥 21.4 | ⬜ 25.8 | ⬜ 25.9 | 🟥 23.1 | 🟥 20.3 | 🟥 21.8 | 🟥 21.6 | 🟥 21.2 | ⬜ 25.2 | 🟩 30.0 |  | ⬜ 26.0 | ⬜ 26.0 | 🟥 21.1 | ⬜ 27.0 | 66 of 152 | 23.5 s | **+0.0 s** |
| INK | **Inkling 2 Mini** | · | · | 🟥 22.8 | · | · | · | 🟥 19.5 | 🟥 19.5 | · | · | · | · | 🟥 21.2 | 🟥 25.0 | · | 🟥 23.4 |  | 🟥 21.9 | · | · | 19 of 56 | 21.9 s | **−1.0 s** |
| NEM | **Nemotron 3 Nano 30B A3B** | · | · | 🟥 16.8 | · | · | · | 🟥 15.1 | 🟥 20.1 | · | · | · | · | · | 🟥 16.6 | · | 🟥 18.5 | 🟩 28.3 |  | · | · | 12 of 48 | 19.3 s | **−4.3 s** |
| O56 | **Claude Opus 5.6 (Claude Code)** | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | 🟩 28.0 | · | · |  | · | 4 of 8 | 28.0 s | not yet |
| JDZ | **Jingdong Zhang (a person)** | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | 🟥 17.7 | · | · | · |  | 1 of 8 | 17.7 s | not yet |

### Pair by pair

| pair, the winner first | free longer by | p | escaped, the first | escaped, the other | records |
|---|---|---|---|---|---|
| **Gemini 4 Neon** against Claude Opus 5.5 | +0.6 s | 0.78 | 4 of 8 | 3 of 8 | [`records/pairs/neon_vs_opus`](records/pairs/neon_vs_opus) |
| **Gemini 4 Neon** against Claude Sonnet 5.5 | +1.3 s | 0.53 | 4 of 8 | 3 of 8 | [`records/pairs/neon_vs_sonnet`](records/pairs/neon_vs_sonnet) |
| **Gemini 4 Neon** against Qwen3.8-27B | +6.5 s | 0.06 | 6 of 8 | 3 of 8 | [`records/pairs/neon_vs_qwen38`](records/pairs/neon_vs_qwen38) |
| **Gemini 4 Neon** against Qwen4-35B-A3B | +4.9 s | 0.28 | 4 of 8 | 3 of 8 | [`records/pairs/neon_vs_qwen4`](records/pairs/neon_vs_qwen4) |
| **Gemini 4 Neon** against Claude Haiku 5.5 | +2.3 s | 0.50 | 5 of 8 | 4 of 8 | [`records/pairs/neon_vs_haiku`](records/pairs/neon_vs_haiku) |
| **Gemini 4 Neon** against Fixed rules | +3.0 s | 0.30 | 0 of 8 | 1 of 8 | [`records/neon_vs_rules`](records/neon_vs_rules) |
| **Gemini 4 Neon** against gpt-oss-20b | +8.9 s | 0.03 | 7 of 8 | 1 of 8 | [`records/pairs/gptoss_vs_neon`](records/pairs/gptoss_vs_neon) |
| **MPC brain** against Planner | +0.1 s | 0.97 | 4 of 8 | 3 of 8 | [`records/pairs/mpc_vs_search`](records/pairs/mpc_vs_search) |
| **Planner** against Map-based MPC brain | +1.4 s | 0.38 | 3 of 8 | 2 of 8 | [`records/pairs/mpcmap_vs_search`](records/pairs/mpcmap_vs_search) |
| **Planner** against Gemma 4 26B A4B | +3.9 s | 0.22 | 5 of 8 | 3 of 8 | [`records/pairs/gemma4_vs_search`](records/pairs/gemma4_vs_search) |
| **Planner** against Fixed rules | +1.9 s | 0.50 | 2 of 8 | 5 of 8 | [`records/search_vs_rules`](records/search_vs_rules) |
| **Planner** against gpt-oss-20b | +9.1 s | 0.02 | 7 of 8 | 1 of 8 | [`records/pairs/search_vs_gptoss`](records/pairs/search_vs_gptoss) |
| **Planner** against Ministral 3 14B Reasoning | +10.2 s | 0.03 | 7 of 8 | 2 of 8 | [`records/pairs/ministral3_vs_search`](records/pairs/ministral3_vs_search) |
| **Planner** against Nemotron 3 Nano 30B A3B | +8.5 s | 0.07 | 5 of 8 | 0 of 8 | [`records/pairs/search_vs_nemotron3`](records/pairs/search_vs_nemotron3) |
| **Planner** against Inkling 2 Mini | +10.5 s | 0.03 | 8 of 8 | 2 of 8 | [`records/pairs/search_vs_inkling2`](records/pairs/search_vs_inkling2) |
| **Claude Opus 5.5** against Claude Sonnet 5.5 | +1.1 s | 0.38 | 5 of 8 | 2 of 8 | [`records/pairs/opus_vs_sonnet`](records/pairs/opus_vs_sonnet) |
| **Claude Opus 5.5** against Qwen3.8-27B | +4.1 s | 0.12 | 5 of 8 | 3 of 8 | [`records/pairs/opus_vs_qwen38`](records/pairs/opus_vs_qwen38) |
| **Claude Opus 5.5** against Qwen4-35B-A3B | +1.7 s | 0.60 | 4 of 8 | 0 of 8 | [`records/pairs/opus_vs_qwen4`](records/pairs/opus_vs_qwen4) |
| **Claude Opus 5.5** against Claude Haiku 5.5 | +1.3 s | 0.31 | 4 of 8 | 3 of 8 | [`records/pairs/haiku_vs_opus`](records/pairs/haiku_vs_opus) |
| **Claude Opus 5.5** against Fixed rules | +1.7 s | 0.56 | 3 of 8 | 4 of 8 | [`records/opus_vs_rules`](records/opus_vs_rules) |
| **Claude Opus 5.5** against gpt-oss-20b | +9.1 s | 0.03 | 7 of 8 | 2 of 8 | [`records/pairs/gptoss_vs_opus`](records/pairs/gptoss_vs_opus) |
| **MPC brain** against Map-based MPC brain | +0.4 s | 0.81 | 3 of 8 | 4 of 8 | [`records/pairs/mpcmap_vs_mpc`](records/pairs/mpcmap_vs_mpc) |
| **MPC brain** against Gemma 4 26B A4B | +4.8 s | 0.12 | 6 of 8 | 3 of 8 | [`records/pairs/gemma4_vs_mpc`](records/pairs/gemma4_vs_mpc) |
| **MPC brain** against Fixed rules | +10.9 s | 0.02 | 5 of 8 | 1 of 8 | [`records/mpc_vs_rules`](records/mpc_vs_rules) |
| **gpt-oss-20b** against MPC brain | +1.3 s | 0.56 | 5 of 8 | 4 of 8 | [`records/pairs/mpc_vs_gptoss`](records/pairs/mpc_vs_gptoss) |
| **MPC brain** against Nemotron 3 Nano 30B A3B | +12.8 s | 0.01 | 6 of 8 | 0 of 8 | [`records/pairs/mpc_vs_nemotron3`](records/pairs/mpc_vs_nemotron3) |
| **MPC brain** against Inkling 2 Mini | +6.8 s | 0.03 | 6 of 8 | 2 of 8 | [`records/pairs/mpc_vs_inkling2`](records/pairs/mpc_vs_inkling2) |
| **GPT-6.3 Astra (Codex)** against GPT-6.2 Sol (Codex) | +0.8 s | 0.62 | 2 of 8 | 1 of 8 | [`records/pairs/astra_vs_sol62`](records/pairs/astra_vs_sol62) |
| **GPT-6.3 Astra (Codex)** against GPT-6.1 Terra (Codex) | +0.4 s | 0.80 | 5 of 8 | 3 of 8 | [`records/pairs/astra_vs_terra61`](records/pairs/astra_vs_terra61) |
| **GPT-6.3 Astra (Codex)** against Fixed rules | +5.5 s | 0.12 | 2 of 8 | 2 of 8 | [`records/astra_vs_rules`](records/astra_vs_rules) |
| **Map-based MPC brain** against Fixed rules | +4.6 s | 0.23 | 5 of 8 | 3 of 8 | [`records/mpcmap_vs_rules`](records/mpcmap_vs_rules) |
| **GPT-6.2 Sol (Codex)** against GPT-6.1 Terra (Codex) | +1.4 s | 0.62 | 3 of 8 | 3 of 8 | [`records/pairs/sol62_vs_terra61`](records/pairs/sol62_vs_terra61) |
| **GPT-6.2 Sol (Codex)** against Fixed rules | +4.2 s | 0.31 | 4 of 8 | 3 of 8 | [`records/sol62_vs_rules`](records/sol62_vs_rules) |
| **Claude Sonnet 5.5** against Qwen3.8-27B | +2.3 s | 0.38 | 6 of 8 | 5 of 8 | [`records/pairs/qwen38_vs_sonnet`](records/pairs/qwen38_vs_sonnet) |
| **Claude Sonnet 5.5** against Qwen4-35B-A3B | +0.1 s | 0.97 | 3 of 8 | 5 of 8 | [`records/pairs/qwen4_vs_sonnet`](records/pairs/qwen4_vs_sonnet) |
| **Claude Sonnet 5.5** against Claude Haiku 5.5 | +1.9 s | 0.50 | 6 of 8 | 6 of 8 | [`records/pairs/haiku_vs_sonnet`](records/pairs/haiku_vs_sonnet) |
| **Claude Sonnet 5.5** against Fixed rules | +4.2 s | 0.25 | 3 of 8 | 5 of 8 | [`records/sonnet_vs_rules`](records/sonnet_vs_rules) |
| **Claude Sonnet 5.5** against gpt-oss-20b | +1.6 s | 0.75 | 7 of 8 | 6 of 8 | [`records/pairs/gptoss_vs_sonnet`](records/pairs/gptoss_vs_sonnet) |
| **Qwen3.8-27B** against Qwen4-35B-A3B | +1.4 s | 0.56 | 5 of 8 | 5 of 8 | [`records/match3_qwen_quad12`](records/match3_qwen_quad12) |
| **Qwen3.8-27B** against Claude Haiku 5.5 | +1.9 s | 0.38 | 5 of 8 | 5 of 8 | [`records/pairs/haiku_vs_qwen38`](records/pairs/haiku_vs_qwen38) |
| **Qwen3.8-27B** against Fixed rules | +7.1 s | 0.08 | 5 of 8 | 2 of 8 | [`records/qwen38_vs_rules`](records/qwen38_vs_rules) |
| **Qwen3.8-27B** against gpt-oss-20b | +7.0 s | 0.05 | 4 of 8 | 0 of 8 | [`records/pairs/gptoss_vs_qwen38`](records/pairs/gptoss_vs_qwen38) |
| **GPT-6.1 Terra (Codex)** against Fixed rules | +3.2 s | 0.31 | 5 of 8 | 2 of 8 | [`records/terra61_vs_rules`](records/terra61_vs_rules) |
| **Qwen4-35B-A3B** against Claude Haiku 5.5 | +1.5 s | 0.50 | 7 of 8 | 6 of 8 | [`records/pairs/haiku_vs_qwen4`](records/pairs/haiku_vs_qwen4) |
| **Qwen4-35B-A3B** against Fixed rules | +5.5 s | 0.16 | 2 of 8 | 1 of 8 | [`records/qwen4_vs_rules`](records/qwen4_vs_rules) |
| **Qwen4-35B-A3B** against gpt-oss-20b | +1.1 s | 0.75 | 4 of 8 | 5 of 8 | [`records/pairs/gptoss_vs_qwen4`](records/pairs/gptoss_vs_qwen4) |
| **Qwen4-35B-A3B** against Inkling 2 Mini | +6.4 s | 0.12 | 6 of 8 | 1 of 8 | [`records/pairs/inkling2_vs_qwen4`](records/pairs/inkling2_vs_qwen4) |
| **Gemma 4 26B A4B** against Fixed rules | +3.4 s | 0.50 | 6 of 8 | 5 of 8 | [`records/gemma4_vs_rules`](records/gemma4_vs_rules) |
| **Gemma 4 26B A4B** against gpt-oss-20b | +2.4 s | 0.38 | 4 of 8 | 4 of 8 | [`records/pairs/gemma4_vs_gptoss`](records/pairs/gemma4_vs_gptoss) |
| **Gemma 4 26B A4B** against Nemotron 3 Nano 30B A3B | +7.8 s | 0.06 | 7 of 8 | 3 of 8 | [`records/pairs/gemma4_vs_nemotron3`](records/pairs/gemma4_vs_nemotron3) |
| **Gemma 4 26B A4B** against Inkling 2 Mini | +10.5 s | 0.03 | 8 of 8 | 2 of 8 | [`records/pairs/gemma4_vs_inkling2`](records/pairs/gemma4_vs_inkling2) |
| **Claude Haiku 5.5** against Fixed rules | +3.3 s | 0.31 | 2 of 8 | 3 of 8 | [`records/haiku_vs_rules`](records/haiku_vs_rules) |
| **gpt-oss-20b** against Claude Haiku 5.5 | +2.6 s | 0.20 | 3 of 8 | 2 of 8 | [`records/pairs/gptoss_vs_haiku`](records/pairs/gptoss_vs_haiku) |
| **Fixed rules** against gpt-oss-20b | +5.4 s | 0.32 | 4 of 8 | 2 of 8 | [`records/gptoss_vs_rules`](records/gptoss_vs_rules) |
| **Fixed rules** against Ministral 3 14B Reasoning | +3.1 s | 0.12 | 8 of 8 | 4 of 8 | [`records/ministral3_vs_rules`](records/ministral3_vs_rules) |
| **Fixed rules** against Nemotron 3 Nano 30B A3B | +7.5 s | 0.11 | 6 of 8 | 1 of 8 | [`records/nemotron3_vs_rules`](records/nemotron3_vs_rules) |
| **Fixed rules** against Inkling 2 Mini | +2.6 s | 0.59 | 6 of 8 | 3 of 8 | [`records/inkling2_vs_rules`](records/inkling2_vs_rules) |
| **Claude Opus 5.6 (Claude Code)** against Fixed rules | +6.9 s | 0.06 | 4 of 8 | 1 of 8 | [`records/opus56_vs_rules`](records/opus56_vs_rules) |
| **Fixed rules** against Jingdong Zhang (a person) | +9.4 s | 0.03 | 4 of 8 | 1 of 8 | [`records/JingdongZhang_vs_rules`](records/JingdongZhang_vs_rules) |
| **gpt-oss-20b** against Ministral 3 14B Reasoning | +6.2 s | 0.06 | 7 of 8 | 3 of 8 | [`records/pairs/ministral3_vs_gptoss`](records/pairs/ministral3_vs_gptoss) |
| **gpt-oss-20b** against Nemotron 3 Nano 30B A3B | +7.2 s | 0.19 | 5 of 8 | 2 of 8 | [`records/pairs/nemotron3_vs_gptoss`](records/pairs/nemotron3_vs_gptoss) |
| **gpt-oss-20b** against Inkling 2 Mini | +4.4 s | 0.38 | 6 of 8 | 5 of 8 | [`records/pairs/inkling2_vs_gptoss`](records/pairs/inkling2_vs_gptoss) |
| **Nemotron 3 Nano 30B A3B** against Inkling 2 Mini | +6.4 s | 0.12 | 6 of 8 | 4 of 8 | [`records/pairs/nemotron3_vs_inkling2`](records/pairs/nemotron3_vs_inkling2) |

## How a chase is scored

By the clock: how long the evader stayed free. The chaser wants it short, the evader long. A chase without a tag counts with its 30 s. A fall ends the chase: an evader that falls is caught there, a chaser that falls tags no one. So every entrant has two abilities, as [World Chase Tag's athletes](https://www.worldchasetag.com/chasers) have: how often and how fast it catches, how often it escapes and how long it stays free. The two make the margin that orders a match: average time free less average chase time, how much longer an entrant stays free than it lets the others. The whole method, where it is looser than World Chase Tag, and what it cannot say yet: [`docs/SCORING.md`](docs/SCORING.md).

## The human scale

How good is a robot at tag, measured by people? A win rate between robots says who is better, not how good: two slow players share their wins as two fast ones do. So every entrant, a cerebellum under a brain, meets the same field of opponents in both roles: a stand-in for an athlete in slow motion ([`humanoid/person.py`](humanoid/person.py)), at 15 speeds from standing still to full pace. At full pace it runs 4 m/s, an excellent time round obstacles, and crosses the structures at half of that; it never falls. 5 arenas, 8 starts: 1,200 games an entrant.

**0 %** is a stand-in that never moves, **100 %** the stand-in at full pace playing the same field; below 0 % an entrant does worse than somebody who stands still. The score is the mean of the two roles. In brackets 95 % intervals over the starting positions. The last two columns are the scale's raw material: the mean speed of the fastest athlete the entrant still beats.

| rank | cerebellum (low-level controller) | brain | human scale | as chaser | as evader | own falls | catches an athlete at | escapes an athlete at |
|---|---|---|---|---|---|---|---|---|
| 1 | **GR00T decoupled** | Fixed rules (the reference brain) | **12.3 % (11.1 to 13.5)** | 12.7 % (12.0 to 13.5) | 11.9 % (9.6 to 14.1) | 2 of 1,200 | 0.49 m/s | 0.67 m/s |
| 2 | **SONIC** | Fixed rules (the reference brain) | **10.3 % (8.7 to 11.7)** | 8.5 % (7.5 to 9.6) | 12.1 % (9.4 to 14.6) | 17 of 1,200 | 0.33 m/s | 0.68 m/s |
| 3 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **10.0 % (8.7 to 11.3)** | 5.8 % (4.7 to 6.8) | 14.2 % (11.8 to 16.5) | 31 of 1,200 | 0.22 m/s | 0.75 m/s |
| 4 | **`wct_platforms_getup`** | Fixed rules (the reference brain) | **8.8 % (7.5 to 10.0)** | 4.8 % (3.9 to 5.7) | 12.7 % (10.7 to 14.8) | 8 of 1,200 | 0.18 m/s | 0.70 m/s |
| 5 | **`wct_platforms`** | Fixed rules (the reference brain) | **8.8 % (7.9 to 9.8)** | 4.8 % (4.0 to 5.7) | 12.9 % (11.0 to 14.7) | 6 of 1,200 | 0.18 m/s | 0.70 m/s |
| 6 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **8.3 % (7.0 to 9.6)** | 6.2 % (5.2 to 7.3) | 10.4 % (8.1 to 12.6) | 19 of 1,200 | 0.24 m/s | 0.62 m/s |
| 7 | **Holosoma FastSAC** | Fixed rules (the reference brain) | **7.5 % (6.5 to 8.6)** | 7.0 % (6.4 to 7.6) | 8.1 % (6.2 to 10.0) | 7 of 1,200 | 0.27 m/s | 0.55 m/s |
| 8 | **PHP student** | Fixed rules (the reference brain) | **7.1 % (5.9 to 8.3)** | 4.3 % (3.5 to 5.1) | 10.0 % (7.7 to 12.2) | 117 of 1,200 | 0.16 m/s | 0.61 m/s |
| 9 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **0.3 % (-0.8 to 1.4)** | 1.7 % (1.1 to 2.2) | -1.1 % (-3.1 to 1.0) | 633 of 1,200 | 0.06 m/s | 0.25 m/s |
| – | *a jogger, 2.7 m/s* | the stand-in's | 72.3 % (71.0 to 73.6) | 72.5 % (70.1 to 74.8) | 72.2 % (70.4 to 73.9) | 0 of 1,200 | 2.77 m/s | 2.64 m/s |
| – | *a person who only walks, 1.4 m/s* | the stand-in's | 36.1 % (35.4 to 36.7) | 32.8 % (32.1 to 33.5) | 39.3 % (38.1 to 40.5) | 0 of 1,200 | 1.25 m/s | 1.57 m/s |

The same games in the four numbers World Chase Tag gives for an athlete. Everybody here has met the same opponents, so the numbers of a robot and of a person can be laid side by side; a chase without a tag counts with its 30 s:

| who | caught, as chaser | average chase time | escaped, as evader | average time free |
|---|---|---|---|---|
| **GR00T decoupled** | 152 of 600 (25 %) | 25.9 s | 226 of 600 (38 %) | 16.9 s |
| **SONIC** | 135 of 600 (22 %) | 26.4 s | 223 of 600 (37 %) | 17.1 s |
| **`wct_moves_robust_s2`** | 95 of 600 (16 %) | 27.3 s | 242 of 600 (40 %) | 17.3 s |
| **`wct_platforms_getup`** | 82 of 600 (14 %) | 27.6 s | 235 of 600 (39 %) | 17.2 s |
| **`wct_platforms`** | 84 of 600 (14 %) | 27.6 s | 236 of 600 (39 %) | 17.4 s |
| **`wct_walls_clean_s4`** | 96 of 600 (16 %) | 27.4 s | 217 of 600 (36 %) | 16.9 s |
| **Holosoma FastSAC** | 95 of 600 (16 %) | 28.0 s | 201 of 600 (34 %) | 15.8 s |
| **PHP student** | 75 of 600 (12 %) | 28.1 s | 211 of 600 (35 %) | 16.7 s |
| **Super Visual Mimic, released policy** | 32 of 600 (5 %) | 29.3 s | 91 of 600 (15 %) | 11.6 s |
| *a jogger, 2.7 m/s* | 516 of 600 (86 %) | 8.6 s | 507 of 600 (84 %) | 26.6 s |
| *a person who only walks, 1.4 m/s* | 351 of 600 (58 %) | 17.9 s | 405 of 600 (68 %) | 22.8 s |

Arena by arena, both roles together:

| cerebellum (low-level controller) | WCT Quad | WCT 8 m Quad | WCT Backyard, 2021 | WCT 2 arena, 2017 | WCT arena, 2016 |
|---|---|---|---|---|---|
| **GR00T decoupled** | 6 % | 26 % | 11 % | 6 % | 10 % |
| **SONIC** | 6 % | 10 % | 12 % | 7 % | 15 % |
| **`wct_moves_robust_s2`** | 11 % | 10 % | 10 % | 6 % | 13 % |
| **`wct_platforms_getup`** | 11 % | 7 % | 11 % | 4 % | 10 % |
| **`wct_platforms`** | 10 % | 6 % | 10 % | 5 % | 12 % |
| **`wct_walls_clean_s4`** | 6 % | 10 % | 10 % | 5 % | 10 % |
| **Holosoma FastSAC** | 5 % | 15 % | 6 % | 4 % | 7 % |
| **PHP student** | 6 % | 2 % | 11 % | 6 % | 10 % |
| **Super Visual Mimic, released policy** | -2 % | -3 % | 0 % | 1 % | 4 % |
| *a jogger, 2.7 m/s* | 72 % | 82 % | 68 % | 70 % | 70 % |
| *a person who only walks, 1.4 m/s* | 36 % | 40 % | 35 % | 34 % | 36 % |

Method and limits: [`benchmark/README.md`](benchmark/README.md#the-human-scale). Records: [`records/human_scale`](records/human_scale).

### Brains on the human scale

What does a language model add to the same robot? Every brain here steers `wct_moves_robust_s2` in the arena WCT Quad. A model answers up to 60 times a game, so all of them, the fixed rules too, were measured by search (`human_scale.py --search`): 4 starting positions, 32 games a brain. A search finds about a point less than the full field: compare these scores with one another, not with those above.

| brain (high-level controller) | human scale | as chaser | as evader | points over the fixed rules | own falls | invalid answers |
|---|---|---|---|---|---|---|
| **GPT-6.3 Astra (Codex)** | **17.4 % (13.5 to 21.4)** | 15.3 % (7.2 to 21.2) | 19.5 % (15.6 to 22.7) | +6.3 (+1.6 to +10.5) | 0 | 0 |
| **Map-based MPC brain** | **16.9 % (15.4 to 19.5)** | 12.8 % (9.7 to 16.2) | 21.1 % (19.4 to 22.7) | +5.8 (+3.9 to +7.6) | 0 | 0 |
| **Gemini 4 Neon** | **15.4 % (10.7 to 20.5)** | 12.8 % (5.9 to 20.0) | 18.0 % (13.4 to 22.7) | +4.3 (-1.2 to +9.3) | 0 | 0 |
| **MPC brain** | **13.7 % (11.5 to 16.0)** | 7.8 % (2.5 to 14.1) | 19.5 % (18.0 to 21.2) | +2.6 (+0.1 to +4.7) | 0 | 0 |
| **Qwen3.8-27B** | **12.9 % (11.5 to 14.5)** | 6.2 % (3.1 to 8.8) | 19.5 % (15.6 to 22.7) | +1.8 (-0.9 to +4.4) | 1 | 25 |
| **Gemma 4 26B A4B** | **12.1 % (11.4 to 12.7)** | 6.2 % (3.1 to 8.8) | 18.0 % (14.7 to 21.7) | +1.1 (-0.9 to +2.9) | 2 | 0 |
| **Qwen4-35B-A3B** | **12.0 % (8.6 to 15.4)** | 4.4 % (1.2 to 7.5) | 19.5 % (13.4 to 25.8) | +0.9 (-2.7 to +4.5) | 3 | 5 |
| **Claude Sonnet 5.5** | **11.3 % (9.5 to 12.6)** | 3.1 % (1.2 to 5.0) | 19.5 % (15.6 to 22.7) | +0.3 (-0.9 to +1.6) | 2 | 0 |
| **gpt-oss-20b** | **11.1 % (8.9 to 14.9)** | 7.2 % (2.5 to 14.1) | 15.0 % (13.4 to 16.7) | +0.0 (-3.1 to +4.8) | 3 | 0 |
| **Fixed rules (the reference brain)** | **11.1 % (9.6 to 12.6)** | 5.6 % (2.5 to 8.1) | 16.5 % (11.8 to 21.5) | – | 2 | 0 |
| **Planner** | **10.5 % (6.5 to 14.6)** | 5.9 % (2.5 to 10.3) | 15.0 % (9.2 to 20.6) | -0.6 (-5.0 to +5.1) | 1 | 0 |
| **Inkling 2 Mini** | **10.4 % (7.9 to 11.8)** | 1.2 % (0.0 to 2.8) | 19.5 % (15.6 to 22.7) | -0.7 (-4.1 to +1.9) | 8 | 12 |
| **Claude Opus 5.5** | **9.5 % (8.1 to 11.5)** | 5.9 % (2.5 to 10.3) | 13.2 % (5.5 to 21.1) | -1.5 (-3.2 to +0.0) | 1 | 0 |
| **Claude Haiku 5.5** | **9.4 % (4.3 to 13.7)** | 5.6 % (2.5 to 8.1) | 13.2 % (5.5 to 21.1) | -1.7 (-5.5 to +1.4) | 2 | 0 |
| **Ministral 3 14B Reasoning** | **8.1 % (7.2 to 9.0)** | 1.2 % (0.0 to 2.8) | 15.0 % (13.4 to 16.7) | -2.9 (-4.9 to -1.3) | 10 | 179 |
| **Nemotron 3 Nano 30B A3B** | **6.2 % (5.6 to 6.8)** | 1.9 % (0.0 to 4.7) | 10.5 % (8.3 to 12.6) | -4.9 (-6.5 to -3.3) | 4 | 157 |
| *stands still, knows nothing of the game* | 0.0 % (0.0 to 0.0) | 0.0 % (0.0 to 0.0) | 0.0 % (0.0 to 0.0) | -11.1 (-12.6 to -9.6) | 0 | – |
| *walks from one random place to the next, knows nothing of the game* | -0.3 % (-2.9 to 2.8) | 5.0 % (0.9 to 10.3) | -5.6 % (-6.8 to -4.5) | -11.4 (-13.8 to -7.4) | 19 | – |

The interval of the lead leaves out zero only for GPT-6.3 Astra (Codex) (ahead of the fixed rules), Map-based MPC brain (ahead of the fixed rules), MPC brain (ahead of the fixed rules), Ministral 3 14B Reasoning (behind the fixed rules), Nemotron 3 Nano 30B A3B (behind the fixed rules). 4 starting positions are few, and the intervals are rough: the exact test that decides matches could not call any of these leads more than chance. Records, with every answer: [`records/human_scale_brains`](records/human_scale_brains).

## Arenas

Every arena is a real one, today's or a past event's: its measures are those of the real one as closely as its source gives them, and the source is named. Games are played in each with walls 1 m beyond its lines, which keep the robots in.

| arena | `--arena` | what it is in the world | where its measures come from |
|---|---|---|---|
| **WCT Quad** | `quad12` | the competition arena of World Chase Tag, the Quad: 12 x 12 m, structures of boards on steel tubes up to 1.85 m; version 4 of its model. The Frontline closes the south to a robot that only walks, so the chaser starts on the floor behind it | [World Chase Tag's specification](https://www.worldchasetag.com/quad), the drawings of an installed arena and, for the Sisters, broadcast frames of WCT 4; every number is traced in [`arena/README.md`](../arena/README.md) ([World Chase Tag, no date](../docs/REFERENCES.md#wctquad), [2020](../docs/REFERENCES.md#wct2020)) |
| **WCT 8 m Quad** | `quad8` | World Chase Tag's small arena, the Compact Quad: 8.1 x 8.1 m; two caged platforms and two frames of long boards, joined into a ring by four beams at about 1.15 m. It is built to be vaulted: a walking robot stays outside the ring, on the floor along its west and south | [World Chase Tag's specification](https://www.worldchasetag.com/quad) for the size; the top view shown by its licensee for the Americas (the [clearance diagram](https://americanparkour.com/news/world-chase-tag-americas-offers-new-8-meter-quad/)) for the layout, and that picture's perspective and the same modules of the 12 m arena for the heights; every reading is in [`arena/make_quad8.py`](../arena/make_quad8.py) ([World Chase Tag, no date](../docs/REFERENCES.md#wctquad); [American Parkour, 2023](../docs/REFERENCES.md#apk2023)) |
| **WCT 7 Quad, 2026** | `wct2026` | the 12 m Quad as it stood at World Chase Tag's world championship WCT 7 (Evry-Courcouronnes near Paris, June 2026): the layout of `quad12` board for board, in the measures of that event, inside its sloping bank. Two rails along the east tower close the east of the arena to a robot that only walks | World Chase Tag's broadcast ([WCT7 Open Semi-Final](https://www.youtube.com/watch?v=6evVY388P6k)), 3,043 readings in 22 frames from above and from all sides, boards good to about 1 cm in the arena's own scale, which is good to 3 %; two frames kept out of the fit are foretold to 1.5 and 2.1 cm; see [`arena/make_wct2026.py`](../arena/make_wct2026.py) and [`arena/README.md`](../arena/README.md) ([World Chase Tag, 2026c](../docs/REFERENCES.md#wct2026c)) |
| **WCT Backyard, 2021** | `wct2021` | the garden arena of World Chase Tag's Backyard Flight Club of 2021: 13.0 x 11.6 m, the 12 m Quad's kit in a layout of its own: two square tables, two towers with a sloping board between them, platforms in cages of tubes, a high beam with a ladder of rails, a row of beams along the hedge. Bars and struts between the structures close ways that an athlete steps through; the floor left to a walking robot is one long way round | no drawing is public: measured from World Chase Tag's 4K video of the event ([BYFC - 1v1 Parkour Tag Finals](https://www.youtube.com/watch?v=hYAtiX-8p80)), 748 readings in 23 frames, boards good to 2 to 3 cm; two frames kept out of the fit are foretold to 2.6 and 5.9 cm; see [`arena/make_wct2021.py`](../arena/make_wct2021.py) and [`arena/README.md`](../arena/README.md) ([World Chase Tag, 2021](../docs/REFERENCES.md#wct2021)) |
| **Blacklist Flight Club, 2018** | `flight2018` | the arena of World Chase Tag's Blacklist Flight Club (Noisy-le-Grand near Paris, March 2018): 7.1 x 7.2 m with two dark platforms, two T-shaped structures, a narrow beam and three tube frames | no drawing is public: measured from two recordings, World Chase Tag's from the side ([Volume 2](https://www.youtube.com/watch?v=7OFLmqmeDPQ)) and a television report from above ([BlackList Parkour](https://www.youtube.com/watch?v=Tjr6Ow0-TDg)), 256 readings in 10 frames; four frames kept out of the fit are foretold to 2.8 to 4.8 cm, and a second measurement made apart from it lies 6 cm away; see [`arena/measure/flight2018.md`](../arena/measure/flight2018.md) and [`arena/README.md`](../arena/README.md) ([World Chase Tag, 2018d](../docs/REFERENCES.md#wct2018d); [BlackList Parkour, 2018](../docs/REFERENCES.md#blacklist2018)) |
| **WCT 2 arena, 2017** | `wct2017` | the arena World Chase Tag built for its second championship (York Hall, London, July 2017): 12.4 x 12.4 m, painted boards on scaffold tubes: a front line of beams, tables, two ramps, a high table with two posts of 2 m, a caged platform. Every structure is something to go round, and the floor is in one piece | no drawing is public: measured from World Chase Tag's own videos of the event ([WCT 2 - Match 4](https://www.youtube.com/watch?v=D28gAjgfK3s) and three more), 262 readings in seven frames from two camera positions, good to 0.1 to 0.3 m; see [`arena/make_wct2017.py`](../arena/make_wct2017.py) and [`arena/README.md`](../arena/README.md) ([World Chase Tag, 2017c](../docs/REFERENCES.md#wct2017c), [2018a](../docs/REFERENCES.md#wct2018a), [2018b](../docs/REFERENCES.md#wct2018b), [2018c](../docs/REFERENCES.md#wct2018c)) |
| **WCT arena, 2016** | `wct2016` | the arena of the first Chase Tag championship ("The Storror Chase Off", Trinity Buoy Wharf, London, December 2016): 13.5 x 13.0 m, dark boards on tube frames: a front line of two beams with a low board between them, two low tables, two towers with a sloping board, three platforms, two ramps. Every structure is something to go round, and the floor is in one piece | World Chase Tag's own plan of it, without measures ([Explanation of Team Chase-Off rules](https://www.youtube.com/watch?v=_xxfFsWpTuQ)), for what stands where; the measures from its videos of the event ([Evasion Compilation](https://www.youtube.com/watch?v=COJKU8s2pMw), [Highlights 2](https://www.youtube.com/watch?v=syj1OCHD7jc)), 175 readings in seven frames from four camera places, good to 0.1 to 0.3 m; see [`arena/make_wct2016.py`](../arena/make_wct2016.py) and [`arena/README.md`](../arena/README.md) ([World Chase Tag, 2016b](../docs/REFERENCES.md#wct2016), [2017a](../docs/REFERENCES.md#wct2017a), [2017b](../docs/REFERENCES.md#wct2017b)) |
| **WCT Meetup 13, 2016** | `meetup13` | the arena of World Chase Tag's Meetup 13 (The Chainstore, London, March 2016): 11.1 x 9.6 m of a gym's rubber floor with five vault boxes joined by single tubes, a six-sided box, benches, a low rail and a tractor's tyre. Its east and its west meet in two gaps of 0.75 m | no drawing is public: measured from World Chase Tag's video of the day ([Meetup 13](https://www.youtube.com/watch?v=QiqztJM3mRA)), 1,213 readings in 29 frames, boxes good to 2 cm; three frames kept out of the fit are foretold to 1.4 to 2.9 cm; see [`arena/make_meetup13.py`](../arena/make_meetup13.py) and [`arena/README.md`](../arena/README.md) ([World Chase Tag, 2016a](../docs/REFERENCES.md#wct2016m13)) |
| **Chainstore, 2015** | `wct2015` | the parkour gym in which World Chase Tag filmed an early form of its game, Ultimate Tag (The Chainstore, London, December 2015): a hall of 20.8 x 11.9 m, open floor with vault boxes and bars in the west, blocks, a platform, stairs, decks and frames of tube in the east | no drawing is public: measured from World Chase Tag's video ([Ultimate Tag at The Chainstore](https://www.youtube.com/watch?v=59zZFmS4Jgw)), 687 readings in 12 frames from nine camera places, parts good to 5 to 10 cm; two frames kept out of the fit are foretold to 3.9 and 4.8 cm; see [`arena/make_wct2015.py`](../arena/make_wct2015.py) and [`arena/README.md`](../arena/README.md) ([World Chase Tag, 2015](../docs/REFERENCES.md#wct2015)) |
| **Kabaddi court** | `kabaddi` | the men's court of standard-style kabaddi: 13 x 10 m with a lobby along each side, open floor | the International Kabaddi Federation's Rules of Kabaddi, as given in [Wikipedia](https://en.wikipedia.org/wiki/Kabaddi); see [`arena/kabaddi_court.xml`](../arena/kabaddi_court.xml) ([Wikipedia, 2026](../docs/REFERENCES.md#wikipedia2026)) |
| **Kho-kho field** | `khokho` | the playfield of the Kho Kho World Cup 2025: 22 x 16 m, two posts 19 m apart, open floor between them | the [rule book of the Kho Kho World Cup India 2025](https://khokhochampions.com/wp-content/uploads/2024/11/WORLD-CUP-RULE-BOOK.pdf) and its layout drawing; see [`arena/khokho_court.xml`](../arena/khokho_court.xml) ([Kho Kho World Cup India 2025, 2024](../docs/REFERENCES.md#khokho2024)) |
| **Parkour park** | `parkour` | Lappset's example area Parkour S: 13 x 10 m with a climbing frame, a cube on its corner, monkey bars, vault rails, balance bars and balls; nothing is climbed, the frames are gone round | the maker's data sheets of the [area](https://webapi.lappset.com/server/api/v1/en/pdf/220591) and of each product for the sizes, the plan in its [brochure](https://premierplaysolutions.co.uk/brochure/LAPPSET_PARKOUR_SOLUTIONS_EN.pdf) (page 20) for the places; see [`arena/parkour_park.xml`](../arena/parkour_park.xml) ([Lappset, no date](../docs/REFERENCES.md#lappset)) |
| **RoboMaster 2022 Battlefield** | `rmua2022` | the field for autonomous ground robots at the RoboMaster 2022 University AI Challenge (Shenzhen, June 2022), 8.08 x 4.48 m with nine fixed blocks, a low perimeter wall that carries a fence of 2 m, and four corner frames | chapter 2 of the [RoboMaster 2022 University AI Challenge Rules Manual V1.1](https://www.robomaster.com/en-US/resource/pages/announcement/1376) and the 3D model of the field that its page 9 links; what comes from which, and what is chosen here, is in [`arena/make_rmua2022.py`](../arena/make_rmua2022.py) ([RoboMaster Organizing Committee, 2022](../docs/REFERENCES.md#robomaster2022)) |
| **WCT Quad, version 3** | `quad` | version 3 of the model of World Chase Tag's 12 m arena, superseded: its Sisters stand at 1.60 m, so a robot walks under them from the Starter Plate into the arena, which the real arena does not allow. Kept because matches 1 and 2 were played in it ([what version 4 corrects](../arena/README.md#the-wct-quad)) | [World Chase Tag's specification](https://www.worldchasetag.com/quad) and the drawings of an installed arena; every number is traced in [`arena/README.md`](../arena/README.md) ([World Chase Tag, no date](../docs/REFERENCES.md#wctquad)) |

## Tracks

A track is what a brain is given. Entries of different tracks are not compared.

| track | what the brain is given | status |
|---|---|---|
| **Global information** | where both robots are (position, heading, speed, footing), the map of the arena, the planned ways | open |
| **Onboard RGB camera** | only the picture from the robot's own camera: no positions, no map | open |

## Entries and their sources

Where every brain and every cerebellum on this page comes from.

| brain (high-level controller) | source | settings |
|---|---|---|
| **Claude Haiku 5.5** | [Anthropic](https://www.anthropic.com) ([Anthropic, 2026a](../docs/REFERENCES.md#anthropic2026a)), model `claude-haiku-5-5`, called through the Claude Code command-line client 2.1.310, which adds about 1,000 characters of its own to every request, nothing of them about the game: a version line, a line that calls the model a Claude agent, and a note on the environment (folder, platform, how to handle files, the model's name, the date) | medium effort, no tools, one model call per answer |
| **Claude Sonnet 5.5** | [Anthropic](https://www.anthropic.com) ([Anthropic, 2026c](../docs/REFERENCES.md#anthropic2026c)), model `claude-sonnet-5-5`, called through the Claude Code command-line client 2.1.310, which adds about 1,000 characters of its own to every request, nothing of them about the game: a version line, a line that calls the model a Claude agent, and a note on the environment (folder, platform, how to handle files, the model's name, the date) | medium effort, no tools, one model call per answer |
| **Claude Opus 5.5** | [Anthropic](https://www.anthropic.com) ([Anthropic, 2026b](../docs/REFERENCES.md#anthropic2026b)), model `claude-opus-5-5`, called through the Claude Code command-line client 2.1.310, which adds about 1,000 characters of its own to every request, nothing of them about the game: a version line, a line that calls the model a Claude agent, and a note on the environment (folder, platform, how to handle files, the model's name, the date) | medium effort, no tools, one model call per answer |
| **Gemini 4 Neon** | [Google](https://deepmind.google/models/gemini/) ([Google DeepMind, 2026](../docs/REFERENCES.md#google2026)), model `gemini-4-neon`, called through the Antigravity command-line client 1.6.1, which adds about 400 tokens of its own to every request | medium effort, no tools, one model call per answer |
| **Qwen4-35B-A3B** | [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) ([Qwen Team, 2026b](../docs/REFERENCES.md#qwen2026b)), open weights `Qwen/Qwen4-35B-A3B` at revision `c93e56b`, served in BF16 on two NVIDIA A100 by vLLM ([Kwon et al., 2023](../docs/REFERENCES.md#kwon2023)) in the image `vllm/vllm-openai:qwen4`, called through [`examples/openai_player.py`](../examples/openai_player.py) | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Qwen3.8-27B** | [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B) ([Qwen Team, 2026a](../docs/REFERENCES.md#qwen2026a)), open weights `Qwen/Qwen3.8-27B` at revision `1d4bf0f`, served in BF16 on two NVIDIA A100 by vLLM 0.30.0 ([Kwon et al., 2023](../docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](../examples/openai_player.py) | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **GPT-6.3 Astra (Codex)** | [OpenAI](https://openai.com/index/introducing-gpt-6-3-astra/) ([OpenAI, 2026c](../docs/REFERENCES.md#openai2026c)), model `gpt-6.3-astra`, called through the Codex command-line client 0.180.0 by [`examples/codex_player.py`](../examples/codex_player.py) | medium effort. The Codex client sends the definitions of 10 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in 3 of its 7,419 answers the model called a tool first and answered in a second model call; every other answer was one model call |
| **GPT-6.2 Sol (Codex)** | [OpenAI](https://developers.openai.com/api/docs/models/gpt-6.2-sol) ([OpenAI, 2026b](../docs/REFERENCES.md#openai2026b)), model `gpt-6.2-sol`, called through the Codex command-line client 0.180.0 by [`examples/codex_player.py`](../examples/codex_player.py) | medium effort. The Codex client sends the definitions of 10 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in 48 of its 4,084 answers the model called a tool first and answered in a second model call; every other answer was one model call |
| **GPT-6.1 Terra (Codex)** | [OpenAI](https://openai.com/index/introducing-gpt-6-1-terra/) ([OpenAI, 2026a](../docs/REFERENCES.md#openai2026a)), model `gpt-6.1-terra`, called through the Codex command-line client 0.180.0 by [`examples/codex_player.py`](../examples/codex_player.py) | medium effort. The Codex client sends the definitions of 9 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in none of its 3,925 answers did the model call a tool: every answer was one model call |
| **Claude Opus 5.6 (Claude Code)** | [Anthropic](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) ([Anthropic, 2026d](../docs/REFERENCES.md#anthropic2026d)), model `claude-opus-5-6`, called through the Claude Code command-line client 2.1.358 by [`examples/claude_player.py`](../examples/claude_player.py) | medium effort, no tools, one model call per answer. The Claude Code client adds about 1,900 characters of its own to every request and cannot be told to leave them out under a login, so this is an agent by the rule of CONTRIBUTING.md: a version line, a line that calls the model a Claude agent, a note with the account's e-mail address, and a note on the environment (folder, platform, how to handle files, the model's name, the date); nothing about the game |
| **gpt-oss-20b** | [OpenAI](https://huggingface.co/openai/gpt-oss-20b) ([OpenAI, 2025](../docs/REFERENCES.md#openai2025)), open weights `openai/gpt-oss-20b` at revision `6cee5e8`, served in their own MXFP4 on one NVIDIA A100 by vLLM 0.11.0 ([Kwon et al., 2023](../docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](../examples/openai_player.py) with `--system-as gpt-oss` | `reasoning_effort` medium, sampling of the server (temperature 1.0, top_p 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Inkling 2 Mini** | [Thinking Machines Lab](https://huggingface.co/thinkingmachines/Inkling-2-Mini) ([Thinking Machines Lab, 2026](../docs/REFERENCES.md#thinkingmachines2026)), open weights `thinkingmachines/Inkling-2-Mini` at revision `5703cc2`, served on one NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](../docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](../examples/openai_player.py) | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Nemotron 3 Nano 30B A3B** | [NVIDIA](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8) ([NVIDIA, 2025](../docs/REFERENCES.md#nvidia2025)), open weights `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` at revision `9bee194`, served in FP8 on one NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](../docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](../examples/openai_player.py) | thinking on, as the model does by itself, sampling of the model's `generation_config.json` (temperature 1.0, top_p 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Gemma 4 26B A4B** | [Google](https://huggingface.co/google/gemma-4-26B-A4B-it) ([Gemma Team, 2026](../docs/REFERENCES.md#gemma2026)), open weights `google/gemma-4-26B-A4B-it` at revision `4d7ae49`, served in BF16 on two NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](../docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](../examples/openai_player.py) | thinking on (`enable_thinking`), sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 64), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Planner** | this repository: [`humanoid/search.py`](humanoid/search.py), its settings chosen on 112 starts that are not scored, against the fixed rules | no model: solves the chase on the map as a game of two and follows the best line of play (`humanoid/search.py`); one CPU core |
| **MPC brain** | this repository: [`examples/mpc_brain.py`](../examples/mpc_brain.py) with the weights `examples/mpc_brain.npz`, trained on games in the 12 m Quad, mostly against the fixed rules, which are also the exam's opponent; the final networks were trained without games on the exam's seeds, but many training and tuning games began from the exam's eight starting positions | no language model: sampling-based model predictive control, 256 random goals per turn, 2.5 s rollouts, a learned critic (21 small networks per role); one CPU core |
| **Map-based MPC brain** | this repository: [`examples/mpc_map_brain.py`](../examples/mpc_map_brain.py) with the weights `examples/mpc_map_brain.npz`, fitted to recorded games in six arenas (`quad12`, `quad8`, `wct2021`, `kabaddi`, `khokho`, `rmua2022`), about 12 % of the decisions against the fixed rules, which are also the exam's opponent | no language model: sampling-based model predictive control, 256 random goals per turn, 2.5 s rollouts; states are valued half by a pursuit-evasion game solved on the floor map, half by 8 small networks per role; one CPU core, 0.13 s a decision (median) and some seconds for the first of a game, in which it solves the map |
| **Ministral 3 14B Reasoning** | [Mistral AI](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512) ([Liu, A.H. et al., 2026](../docs/REFERENCES.md#liu2026ministral)), open weights `mistralai/Ministral-3-14B-Reasoning-2512` at revision `5d85865`, served in BF16 on two NVIDIA A100 by vLLM 0.36.0rc1 (nightly build of commit `9d797df78`; [Kwon et al., 2023](../docs/REFERENCES.md#kwon2023)), called through [`examples/openai_player.py`](../examples/openai_player.py) with `--system-as mistral-reasoning` | thinking on, temperature 1.0 and top_p 0.95 as its makers advise, at most 16384 output tokens an answer, thinking included; no tools, one model call per answer |
| **Jingdong Zhang (a person)** | [Jingdong Zhang](https://github.com/Evergreen0929), by hand | a person who points at the floor on the page of [`examples/human_brain.py`](../examples/human_brain.py), in a world that waits; practice from starts 5000 to 5003 before it; this is his first complete run, and a second one is in `records/JingdongZhang_vs_rules_again` |
| **Fixed rules (the reference brain)** | this repository: [`humanoid/agents.py`](humanoid/agents.py) | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) |
| **Seeker (the camera track's reference brain)** | this repository: [`benchmark/seeker.py`](benchmark/seeker.py) | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) |

| cerebellum (low-level controller) | name after `@` | source | weights | licence of the weights |
|---|---|---|---|---|
| **`wct_moves_robust_s2`** | `moves-robust-s2` | trained for this benchmark ([`training/`](../training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](../docs/REFERENCES.md#liu2026)) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](../docs/REFERENCES.md#wu2026)) | [`policy/`](../policy) | Apache-2.0 |
| **`wct_walls_clean_s4`** | `walls-clean-s4` | trained for this benchmark ([`training/`](../training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](../docs/REFERENCES.md#liu2026)) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](../docs/REFERENCES.md#wu2026)) | [`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4) | Apache-2.0 |
| **Super Visual Mimic, released policy** | `released` | the authors of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](../docs/REFERENCES.md#liu2026)): the policy of their web demo, [supervisualmimic.github.io](https://github.com/SuperVisualMimic/supervisualmimic.github.io) at commit `1cbf225`, not changed here | fetched by `humanoid/fetch_svm.py` | Apache-2.0 |
| **GR00T decoupled** | `groot-decoupled` | NVIDIA: [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) at commit `1e1ec4f`, not changed | [`policies/groot_decoupled/`](../policies/groot_decoupled) | NVIDIA Open Model License |
| **Holosoma FastSAC** | `holosoma-fastsac` | Amazon FAR: [Holosoma](https://github.com/amazon-far/holosoma) ([Amazon FAR et al., 2025](../docs/REFERENCES.md#holosoma2025)) at commit `efd7676`, not changed | [`policies/holosoma_fastsac/`](../policies/holosoma_fastsac) | Apache-2.0 |
| **PHP student** | `php-student` | the authors of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](../docs/REFERENCES.md#wu2026)): their release `student-assets-v1`, not changed | [`policies/php_student/`](../policies/php_student) | Apache-2.0 |
| **SONIC** | `sonic` | NVIDIA: [GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) ([Luo et al., 2025](../docs/REFERENCES.md#luo2025)) at revision `6733128`, not changed; its networks (865 MB) are fetched by [`humanoid/fetch_sonic.py`](humanoid/fetch_sonic.py), not included | fetched by [`humanoid/fetch_sonic.py`](humanoid/fetch_sonic.py); settings in [`policies/sonic/`](../policies/sonic) | NVIDIA Open Model License |
| **`wct_platforms`** | `platforms` | trained for this benchmark ([`training/`](../training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](../docs/REFERENCES.md#liu2026)) at commit `6db2a22`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](../docs/REFERENCES.md#wu2026)) | [`policies/wct_platforms/`](../policies/wct_platforms) | Apache-2.0 |
| **`wct_platforms_getup`** | `platforms-getup` | trained for this benchmark ([`training/`](../training)) with the training code of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) ([Liu et al., 2026](../docs/REFERENCES.md#liu2026)) at commit `6db2a22`, from the weights of `wct_platforms`, on its clips rebuilt for this arena and on moves made with the motion matcher of [Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](../docs/REFERENCES.md#wu2026)) | [`policies/wct_platforms_getup/`](../policies/wct_platforms_getup) | Apache-2.0 |

## Brains

The high-level controllers. In a match between brains both robots run under one cerebellum, so that a difference is a difference in the decisions. Ranks hold within a match: the numbers depend on who played. Seconds an answer: the median time a model took; the simulation waits, so it does not count.

### Brains across cerebellums

Every brain's margin under each cerebellum, and its two abilities over all of them. A brain whose rank holds from one column to the next owes it to its decisions, not to one body.

| brain (high-level controller) | under `wct_moves_robust_s2` (Match 1) | under `wct_walls_clean_s4` (Match 2) | all | caught, as chaser | average chase time | escaped, as evader | average time free |
|---|---|---|---|---|---|---|---|
| **Claude Haiku 5.5** | +2.3 s | +1.3 s | **+1.8 s** | 11 of 32 (34 %) | 27.8 s | 23 of 32 (72 %) | 29.6 s |
| **Claude Opus 5.5** | +0.4 s | -1.9 s | **-0.7 s** | 12 of 32 (38 %) | 28.2 s | 24 of 32 (75 %) | 27.5 s |
| **Claude Sonnet 5.5** | -2.8 s | +0.6 s | **-1.1 s** | 7 of 32 (22 %) | 28.4 s | 19 of 32 (59 %) | 27.4 s |

### Match 3: track Global information, cerebellum `wct_moves_robust_s2`, arena WCT Quad

Round robin, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 16 games. Records: [`records/match3_qwen_quad12`](records/match3_qwen_quad12).

| rank | brain (high-level controller) | settings | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls | invalid answers | seconds an answer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Qwen3.8-27B** | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | **+1.4 s** | 3 of 8 (38 %) | 27.8 s | 5 of 8 (62 %) | 29.2 s | +0 | 0 | 16 | 72.7 |
| 2 | **Qwen4-35B-A3B** | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | **-1.4 s** | 3 of 8 (38 %) | 29.2 s | 5 of 8 (62 %) | 27.8 s | +0 | 3 | 15 | 7.7 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| Qwen3.8-27B against Qwen4-35B-A3B | 5 : 5 | 234 s : 222 s | Qwen3.8-27B | +1.4 s | 0.56 |

### Match 1: track Global information, cerebellum `wct_moves_robust_s2`, arena WCT Quad, version 3

Round robin, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-21; 48 games. Records: [`records/match1_wct_arena`](records/match1_wct_arena).

| rank | brain (high-level controller) | settings | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls | invalid answers | seconds an answer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Claude Haiku 5.5** | medium effort, no tools, one model call per answer | **+2.3 s** | 7 of 16 (44 %) | 27.3 s | 13 of 16 (81 %) | 29.6 s | +4 | 1 | 0 | 4.5 |
| 2 | **Claude Opus 5.5** | medium effort, no tools, one model call per answer | **+0.4 s** | 5 of 16 (31 %) | 27.8 s | 13 of 16 (81 %) | 28.3 s | +2 | 0 | 0 | 5.5 |
| 3 | **Claude Sonnet 5.5** | medium effort, no tools, one model call per answer | **-2.8 s** | 2 of 16 (12 %) | 29.3 s | 8 of 16 (50 %) | 26.5 s | -6 | 0 | 0 | 2.9 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| Claude Haiku 5.5 against Claude Opus 5.5 | 6 : 6 | 234 s : 224 s | Claude Haiku 5.5 | +1.3 s | 0.50 |
| Claude Haiku 5.5 against Claude Sonnet 5.5 | 7 : 3 | 240 s : 213 s | Claude Haiku 5.5 | +3.3 s | 0.06 |
| Claude Opus 5.5 against Claude Sonnet 5.5 | 7 : 5 | 229 s : 211 s | Claude Opus 5.5 | +2.2 s | 0.50 |

### Match 2: track Global information, cerebellum `wct_walls_clean_s4`, arena WCT Quad, version 3

Round robin, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Records: [`records/match2_walls_clean_s4`](records/match2_walls_clean_s4).

| rank | brain (high-level controller) | settings | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls | invalid answers | seconds an answer |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **Claude Haiku 5.5** | medium effort, no tools, one model call per answer | **+1.3 s** | 4 of 16 (25 %) | 28.2 s | 10 of 16 (62 %) | 29.5 s | -2 | 1 | 0 | 3.8 |
| 2 | **Claude Sonnet 5.5** | medium effort, no tools, one model call per answer | **+0.6 s** | 5 of 16 (31 %) | 27.6 s | 11 of 16 (69 %) | 28.2 s | +0 | 0 | 0 | 2.9 |
| 3 | **Claude Opus 5.5** | medium effort, no tools, one model call per answer | **-1.9 s** | 7 of 16 (44 %) | 28.6 s | 11 of 16 (69 %) | 26.8 s | +2 | 0 | 1 | 5.6 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| Claude Opus 5.5 against Claude Haiku 5.5 | 6 : 4 | 222 s : 237 s | Claude Opus 5.5 | -1.9 s | 0.50 |
| Claude Haiku 5.5 against Claude Sonnet 5.5 | 6 : 6 | 235 s : 230 s | Claude Haiku 5.5 | +0.6 s | 1.00 |
| Claude Sonnet 5.5 against Claude Opus 5.5 | 5 : 5 | 221 s : 207 s | Claude Sonnet 5.5 | +1.8 s | 0.44 |

### Reference match against the fixed rules: track Global information

Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, 30 s (`--match BRAIN,rules --seeds 8`, 16 games). The same opponent and the same seeds for everyone.

| brain (high-level controller) | cerebellum (low-level controller) | settings | caught, as chaser | average chase time | escaped, as evader | average time free | own falls | records |
|---|---|---|---|---|---|---|---|---|
| Fixed rules (the reference brain) against itself | `wct_moves_robust_s2` | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 6 of 8 (75 %) | 21.7 s | 2 of 8 (25 %) | 21.7 s | 0 | [`data/wct_moves_robust_s2/quad12`](data/wct_moves_robust_s2/quad12) |
| Fixed rules (the reference brain) against itself | `wct_walls_clean_s4` | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 2 of 8 (25 %) | 27.2 s | 6 of 8 (75 %) | 27.2 s | 0 | [`data/wct_walls_clean_s4/quad12`](data/wct_walls_clean_s4/quad12) |
| Fixed rules (the reference brain) against itself | Super Visual Mimic, released policy | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 5 of 8 (62 %) | 15.4 s | 3 of 8 (38 %) | 15.4 s | 7 | [`data/released_policy/quad12`](data/released_policy/quad12) |
| Fixed rules (the reference brain) against itself | GR00T decoupled | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 1 of 8 (12 %) | 28.4 s | 7 of 8 (88 %) | 28.4 s | 0 | [`data/groot_decoupled/quad12`](data/groot_decoupled/quad12) |
| Fixed rules (the reference brain) against itself | Holosoma FastSAC | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 1 of 8 (12 %) | 29.2 s | 7 of 8 (88 %) | 29.2 s | 0 | [`data/holosoma_fastsac/quad12`](data/holosoma_fastsac/quad12) |
| Fixed rules (the reference brain) against itself | PHP student | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 2 of 8 (25 %) | 26.0 s | 6 of 8 (75 %) | 26.0 s | 2 | [`data/php_student/quad12`](data/php_student/quad12) |
| Fixed rules (the reference brain) against itself | SONIC | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 4 of 8 (50 %) | 24.5 s | 4 of 8 (50 %) | 24.5 s | 0 | [`data/sonic/quad12`](data/sonic/quad12) |
| Fixed rules (the reference brain) against itself | `wct_platforms` | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 2 of 8 (25 %) | 27.1 s | 6 of 8 (75 %) | 27.1 s | 0 | [`data/wct_platforms/quad12`](data/wct_platforms/quad12) |
| Fixed rules (the reference brain) against itself | `wct_platforms_getup` | no model: chase the other robot; flee to where the lead is greatest (`humanoid/agents.py`) | 3 of 8 (38 %) | 26.6 s | 5 of 8 (62 %) | 26.6 s | 0 | [`data/wct_platforms_getup/quad12`](data/wct_platforms_getup/quad12) |
| **Qwen4-35B-A3B** | `wct_moves_robust_s2` | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 7 of 8 (88 %) | 21.2 s | 2 of 8 (25 %) | 26.7 s | 0 | [`records/qwen4_vs_rules`](records/qwen4_vs_rules) |
| **Qwen3.8-27B** | `wct_moves_robust_s2` | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 6 of 8 (75 %) | 21.4 s | 5 of 8 (62 %) | 28.5 s | 1 | [`records/qwen38_vs_rules`](records/qwen38_vs_rules) |
| **Claude Haiku 5.5** | `wct_moves_robust_s2` | medium effort, no tools, one model call per answer | 5 of 8 (62 %) | 23.1 s | 2 of 8 (25 %) | 26.5 s | 3 | [`records/haiku_vs_rules`](records/haiku_vs_rules) |
| **Claude Opus 5.5** | `wct_moves_robust_s2` | medium effort, no tools, one model call per answer | 4 of 8 (50 %) | 24.0 s | 3 of 8 (38 %) | 25.8 s | 1 | [`records/opus_vs_rules`](records/opus_vs_rules) |
| **Claude Sonnet 5.5** | `wct_moves_robust_s2` | medium effort, no tools, one model call per answer | 3 of 8 (38 %) | 23.9 s | 3 of 8 (38 %) | 28.1 s | 4 | [`records/sonnet_vs_rules`](records/sonnet_vs_rules) |
| **gpt-oss-20b** | `wct_moves_robust_s2` | `reasoning_effort` medium, sampling of the server (temperature 1.0, top_p 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 4 of 8 (50 %) | 25.2 s | 2 of 8 (25 %) | 19.7 s | 1 | [`records/gptoss_vs_rules`](records/gptoss_vs_rules) |
| **Gemini 4 Neon** | `wct_moves_robust_s2` | medium effort, no tools, one model call per answer | 7 of 8 (88 %) | 20.3 s | 0 of 8 (0 %) | 23.3 s | 1 | [`records/neon_vs_rules`](records/neon_vs_rules) |
| **Inkling 2 Mini** | `wct_moves_robust_s2` | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 2 of 8 (25 %) | 26.0 s | 3 of 8 (38 %) | 23.4 s | 7 | [`records/inkling2_vs_rules`](records/inkling2_vs_rules) |
| **Nemotron 3 Nano 30B A3B** | `wct_moves_robust_s2` | thinking on, as the model does by itself, sampling of the model's `generation_config.json` (temperature 1.0, top_p 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 2 of 8 (25 %) | 26.0 s | 1 of 8 (12 %) | 18.5 s | 3 | [`records/nemotron3_vs_rules`](records/nemotron3_vs_rules) |
| **Gemma 4 26B A4B** | `wct_moves_robust_s2` | thinking on (`enable_thinking`), sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 64), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 3 of 8 (38 %) | 25.9 s | 6 of 8 (75 %) | 29.3 s | 3 | [`records/gemma4_vs_rules`](records/gemma4_vs_rules) |
| **Planner** | `wct_moves_robust_s2` | no model: solves the chase on the map as a game of two and follows the best line of play (`humanoid/search.py`); one CPU core | 3 of 8 (38 %) | 25.8 s | 2 of 8 (25 %) | 27.7 s | 0 | [`records/search_vs_rules`](records/search_vs_rules) |
| **MPC brain** | `wct_moves_robust_s2` | no language model: sampling-based model predictive control, 256 random goals per turn, 2.5 s rollouts, a learned critic (21 small networks per role); one CPU core | 7 of 8 (88 %) | 17.9 s | 5 of 8 (62 %) | 28.8 s | 0 | [`records/mpc_vs_rules`](records/mpc_vs_rules) |
| **Map-based MPC brain** | `wct_moves_robust_s2` | no language model: sampling-based model predictive control, 256 random goals per turn, 2.5 s rollouts; states are valued half by a pursuit-evasion game solved on the floor map, half by 8 small networks per role; one CPU core, 0.13 s a decision (median) and some seconds for the first of a game, in which it solves the map | 5 of 8 (62 %) | 23.6 s | 5 of 8 (62 %) | 28.2 s | 0 | [`records/mpcmap_vs_rules`](records/mpcmap_vs_rules) |
| **Ministral 3 14B Reasoning** | `wct_moves_robust_s2` | thinking on, temperature 1.0 and top_p 0.95 as its makers advise, at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 0 of 8 (0 %) | 30.0 s | 4 of 8 (50 %) | 26.9 s | 3 | [`records/ministral3_vs_rules`](records/ministral3_vs_rules) |
| **GPT-6.3 Astra (Codex)** | `wct_moves_robust_s2` | medium effort. The Codex client sends the definitions of 10 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in 3 of its 7,419 answers the model called a tool first and answered in a second model call; every other answer was one model call | 6 of 8 (75 %) | 20.7 s | 2 of 8 (25 %) | 26.1 s | 0 | [`records/astra_vs_rules`](records/astra_vs_rules) |
| **GPT-6.2 Sol (Codex)** | `wct_moves_robust_s2` | medium effort. The Codex client sends the definitions of 10 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in 48 of its 4,084 answers the model called a tool first and answered in a second model call; every other answer was one model call | 5 of 8 (62 %) | 21.8 s | 4 of 8 (50 %) | 26.0 s | 1 | [`records/sol62_vs_rules`](records/sol62_vs_rules) |
| **GPT-6.1 Terra (Codex)** | `wct_moves_robust_s2` | medium effort. The Codex client sends the definitions of 9 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in none of its 3,925 answers did the model call a tool: every answer was one model call | 6 of 8 (75 %) | 21.6 s | 5 of 8 (62 %) | 24.8 s | 1 | [`records/terra61_vs_rules`](records/terra61_vs_rules) |
| **Jingdong Zhang (a person)** | `wct_moves_robust_s2` | a person who points at the floor on the page of [`examples/human_brain.py`](../examples/human_brain.py), in a world that waits; practice from starts 5000 to 5003 before it; this is his first complete run, and a second one is in `records/JingdongZhang_vs_rules_again` | 4 of 8 (50 %) | 27.0 s | 1 of 8 (12 %) | 17.7 s | 0 | [`records/JingdongZhang_vs_rules`](records/JingdongZhang_vs_rules) |
| **Claude Opus 5.6 (Claude Code)** | `wct_moves_robust_s2` | medium effort, no tools, one model call per answer. The Claude Code client adds about 1,900 characters of its own to every request and cannot be told to leave them out under a login, so this is an agent by the rule of CONTRIBUTING.md: a version line, a line that calls the model a Claude agent, a note with the account's e-mail address, and a note on the environment (folder, platform, how to handle files, the model's name, the date); nothing about the game | 7 of 8 (88 %) | 21.1 s | 4 of 8 (50 %) | 28.0 s | 0 | [`records/opus56_vs_rules`](records/opus56_vs_rules) |

### The brains' cards

<p align="center"><img src="../media/cards.webp" width="880" alt="MPC brain 68; Qwen3.8-27B 62; Claude Opus 5.6 62; Qwen4-35B-A3B 59; GPT-6.3 Astra 59; Map-based MPC brain 58; Claude Sonnet 5.5 57; GPT-6.2 Sol 57; Gemma 4 26B A4B 56; Claude Haiku 5.5 56; GPT-6.1 Terra 55; Gemini 4 Neon 55; Planner 53; Claude Opus 5.5 53; Fixed rules 50; Inkling 2 Mini 46; Ministral 3 14B Reasoning 45; gpt-oss-20b 41; Nemotron 3 Nano 30B A3B 38; Jingdong Zhang 34"></p>

The match above as scores of 100, one card a brain. Overall is the mean of chase and run: the fixed rules, whom everyone plays, have 50 by construction. [What each score means](docs/SCORING.md#the-card).

| brain | overall | chase | run | thinking speed | valid answers | on its feet |
|---|---|---|---|---|---|---|
| **MPC brain** | **68** | 40 | 96 | – | 100 | 100 |
| **Qwen3.8-27B** | **62** | 29 | 95 | 1 | 98 | 94 |
| **Claude Opus 5.6 (Claude Code)** | **62** | 30 | 93 | 43 | 100 | 100 |
| **Qwen4-35B-A3B** | **59** | 29 | 89 | 6 | 98 | 100 |
| **GPT-6.3 Astra (Codex)** | **59** | 31 | 87 | 15 | 100 | 100 |
| **Map-based MPC brain** | **58** | 21 | 94 | – | 100 | 100 |
| **Claude Sonnet 5.5** | **57** | 20 | 94 | 13 | 100 | 75 |
| **GPT-6.2 Sol (Codex)** | **57** | 27 | 87 | 13 | 100 | 94 |
| **Gemma 4 26B A4B** | **56** | 14 | 98 | 1 | 100 | 81 |
| **Claude Haiku 5.5** | **56** | 23 | 88 | 11 | 100 | 81 |
| **GPT-6.1 Terra (Codex)** | **55** | 28 | 83 | 16 | 100 | 94 |
| **Gemini 4 Neon** | **55** | 32 | 78 | 3 | 100 | 94 |
| **Planner** | **53** | 14 | 92 | – | 100 | 100 |
| **Claude Opus 5.5** | **53** | 20 | 86 | 8 | 100 | 94 |
| **Fixed rules (the reference brain)** | **50** | 28 | 72 | 100 | 100 | 100 |
| **Inkling 2 Mini** | **46** | 13 | 78 | 1 | 100 | 56 |
| **Ministral 3 14B Reasoning** | **45** | 0 | 90 | 1 | 85 | 81 |
| **gpt-oss-20b** | **41** | 16 | 66 | 3 | 100 | 94 |
| **Nemotron 3 Nano 30B A3B** | **38** | 13 | 62 | 1 | 90 | 81 |
| **Jingdong Zhang (a person)** | **34** | 10 | 59 | – | 100 | 100 |
| *stands still* | 21 | 0 | 42 | – | – | 100 |
| *walks from one random place to the next* | 32 | 0 | 64 | – | – | 44 |

In italics what a score is worth: two programs that know nothing of the game took the same exam ([`records/still_vs_rules`](records/still_vs_rules), [`records/wander_vs_rules`](records/wander_vs_rules)). Neither ever caught anybody.

**From starts that the board does not use.** The same exam from 16 starts that nobody can have prepared for (`--from-seed 1000`), 32 chases a brain, for the brains whose weights are open: they can be asked again at no one's cost.

| brain | overall there | chase | run | free longer than the rules by | p | overall in the exam | free longer than the rules by |
|---|---|---|---|---|---|---|---|
| **MPC brain** | **57** | 19 | 94 | +4.0 s | 0.07 | 68 | +10.9 s |
| **GPT-6.3 Astra (Codex)** | **56** | 21 | 91 | +3.8 s | 0.02 | 59 | +5.5 s |
| **Map-based MPC brain** | **54** | 15 | 93 | +2.5 s | 0.16 | 58 | +4.6 s |
| **Planner** | **53** | 17 | 89 | +1.8 s | 0.38 | 53 | +1.9 s |
| **Qwen4-35B-A3B** | **52** | 15 | 90 | +1.4 s | 0.58 | 59 | +5.5 s |
| **Gemma 4 26B A4B** | **51** | 15 | 88 | +0.8 s | 0.69 | 56 | +3.4 s |
| **Qwen3.8-27B** | **48** | 9 | 86 | −1.4 s | 0.52 | 62 | +7.1 s |
| **gpt-oss-20b** | **46** | 6 | 86 | −2.3 s | 0.14 | 41 | −5.4 s |
| **Inkling 2 Mini** | **44** | 8 | 80 | −3.7 s | 0.03 | 46 | −2.6 s |
| **Nemotron 3 Nano 30B A3B** | **41** | 4 | 77 | −5.6 s | 0.00 | 38 | −7.5 s |
| **Ministral 3 14B Reasoning** | **41** | 3 | 78 | −5.6 s | 0.00 | 45 | −3.1 s |

Records: [`records/exam_fresh/astra_vs_rules`](records/exam_fresh/astra_vs_rules), [`records/exam_fresh/gemma4_vs_rules`](records/exam_fresh/gemma4_vs_rules), [`records/exam_fresh/gptoss_vs_rules`](records/exam_fresh/gptoss_vs_rules), [`records/exam_fresh/inkling2_vs_rules`](records/exam_fresh/inkling2_vs_rules), [`records/exam_fresh/ministral3_vs_rules`](records/exam_fresh/ministral3_vs_rules), [`records/exam_fresh/mpc_vs_rules`](records/exam_fresh/mpc_vs_rules), [`records/exam_fresh/mpcmap_vs_rules`](records/exam_fresh/mpcmap_vs_rules), [`records/exam_fresh/nemotron3_vs_rules`](records/exam_fresh/nemotron3_vs_rules), [`records/exam_fresh/qwen38_vs_rules`](records/exam_fresh/qwen38_vs_rules), [`records/exam_fresh/qwen4_vs_rules`](records/exam_fresh/qwen4_vs_rules), [`records/exam_fresh/search_vs_rules`](records/exam_fresh/search_vs_rules).

### On the thinking clock

In every other table the world waits while a brain thinks. Here it does not: both brains think at once, in the time of the game, and an answer of *n* tokens, thinking included, counts *n* / clock seconds after its question; until then the robot goes on to its last point ([the rule](docs/SCORING.md#the-thinking-clock)). It is the same exam, 16 chases against the fixed rules, which write nothing and so answer at once.

**1,000 tokens a second**

| brain | overall | free longer than the rules by | p | the same when the world waits | tokens an answer (median) | they take | answers a chase |
|---|---|---|---|---|---|---|---|
| **Map-based MPC brain** | **58** | +4.6 s | 0.23 | +4.6 s | 0 | 0.0 s | 52 |
| **Claude Opus 5.6 (Claude Code)** | **56** | +3.7 s | 0.38 | +6.9 s | 18 | 0.0 s | 34 |
| **GPT-6.3 Astra (Codex)** | **56** | +3.4 s | 0.23 | +5.5 s | 16 | 0.0 s | 52 |
| **GPT-6.2 Sol (Codex)** | **54** | +2.5 s | 0.35 | +4.2 s | 16 | 0.0 s | 52 |
| **GPT-6.1 Terra (Codex)** | **43** | −4.2 s | 0.33 | +3.2 s | 16 | 0.0 s | 48 |
| **Gemma 4 26B A4B** | **41** | −5.2 s | 0.31 | +3.4 s | 2,863 | 2.9 s | 7 |
| **Qwen4-35B-A3B, no thinking** | **39** | −6.6 s | 0.17 | −3.7 s | 14 | 0.0 s | 40 |
| **Qwen3.8-27B, no thinking** | **39** | −6.6 s | 0.062 | −0.3 s | 14 | 0.0 s | 46 |
| **Gemma 4 26B A4B, no thinking** | **38** | −7.3 s | 0.16 | −1.7 s | 20 | 0.0 s | 42 |
| **gpt-oss-20b, low effort** | **37** | −7.7 s | 0.023 | −4.1 s | 108 | 0.1 s | 48 |
| **Qwen4-35B-A3B** | **37** | −8.1 s | 0.12 | +5.5 s | 374 | 0.4 s | 18 |
| **Inkling 2 Mini, low effort** | **36** | −8.5 s | 0.031 | −4.8 s | 474 | 0.5 s | 31 |
| **Qwen3.8-27B, low effort** | **34** | −9.8 s | 0.031 | +5.3 s | 934 | 0.9 s | 12 |
| **Ministral 3 14B Reasoning, no thinking** | **32** | −10.8 s | 0.039 | −7.8 s | 18 | 0.0 s | 36 |
| **Inkling 2 Mini** | **28** | −13.0 s | 0.039 | −2.6 s | 1,699 | 1.7 s | 9 |
| **Nemotron 3 Nano 30B A3B, no thinking** | **27** | −14.0 s | 0.031 | −14.3 s | 14 | 0.0 s | 46 |
| **gpt-oss-20b** | **25** | −14.9 s | 0.008 | −5.4 s | 1,584 | 1.6 s | 10 |
| **Ministral 3 14B Reasoning** | **24** | −15.7 s | 0.016 | −3.1 s | 7,281 | 7.3 s | 3 |
| **Qwen3.8-27B** | **21** | −17.2 s | 0.008 | +7.1 s | 1,852 | 1.9 s | 7 |
| **Nemotron 3 Nano 30B A3B** | **19** | −18.8 s | 0.008 | −7.5 s | 4,065 | 4.1 s | 4 |

·: not played. Records: [`records/clock1000/gptoss_vs_rules`](records/clock1000/gptoss_vs_rules), [`records/clock1000/gptoss-low_vs_rules`](records/clock1000/gptoss-low_vs_rules), [`records/clock1000/gemma4_vs_rules`](records/clock1000/gemma4_vs_rules), [`records/clock1000/gemma4-off_vs_rules`](records/clock1000/gemma4-off_vs_rules), [`records/clock1000/inkling2_vs_rules`](records/clock1000/inkling2_vs_rules), [`records/clock1000/inkling2-low_vs_rules`](records/clock1000/inkling2-low_vs_rules), [`records/clock1000/nemotron3_vs_rules`](records/clock1000/nemotron3_vs_rules), [`records/clock1000/nemotron3-off_vs_rules`](records/clock1000/nemotron3-off_vs_rules), [`records/clock1000/ministral3_vs_rules`](records/clock1000/ministral3_vs_rules), [`records/clock1000/ministral3-off_vs_rules`](records/clock1000/ministral3-off_vs_rules), [`records/clock1000/mpcmap_vs_rules`](records/clock1000/mpcmap_vs_rules), [`records/clock1000/qwen4_vs_rules`](records/clock1000/qwen4_vs_rules), [`records/clock1000/qwen4-off_vs_rules`](records/clock1000/qwen4-off_vs_rules), [`records/clock1000/astra_vs_rules`](records/clock1000/astra_vs_rules), [`records/clock1000/sol62_vs_rules`](records/clock1000/sol62_vs_rules), [`records/clock1000/terra61_vs_rules`](records/clock1000/terra61_vs_rules), [`records/clock1000/qwen38_vs_rules`](records/clock1000/qwen38_vs_rules), [`records/clock1000/qwen38-low_vs_rules`](records/clock1000/qwen38-low_vs_rules), [`records/clock1000/qwen38-off_vs_rules`](records/clock1000/qwen38-off_vs_rules), [`records/clock1000/opus56_vs_rules`](records/clock1000/opus56_vs_rules).

**Against each other, 1,000 tokens a second**

| | brain | RUL | Q38 off | GEM | Q38 low | OSS | INK | Q38 | NEM | MIN | MAP | O56 | AST | OSS low | SOL | MIN off | INK low | QW4 off | GEM off | NEM off | TER | QW4 | rating |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| RUL | **Fixed rules** |  | 🟩 +6.6 | 🟩 +5.2 | 🟩 **+9.8** | 🟩 **+14.9** | 🟩 **+13.0** | 🟩 **+17.2** | 🟩 **+18.8** | 🟩 **+15.7** | 🟥 −4.6 | 🟥 −3.7 | 🟥 −3.4 | 🟩 **+7.7** | 🟥 −2.5 | 🟩 **+10.8** | 🟩 **+8.5** | 🟩 +6.6 | 🟩 +7.3 | 🟩 **+14.0** | 🟩 +4.2 | 🟩 +8.1 | 0 |
| Q38 off | **Qwen3.8-27B, no thinking** | 🟥 −6.6 |  | · | 🟩 +8.8 | · | · | 🟩 +5.1 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **−6.6 s**<br><sub>−9.8 to −3.5</sub> |
| GEM | **Gemma 4 26B A4B** | 🟥 −5.2 | · |  | · | 🟩 +2.2 | 🟩 +7.4 | · | 🟩 **+10.1** | 🟩 **+8.4** | · | · | · | · | · | · | · | · | 🟥 −3.7 | · | · | · | **−7.5 s**<br><sub>−11.5 to −3.4</sub> |
| Q38 low | **Qwen3.8-27B, low effort** | 🟥 **−9.8** | 🟥 −8.8 | · |  | · | · | 🟩 +5.3 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **−11.7 s**<br><sub>−16.5 to −6.9</sub> |
| OSS | **gpt-oss-20b** | 🟥 **−14.9** | · | 🟥 −2.2 | · |  | 🟩 +4.3 | · | 🟩 **+5.2** | 🟩 +4.5 | · | · | · | 🟥 **−14.0** | · | · | · | · | · | · | · | · | **−11.8 s**<br><sub>−15.0 to −8.1</sub> |
| INK | **Inkling 2 Mini** | 🟥 **−13.0** | · | 🟥 −7.4 | · | 🟥 −4.3 |  | · | 🟩 +4.2 | 🟩 +7.5 | · | · | · | · | · | · | 🟥 **−10.1** | · | · | · | · | · | **−13.5 s**<br><sub>−17.9 to −8.5</sub> |
| Q38 | **Qwen3.8-27B** | 🟥 **−17.2** | 🟥 −5.1 | · | 🟥 −5.3 | · | · |  | · | · | · | · | · | · | · | · | · | · | · | · | · | · | **−15.3 s**<br><sub>−19.3 to −11.0</sub> |
| NEM | **Nemotron 3 Nano 30B A3B** | 🟥 **−18.8** | · | 🟥 **−10.1** | · | 🟥 **−5.2** | 🟥 −4.2 | · |  | 🟩 +3.3 | · | · | · | · | · | · | · | · | · | 🟥 −7.9 | · | · | **−17.1 s**<br><sub>−20.7 to −12.8</sub> |
| MIN | **Ministral 3 14B Reasoning** | 🟥 **−15.7** | · | 🟥 **−8.4** | · | 🟥 −4.5 | 🟥 −7.5 | · | 🟥 −3.3 |  | · | · | · | · | · | 🟥 **−12.6** | · | · | · | · | · | · | **−17.8 s**<br><sub>−22.9 to −11.6</sub> |
| MAP | **Map-based MPC brain** | 🟩 +4.6 | · | · | · | · | · | · | · | · |  | · | · | · | · | · | · | · | · | · | · | · | not yet |
| O56 | **Claude Opus 5.6 (Claude Code)** | 🟩 +3.7 | · | · | · | · | · | · | · | · | · |  | · | · | · | · | · | · | · | · | · | · | not yet |
| AST | **GPT-6.3 Astra (Codex)** | 🟩 +3.4 | · | · | · | · | · | · | · | · | · | · |  | · | · | · | · | · | · | · | · | · | not yet |
| OSS low | **gpt-oss-20b, low effort** | 🟥 **−7.7** | · | · | · | 🟩 **+14.0** | · | · | · | · | · | · | · |  | · | · | · | · | · | · | · | · | not yet |
| SOL | **GPT-6.2 Sol (Codex)** | 🟩 +2.5 | · | · | · | · | · | · | · | · | · | · | · | · |  | · | · | · | · | · | · | · | not yet |
| MIN off | **Ministral 3 14B Reasoning, no thinking** | 🟥 **−10.8** | · | · | · | · | · | · | · | 🟩 **+12.6** | · | · | · | · | · |  | · | · | · | · | · | · | not yet |
| INK low | **Inkling 2 Mini, low effort** | 🟥 **−8.5** | · | · | · | · | 🟩 **+10.1** | · | · | · | · | · | · | · | · | · |  | · | · | · | · | · | not yet |
| QW4 off | **Qwen4-35B-A3B, no thinking** | 🟥 −6.6 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · |  | · | · | · | 🟩 **+6.9** | not yet |
| GEM off | **Gemma 4 26B A4B, no thinking** | 🟥 −7.3 | · | 🟩 +3.7 | · | · | · | · | · | · | · | · | · | · | · | · | · | · |  | · | · | · | not yet |
| NEM off | **Nemotron 3 Nano 30B A3B, no thinking** | 🟥 **−14.0** | · | · | · | · | · | · | 🟩 +7.9 | · | · | · | · | · | · | · | · | · | · |  | · | · | not yet |
| TER | **GPT-6.1 Terra (Codex)** | 🟥 −4.2 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · |  | · | not yet |
| QW4 | **Qwen4-35B-A3B** | 🟥 −8.1 | · | · | · | · | · | · | · | · | · | · | · | · | · | · | · | 🟥 **−6.9** | · | · | · |  | not yet |

Row against column, 16 chases a pair: how many seconds longer the brain of the row stayed free than it let the other, both paying for their tokens at the same rate. 🟩 the row won, 🟥 it lost; **bold**: p ≤ 0.05; ·: not played yet. Rating: seconds stronger than the fixed rules, once a brain has met 3 others. Records: [`records/clock1000/gemma4_vs_gemma4-off`](records/clock1000/gemma4_vs_gemma4-off), [`records/clock1000/gptoss_vs_gptoss-low`](records/clock1000/gptoss_vs_gptoss-low), [`records/clock1000/inkling2_vs_inkling2-low`](records/clock1000/inkling2_vs_inkling2-low), [`records/clock1000/ministral3_vs_ministral3-off`](records/clock1000/ministral3_vs_ministral3-off), [`records/clock1000/nemotron3_vs_nemotron3-off`](records/clock1000/nemotron3_vs_nemotron3-off), [`records/clock1000/qwen38-low_vs_qwen38-off`](records/clock1000/qwen38-low_vs_qwen38-off), [`records/clock1000/qwen38_vs_qwen38-low`](records/clock1000/qwen38_vs_qwen38-low), [`records/clock1000/qwen38_vs_qwen38-off`](records/clock1000/qwen38_vs_qwen38-off), [`records/clock1000/qwen4_vs_qwen4-off`](records/clock1000/qwen4_vs_qwen4-off), [`records/clock1000/gemma4_vs_gptoss`](records/clock1000/gemma4_vs_gptoss), [`records/clock1000/gemma4_vs_inkling2`](records/clock1000/gemma4_vs_inkling2), [`records/clock1000/gemma4_vs_ministral3`](records/clock1000/gemma4_vs_ministral3), [`records/clock1000/gemma4_vs_nemotron3`](records/clock1000/gemma4_vs_nemotron3), [`records/clock1000/gptoss_vs_inkling2`](records/clock1000/gptoss_vs_inkling2), [`records/clock1000/gptoss_vs_nemotron3`](records/clock1000/gptoss_vs_nemotron3), [`records/clock1000/inkling2_vs_nemotron3`](records/clock1000/inkling2_vs_nemotron3), [`records/clock1000/ministral3_vs_gptoss`](records/clock1000/ministral3_vs_gptoss), [`records/clock1000/ministral3_vs_inkling2`](records/clock1000/ministral3_vs_inkling2), [`records/clock1000/ministral3_vs_nemotron3`](records/clock1000/ministral3_vs_nemotron3).

**From starts that the board does not use.** The same exam from 16 starts that nobody can have prepared for (`--from-seed 1000`), 32 chases a brain, for the brains whose weights are open: they can be asked again at no one's cost.

| brain | overall there | chase | run | free longer than the rules by | p | overall in the exam | free longer than the rules by |
|---|---|---|---|---|---|---|---|
| **MPC brain** | **57** | 19 | 94 | +4.0 s | 0.07 | 68 | +10.9 s |
| **GPT-6.3 Astra (Codex)** | **56** | 21 | 91 | +3.8 s | 0.02 | 59 | +5.5 s |
| **Map-based MPC brain** | **54** | 15 | 93 | +2.5 s | 0.16 | 58 | +4.6 s |
| **Planner** | **53** | 17 | 89 | +1.8 s | 0.38 | 53 | +1.9 s |
| **Qwen4-35B-A3B** | **52** | 15 | 90 | +1.4 s | 0.58 | 59 | +5.5 s |
| **Gemma 4 26B A4B** | **51** | 15 | 88 | +0.8 s | 0.69 | 56 | +3.4 s |
| **Qwen3.8-27B** | **48** | 9 | 86 | −1.4 s | 0.52 | 62 | +7.1 s |
| **gpt-oss-20b** | **46** | 6 | 86 | −2.3 s | 0.14 | 41 | −5.4 s |
| **Inkling 2 Mini** | **44** | 8 | 80 | −3.7 s | 0.03 | 46 | −2.6 s |
| **Nemotron 3 Nano 30B A3B** | **41** | 4 | 77 | −5.6 s | 0.00 | 38 | −7.5 s |
| **Ministral 3 14B Reasoning** | **41** | 3 | 78 | −5.6 s | 0.00 | 45 | −3.1 s |

Records: [`records/exam_fresh/astra_vs_rules`](records/exam_fresh/astra_vs_rules), [`records/exam_fresh/gemma4_vs_rules`](records/exam_fresh/gemma4_vs_rules), [`records/exam_fresh/gptoss_vs_rules`](records/exam_fresh/gptoss_vs_rules), [`records/exam_fresh/inkling2_vs_rules`](records/exam_fresh/inkling2_vs_rules), [`records/exam_fresh/ministral3_vs_rules`](records/exam_fresh/ministral3_vs_rules), [`records/exam_fresh/mpc_vs_rules`](records/exam_fresh/mpc_vs_rules), [`records/exam_fresh/mpcmap_vs_rules`](records/exam_fresh/mpcmap_vs_rules), [`records/exam_fresh/nemotron3_vs_rules`](records/exam_fresh/nemotron3_vs_rules), [`records/exam_fresh/qwen38_vs_rules`](records/exam_fresh/qwen38_vs_rules), [`records/exam_fresh/qwen4_vs_rules`](records/exam_fresh/qwen4_vs_rules), [`records/exam_fresh/search_vs_rules`](records/exam_fresh/search_vs_rules).

### Reference match against the fixed rules: track Onboard RGB camera

Every brain can play this one, offline or not: both roles against the reference brain on seeds 0 to 7, arena with walls, 30 s (`--match BRAIN,rules --seeds 8 --track rgb`, 16 games). The same opponent and the same seeds for everyone. The opponent knows where both robots are, as in the other track; the brain does not.

| brain (high-level controller) | cerebellum (low-level controller) | settings | caught, as chaser | average chase time | escaped, as evader | average time free | own falls | records |
|---|---|---|---|---|---|---|---|---|
| **Ministral 3 14B Reasoning** | `wct_moves_robust_s2` | thinking on, temperature 1.0 and top_p 0.95 as its makers advise, at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 3 of 8 (38 %) | 26.6 s | 0 of 8 (0 %) | 11.5 s | 2 | [`records/rgb_ministral3_vs_rules`](records/rgb_ministral3_vs_rules) |
| **Inkling 2 Mini** | `wct_moves_robust_s2` | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 2 of 8 (25 %) | 27.1 s | 1 of 8 (12 %) | 17.2 s | 2 | [`records/rgb_inkling2_vs_rules`](records/rgb_inkling2_vs_rules) |
| **Gemma 4 26B A4B** | `wct_moves_robust_s2` | thinking on (`enable_thinking`), sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 64), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 2 of 8 (25 %) | 25.9 s | 5 of 8 (62 %) | 26.5 s | 4 | [`records/rgb_gemma4_vs_rules`](records/rgb_gemma4_vs_rules) |
| **Qwen4-35B-A3B** | `wct_moves_robust_s2` | `reasoning_effort` low, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 1 of 8 (12 %) | 29.7 s | 1 of 8 (12 %) | 14.7 s | 3 | [`records/rgb_qwen4_vs_rules`](records/rgb_qwen4_vs_rules) |
| **Qwen3.8-27B** | `wct_moves_robust_s2` | `reasoning_effort` medium, sampling of the model's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20), at most 16384 output tokens an answer, thinking included; no tools, one model call per answer | 2 of 8 (25 %) | 27.9 s | 6 of 8 (75 %) | 24.4 s | 3 | [`records/rgb_qwen38_vs_rules`](records/rgb_qwen38_vs_rules) |
| **GPT-6.3 Astra (Codex)** | `wct_moves_robust_s2` | medium effort. The Codex client sends the definitions of 10 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in 3 of its 7,419 answers the model called a tool first and answered in a second model call; every other answer was one model call | 2 of 8 (25 %) | 27.1 s | 5 of 8 (62 %) | 26.1 s | 1 | [`records/rgb_astra_vs_rules`](records/rgb_astra_vs_rules) |
| **GPT-6.2 Sol (Codex)** | `wct_moves_robust_s2` | medium effort. The Codex client sends the definitions of 10 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in 48 of its 4,084 answers the model called a tool first and answered in a second model call; every other answer was one model call | 2 of 8 (25 %) | 28.4 s | 4 of 8 (50 %) | 25.1 s | 3 | [`records/rgb_sol62_vs_rules`](records/rgb_sol62_vs_rules) |
| **GPT-6.1 Terra (Codex)** | `wct_moves_robust_s2` | medium effort. The Codex client sends the definitions of 9 tools of its own and two notes on working with other agents with every request and cannot be told to leave them out, so this is an agent by the rule of CONTRIBUTING.md: in none of its 3,925 answers did the model call a tool: every answer was one model call | 0 of 8 (0 %) | 30.0 s | 0 of 8 (0 %) | 16.4 s | 3 | [`records/rgb_terra61_vs_rules`](records/rgb_terra61_vs_rules) |
| **Seeker (the camera track's reference brain)** | `wct_moves_robust_s2` | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) | 0 of 8 (0 %) | 30.0 s | 1 of 8 (12 %) | 14.6 s | 0 | [`records/rgb_seeker_vs_rules_quad12`](records/rgb_seeker_vs_rules_quad12) |
| **Seeker (the camera track's reference brain)** | `wct_moves_robust_s2` | no model: looks for the other robot's colour in the picture (`benchmark/seeker.py`) | 0 of 8 (0 %) | 30.0 s | 1 of 8 (12 %) | 21.8 s | 0 | [`records/rgb_seeker_vs_rules`](records/rgb_seeker_vs_rules), played in the arena WCT Quad, version 3 |

## Cerebellums

The low-level controllers. A cerebellum is measured in two ways: alone, with the reference brain on both sides, and against another cerebellum, each robot under its own and one brain on both sides.

### Who beats whom: cerebellum against cerebellum

The fixed rules steer both robots and each runs under its own cerebellum, so only the bodies differ. Every pair meets from the board's 8 starts in 9 arenas of World Chase Tag, both ways, 144 chases a pair.

| | cerebellum | GRT | MOV | PGU | SNC | PLT | WAL | PHP | HOL | SVM | rating | as chaser | as evader |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|---|---|
| GRT | **GR00T decoupled** |  | 🟩 +1.4 | 🟩 +0.8 | 🟩 **+2.3** | 🟩 +0.4 | 🟩 **+3.2** | 🟩 **+3.5** | 🟩 **+6.3** | 🟩 **+14.9** | **+0.6 s**<br><sub>−0.4 to +1.7</sub> | −1.2 s | +1.8 s |
| MOV | **Moves-robust S2** | 🟥 −1.4 |  | 🟥 −0.2 | 🟩 +1.9 | 🟩 +1.1 | 🟩 +0.8 | 🟩 **+4.7** | 🟩 **+6.8** | 🟩 **+13.7** | 0 | 0 | 0 |
| PGU | **Platforms Get-up** | 🟥 −0.8 | 🟩 +0.2 |  | ⬜ 0.0 | 🟩 +0.5 | 🟩 +0.5 | 🟩 **+2.9** | 🟩 **+3.9** | 🟩 **+15.2** | **−0.5 s**<br><sub>−1.5 to +0.5</sub> | −1.0 s | +0.5 s |
| SNC | **SONIC** | 🟥 **−2.3** | 🟥 −1.9 | ⬜ 0.0 |  | 🟥 −0.8 | 🟥 −0.9 | 🟩 **+4.7** | 🟩 **+7.3** | 🟩 **+14.7** | **−0.7 s**<br><sub>−2.1 to +0.6</sub> | −1.1 s | +0.4 s |
| PLT | **Platforms** | 🟥 −0.4 | 🟥 −1.1 | 🟥 −0.5 | 🟩 +0.8 |  | 🟥 −1.0 | 🟩 **+2.5** | 🟩 **+4.1** | 🟩 **+15.3** | **−0.9 s**<br><sub>−2.1 to +0.4</sub> | −1.0 s | +0.1 s |
| WAL | **Walls-clean S4** | 🟥 **−3.2** | 🟥 −0.8 | 🟥 −0.5 | 🟩 +0.9 | 🟩 +1.0 |  | 🟩 **+3.1** | 🟩 **+2.5** | 🟩 **+15.7** | **−1.0 s**<br><sub>−2.0 to +0.1</sub> | −1.7 s | +0.7 s |
| PHP | **PHP student** | 🟥 **−3.5** | 🟥 **−4.7** | 🟥 **−2.9** | 🟥 **−4.7** | 🟥 **−2.5** | 🟥 **−3.1** |  | 🟩 **+2.6** | 🟩 **+11.5** | **−3.9 s**<br><sub>−5.3 to −2.5</sub> | −3.3 s | −0.6 s |
| HOL | **Holosoma FastSAC** | 🟥 **−6.3** | 🟥 **−6.8** | 🟥 **−3.9** | 🟥 **−7.3** | 🟥 **−4.1** | 🟥 **−2.5** | 🟥 **−2.6** |  | 🟩 **+11.2** | **−5.5 s**<br><sub>−6.5 to −4.5</sub> | −5.4 s | −0.1 s |
| SVM | **Super Visual Mimic** | 🟥 **−14.9** | 🟥 **−13.7** | 🟥 **−15.2** | 🟥 **−14.7** | 🟥 **−15.3** | 🟥 **−15.7** | 🟥 **−11.5** | 🟥 **−11.2** |  | **−15.5 s**<br><sub>−17.0 to −14.0</sub> | −7.9 s | −7.6 s |

Row against column: how many seconds longer the row stayed free than it let the other. 🟩 the row won, 🟥 it lost; **bold**: p ≤ 0.05. Rating: seconds stronger than Moves-robust S2, from all pairs at once ([Scoring](docs/SCORING.md#everyone-against-everyone)); under it the middle 95 % of what it would be if the 72 starts were drawn again, within each arena. Of such draws GR00T decoupled leads 86 %, Moves-robust S2 leads 12 %.

By arena, how many seconds longer each stays free than it lets the others, on average over the others:

| cerebellum | WCT Quad | WCT 8 m Quad | WCT Backyard, 2021 | WCT 2 arena, 2017 | WCT arena, 2016 | WCT 7 Quad, 2026 | Blacklist Flight Club, 2018 | WCT Meetup 13, 2016 | Chainstore, 2015 |
|---|---|---|---|---|---|---|---|---|---|
| **GR00T decoupled** | +3.4 s | +6.3 s | +0.7 s | +4.0 s | +1.0 s | **+7.2 s** | +3.9 s | **+4.9 s** | **+5.8 s** |
| **Moves-robust S2** | **+4.3 s** | +5.2 s | **+5.5 s** | +2.0 s | +0.8 s | +0.8 s | +3.9 s | **+4.9 s** | +3.3 s |
| **Platforms Get-up** | +2.7 s | +4.2 s | +3.5 s | +1.8 s | +0.3 s | +4.2 s | +4.5 s | +1.7 s | +2.5 s |
| **SONIC** | +3.9 s | **+6.5 s** | +1.4 s | **+5.3 s** | **+3.7 s** | −5.2 s | **+5.6 s** | +2.2 s | +0.0 s |
| **Platforms** | +4.1 s | +5.6 s | +0.8 s | +3.9 s | +2.1 s | +3.4 s | +0.2 s | +0.8 s | +1.1 s |
| **Walls-clean S4** | +3.9 s | +1.1 s | +3.0 s | +2.9 s | +1.2 s | +5.4 s | +3.9 s | −1.2 s | +0.9 s |
| **PHP student** | −4.3 s | −10.0 s | +2.7 s | +0.8 s | +3.4 s | −3.5 s | −4.0 s | +1.2 s | +5.3 s |
| **Holosoma FastSAC** | −0.1 s | −2.5 s | −4.0 s | −8.4 s | −3.4 s | +0.8 s | −2.9 s | −1.6 s | −3.1 s |
| **Super Visual Mimic** | −17.9 s | −16.5 s | −13.5 s | −12.4 s | −9.1 s | −13.1 s | −15.1 s | −12.9 s | −15.8 s |

Played 2026-12-28. Records: [`records/cerebellum_league.json`](records/cerebellum_league.json), one line a game, each of which can be played again; the games of the WCT Quad whole, state by state: [`records/cerebellum_league_quad12`](records/cerebellum_league_quad12) and [`records/cerebellums_fixed_rules_quad12`](records/cerebellums_fixed_rules_quad12).

### The cerebellums' cards

<p align="center"><img src="../media/cards_cerebellums.webp" width="880" alt="Platforms 54; GR00T decoupled 53; Walls-clean S4 51; SONIC 50; Moves-robust S2 50; Platforms Get-up 41; Holosoma FastSAC 40; PHP student 30; Super Visual Mimic 23"></p>

The brains' exam with the layers exchanged: the fixed rules steer both robots, and every cerebellum meets Moves-robust S2, 8 chases in each role in the arena WCT Quad, so Moves-robust S2 has 50 by construction. Inside the line: the share of its 128 games in that arena in which it never stepped over the boundary. Moves-robust S2 and Walls-clean S4 were trained for this benchmark; the others run as their makers released them and were not trained for tag. [What each score means](docs/SCORING.md#the-card).

| cerebellum | overall | chase | run | on its feet | inside the line | human scale |
|---|---|---|---|---|---|---|
| **Platforms** | **54** | 24 | 85 | 100 | 5 | 9 |
| **GR00T decoupled** | **53** | 13 | 94 | 100 | 20 | 12 |
| **Walls-clean S4** | **51** | 17 | 85 | 100 | 11 | 8 |
| **SONIC** | **50** | 27 | 74 | 100 | 6 | 10 |
| **Moves-robust S2** | **50** | 28 | 72 | 100 | 12 | 10 |
| **Platforms Get-up** | **41** | 6 | 76 | 100 | 7 | 9 |
| **Holosoma FastSAC** | **40** | 6 | 73 | 100 | 30 | 8 |
| **PHP student** | **30** | 0 | 60 | 100 | 33 | 7 |
| **Super Visual Mimic** | **23** | 0 | 46 | 19 | 2 | 0 |

### Each cerebellum under the reference brain

The fixed rules on both sides, both robots under the same cerebellum, the chaser at the arena's start, 30 s, 64 games without the boundary walls and 64 with them. Tags and falls of 64: a cerebellum that falls decides games that the brains should decide. Crossings proven: the platform crossings its driver made from anywhere at least 9 times in 10, with at most 1 fall in 20. First in the arena **WCT Quad** (`--arena quad12`):

| cerebellum (low-level controller) | name after `@` | what | no walls: tags / falls | with walls: tags / falls | crossings proven | weights |
|---|---|---|---|---|---|---|
| **`wct_moves_robust_s2`** | `moves-robust-s2` | Super Visual Mimic's network retrained for this arena, with turns on the spot ([model card](../policy/MODEL_CARD.md)) | 32 / 3 of 64 | 39 / 1 of 64 | 3 of 26 | [`policy/`](../policy) |
| **`wct_walls_clean_s4`** | `walls-clean-s4` | the same network trained on clips with walls beside the way, without randomized motor gains and pushes ([model card](../policies/wct_walls_clean_s4/MODEL_CARD.md)) | 41 / 0 of 64 | 32 / 0 of 64 | 0 of 23 | [`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4) |
| **Super Visual Mimic, released policy** | `released` | as its authors released it; it does not turn on the spot | 16 / 5 of 64 | 7 / 56 of 64 | 0 of 22 | fetched by `humanoid/fetch_svm.py` |
| **GR00T decoupled** | `groot-decoupled` | the decoupled whole-body control of GR00T N1.5 and N1.6 for legs and waist, blind, with the arms held still ([model card](../policies/groot_decoupled/MODEL_CARD.md)) | 8 / 0 of 64 | 8 / 0 of 64 | 0 of 10 | [`policies/groot_decoupled/`](../policies/groot_decoupled) |
| **Holosoma FastSAC** | `holosoma-fastsac` | Amazon FAR's walking policy for the G1, told a speed and a turning rate, blind ([model card](../policies/holosoma_fastsac/MODEL_CARD.md)) | 7 / 0 of 64 | 8 / 0 of 64 | 0 of 1 | [`policies/holosoma_fastsac/`](../policies/holosoma_fastsac) |
| **PHP student** | `php-student` | the depth student of Perceptive Humanoid Parkour, as its authors released it: steps, climbs and runs; it does not turn on the spot ([model card](../policies/php_student/MODEL_CARD.md)) | 9 / 5 of 64 | 11 / 13 of 64 | 0 of 22 | [`policies/php_student/`](../policies/php_student) |
| **SONIC** | `sonic` | NVIDIA's motion tracker with its planner: the planner draws a motion from a speed and a direction, the tracker follows it; blind ([model card](../policies/sonic/MODEL_CARD.md)) | 39 / 0 of 64 | 38 / 0 of 64 | 0 of 15 | fetched by [`humanoid/fetch_sonic.py`](humanoid/fetch_sonic.py); settings in [`policies/sonic/`](../policies/sonic) |
| **`wct_platforms`** | `platforms` | the same network trained further on run-ups that start off the ideal line and on low, thin decks: crosses platforms more often ([model card](../policies/wct_platforms/MODEL_CARD.md)) | 28 / 0 of 64 | 32 / 0 of 64 | 9 of 25 | [`policies/wct_platforms/`](../policies/wct_platforms) |
| **`wct_platforms_getup`** | `platforms-getup` | the network of `wct_platforms` trained further to get up after a fall ([model card](../policies/wct_platforms_getup/MODEL_CARD.md)) | 23 / 0 of 64 | 27 / 0 of 64 | 12 of 27 | [`policies/wct_platforms_getup/`](../policies/wct_platforms_getup) |

The same in the arena **WCT 8 m Quad** (`--arena quad8`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 55 / 2 of 64 | 50 / 6 of 64 | 0 of 15 |
| **`wct_walls_clean_s4`** | 48 / 0 of 64 | 47 / 1 of 64 | 0 of 16 |
| **Super Visual Mimic, released policy** | 24 / 11 of 64 | 0 / 64 of 64 | 0 of 15 |
| **GR00T decoupled** | 57 / 0 of 64 | 57 / 0 of 64 | 0 of 11 |
| **Holosoma FastSAC** | 44 / 0 of 64 | 42 / 0 of 64 | 0 of 7 |
| **PHP student** | 55 / 5 of 64 | 6 / 26 of 64 | 0 of 13 |
| **SONIC** | 60 / 0 of 64 | 61 / 0 of 64 | 0 of 12 |
| **`wct_platforms`** | 51 / 0 of 64 | 57 / 5 of 64 | 2 of 16 |
| **`wct_platforms_getup`** | 54 / 0 of 64 | 48 / 4 of 64 | 3 of 17 |

The same in the arena **WCT 7 Quad, 2026** (`--arena wct2026`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 51 / 5 of 64 | 32 / 26 of 64 | 0 of 9 |
| **`wct_walls_clean_s4`** | 50 / 3 of 64 | 55 / 3 of 64 | 0 of 7 |
| **Super Visual Mimic, released policy** | 40 / 18 of 64 | 4 / 45 of 64 | 0 of 6 |
| **GR00T decoupled** | 64 / 0 of 64 | 64 / 0 of 64 | 0 of 1 |
| **Holosoma FastSAC** | 63 / 0 of 64 | 63 / 0 of 64 | – |
| **PHP student** | 45 / 7 of 64 | 21 / 36 of 64 | 0 of 7 |
| **SONIC** | 2 / 62 of 64 | 2 / 62 of 64 | 0 of 5 |
| **`wct_platforms`** | 44 / 7 of 64 | 30 / 25 of 64 | 4 of 16 |
| **`wct_platforms_getup`** | 46 / 7 of 64 | 46 / 13 of 64 | 3 of 17 |

The same in the arena **WCT Backyard, 2021** (`--arena wct2021`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 30 / 6 of 64 | 41 / 4 of 64 | 1 of 8 |
| **`wct_walls_clean_s4`** | 48 / 0 of 64 | 48 / 0 of 64 | 0 of 12 |
| **Super Visual Mimic, released policy** | 29 / 4 of 64 | 4 / 60 of 64 | 0 of 9 |
| **GR00T decoupled** | 49 / 0 of 64 | 48 / 0 of 64 | 0 of 2 |
| **Holosoma FastSAC** | 8 / 0 of 64 | 8 / 0 of 64 | – |
| **PHP student** | 33 / 0 of 64 | 33 / 2 of 64 | 0 of 8 |
| **SONIC** | 54 / 0 of 64 | 54 / 0 of 64 | 0 of 4 |
| **`wct_platforms`** | 31 / 0 of 64 | 37 / 3 of 64 | 4 of 14 |
| **`wct_platforms_getup`** | 43 / 0 of 64 | 40 / 0 of 64 | 6 of 14 |

The same in the arena **Blacklist Flight Club, 2018** (`--arena flight2018`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 5 / 0 of 64 | 3 / 13 of 64 | – |
| **`wct_walls_clean_s4`** | 4 / 0 of 64 | 3 / 0 of 64 | 0 of 1 |
| **Super Visual Mimic, released policy** | 11 / 0 of 64 | 13 / 49 of 64 | – |
| **GR00T decoupled** | 0 / 0 of 64 | 0 / 0 of 64 | – |
| **Holosoma FastSAC** | 0 / 0 of 64 | 0 / 0 of 64 | – |
| **PHP student** | 5 / 0 of 64 | 18 / 5 of 64 | – |
| **SONIC** | 2 / 0 of 64 | 2 / 0 of 64 | 0 of 1 |
| **`wct_platforms`** | 4 / 0 of 64 | 9 / 11 of 64 | – |
| **`wct_platforms_getup`** | 6 / 0 of 64 | 7 / 6 of 64 | – |

The same in the arena **WCT 2 arena, 2017** (`--arena wct2017`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 32 / 1 of 64 | 35 / 3 of 64 | 3 of 14 |
| **`wct_walls_clean_s4`** | 41 / 2 of 64 | 34 / 0 of 64 | 2 of 18 |
| **Super Visual Mimic, released policy** | 28 / 7 of 64 | 19 / 42 of 64 | 0 of 10 |
| **GR00T decoupled** | 58 / 0 of 64 | 59 / 0 of 64 | 0 of 5 |
| **Holosoma FastSAC** | 12 / 0 of 64 | 12 / 0 of 64 | – |
| **PHP student** | 46 / 1 of 64 | 40 / 0 of 64 | 0 of 13 |
| **SONIC** | 45 / 0 of 64 | 53 / 0 of 64 | 0 of 8 |
| **`wct_platforms`** | 42 / 0 of 64 | 50 / 1 of 64 | 5 of 18 |
| **`wct_platforms_getup`** | 35 / 0 of 64 | 32 / 0 of 64 | 6 of 20 |

The same in the arena **WCT arena, 2016** (`--arena wct2016`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 31 / 3 of 64 | 20 / 5 of 64 | 5 of 16 |
| **`wct_walls_clean_s4`** | 21 / 1 of 64 | 20 / 3 of 64 | 1 of 16 |
| **Super Visual Mimic, released policy** | 25 / 4 of 64 | 7 / 40 of 64 | 0 of 13 |
| **GR00T decoupled** | 22 / 0 of 64 | 23 / 0 of 64 | 0 of 3 |
| **Holosoma FastSAC** | 18 / 0 of 64 | 18 / 0 of 64 | – |
| **PHP student** | 24 / 1 of 64 | 29 / 3 of 64 | 0 of 11 |
| **SONIC** | 30 / 0 of 64 | 32 / 0 of 64 | 0 of 5 |
| **`wct_platforms`** | 13 / 0 of 64 | 29 / 3 of 64 | 13 of 17 |
| **`wct_platforms_getup`** | 30 / 1 of 64 | 26 / 2 of 64 | 10 of 17 |

The same in the arena **WCT Meetup 13, 2016** (`--arena meetup13`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 43 / 2 of 64 | 47 / 1 of 64 | 0 of 6 |
| **`wct_walls_clean_s4`** | 37 / 4 of 64 | 37 / 3 of 64 | 0 of 5 |
| **Super Visual Mimic, released policy** | 26 / 34 of 64 | 17 / 45 of 64 | 0 of 5 |
| **GR00T decoupled** | 39 / 1 of 64 | 44 / 1 of 64 | 0 of 4 |
| **Holosoma FastSAC** | 26 / 0 of 64 | 29 / 0 of 64 | 0 of 1 |
| **PHP student** | 38 / 2 of 64 | 38 / 0 of 64 | 0 of 4 |
| **SONIC** | 32 / 16 of 64 | 34 / 15 of 64 | 0 of 4 |
| **`wct_platforms`** | 46 / 2 of 64 | 56 / 2 of 64 | 0 of 6 |
| **`wct_platforms_getup`** | 52 / 0 of 64 | 52 / 0 of 64 | 0 of 6 |

The same in the arena **Chainstore, 2015** (`--arena wct2015`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 49 / 3 of 64 | 49 / 4 of 64 | 0 of 2 |
| **`wct_walls_clean_s4`** | 55 / 0 of 64 | 55 / 0 of 64 | 0 of 4 |
| **Super Visual Mimic, released policy** | 20 / 41 of 64 | 16 / 45 of 64 | 0 of 2 |
| **GR00T decoupled** | 40 / 0 of 64 | 40 / 0 of 64 | 0 of 1 |
| **Holosoma FastSAC** | 43 / 0 of 64 | 43 / 0 of 64 | 0 of 1 |
| **PHP student** | 39 / 4 of 64 | 33 / 7 of 64 | 0 of 1 |
| **SONIC** | 54 / 0 of 64 | 53 / 0 of 64 | 0 of 3 |
| **`wct_platforms`** | 50 / 2 of 64 | 47 / 4 of 64 | 0 of 3 |
| **`wct_platforms_getup`** | 51 / 2 of 64 | 51 / 4 of 64 | 0 of 2 |

The same in the arena **Kabaddi court** (`--arena kabaddi`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 30 / 2 of 64 | 28 / 8 of 64 | – |
| **`wct_walls_clean_s4`** | 31 / 0 of 64 | 21 / 1 of 64 | – |
| **Super Visual Mimic, released policy** | 27 / 0 of 64 | 17 / 46 of 64 | – |
| **GR00T decoupled** | – | – | – |
| **Holosoma FastSAC** | – | – | – |
| **PHP student** | – | – | – |
| **SONIC** | – | – | – |
| **`wct_platforms`** | – | – | – |
| **`wct_platforms_getup`** | – | – | – |

The same in the arena **Kho-kho field** (`--arena khokho`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 17 / 2 of 64 | 17 / 7 of 64 | – |
| **`wct_walls_clean_s4`** | 18 / 4 of 64 | 8 / 3 of 64 | – |
| **Super Visual Mimic, released policy** | 16 / 1 of 64 | 13 / 36 of 64 | – |
| **GR00T decoupled** | – | – | – |
| **Holosoma FastSAC** | – | – | – |
| **PHP student** | – | – | – |
| **SONIC** | – | – | – |
| **`wct_platforms`** | – | – | – |
| **`wct_platforms_getup`** | – | – | – |

The same in the arena **Parkour park** (`--arena parkour`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 20 / 6 of 64 | 15 / 3 of 64 | – |
| **`wct_walls_clean_s4`** | 15 / 3 of 64 | 10 / 2 of 64 | – |
| **Super Visual Mimic, released policy** | 16 / 16 of 64 | 14 / 47 of 64 | – |
| **GR00T decoupled** | – | – | – |
| **Holosoma FastSAC** | – | – | – |
| **PHP student** | – | – | – |
| **SONIC** | – | – | – |
| **`wct_platforms`** | – | – | – |
| **`wct_platforms_getup`** | – | – | – |

The same in the arena **RoboMaster 2022 Battlefield** (`--arena rmua2022`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 54 / 5 of 64 | 54 / 5 of 64 | – |
| **`wct_walls_clean_s4`** | 62 / 0 of 64 | 62 / 0 of 64 | – |
| **Super Visual Mimic, released policy** | 22 / 41 of 64 | 22 / 41 of 64 | – |
| **GR00T decoupled** | – | – | – |
| **Holosoma FastSAC** | – | – | – |
| **PHP student** | – | – | – |
| **SONIC** | – | – | – |
| **`wct_platforms`** | – | – | – |
| **`wct_platforms_getup`** | – | – | – |

The same in the arena **WCT Quad, version 3** (`--arena quad`):

| cerebellum (low-level controller) | no walls: tags / falls | with walls: tags / falls | crossings proven |
|---|---|---|---|
| **`wct_moves_robust_s2`** | 26 / 0 of 64 | 31 / 1 of 64 | 3 of 23 |
| **`wct_walls_clean_s4`** | 35 / 1 of 64 | 38 / 0 of 64 | 2 of 22 |
| **Super Visual Mimic, released policy** | 19 / 11 of 64 | 7 / 50 of 64 | 0 of 21 |
| **GR00T decoupled** | – | – | – |
| **Holosoma FastSAC** | – | – | – |
| **PHP student** | – | – | – |
| **SONIC** | – | – | – |
| **`wct_platforms`** | – | – | – |
| **`wct_platforms_getup`** | – | – | – |

### Cerebellum match 6: cerebellum against cerebellum, arena WCT Quad

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_quad12`](records/cerebellums_fixed_rules_quad12).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+10.2 s** | 12 of 16 (75 %) | 17.6 s | 11 of 16 (69 %) | 27.8 s | +7 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+7.7 s** | 11 of 16 (69 %) | 19.8 s | 12 of 16 (75 %) | 27.5 s | +7 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-17.9 s** | 0 of 16 (0 %) | 30.0 s | 2 of 16 (12 %) | 12.1 s | -14 | 27 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 8 : 2 | 240 s : 112 s | `wct_moves_robust_s2` | +16.1 s | 0.03 |
| `wct_moves_robust_s2` against `wct_walls_clean_s4` | 4 : 3 | 200 s : 205 s | `wct_moves_robust_s2` | -0.6 s | 0.75 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 8 : 0 | 240 s : 82 s | `wct_walls_clean_s4` | +19.8 s | 0.01 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 4 | 4 | 0 | 0 | 25.0 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 2 | 0 | 0 | 6 | 10.2 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 5 | 3 | 0 | 0 | 25.6 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 1 | 1 | 1 | 5 | 13.9 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 0 | 8 | 0 | 30.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 0 | 8 | 0 | 30.0 s |

### Cerebellum match 14: cerebellum against cerebellum, arena WCT Quad

Round robin of `wct_platforms` and the two cerebellums trained before it, under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-26; 48 games. Each robot runs under its own cerebellum. Records: [`records/platforms_vs_cerebellums`](records/platforms_vs_cerebellums).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+3.0 s** | 8 of 16 (50 %) | 23.2 s | 8 of 16 (50 %) | 26.2 s | +0 | 0 |
| 2 | **`wct_platforms`** | Fixed rules (the reference brain) | **-1.4 s** | 8 of 16 (50 %) | 24.8 s | 8 of 16 (50 %) | 23.4 s | +0 | 0 |
| 3 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **-1.6 s** | 9 of 16 (56 %) | 25.5 s | 7 of 16 (44 %) | 23.9 s | +0 | 1 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_platforms` against `wct_moves_robust_s2` | 4 : 3 | 204 s : 182 s | `wct_platforms` | +2.7 s | 0.50 |
| `wct_moves_robust_s2` against `wct_walls_clean_s4` | 4 : 3 | 200 s : 205 s | `wct_moves_robust_s2` | -0.6 s | 0.75 |
| `wct_walls_clean_s4` against `wct_platforms` | 5 : 4 | 215 s : 171 s | `wct_walls_clean_s4` | +5.4 s | 0.25 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_platforms` | 8 | 4 | 4 | 0 | 0 | 21.4 s |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 4 | 4 | 0 | 0 | 25.0 s |
| `wct_platforms` | `wct_walls_clean_s4` | 8 | 3 | 5 | 0 | 0 | 26.8 s |
| `wct_platforms` | `wct_moves_robust_s2` | 8 | 4 | 3 | 0 | 1 | 22.8 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 5 | 3 | 0 | 0 | 25.6 s |
| `wct_moves_robust_s2` | `wct_platforms` | 8 | 4 | 4 | 0 | 0 | 25.5 s |

### Cerebellum match 16: cerebellum against cerebellum, arena WCT Quad

Round robin of `wct_platforms_getup` and the first two cerebellums trained here, under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-27; 48 games. Each robot runs under its own cerebellum. Records: [`records/platforms_getup_vs_cerebellums`](records/platforms_getup_vs_cerebellums).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+2.5 s** | 11 of 16 (69 %) | 24.1 s | 11 of 16 (69 %) | 26.6 s | +6 | 0 |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+0.6 s** | 6 of 16 (38 %) | 25.9 s | 8 of 16 (50 %) | 26.5 s | -2 | 0 |
| 3 | **`wct_platforms_getup`** | Fixed rules (the reference brain) | **-3.1 s** | 4 of 16 (25 %) | 27.9 s | 8 of 16 (50 %) | 24.8 s | -4 | 0 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against `wct_platforms_getup` | 7 : 2 | 226 s : 182 s | `wct_moves_robust_s2` | +5.6 s | 0.16 |
| `wct_moves_robust_s2` against `wct_walls_clean_s4` | 4 : 3 | 200 s : 205 s | `wct_moves_robust_s2` | -0.6 s | 0.75 |
| `wct_platforms_getup` against `wct_walls_clean_s4` | 6 : 5 | 215 s : 220 s | `wct_platforms_getup` | -0.6 s | 0.88 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 5 | 3 | 0 | 0 | 25.6 s |
| `wct_moves_robust_s2` | `wct_platforms_getup` | 8 | 6 | 2 | 0 | 0 | 22.7 s |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 4 | 4 | 0 | 0 | 25.0 s |
| `wct_walls_clean_s4` | `wct_platforms_getup` | 8 | 2 | 6 | 0 | 0 | 26.9 s |
| `wct_platforms_getup` | `wct_moves_robust_s2` | 8 | 1 | 7 | 0 | 0 | 28.3 s |
| `wct_platforms_getup` | `wct_walls_clean_s4` | 8 | 3 | 5 | 0 | 0 | 27.5 s |

### Cerebellum match 17: cerebellum against cerebellum, arena WCT Quad

`wct_platforms_getup` against `wct_platforms`, the policy it was trained from, under the fixed rules, both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-27; 16 games. Each robot runs under its own cerebellum. Records: [`records/platforms_getup_vs_platforms`](records/platforms_getup_vs_platforms).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_platforms`** | Fixed rules (the reference brain) | **+1.0 s** | 4 of 8 (50 %) | 25.2 s | 5 of 8 (62 %) | 26.2 s | +1 | 0 |
| 2 | **`wct_platforms_getup`** | Fixed rules (the reference brain) | **-1.0 s** | 3 of 8 (38 %) | 26.2 s | 4 of 8 (50 %) | 25.2 s | -1 | 0 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_platforms` against `wct_platforms_getup` | 5 : 4 | 209 s : 202 s | `wct_platforms` | +1.0 s | 0.62 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_platforms` | `wct_platforms_getup` | 8 | 4 | 4 | 0 | 0 | 25.2 s |
| `wct_platforms_getup` | `wct_platforms` | 8 | 3 | 5 | 0 | 0 | 26.2 s |

### Cerebellum match 5: cerebellum against cerebellum, arena WCT 8 m Quad

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_quad8`](records/cerebellums_fixed_rules_quad8).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+9.6 s** | 14 of 16 (88 %) | 14.7 s | 9 of 16 (56 %) | 24.4 s | +7 | 2 |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+9.3 s** | 15 of 16 (94 %) | 14.9 s | 9 of 16 (56 %) | 24.2 s | +8 | 0 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-19.0 s** | 0 of 16 (0 %) | 30.0 s | 1 of 16 (6 %) | 11.0 s | -15 | 24 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 8 : 1 | 240 s : 89 s | `wct_moves_robust_s2` | +18.9 s | 0.02 |
| `wct_moves_robust_s2` against `wct_walls_clean_s4` | 1 : 1 | 150 s : 147 s | `wct_moves_robust_s2` | +0.4 s | 0.88 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 8 : 0 | 240 s : 87 s | `wct_walls_clean_s4` | +19.1 s | 0.01 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 7 | 0 | 1 | 0 | 18.4 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 0 | 1 | 3 | 11.1 s |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 7 | 1 | 0 | 0 | 18.8 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 0 | 0 | 5 | 10.9 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 0 | 8 | 0 | 30.0 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 0 | 8 | 0 | 30.0 s |

### Cerebellum match 11: cerebellum against cerebellum, arena WCT 7 Quad, 2026

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-26; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_wct2026`](records/cerebellums_fixed_rules_wct2026).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+8.3 s** | 14 of 16 (88 %) | 15.3 s | 9 of 16 (56 %) | 23.5 s | +7 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+5.0 s** | 12 of 16 (75 %) | 17.0 s | 8 of 16 (50 %) | 21.9 s | +4 | 5 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-13.2 s** | 1 of 16 (6 %) | 28.6 s | 4 of 16 (25 %) | 15.3 s | -11 | 22 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 7 : 3 | 217 s : 135 s | `wct_moves_robust_s2` | +10.2 s | 0.12 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 1 : 1 | 136 s : 134 s | `wct_walls_clean_s4` | +0.3 s | 0.93 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 8 : 1 | 240 s : 110 s | `wct_walls_clean_s4` | +16.2 s | 0.02 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 1 | 0 | 2 | 16.7 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 2 | 1 | 0 | 5 | 13.8 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 7 | 0 | 1 | 0 | 17.0 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 0 | 2 | 1 | 5 | 16.9 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 2 | 6 | 0 | 30.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 1 | 6 | 1 | 27.1 s |

### Cerebellum match 9: cerebellum against cerebellum, arena WCT Backyard, 2021

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_wct2021`](records/cerebellums_fixed_rules_wct2021).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+8.2 s** | 13 of 16 (81 %) | 17.1 s | 9 of 16 (56 %) | 25.2 s | +6 | 1 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+8.0 s** | 13 of 16 (81 %) | 17.9 s | 11 of 16 (69 %) | 25.9 s | +8 | 0 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-16.2 s** | 1 of 16 (6 %) | 29.9 s | 1 of 16 (6 %) | 13.8 s | -14 | 22 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 8 : 1 | 240 s : 122 s | `wct_moves_robust_s2` | +14.8 s | 0.02 |
| `wct_moves_robust_s2` against `wct_walls_clean_s4` | 3 : 2 | 174 s : 165 s | `wct_moves_robust_s2` | +1.2 s | 0.62 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 7 : 0 | 239 s : 98 s | `wct_walls_clean_s4` | +17.6 s | 0.01 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 | 21.8 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 4 | 0 | 0 | 4 | 12.3 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 6 | 2 | 0 | 0 | 20.6 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 1 | 0 | 3 | 15.2 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 0 | 7 | 1 | 29.9 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 0 | 8 | 0 | 30.0 s |

### Cerebellum match 15: cerebellum against cerebellum, arena Blacklist Flight Club, 2018

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-27; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_flight2018`](records/cerebellums_fixed_rules_flight2018).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+9.6 s** | 10 of 16 (62 %) | 19.6 s | 15 of 16 (94 %) | 29.2 s | +9 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+8.4 s** | 9 of 16 (56 %) | 20.2 s | 14 of 16 (88 %) | 28.5 s | +7 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-18.0 s** | 0 of 16 (0 %) | 30.0 s | 0 of 16 (0 %) | 12.0 s | -16 | 20 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 8 : 0 | 240 s : 95 s | `wct_moves_robust_s2` | +18.1 s | 0.01 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 7 : 6 | 228 s : 217 s | `wct_walls_clean_s4` | +1.4 s | 1.00 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 8 : 0 | 240 s : 98 s | `wct_walls_clean_s4` | +17.8 s | 0.01 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 1 | 6 | 0 | 1 | 27.1 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 5 | 0 | 0 | 3 | 12.2 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 1 | 7 | 0 | 0 | 28.5 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 5 | 0 | 0 | 3 | 11.9 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 1 | 7 | 0 | 30.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 1 | 7 | 0 | 30.0 s |

### Cerebellum match 7: cerebellum against cerebellum, arena WCT 2 arena, 2017

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_wct2017`](records/cerebellums_fixed_rules_wct2017).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+7.1 s** | 12 of 16 (75 %) | 18.0 s | 11 of 16 (69 %) | 25.1 s | +7 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+4.7 s** | 10 of 16 (62 %) | 18.2 s | 7 of 16 (44 %) | 22.9 s | +1 | 2 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-11.9 s** | 6 of 16 (38 %) | 26.2 s | 2 of 16 (12 %) | 14.3 s | -8 | 14 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 4 : 1 | 198 s : 110 s | `wct_moves_robust_s2` | +11.0 s | 0.02 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 5 : 3 | 181 s : 169 s | `wct_walls_clean_s4` | +1.5 s | 0.62 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 6 : 1 | 221 s : 119 s | `wct_walls_clean_s4` | +12.8 s | 0.03 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 4 | 3 | 0 | 1 | 21.1 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 1 | 0 | 4 | 14.9 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 3 | 4 | 1 | 0 | 22.7 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 3 | 1 | 0 | 4 | 13.8 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 2 | 3 | 3 | 0 | 27.6 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 4 | 1 | 3 | 0 | 24.7 s |

### Cerebellum match 8: cerebellum against cerebellum, arena WCT arena, 2016

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_wct2016`](records/cerebellums_fixed_rules_wct2016).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+5.4 s** | 10 of 16 (62 %) | 21.5 s | 12 of 16 (75 %) | 26.9 s | +6 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+4.5 s** | 11 of 16 (69 %) | 20.4 s | 9 of 16 (56 %) | 24.9 s | +4 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-9.9 s** | 2 of 16 (12 %) | 28.4 s | 4 of 16 (25 %) | 18.5 s | -10 | 11 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 6 : 1 | 215 s : 136 s | `wct_moves_robust_s2` | +9.8 s | 0.02 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 4 : 3 | 191 s : 184 s | `wct_walls_clean_s4` | +0.8 s | 0.88 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 8 : 3 | 240 s : 160 s | `wct_walls_clean_s4` | +10.0 s | 0.06 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 | 23.1 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 3 | 0 | 2 | 20.0 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 4 | 4 | 0 | 0 | 23.8 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 1 | 0 | 3 | 17.1 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 5 | 3 | 0 | 30.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 1 | 3 | 3 | 1 | 26.8 s |

### Cerebellum match 12: cerebellum against cerebellum, arena WCT Meetup 13, 2016

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-26; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_meetup13`](records/cerebellums_fixed_rules_meetup13).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+8.0 s** | 13 of 16 (81 %) | 16.1 s | 10 of 16 (62 %) | 24.1 s | +7 | 1 |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+4.2 s** | 10 of 16 (62 %) | 19.7 s | 9 of 16 (56 %) | 24.0 s | +3 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-12.3 s** | 3 of 16 (19 %) | 27.1 s | 3 of 16 (19 %) | 14.9 s | -10 | 19 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 6 : 1 | 195 s : 113 s | `wct_moves_robust_s2` | +10.4 s | 0.06 |
| `wct_moves_robust_s2` against `wct_walls_clean_s4` | 4 : 2 | 190 s : 144 s | `wct_moves_robust_s2` | +5.7 s | 0.33 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 7 : 2 | 239 s : 125 s | `wct_walls_clean_s4` | +14.2 s | 0.03 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 6 | 1 | 1 | 0 | 18.1 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 1 | 0 | 3 | 14.1 s |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 4 | 3 | 1 | 0 | 23.8 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 2 | 0 | 3 | 15.6 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 2 | 0 | 6 | 0 | 24.4 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 1 | 0 | 7 | 0 | 29.8 s |

### Cerebellum match 13: cerebellum against cerebellum, arena Chainstore, 2015

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-26; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_wct2015`](records/cerebellums_fixed_rules_wct2015).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+9.1 s** | 15 of 16 (94 %) | 12.5 s | 9 of 16 (56 %) | 21.6 s | +8 | 0 |
| 2 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+4.7 s** | 14 of 16 (88 %) | 15.3 s | 7 of 16 (44 %) | 20.0 s | +5 | 0 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-13.8 s** | 2 of 16 (12 %) | 28.1 s | 1 of 16 (6 %) | 14.3 s | -13 | 17 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 7 : 1 | 221 s : 109 s | `wct_moves_robust_s2` | +14.0 s | 0.03 |
| `wct_moves_robust_s2` against `wct_walls_clean_s4` | 2 : 0 | 125 s : 91 s | `wct_moves_robust_s2` | +4.2 s | 0.41 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 7 : 0 | 229 s : 120 s | `wct_walls_clean_s4` | +13.6 s | 0.02 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 8 | 0 | 0 | 0 | 11.3 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 5 | 1 | 0 | 2 | 13.6 s |
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 6 | 2 | 0 | 0 | 15.6 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 6 | 0 | 0 | 2 | 15.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 1 | 1 | 6 | 0 | 27.6 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 1 | 0 | 7 | 0 | 28.6 s |

### Cerebellum match 2: cerebellum against cerebellum, arena Kabaddi court

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_kabaddi`](records/cerebellums_fixed_rules_kabaddi).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+7.8 s** | 12 of 16 (75 %) | 14.3 s | 10 of 16 (62 %) | 22.1 s | +6 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+2.0 s** | 10 of 16 (62 %) | 16.2 s | 6 of 16 (38 %) | 18.1 s | +0 | 3 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-9.7 s** | 7 of 16 (44 %) | 21.8 s | 3 of 16 (19 %) | 12.1 s | -6 | 15 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 3 : 2 | 150 s : 105 s | `wct_moves_robust_s2` | +5.6 s | 0.27 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 4 : 3 | 154 s : 140 s | `wct_walls_clean_s4` | +1.7 s | 0.84 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 6 : 1 | 199 s : 89 s | `wct_walls_clean_s4` | +13.9 s | 0.02 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 | 17.5 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 2 | 1 | 0 | 5 | 11.1 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 4 | 2 | 2 | 0 | 19.2 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 3 | 1 | 1 | 3 | 13.1 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 2 | 1 | 5 | 0 | 24.9 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 5 | 1 | 2 | 0 | 18.7 s |

### Cerebellum match 3: cerebellum against cerebellum, arena Kho-kho field

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_khokho`](records/cerebellums_fixed_rules_khokho).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+6.1 s** | 8 of 16 (50 %) | 23.2 s | 15 of 16 (94 %) | 29.3 s | +7 | 1 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+5.0 s** | 7 of 16 (44 %) | 22.3 s | 12 of 16 (75 %) | 27.3 s | +3 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-11.1 s** | 3 of 16 (19 %) | 27.6 s | 3 of 16 (19 %) | 16.4 s | -10 | 12 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 6 : 1 | 212 s : 117 s | `wct_moves_robust_s2` | +11.9 s | 0.03 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 8 : 6 | 240 s : 225 s | `wct_walls_clean_s4` | +1.9 s | 0.50 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 7 : 2 | 229 s : 146 s | `wct_walls_clean_s4` | +10.3 s | 0.03 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 1 | 5 | 1 | 1 | 28.1 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 1 | 2 | 0 | 5 | 18.3 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 0 | 8 | 0 | 0 | 30.0 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 1 | 0 | 3 | 14.6 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 1 | 5 | 2 | 0 | 28.6 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 2 | 4 | 2 | 0 | 26.5 s |

### Cerebellum match 4: cerebellum against cerebellum, arena Parkour park

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_parkour`](records/cerebellums_fixed_rules_parkour).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+7.5 s** | 9 of 16 (56 %) | 22.5 s | 16 of 16 (100 %) | 30.0 s | +9 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+7.0 s** | 7 of 16 (44 %) | 22.4 s | 15 of 16 (94 %) | 29.4 s | +6 | 1 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-14.5 s** | 0 of 16 (0 %) | 30.0 s | 1 of 16 (6 %) | 15.5 s | -15 | 16 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 8 : 1 | 240 s : 118 s | `wct_moves_robust_s2` | +15.2 s | 0.02 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 8 : 7 | 240 s : 231 s | `wct_walls_clean_s4` | +1.1 s | 1.00 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 8 : 0 | 240 s : 129 s | `wct_walls_clean_s4` | +13.8 s | 0.01 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 1 | 7 | 0 | 0 | 28.9 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 5 | 0 | 0 | 3 | 16.2 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 0 | 7 | 1 | 0 | 30.0 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 5 | 1 | 0 | 2 | 14.8 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 3 | 5 | 0 | 30.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 0 | 2 | 6 | 0 | 30.0 s |

### Cerebellum match 10: cerebellum against cerebellum, arena RoboMaster 2022 Battlefield

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-23; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules_rmua2022`](records/cerebellums_fixed_rules_rmua2022).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+4.1 s** | 15 of 16 (94 %) | 12.3 s | 4 of 16 (25 %) | 16.4 s | +3 | 1 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+3.5 s** | 14 of 16 (88 %) | 14.6 s | 6 of 16 (38 %) | 18.1 s | +4 | 2 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-7.6 s** | 6 of 16 (38 %) | 23.0 s | 3 of 16 (19 %) | 15.3 s | -7 | 14 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 6 : 2 | 199 s : 139 s | `wct_moves_robust_s2` | +7.6 s | 0.17 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 0 : 0 | 95 s : 90 s | `wct_walls_clean_s4` | +0.6 s | 0.88 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 4 : 1 | 168 s : 106 s | `wct_walls_clean_s4` | +7.7 s | 0.16 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 8 | 0 | 0 | 0 | 11.3 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 3 | 0 | 1 | 4 | 13.3 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 8 | 0 | 0 | 0 | 11.9 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 4 | 0 | 2 | 2 | 17.3 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 4 | 1 | 3 | 0 | 21.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 2 | 1 | 5 | 0 | 24.9 s |

### Cerebellum match 1: cerebellum against cerebellum, arena WCT Quad, version 3

Round robin of the three cerebellums under the fixed rules, every pair both ways on seeds 0 to 7, arena with walls, 30 s; played 2026-12-22; 48 games. Each robot runs under its own cerebellum. Records: [`records/cerebellums_fixed_rules`](records/cerebellums_fixed_rules).

| rank | cerebellum (low-level controller) | brain on both sides | margin | caught, as chaser | average chase time | escaped, as evader | average time free | evasion difference | own falls |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **`wct_walls_clean_s4`** | Fixed rules (the reference brain) | **+4.4 s** | 13 of 16 (81 %) | 23.5 s | 12 of 16 (75 %) | 27.9 s | +9 | 0 |
| 2 | **`wct_moves_robust_s2`** | Fixed rules (the reference brain) | **+0.9 s** | 7 of 16 (44 %) | 25.4 s | 9 of 16 (56 %) | 26.3 s | +0 | 0 |
| 3 | **Super Visual Mimic, released policy** | Fixed rules (the reference brain) | **-5.3 s** | 2 of 16 (12 %) | 29.1 s | 5 of 16 (31 %) | 23.8 s | -9 | 14 |

Every pair as a match of 16 chases, with the exact test of [Scoring](docs/SCORING.md):

| match | evasions | time free | winner | free longer by | p |
|---|---|---|---|---|---|
| `wct_moves_robust_s2` against Super Visual Mimic, released policy | 6 : 5 | 226 s : 200 s | `wct_moves_robust_s2` | +3.3 s | 0.38 |
| `wct_walls_clean_s4` against `wct_moves_robust_s2` | 4 : 3 | 206 s : 194 s | `wct_walls_clean_s4` | +1.5 s | 0.31 |
| `wct_walls_clean_s4` against Super Visual Mimic, released policy | 8 : 0 | 240 s : 181 s | `wct_walls_clean_s4` | +7.4 s | 0.01 |

How the games of every pair ended:

| chaser's cerebellum | evader's cerebellum | games | tags | escapes | chaser fell | evader fell | average time free |
|---|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` | `wct_moves_robust_s2` | 8 | 5 | 3 | 0 | 0 | 24.3 s |
| `wct_walls_clean_s4` | Super Visual Mimic, released policy | 8 | 7 | 0 | 0 | 1 | 22.6 s |
| `wct_moves_robust_s2` | `wct_walls_clean_s4` | 8 | 4 | 4 | 0 | 0 | 25.8 s |
| `wct_moves_robust_s2` | Super Visual Mimic, released policy | 8 | 2 | 5 | 0 | 1 | 25.0 s |
| Super Visual Mimic, released policy | `wct_walls_clean_s4` | 8 | 0 | 2 | 6 | 0 | 30.0 s |
| Super Visual Mimic, released policy | `wct_moves_robust_s2` | 8 | 2 | 0 | 6 | 0 | 28.3 s |

### On starts that the board does not use

The board's games start from the seeds 0 to 7, which everybody knows. From seed 1000 on the evader starts anywhere on the floor that has room and lies far enough from the chaser, drawn by the seed (`--from-seed 1000`). The same round robin from 16 such starts, 1152 games an arena: every cerebellum's margin there, and in brackets on the board's 8 starts.

| arena | `wct_moves_robust_s2` | `wct_walls_clean_s4` | Super Visual Mimic, released policy | GR00T decoupled | Holosoma FastSAC | PHP student | SONIC | `wct_platforms` | `wct_platforms_getup` |
|---|---|---|---|---|---|---|---|---|---|
| WCT Quad | **+2.7 s** (+4.3) | **+3.2 s** (+3.9) | **-10.8 s** (-17.9) | **+0.2 s** (+3.4) | **-2.5 s** (-0.1) | **-2.0 s** (-4.3) | **+2.4 s** (+3.9) | **+2.7 s** (+4.1) | **+4.2 s** (+2.7) |
| WCT 8 m Quad | **+4.8 s** (+5.2) | **+1.9 s** (+1.1) | **-16.8 s** (-16.5) | **+4.6 s** (+6.3) | **-1.0 s** (-2.5) | **-4.8 s** (-10.0) | **+6.0 s** (+6.5) | **+3.2 s** (+5.6) | **+2.1 s** (+4.2) |
| WCT 7 Quad, 2026 | **+2.8 s** (+0.8) | **+5.0 s** (+5.4) | **-12.4 s** (-13.1) | **+7.1 s** (+7.2) | **-0.4 s** (+0.8) | **-2.5 s** (-3.5) | **-5.0 s** (-5.2) | **+2.6 s** (+3.4) | **+2.9 s** (+4.2) |
| WCT Backyard, 2021 | **+4.1 s** (+5.5) | **+3.5 s** (+3.0) | **-11.0 s** (-13.5) | **+1.3 s** (+0.7) | **-4.3 s** (-4.0) | **+2.3 s** (+2.7) | **+0.8 s** (+1.4) | **+2.2 s** (+0.8) | **+1.3 s** (+3.5) |
| Blacklist Flight Club, 2018 | **+4.3 s** (+3.9) | **+3.7 s** (+3.9) | **-18.1 s** (-15.1) | **+2.0 s** (+3.9) | **-1.3 s** (-2.9) | **-1.9 s** (-4.0) | **+5.0 s** (+5.6) | **+3.2 s** (+0.2) | **+3.2 s** (+4.5) |
| WCT 2 arena, 2017 | **+1.3 s** (+2.0) | **+2.6 s** (+2.9) | **-5.0 s** (-12.4) | **+2.0 s** (+4.0) | **-6.1 s** (-8.4) | **+0.0 s** (+0.8) | **+3.6 s** (+5.3) | **+0.3 s** (+3.9) | **+1.3 s** (+1.8) |
| WCT arena, 2016 | **+2.9 s** (+0.8) | **-0.7 s** (+1.2) | **-6.1 s** (-9.1) | **+1.0 s** (+1.0) | **-5.0 s** (-3.4) | **-0.1 s** (+3.4) | **+4.6 s** (+3.7) | **+1.5 s** (+2.1) | **+1.8 s** (+0.3) |
| WCT Meetup 13, 2016 | **+1.5 s** (+4.9) | **+0.1 s** (-1.2) | **-11.1 s** (-12.9) | **+6.8 s** (+4.9) | **-3.7 s** (-1.6) | **+4.0 s** (+1.2) | **+2.0 s** (+2.2) | **+0.2 s** (+0.8) | **+0.2 s** (+1.7) |
| Chainstore, 2015 | **+1.7 s** (+3.3) | **+2.8 s** (+0.9) | **-13.2 s** (-15.8) | **+4.8 s** (+5.8) | **-0.8 s** (-3.1) | **+0.1 s** (+5.3) | **+2.5 s** (-0.0) | **+1.7 s** (+1.1) | **+0.4 s** (+2.5) |

Of the 104 differences that the board's 8 starts call more than chance (p ≤ 0.05), all are there again with the same winner; of the 220 others, 141.

Over the 9 arenas together, as ratings counted from `wct_moves_robust_s2`:

| cerebellum | from these starts | on the board |
|---|---|---|
| GR00T decoupled | **+0.4 s** | +0.6 s |
| `wct_moves_robust_s2` | 0 | 0 |
| `wct_walls_clean_s4` | **−0.4 s** | −1.0 s |
| SONIC | **−0.4 s** | −0.7 s |
| `wct_platforms` | **−0.8 s** | −0.9 s |
| `wct_platforms_getup` | **−0.9 s** | −0.5 s |
| PHP student | **−3.1 s** | −3.9 s |
| Holosoma FastSAC | **−5.1 s** | −5.5 s |
| Super Visual Mimic, released policy | **−12.9 s** | −15.5 s |

The human scale in the arena WCT Quad, 15 speeds in both roles from 8 fresh starts, and in the same arena from the board's:

| who | fresh starts | the board's starts |
|---|---|---|
| *a jogger, 2.7 m/s* | 71.4 % (67.8 to 74.8) | 72.4 % |
| *a person who only walks, 1.4 m/s* | 41.7 % (37.7 to 46.4) | 36.3 % |
| **`wct_walls_clean_s4`** | 6.9 % (4.4 to 9.7) | 5.7 % |
| **`wct_moves_robust_s2`** | 6.7 % (5.0 to 8.6) | 10.8 % |
| **Super Visual Mimic, released policy** | -0.1 % (-2.5 to 2.4) | -2.0 % |

Records, one line a game: [`records/fresh_starts.json`](records/fresh_starts.json), [`records/human_scale_fresh`](records/human_scale_fresh).

## Under World Chase Tag's stricter rules

There an athlete who touches the floor beyond the line loses the chase, and only a hand makes a tag. Here a robot may step over the line, up to the wall 1 m behind it, and any touch is a tag. In how many of the recorded games did a robot step over the line, how many would the line have decided otherwise, and how many tags were made with an arm ([`benchmark/strict.py`](benchmark/strict.py)):

| match | arena | games | chaser out | evader out | the line would change | tags with an arm |
|---|---|---|---|---|---|---|
| Match 1 (brains) | WCT Quad, version 3 | 48 | 48 | 33 | 15 | 10 of 14 |
| Match 2 (brains) | WCT Quad, version 3 | 48 | 48 | 35 | 16 | 13 of 16 |
| Match 3 (brains) | WCT Quad | 16 | 14 | 15 | 9 | 4 of 5 |
| Cerebellum match 1 (cerebellums) | WCT Quad, version 3 | 48 | 48 | 15 | 22 | 15 of 20 |
| Cerebellum match 2 (cerebellums) | Kabaddi court | 48 | 38 | 48 | 12 | 12 of 21 |
| Cerebellum match 3 (cerebellums) | Kho-kho field | 48 | 42 | 48 | 23 | 4 of 9 |
| Cerebellum match 4 (cerebellums) | Parkour park | 48 | 42 | 43 | 26 | 9 of 11 |
| Cerebellum match 5 (cerebellums) | WCT 8 m Quad | 48 | 47 | 42 | 10 | 13 of 21 |
| Cerebellum match 6 (cerebellums) | WCT Quad | 48 | 38 | 42 | 21 | 9 of 12 |
| Cerebellum match 7 (cerebellums) | WCT 2 arena, 2017 | 48 | 32 | 44 | 18 | 13 of 19 |
| Cerebellum match 8 (cerebellums) | WCT arena, 2016 | 48 | 39 | 37 | 14 | 12 of 17 |
| Cerebellum match 9 (cerebellums) | WCT Backyard, 2021 | 48 | 35 | 36 | 16 | 14 of 19 |
| Cerebellum match 10 (cerebellums) | RoboMaster 2022 Battlefield | 48 | 0 | 0 | 0 | 22 of 29 |
| Cerebellum match 11 (cerebellums) | WCT 7 Quad, 2026 | 48 | 16 | 8 | 2 | 6 of 14 |
| Cerebellum match 12 (cerebellums) | WCT Meetup 13, 2016 | 48 | 26 | 38 | 20 | 8 of 20 |
| Cerebellum match 13 (cerebellums) | Chainstore, 2015 | 48 | 12 | 14 | 8 | 18 of 27 |
| Cerebellum match 14 (cerebellums) | WCT Quad | 48 | 45 | 44 | 22 | 13 of 24 |
| Cerebellum match 15 (cerebellums) | Blacklist Flight Club, 2018 | 48 | 48 | 47 | 17 | 7 of 12 |
| Cerebellum match 16 (cerebellums) | WCT Quad | 48 | 46 | 45 | 25 | 12 of 21 |
| Cerebellum match 17 (cerebellums) | WCT Quad | 16 | 15 | 16 | 10 | 5 of 7 |

<!-- end of tables -->

The tables of a match with intervals and tests, in which games that ended in a fall are left out as a check on the decisions
alone, come from [`benchmark/analyse.py`](benchmark/analyse.py).

## Enter a brain

Sixteen games against the fixed rules, the same sixteen on [the thinking clock](docs/SCORING.md#the-thinking-clock), and a pull request: [how, step by step](../CONTRIBUTING.md#enter-a-brain).

## Enter a cerebellum

Measure it, play it against the others, and open a pull request: [how, step by step](../CONTRIBUTING.md#enter-a-cerebellum).

## Enter an arena

A place that exists, in its real measures: [how, step by step](../CONTRIBUTING.md#enter-an-arena).

## Rules for entries

They are the same for everyone: [the rules](../CONTRIBUTING.md#the-rules), and [what happens to a pull request](../CONTRIBUTING.md#what-happens-to-it).
