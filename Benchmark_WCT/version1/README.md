# Version 1 of the game

Everything that was played up to 28 December 2026, with the code that replays it: 18 brains and a person, nine cerebellums, more than 19,000 files of records. It is kept as it was. New games are played in [the present
version](../README.md), and [this](../docs/SCORING.md#what-version-2-mends) is what it mends.

| here | what |
|---|---|
| [`LEADERBOARD.md`](LEADERBOARD.md), `leaderboard.json` | the board of version 1, who beats whom, the human scale, the league, and who entered what |
| [`records/`](records) | every game: its result, every observation and answer, the states at 25 Hz |
| [`data/`](data) | what was measured of every cerebellum for it |
| [`docs/`](docs) | how it worked, how it was scored, and what came of it |
| [`benchmark/`](benchmark), [`humanoid/`](humanoid) | its code, unchanged but for where it looks for files; arenas, policies and the robot model are those of the main folder |

**Every record still replays**, with the same command as those of version 2; the player sees from the record which version it is:

```bash
python benchmark/play.py --replay version1/records/match3_qwen_quad12 --out runs/replay --workers 16
python version1/benchmark/leaderboard.py --check          # the board is what the records give
```

## Who beat whom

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
