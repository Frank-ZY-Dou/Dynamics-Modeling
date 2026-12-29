# Results (version 1 of the game)

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](../../docs/ARENAS.md) &nbsp;·&nbsp; [Usage](../../docs/USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: how far the robots are from people, the exam of the brains, and the matches between brains and between cerebellums, with what limits them.

## How far from people

A win rate between robots says who is better, not how good. So every entrant also plays a stand-in for an athlete in slow
motion ([`humanoid/person.py`](../humanoid/person.py)), from standing still to full pace: 4 m/s over the floor, an excellent
time round obstacles, and over the structures at half of that. **0 %** is a stand-in that never moves, **100 %** the
stand-in at full pace playing the same field; the score is the mean of chasing and evading. Five arenas, 15 speeds, 8
starts: 1,200 games an entrant, here under the fixed rules, with 95 % intervals over the starts.

| cerebellum | human scale | as chaser | as evader | catches an athlete at | escapes an athlete at |
|---|---|---|---|---|---|
| *a jogger, 2.7 m/s* | **72 % (71 to 74)** | 72 % (70 to 75) | 72 % (70 to 74) | 2.77 m/s | 2.64 m/s |
| *a person who only walks, 1.4 m/s* | **36 % (35 to 37)** | 33 % (32 to 34) | 39 % (38 to 40) | 1.25 m/s | 1.57 m/s |
| GR00T decoupled ([`policies/groot_decoupled/`](../../policies/groot_decoupled/MODEL_CARD.md)) | **12 % (11 to 14)** | 13 % (12 to 14) | 12 % (10 to 14) | 0.49 m/s | 0.67 m/s |
| SONIC ([`policies/sonic/`](../../policies/sonic/MODEL_CARD.md)) | **10 % (9 to 12)** | 8 % (8 to 10) | 12 % (9 to 15) | 0.33 m/s | 0.68 m/s |
| `wct_moves_robust_s2` ([`policy/`](../../policy/MODEL_CARD.md)) | **10 % (9 to 11)** | 6 % (5 to 7) | 14 % (12 to 16) | 0.22 m/s | 0.75 m/s |
| `wct_platforms` ([`policies/wct_platforms/`](../../policies/wct_platforms/MODEL_CARD.md)) | **9 % (8 to 10)** | 5 % (4 to 6) | 13 % (11 to 15) | 0.18 m/s | 0.70 m/s |
| `wct_platforms_getup` ([`policies/wct_platforms_getup/`](../../policies/wct_platforms_getup/MODEL_CARD.md)) | **9 % (8 to 10)** | 5 % (4 to 6) | 13 % (11 to 15) | 0.18 m/s | 0.70 m/s |
| `wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](../../policies/wct_walls_clean_s4/MODEL_CARD.md)) | **8 % (7 to 10)** | 6 % (5 to 7) | 10 % (8 to 13) | 0.24 m/s | 0.62 m/s |
| Holosoma FastSAC ([`policies/holosoma_fastsac/`](../../policies/holosoma_fastsac/MODEL_CARD.md)) | **8 % (6 to 9)** | 7 % (6 to 8) | 8 % (6 to 10) | 0.27 m/s | 0.55 m/s |
| PHP student ([`policies/php_student/`](../../policies/php_student/MODEL_CARD.md)) | **7 % (6 to 8)** | 4 % (4 to 5) | 10 % (8 to 12) | 0.16 m/s | 0.61 m/s |
| Super Visual Mimic's released policy | **0 % (-1 to 1)** | 2 % (1 to 2) | -1 % (-3 to 1) | 0.06 m/s | 0.25 m/s |

The last two columns are the mean speed of the fastest athlete it still beats. The stand-in plays like the people it
stands for: in the 12 m Quad two of them at full pace end a 20 s chase with a tag in 8 of 8, after 11.9 s in the mean;
the 12 athletes World Chase Tag features take 11.9 s too ([their statistics](https://www.worldchasetag.com/chasers): 330
tags in 367 chases). How it works and what it is not: [`benchmark/README.md`](../benchmark/README.md#the-human-scale).

**Would another brain help?** It may. Twelve language models steered `wct_moves_robust_s2` against the same stand-in in the
12 m Quad. The fixed rules, which only chase the other robot or flee to where the lead is greatest, come to 11.1 %.
One of the models leads them by an interval that leaves out zero: GPT-6.3 Astra (Codex) comes to 17.4 % (+6.3 points, +1.6 to +10.5). It is an agent, whose client adds the definitions of ten tools and two notes to every question, so it is asked not quite like the others.
The best of the others, Gemini 4 Neon, comes to 15.4 %, above all as chaser: it caught the athlete at 0.4 to 0.8 m/s in 4 of 6 games, where the
rules did so in 0 of 24 over the full field of this arena. The interval of its lead holds zero (+4.3 points, -1.2 to +9.3).
Ministral 3 14B Reasoning and Nemotron 3 Nano 30B A3B are behind the rules in the same sense.
Two programs are ahead of the rules in the same sense: the Map-based MPC brain, which tries plans and values them by the chase solved on the floor map, with 16.9 % (+5.8 points, +3.9 to +7.6) and the MPC brain, a planner with a learned critic, with 13.7 % (+2.6 points, +0.1 to +4.7).
Four starts prove none of it: the exact test that decides matches cannot fall below p = 0.125 with four.
Many of the MPC brain's training games began from the board's own starting positions.
The Planner, which solves the chase on the map, comes to 10.5 % (-0.6 points, -5.0 to +5.1).
Every one of them is far below a person who only walks. All were measured by search, whose limits are in
[`benchmark/README.md`](../benchmark/README.md#the-human-scale):

| brain on `wct_moves_robust_s2` | human scale | as chaser | as evader | points over the fixed rules |
|---|---|---|---|---|
| GPT-6.3 Astra (Codex) | **17.4 % (13.5 to 21.4)** | 15 % (7 to 21) | 20 % (16 to 23) | +6.3 (+1.6 to +10.5) |
| Map-based MPC brain | **16.9 % (15.4 to 19.5)** | 13 % (10 to 16) | 21 % (19 to 23) | +5.8 (+3.9 to +7.6) |
| Gemini 4 Neon | **15.4 % (10.7 to 20.5)** | 13 % (6 to 20) | 18 % (13 to 23) | +4.3 (-1.2 to +9.3) |
| MPC brain | **13.7 % (11.5 to 16.0)** | 8 % (2 to 14) | 20 % (18 to 21) | +2.6 (+0.1 to +4.7) |
| Qwen3.8-27B | **12.9 % (11.5 to 14.5)** | 6 % (3 to 9) | 20 % (16 to 23) | +1.8 (-0.9 to +4.4) |
| Gemma 4 26B A4B | **12.1 % (11.4 to 12.7)** | 6 % (3 to 9) | 18 % (15 to 22) | +1.1 (-0.9 to +2.9) |
| Qwen4-35B-A3B | **12.0 % (8.6 to 15.4)** | 4 % (1 to 8) | 20 % (13 to 26) | +0.9 (-2.7 to +4.5) |
| Claude Sonnet 5.5 | **11.3 % (9.5 to 12.6)** | 3 % (1 to 5) | 20 % (16 to 23) | +0.3 (-0.9 to +1.6) |
| gpt-oss-20b | **11.1 % (8.9 to 14.9)** | 7 % (2 to 14) | 15 % (13 to 17) | +0.0 (-3.1 to +4.8) |
| Fixed rules | **11.1 % (9.6 to 12.6)** | 6 % (2 to 8) | 16 % (12 to 22) | – |
| Planner | **10.5 % (6.5 to 14.6)** | 6 % (2 to 10) | 15 % (9 to 21) | -0.6 (-5.0 to +5.1) |
| Inkling 2 Mini | **10.4 % (7.9 to 11.8)** | 1 % (0 to 3) | 20 % (16 to 23) | -0.7 (-4.1 to +1.9) |
| Claude Opus 5.5 | **9.5 % (8.1 to 11.5)** | 6 % (2 to 10) | 13 % (6 to 21) | -1.5 (-3.2 to +0.0) |
| Claude Haiku 5.5 | **9.4 % (4.3 to 13.7)** | 6 % (2 to 8) | 13 % (6 to 21) | -1.7 (-5.5 to +1.4) |
| Ministral 3 14B Reasoning | **8.1 % (7.2 to 9.0)** | 1 % (0 to 3) | 15 % (13 to 17) | -2.9 (-4.9 to -1.3) |
| Nemotron 3 Nano 30B A3B | **6.2 % (5.6 to 6.8)** | 2 % (0 to 5) | 10 % (8 to 13) | -4.9 (-6.5 to -3.3) |

## The exam: every brain against the same opponent

Sixteen chases against the fixed rules, eight in each role, in version 4 of the 12 m Quad, both robots under `wct_moves_robust_s2`. Everybody has the
same opponent and the same starts here, so the results of all brains can be laid side by side. [Their cards](../LEADERBOARD.md#the-brains-cards) show them as
scores ([what they mean](SCORING.md#the-card)):

| brain | overall | chase | run | caught | average chase time | escaped | average time free | own falls | time for an answer | free longer than the rules by |
|---|---|---|---|---|---|---|---|---|---|---|
| MPC brain | **68** | 40 | 96 | 7 of 8 | 17.9 s | 5 of 8 | 28.8 s | 0 | – | +10.9 s, p = 0.02 |
| Qwen3.8-27B | **62** | 29 | 95 | 6 of 8 | 21.4 s | 5 of 8 | 28.5 s | 1 | 61.7 s | +7.1 s, p = 0.08 |
| Qwen4-35B-A3B | **59** | 29 | 89 | 7 of 8 | 21.2 s | 2 of 8 | 26.7 s | 0 | 8.6 s | +5.5 s, p = 0.16 |
| GPT-6.3 Astra (Codex) | **59** | 31 | 87 | 6 of 8 | 20.7 s | 2 of 8 | 26.1 s | 0 | 3.4 s | +5.5 s, p = 0.12 |
| Map-based MPC brain | **58** | 21 | 94 | 5 of 8 | 23.6 s | 5 of 8 | 28.2 s | 0 | – | +4.6 s, p = 0.23 |
| Claude Sonnet 5.5 | **57** | 20 | 94 | 3 of 8 | 23.9 s | 3 of 8 | 28.1 s | 4 | 3.8 s | +4.2 s, p = 0.25 |
| GPT-6.2 Sol (Codex) | **57** | 27 | 87 | 5 of 8 | 21.8 s | 4 of 8 | 26.0 s | 1 | 3.8 s | +4.2 s, p = 0.31 |
| Gemma 4 26B A4B | **56** | 14 | 98 | 3 of 8 | 25.9 s | 6 of 8 | 29.3 s | 3 | 79.8 s | +3.4 s, p = 0.50 |
| Claude Haiku 5.5 | **56** | 23 | 88 | 5 of 8 | 23.1 s | 2 of 8 | 26.5 s | 3 | 4.6 s | +3.3 s, p = 0.31 |
| GPT-6.1 Terra (Codex) | **55** | 28 | 83 | 6 of 8 | 21.6 s | 5 of 8 | 24.8 s | 1 | 3.1 s | +3.2 s, p = 0.31 |
| Gemini 4 Neon | **55** | 32 | 78 | 7 of 8 | 20.3 s | 0 of 8 | 23.3 s | 1 | 17.0 s | +3.0 s, p = 0.30 |
| Planner | **53** | 14 | 92 | 3 of 8 | 25.8 s | 2 of 8 | 27.7 s | 0 | – | +1.9 s, p = 0.50 |
| Claude Opus 5.5 | **53** | 20 | 86 | 4 of 8 | 24.0 s | 3 of 8 | 25.8 s | 1 | 6.0 s | +1.7 s, p = 0.56 |
| Fixed rules | **50** | 28 | 72 | 6 of 8 | 21.7 s | 2 of 8 | 21.7 s | 0 | – | – |
| Inkling 2 Mini | **46** | 13 | 78 | 2 of 8 | 26.0 s | 3 of 8 | 23.4 s | 7 | 69.2 s | −2.6 s, p = 0.59 |
| Ministral 3 14B Reasoning | **45** | 0 | 90 | 0 of 8 | 30.0 s | 4 of 8 | 26.9 s | 3 | 281.3 s | −3.1 s, p = 0.12 |
| gpt-oss-20b | **41** | 16 | 66 | 4 of 8 | 25.2 s | 2 of 8 | 19.7 s | 1 | 14.9 s | −5.4 s, p = 0.32 |
| Nemotron 3 Nano 30B A3B | **38** | 13 | 62 | 2 of 8 | 26.0 s | 1 of 8 | 18.5 s | 3 | 128.9 s | −7.5 s, p = 0.11 |

- **Thirteen of the seventeen stay free longer than they let the rules, Inkling 2 Mini, Ministral 3 14B Reasoning, gpt-oss-20b and Nemotron 3 Nano 30B A3B do not, and only the lead of the MPC brain is beyond chance (p = 0.02).** They stay free for 18.5 to 29.3 s on average, the rules for 21.7 s. As chasers they take 17.9 to 30.0 s, the rules
  21.7 s. On eight starts no other gap is beyond chance (exact test, the least p is 0.08).
- **This exam flatters the MPC brain, and its author says so.** Its critic learned mostly from games against the fixed rules, many of them from these eight starts. From 96 starts that nobody had used its lead was 2.3 s
  (standard error 0.8 s, p = 0.005; [our check](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/8#issuecomment-8051733179)), all of it from evading.
- **The cerebellum costs the brains.** 23 of their 29 own falls are of one kind: the chaser runs at full speed into the middle of the arena, gets onto the low
  platforms there, 0.6 m high, and goes down after 3.3 to 9.1 s (Inkling 2 Mini six times, Sonnet 5.5 four times, Gemma 4 26B A4B three times, Ministral 3 14B Reasoning three times, Nemotron 3 Nano 30B A3B three times, Haiku 5.5 twice, Qwen3.8-27B once, gpt-oss-20b once). A chaser that fell tags no one, so each costs the whole 30 s.
  A cerebellum that gets up again, or a brain that goes round the middle, would gain at once.
- **None could play live.** A game asks for an answer every 0.5 s of simulated time; the quickest model takes 3.1 s. The simulation waits, so this costs nothing here yet.
- **Asked again from 16 other starts, no open model is ahead of the rules by more than chance.** The seven whose weights are open took the exam once more from starts that the board does not use ([the table](../LEADERBOARD.md#the-brains-cards)): Qwen3.8-27B came to 48 in place of 62, Qwen4-35B-A3B came to 52 in place of 59, Gemma 4 26B A4B came to 51 in place of 56, Inkling 2 Mini came to 44 in place of 46, Ministral 3 14B Reasoning came to 41 in place of 45, gpt-oss-20b came to 46 in place of 41, Nemotron 3 Nano 30B A3B came to 41 in place of 38. Inkling 2 Mini (p = 0.025), Ministral 3 14B Reasoning (p = 0.002) and Nemotron 3 Nano 30B A3B (p = 0.002) are behind the rules beyond chance. The lead of Qwen3.8-27B, the best language model of the eight-start exam, is gone (+7.1 s became −1.4 s). GPT-6.3 Astra (Codex), asked again there too, stays ahead of the rules by more than chance: +5.5 s became +3.8 s (p = 0.02), 56 in place of 59. The MPC brain, no language model, came to 57 in place of 68: +10.9 s became +4.0 s (p = 0.07). The Map-based MPC brain came to 54 in place of 58: +4.6 s became +2.5 s (p = 0.16). The Planner, whose settings were chosen on 112 starts from seed 1000 on, came to 53 in place of 53: +1.9 s became +1.8 s (p = 0.38). Eight starts are too few to order brains by this exam alone: the table below, with every opponent in it, says more.

## On the thinking clock

The same sixteen chases, but the world no longer waits: both brains think at once, in the time of the game, and every 1,000 tokens that a brain writes take a second of it
([the rule](SCORING.md#the-thinking-clock)). Seven open models have taken this exam, each as it stands on the board and once more told to reason little or not at all
([the table](../LEADERBOARD.md#on-the-thinking-clock)):

- **Thinking costs every one of them 8.6 to 24.3 s a chase.** With their usual reasoning they write 400 to 7,300 tokens an answer (medians), so in 30 s they decide 4 to 29
  times and not 60. While they think, their robots go on to points that were right when they were asked: Gemma 4 26B A4B falls from +3.4 s to −5.2 s, gpt-oss-20b falls from −5.4 s to −14.9 s, Inkling 2 Mini falls from −2.6 s to −13.0 s, Nemotron 3 Nano 30B A3B falls from −7.5 s to −18.8 s, Ministral 3 14B Reasoning falls from −3.1 s to −15.7 s, Qwen4-35B-A3B falls from +5.5 s to −8.1 s and Qwen3.8-27B falls from +7.1 s to −17.2 s against the fixed rules.
- **None of them keeps up with the fixed rules**, which write nothing and so answer at once. The nearest comes within 5.2 s.
- **Of three models that hardly think, two do.** GPT-6.3 Astra (Codex), GPT-6.2 Sol (Codex) and GPT-6.1 Terra (Codex), agents and no open models, write 16 tokens an answer (median) at medium effort. On the clock GPT-6.3 Astra (Codex) stays free 3.4 s longer than the rules (p = 0.23), GPT-6.2 Sol (Codex) 2.5 s longer (p = 0.35) and GPT-6.1 Terra (Codex) 4.2 s shorter (p = 0.33); each of the three may be chance.
  When the world waits they stay free 5.5, 4.2 and 3.2 s longer.
- **Told what thinking costs, the open models think no less.** The prompt names the price of a token. In the first answer of a game, whose question is the same in both worlds but for that, the seven write fewer tokens on the clock in 54 of 112 games, and none of them clearly less often or more. GPT-6.2 Sol (Codex) does so in all 15 games in which the two differ (63 tokens in place of 194, medians) and GPT-6.1 Terra (Codex) does so in 10 of the 12 games in which the two differ (16 tokens in place of 79, medians).
- **Against themselves with less reasoning they lose.** On the clock every one of the seven meets itself, 16 chases, once with its usual reasoning and once with little or none, and the one that thinks more stays free for a
  shorter time: gpt-oss-20b by 14.0 s (p = 0.008), Ministral 3 14B Reasoning by 12.6 s (p = 0.016), Inkling 2 Mini by 10.1 s (p = 0.047), Nemotron 3 Nano 30B A3B by 7.9 s (p = 0.062), Qwen4-35B-A3B by 6.9 s (p = 0.047), Qwen3.8-27B by 5.3 s (p = 0.12), without any reasoning by 5.1 s (p = 0.38) and Gemma 4 26B A4B by 3.7 s (p = 0.42). For four of them that is more than chance.
- **When the world waits, more reasoning gains little.** The same matches, each model against itself, with thinking free: over the seven together the one that thinks more stays free 3.1 s a chase longer, ± 1.7 s, which may be chance (p = 0.11).
- **At its own speed it is the same.** One rate for all forgives a model for being slow. Served alone on our cards, one, two or four A100 of 40 GB, the seven write 40 to 185 tokens a second. With the clock at that speed 0.3 to 2.0 of their answers
  take effect in 30 s, nobody of them keeps up with the fixed rules, and every one loses to itself with the least reasoning it can be set to, by 7.5 to 13.2 s ([`records/clock_own_speed`](../records/clock_own_speed)).
- **Against each other** they meet on the clock too: [the table](../LEADERBOARD.md#on-the-thinking-clock) fills as the matches are played.

The clock is part of [the exam for every new brain](../../CONTRIBUTING.md#enter-a-brain).

## Everyone against everyone

[Who beats whom](../LEADERBOARD.md#who-beats-whom) is one table for the models of all makers: every pair plays 16 chases in version 4 of the 12 m Quad, both robots
under `wct_moves_robust_s2`. 61 of 153 pairs have met.

- **The order so far**, as ratings fitted to all pairs at once and counted from the fixed rules ([Scoring](SCORING.md#everyone-against-everyone)): Gemini 4 Neon +6.4 s, Planner +5.4 s, Claude Opus 5.5 +5.3 s, MPC brain +5.3 s, GPT-6.3 Astra (Codex) +4.9 s, Map-based MPC brain +4.5 s, GPT-6.2 Sol (Codex) +4.4 s, Claude Sonnet 5.5 +4.0 s, Qwen3.8-27B +3.6 s, GPT-6.1 Terra (Codex) +3.6 s, Qwen4-35B-A3B +2.8 s, Gemma 4 26B A4B +2.7 s, Claude Haiku 5.5 +2.0 s, Fixed rules 0, gpt-oss-20b +0.0 s, Ministral 3 14B Reasoning −4.7 s, Nemotron 3 Nano 30B A3B −4.9 s, Inkling 2 Mini −5.2 s.
- **Who is first is open.** All pairs met from the same eight starts. Drawn again ([how](SCORING.md#everyone-against-everyone)), Gemini 4 Neon leads 51 % of the draws, GPT-6.3 Astra (Codex) 20 %, Map-based MPC brain 8 %. Of Gemini 4 Neon, Planner, Claude Opus 5.5, MPC brain, Map-based MPC brain and Qwen3.8-27B the middle 95 % of the ratings lie above the fixed rules, of Ministral 3 14B Reasoning, Nemotron 3 Nano 30B A3B and Inkling 2 Mini below them; the others are not told apart from them.
- **Nine of the 61 pairs are beyond p = 0.05.** Gemini 4 Neon stays free 8.9 s longer than gpt-oss-20b (p = 0.031); Planner stays free 9.1 s longer than gpt-oss-20b (p = 0.016); Planner stays free 10.2 s longer than Ministral 3 14B Reasoning (p = 0.031); Planner stays free 10.5 s longer than Inkling 2 Mini (p = 0.031); Claude Opus 5.5 stays free 9.1 s longer than gpt-oss-20b (p = 0.031); MPC brain stays free 10.9 s longer than the fixed rules (p = 0.016); MPC brain stays free 12.8 s longer than Nemotron 3 Nano 30B A3B (p = 0.008); MPC brain stays free 6.8 s longer than Inkling 2 Mini (p = 0.031); Gemma 4 26B A4B stays free 10.5 s longer than Inkling 2 Mini (p = 0.031). The others are within chance, and so may some of these be: among 61 pairs chance alone makes about three look like that.
- **Ten of the fourteen models evade clearly better than the fixed rules, one chases clearly better.** Each role for itself ([two tables](../LEADERBOARD.md#chasing-and-evading-apart)), counted from the fixed rules: as chaser only Gemini 4 Neon does better by more than a second, by 2.7 s. As evaders Claude Sonnet 5.5, Claude Opus 5.5, GPT-6.3 Astra (Codex), Qwen3.8-27B, Gemma 4 26B A4B, Claude Haiku 5.5, Gemini 4 Neon, GPT-6.2 Sol (Codex), GPT-6.1 Terra (Codex) and Qwen4-35B-A3B stay free 2.6 to 5.0 s longer; gpt-oss-20b, Ministral 3 14B Reasoning, Inkling 2 Mini and Nemotron 3 Nano 30B A3B do not. The rules go straight for the other robot and flee to where their lead is greatest. All of this is from the board's eight starts; [from others](#the-exam-every-brain-against-the-same-opponent) the open models that lead here lead no more.
- **Falls decide much of it.** In 186 of these 976 games a robot fell: Inkling 2 Mini's in 39 of 112, Ministral 3 14B Reasoning's in 14 of 48, Haiku 5.5's in 26 of 112, Sonnet 5.5's in 25 of 112, Gemma 4 26B A4B's in 16 of 96, Nemotron 3 Nano 30B A3B's in 11 of 96, gpt-oss-20b's in 21 of 208, Qwen4-35B-A3B's in 12 of 128, Qwen3.8-27B's in 5 of 112, Map-based MPC brain's in 2 of 48, Gemini 4 Neon's in 4 of 112, GPT-6.3 Astra (Codex)'s in 1 of 48, GPT-6.2 Sol (Codex)'s in 1 of 48, GPT-6.1 Terra (Codex)'s in 1 of 48, Opus 5.5's in 2 of 112, Planner's in 1 of 128, MPC brain's in 0 of 112, that of the fixed rules in 5 of 272.
  129 of them are the chaser's on the low platforms in the middle ([above](#the-exam-every-brain-against-the-same-opponent)). That is a weakness of the robot, for from the same start different brains go
  down at the same spot in the same tenth of a second, Sonnet 5.5, Qwen3.8-27B, Qwen4-35B-A3B, Gemma 4 26B A4B, gpt-oss-20b, Ministral 3 14B Reasoning and Inkling 2 Mini alike from start 4 after 3.3 s; but a brain can keep out of it:
  Gemini 4 Neon in 56 chases, Planner in 64 chases, Claude Opus 5.5 in 56 chases, MPC brain in 56 chases, GPT-6.3 Astra (Codex) in 24 chases, Map-based MPC brain in 24 chases, GPT-6.2 Sol (Codex) in 24 chases and GPT-6.1 Terra (Codex) in 24 chases never went down there.
- **Some change their mind more than others.** As chaser gpt-oss-20b moves its goal by more than 3 m from one answer to the next in 17 % of its turns, Ministral 3 14B Reasoning in 14 %, Qwen4-35B-A3B in 13 %, Map-based MPC brain in 12 %, Inkling 2 Mini in 9 %, MPC brain in 7 %, Gemma 4 26B A4B in 5 %, Qwen3.8-27B in 5 %, GPT-6.1 Terra (Codex) in 4 %, Claude Haiku 5.5 in 3 %, GPT-6.2 Sol (Codex) in 3 %, Gemini 4 Neon in 3 %, GPT-6.3 Astra (Codex) in 2 % and Nemotron 3 Nano 30B A3B in 2 %; the other models do so in at most 1 %, and the fixed rules never.
- **Not a ladder.** Four of the 103 triples that have all met go round in a circle: the fixed rules beat gpt-oss-20b, gpt-oss-20b beats MPC brain and MPC brain beats the fixed rules. With gaps this close to chance some circles are to be expected.

Every game can be watched from above on the [project page](https://frank-zy-dou.github.io/projects/RobotWCT/#leaderboard).

## From the robot's own camera

In the [camera track](../benchmark/README.md#the-onboard-rgb-camera-track) a brain is given one picture from its robot's chest every half second, and no positions and no map. Its opponent, the fixed
rules, still knows where both are. Eight models have played its 16 games so far, five of them with open weights, beside the track's own program without a model, Seeker:

| brain | caught | average chase time | escaped | average time free | own falls | free longer than the rules by | with positions and map |
|---|---|---|---|---|---|---|---|
| Gemma 4 26B A4B | 2 of 8 | 25.9 s | 5 of 8 | 26.5 s | 4 | +0.6 s, p = 1.00 | +3.4 s, p = 0.50 |
| GPT-6.3 Astra (Codex) | 2 of 8 | 27.1 s | 5 of 8 | 26.1 s | 1 | −1.0 s, p = 0.75 | +5.5 s, p = 0.12 |
| GPT-6.2 Sol (Codex) | 2 of 8 | 28.4 s | 4 of 8 | 25.1 s | 3 | −3.3 s, p = 0.38 | +4.2 s, p = 0.31 |
| Qwen3.8-27B | 2 of 8 | 27.9 s | 6 of 8 | 24.4 s | 3 | −3.5 s, p = 0.50 | +7.1 s, p = 0.08 |
| Inkling 2 Mini | 2 of 8 | 27.1 s | 1 of 8 | 17.2 s | 2 | −9.9 s, p = 0.047 | −2.6 s, p = 0.59 |
| GPT-6.1 Terra (Codex) | 0 of 8 | 30.0 s | 0 of 8 | 16.4 s | 3 | −13.6 s, p = 0.008 | +3.2 s, p = 0.31 |
| Qwen4-35B-A3B | 1 of 8 | 29.7 s | 1 of 8 | 14.7 s | 3 | −15.0 s, p = 0.016 | +5.5 s, p = 0.16 |
| Ministral 3 14B Reasoning | 3 of 8 | 26.6 s | 0 of 8 | 11.5 s | 2 | −15.1 s, p = 0.023 | −3.1 s, p = 0.12 |
| Seeker | 0 of 8 | 30.0 s | 1 of 8 | 14.6 s | 0 | −15.4 s, p = 0.016 | – |

- **With their own eyes alone all eight do worse than with positions and map,** by 3 to 20 s. Gemma 4 26B A4B and GPT-6.3 Astra (Codex) still keep level with the rules, who see everything; the others fall behind.
- **Seven of the eight use the picture.** While the other robot stands within the picture's angle, 84 degrees, the direction that a chaser names goes along with the direction in which the other one stands: the correlation is 0.80 for GPT-6.3 Astra (Codex), 0.67 for GPT-6.2 Sol (Codex), 0.62 for Gemma 4 26B A4B, 0.57 for Inkling 2 Mini, 0.55 for Qwen3.8-27B, 0.54 for GPT-6.1 Terra (Codex) and 0.33 for Qwen4-35B-A3B. It is −0.19 for Ministral 3 14B Reasoning: its answers do not point to the robot that is in view.
- **One of them remembers which way it went.** While the other robot stands outside the picture, the answers of GPT-6.3 Astra (Codex) still go along with its direction (0.66); the answers of the others hardly do (−0.11 to 0.16).
- **They lose sight of it.** The chaser has the other robot within that angle in only 22 to 36 % of its turns; the evader, which looks where it runs, in 5 to 19 %. Looking round costs time, and what a brain has seen before it must remember by itself.

## Results: brains

Anthropic's Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 as brains, every model at medium effort, in a round robin: every
pair plays both roles on the same 8 starts, 48 games of 30 s. The match was played twice, with the same brains on the same
starts and another cerebellum: match 1 under `wct_moves_robust_s2` ([`policy/`](../../policy)), match 2 under
`wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](../../policies/wct_walls_clean_s4)).

> [!WARNING]
> Both matches were played in version 3 of the arena, which is not the real one in one respect that matters. It had
> the Sisters, two beams at the west edge, at 1.60 m instead of 1.10 m, so the chaser could walk from the Starter Plate
> round the west and under them into the arena; a robot passed where a real Sister stands in 20 and 24 of the 48 games.
> The matches stand as played and replay exactly ([Arenas](../../docs/ARENAS.md)). In version 4 the three have met again:
> [everyone against everyone](#everyone-against-everyone).

| brain | margin, match 1 | match 2 | both | caught, as chaser | average chase time | escaped, as evader | average time free |
|---|---|---|---|---|---|---|---|
| Haiku 5.5 | +2.3 s | +1.3 s | **+1.8 s** | 11 of 32 | 27.8 s | 23 of 32 | 29.6 s |
| Opus 5.5 | +0.4 s | -1.9 s | **-0.7 s** | 12 of 32 | 28.2 s | 24 of 32 | 27.5 s |
| Sonnet 5.5 | -2.8 s | +0.6 s | **-1.1 s** | 7 of 32 | 28.4 s | 19 of 32 | 27.4 s |

The margin is average time free less average chase time; the last five columns are over both matches ([Scoring](SCORING.md)). Every model gets away more often than it
catches: 30 s are short for these robots. By the clock no two of them differ by more than chance, in either match or in both
together (exact test over the starts, the least p is 0.055). One game of each match ended with a fall of Haiku's robot while it chased.

With those two games left out and only wins counted, the three models do differ in match 1 (exact permutation test over the starts, p = 0.026),
mainly as evaders (p = 0.005); as chasers they do not (p = 0.26). In match 2 they do not differ: p = 0.88 for wins, 0.63 as chasers, 1.00
as evaders, and Sonnet, last in match 1, is level with the others. The order of match 1 did not
carry over to another cerebellum. That is what the second layer is for: a difference between brains counts when it
holds under more than one cerebellum. The full tables, with 95 % intervals, pairwise sign tests and the fixed rules on the
same seeds, are [`records/tables/match1_wct_arena.md`](../records/tables/match1_wct_arena.md) and
[`records/tables/match2_walls_clean_s4.md`](../records/tables/match2_walls_clean_s4.md).

> [!IMPORTANT]
> First results, not a ranking.
> - Two matches of 48 games disagree about the order of the brains.
> - At "medium" effort Sonnet 5.5 used 124 and 103 thinking tokens per answer in the two matches, Haiku 410 and 408,
>   Opus 417 and 445. Medium is below Sonnet 5.5's default effort.
> - The driver does much of the work: different answers often lead along the same route.
> - Eight starts are few.
> - One of the 10,820 answers is missing. In match 2 the safety classifier of the model's API refused one request of
>   Opus three times running; that turn counts as an invalid answer ([what happened](../records/README.md)).

**Open weights.** [Jingdong Zhang](https://github.com/Evergreen0929) entered two models that anyone can download
([#4](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/pull/4)): Qwen4-35B-A3B at low reasoning effort and Qwen3.8-27B at medium, served by vLLM, both under
`wct_moves_robust_s2` in version 4 of the arena. 16 games each against the fixed rules, 16 against each other:

| brain | against | margin | caught, as chaser | average chase time | escaped, as evader | average time free | turns without an answer |
|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | the fixed rules | +7.1 s | 6 of 8 | 21.4 s | 5 of 8 | 28.5 s | 13 of 737 |
| Qwen4-35B-A3B | the fixed rules | +5.5 s | 7 of 8 | 21.2 s | 2 of 8 | 26.7 s | 15 of 771 |
| Qwen3.8-27B | Qwen4-35B-A3B | +1.4 s | 3 of 8 | 27.8 s | 5 of 8 | 29.2 s | 16 of 809 |
| Qwen4-35B-A3B | Qwen3.8-27B | -1.4 s | 3 of 8 | 29.2 s | 5 of 8 | 27.8 s | 15 of 809 |

When they exchange roles with the fixed rules, Qwen3.8-27B stays free 7.1 s longer than they do (p = 0.08) and Qwen4-35B-A3B 5.5 s (p = 0.16);
between the two it is 1.4 s (p = 0.56). On eight starts none of this is beyond chance. Nearly
every turn without an answer is one in which the thinking reached the limit of 16,384 tokens. Since then they have
met the models of the other makers too: [everyone against everyone](#everyone-against-everyone).

<p align="center">
  <a href="../../media/benchmark_wct_g34.mp4?raw=1"><img src="../../media/tag_g34_t18.80s.jpg" width="880" alt="Close view of the tag: the red robot reaches the blue robot"></a>
</p>

## Results: cerebellums

Nine low-level controllers under one brain: the fixed rules steer both robots, and each robot runs under its own cerebellum. Two were trained for this
benchmark, `wct_moves_robust_s2` and `wct_walls_clean_s4`; Dechen Gao trained two more, [`wct_platforms`](../../policies/wct_platforms/MODEL_CARD.md), on from the first of them, and [`wct_platforms_getup`](../../policies/wct_platforms_getup/MODEL_CARD.md), on from that, which also gets up after a fall; the others run as their makers released them: NVIDIA's [GR00T decoupled](../../policies/groot_decoupled/MODEL_CARD.md) and [SONIC](../../policies/sonic/MODEL_CARD.md) ([Luo et al., 2025](../../docs/REFERENCES.md#luo2025)), the
[PHP student](../../policies/php_student/MODEL_CARD.md) of Perceptive Humanoid Parkour ([Wu et al., 2026](../../docs/REFERENCES.md#wu2026)), [Holosoma FastSAC](../../policies/holosoma_fastsac/MODEL_CARD.md) ([Amazon FAR et al., 2025](../../docs/REFERENCES.md#holosoma2025)) and
Super Visual Mimic's policy ([Liu et al., 2026](../../docs/REFERENCES.md#liu2026)). Every pair met from the same 8 starts in all nine of World Chase Tag's arenas, both ways, 144 chases a pair, 5,184 in all
([the table](../LEADERBOARD.md#who-beats-whom-cerebellum-against-cerebellum)).

- **Six stand together at the top.** Counted from Moves-robust S2, GR00T decoupled stands at +0.6 s, Platforms Get-up at −0.5 s, SONIC at −0.7 s, Platforms at −0.9 s and Walls-clean S4 at −1.0 s, each with an interval that holds zero. In their direct games GR00T decoupled beats SONIC and Walls-clean S4 (p ≤ 0.05, not corrected for the number of pairs). PHP student (−3.9 s), Holosoma FastSAC (−5.5 s) and Super Visual Mimic (−15.5 s) are behind.
- **Speed is not what decides.** On a flat floor GR00T decoupled runs at 1.2 m/s, `wct_moves_robust_s2` and the PHP student at 2.3, SONIC at 2.5. GR00T's walker sees nothing and holds its arms still. But it turns on the spot, goes where it
  is told, and fell in none of its 1,152 games. It does at least as well as those that were trained for this game, and is nearest to people of all: 12.3 % on the human scale (11.1 to 13.5), `wct_moves_robust_s2` 10.0 %.
- **A tracker of any human motion is as good as a specialist.** SONIC was not trained for tag and sees nothing. Its planner draws a walk or a run from the driver's command and its tracker makes the robot do it. It is level
  with those that were trained for this game, and comes to 10.3 % on the human scale (8.7 to 11.7).
- **An arena is part of the question.** GR00T decoupled leads in the WCT 7 Quad, 2026 and the Chainstore, 2015, Moves-robust S2 in the WCT Quad and the WCT Backyard, 2021 and SONIC in the WCT 8 m Quad, the WCT 2 arena, 2017, the WCT arena, 2016 and the Blacklist Flight Club, 2018. In the WCT Meetup 13, 2016 GR00T decoupled and Moves-robust S2 are level. From [16 other starts](SCORING.md#how-the-board-is-checked) in every arena the same one comes first again in seven of the nine. If the arenas did not matter, that would
  happen in 2.6 of them (p = 0.003, [`benchmark/arena_leads.py`](../benchmark/arena_leads.py)), although on the board no single lead over the next in line is beyond chance. What a body is good and bad at shows as well: the PHP student, which cannot turn on the spot, comes within 3 s of the best in the WCT Backyard, 2021 and is 16 s behind it in the WCT 8 m Quad, where every turn is tight (from the other starts 2 and 11 s).
- **Falls decide the rest.** Super Visual Mimic's policy, which never learned to turn on the spot, fell in 728 of its 1,152 games; the PHP student, which did not either, in 132, 99 of them in the WCT 8 m Quad and the WCT 7 Quad, 2026; SONIC in 73, 55 of them in the WCT 7 Quad, 2026; `wct_moves_robust_s2` in 53, `wct_platforms` in 48, `wct_platforms_getup` in 18, `wct_walls_clean_s4` in 10, Holosoma FastSAC in none.

### The first three in the 12 m Quad

### The first three in the 12 m Quad

Three low-level controllers under one brain: the fixed rules steer both robots, and each robot runs under its own
cerebellum. A round robin in version 4 of the arena, every pair both ways on the same 8 starts: 48 games of 30 s,
no model involved.

| cerebellum | margin | caught, as chaser | average chase time | escaped, as evader | average time free | own falls |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](../../policies/wct_walls_clean_s4/MODEL_CARD.md)) | +10.2 s | 12 of 16 | 17.6 s | 11 of 16 | 27.8 s | 0 |
| `wct_moves_robust_s2` ([`policy/`](../../policy/MODEL_CARD.md)) | +7.7 s | 11 of 16 | 19.8 s | 12 of 16 | 27.5 s | 1 |
| Super Visual Mimic's released policy | -17.9 s | 0 of 16 | 30.0 s | 2 of 16 | 12.1 s | 27 |

The two policies trained for this arena are level: 4 evasions to 3 against each other, and 0.6 s between their times free
(p = 0.75). The released policy fell in 27 of its 32 games, in all 16 in which it chased: the way out of the court leads
north along the west edge, and this policy, which does not turn on the spot, falls where it comes near the wall. The
games are in [`records/cerebellums_fixed_rules_quad12`](../records/cerebellums_fixed_rules_quad12) and replay exactly;
each cerebellum alone under the reference brain, 64 games without walls and 64 with them, is on the
[leaderboard](../LEADERBOARD.md#cerebellums). In version 3, where the chaser came from the Starter Plate, the same round
robin gave margins of +4.4 s for `wct_walls_clean_s4`, +0.9 s for `wct_moves_robust_s2` and -5.3 s for the released policy
([`records/cerebellums_fixed_rules`](../records/cerebellums_fixed_rules)).
