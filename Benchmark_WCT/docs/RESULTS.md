# Results

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Usage](USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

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
| `wct_moves_robust_s2` ([`policy/`](../policy/MODEL_CARD.md)) | **10 % (9 to 11)** | 6 % (5 to 7) | 14 % (12 to 16) | 0.22 m/s | 0.75 m/s |
| `wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4/MODEL_CARD.md)) | **8 % (7 to 10)** | 6 % (5 to 7) | 10 % (8 to 13) | 0.24 m/s | 0.62 m/s |
| Super Visual Mimic's released policy | **0 % (-1 to 1)** | 2 % (1 to 2) | -1 % (-3 to 1) | 0.06 m/s | 0.25 m/s |

The last two columns are the mean speed of the fastest athlete it still beats. The stand-in plays like the people it
stands for: in the 12 m Quad two of them at full pace end a 20 s chase with a tag in 8 of 8, after 11.9 s in the mean;
the 12 athletes World Chase Tag features take 11.9 s too ([their statistics](https://www.worldchasetag.com/chasers): 330
tags in 367 chases). How it works and what it is not: [`benchmark/README.md`](../benchmark/README.md#the-human-scale).

**Would another brain help?** It may. Seven language models steered `wct_moves_robust_s2` against the same stand-in in the
12 m Quad. The fixed rules, which only chase the other robot or flee to where the lead is greatest, come to 11.1 %.
Gemini 4 Neon comes to 15.4 %, above all as chaser: it caught the athlete at 0.4 to 0.8 m/s in 4 of 6 games, where the
rules did so in 0 of 24 over the full field of this arena. On 4 starts its lead is still within chance (+4.3 points, -1.2 to +9.3).
Every one of them is far below a person who only walks. All were measured by search, whose limits are in
[`benchmark/README.md`](../benchmark/README.md#the-human-scale):

| brain on `wct_moves_robust_s2` | human scale | as chaser | as evader | points over the fixed rules |
|---|---|---|---|---|
| Gemini 4 Neon | **15.4 % (10.7 to 20.5)** | 13 % (6 to 20) | 18 % (13 to 23) | +4.3 (-1.2 to +9.3) |
| Qwen3.8-27B | **12.9 % (11.5 to 14.5)** | 6 % (3 to 9) | 20 % (16 to 23) | +1.8 (-0.9 to +4.4) |
| Qwen4-35B-A3B | **12.0 % (8.6 to 15.4)** | 4 % (1 to 8) | 20 % (13 to 26) | +0.9 (-2.7 to +4.5) |
| Claude Sonnet 5.5 | **11.3 % (9.5 to 12.6)** | 3 % (1 to 5) | 20 % (16 to 23) | +0.3 (-0.9 to +1.6) |
| gpt-oss-20b | **11.1 % (8.9 to 14.9)** | 7 % (2 to 14) | 15 % (13 to 17) | +0.0 (-3.1 to +4.8) |
| Fixed rules | **11.1 % (9.6 to 12.6)** | 6 % (2 to 8) | 16 % (12 to 22) | – |
| Claude Opus 5.5 | **9.5 % (8.1 to 11.5)** | 6 % (2 to 10) | 13 % (6 to 21) | -1.5 (-3.2 to +0.0) |
| Claude Haiku 5.5 | **9.4 % (4.3 to 13.7)** | 6 % (2 to 8) | 13 % (6 to 21) | -1.7 (-5.5 to +1.4) |

## The exam: every brain against the same opponent

Sixteen chases against the fixed rules, eight in each role, in version 4 of the 12 m Quad, both robots under `wct_moves_robust_s2`. Everybody has the
same opponent and the same starts here, so the results of all brains can be laid side by side. [Their cards](../LEADERBOARD.md#the-brains-cards) show them as
scores ([what they mean](SCORING.md#the-card)):

| brain | overall | chase | run | caught | average chase time | escaped | average time free | own falls | time for an answer | free longer than the rules by |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | **62** | 29 | 95 | 6 of 8 | 21.4 s | 5 of 8 | 28.5 s | 1 | 61.7 s | +7.1 s, p = 0.08 |
| Qwen4-35B-A3B | **59** | 29 | 89 | 7 of 8 | 21.2 s | 2 of 8 | 26.7 s | 0 | 8.6 s | +5.5 s, p = 0.16 |
| Claude Sonnet 5.5 | **57** | 20 | 94 | 3 of 8 | 23.9 s | 3 of 8 | 28.1 s | 4 | 3.8 s | +4.2 s, p = 0.25 |
| Claude Haiku 5.5 | **56** | 23 | 88 | 5 of 8 | 23.1 s | 2 of 8 | 26.5 s | 3 | 4.6 s | +3.3 s, p = 0.31 |
| Gemini 4 Neon | **55** | 32 | 78 | 7 of 8 | 20.3 s | 0 of 8 | 23.3 s | 1 | 17.0 s | +3.0 s, p = 0.30 |
| Claude Opus 5.5 | **53** | 20 | 86 | 4 of 8 | 24.0 s | 3 of 8 | 25.8 s | 1 | 6.0 s | +1.7 s, p = 0.56 |
| Fixed rules | **50** | 28 | 72 | 6 of 8 | 21.7 s | 2 of 8 | 21.7 s | 0 | – | – |
| gpt-oss-20b | **41** | 16 | 66 | 4 of 8 | 25.2 s | 2 of 8 | 19.7 s | 1 | 14.9 s | −5.4 s, p = 0.32 |

- **Six of the seven stay free longer than they let the rules, gpt-oss-20b does not, and none of it is proven.** They stay free for 19.7 to 28.5 s on average, the rules for 21.7 s. As chasers they take 20.3 to 25.2 s, the rules
  21.7 s. On eight starts no gap is beyond chance (exact test, the least p is 0.08).
- **The cerebellum costs the brains.** Eight of their eleven own falls are of one kind: the chaser runs at full speed into the middle of the arena, gets onto the low
  platforms there, 0.6 m high, and goes down after 3.3 to 6.9 s (Sonnet 5.5 four times, Haiku 5.5 twice, Qwen3.8-27B once, gpt-oss-20b once). A chaser that fell tags no one, so each costs the whole 30 s.
  A cerebellum that gets up again, or a brain that goes round the middle, would gain at once.
- **None could play live.** A game asks for an answer every 0.5 s of simulated time; the quickest model takes 3.8 s. The simulation waits, so this costs nothing here yet.
- **Asked again from 16 other starts, the open models stand close to the rules.** The three whose weights are open took the exam once more from starts that the board does not use ([the table](../LEADERBOARD.md#the-brains-cards)): Qwen3.8-27B came to 48 in place of 62, Qwen4-35B-A3B came to 52 in place of 59, gpt-oss-20b came to 46 in place of 41. The lead of Qwen3.8-27B, the best of the eight-start exam, is gone (+7.1 s became −1.4 s). Eight starts are too few to order brains by this exam alone: the table below, with every opponent in it, says more.

## Everyone against everyone

[Who beats whom](../LEADERBOARD.md#who-beats-whom) is one table for the models of all makers: every pair plays 16 chases in version 4 of the 12 m Quad, both robots
under `wct_moves_robust_s2`. All 28 pairs have met.

- **The order so far**, as ratings fitted to all pairs at once ([Scoring](SCORING.md#everyone-against-everyone)): Gemini 4 Neon +3.4 s, Claude Opus 5.5 +2.3 s, Claude Sonnet 5.5 +1.0 s, Qwen3.8-27B +0.6 s, Qwen4-35B-A3B +0.0 s, Claude Haiku 5.5 −1.0 s, Fixed rules −2.4 s, gpt-oss-20b −3.8 s.
- **Who is first is open.** All pairs met from the same eight starts. Drawn again ([how](SCORING.md#everyone-against-everyone)), Gemini 4 Neon leads 88 % of the draws, Claude Opus 5.5 12 %, Qwen3.8-27B 0 %. Of Gemini 4 Neon and Claude Opus 5.5 the middle 95 % of the ratings lie above the average, of gpt-oss-20b below it; the others are not told apart from it.
- **Two of the 28 pairs are beyond p = 0.05.** Gemini 4 Neon stays free 8.9 s longer than gpt-oss-20b (p = 0.031); Claude Opus 5.5 stays free 9.1 s longer than gpt-oss-20b (p = 0.031). The others are within chance, and so may some of these be: among 28 pairs chance alone makes about one look like that.
- **What the models add is evading, not chasing.** Each role for itself ([two tables](../LEADERBOARD.md#chasing-and-evading-apart)): as chaser only Gemini 4 Neon does better than the fixed rules, +2.7 s against +0.9 s. As evaders all seven do, six of them by 3.2 to 5.4 s and gpt-oss-20b by 0.4 s. The rules go straight for the other robot and flee to where their lead is greatest.
- **Falls decide much of it.** In 87 of these 448 games a robot fell: Haiku 5.5's in 26 of 112, Sonnet 5.5's in 25 of 112, Qwen4-35B-A3B's in 12 of 112, gpt-oss-20b's in 10 of 112, Qwen3.8-27B's in 5 of 112, Gemini 4 Neon's in 4 of 112, Opus 5.5's in 2 of 112, that of the fixed rules in 3 of 112.
  56 of them are the chaser's on the low platforms in the middle ([above](#the-exam-every-brain-against-the-same-opponent)). That is a weakness of the robot, for from the same start different brains go
  down at the same spot in the same tenth of a second, Sonnet 5.5, Qwen3.8-27B, Qwen4-35B-A3B and gpt-oss-20b alike from start 4 after 3.3 s; but a brain can keep out of it:
  Gemini 4 Neon in 56 chases and Claude Opus 5.5 in 56 chases never went down there.
- **Some change their mind more than others.** As chaser gpt-oss-20b moves its goal by more than 3 m from one answer to the next in 20 % of its turns and Qwen4-35B-A3B in 14 %; the other models do so in at most 5 %, and the fixed rules never.
- **Not a ladder.** One of the 56 triples that have all met goes round in a circle: the fixed rules beat gpt-oss-20b, gpt-oss-20b beats Haiku 5.5 and Haiku 5.5 beats the fixed rules. With gaps this close to chance some circles are to be expected.

Every game can be watched from above on the [project page](https://frank-zy-dou.github.io/projects/RobotWCT/#leaderboard).

## Results: brains

Anthropic's Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 as brains, every model at medium effort, in a round robin: every
pair plays both roles on the same 8 starts, 48 games of 30 s. The match was played twice, with the same brains on the same
starts and another cerebellum: match 1 under `wct_moves_robust_s2` ([`policy/`](../policy)), match 2 under
`wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4)).

> [!WARNING]
> Both matches were played in version 3 of the arena, which is not the real one in one respect that matters. It had
> the Sisters, two beams at the west edge, at 1.60 m instead of 1.10 m, so the chaser could walk from the Starter Plate
> round the west and under them into the arena; a robot passed where a real Sister stands in 20 and 25 of the 48 games.
> The matches stand as played and replay exactly ([Arenas](ARENAS.md)). In version 4 the three have met again:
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
  <a href="../media/benchmark_wct_g34.mp4?raw=1"><img src="../media/tag_g34_t18.80s.jpg" width="880" alt="Close view of the tag: the red robot reaches the blue robot"></a>
</p>

## Results: cerebellums

Three low-level controllers under one brain: the fixed rules steer both robots, and each robot runs under its own
cerebellum. A round robin in version 4 of the arena, every pair both ways on the same 8 starts: 48 games of 30 s,
no model involved.

| cerebellum | margin | caught, as chaser | average chase time | escaped, as evader | average time free | own falls |
|---|---|---|---|---|---|---|
| `wct_walls_clean_s4` ([`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4/MODEL_CARD.md)) | +10.2 s | 12 of 16 | 17.6 s | 11 of 16 | 27.8 s | 0 |
| `wct_moves_robust_s2` ([`policy/`](../policy/MODEL_CARD.md)) | +7.7 s | 11 of 16 | 19.8 s | 12 of 16 | 27.5 s | 1 |
| Super Visual Mimic's released policy | -17.9 s | 0 of 16 | 30.0 s | 2 of 16 | 12.1 s | 27 |

The two policies trained for this arena are level: 4 evasions to 3 against each other, and 0.6 s between their times free
(p = 0.75). The released policy fell in 27 of its 32 games, in all 16 in which it chased: the way out of the court leads
north along the west edge, and this policy, which does not turn on the spot, falls where it comes near the wall. The
games are in [`records/cerebellums_fixed_rules_quad12`](../records/cerebellums_fixed_rules_quad12) and replay exactly;
each cerebellum alone under the reference brain, 64 games without walls and 64 with them, is on the
[leaderboard](../LEADERBOARD.md#cerebellums). In version 3, where the chaser came from the Starter Plate, the same round
robin gave margins of +4.4 s for `wct_walls_clean_s4`, +0.9 s for `wct_moves_robust_s2` and -5.3 s for the released policy
([`records/cerebellums_fixed_rules`](../records/cerebellums_fixed_rules)).
