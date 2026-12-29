# Scoring (version 1 of the game)

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Results](RESULTS.md) &nbsp;·&nbsp; [Arenas](../../docs/ARENAS.md) &nbsp;·&nbsp; [Usage](../../docs/USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: how a chase becomes a number, how entrants are ordered, how the board is checked, where the game is looser than World
Chase Tag's, and what the numbers cannot say yet.

## One chase, one number

How long the evader stayed free. The chaser wants it short, the evader wants it long.

| how the chase ends | time free |
|---|---|
| a tag | the time of the tag |
| no tag | the whole 30 s |
| the evader falls | the time of its fall: the game ends there |
| the chaser falls | the whole 30 s: it will tag no one any more |

No chase is left out, so nobody gains by falling when a chase is being lost. (Until 2026-12-23 a game between brains that ended in a
fall counted for neither side.)

## Two abilities

Every entrant chases and runs, on the same starts, and is judged in both. The four numbers are those that
World Chase Tag gives for its athletes ([World Chase Tag, 2026a](../../docs/REFERENCES.md#wct2026a)):

| | how often | how long |
|---|---|---|
| **as chaser** | caught: the share of its chases in which the evader was caught | average chase time: shorter is better |
| **as evader** | escaped: the share of its runs in which nobody caught it | average time free: longer is better |

As there, a chase without a tag counts with its whole time in both averages. Both columns are needed: the rate alone takes a tag
after 5 s and one after 25 s for the same, the time alone takes an evader that is always caught at the last moment for one that
gets away.

A short chase may only mean a weak evader. So nobody is judged by whom it happened to meet:

- **The same starts, the roles exchanged.** Two entrants meet in 16 chases, 8 starts in both roles: as many as an official match
  has. If the one is a weak evader, the other catches it soon and then runs from it for long.
- **The same opponents for everyone.** On [the human scale](../benchmark/README.md#the-human-scale) every entrant plays the same stand-in for an
  athlete, at 15 speeds from standing still to full pace. Catching one who stands still is worth next to nothing there.

## The order

**The margin** makes one number of the two abilities: average time free less average chase time, in other words how much longer an
entrant stays free than it lets the others. Entrants of a match are ordered by it. It is the official Sudden Death, which the longer
total time free decides ([World Chase Tag, 2026b](../../docs/REFERENCES.md#wct2026b), section 1.1.7), played over many chases. The count goes beside it:
**evasion difference**, evasions made less evasions allowed, by which World Chase Tag orders teams that are level in a group (section 8.3.1).
Scored as an official match of 16 chases, an evasion is a point, and at equal points the longer total time free wins.

**Is a difference more than chance?** Each start gives one number: how much longer the one stayed free than the other when they exchanged roles. If
it made no difference who ran, every such number could as well have the other sign. All ways to set the signs are tried, as in a randomization test ([Fisher, 1935](../../docs/REFERENCES.md#fisher1935)), and p is the
share in which the mean lies at least as far from zero ([`benchmark/scoring.py`](../benchmark/scoring.py)). Unlike an interval drawn from eight starts this is exact,
however few there are. Two entrants are called level when p is above 0.05.

## Everyone against everyone

[Who beats whom](../LEADERBOARD.md#who-beats-whom) is one table for all brains: the row plays the column in 16 chases, 8 starts with the
roles exchanged, in the present version of the 12 m Quad, both robots on the same cerebellum.

- **A cell** is the margin of that pair in seconds: how much longer the brain of the row stayed free than it let the other. Above zero the
  row wins. Bold: p is at most 0.05 by the exact test above. Every pair is tested for itself, so chance alone makes about one cell in twenty bold,
  one or two in a table of 28 pairs: a single bold cell is a hint, not a proof. Eight starts cannot say more: the least p they can give is 2/256.
- **The rating** makes one number of a row. The ratings are chosen so that their differences come as close as they can to all the
  margins at once, by least squares ([Massey, 1997](../../docs/REFERENCES.md#massey1997), chapter 4). The fixed rules stand at 0, so a rating says how many seconds
  longer a brain is expected to stay free from the same opponents than the rules would, and it does not drift when strong or weak brains enter. Of two brains 3 s apart, the better
  is expected to stay free 3 s longer than the other. While cells are open, a plain average would reward whoever happened to meet weak opponents first; the rating allows for that
  ([`ratings()`](../benchmark/scoring.py)).
- **Who is rated.** An entrant is rated once it has met three others. Until then the table shows its pairs, "not yet" stands in place of its rating, and it does
  not move the ratings of the others. One pair says how well a brain does against one opponent, and some brains have been trained against that very opponent.
- **How firm a rating is.** All pairs meet from the same eight starts, so the ratings hang on which eight these are. The starts are drawn again, eight out of
  the eight with replacement, the same draw for every pair, and every draw gives new ratings; all 6,435 draws there are are counted, each with its
  probability. The table gives the middle 95 % of them under every rating, and the share of the draws in which an entrant comes first
  ([`spread()`](../benchmark/scoring.py)). The cerebellums meet in nine arenas, and there the starts are drawn again within each arena. Two entrants whose ranges overlap widely are not told apart yet. With eight starts such a range is rough itself, and rather too narrow.
- **Chasing and evading, apart.** Every pair plays 8 chases in each role, so each role has [a table of its own](../LEADERBOARD.md#chasing-and-evading-apart): how many seconds the
  brain of the row takes to catch that of the column, and, the same chases seen from the other side, how many it stays free from it. The rating splits in the same way, by least
  squares again, into a part for chasing and a part for evading, as a team's rating splits into its offense and its defense ([Massey, 1997](../../docs/REFERENCES.md#massey1997), chapter 4): how
  much sooner a brain catches, and how much longer it stays free, than the fixed rules would against the same opponents. The two add up to the rating
  ([`abilities()`](../benchmark/scoring.py)). Nobody meets itself, so the plain averages beside them are over different opponents; the split allows for that.
- **Won by the clock, not by the count.** Two brains can share their escapes and still differ by seconds, and now and then the count and the clock
  name different winners. The table goes by the clock, as the cards and every ranking here do; the escapes stand beside it, pair by pair.

World Chase Tag does not rank its athletes one by one; its teams have an Elo rating. With only 16 chases a pair, seconds say more than wins.

## The card

Every brain that has taken the exam, the 16 chases against the fixed rules, has a card with scores from 0 to 100. Everyone meets the same
opponent there from the same starts, so the cards can be laid side by side. The cerebellums have cards of their own, [below](#the-cerebellums-card).

| score | what it is | 0 | 100 |
|---|---|---|---|
| **chase** | the share of the 30 s it saves as chaser: 1 − average chase time / 30 s | catches nobody | would tag at once |
| **run** | the share of the 30 s it stays free as evader: average time free / 30 s | caught at once | never caught |
| **overall** | the mean of the two | | |
| **thinking speed** | the speed of a live game that its median answer reaches: 0.5 s, the time between two answers, over the time it takes | far too slow to play live | answers within 0.5 s |
| **valid answers** | the share of its turns with an answer that can be read | none | all |
| **on its feet** | the share of its chases in which its own robot did not fall | fell in every one | never fell |

- **Overall orders the brains as the margin does**: it is 50 plus the margin as a share of the clock, 50 points for 30 s. The fixed rules
  meet themselves, so they have 50 by construction, and a brain above 50 is better than they are.
- **Nothing is hidden in the overall.** Thinking speed, valid answers and falls stand beside it: what they cost on the clock is in chase and run
  already.
- **Mind the low end.** An evader that only stands still gets 42 for its run, because the chaser needs 12.7 s to reach it on average. The fixed
  rules get 28 and 72, the marks on the bars.
- **Eight starts are few.** Cards that lie 10 or even 20 points apart are not settled: from [other starts](#how-the-board-is-checked) seven open models scored 41 to 52
  in place of 38 to 62. The exact test beside the matches says what is settled.

### The cerebellum's card

The same exam with the layers exchanged: the fixed rules steer both robots, and every cerebellum meets the reference cerebellum, `wct_moves_robust_s2`, which
has 50 by construction. Chase, run, overall and on its feet are the scores above. In place of a brain's thinking and answers stand:

| score | what it is |
|---|---|
| **inside the line** | the share of its games in that match, both roles and all opponents, in which its robot never stepped over the arena's boundary, as World Chase Tag asks |
| **human scale** | its score on [the human scale](../benchmark/README.md#the-human-scale) under the fixed rules, over all arenas: 0 stands still, 100 is an athlete at full pace |

`python benchmark/leaderboard.py --cards cards.json` writes the numbers (`--layer cerebellums` for the others), [`render/cards.py`](../../render/cards.py) draws the pictures.
The robot on a card wears the colour its entrant has on the board, in a stride it took in one of its own recorded games.

## The thinking clock

A brain that thinks for 10,000 tokens and one that thinks for 100 meet on equal terms only if the thinking is paid for in the same time that
their robots move in. So every brain takes the exam twice. Once the world waits for it: that says who decides better. Once it does not
(`--clock 1000`): that says who plays better. The two never share a table ([the second](../LEADERBOARD.md#on-the-thinking-clock)).

<p align="center">
  <img src="thinking_clock.png" width="900" alt="Time line of a chase of 14 seconds. The chaser, the fixed rules, answers every half second. The evader, gpt-oss-20b, writes 676, 1,489, 235, 1,152, 5,280, 996 and 4,805 tokens and is caught while it is still at the last answer.">
</p>
<p align="center"><sub>A recorded game, <a href="../records/clock1000/gptoss_vs_rules">game 9 of this match</a>. Pale: a brain is at its answer, for as long as the tokens take. Dark line: the answer begins to count. The
robots run on all the while: gpt-oss-20b is caught before its last answer is there.</sub></p>

**The rule.**

1. **One time.** Both brains think in the time of the game, at once, and neither waits for the other.
2. **Thinking is paid in tokens.** An answer for which a brain wrote *n* tokens, thinking included, counts from *n* / 1,000 seconds after its
   question on. The rate is the same for both sides.
3. **The robot does not stop.** Until the answer counts it goes on to its last point; before the first answer it stands. At the first half
   second after that its brain is asked again, so nobody is asked more than twice a second.
4. **All that was written counts.** If one answer takes several calls of a model, or several agents, calls one after the other add up, and of
   calls side by side the longest line of them counts.
5. **Nothing else does.** Reading is free, for everybody reads the same. The seconds that a computer, a network or a queue took change
   nothing: while a real answer is on its way the simulation stands still. So a game comes out the same on every computer, and replays exactly.
6. **The brain is told.** The rules that a model gets say how it pays, and every observation says how long its last answer took. It may think
   less, or aim at where the robots will be.
7. **A program that writes no tokens pays nothing** and says so (`"tokens": 0`). Its entry says how long one decision takes it on one core.

Why tokens: seconds are a property of the computer that serves a model and of how many it serves at once, tokens are the model's own. Why 1,000:
it is a round number; other rates can be played beside it. A token of a large model costs more to compute than one of a small model, and the
common rate forgives that. For the other view, brains on the same computer, give each its own speed, measured alone: `--clock a=45,b=120`.

A world that goes on while a model thinks, with its time counted in tokens, is not our invention: Wen et al. ([2026](../../docs/REFERENCES.md#wen2026)) put single agents into games of that kind, and Tang et al.
([2026](../../docs/REFERENCES.md#tang2026)) set such a token clock beside a paused clock and a real one. Here two brains think against each other on one clock, and it is robots that run on meanwhile.

What thinking costs is known from players that are made to answer late, the fixed rules with a delay: four seconds cost the chaser 3.8 s of a
chase and the evader 5.3 s.

## How the board is checked

**Counted another way.** The human scale counts games won, and a step of the opponent's speed by its width. Both are choices. The same
games counted by the clock, or with every speed worth the same ([`benchmark/countings.py`](../benchmark/countings.py)), give other numbers and
the same order:

| entrant | won, by speed (published) | won, evenly | clock, by speed | clock, evenly |
|---|---|---|---|---|
| *a jogger, 2.7 m/s* | 72.3 % | 87.9 % | 69.3 % | 83.8 % |
| *a person who only walks, 1.4 m/s* | 36.1 % | 61.9 % | 33.1 % | 54.1 % |
| `wct_moves_robust_s2` | 10.0 % | 21.0 % | 10.0 % | 18.9 % |
| `wct_walls_clean_s4` | 8.3 % | 18.2 % | 9.1 % | 17.4 % |
| Super Visual Mimic's released policy | 0.3 % | -1.9 % | 0.9 % | -2.8 % |

**Started elsewhere.** Everybody knows the board's starts, the seeds 0 to 7. So all nine cerebellums have met again, everyone against everyone, from 16 others in each of World Chase Tag's nine arenas, 10,368 games: from seed
1000 on the evader starts anywhere on the floor that has room, drawn by the seed (`--from-seed 1000`). Two cerebellums in one arena make one difference, 324 in all, and 104 of them have p ≤ 0.05 on the
board. All 104 keep their sign from the other starts, 85 with p ≤ 0.05 again. Of the other 220, 141 keep it. In seven of the nine arenas the same cerebellum comes first again, where 2.6 would be expected if arenas did not matter
(p = 0.003, [`benchmark/arena_leads.py`](../benchmark/arena_leads.py)). (No other p here is corrected for the number of pairs;
[`benchmark/start_checks.py`](../benchmark/start_checks.py) counts them all.) On the human scale
in the 12 m Quad our first two cerebellums, 10.8 % and 5.7 % on the board's starts, are level on fresh ones, 6.7 % and 6.9 %: which of the two is
better is open, whatever their ranks ([the tables](../LEADERBOARD.md#on-starts-that-the-board-does-not-use)).

**And the brains.** The seven models whose weights are open have taken the exam again from 16 such starts, 32 chases each. On the board's eight starts they scored 62, 59, 56, 46, 45, 41 and 38,
from the others 48, 52, 51, 44, 41, 46 and 41, where the fixed rules have 50: Qwen3.8-27B led the rules by 7.1 s and is 1.4 s behind them now. From the board's starts no gap to the rules is beyond
chance; from the others Inkling 2 Mini (p = 0.025), Ministral 3 14B Reasoning (p = 0.002) and Nemotron 3 Nano (p = 0.002) are behind them. Eight starts against one opponent are too few to order
brains; the table of who beats whom, with up to thirteen opponents each, carries more ([the table](../LEADERBOARD.md#the-brains-cards)).

**Measured twice.** Both Qwen models were put on the human scale two times, by different people on different machines, with the same weights and settings. Qwen3.8-27B came to
12.9 % (11.5 to 14.5) and 11.8 % (9.3 to 14.9), Qwen4-35B-A3B to 12.0 % (8.6 to 15.4) and 10.5 % (6.8 to 15.7). A score moves by a point or two from one
run to the next, less than its interval. The first complete run stands on the board, the second in
[`records/human_scale_brains_again`](../records/human_scale_brains_again).

**Played without a thought.** Two programs that know nothing of the game have taken the brains' exam. One stands still and gets 21, the other walks from one random place to
the next and gets 32; neither ever caught anybody, so all of it is time on the run. On the human scale they are at 0.0 % and -0.3 %. What a brain has above that, it has
from what it decides (`--match wander,rules`).

## Where the game is looser than World Chase Tag

| | World Chase Tag | here | why, and what hangs on it |
|---|---|---|---|
| **the line** | an athlete who touches the floor beyond it loses the chase | not judged: walls 1 m behind it hold the robots in | the policies place their feet too roughly. In 1676 of 1840 recorded games a robot stepped over the line, and the line would have decided 825 of them otherwise (45 %) |
| **the tag** | made with a hand | any touch with any part of the body | the policies do not reach out. 425 of 712 tags were made with an arm |
| **the time** | 20 s | 30 s | the robots are less than half as fast as the athlete of the human scale: 1.9 m/s or more in one twentieth of a chase, against 4 m/s |
| **a fall** | the athlete gets up | the robot is out | only one policy here was trained to get up again ([`platforms-getup`](../../docs/USAGE.md#another-cerebellum)), and the game does not wait for it |
| **the start** | the chaser on the Starter Plate | in the 12 m Quad on the floor behind the Frontline | a robot that only walks cannot vault the Frontline |

Both robots play by the same rules, so a comparison stays fair; but a robot that wins here has not shown that it would under the
official ones. Game by game: [`records/strict.json`](../records/strict.json), written by [`benchmark/strict.py`](../benchmark/strict.py), and
[match by match](../LEADERBOARD.md#under-world-chase-tags-stricter-rules).

## What could be gamed, and what stands against it

| one could | against it |
|---|---|
| fall when a chase is being lost | a fall counts on the clock like a tag |
| tune an entry on the eight starts | the rules forbid it, and a rank can be checked on starts drawn after the entry is in: from seed 1000 on the evader starts anywhere on the floor (`--from-seed`) |
| play a match again until it goes well | the first complete run is the entry; one that was played more than once brings every run ([the rules](../../CONTRIBUTING.md#the-rules)) |
| stop in a narrow place: a point closer than 0.6 m to an obstacle moves out to the nearest roomier place, so a chaser that points at you stops there | both brains are told the rule. In 4 of the 976 chases of the table, as it stood on 28 December 2026, a chaser stood so for 3 s or more, once for 13 s ([`benchmark/hiding_places.py`](../benchmark/hiding_places.py)). To mend it would change recorded games: it waits for the next version of the game |
| think for minutes over every answer | allowed, and shown: the board gives the seconds an answer took |
| have another model answer than the one named | a replay proves the game, not who answered. An open model can be asked again; for a closed one the entrant's word stands |

## What the numbers cannot say yet

- **Eight starts are few.** In the 8 m Quad the seeds 0 to 7 stand for 5 places, in version 3 of the 12 m Quad for 7; the others
  differ only in where the evader looks and in the noise of the policy. Intervals drawn over so few starts are rough. The cerebellums have been
  checked on [other starts](#how-the-board-is-checked), of the brains only the seven with open weights, GPT-6.3 Astra (Codex) and the three programs, and most of those starts lie so far from the chaser that nobody can gain much there ([what came of it](RESULTS.md)).
- **A search is a rough instrument.** The language models were put on the human scale by 32 games each in place of 240, against speeds
  that depend on how their games went ([what a search can miss](../benchmark/README.md#the-human-scale)).
- **The table of who beats whom has open cells.** Until a pair has met, the ratings of its brains rest on the opponents they share.
- **The driver does much of the work.** It plans the way round the obstacles for every brain, so different answers often lead along the
  same route.
- **The stand-in is a model of an athlete.** Its legs are those of an excellent runner round obstacles, its mind is a rule.
