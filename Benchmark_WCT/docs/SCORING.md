# Scoring

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Results](RESULTS.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Usage](USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: how a chase becomes a number, how entrants are ordered, how the board is checked, where the game is looser than World
Chase Tag's, and what the numbers cannot say yet.

## One chase, one number

How long the evader stayed free. The chaser wants it short, the evader wants it long.

| how the chase ends | time free |
|---|---|
| a tag | the time of the tag |
| no tag | the whole 30 s |
| the evader falls | the time of its fall: these robots do not get up again |
| the chaser falls | the whole 30 s: it will tag no one any more |

No chase is left out, so nobody gains by falling when a chase is being lost. (Until 2026-12-23 a game between brains that ended in a
fall counted for neither side.)

## Two abilities

Every entrant chases and runs, on the same starts, and is judged in both. The four numbers are those that
World Chase Tag gives for its athletes ([World Chase Tag, 2026a](REFERENCES.md#wct2026a)):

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
total time free decides ([World Chase Tag, 2026b](REFERENCES.md#wct2026b), section 1.1.7), played over many chases. The count goes beside it:
**evasion difference**, evasions made less evasions allowed, by which World Chase Tag orders teams that are level in a group (section 8.3.1).
Scored as an official match of 16 chases, an evasion is a point, and at equal points the longer total time free wins.

**Is a difference more than chance?** Each start gives one number: how much longer the one stayed free than the other when they exchanged roles. If
it made no difference who ran, every such number could as well have the other sign. All ways to set the signs are tried, as in a randomization test ([Fisher, 1935](REFERENCES.md#fisher1935)), and p is the
share in which the mean lies at least as far from zero ([`benchmark/scoring.py`](../benchmark/scoring.py)). Unlike an interval drawn from eight starts this is exact,
however few there are. Two entrants are called level when p is above 0.05.

World Chase Tag does not rank its athletes one by one; its teams have an Elo rating. A rating needs entrants that have met, if only
through others, and ours fall into groups that have not. Until they do, the human scale is what compares everyone.

## The card

Every brain that has taken the exam, the 16 chases against the fixed rules, has a card with scores from 0 to 100. Everyone meets the same
opponent there from the same starts, so the cards can be laid side by side.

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
- **Eight starts are few.** Cards that lie a few points apart are not settled: the exact test beside the matches says which are.

`python benchmark/leaderboard.py --cards cards.json` writes the numbers, [`render/cards.py`](../render/cards.py) draws the pictures. The robot on a card wears the colour
its brain has on the board, in a stride it took in one of its own recorded games.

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

## Where the game is looser than World Chase Tag

| | World Chase Tag | here | why, and what hangs on it |
|---|---|---|---|
| **the line** | an athlete who touches the floor beyond it loses the chase | not judged: walls 1 m behind it hold the robots in | the policies place their feet too roughly. In 632 of 704 recorded games a robot stepped over the line, and the line would have decided 254 of them otherwise (36 %) |
| **the tag** | made with a hand | any touch with any part of the body | the policies do not reach out. 192 of 274 tags were made with an arm |
| **the time** | 20 s | 30 s | the robots run at about a third of an athlete's speed |
| **a fall** | the athlete gets up | the robot is out | no policy here gets up again |
| **the start** | the chaser on the Starter Plate | in the 12 m Quad on the floor behind the Frontline | a robot that only walks cannot vault the Frontline |

Both robots play by the same rules, so a comparison stays fair; but a robot that wins here has not shown that it would under the
official ones. Game by game: [`records/strict.json`](../records/strict.json), written by [`benchmark/strict.py`](../benchmark/strict.py), and
[match by match](../LEADERBOARD.md#under-world-chase-tags-stricter-rules).

## What could be gamed, and what stands against it

| one could | against it |
|---|---|
| fall when a chase is being lost | a fall counts on the clock like a tag |
| tune an entry on the eight starts | the rules forbid it; so far that is the entrant's word |
| play a match again until it goes well | the first complete run is the entry; one that was played more than once brings every run ([the rules](../CONTRIBUTING.md#the-rules)) |
| think for minutes over every answer | allowed, and shown: the board gives the seconds an answer took |
| have another model answer than the one named | a replay proves the game, not who answered. An open model can be asked again; for a closed one the entrant's word stands |

## What the numbers cannot say yet

- **Eight starts are few.** In the 8 m Quad the seeds 0 to 7 stand for 5 places, in version 3 of the 12 m Quad for 7; the others
  differ only in where the evader looks and in the noise of the policy. Intervals drawn over so few starts are rough.
- **The Claude models have met only in version 3 of the 12 m Quad**, where two beams stood 0.5 m too high ([Arenas](ARENAS.md)).
- **A search is a rough instrument.** The language models were put on the human scale by 32 games each in place of 240, against speeds
  that depend on how their games went ([what a search can miss](../benchmark/README.md#the-human-scale)).
- **Not every brain has met the same opponent.** The Qwen models have played the match against the fixed rules, the Claude and Gemini models have not
  yet. Until they have, their chasing cannot be compared.
- **The driver does much of the work.** It plans the way round the obstacles for every brain, so different answers often lead along the
  same route.
- **The stand-in is a model of an athlete.** Its legs are those of an excellent runner round obstacles, its mind is a rule.
