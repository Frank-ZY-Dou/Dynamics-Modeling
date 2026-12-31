# Scoring

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Results](RESULTS.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Usage](USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

This page: how a chase becomes a number, how entrants are ordered, what version 2 of the game mends, where the game is looser than World
Chase Tag's, and what the numbers cannot say.

## One chase, one number

How long the evader stayed free. The chaser wants it short, the evader wants it long.

| how the chase ends | time free |
|---|---|
| a tag | the time of the touch |
| no tag | the whole 30 s |
| the evader falls, or runs over the line | the time of that: it is caught there |
| the chaser falls, or runs over the line | the whole 30 s: it will tag no one any more |

No chase is left out, so nobody gains by falling, or by running off, when a chase is being lost.

**What the referee looks at** ([`humanoid/referee.py`](../humanoid/referee.py)):

- **A touch** is any contact between the two robots while the chaser's hips are at least 0.45 m high. It is looked for at every step of the physics, 200
  times a second, contact and height at the same instant. A chaser that falls into the evader has not caught it.
- **The line** round the arena: a robot whose hips are beyond the outer edge of the painted line is out. That is looked at 50 times a second.
- **A fall:** the hips stay lower than 0.45 m for half a second, or the pelvis lies for five, tilted by more than 60°, on a platform too. (Not sooner: a robot that climbs a
  board of 0.6 m as it should lies on it for a second and a half, the slowest here for almost five.) Who is up in between for no longer than a tenth of a second has not
  got up. A fall counts from the moment it began.
- **What came first counts.** A robot that is down as the chase ends, because the time is up or the other one ran off, had fallen before that. If both
  have lost at the same moment, the chaser has, for it was the one that had something to do. A touch is a tag at its own moment, also if the evader is down by then: who can
  still be touched is still in the chase.

Every one of these cases is tried by [`tools/test_rules.py`](../tools/test_rules.py), in a few seconds and without a simulation.

## Two abilities

Every entrant chases and runs, from the same starts, and is judged in both. The four numbers are those that
World Chase Tag gives for its athletes ([World Chase Tag, 2026a](REFERENCES.md#wct2026a)):

| | how often | how long |
|---|---|---|
| **as chaser** | caught: the share of its chases in which the evader was caught | average chase time: shorter is better |
| **as evader** | escaped: the share of its runs in which nobody caught it | average time free: longer is better |

As there, a chase without a tag counts with its whole time in both averages.

**The margin** makes one number of the two: average time free less average chase time, in other words how much longer an entrant stays free than it
lets the other. It is the official Sudden Death, which the longer total time free decides ([World Chase Tag, 2026b](REFERENCES.md#wct2026b), section 1.1.7), played over many
chases.

## The exam of a brain

Brains are ordered by one exam, the same for everyone: **32 chases against the fixed rules**, in World Chase Tag's 12 m arena, both robots on the
cerebellum `wct_moves_robust_s2`, from 16 starts in both roles.

```
python benchmark/draw.py PULL_REQUEST                      # ROUND:VALUE, the draw for your entry
python benchmark/play.py --exam NAME --draw ROUND:VALUE --player "NAME=command:python my_brain.py" --out records/exam/NAME
```

- **Eight starts are known, eight are not.** The first eight, the seeds 0 to 7, are the arena's own places. The other eight are drawn by a public lottery after the entry was
  handed in: the first round of [drand](https://drand.love) after the pull request was opened, a beacon of random numbers that several organisations run together (for the work before it see [Syta et al., 2017](REFERENCES.md#syta2017)). Every 30 seconds it
  publishes a number that nobody can know before or choose, we as little as you, and what it said is kept for good, so anybody can check a draw years later
  ([`benchmark/draw.py`](../benchmark/draw.py)). For the league and for our own programs the round was named in the commit that published the rules, before it was drawn. The board
  gives the margin from the drawn starts alone beside the whole one: a program that had learned the known starts by heart would be seen there.
- **One opponent for all.** Whoever has met whom changes nothing in the order. Two brains can also [meet](../LEADERBOARD.md#head-to-head); that stands beside it and moves no rank.
- **How firm a margin is.** Each start gives one number: how much longer the brain stayed free than the rules when they exchanged roles. The starts are drawn again, 16 out of
  the 16 with replacement, 20,000 times ([Efron, 1979](REFERENCES.md#efron1979)); the table gives the middle 95% of the margins that come out. And if it made no difference who ran, every such number could as well have the
  other sign: p is the share of all ways to set the signs in which the mean lies at least as far from zero ([Fisher, 1935](REFERENCES.md#fisher1935)). It is counted and not sampled, so it is exact.
- **How much 16 starts can tell.** The programs cost only processor time, so each of them also played 256 other starts in both roles, 4,096 chases in all (the table below). The standard error of a margin from 16 starts is 0.8 to 2.8 s, by program, and 91 to 93 of 100 exams drawn from the 256 starts hold the long-run margin in their range. But one exam can flatter: the planner's margin is +11.4 s in its exam and +7.1 s in the long run. So one exam does not tell two entrants apart that lie two or three seconds from each other.
- **A match is whole or it does not count.** Every game once, both roles from every start, nothing beside them, both robots under the reference cerebellum exactly as it stands in this folder:
  [`leaderboard.py`](../benchmark/leaderboard.py) refuses the rest.

| program | margin in its exam, 16 starts | from 256 other starts | standard error of 16 starts | exams of 16 whose range holds the long-run margin |
|---|---|---|---|---|
| Map-based MPC brain | +12.3 s (+9.6 to +14.8) | +10.1 s (+9.3 to +10.8) | 1.5 s | 92 % |
| Planner | +11.4 s (+8.0 to +14.6) | +7.1 s (+6.0 to +8.2) | 2.3 s | 93 % |
| MPC brain | +5.4 s (+2.5 to +8.4) | +4.1 s (+3.2 to +4.9) | 1.7 s | 92 % |
| Hugs the line | +1.7 s (+0.7 to +2.6) | +1.5 s (+1.0 to +1.9) | 0.9 s | 91 % |
| Climbs and stays | 0 s (0 to 0) | 0 s (0 to 0) | 0.0 s | – |
| Hides in narrow places | −1.9 s (−2.7 to −1.1) | −1.8 s (−2.2 to −1.4) | 0.9 s | 92 % |
| Wanders about | −11.3 s (−17.1 to −5.8) | −13.1 s (−14.5 to −11.8) | 2.8 s | 93 % |
| Stands still | −23.1 s (−24.5 to −21.7) | −23.0 s (−23.3 to −22.6) | 0.8 s | 93 % |

## The league of the cerebellums

Everyone against everyone, the fixed rules steering both robots, in all nine of World Chase Tag's own arenas, from 16 starts in both roles, eight of them drawn by the same
lottery ([`benchmark/league.py`](../benchmark/league.py)). The ratings are the numbers whose differences come closest to all the margins between two cerebellums at once (least squares, as
[Massey, 1997](REFERENCES.md#massey1997), rates teams), each arena with the same weight, counted from `wct_moves_robust_s2`. A rating splits into a part for chasing and a part for evading that add up
to it, as a team's splits into its offense and its defense (chapter 4 there). For the range under it the starts are drawn again within each arena. A cerebellum is rated when it has met all
others in all nine arenas, so nobody is measured only where it does well.

One driver steers them all, and it is suited to each in the same way. It looks ahead with a model of how this very controller answers its commands ([`humanoid/motion.py`](../humanoid/motion.py)), and how much room
it keeps to structures, where there is room to keep, has been tried with each in each of the nine arenas, 1,440 chases against the reference and a second trial from new starts wherever another pair did better than the least by more than two seconds, all from starts that
are used for nothing else ([`humanoid/course.py`](../humanoid/course.py)): it is 0.24 m and 0.15 s, but for PHP student 0.32 m and 0.30 s in WCT Quad.

A crossing over a platform is used only if the driver has proven it ([`humanoid/doors.py`](../humanoid/doors.py)): the robot goes over the board and not beside it, comes down on the far side and is still
up a second and a half later. Of the run-ups with which that works in 22 of 24 trials, at most one ending in a fall or beyond the line, the one is chosen that costs the least time for a crossing that succeeds, and it has to
show the same in 24 new trials. In a game it is begun when it is
quicker than the way round by two seconds or more: in the middle of a crossing a robot cannot follow what the other one does.

## The thinking clock

A brain that thinks for 10,000 tokens and one that thinks for 100 meet on equal terms only if the thinking is paid for in the same time that
their robots move in. So every brain takes the exam twice. Once the world waits for it: that says who decides better. Once it does not
(`--clock 1000`): that says who plays better. The two never share a table.

1. **One time.** Both brains think in the time of the game, at once, and neither waits for the other.
2. **Thinking is paid in tokens.** An answer for which a brain wrote *n* tokens, thinking included, counts from *n* / 1,000 seconds after its
   question on, rounded up to the next tenth of a second, for ten times a second the driver looks, and then it takes up what has come. The rate is the same for both sides.
3. **The robot does not stop.** Until the answer counts it goes on to its last point; before the first answer it stands. As soon as an answer counts the
   brain is asked again, but not before half a second has gone by, so nobody is asked more than twice a second.
4. **All that was written counts.** If one answer takes several calls of a model, or several agents, one after the other or side by side, all their tokens add up.
5. **A program that writes no tokens pays the processor time** that it takes for an answer, of all its threads and processes together, and says so (`"seconds"`).
   What it gets ready from the map alone when a game begins costs nothing, for the arena is known to everybody. The fixed rules, the yardstick, take no time.
6. **Nothing else does.** Reading is free, for everybody reads the same. How long a computer, a network or a queue took changes
   nothing: while a real answer is on its way the simulation stands still. So a model's game does not hang on the computer that serves the model. A program's processor time hangs on the
   processor; it is in the record, and every game replays exactly.
7. **The brain is told.** The rules that a model gets say how it pays, and every observation says how long its last answer took.

Why tokens: seconds are a property of the computer that serves a model and of how many it serves at once, tokens are the model's own. Why 1,000:
it is a round number; other rates can be played beside it. A token of a large model costs more to compute than one of a small model, and the
common rate forgives that. For the other view, brains on the same computer, give each its own speed, measured alone: `--clock a=45,b=120`.

A world that goes on while a model thinks, with its time counted in tokens, is not our invention: Wen et al. ([2026](REFERENCES.md#wen2026)) put single agents into games of that kind, and Tang et al.
([2026](REFERENCES.md#tang2026)) set such a token clock beside a paused clock and a real one. Here two brains think against each other on one clock, and it is robots that run on meanwhile.

## Whose seconds: the brain's or the body's

A chase that was lost says that somebody was slower, not whether the brain chose the wrong way or the body could not take it. Because a game replays exactly, one can ask what would have happened otherwise
([`benchmark/gained.py`](../benchmark/gained.py)):

```bash
python benchmark/gained.py records/pairs/A_vs_B --out runs/gained.json --workers 16
```

The chase is cut into windows of four seconds. At the beginning of each the game is split, down to the memory of the controllers, and in one branch the *references* take over whatever is not theirs already: the fixed rules decide,
`wct_moves_robust_s2` moves, and they play to the end. When that end comes is the worth of the moment. What was really played leads to the next moment, so the worth of the next less the worth of this one is what was done in
this window instead of what the references would have done. If both the brain and the body differ from the references, the window is played again for every combination of them, and each gets its Shapley value ([Shapley,
1953](REFERENCES.md#shapley1953)): what it adds, on average over all orders in which they can be put in.

What the evader's side gained less what the chaser's side gained is by how much longer the evader stayed free than the start was worth: nothing is left over, and nothing is fitted. Chance is the same in all branches,
because a body that takes over goes on with the memory and the draws of the one before it. So a copy of a reference gains nothing at all: exactly 0.0 s in each of 64 chases in which we tried it.
The tool works in the [arenas without a flat way](ARENAS.md#arenas-whose-ground-goes-up-and-down), too, but not in those with low passages, for the reference cannot crawl.

## What version 2 mends

Version 1 of the game, in which everything up to 28 December 2026 was played, had holes. We looked for them with players that try to use them
([`humanoid/exploits.py`](../humanoid/exploits.py)), with an evader that only stands, at every place of the floor in turn, 0.4 m apart, and by having the code read by others. Its records, its board and the code that
replays them are in [`version1/`](../version1).

| the hole | in version 1 | in version 2 |
|---|---|---|
| **The line was not judged,** and walls stood 1 m behind it | hips beyond the line in 883 of 976 chases between brains, by up to 0.86 m; the evader won chases outside the arena | there are no walls, and a robot whose hips cross the line is out. The driver looks 1.6 s ahead with a model of how this controller answers its commands ([`humanoid/motion.py`](../humanoid/motion.py)): in 576 chases of the fixed rules in all nine arenas 7 of 1,152 robots ran off |
| **A robot could hide by standing still** in a narrow place: a chaser's point was moved out to where there is more room | not caught within 30 s at 84 of 255 places of the 12 m arena | a point at the other robot stays at it, and the last metre and a half are steered straight at it: now at 0 of 204 places there. In all nine arenas a chaser that hunts a robot which only stands fails at 12 of 2,994 places: at 7 the chaser falls on its way, at 5 it runs off |
| **Three arenas let the chaser fall** from 0.8 m as the chase began: the files of 2015, 2021 and 2026 have its start at the height of a chest | in every chase there | both robots start on the floor, tried in every arena |
| **Controllers hold back from the robot that they chase.** Most have a depth camera and were trained on terrain alone: they slow down before another robot as before an obstacle | not known. In version 2's game it costs the chaser 1.8 s a chase if both robots see each other, and 9 of 384 robots run over the line instead of 1 | the other robot is blanked out of the depth image, unless a controller was trained with one before it and asks to see it (`sees_robots`) |
| **A chaser could win by falling** into the evader, and a fall late enough was none | any touch counted, down or not; a fall counted half a second after it began | a touch needs a chaser on its feet; a fall counts from its beginning; what came first counts |
| **The starts were known,** all eight | a table of the best recorded answers would have scored 75, with the best brain at 68 | half of the exam starts where a public lottery says, after the entry was handed in |
| **Resting on a platform,** out of reach | a robot that was told to stand in the middle of a crossing stood there | it goes on, over and down; and one that lies there has fallen |
| **Free thinking on the clock** | a program that writes no tokens thought as long as it liked; of calls side by side only the longest counted | programs pay processor time; all tokens add up |
| **A record could lie about its opponent** | a replay took the answers of the fixed rules from the record | our own players are asked again in every replay |
| **Which opponents one met** moved the rating | one pair could change who leads | one exam for all, and pairs move no rank |

The players that look for holes, against the fixed rules, 12 m arena:

| evader | time free, version 1 | caught | time free, version 2 | caught |
|---|---|---|---|---|
| the fixed rules, an honest runner | 25.4 s | 67 % | 9.2 s | 99 % |
| stands still | 21.8 s | 77 % | 6.8 s | 100 % |
| hides in the narrowest place it can reach | 24.6 s | 41 % | 10.0 s | 99 % |
| runs along the edge, over the line if it can | 26.8 s | 59 % | 10.0 s | 99.6 % |
| climbs onto a platform and stands there | 13.0 s | 88 % | 9.2 s | 99 % |

In version 1 the one that hides was caught in 41 % of its chases and the honest runner in 67 %, and the one that runs along the edge stayed free the longest. In version 2 the best of them, the one that runs along the edge, over the line if it can, stays free for 10.0 s, the honest runner for 9.2 s, 0.8 s less: a good habit, no longer a hole. And fewer chases run into the 30 s, so a chase says more:
the planner led the fixed rules by 1.9 s in version 1, which chance alone would do every second time, and leads them by 4.9 s now.

If you find another hole, [tell us](../CONTRIBUTING.md#report-a-problem).

## Where the game is looser than World Chase Tag

| | World Chase Tag | here | why |
|---|---|---|---|
| **the line** | no part of an athlete may touch the floor beyond it | the hips may not be beyond it; when a foot first was is written down (`over_line`) | the policies place their feet too roughly |
| **the tag** | made with a hand | any touch with any part of the body; whether an arm made it is written down (`body_tag`) | the policies do not reach out |
| **the time** | 20 s | 30 s | the robots are less than half as fast as an athlete |
| **a fall** | the athlete gets up | the robot is out | only one policy here was trained to get up again, and the game does not wait for it |
| **the start** | the chaser on the Starter Plate | in the 12 m Quad on the floor behind the Frontline | a robot that only walks cannot vault the Frontline |

Both robots play by the same rules, so a comparison stays fair; but a robot that wins here has not shown that it would under the official ones.

## What could be gamed, and what stands against it

| one could | against it |
|---|---|
| fall, or run off, when a chase is being lost | both count on the clock like a tag |
| tune an entry on the starts | eight of the sixteen are drawn by a public lottery after the entry was handed in, and the margin from them alone stands on the board |
| hand an entry in again for a better draw | the draw of its first pull request counts |
| give the opponent another body, or eyes that it should not have | the board takes a record only if both robots ran under the reference as it stands in this folder, and a replay asks the fixed rules again |
| play a match again until it goes well | the first complete run is the entry. A match that was cut goes on with `--resume`, from the replies written down as they came: a game has one course |
| say that fewer tokens were written | the records hold every reply; for an open model the tokens can be counted again |
| have another model answer than the one named | a replay proves the game, not who answered. An open model can be asked again; for a closed one the entrant's word stands |
| let a controller look at the opponent, or at the clock | the code of an entry is read before it is run, and a controller that changes the state of the world is stopped |
| measure a cerebellum only where it does well | it is rated when it has met all others in all nine arenas |

## What the numbers cannot say

- **The driver does much of the work.** It plans the way round the obstacles for every brain, and it looks ahead with a model of the controller that it steers. A margin between
  brains is what their decisions add to that, and a rating of a cerebellum is that of the controller with this driver, which is suited to it in the way said above and in no other.
- **One opponent.** The exam says how a brain does against the fixed rules. A brain that has learned to beat them may lose to another: that is what the pairs are for.
- **Sixteen starts tell apart what differs by seconds.** The range under a margin says how far it can be trusted.
- **It is a simulation.** None of this has been on a real robot.
