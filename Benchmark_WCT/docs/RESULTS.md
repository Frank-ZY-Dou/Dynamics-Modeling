# Results

[RobotWCT](../README.md) &nbsp;·&nbsp; [How it works](HOW_IT_WORKS.md) &nbsp;·&nbsp; [Scoring](SCORING.md) &nbsp;·&nbsp; [Arenas](ARENAS.md) &nbsp;·&nbsp; [Usage](USAGE.md) &nbsp;·&nbsp; [Leaderboard](../LEADERBOARD.md)

What version 2 of the game has shown so far. The board is [here](../LEADERBOARD.md); what came of version 1, its models, its human scale and its league, is [there](../version1/docs/RESULTS.md).

## Controllers dodge the robot that they chase

While the game was being mended, one fault would not go away: chasers ran past the evader, and over the line, however much room the driver kept. The forecast of a robot's motion that the driver looks ahead with is good to
0.32 m a second ahead (90 times of 100) as long as the other robot is far. When that one stands within 1.1 m in front of it, it is off by 0.45 to 0.71 m, and on average the robot comes 0.05 to 0.33 m less far than foretold: it sees the other one in its depth
camera, slows down and steps round it. It was trained on terrain, and an opponent is terrain to it. With the other robot taken out of the picture the same forecast is off by 0.06 to 0.44 m there.

What does that cost in a chase? The other robot was taken out of the picture, and nothing else changed. The fixed rules steer both robots, `wct_moves_robust_s2` moves both, 192 starts:

| the other robot is seen by | the evader stays free | caught | robots that ran off |
|---|---|---|---|
| both robots | 11.5 s | 95 % | 9 |
| the chaser alone | 10.9 s | 98 % | 4 |
| the evader alone | 9.6 s | 98 % | 0 |
| neither | 9.6 s | 99 % | 1 |

Start by start, seeing the other one costs 1.8 s a chase (95%: +1.1 to +2.5, p < 0.001) if both robots see and 1.3 s a chase (95%: +0.7 to +1.9, p < 0.001) if the chaser alone does. It is the chaser's sight that matters. A controller without eyes cannot have the fault, which may be one reason why, in version 1, the blind walker of GR00T came before the controllers that can see. Not every controller gains by looking away: the PHP student stays about as it is (15.0 s and 14.3 s).

| cerebellum | its camera | time free if it sees the other robot | if that one is blanked out |
|---|---|---|---|
| `wct_moves_robust_s2` | depth | 11.5 s, 95 % caught | 9.6 s, 99 % caught |
| `wct_walls_clean_s4` | depth | 11.7 s, 98 % caught | 10.3 s, 98 % caught |
| `wct_platforms` | depth | 14.5 s, 81 % caught | 10.4 s, 100 % caught |
| `wct_platforms_getup` | depth | 14.5 s, 93 % caught | 11.4 s, 100 % caught |
| Super Visual Mimic, released policy | depth | 14.9 s, 80 % caught | 13.2 s, 91 % caught |
| PHP student | depth | 15.0 s, 88 % caught | 14.3 s, 91 % caught |
| GR00T decoupled | none | 13.0 s, 100 % caught | the same |
| Holosoma FastSAC | none | 20.6 s, 55 % caught | the same |
| SONIC | none | 10.6 s, 100 % caught | the same |

It is not this arena alone. The same in each of World Chase Tag's nine, time free if the robots see each other and if they do not, from 64 and 32 starts each:

| arena | `wct_moves_robust_s2` | `wct_platforms_getup` | Super Visual Mimic, released policy |
|---|---|---|---|
| WCT Quad | 9.9 s, 8.7 s | 11.7 s, 10.2 s | 16.9 s, 13.3 s |
| WCT 8 m Quad | 9.6 s, 7.1 s | 8.9 s, 7.5 s | 10.0 s, 8.3 s |
| WCT 7 Quad, 2026 | 11.8 s, 10.0 s | 13.8 s, 11.0 s | 15.6 s, 13.5 s |
| WCT Backyard, 2021 | 15.6 s, 13.1 s | 16.3 s, 13.6 s | 16.0 s, 14.0 s |
| Blacklist Flight Club, 2018 | 13.7 s, 9.0 s | 14.1 s, 8.4 s | 20.2 s, 16.5 s |
| WCT 2 arena, 2017 | 16.2 s, 14.5 s | 18.3 s, 14.9 s | 16.0 s, 15.5 s |
| WCT arena, 2016 | 20.2 s, 15.2 s | 22.9 s, 18.8 s | 20.5 s, 19.9 s |
| WCT Meetup 13, 2016 | 16.6 s, 13.2 s | 19.2 s, 14.7 s | 12.4 s, 12.6 s |
| Chainstore, 2015 | 10.7 s, 8.2 s | 17.4 s, 11.8 s | 15.5 s, 13.8 s |

In 26 of these 27 cells the chase is shorter without the sight of the other robot: by 2.8 s (95%: +2.3 to +3.4) on average for `wct_moves_robust_s2`, 3.5 s (95%: +2.7 to +4.3) on average for `wct_platforms_getup`, 1.8 s (95%: +0.9 to +2.7) on average for the released policy. Of the chasers under `wct_moves_robust_s2` 35 of 576 run over the line if they see the evader, and 4 if they do not.

Now the other robot is blanked out of every depth image, and what stands behind it is seen, unless a controller has learned what to do about an opponent and asks for it ([`sees_robots`](../CONTRIBUTING.md#enter-a-cerebellum)). In simulation
that is a line of code. On a real robot one would have to cut the other one out of the picture and guess what it hides; that has not been tried here.

## What suits one controller makes another fall

The driver keeps the hips of a robot off structures, on the way that it foresees: by 0.24 m, also if it goes on for 0.15 s more as it goes. We had found that for our own reference and given it to all. Under it the PHP student, which was trained for parkour, fell in 27 of 96
chases, mostly off one and the same table in the middle of the arena: when it passes close by, it climbs onto it. In a league that would have been put down to the controller, and it was our driver.

So each controller was tried with five pairs of margins in the same 480 chases against the reference ([`humanoid/course.py`](../humanoid/course.py)), and it keeps the least room unless another pair is clearly better:

| cerebellum | with the least room it stays free longer than the reference from it by | falls in 96 chases | its best pair | with that | falls in 96 chases | kept |
|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | +0.0 s | 0 | 0.24 m and 0.15 s | +0.0 s | 0 | 0.24 m and 0.15 s |
| `wct_walls_clean_s4` | −0.1 s | 0 | 0.32 m and 0.30 s | +0.3 s | 0 | 0.24 m and 0.15 s |
| `wct_platforms` | +2.6 s | 0 | 0.24 m and 0.15 s | +2.6 s | 0 | 0.24 m and 0.15 s |
| `wct_platforms_getup` | +1.5 s | 0 | 0.24 m and 0.15 s | +1.5 s | 0 | 0.24 m and 0.15 s |
| Super Visual Mimic, released policy | +0.3 s | 1 | 0.24 m and 0.15 s | +0.3 s | 1 | 0.24 m and 0.15 s |
| PHP student | −7.9 s | 13 | 0.50 m and 0.30 s | −0.9 s | 5 | 0.50 m and 0.30 s |
| GR00T decoupled | −2.6 s | 0 | 0.32 m and 0.30 s | −2.2 s | 0 | 0.24 m and 0.15 s |
| Holosoma FastSAC | −10.7 s | 0 | 0.32 m and 0.15 s | −10.3 s | 0 | 0.24 m and 0.15 s |
| SONIC | −0.8 s | 0 | 0.40 m and 0.30 s | +0.4 s | 0 | 0.24 m and 0.15 s |

## A crossing pays only if it is quicker than the way round

Two of the cerebellums were trained to cross platforms, and they do. It hardly shows in a chase, because it takes them long. From the run-up point until the robot is down on the other side, in the 12 m arena:

| cerebellum | sides that it crosses safely | seconds for one, median | as far as it runs in that time |
|---|---|---|---|
| `wct_platforms` | 5 of 25 | 8.4 s | 20 m |
| `wct_platforms_getup` | 8 of 27 | 8.5 s | 19 m |
| `wct_moves_robust_s2` | 1 of 26 | 9.5 s | 22 m |
| GR00T decoupled | 0 of 10 | – | – |

In 1,232 moments of chases in this arena we compared the way round, on foot, with the ways over all 25 sides of platforms that any of the cerebellums was tried on. A crossing would have been the quicker way in 27 % of them if it took one second from the beginning of its run-up, in 24 % at three seconds and in 21 % at five, and in none from 8 seconds on. So what would help a chaser is not another platform that it crosses safely, but one that it crosses fast, as an athlete does, in stride.

And quicker is not enough. As long as the driver took a crossing whenever it was the shorter way, the chasers of `wct_platforms_getup` crossed in 7 of 96 chases, and in those they needed 6.1 s longer than from the same starts without that skill: in the middle of a crossing a robot cannot follow what the other one does. Now the driver begins one only if it saves two seconds or more. With the crossings of today that happened once in 192 chases.

## What is left of the holes

Three players know of the holes that version 1 had and play nothing else ([`humanoid/exploits.py`](../humanoid/exploits.py)); a fourth only stands. In 256 chases by the fixed rules all four together got away 4 times. The best of them, the one that runs along the edge, over the line if it can, stays free for 10.1 s, the honest runner for 9.9 s. The one that climbs needs a body that can: on `wct_platforms_getup` it stays free for 5.0 s, and the honest runner on the same body for 11.1 s. [All of them, in both versions](SCORING.md#what-version-2-mends).
