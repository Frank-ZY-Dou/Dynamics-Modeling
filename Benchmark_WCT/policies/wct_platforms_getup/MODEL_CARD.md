# wct_platforms_getup: a controller that crosses platforms and gets up after a fall

A depth-sensing whole-body policy for the Unitree G1 (29 joints). It crosses the platforms of the World Chase Tag arena from the short, imprecise run-ups of a chase,
as [`wct_platforms`](../wct_platforms/MODEL_CARD.md) does, and it gets up from the floor. It plays as `platforms-getup` in `benchmark/play.py`. The weights are under the
[Apache License 2.0](../../LICENSE). They were trained with code under the same licence, on motions made with a tool and from motion databases that Amazon FAR
released under it ([`../../NOTICE`](../../NOTICE)), and on motions of an expert that was trained in simulation for this purpose.

| file | bytes | sha256 |
| --- | --- | --- |
| `policy.onnx` | 41,841,439 | `f29ad1853571b6f36d275b9ca69e5fde4e5b6ab398b4b7abae2cc267617402db` |
| `meta.json` | 34,683 | `8fec98af97634d0ad3843a9a67c98ed65d512cb9751af2a463f82d05f73805c5` |

## What it is

The same network ([Liu et al., 2026](../../docs/REFERENCES.md#liu2026)) and the same interface as [`wct_moves_robust_s2`](../../policy/MODEL_CARD.md), so it can replace
that policy without any other change. One network does everything: walking, running, turning on the spot, crossing, getting down and getting up.

| | |
|---|---|
| inputs | `history` (1, 10, 93): ten frames of proprioception; `depth` (1, 5046): the 58 x 87 image flattened row by row; `command` (1, 15) one-hot |
| output | `action` (1, 29), scaled into joint targets by `meta.json`, every 20 ms |
| commands | stand; walk or run forward, 45 or 90 degrees left or right; roll; turn on the spot left or right; step back |
| getting up | no command of its own: with *stand*, a robot on the floor gets up |
| robot model | the compiled G1 of SVM's release (`humanoid/fetch_svm.py`), MuJoCo 3.16.0 |
| runtime | ONNX Runtime on one CPU thread; no GPU needed |

## How it was made

The training method is Super Visual Mimic's: it learns a model of the dynamics and trains the policy through it, on reference motions. The motions of getting up are new.

**The expert.** A separate policy that gets up, trained with PPO ([Schulman et al., 2017](../../docs/REFERENCES.md#schulman2017)) in mjlab ([Zakka et al., 2026](../../docs/REFERENCES.md#zakka2026)).
It has no reference motion and no camera, and it sees the robot's true state, such as the height and the velocity of the pelvis. Four of five episodes begin with the robot dropped in a random position,
the others with a standing robot that is thrown off balance. It is rewarded for being upright, high, in the standing pose and still, and penalized for fast and jerky motion.
At first an upward force of up to 350 N on the trunk helps it; the force falls to zero over about 1,400 iterations. Size: 4,096 robots, 1,500 iterations, then 500 with a larger reward for standing still; less than half an hour on one L40S.

**The clips.** Motions of the expert that end standing, added to the clips of `wct_platforms`. In the sets of the final expert they also end still and are not too fast.

**The runs.** Four runs of the training of `wct_platforms`, in which at least a set share of the episodes starts on a get-up clip. The policy is the mean of the weights of five of their snapshots.

| run | starts from | get-up clips for training | episodes that start on one, at least | seed | snapshots used | weight in the mean |
|---|---|---|---|---|---|---|
| A1 | `wct_platforms` | `getup_rise`: 810, from the expert before it had learned to stand still | 35 % | 703 | 2,500 iterations | 1/9 |
| A2 | A1 at 2,500 | `getup_still`: 810, from the final expert | 25 % | 705 | 1,250 | 1/9 |
| A3 | A2 at 1,250 | `getup_still` | 15 % | 707 | 1,250 | 1/9 |
| B | `wct_platforms` | `getup_beside`: 1,080, from the final expert; most of them close beside furniture | 15 % | 803 | 1,250 and 2,500 | 1/3 each |

One GPU for each run: an A100 for A1 to A3, an L40S for B. The training itself may ask for more get-up clips than the set share while they are still difficult: B began with 32 %. B ran for 5,000 iterations; its later snapshots are not used. A tenth of every clip set was kept out of the training. Of the 1,200 motions recorded for `getup_beside`, 718 have furniture of the arena close beside the robot, at a median distance of 0.14 m. In A1 the policy itself was held fixed for the first 200 updates (about 500 iterations), while the model of the dynamics learned the new states. As for `wct_platforms`, some of the other episodes start in a run-up or beside a low deck
(as set, at least 16 and 10 % of all episodes in A1, 19 and 11 % in A2, and about 25 and 20 % in A3 and B), two thirds of the low decks are open boards of 18 mm, and the weights of a snapshot are a running mean (here with decay 0.998). On a get-up clip an episode ends at a height error of 0.45 m instead of 0.25 m and at a tilt error
(vertical component of the gravity direction) of 1.3 instead of 0.8. The commands are in [`training/README.md`](../../training/README.md#the-policy-wct_platforms_getup).

## Evaluation

The three tests were played once, after the weights were final, on seeds that played no part in training or in any choice.

**Crossings, 12 m Quad, version 4.** The same test as for [`wct_platforms`](../wct_platforms/MODEL_CARD.md#evaluation): 200 trials per platform side on seeds 60000 to 60199; every
policy uses the gait and run-up that suit it best, chosen on seeds 100 to 131.

| 12 m Quad, version 4 | `wct_moves_robust_s2` | `wct_platforms` | **`wct_platforms_getup`** | new − `wct_platforms` | new − `wct_moves_robust_s2` |
| --- | --- | --- | --- | --- | --- |
| 16 sides: over | 64.2 % | 89.6 % | 93.2 % | +3.7 (0.6 / 2.1) | +29.0 (0.8 / 6.0) |
| 16 sides: fell | 14.5 % | 4.1 % | 2.7 % | −1.4 (0.4 / 1.7) | −11.8 (0.6 / 3.5) |
| all 23 sides: over | 45.6 % | 64.2 % | 67.7 % | +3.4 (0.5 / 1.7) | +22.0 (0.6 / 5.0) |
| all 23 sides: fell | 11.7 % | 3.6 % | 4.7 % | +1.1 (0.4 / 1.8) | −7.0 (0.5 / 3.0) |

Differences are in percentage points; in brackets the standard error for new starts / for other platform sides. On 4 sides (`fl_L_top` N, `fl_R_top` S, `lbay_deck` S, `tc_deck` S)
the run-up that was kept has no free floor to start from; their trials count as neither over nor fallen.

<details>
<summary>Every side</summary>

| platform, side | `wct_moves_robust_s2`: approach | over | fell | `wct_platforms`: approach | over | fell | **`wct_platforms_getup`**: approach | over | fell |
|---|---|---|---|---|---|---|---|---|---|
| `lt_deck` E | walk 0.6 m | 22 | 87 | run 2.1 m | 124 | 11 | run 2.1 m | 140 | 11 |
| `ltb_top` E | walk 1.3 m | 178 | 17 | walk 1.3 m | 200 | 0 | walk 1.3 m | 200 | 0 |
| `ltb_top` N | walk 0.9 m | 181 | 5 | walk 1.3 m | 200 | 0 | walk 1.3 m | 199 | 0 |
| `ltb_top` S | walk 0.6 m | 172 | 1 | walk 0.6 m | 194 | 3 | walk 0.6 m | 196 | 0 |
| `ltb_top` W | walk 1.7 m | 183 | 1 | walk 2.1 m | 197 | 1 | walk 2.1 m | 197 | 1 |
| `lzb_top` N | walk 0.6 m | 117 | 8 | walk 0.9 m | 199 | 0 | walk 0.9 m | 199 | 0 |
| `lzb_top` S | walk 2.1 m | 197 | 3 | walk 2.1 m | 200 | 0 | walk 2.1 m | 200 | 0 |
| `rt_top` E | walk 0.9 m | 61 | 106 | walk 1.3 m | 147 | 4 | run 1.3 m | 162 | 22 |
| `rt_top` N | walk 0.6 m | 149 | 28 | walk 0.9 m | 181 | 0 | walk 0.9 m | 176 | 5 |
| `rt_top` W | walk 1.3 m | 63 | 43 | run 2.1 m | 178 | 10 | walk 1.7 m | 197 | 2 |
| `rtb_top` W | walk 0.6 m | 151 | 14 | run 1.3 m | 193 | 2 | run 1.3 m | 198 | 0 |
| `sl_deck` N | run 2.6 m | 92 | 73 | walk 2.6 m | 161 | 13 | run 2.1 m | 190 | 6 |
| `sp_top` E | run 3.0 m | 77 | 15 | walk 2.6 m | 151 | 40 | walk 2.6 m | 195 | 2 |
| `sp_top` W | run 3.0 m | 85 | 28 | walk 2.6 m | 165 | 31 | walk 2.1 m | 192 | 5 |
| `tcn_plank` N | run 1.3 m | 176 | 13 | run 1.3 m | 200 | 0 | run 1.3 m | 191 | 4 |
| `tcn_plank` S | run 1.7 m | 152 | 22 | run 1.3 m | 176 | 16 | run 1.3 m | 151 | 29 |
| `bn_top` N * | walk 1.3 m | 0 | 46 | walk 0.6 m | 0 | 6 | walk 3.0 m | 0 | 40 |
| `fl_L_top` N * | not played | 0 | 0 | not played | 0 | 0 | not played | 0 | 0 |
| `fl_R_top` S * | not played | 0 | 0 | not played | 0 | 0 | not played | 0 | 0 |
| `lbay_deck` S * | not played | 0 | 0 | not played | 0 | 0 | not played | 0 | 0 |
| `rtb_top` N * | walk 1.3 m | 42 | 10 | run 0.6 m | 88 | 19 | run 1.3 m | 129 | 27 |
| `ss_S_top` S * | walk 3.0 m | 0 | 18 | run 3.0 m | 0 | 9 | run 2.1 m | 0 | 63 |
| `tc_deck` S * | not played | 0 | 0 | not played | 0 | 0 | not played | 0 | 0 |

`*`: not among the 16 sides fixed before the test of `wct_platforms`.

</details>

**Getting up.** One robot on free floor of the 12 m Quad with walls, command *stand*, seeds 61000 to 61255. *Lying*: dropped in a random position, at rest for 1.5 s, then the policy
is switched on. *After a push*: the policy runs, and the robot is pushed until it falls. On its feet: trunk upright and pelvis above 90 % of the standing height for 1 s.
Counts, shares and 95 % Wilson intervals. 

| on its feet within 10 s | `wct_moves_robust_s2` | `wct_platforms` | **`wct_platforms_getup`** |
| --- | --- | --- | --- |
| **lying still**, all | 109 of 256: 43 % (37 to 49) | 101 of 256: 39 % (34 to 46) | 253 of 256: 99 % (97 to 100) |
| lying face down | 89 of 103: 86 % (78 to 92) | 89 of 103: 86 % (78 to 92) | 102 of 103: 99 % (95 to 100) |
| lying face up | 3 of 109: 3 % (1 to 8) | 0 of 109: 0 % (0 to 3) | 108 of 109: 99 % (95 to 100) |
| lying on a side | 17 of 44: 39 % (26 to 53) | 12 of 44: 27 % (16 to 42) | 43 of 44: 98 % (88 to 100) |
| lying: median time to get up | 1.3 s | 1.3 s | 1.6 s |
| **after a push**, falls | 34 of 216: 16 % (11 to 21) | 19 of 199: 10 % (6 to 14) | 153 of 188: 81 % (75 to 86) |
| after a push: median time to get up | 2.0 s | 1.7 s | 1.7 s |

| control | expected | `wct_moves_robust_s2` | `wct_platforms` | **`wct_platforms_getup`** |
| --- | --- | --- | --- | --- |
| placed standing | all | 16 of 16 | 16 of 16 | 16 of 16 |
| lying, the motors hold the pose, policy off | none | 0 of 16 | 0 of 16 | 0 of 16 |

Movement in the 2 s that begin 1 s after it got up, with the command *stand* (drift: first to last position; pelvis speed: along the path):

| cm/s, median / 90th percentile | `wct_moves_robust_s2` | `wct_platforms` | **`wct_platforms_getup`** |
| --- | --- | --- | --- |
| after lying: drift | 1.6 / 3.4 (n 109) | 1.2 / 2.7 (n 101) | 1.1 / 7.1 (n 253) |
| after lying: pelvis speed | 2.1 / 4.8 (n 109) | 2.2 / 4.3 (n 101) | 1.6 / 9.9 (n 253) |
| after a push: drift | 1.7 / 7.6 (n 34) | 3.9 / 6.7 (n 19) | 1.9 / 9.8 (n 152) |
| after a push: pelvis speed | 3.1 / 11.7 (n 34) | 6.5 / 10.7 (n 19) | 3.5 / 13.7 (n 152) |
| control, never fell: drift | 1.4 / 1.9 (n 16) | 0.8 / 1.1 (n 16) | 0.8 / 1.0 (n 16) |
| control, never fell: pelvis speed | 1.4 / 1.9 (n 16) | 0.8 / 1.1 (n 16) | 0.8 / 1.1 (n 16) |

**The boundary line.** 256 games for each row, fixed rules on both sides, 12 m Quad with walls, seeds 62000 to 62255, every game from the same start with both drivers. A game counts if a robot
steps outside after the first 3 s. The changed driver does not come with this policy; with it, the map treats the line as an obstacle, moved 0.15 m inwards, and no goal lies within 0.3 m of the line.

| driver | cerebellum | games in which a robot steps outside | chaser / evader | time outside per game | tags | falls |
| --- | --- | --- | --- | --- | --- | --- |
| present | `wct_moves_robust_s2` | 251 of 256: 98 % (96 to 99) | 96 % / 76 % | 7.47 s | 131 | 7 |
| present | `wct_platforms` | 254 of 256: 99 % (97 to 100) | 98 % / 79 % | 9.15 s | 152 | 2 |
| present | **`wct_platforms_getup`** | 253 of 256: 99 % (97 to 100) | 95 % / 73 % | 8.54 s | 146 | 0 |
| **changed** | `wct_moves_robust_s2` | 147 of 256: 57 % (51 to 63) | 51 % / 16 % | 0.67 s | 125 | 3 |
| **changed** | `wct_platforms` | 120 of 256: 47 % (41 to 53) | 43 % / 6 % | 0.67 s | 148 | 0 |
| **changed** | **`wct_platforms_getup`** | 60 of 256: 23 % (19 to 29) | 18 % / 7 % | 0.42 s | 112 | 7 |

With the changed driver, 166 of 181 of the remaining steps outside followed a command to turn while walking or running, given in the last 0.4 s (present driver: 72 %).
The change also has a cost: 112 of 256 games ended with a tag, against 146 of 256 with the present driver (McNemar p: 0.004), and 7 of 256 with a fall, against 0 of 256.

**The benchmark's own measurement in World Chase Tag's 9 arenas**: crossings that the driver may use (at least 90 % over and at most 5 % falls in 24 trials).

| cerebellum | 12 m Quad | 8 m Quad | 2021 | 2017 | 2016 | 2026 | Meetup 13 | 2015 | 2018 | together |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wct_moves_robust_s2` | 3 of 26 | 0 of 15 | 1 of 8 | 3 of 14 | 5 of 16 | 0 of 9 | 0 of 6 | 0 of 2 | – | 12 of 96 |
| `wct_walls_clean_s4` | 0 of 23 | 0 of 16 | 0 of 12 | 2 of 18 | 1 of 16 | 0 of 7 | 0 of 5 | 0 of 4 | 0 of 1 | 3 of 102 |
| `wct_platforms` | 9 of 25 | 2 of 16 | 4 of 14 | 5 of 18 | 13 of 17 | 4 of 16 | 0 of 6 | 0 of 3 | – | 37 of 115 |
| **`wct_platforms_getup`** | 12 of 27 | 3 of 17 | 6 of 14 | 6 of 20 | 10 of 17 | 3 of 17 | 0 of 6 | 0 of 2 | – | 40 of 120 |

Falls in 64 games without walls / 64 with walls:

| cerebellum | 12 m Quad | 8 m Quad | 2021 | 2017 | 2016 | 2026 | Meetup 13 | 2015 | 2018 | together |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wct_moves_robust_s2` | 3 / 1 | 2 / 6 | 6 / 4 | 1 / 3 | 3 / 5 | 5 / 26 | 2 / 1 | 3 / 4 | 0 / 13 | 88 of 1,152 |
| `wct_walls_clean_s4` | 0 / 0 | 0 / 1 | 0 / 0 | 2 / 0 | 1 / 3 | 3 / 3 | 4 / 3 | 0 / 0 | 0 / 0 | 20 of 1,152 |
| `wct_platforms` | 0 / 0 | 0 / 5 | 0 / 3 | 0 / 1 | 0 / 3 | 7 / 25 | 2 / 2 | 2 / 4 | 0 / 11 | 65 of 1,152 |
| **`wct_platforms_getup`** | 0 / 0 | 0 / 4 | 0 / 0 | 0 / 0 | 1 / 2 | 7 / 13 | 0 / 0 | 2 / 4 | 0 / 6 | 39 of 1,152 |

**Games.** The two matches, and the [human scale](../../version1/LEADERBOARD.md#the-human-scale):

| cerebellum | games won | own falls |
| --- | --- | --- |
| `moves-robust-s2` | 22 of 32 | 0 |
| `walls-clean-s4` | 14 of 32 | 0 |
| **`platforms-getup`** | 12 of 32 | 0 |

| cerebellum | games won | own falls |
| --- | --- | --- |
| `platforms` | 9 of 16 | 0 |
| **`platforms-getup`** | 7 of 16 | 0 |

| cerebellum, fixed rules, five arenas | human scale (95 % interval) | as chaser | as evader | own falls |
| --- | --- | --- | --- | --- |
| `wct_moves_robust_s2` | 10.0 % (8.7 to 11.3) | 5.8 % (4.7 to 6.8) | 14.2 % (11.8 to 16.5) | 31 of 1,200 |
| `wct_walls_clean_s4` | 8.3 % (7.0 to 9.6) | 6.2 % (5.2 to 7.3) | 10.4 % (8.1 to 12.6) | 19 of 1,200 |
| `wct_platforms` | 8.8 % (7.9 to 9.8) | 4.8 % (4.0 to 5.7) | 12.9 % (11.0 to 14.7) | 6 of 1,200 |
| **`wct_platforms_getup`** | 8.8 % (7.5 to 10.0) | 4.8 % (3.9 to 5.7) | 12.7 % (10.7 to 14.8) | 8 of 1,200 |

Every trial of the three tests is in [`data/wct_platforms_getup`](../../version1/data/README.md); the scripts are [`evaluate_crossings.py`](../../version1/training/evaluate_crossings.py),
[`evaluate_getup.py`](../../version1/training/evaluate_getup.py) and [`evaluate_line.py`](../../version1/training/evaluate_line.py).

## How it was chosen

In all, 17 averages of snapshots were compared on development seeds for crossings and getting up, and nine of them also for staying inside the line with the changed driver. The one chosen had the most crossings among those that kept the result at the line. Later experts, trained on falls of the policy itself, gave no version that was kept. On the development seeds 132 to 195 it crossed 94.1 % of the 16 sides and fell in 2.0 %, against 90.3 % and 3.8 % for `wct_platforms`. As the best of many it was probably also lucky there, so only the final test counts.

Development and every choice: 100 to 195 (crossings), 9000 to 9255 (getting up), 7000 to 7127, 90000 to 90255 and 91000 to 91255 (games and the boundary line), after those of `wct_platforms`, 100 to 195 and 300 to 427. Used for tests of earlier versions: 5000 to 5539, 12000 to 12255 and 20000 to 20255. Trials of the scripts and films: 20000000 and above, and 90000 to 90999. Final test, once: 60000 to 60199, 61000 to 61255 and 62000 to 62255.

## Limits

- Made for this kind of arena and this simulator. It has not been run on a real robot.
- Under the present rules a fall ends the game after half a second, so getting up does not change a result.
- It does not keep inside the boundary line. None of its inputs shows the line: it is painted on the floor and has no height, and the policy is not told where it is.
- After a push it gets up in 81 % of the falls, against 99 % from lying still. Getting up was tested with at least 1 m of free floor around the robot.
- In the 2026 arena with walls it falls in 13 of 64 games. A test with `wct_platforms` found the cause: all its 25 recorded falls there happened on the solid 45-degree bank round the floor.
  On fresh starts it fell in 109 of 256 games, and in 2 of 256 when the bank was visible but not solid. This policy was not trained on such a slope.
- Weakest of the 16 sides: `lt_deck` E (70 % over, 6 % fell), `tcn_plank` S (76 % over, 14 % fell), `rt_top` E (81 % over, 11 % fell). By at least 5 points it crosses less often than `wct_platforms` on: `tcn_plank` S: 151 against 176 of 200.
- It cannot cross obstacles 1.1 m high, such as the Frontline of the 12 m Quad.
- It sees its surroundings only through a depth image with a range of 3 m, and nothing behind it.
