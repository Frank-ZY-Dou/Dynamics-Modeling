# wct_platforms: a controller that crosses platforms more reliably

A depth-sensing locomotion policy for the Unitree G1 (29 joints), trained to cross the platforms of the World Chase Tag
arena from the short, imprecise run-ups of a chase. It plays as `platforms` in `benchmark/play.py`. The weights are under the
[Apache License 2.0](../../LICENSE). They were trained with code under the same licence, on motions made with a tool and from motion
databases that Amazon FAR released under it ([`../../NOTICE`](../../NOTICE)).

| file | bytes | sha256 |
|---|---|---|
| `policy.onnx` | 41,841,439 | `ae0764168d3afc2b15bb2f90e758ebd1f1b83ae46770662fc235559937a7879d` |
| `meta.json` | 34,683 | `8fec98af97634d0ad3843a9a67c98ed65d512cb9751af2a463f82d05f73805c5` |

## What it is

The same network ([Liu et al., 2026](../../docs/REFERENCES.md#liu2026)) and the same interface as
[`wct_moves_robust_s2`](../../policy/MODEL_CARD.md), so it can replace that policy without any other change. One network does everything:
walking, running, turning on the spot, crossing and getting down.

| | |
|---|---|
| inputs | `history` (1, 10, 93): ten frames of proprioception; `depth` (1, 5046): the 58 x 87 image flattened row by row; `command` (1, 15) one-hot |
| output | `action` (1, 29), scaled into joint targets by `meta.json`, every 20 ms |
| commands | stand; walk or run forward, 45 or 90 degrees left or right; roll; turn on the spot left or right; step back |
| robot model | the compiled G1 of SVM's release (`humanoid/fetch_svm.py`), MuJoCo 3.16.0 |
| runtime | ONNX Runtime on one CPU thread; no GPU needed |

## How it was made

The training method is Super Visual Mimic's, unchanged: it learns a model of the dynamics and trains the policy through it. What is new is
the training data and where the training starts its episodes. In a game the robot turns in front of a platform, starts slightly off the
line and has only one to three metres of run-up; in the earlier clips it ran up straight and from far away.

| | `wct_moves_robust_s2` | this policy |
|---|---|---|
| clips | `wct_moves` | the same, and 792 clips (step 1) or 972 clips (step 3) of run-ups of 0.8 to 3 m, most of them after a turn on the spot, up to 12 degrees off or to one side ([`php_runups.py`](../../training/php_runups.py)) |
| starts of the episodes | on the reference motion | 70 % of those in a run-up are moved by up to 0.15 m along the way, 0.35 m aside and 0.3 rad; at least 25 % of all are run-ups |
| low decks | mostly closed blocks and thick slabs | two thirds are open boards of 18 mm, as the arena's are; about 20 % of all episodes start beside one |
| recipe | `robust` | the same `robust` |
| run | seed 2, 100,000 iterations, 14.4 h on one A100 80 GB, from scratch | 1. seed 2, 50,000 iterations from scratch, 6.6 h; 2. the mean of the policies at 20,000, 25,000, ... 50,000 iterations; 3. seed 333, 7,500 iterations from there, 1 h. Each on one A100 80 GB; the weights are a running mean (decay 0.9995) |

The commands are in [`training/README.md`](../../training/README.md#the-policy-wct_platforms).

## Evaluation

**Crossings, 12 m Quad, version 4.** The reference policy was measured on 26 platform sides. Three have no free floor to land on. The other 23 were all tested, and 16 of them, fixed before the test, are
the main comparison. Each trial follows `humanoid/doors.py`: the robot starts up to 1.5 m behind the run-up, up to 0.7 m to the side and
facing any direction. Every policy uses the gait
and run-up that suit it best, chosen on seeds 100 to 131. Then 200 trials a side, on seeds 5000 to 5199:

| | `wct_moves_robust_s2` | **this policy** | difference | standard error: starts / sides |
|---|---|---|---|---|
| 16 sides: over | 64.9 % | **89.0 %** | **+24.2** | 0.9 / 4.4 |
| 16 sides: fell | 14.3 % | **4.6 %** | **−9.7** | 0.7 / 4.2 |
| all 23 sides: over | 46.2 % | **64.1 %** | **+17.9** | 0.6 / 3.8 |
| all 23 sides: fell | 11.8 % | **3.8 %** | **−8.0** | 0.5 / 3.0 |

Platforms are named as in the arena file; the letter is the side the robot comes from; the approach is the gait and the length of the run-up.

| platform, side | `wct_moves_robust_s2`: approach | over, of 200 | fell | **`wct_platforms`**: approach | over, of 200 | fell |
|---|---|---|---|---|---|---|
| `lt_deck` E | walk 0.6 m | 29 | 83 | run 2.1 m | 112 | 13 |
| `ltb_top` E | walk 1.3 m | 185 | 9 | walk 1.3 m | 199 | 0 |
| `ltb_top` N | walk 0.9 m | 184 | 3 | walk 1.3 m | 199 | 1 |
| `ltb_top` S | walk 0.6 m | 177 | 2 | walk 0.6 m | 195 | 3 |
| `ltb_top` W | walk 1.7 m | 191 | 1 | walk 2.1 m | 199 | 0 |
| `lzb_top` N | walk 0.6 m | 117 | 9 | walk 0.9 m | 197 | 0 |
| `lzb_top` S | walk 2.1 m | 195 | 3 | walk 2.1 m | 200 | 0 |
| `rt_top` E | walk 0.9 m | 58 | 113 | walk 1.3 m | 147 | 8 |
| `rt_top` N | walk 0.6 m | 153 | 27 | walk 0.9 m | 183 | 3 |
| `rt_top` W | walk 1.3 m | 63 | 30 | run 2.1 m | 180 | 14 |
| `rtb_top` W | walk 0.6 m | 150 | 12 | run 1.3 m | 195 | 2 |
| `sl_deck` N | run 2.6 m | 80 | 81 | walk 2.6 m | 168 | 12 |
| `sp_top` E | run 3.0 m | 82 | 26 | walk 2.6 m | 145 | 48 |
| `sp_top` W | run 3.0 m | 99 | 22 | walk 2.6 m | 161 | 30 |
| `tcn_plank` N | run 1.3 m | 170 | 8 | run 1.3 m | 199 | 0 |
| `tcn_plank` S | run 1.7 m | 143 | 29 | run 1.3 m | 170 | 14 |
| `bn_top` N * | walk 1.3 m | 0 | 39 | walk 0.6 m | 0 | 5 |
| `fl_L_top` N * | run 2.1 m | 0 | 0 | walk 2.1 m | 0 | 0 |
| `fl_R_top` S * | run 2.6 m | 0 | 0 | walk 2.6 m | 0 | 0 |
| `lbay_deck` S * | run 3.0 m | 0 | 0 | walk 3.0 m | 0 | 0 |
| `rtb_top` N * | walk 1.3 m | 51 | 11 | run 0.6 m | 100 | 11 |
| `ss_S_top` S * | walk 3.0 m | 0 | 35 | run 3.0 m | 0 | 10 |
| `tc_deck` S * | run 2.1 m | 0 | 0 | walk 2.1 m | 0 | 0 |

Differences and standard errors are in percentage points. The first standard error is for new starting positions, the second for other platform sides.

`*`: not among the 16. The 16 sides were fixed before the test. Of the other seven, four (`fl_L_top` N, `fl_R_top` S, `tc_deck` S, `lbay_deck` S) were crossed by neither
policy when the approaches were chosen; the run-up kept there has no free floor to start from, so their 200 trials were not played and count as
neither over nor fallen. `bn_top` N and `ss_S_top` S are 1.1 m high and were never crossed. `rtb_top` N was crossed 100 times in 200, against 51;
with it, the result on 17 sides is 86.7 % against 62.6 %.

| other cerebellum, 16 sides | over | fell | not played: no free floor to start from |
|---|---|---|---|
| `wct_walls_clean_s4` | 65.8 % | 14.2 % | 0 % |
| Super Visual Mimic's released policy | 32.0 % | 17.4 % | 0 % |
| PHP student | 23.1 % | 20.7 % | 19 % |
| GR00T decoupled | 0.1 % | 0.6 % | 44 % |
| Holosoma FastSAC | 0.0 % | 9.0 % | 50 % |

These five played the same test, each with its own best approach; SONIC was not played. Every trial: [`crossings.json`](../../version1/data/wct_platforms/crossings.json) and, for the reference,
[`crossings_reference.json`](../../version1/data/wct_platforms/crossings_reference.json); the others are in `crossings_<name>.json` beside them; the script is
[`evaluate_crossings.py`](../../version1/training/evaluate_crossings.py). On four of the 16 sides, walking and running tied for this
policy on the seeds of the choice, and walking was used here. The script now chooses running in a tie, which gives 89.1 % instead of 89.0 %.

**The benchmark's own measurement in World Chase Tag's eight arenas**: crossings that the driver may use (at least 90 % over and at most 5 % falls in 24 trials). The
training clips have boards and heights like those of the arenas, but the layout of none of them was used in training.

| cerebellum | 12 m Quad | 8 m Quad | 2021 | 2017 | 2016 | 2026 | Meetup 13 | 2015 | together |
|---|---|---|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | 3 of 26 | 0 of 15 | 1 of 8 | 3 of 14 | 5 of 16 | 0 of 9 | 0 of 6 | 0 of 2 | 12 of 96 |
| `wct_walls_clean_s4` | 0 of 23 | 0 of 16 | 0 of 12 | 2 of 18 | 1 of 16 | 0 of 7 | 0 of 5 | 0 of 4 | 3 of 101 |
| **this policy** | **9 of 25** | **2 of 16** | **4 of 14** | **5 of 18** | **13 of 17** | **4 of 16** | 0 of 6 | 0 of 3 | **37 of 115** |

The totals differ because each policy is tried only on the sides that its own moves suggest; on the 86 sides common to `wct_moves_robust_s2` and this
policy, the counts are 12 and 35. In the first five arenas the two other policies were measured before `doors.py` told a crossing from passing under the board, so their counts there are, if anything, too high.

**Falls in the reference games**, 64 games of the fixed rules without walls / with walls:

| cerebellum | 12 m Quad | 8 m Quad | 2021 | 2017 | 2016 | 2026 | Meetup 13 | 2015 | together |
|---|---|---|---|---|---|---|---|---|---|
| `wct_moves_robust_s2` | 3 / 1 | 2 / 6 | 6 / 4 | 1 / 3 | 3 / 5 | 5 / 26 | 2 / 1 | 3 / 4 | 75 of 1,024 |
| `wct_walls_clean_s4` | 0 / 0 | 0 / 1 | 0 / 0 | 2 / 0 | 1 / 3 | 3 / 3 | 4 / 3 | 0 / 0 | **20 of 1,024** |
| **this policy** | 0 / 0 | 0 / 5 | 0 / 3 | 0 / 1 | 0 / 3 | 7 / 25 | 2 / 2 | 2 / 4 | 54 of 1,024 |

The arenas of 2026, Meetup 13 and 2015 were added to the benchmark after the policy was final, and it was played there once. In 2026 it gains four crossings. In the other two it gains none, and in these three together it falls as often as `wct_moves_robust_s2` (42 against 41 of 384 games): most of these falls are in the 2026 arena with walls, 25 against 26 of 64, where `wct_walls_clean_s4` has 3.

In 540 further games in the 12 m Quad with walls, from other starts (seeds 5000 to 5539), 4 ended with a fall and 13 under
`wct_moves_robust_s2`: a difference of −1.7 points, with a 95 % interval that ends at −0.2. On that floor it is the steadier of the two.

**Games.** It does not win more games. In the 12 m Quad each of the three policies won 16 of its 32 games, and this one has 8.8 % (7.9 to 9.8) on
[the human scale](../../version1/LEADERBOARD.md#the-human-scale), where `wct_moves_robust_s2` has 10.0 % (8.7 to 11.3), with 6 falls in 1,200 games against 31. The
fixed rules seldom send a robot over a platform, so these games hardly ask for what it does better.

## How it was chosen

Development used seeds 100 to 195 and 300 to 427; the development runs of `moves.py`, `doors.py` and `game.py` named below used
their own seeds, 0 to 3, 0 to 23 and 0 to 63. Some ten earlier runs with other data or settings were
dropped on the way. Step 3 was run three times, each with a different seed and one of them from the average of another first run. Its 20 snapshots, 2,500 iterations apart, crossed 81 to 91 % of the
16 sides on seeds 132 to 195 (`wct_moves_robust_s2`: 68 %); at 7,500 iterations the three runs had 90, 87 and 81 %. The best
snapshot of each run then played seeds 300 to 427, and the best of these three was kept. On those seeds the three
crossed 90.2, 89.7 and 89.2 % of the 16 sides, against 65.1 % for `wct_moves_robust_s2`, so the gain does not depend on a single run. The measurement of
`moves.py`, `doors.py` and `game.py` in the 12 m Quad was also played during development with this snapshot and with a later one of the same run; what is recorded here is a
new run with the final files. Seeds 5000 and up played no part in any choice.

## The same file that played

- Every game record in [`../../records/platforms_vs_cerebellums`](../../version1/records/platforms_vs_cerebellums) names the policy it used, and the file was not
  written again after its export.
- `python benchmark/play.py --replay records/platforms_vs_cerebellums` plays all 48 games again: every one comes out exactly as recorded.
- The file holds the network's weights and the names of its tensors. It holds no paths, user names, host names or metadata fields.

## Limits

- Made for this kind of arena and this simulator. It has not been run on a real robot.
- It cannot cross obstacles 1.1 m high, such as the Frontline of the 12 m Quad.
- Its weakest sides are `lt_deck` E, `sp_top` E and `rt_top` E, at 56, 72 and 74 %. 
  On both sides of `sp_top` it falls more often than the reference: 48 against 26 of 200 from the east, 30 against 22 from the west.
- In the 2026 arena with walls it falls in 25 of 64 games. `wct_moves_robust_s2` does too (26), and the cause has not been studied.
- In the 2017 arena and the 8 m Quad, more of its reference games end in a tag: 92 and 108 of 128, against 67 and 105 with `wct_moves_robust_s2` and 75 and 95 with
  `wct_walls_clean_s4`. Both robots run the same policy in these games.
- It was not trained to get up after a fall or to correct its own heading.
- It sees its surroundings only through a depth image with a range of 3 m, and nothing behind it.
