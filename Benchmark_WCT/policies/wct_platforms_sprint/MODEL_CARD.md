# wct_platforms_sprint: a controller that crosses platforms in stride

A depth-sensing whole-body policy for the Unitree G1 (29 joints). It goes on from [`wct_platforms_getup`](../wct_platforms_getup/MODEL_CARD.md), which crosses platforms and gets up from the floor, but takes its time over a platform.
This one runs up, steps on it and runs on: 3.8 s for a crossing in the median, against 9.1 s. It also stands harder pushes, and has a fast run of 3.2 m/s under a command of its own.
It plays as `platforms-sprint` in `benchmark/play.py`. The weights are under the [Apache License 2.0](../../LICENSE). They were trained with code under the same licence, on motions made with a tool and from motion databases
that Amazon FAR released under it ([`../../NOTICE`](../../NOTICE)), and on motions of experts that were trained in simulation for this purpose.

| file | bytes | sha256 |
| --- | --- | --- |
| `policy.onnx` | 41,841,439 | `ad92f6c889ccd35684493127145c013fe8fba191ff1322fc533790d8ae5d20e4` |
| `meta.json` | 34,683 | `8fec98af97634d0ad3843a9a67c98ed65d512cb9751af2a463f82d05f73805c5` |

## What it is

The same network ([Liu et al., 2026](../../docs/REFERENCES.md#liu2026)) and the same interface as [`wct_moves_robust_s2`](../../policy/MODEL_CARD.md), so it can replace
that policy without any other change. One network, one set of weights, does everything.

| | |
|---|---|
| inputs | `history` (1, 10, 93): ten frames of proprioception; `depth` (1, 5046): the 58 x 87 image flattened row by row; `command` (1, 15) one-hot |
| output | `action` (1, 29), scaled into joint targets by `meta.json`, every 20 ms |
| commands | as before: stand; walk or run forward, 45 or 90 degrees left or right; roll; turn on the spot left or right; step back. New: **command 14, the fast run**, straight ahead |
| getting up | no command of its own: with *stand*, a robot on the floor gets up |
| robot model | the compiled G1 of SVM's release (`humanoid/fetch_svm.py`), MuJoCo 3.16.0 |
| runtime | ONNX Runtime on one CPU thread; no GPU needed |

The driver of the game does not give command 14 yet. In the games of the league this policy therefore walks and runs at the usual speeds, and crosses platforms with those.

## How it was made

The training method is Super Visual Mimic's: it learns a model of the dynamics and trains the policy through it, on reference motions. Training goes on from `wct_platforms_getup`, on its clips and new groups,
and every run goes on practising the skills learned so far: 21 runs led to the policy, one after another or side by side, each on one L40S 48 GB with 4,096 robots, and seven means of snapshots. The policy is the running mean of the weights of the last run at 6,250 iterations.

- **Platforms crossed in stride.** 1,151 motions of an expert that was trained with PPO ([Schulman et al., 2017](../../docs/REFERENCES.md#schulman2017)) to run over a board. In training it sees the true state of the robot, which the policy never does; it is used to make motions, not to play. And 1,376 vaults and climbs from a run-up, of the motion matcher of [Wu et al. (2026)](../../docs/REFERENCES.md#wu2026); 160 of them are recordings of an earlier version of this policy.
- **The fast run.** 510 motions of the motion matcher, which was asked for 3.2 to 4.2 m/s. They are straight, because the policy cannot know of a bend that its command does not name.
- **Quick stops.** 900 motions of a second expert, trained with PPO to come to a stand from a run in a short distance.
- **Plain runs over empty floor.** 300 motions of the motion matcher. Where a run nearly always leads to a platform, the policy learns to leap after some steps with nothing there: an earlier version failed its final test for that.
- **Hard pushes.** The velocity of the pelvis jumps every 2 to 5 s by up to 2.5 m/s along each of two axes, and its rate of turn with it.

Of the last clip set, 901 of 7,755 clips were kept out of the training. The runs that led to the policy, their starts, clips and commands are in [`training/README.md`](../../training/README.md#the-policy-wct_platforms_sprint); others that were tried and dropped are not listed.

## Crossings, as the benchmark measures them

`humanoid/moves.py` and `humanoid/doors.py`, with the commands of [`CONTRIBUTING.md`](../../CONTRIBUTING.md#enter-a-cerebellum). A side of a platform is proven if at least 90 % of 24 trials get over and at most 5 % fall or run off.
The time is the median over the proven sides, from the start of the run-up until the robot is down on the other side.

| arena | `wct_platforms_getup`: proven sides | median time | **`wct_platforms_sprint`**: proven sides | median time | under 5 s |
|---|---|---|---|---|---|
| WCT Quad, 12 m | 8 | 8.5 s | 9 | 3.9 s | 7 |
| WCT 8 m Quad | 0 | – | 1 | 3.2 s | 1 |
| WCT arena, 2026 | 3 | 8.9 s | 7 | 4.8 s | 4 |
| WCT Backyard, 2021 | 6 | 10.1 s | 4 | 4.1 s | 3 |
| Blacklist Flight Club, 2018 | 0 | – | 0 | – | – |
| WCT arena, 2017 | 5 | 9.1 s | 7 | 3.8 s | 5 |
| WCT arena, 2016 | 8 | 10.0 s | 11 | 3.6 s | 7 |
| WCT Meetup 13 | 0 | – | 0 | – | – |
| Chainstore, 2015 | 0 | – | 1 | 3.6 s | 1 |
| **all nine** | **30** | **9.1 s** | **40** | **3.8 s** | **28** |

Of the 30 sides that `wct_platforms_getup` has proven, 23 are proven for this policy too; there the median goes from 9.0 to 3.7 s. Seven are not proven any more, three of them on the tables of the Backyard, and 17 others are new.
The 30 are those of the data that is in this folder now. The model card of `wct_platforms_getup` still names 40, from an earlier measurement in which a robot that stopped on top of a board counted as over it.

## Final test

Both policies played the same seeds, once, after the weights were final. The seeds had played no part in training or in any choice. Every trial of the open floor, the pushes, the older crossing test and getting up is in [`data/wct_platforms_sprint/tests`](../../data/wct_platforms_sprint/tests).

**Speed, open floor.** 200 runs for each row, seeds 570000 to 570199: 8 s of the command, then *stand*. `wct_platforms_getup` has no fast run.

| | `wct_platforms_getup` | **`wct_platforms_sprint`** |
| --- | --- | --- |
| fast run, speed from 2 s on (slowest run) | – | **3.22 m/s** (3.20) |
| fast run, best second | – | **3.32 m/s** |
| fast run, way to stop | – | 1.68 m |
| ordinary run, speed from 2 s on (slowest run) | 2.20 m/s (2.17) | 2.28 m/s (2.25) |
| ordinary run, way to stop | 1.11 m | 1.20 m |
| leaps from nothing in the ordinary run, unpushed and pushed | 0 of 400 | 0 of 400 |
| falls in these runs, in the same with small pushes, in turns out of the fast run and in short fast runs (the old policy is told the ordinary run instead) | 0 of 1,200 | 0 of 1,200 |
| falls when commands change at random, half of them with small pushes (seeds 576000 to 576047) | 3 of 672 | 2 of 672 |

A small push is 0.6 m/s in a random direction every 1.5 s. A leap from nothing is a pelvis above 0.92 m at any time in the 8 s of the command to run over empty floor; the highest here was 0.79 m.

**Pushes in a row.** Up to six hard pushes, the first of 1.8 to 2.8 m/s, each later one 0.6 m/s harder, on free floor of the 12 m Quad with walls; 1,024 robots each, seeds 572000 to 573023.

| | `wct_platforms_getup` | **`wct_platforms_sprint`** | difference (standard error) |
| --- | --- | --- | --- |
| pushes that it stands before it falls | 3.96 | **4.87** | +0.91 (0.06) |
| stands all six | 22 % | **42 %** | +21 points |

**Platforms of set sizes.** One solid box, 3 m wide, stands on an open floor; the robot is told to run straight at it from 3 to 3.8 m away. 192 trials each, seeds 1600 to 1791. The time counts from 1 m before the box to 0.5 m behind it.

| height, depth | `wct_platforms_getup`: over | median time | **`wct_platforms_sprint`**: over | median time |
| --- | --- | --- | --- | --- |
| 0.60 m, 0.10 m | 165 | 1.0 s | **191** | 1.0 s |
| 0.60 m, 0.40 m | 164 | 1.2 s | **192** | **0.9 s** |
| 0.76 m, 0.50 m | 185 | 1.0 s | **192** | 1.0 s |
| 0.60 m, 1.10 m | 192 | 5.6 s | 192 | **1.1 s** |
| 0.95 m, 0.40 m | 181 | 4.4 s | **192** | 4.4 s |

**Older crossing test, 12 m Quad, version 4.** 200 trials per platform side, seeds 77000 to 77199; each policy uses the gait and run-up that suit it best, chosen on seeds 100 to 131.

| | `wct_platforms_getup` | **`wct_platforms_sprint`** | difference (standard error for new starts / other sides) |
| --- | --- | --- | --- |
| 16 sides: over | 92.8 % | 91.4 % | −1.4 (0.6 / 2.9) |
| 16 sides: fell | 3.1 % | 3.5 % | +0.4 (0.4 / 1.7) |
| all 23 sides: over | 67.0 % | 65.4 % | −1.7 (0.5 / 2.1) |
| all 23 sides: fell | 5.2 % | 5.3 % | +0.2 (0.4 / 2.0) |

<details>
<summary>Every side, of 200 trials</summary>

| platform, side | `wct_platforms_getup`: approach | over | fell | **`wct_platforms_sprint`**: approach | over | fell |
|---|---|---|---|---|---|---|
| `lt_deck` E | run 2.1 m | 135 | 14 | walk 0.6 m | 148 | 25 |
| `ltb_top` E | walk 1.3 m | 200 | 0 | walk 0.9 m | 195 | 4 |
| `ltb_top` N | walk 1.3 m | 200 | 0 | walk 2.6 m | 199 | 0 |
| `ltb_top` S | walk 0.6 m | 193 | 1 | walk 0.9 m | 200 | 0 |
| `ltb_top` W | walk 2.1 m | 198 | 0 | walk 2.1 m | 193 | 0 |
| `lzb_top` N | walk 0.9 m | 198 | 0 | walk 0.9 m | 200 | 0 |
| `lzb_top` S | walk 2.1 m | 199 | 1 | walk 2.1 m | 199 | 1 |
| `rt_top` E | run 1.3 m | 162 | 15 | walk 0.6 m | 143 | 22 |
| `rt_top` N | walk 0.9 m | 181 | 6 | walk 0.9 m | 128 | 42 |
| `rt_top` W | walk 1.7 m | 191 | 2 | walk 2.1 m | 145 | 5 |
| `rtb_top` W | run 1.3 m | 195 | 3 | walk 0.9 m | 197 | 1 |
| `sl_deck` N | run 2.1 m | 186 | 8 | walk 1.3 m | 197 | 1 |
| `sp_top` E | walk 2.6 m | 192 | 5 | walk 2.6 m | 197 | 2 |
| `sp_top` W | walk 2.1 m | 199 | 1 | walk 2.1 m | 198 | 1 |
| `tcn_plank` N | run 1.3 m | 194 | 3 | run 0.6 m | 191 | 4 |
| `tcn_plank` S | run 1.3 m | 147 | 39 | run 0.6 m | 196 | 4 |
| `bn_top` N * | walk 3.0 m | 0 | 35 | run 2.1 m | 0 | 92 |
| `fl_L_top` N * | walk 2.1 m | 0 | 0 | walk 2.1 m | 0 | 0 |
| `fl_R_top` S * | walk 2.6 m | 0 | 0 | walk 2.6 m | 0 | 0 |
| `lbay_deck` S * | walk 3.0 m | 0 | 0 | walk 3.0 m | 0 | 0 |
| `rtb_top` N * | run 1.3 m | 114 | 32 | run 0.6 m | 82 | 7 |
| `ss_S_top` S * | run 2.1 m | 0 | 72 | run 1.3 m | 0 | 34 |
| `tc_deck` S * | walk 2.1 m | 0 | 0 | walk 2.1 m | 0 | 0 |

`*`: not among the 16 sides, which were fixed before the test of `wct_platforms`. On four of these the run-up has no free floor to start from.

</details>

**Getting up.** The same test as for `wct_platforms_getup`, seeds 571000 to 571511. Counts, shares and 95 % Wilson intervals.

| on its feet within 10 s | `wct_platforms_getup` | **`wct_platforms_sprint`** |
| --- | --- | --- |
| **lying still**, all | 507 of 512: 99 % (98 to 100) | 512 of 512: 100 % (99 to 100) |
| lying: median time to get up | 1.5 s | 1.2 s |
| **after a push**, falls | 305 of 382: 80 % (76 to 84) | 250 of 293: 85 % (81 to 89) |
| after a push: median time to get up | 1.9 s | 1.4 s |
| control: placed standing | 16 of 16 | 16 of 16 |
| control: lying, the policy off | 0 of 16 | 0 of 16 |

**Games of version 2.** Both policies in the same 1,296 chases, the fixed rules on both sides: against `wct_moves_robust_s2`, `wct_walls_clean_s4` and `wct_platforms`, in nine arenas, as chaser and as evader, from the starts 540072 to 540095.

| | `wct_platforms_getup` | **`wct_platforms_sprint`** | difference (standard error) |
| --- | --- | --- | --- |
| chases lost by a fall or a step out of the arena | 3 of 1,296 | **0 of 1,296** | −0.23 points (0.13) |
| as chaser: catches the others sooner by | | | 0.0 s (0.3) |
| as evader: stays free longer by | | | 0.1 s (0.2) |

So the quicker crossings do not change these games: the driver seldom takes a crossing, and only if it saves two seconds.

I played the whole league of 31 December with it, on the seeds of its draw (6770603): 2,592 chases in nine arenas against the nine others whose networks I have. The original run omitted SONIC because its networks were unavailable to the runner. The benchmark team replayed all 2,592 submitted games and played the remaining 288 against SONIC on the same draw. The [league](../../LEADERBOARD.md#cerebellums) includes all ten opponents. The comparison below keeps the original eight common opponents. The programs of 23 of the chases crashed on the computer cluster; only these were played again. Against the eight opponents that both have met, on the same starts:

| 2,304 chases each | `wct_platforms_getup` | `wct_platforms_sprint` |
|---|---|---|
| mean time as the chaser (shorter is better) | 11.2 s | 10.9 s |
| mean time as the evader (longer is better) | 14.2 s | 14.0 s |
| chases that it lost by a fall or by leaving the arena | 6 | 13 |

The gain per chase is 0.1 s with a standard error of 0.15 s over the 16 starts, so the two are level.

**Ground that goes up and down** (`humanoid/ground.py`, 24 trials each). Here it is worse than `wct_platforms_getup` in one respect, which counts in towns: ledges.

| | `wct_platforms_getup` | **`wct_platforms_sprint`** |
| --- | --- | --- |
| climbs a ledge of 0.45 / 0.60 / 0.70 / 0.80 m | 24 / 24 / 24 / 19 | 24 / 18 / 22 / 17 |
| drops off a ledge of 0.45 / 0.60 / 0.75 m | 24 / 23 / 19 | 22 / 21 / 20 |
| the driver may take it up / down ledges of | 0.70 / 0.60 m | **0.45 / 0.45 m** |
| stairs with a rise of 0.45 / 0.75 m in all | 23 / 19 | 24 / 22 |
| ramps of 10° / 15° / 20° | 24 / 23 / 24 | 24 / 24 / 23 |

## How it was chosen

The limits for the final test were written down before it began: a fast run of at least 2.8 m/s; every older skill no worse than `wct_platforms_getup` by more than two standard errors and two points; no leap from nothing in more than
1 % of the runs; at least 33 proven sides with a median below 5 s; and no more falls in games. It met all of them. The older crossing test shows a small loss all the same, 1.4 points or 2.3 standard errors: above the first bound and below the second.
The ledges had no limit there.

**It is the fifth final test of this work.** Earlier versions had final tests of their own, each on new seeds and with limits set down before. The first (run S) passed. A mean of snapshots broke one limit, for stepping over the boundary line in version 1 of the game; a later mean broke one for falls in version 1 under a driver that used the fast run. Since then the games of version 2, which is what is played now, take the place of both.
The version before this one (run F in the training notes) failed the fourth: with nothing in the way it leapt after some 2.6 s of running, ran at 2.09 m/s where `wct_platforms_getup` runs at 2.20, fell in 5 of 100 runs with small pushes
and turned 11 degrees in the fast run. The limits stayed as they were, a limit for leaps from nothing was added, and training went on with the plain runs.

This version is the only one of nine snapshots of the last round, three each of H and of two sister runs that went on from F, that met a rule set down before they were measured. Many more were compared on development seeds in the rounds before, so the numbers there flatter it, and only the final test counts.
Two parts of the final test were lost to the computers and repeated with the same seeds: one was killed after 3 s, one ran out of its hour before it had printed a result. Seeds of development and of the tests of earlier versions are listed in [`training/README.md`](../../training/README.md#the-policy-wct_platforms_sprint).

## Limits

- Made for this kind of arena and this simulator. It has not been run on a real robot.
- It climbs and drops off ledges less surely than `wct_platforms_getup`, see above. In towns on a hillside that one is the safer choice; there this policy has not played.
- On some sides it is less sure than `wct_platforms_getup`: `rt_top` of the 12 m Quad, a board of 1.37 x 0.77 m: N 128 of 200 over against 181 (and 42 falls against 6), W 145 against 191, E 143 against 162. On `tcn_plank` S it is surer (98 % against 74 %).
- Boards of 0.95 m it does not cross in stride: that takes 4.4 s. In four of the nine arenas it has one proven crossing or none.
- The fast run goes straight ahead and needs 1.7 m to stop, and the driver of the game does not use it.
- It does not keep inside the boundary line by itself: none of its inputs shows the line.
- After a push it gets up in 85 % of the falls, against 100 % from lying still.
- It cannot cross obstacles 1.1 m high, such as the Frontline of the 12 m Quad.
- It sees its surroundings only through a depth image with a range of 3 m, and nothing behind it.
