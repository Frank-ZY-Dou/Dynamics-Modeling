# training: how the policies in policy/ and policies/ were made

The released policy of Super Visual Mimic (SVM; [Liu et al., 2026](../docs/REFERENCES.md#liu2026)) climbs what it faces, cannot turn on the spot, and in this arena falls
in most games once the boundary walls are there. These scripts retrain it on clips made for the arena. They run with
SVM's repository at commit `6db2a228973fe1f2b6962bb3fbda704062ad55df` (fetched by `humanoid/fetch_svm.py` into
`third_party/svm/source`) and its environment; follow its README for the setup and its motion data. SVM builds on SuperMimic
([Liao et al., 2026](../docs/REFERENCES.md#liao2026)) and trains in mjlab ([Zakka et al., 2026](../docs/REFERENCES.md#zakka2026)).

| script | what it does |
|---|---|
| `php_moves.py` | the moves the released policy lacks (turning on the spot to either side, stepping back), made with the motion matcher of Perceptive Humanoid Parkour (PHP; [Wu et al., 2026](../docs/REFERENCES.md#wu2026)) and checked before use |
| `make_clips.py` | rebuilds the terrain of SVM's `parkour16` clips to look and feel like the arena (`wct`, `wct_open`) and adds the moves (`wct_moves`) |
| `make_walls.py` | `wct_walls`: `wct_moves` with one to four 2 m walls round every floor motion |
| `php_runups.py` | run-ups to a platform as the driver of a chase leaves them; `make_clips.py` turns them into clips |
| `php_sprints.py` | fast straight runs under a command of their own (14), and plain runs over empty floor (`--plain`), for `make_clips.py --sprints` |
| `php_crossings.py` | platforms crossed without stopping: climbs played faster, vaults and a hurdle, from short run-ups |
| `record_crossings.py` | clips of a policy's own crossings of high platforms that are short along the way |
| `clip_sets.py` | small changes to a clip set: leave out groups, or clips that sink into a platform; longer commands to turn |
| `show_clips.py` | pictures of the clip sets, and the depth image the policy would see |
| `train_wct.py` | one training run: `svm train` with one of three recipes |
| `getup_expert.py` | an expert that gets up from any pose on the floor, trained with PPO, and the clips `getup__*` of its motions |
| `stop_expert.py` | an expert that stops from a run in a short distance, trained on from the one above, and the clips `stop__*` of its motions |
| `board_expert.py` | an expert that runs over a wide platform without stopping, trained with PPO, and the clips `near58frun*` of its motions |
| `train_runups.py` | `train_wct.py robust` with more practice of the run-up: displaced starts, a share of the episodes, thin low decks, a running mean of the weights; a share of the episodes each on get-up clips, on fast runs, on platforms crossed without stopping and on running over a board; and hard pushes |
| `train_opponent.py` | `train_wct.py robust` with another robot in the depth image that is not in the world, so that a controller no longer holds back from the one that it chases |
| `average_snapshots.py` | one policy from the mean of several snapshots |
| `evaluate_sprint.py` | how fast a cerebellum runs, whether it falls when its commands change, and how many hard pushes in a row it stands |
| `score_table.py` | the scores of runs side by side: held-out clips crossed, the robot on its feet at the end |
| [`../version1/training/evaluate_crossings.py`](../version1/training/evaluate_crossings.py) | two cerebellums side by side: 200 trials on every platform side of the 12 m Quad, and falls in games from other starts |
| [`../version1/training/evaluate_getup.py`](../version1/training/evaluate_getup.py) | whether a cerebellum gets up: from lying still, and after a push |
| [`../version1/training/evaluate_line.py`](../version1/training/evaluate_line.py) | how often a robot steps over the boundary line, with the present driver and, as an experiment, with one that treats the line as an obstacle |

| recipe | what it changes |
|---|---|
| `plain` | nothing: SVM's own recipe |
| `clean` | a depth camera without noise. The noise model drops most pixels on the edges of thin boards, and the games are simulated |
| `robust` | `clean`, with randomized motor gains and pushes of up to 0.3 m/s every 1 to 3 s, because two robots collide |

The policy of match 1 (`policy/`) is `wct_moves` with `robust`, seed 2: 100,000 iterations with 4,096 robots, 14.4 h on
one A100 80 GB. The policy of match 2 (`policies/wct_walls_clean_s4/`) is `wct_walls` with `clean`, seed 4: the same
number of iterations and robots, about 17 h on one A100 40 GB. A run needs 39.7 to 40.4 GB of GPU memory, so a 40 GB
card is just enough.

```bash
python training/train_wct.py robust --clips wct_moves --env.seed 2 --runner.max-iterations 100001
python training/train_wct.py clean --clips wct_walls --env.seed 4 --runner.max-iterations 100001
```

## The policy `wct_platforms`

`policies/wct_platforms/` was made in three steps, each run on one A100 80 GB:

```bash
# the clips: run-ups for step 1, and more low, thin decks for step 3
python training/php_runups.py --out DATA/runups --jobs 32                     # with the Python of PHP's environment
python training/php_runups.py --low-decks --out DATA/runups_low --jobs 32
python training/make_clips.py --moves DATA/runups --base DATA/wct_moves --out DATA/wct_runups
python training/make_clips.py --moves DATA/runups_low --base DATA/wct_moves --out DATA/wct_runups_low --low-decks

# 1. from scratch; stopped after the snapshot at 50,000 iterations (6.6 h)
python training/train_runups.py --starts --share .25 --clips wct_runups --env.seed 2 --runner.max-iterations 100001 \
    --runner.snapshot-interval 5000
# 2. the mean of its policies from 20,000 to 50,000 iterations
python training/average_snapshots.py MEAN SNAPSHOTS/{20000,25000,30000,35000,40000,45000,50000}
# 3. on from there; the snapshot at 7,500 iterations (1 h) is the policy
python training/train_runups.py --starts --share .25 --thin .6 --low-share .20 --ema 0.9995 --clips wct_runups_low --env.seed 333 \
    --runner.max-iterations 20001 --runner.snapshot-interval 2500 --runner.init-from MEAN
```

`evaluate_crossings.py` compares it with the policy of match 1: `choose` and `crossings` for each of the two, `chases` for each, then `report`.
The numbers are in its [model card](../policies/wct_platforms/MODEL_CARD.md).

## The policy `wct_platforms_getup`

`policies/wct_platforms_getup/` is `wct_platforms`, trained on with clips of getting up. The steps are: train an expert that gets
up, record its motions as clips, train the policy on them in four runs, and take the mean of the weights.

**1. The expert.** It is a separate policy, used only to make clips. It is trained with PPO, has no reference motion and no
camera, and sees the true state of the robot. The first stage learns to get up, the second to stand still afterwards. Both
stages were stopped early, and their snapshots at 1,500 and 500 iterations are used; together they took less than half an hour on one L40S.

```bash
python training/getup_expert.py train rise  --data DATA --out RISE  --seed 3  --iterations 4000                              # used at 1,500
python training/getup_expert.py train still --data DATA --out STILL --seed 12 --iterations 2000 --init RISE/at_1500.pt        # used at 500
```

**2. The clips.** Each set holds the clips of `wct_runups_low` and the new ones, a tenth of which are held out.

```bash
python training/getup_expert.py record rise  RISE/at_1500.pt --data DATA --base wct_runups_low --out getup_rise   --count 900
python training/getup_expert.py record still STILL/at_500.pt --data DATA --base wct_runups_low --out getup_still  --count 900
python training/getup_expert.py record still STILL/at_500.pt --data DATA --base wct_runups_low --out getup_beside --count 1200 --beside .6
```

The seed of the simulation was not fixed when our clips were recorded, so a repeat gives other clips of the same kind.

| set | get-up clips for training | what they show |
|---|---|---|
| `getup_rise` | 810 | the expert of the first stage: upright at the end, but not always still |
| `getup_still` | 810 | the final expert: upright and still for the last second |
| `getup_beside` | 1,080 | the same expert; of all 1,200 clips recorded, 718 are beside furniture of the arena, at a median distance of 0.14 m |

**3. Four training runs.** `PLATFORMS` is the snapshot at 7,500 iterations that became `wct_platforms`. Runs A1 to A3 are a chain,
each from a snapshot of the one before, on one A100 80 GB. Run B starts from `PLATFORMS` again, on one L40S 48 GB (5,000 iterations
in about an hour).

| run | starts from | clips | share of the episodes on get-up clips, at least | snapshots used |
|---|---|---|---|---|
| A1 | `PLATFORMS` | `getup_rise` | 35 % | 2,500 |
| A2 | A1 at 2,500 | `getup_still` | 25 % | 1,250 |
| A3 | A2 at 1,250 | `getup_still` | 15 % | 1,250 |
| B | `PLATFORMS` | `getup_beside` | 15 % | 1,250 and 2,500 |

```bash
ALL="--starts --thin .667 --ema .998 --runner.snapshot-interval 1250"
python training/train_runups.py $ALL --share .1625 --low-share .0975 --getup-share .35 --hold 200 --clips getup_rise --env.seed 703 \
    --runner.max-iterations 20001 --runner.init-from PLATFORMS
python training/train_runups.py $ALL --share .1875 --low-share .1125 --getup-share .25 --clips getup_still --env.seed 705 \
    --runner.max-iterations 15001 --runner.init-from A1/2500
python training/train_runups.py $ALL --share .25 --low-share .2 --getup-share .15 --clips getup_still --env.seed 707 \
    --runner.max-iterations 10001 --runner.init-from A2/1250
python training/train_runups.py $ALL --share .25 --low-share .2 --getup-share .15 --clips getup_beside --env.seed 803 \
    --runner.max-iterations 5001 --runner.init-from PLATFORMS
```

A1 to A3 were stopped by hand after the snapshots used here. A1 and A2 were run with an earlier version of the script and
`--share .25 --low-share .2`. That version set these two shares first and then shrank them to make room for the get-up clips. The
present version keeps them as asked, so the values above are the ones that give the same sampling: for A1, .25 x (1 - .35) = .1625 and
.2 x (1 - .25) x (1 - .35) = .0975.

**4. The mean of the weights**, and the export:

```bash
python training/average_snapshots.py A A1/2500 A2/1250 A3/1250
python training/average_snapshots.py FINAL A B/1250 B/2500
svm export --checkpoint-dir FINAL --clips wct_moves --out OUT
```

**5. The tests.** Every choice was made on development seeds. After the weights were frozen, the final seeds were played once,
the same for the three policies compared.

| test | development seeds | final seeds |
|---|---|---|
| crossings | 100 to 195 | 60000 to 60199 |
| getting up | 9000 to 9255 | 61000 to 61255 |
| boundary line and other games | 7000 to 7127, 90000 to 90255, 91000 to 91255 | 62000 to 62255 |

Seeds 5000 to 5539, 12000 to 12255 and 20000 to 20255 were used up by the tests of earlier versions, among them the mean `A`.

```bash
python version1/training/evaluate_crossings.py choose    --policy POLICY --out CROSSINGS.json                     # seeds 100 to 131
python version1/training/evaluate_crossings.py crossings --policy POLICY --out CROSSINGS.json --first 60000 --count 200
python version1/training/evaluate_getup.py --policy POLICY --out GETUP.json --first 61000 --count 256
python version1/training/evaluate_line.py play --policy POLICY --doors DOORS.json --out PRESENT.json --first 62000 --count 256
python version1/training/evaluate_line.py play --policy POLICY --doors DOORS.json --out CHANGED.json --first 62000 --count 256 \
    --driver changed --starts PRESENT.json
python version1/training/evaluate_line.py report PRESENT.json CHANGED.json
```

These tests were made in version 1 of the game and run with its code. For the line test, `DOORS.json` is `version1/data/wct_platforms/quad12/doors.json` for `wct_platforms` and for the new policy, and
`version1/data/wct_moves_robust_s2/quad12/doors.json` for the default. The changed driver exists only inside `evaluate_line.py`. The policy has no input that shows the line, so this training does not teach it to stay inside. The
numbers are in the [model card](../policies/wct_platforms_getup/MODEL_CARD.md).

## The policy `wct_platforms_sprint`

`policies/wct_platforms_sprint/` is `wct_platforms_getup`, trained on with clips of a fast run, of quick stops, of platforms crossed
without stopping and of running over a board, and with hard pushes. It is one network of the same shape, and every run goes on practising
the skills learned so far. The way to it was long: 21 runs and seven means of snapshots, and what a run lacked decided on the clips of the next. All of
them are listed here. `GETUP` below is `FINAL` of the section above, the weights of `wct_platforms_getup`.

**1. Quick stops and fast runs.** 900 quick stops come from an expert, and 510 fast runs from the motion matcher. The fast runs have command
14, which no policy trained here had used. They are straight: the policy cannot know of a bend that its command does not name, and learns to drift.

```bash
# the expert that stops: trained on from the get-up expert of the section above
python training/stop_expert.py train --data DATA --out STOP1 --init STILL/at_500.pt --seed 22                       # used at 250
python training/stop_expert.py train --data DATA --out STOP2 --init STOP1/at_250.pt --seed 23 --distance 3          # used at 500
python training/stop_expert.py record STOP2/at_500.pt --data DATA --base getup_still --out getup_stop --count 900
# the fast runs
python training/php_sprints.py --out DATA/sprints --seed 228 --jobs 32                       # with the Python of PHP's environment
python training/make_clips.py --moves DATA/sprints --base DATA/getup_stop --out DATA/wct_sprints --sprints
```

**2. Platforms crossed without stopping.** The motions come from PHP's matcher, three kinds of climb and four of vault and hurdle, and one
group, `near94rthin`, from an earlier mean of this policy (M2 below, exported), because PHP has no motion for a high platform that is short along the
way. Slow climbs under the command to run leave the set, and dash vaults leave it again, because the pelvis passes too low over the platform.

```bash
# php_crossings.py runs with the Python of PHP's environment and writes two faster databases into the folder of PHP's own
export PHP_MOTION_DATABASE_DIR=...
for NAME in climbs vaults high wall vaults_2 deep; do python training/php_crossings.py --set $NAME --out DATA/$NAME --jobs 32; done
svm export --checkpoint-dir M2 --clips wct_moves --out M2_EXPORTED                        # M2: a mean of step 5
python training/record_crossings.py --policy M2_EXPORTED --out DATA/high_short --runs 400 --count 160

ADD="python training/make_clips.py --sprints"
SETS="python training/clip_sets.py"
$SETS without DATA/wct_sprints DATA/base --slow
$ADD --moves DATA/climbs     --base DATA/base    --out DATA/cross_1  &&  $SETS sinking DATA/cross_1 --more .045
$ADD --moves DATA/vaults     --base DATA/cross_1 --out DATA/cross_2  &&  $SETS sinking DATA/cross_2 --more .045
$ADD --moves DATA/high       --base DATA/cross_2 --out DATA/cross_3  &&  $SETS sinking DATA/cross_3 --more .06
$ADD --moves DATA/wall       --base DATA/cross_3 --out DATA/cross_4  &&  $SETS sinking DATA/cross_4 --more .06
$ADD --moves DATA/high_short --base DATA/cross_4 --out DATA/cross_5
$SETS without DATA/cross_5 DATA/base_6 neardash nearvaultd
$ADD --moves DATA/vaults_2   --base DATA/base_6  --out DATA/cross_6  &&  $SETS sinking DATA/cross_6 --more .045
$ADD --moves DATA/deep       --base DATA/cross_6 --out DATA/deeper   &&  $SETS sinking DATA/deeper --more .045
$SETS turns DATA/deeper DATA/cross_7
```

**3. Running over a board.** PHP's climbs end in a crouch, so a platform of 1 m took seconds. These clips come from a second expert, trained
with PPO like the one that gets up, which sees the true state of the robot and is used only to make clips. Eight stages, each from a
snapshot of the one before:

| stage | begin | grow | motors | high | slow | slower | thin | calm |
|---|---|---|---|---|---|---|---|---|
| seed | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 11 |
| used at | 1,500 | 2,200 | 2,500 | 2,750 | 1,000 | 1,500 | 750 | 1,000 |

```bash
EXPERT="python training/board_expert.py"
$EXPERT train begin --data DATA --base cross_7 --out BEGIN
$EXPERT train grow  --data DATA --base cross_7 --out GROW --init BEGIN/at_1500.pt        # and so on, to calm
$EXPERT record CALM/at_1000.pt --data DATA --base cross_7 --out over_thin   --count 800             # boards of 18 mm: 752 clips
$EXPERT record CALM/at_1000.pt --data DATA --base cross_7 --out over_closed --count 400 --closed    # closed platforms: 399 clips
mkdir DATA/over && cp DATA/over_thin/*.npz DATA/over_closed/*.npz DATA/over
$SETS without DATA/cross_7 DATA/base_over near58fdeep near58f200 near76r                 # the slower ways over a wide platform
$ADD --moves DATA/over --base DATA/base_over --out DATA/over_3
```

`over_1` holds 704 clips of an earlier recording, all on boards of 18 mm. `over_2` holds the same motions as `over_3`, but on wider
boards, 1.2 m in the median; in `over_3` four of five were drawn 0.66 to 1.15 m wide. The present scripts make `over_3`.

| set | clips for training | held out | new in it |
|---|---|---|---|
| `wct_sprints` | 4,793 | 675 | stops and fast runs |
| `cross_2` | 5,166 | 714 | climbs of 0.58 m, dash and speed vaults |
| `cross_3` | 5,288 | 728 | climbs of 0.94 m |
| `cross_4` | 5,432 | 744 | a thin wall |
| `cross_5` | 5,576 | 760 | high and short platforms, recorded from M2 |
| `cross_6` | 5,972 | 804 | speed and cat vaults; no dash vaults of our own |
| `cross_7` | 6,570 | 876 | climbs with a longer way on top; longer commands to turn on the spot |
| `over_1` | 6,182 | 826 | running over a board, first recording; without the slower ways over a wide platform |
| `over_2`, `over_3` | 6,584 | 871 | running over a board, second recording |

**Plain runs, added last.** In all these sets a run nearly always leads to a platform. The policy learned from that to leap after some
2.6 s of running, on empty floor too, which its final test brought to light: it ran slower and fell when pushed. 300 clips of the
command to run, straight on for 0.8 to 9 s with nothing in the way, took the fault away:

```bash
python training/php_sprints.py --plain --out DATA/plain --seed 318 --jobs 32                 # with the Python of PHP's environment
$ADD --moves DATA/plain --base DATA/over_3 --out DATA/over_4                                 # 6,854 clips for training, 901 held out
```

The clips of `over_3`, training and held out, by what they show:

| kind | groups | clips |
|---|---|---|
| running over a board of 18 mm, over a closed platform | `near58frun`, `near58frunc` | 752, 399 |
| speed and cat vaults from a run-up, and the same at other heights | `nearvaults`, `nearvaultt`, `nearvaulttband`, `nearvaultc`, `nearvaultcup` | 100, 170, 170, 240, 240 |
| climbs of 0.94 m from a run-up, the same at 1.00 m, high and short platforms | `near94r`, `near94rup`, `near94rthin` | 68, 68, 160 |
| a thin wall from a run-up | `nearhurdle` | 160 |
| low decks and climbs of `wct_runups_low` | `nearstepr`, `nearstepw`, `near58w`, `near58wup` | 240, 120, 140, 140 |
| getting up, quick stops | `getup`, `stop` | 900, 900 |
| fast runs | `sprints`, `sprintl`, `sprintsq`, `sprintx`, `sprintlq`, `sprintxq` | 140, 100, 80, 70, 70, 50 |
| turns on the spot, stops and stops on platforms | `go`, `block`, `spot`, `top` | 120, 160, 80, 35 |
| Super Visual Mimic's own | `locomotion`, `course`, and its climbs, steps, vaults, rolls and jumps | 595, 448, 540 |

**4. Twenty-one training runs**, each on one L40S 48 GB with 4,096 robots. "Used" are the snapshots that went into a mean or a next run; H is
the last run, and its snapshot at 6,250 iterations is the policy.

| run | starts from | clips | options | seed | used |
|---|---|---|---|---|---|
| S | `GETUP` | `wct_sprints` | `$A --sprint-share .10` | 811 | 5,000 |
| P1 | `GETUP` | `wct_sprints` | `$A --sprint-share .10 --shove 2.5` | 812 | 1,250, 2,500 |
| P2 | S at 5,000 | `wct_sprints` | `$A --sprint-share .10 --shove 2.0` | 814 | 1,250, 2,500 |
| C1 | M1 | `cross_2` | `$A --sprint-share .10 --crossing-share .20 --shove 2.5` | 824 | 2,500 |
| C2 | M1 | `cross_2` | `$B --crossing-share .20` | 826 | 3,125 |
| C3, C4 | M1 | `cross_3` | `$B --crossing-share .22` | 827, 828 | 2,500, 3,125 of each |
| C5 | M2 | `cross_4` | `$B --crossing-share .24` | 829 | 1,250, 2,500 |
| C6 | M3 | `cross_5` | `$B --crossing-share .27 --actor-lr 1e-4` | 843 | 625, 1,250 |
| C7 | M4 | `cross_5` | `$C --ema .998 --actor-lr 5e-5` | 851 | 624, 1,248 |
| C8 | M4 | `cross_5` | `$C --ema .998 --actor-lr 1e-4` | 852 | 624 |
| C9 | M5 | `cross_6` | `$C --ema .998 --actor-lr 1e-4` | 861 | 2,500 |
| C10 | M5 | `cross_6` | `$C --ema .998 --actor-lr 2e-4` | 862 | 1,875, 2,500 |
| L | M6 | `cross_7` | `$D --actor-lr 1e-4` | none | 10,000 |
| R1 | L at 10,000 | `over_1` | `$D --actor-lr 1e-4 --run-over-share .15` | none | 10,000 |
| R2 | L at 10,000 | `over_1` | `$D --actor-lr 1e-4 --run-over-share .22` | none | 10,000 |
| R3 | R1 at 10,000 | `over_2` | `$D --actor-lr 1e-4 --run-over-share .15` | none | 5,000 |
| R4 | R2 at 10,000 | `over_2` | `$D --actor-lr 1e-4 --run-over-share .22` | none | 5,000 |
| R5 | R1 at 10,000 | `over_2` | `$D --actor-lr 3e-5 --run-over-share .15` | none | 5,000 |
| G | M7 | `over_3` | `$D --actor-lr 1e-4 --run-over-share .15 --lane 1.5` | none | 7,500 |
| H | G at 7,500 | `over_4` | `$E --actor-lr 1e-4 --run-over-share .15 --lane 1.5 --plain-share .12` | none | 6,250: the policy |

```bash
A="--starts --thin .667 --ema .998 --share .25 --low-share .2 --getup-share .15"
B="--starts --thin .667 --ema .998 --share .25 --low-share .22 --getup-share .15 --sprint-share .08 --shove 2.5"
C="--starts --thin .667 --share .20 --low-share .20 --getup-share .12 --sprint-share .06 --crossing-share .24 --shove 2.5"
D="$C --ema .999 --thin-high .6 --limit 1.0 --cool-from 20000 --cool-to 40000"
E="$C --ema .999 --thin-high .6 --limit 1.0 --cool-from 2500 --cool-to 7500"
# for example P1 and H
python training/train_runups.py $A --sprint-share .10 --shove 2.5 --clips wct_sprints --env.seed 812 \
    --runner.snapshot-interval 1250 --runner.max-iterations 7501 --runner.init-from GETUP
python training/train_runups.py $E --actor-lr 1e-4 --run-over-share .15 --lane 1.5 --plain-share .12 --clips over_4 \
    --runner.snapshot-interval 1250 --runner.max-iterations 7501 --runner.init-from G/7500
```

Snapshots were written every 1,250 iterations in S, P1, P2, C1 and H, every 312 in C7 and C8, every 625 in the other runs C and every
2,500 from L to G. S to C10 were asked for 1,249 to 10,001 iterations; S was stopped by hand after 5,000. L to G were asked for
40,001 and stopped by hand too. H ran to its end, 7,500, in 64 minutes. None of the runs was interrupted and started again.

In H the steps of the policy shrink between iterations 2,500 and 7,500, down to 5 %; at 6,250 they were at 29 %. In L to G they would have
shrunk from 20,000 on, which none of the snapshots used here had reached.

All runs have `--ema`, so a snapshot holds the policy twice: `actor.pt`, the running mean of the weights, and `actor_raw.pt`, the last
weights. Everything here uses `actor.pt`: the starts of the next runs, the means below and the export. The policy is thus the running
mean of H at 6,250 iterations, with a decay of .999 per update, or about the last 2,500 iterations.
The critic and the model of the dynamics are saved without a mean.

**5. The means of the weights.** A snapshot named twice counts twice. The critic and the model of the dynamics are those of the last one named.

```bash
MEAN="python training/average_snapshots.py"
$MEAN M1 P1/1250 P1/2500 P2/1250 P2/2500
$MEAN M2 C1/2500 C2/3125 C3/2500 C3/3125 C4/2500 C4/3125
$MEAN M3 M2 M2 C5/1250 C5/2500
$MEAN M4 M2 M3 C6/625 C6/1250
$MEAN M5 C8/624 C7/1248 C7/624
$MEAN M6 M5 C9/2500 C10/1875 C10/2500
$MEAN M7 L/10000 R1/10000 R2/10000 R3/5000 R4/5000 R5/5000
svm export --checkpoint-dir H/6250 --clips wct_moves --out OUT
```

**6. What a repeat does not give back.**

- The runs from L on had no `--env.seed`, so their random numbers cannot be drawn again. The others are not exact to the bit either: training
  on a GPU is not.
- The simulation in which the expert's motions were recorded had no fixed seed. `board_expert.py` now fixes it, so a repeat gives other clips of the
  same kind.
- The scripts grew along the way, and these are their last versions. C1 to C4 counted other frames into `--crossing-share`:
  only beside tops above 0.45 m, and C2 also in Super Visual Mimic's climbs of 0.94 and 1.00 m. R1 and R2 missed the
  board in 1 % of the terrains of the new clips, which stayed thicker than 18 mm there. The first stages of the expert ran with earlier
  versions of its task, the first one without the platforms that grow. `over_1` was recorded with a stricter rule for the height of the pelvis.
- Which snapshots went on, what was averaged and which clips came next was decided on development seeds, among many more runs than these. So the
  numbers on development seeds flatter the policy.

| test | development seeds |
|---|---|
| crossings | 100 to 195, 300 to 683, 700 to 827, 830 to 1085, 2000 to 4303 |
| moves and proven crossings of the arenas | 1000 to 1047, 1200 to 1215, 1300 to 1315, 1400 to 1415 |
| platforms of set sizes | 0 to 291, 400 to 799 |
| pushes | 2000 to 2255, 3000 to 4303, 5400 to 6423 |
| getting up, also after a push | 9000 to 9127, 16000 to 21135 |
| fast runs | 520000 to 525049 |
| games | 540000 to 540047 |

Four earlier versions had final tests of their own and used up these seeds: 73000 to 76199, 510000 to 514047, 530000 to 536047, 550000 to 556047,
560000 to 566047, 800 to 991 and 1200 to 1391 (platforms of set sizes), 1500 to 1531 (arenas) and 540048 to 540071 (games). Earlier versions had final tests of their own, each on new seeds and with limits set down before. Run S passed. A mean of snapshots broke one limit, for stepping over the boundary line in version 1 of the game; a later mean broke one for falls in version 1 under a driver that used the fast run. Since then the games of version 2, which is what is played now, take the place of both. The fourth was F, a run from R5 at 2,500 iterations on `over_3`, at
22,500: it leapt from nothing while running over empty floor, ran slower than `wct_platforms_getup` and fell more often when pushed there.
G, on the same clips, did not leap in 24 such runs at 7,500 but crossed less safely; H, with the plain runs, goes on from there.
Before its final test, a candidate had to hold its own against `wct_platforms_getup` on seeds 1000 to 1191 (platforms of set sizes), 1600 to
1615 (arenas), 4400 to 4527 (crossings), 6424 to 6935 (pushes) and 21136 to 21903 (getting up). Three did so on the same seeds: the first fell
behind at getting up after a push and was dropped, the second was F, the third is the policy.
The seeds and the numbers of the final test are in the [model card](../policies/wct_platforms_sprint/MODEL_CARD.md).

```bash
python training/evaluate_sprint.py --policy policies/wct_platforms_sprint --out NEW.json
python training/evaluate_sprint.py --policy policies/wct_platforms_getup  --out OLD.json --fast 6      # it has no fast run: it is told to run
python training/evaluate_sprint.py --report OLD.json NEW.json
```

## Before a policy plays

A trained policy may play only after it is measured, with the commands of
[`../CONTRIBUTING.md`](../CONTRIBUTING.md#enter-a-cerebellum): how it answers its commands, its moves and its proven crossings. Its falls must be rare, or the games between brains measure the controller instead of the
players. The numbers of the policies are in their model cards: [`policy/`](../policy/MODEL_CARD.md),
[`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4/MODEL_CARD.md), [`policies/wct_platforms/`](../policies/wct_platforms/MODEL_CARD.md),
[`policies/wct_platforms_getup/`](../policies/wct_platforms_getup/MODEL_CARD.md), [`policies/wct_platforms_sprint/`](../policies/wct_platforms_sprint/MODEL_CARD.md).

## The policy `wct_moves_opponent`

`policies/wct_moves_opponent/` is `wct_moves_robust_s2`, trained on for 10,000 iterations with another robot in its depth image on half of the terrains.
`REFERENCE` is the snapshot at 100,000 iterations that became `wct_moves_robust_s2`:

```bash
python training/train_opponent.py --share 0.5 --clips wct_moves --env.seed 22 --num-envs 3072 --runner.policy.batch-size 3072 \
    --runner.snapshot-interval 2500 --runner.max-iterations 10001 --runner.init-from REFERENCE
svm export --checkpoint-dir SNAPSHOT/10000 --out OUT
```

It took 1 h 48 min on one A100 40 GB. With 3,072 robots in place of 4,096 the second robot fits into 40 GB. The four snapshots played
96 chases each from starts that are used for nothing else, and the last one, which did best, is used. What came of it, from other starts, is in its [model card](../policies/wct_moves_opponent/MODEL_CARD.md).
