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
| `show_clips.py` | pictures of the clip sets, and the depth image the policy would see |
| `train_wct.py` | one training run: `svm train` with one of three recipes |
| `getup_expert.py` | an expert that gets up from any pose on the floor, trained with PPO, and the clips `getup__*` of its motions |
| `train_runups.py` | `train_wct.py robust` with more practice of the run-up: displaced starts, a share of the episodes, thin low decks, a running mean of the weights; and a share of the episodes on get-up clips |
| `train_opponent.py` | `train_wct.py robust` with another robot in the depth image that is not in the world, so that a controller no longer holds back from the one that it chases |
| `average_snapshots.py` | one policy from the mean of several snapshots |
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

## Before a policy plays

A trained policy may play only after it is measured, with the commands of
[`../CONTRIBUTING.md`](../CONTRIBUTING.md#enter-a-cerebellum): how it answers its commands, its moves and its proven crossings. Its falls must be rare, or the games between brains measure the controller instead of the
players. The numbers of the policies are in their model cards: [`policy/`](../policy/MODEL_CARD.md),
[`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4/MODEL_CARD.md), [`policies/wct_platforms/`](../policies/wct_platforms/MODEL_CARD.md),
[`policies/wct_platforms_getup/`](../policies/wct_platforms_getup/MODEL_CARD.md).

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
