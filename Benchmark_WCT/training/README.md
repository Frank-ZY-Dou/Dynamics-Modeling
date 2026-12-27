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
| `train_runups.py` | `train_wct.py robust` with more practice of the run-up: displaced starts, a share of the episodes, thin low decks, a running mean of the weights |
| `average_snapshots.py` | one policy from the mean of several snapshots of a run, to go on from |
| `score_table.py` | the scores of runs side by side: held-out clips crossed, the robot on its feet at the end |
| `evaluate_crossings.py` | two cerebellums side by side: 200 trials on every platform side of the 12 m Quad, and falls in games from other starts |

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

## Before a policy plays

A trained policy may play only after it is measured in the arena, with the commands of
[`../LEADERBOARD.md`](../LEADERBOARD.md#enter-a-cerebellum): its moves, its proven crossings, and 64 games of the fixed
rules without and with walls. Its falls must be rare, or the games between brains measure the controller instead of the
players. The numbers of the policies are in their model cards: [`policy/`](../policy/MODEL_CARD.md),
[`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4/MODEL_CARD.md), [`policies/wct_platforms/`](../policies/wct_platforms/MODEL_CARD.md).
