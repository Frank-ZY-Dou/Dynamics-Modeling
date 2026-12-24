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
| `show_clips.py` | pictures of the clip sets, and the depth image the policy would see |
| `train_wct.py` | one training run: `svm train` with one of three recipes |
| `score_table.py` | the scores of runs side by side: held-out clips crossed, the robot on its feet at the end |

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

A trained policy may play only after it is measured in the arena, with the commands of
[`../LEADERBOARD.md`](../LEADERBOARD.md#enter-a-cerebellum): its moves, its proven crossings, and 64 games of the fixed
rules without and with walls. Its falls must be rare, or the games between brains measure the controller instead of the
players. The numbers of both policies are in their model cards: [`policy/`](../policy/MODEL_CARD.md),
[`policies/wct_walls_clean_s4/`](../policies/wct_walls_clean_s4/MODEL_CARD.md).
