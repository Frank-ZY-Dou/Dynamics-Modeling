# training: how the policy in policy/ was made

The released policy of Super Visual Mimic (SVM) climbs what it faces, cannot turn on the spot, and in this arena falls
in most games once the boundary walls are there. These scripts retrain it on clips made for the arena. They run with
SVM's repository at commit `6db2a228973fe1f2b6962bb3fbda704062ad55df` (fetched by `humanoid/fetch_svm.py` into
`third_party/svm/source`) and its environment; follow its README for the setup and its motion data.

| script | what it does |
|---|---|
| `php_moves.py` | the moves the released policy lacks (turning on the spot to either side, stepping back), made with the motion matcher of Perceptive Humanoid Parkour (PHP) and checked before use |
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

The policy of match 1 is `wct_moves` with `robust`, seed 2: 100,000 iterations with 4,096 robots, 14.4 h on one A100
80 GB. It needs 39.7 to 40.4 GB of GPU memory, so a 40 GB card is just enough.

```bash
python training/train_wct.py robust --clips wct_moves --env.seed 2 --runner.max-iterations 100001
```

A trained policy may play only after it is measured in the arena, with the commands of
[`../README.md`](../README.md#another-policy): its moves, its proven crossings, and 64 games of the fixed rules without
and with walls. Its falls must be rare, or the games measure the controller instead of the players. The numbers of the
policy in `policy/` are in its [model card](../policy/MODEL_CARD.md).
