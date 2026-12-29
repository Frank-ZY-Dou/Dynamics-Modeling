# wct_moves_robust_s2: the controller of match 1

A depth-sensing locomotion policy for the Unitree G1 (29 joints), trained for the World Chase Tag arena. It drove both
robots in every game of match 1, and it is the default cerebellum (low-level controller) of this benchmark:
`moves-robust-s2` after `@` in `benchmark/play.py`. A second one is in
[`../policies/wct_walls_clean_s4`](../policies/wct_walls_clean_s4/MODEL_CARD.md). The weights are under the
[Apache License 2.0](../LICENSE). They were trained with code under the same licence, on motions made with a tool and
from motion databases that Amazon FAR released under it ([`../NOTICE`](../NOTICE)).

| file | bytes | sha256 |
|---|---|---|
| `policy.onnx` | 41,841,439 | `475d2737a0ab0e756156b927e6e5d56f809a086d192284cc8314d5c39a3a2772` |
| `meta.json` | 34,095 | `de216977d64bbcafa4c879532eb0f2041b439c0caefc70968320a1d5b71c5f23` |

## What it is

The network of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic) (SVM; [Liu et al., 2026](../docs/REFERENCES.md#liu2026)), retrained. Every 20 ms
it reads ten frames of proprioception (93 numbers each), a 58 x 87 depth image from the head camera, 60 to 80 ms old,
and one of 15 direction commands, and answers with 29 joint targets. It decides by itself when to step, climb or vault.

| | |
|---|---|
| inputs | `history` (1, 10, 93); `depth` (1, 5046), the 58 x 87 image flattened row by row; `command` (1, 15) one-hot |
| output | `action` (1, 29), scaled into joint targets by `meta.json` |
| commands | stand; walk or run forward, 45 or 90 degrees left or right; roll; turn on the spot left or right; step back |
| robot model | the compiled G1 of SVM's release (`humanoid/fetch_svm.py`), MuJoCo 3.16.0 |
| runtime | ONNX Runtime on one CPU thread; no GPU needed |

## How it was made

| | |
|---|---|
| code | SVM's training code at commit `6db2a228973fe1f2b6962bb3fbda704062ad55df`, through [`../training/train_wct.py`](../training/train_wct.py) |
| recipe | `robust`: SVM's own recipe, with a depth camera without noise, randomized motor gains, and pushes of up to 0.3 m/s every 1 to 3 s |
| clips | `wct_moves`: SVM's `parkour16` clips with their terrain rebuilt to look and feel like the arena ([`make_clips.py`](../training/make_clips.py)), and moves the released policy lacks, made with the motion matcher of Perceptive Humanoid Parkour ([Wu et al., 2026](../docs/REFERENCES.md#wu2026)) ([`php_moves.py`](../training/php_moves.py)) |
| run | seed 2, 100,000 iterations with 4,096 simulated robots, 14.4 h on one A100 80 GB, from scratch |

## Evaluation

Held-out clips crossed with the robot on its feet at the end, of 185: 132 on SVM's terrain, 133 on terrain like the arena.

In version 4 of the 12 m arena, with the driver of [`../humanoid/navigate.py`](../humanoid/navigate.py), against the
released SVM policy under the same driver (64 games of the fixed rules each, the chaser on the floor behind the
Frontline, 30 s):

| | tags, no walls | falls, no walls | tags, walls | falls, walls |
|---|---|---|---|---|
| released SVM policy | 16 | 5 | 7 | 56 |
| **this policy** | **32** | **3** | **39** | **1** |

Its driver proved 3 of 26 platform crossings good enough there. The same in version 3 of the arena, which is
superseded (the chaser on the Starter Plate):

| | tags, no walls | falls, no walls | tags, walls | falls, walls |
|---|---|---|---|---|
| released SVM policy | 19 | 11 | 7 | 50 |
| **this policy** | **26** | **0** | **31** | **1** |

Obeys a command within 0.8 m of an obstacle: stand 84 of 90, turn away 55 of 90, turn on the spot 79 of 90. Falls
beside obstacles: 8 of 720. In version 3 its driver proved 3 of 23 platform crossings good enough (at least 90 % success, at most
5 % falls, in 24 trials each from anywhere): [`../data/wct_moves_robust_s2/doors.json`](../version1/data/wct_moves_robust_s2/doors.json).

## The same file that played

- Match 1 was played with this file. Every game record in [`../records/match1_wct_arena`](../version1/records/match1_wct_arena)
  names the policy it used, and the file was not written again after its export, which came three hours before the
  match began.
- `python benchmark/play.py --replay records/match1_wct_arena` plays all 48 games again with it, from the recorded
  replies of the models. Every observation the models saw, every outcome and every recorded state come out as recorded.
- The file holds the network's weights and the names of its tensors. It holds no paths, user names, host names or
  metadata fields.

## Limits

- Made for this arena and this simulator. It has not been run on a real robot.
- It climbs only where its driver has proven a crossing. Elsewhere the driver keeps it on the floor.
- It falls in about 1 game in 64 with walls.
- Its knowledge of the world is a depth image of 3 m. It does not see behind itself.
