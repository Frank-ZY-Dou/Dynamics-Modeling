# wct_walls_clean_s4: the controller of match 2

A second depth-sensing locomotion policy for the Unitree G1 (29 joints), trained for the World Chase Tag arena with its
boundary walls. It is the second cerebellum (low-level controller) of this benchmark: `walls-clean-s4` after `@` in
`benchmark/play.py`. The weights are under the [Apache License 2.0](../../LICENSE). They were trained with code
under the same licence, on motions made with a tool and from motion databases that Amazon FAR released under it
([`../../NOTICE`](../../NOTICE)).

| file | bytes | sha256 |
|---|---|---|
| `policy.onnx` | 41,841,439 | `77ec8cc95ad57d755d72dd9099733338e913475d55596dbe875b52f7f31fb839` |
| `meta.json` | 34,088 | `398bc0885163958121c9bf8dcd7d79798eaae850384ef2d988b6b05f52245143` |

## What it is

The same network ([Liu et al., 2026](../../docs/REFERENCES.md#liu2026)) and the same interface as [`wct_moves_robust_s2`](../../policy/MODEL_CARD.md): ten frames of
proprioception, a 58 x 87 depth image and one of 15 direction commands in, 29 joint targets out, every 20 ms. Either
policy can drive either robot of a game, and the two can meet in one game, each at the controls of its own robot.

| | |
|---|---|
| inputs | `history` (1, 10, 93); `depth` (1, 5046), the 58 x 87 image flattened row by row; `command` (1, 15) one-hot |
| output | `action` (1, 29), scaled into joint targets by `meta.json` |
| commands | stand; walk or run forward, 45 or 90 degrees left or right; roll; turn on the spot left or right; step back |
| robot model | the compiled G1 of SVM's release (`humanoid/fetch_svm.py`), MuJoCo 3.16.0 |
| runtime | ONNX Runtime on one CPU thread; no GPU needed |

## How it was made, and what differs from the first policy

| | this policy | `wct_moves_robust_s2` |
|---|---|---|
| code | SVM's training code at commit `6db2a228973fe1f2b6962bb3fbda704062ad55df`, through [`train_wct.py`](../../training/train_wct.py) | the same |
| clips | `wct_walls`: the clips of `wct_moves`, with one to four walls of 2 m round the motions that stay on the floor ([`make_walls.py`](../../training/make_walls.py)) | `wct_moves`: no walls |
| recipe | `clean`: SVM's own recipe with a depth camera without noise | `robust`: `clean`, with randomized motor gains and pushes of up to 0.3 m/s |
| run | seed 4, 100,000 iterations with 4,096 simulated robots, from scratch, about 17 h on one A100 40 GB in two chained jobs | seed 2, 100,000 iterations, 14.4 h on one A100 80 GB |

## Evaluation

Held-out clips crossed with the robot on its feet at the end, of 185: 140 on SVM's terrain, 146 on terrain like the arena
(the first policy: 132 and 133).

In version 4 of the 12 m arena, with the driver of [`../../humanoid/navigate.py`](../../humanoid/navigate.py), 64 games of
the fixed rules on both sides, the chaser on the floor behind the Frontline, 30 s:

| | tags, no walls | falls, no walls | tags, walls | falls, walls |
|---|---|---|---|---|
| released SVM policy | 16 | 5 | 7 | 56 |
| `wct_moves_robust_s2` | 32 | 3 | 39 | 1 |
| **this policy** | **41** | **0** | **32** | **0** |

Its driver proved 0 of 23 platform crossings good enough there. The same in version 3 of the arena, which is
superseded (the chaser on the Starter Plate):

| | tags, no walls | falls, no walls | tags, walls | falls, walls |
|---|---|---|---|---|
| released SVM policy | 19 | 11 | 7 | 50 |
| `wct_moves_robust_s2` | 26 | 0 | 31 | 1 |
| **this policy** | **35** | **1** | **38** | **0** |

Obeys a command within 0.8 m of an obstacle: stand 84 of 90, turn away 67 of 90, turn on the spot 76 of 90. Falls
beside obstacles: 8 of 720. In version 3 its driver proved 2 of 22 platform crossings good enough (at least 90 % success, at most
5 % falls, in 24 trials each from anywhere):
[`../../data/wct_walls_clean_s4/doors.json`](../../version1/data/wct_walls_clean_s4/doors.json).

Against the other cerebellums, each robot under its own and the fixed rules on both sides: see
[the leaderboard](../../version1/LEADERBOARD.md#cerebellums).

## The same file that played

- Match 2 was played with this file. Every game record in
  [`../../records/match2_walls_clean_s4`](../../version1/records/match2_walls_clean_s4) names the policy it used, and the file was
  not written again after its export, which came almost four hours before the match began.
- `python benchmark/play.py --replay records/match2_walls_clean_s4` plays all 48 games again with it, from the recorded
  replies of the models. Every observation the models saw, every outcome and every recorded state come out as recorded.
- In [`../../records/cerebellums_fixed_rules`](../../version1/records/cerebellums_fixed_rules) it drives one robot of a game while
  another policy drives the other.
- The file holds the network's weights and the names of its tensors. It holds no paths, user names, host names or
  metadata fields.

## Limits

- Made for this arena and this simulator. It has not been run on a real robot.
- It was trained without randomized motor gains and without pushes, and has not been tested under either. In the 128
  games of the fixed rules it fell once.
- It climbs only where its driver has proven a crossing: 2 crossings, one fewer than the first policy.
- Its knowledge of the world is a depth image of 3 m. It does not see behind itself.
