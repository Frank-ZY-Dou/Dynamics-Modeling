# wct_moves_opponent: a controller that sees its opponent and does not hold back from it

A depth-sensing locomotion policy for the Unitree G1 (29 joints). It is [`wct_moves_robust_s2`](../../policy/MODEL_CARD.md), the reference cerebellum of this
benchmark, trained further with another robot in its depth image. Controllers that learned on terrain alone
[hold back from an opponent](../../docs/RESULTS.md#controllers-hold-back-from-the-robot-that-they-chase) as from an obstacle; this one has learned that a robot in view is no reason to leave its way. So it is the
first cerebellum here that plays with the other robot in its picture (`"sees_robots": true`). It plays as `moves-opponent` in `benchmark/play.py`. The weights are under the
[Apache License 2.0](../../LICENSE). They were trained with code under the same licence, on motions made with a tool and from motion databases that Amazon FAR
released under it ([`../../NOTICE`](../../NOTICE)).

| file | bytes | sha256 |
|---|---|---|
| `policy.onnx` | 41,841,439 | `ebaeb090d2129569a0adca356f226409a4b0c582d22ce4978d328ac05f79fe4d` |
| `meta.json` | 34,095 | `de216977d64bbcafa4c879532eb0f2041b439c0caefc70968320a1d5b71c5f23` |

## What it is

The same network ([Liu et al., 2026](../../docs/REFERENCES.md#liu2026)) and the same interface as [`wct_moves_robust_s2`](../../policy/MODEL_CARD.md): ten frames of proprioception, a
58 x 87 depth image and one of 15 direction commands in, 29 joint targets out, every 20 ms.

## How it was made

| | |
|---|---|
| code | SVM's training code at commit `6db2a228973fe1f2b6962bb3fbda704062ad55df`, through [`train_opponent.py`](../../training/train_opponent.py) |
| starts from | the snapshot at 100,000 iterations that is `wct_moves_robust_s2` |
| clips and recipe | those of `wct_moves_robust_s2`: `wct_moves`, `robust` |
| what is new | on half of the terrains another robot stands in the depth image, 0.45 to 2.7 m away and up to 32 degrees to the side, in the learner's own posture, turned. It is a picture only: nothing collides with it, and the motion to follow stays the same |
| run | seed 22, 10,000 iterations with 3,072 simulated robots, 1 h 48 min on one A100 40 GB |

It has learned to look past an opponent, not to use what it sees of one: it does not cut it off, and it does not reach out for it.

## Evaluation

The fixed rules steer both robots, no crossings are used, 96 starts in each of the nine arenas. How long the evader stays free, so that less is better for the chaser:

| arena | `wct_moves_robust_s2`, the robots see each other | **this policy, they see each other** | this policy, blanked out | `wct_moves_robust_s2`, blanked out |
|---|---|---|---|---|
| WCT Quad | 11.2 s | 8.5 s | 8.4 s | 8.5 s |
| WCT 8 m Quad | 7.8 s | 7.0 s | 7.0 s | 7.2 s |
| WCT 7 Quad, 2026 | 11.6 s | 10.7 s | 10.7 s | 10.1 s |
| WCT Backyard, 2021 | 16.9 s | 15.9 s | 15.6 s | 14.2 s |
| Blacklist Flight Club, 2018 | 13.4 s | 8.1 s | 7.7 s | 8.1 s |
| WCT 2 arena, 2017 | 15.1 s | 14.9 s | 14.5 s | 14.0 s |
| WCT arena, 2016 | 19.7 s | 15.8 s | 14.6 s | 14.6 s |
| WCT Meetup 13, 2016 | 17.7 s | 14.0 s | 13.2 s | 13.4 s |
| Chainstore, 2015 | 10.9 s | 10.3 s | 9.2 s | 9.6 s |
| **all nine** | **13.8 s** | **11.7 s** | **11.2 s** | **11.1 s** |

With both robots in each other's sight, 96 new starts in each arena, a chase ends 2.1 s (95%: +1.6 to +2.6) earlier than on `wct_moves_robust_s2`, in every one of the nine arenas, and 7 robots run over the line instead of 45. At the moments of the test above it touches the evader within a second and a half in 45 % of 702 if it sees it, and in 48 % if it does not; before the training these were 37 % and 57 %. Not all of the fault is gone: its own sight still costs it 0.5 s (95%: +0.2 to +0.8) a chase.

Its driver proved 3 crossings good enough in the nine arenas, 4 for the reference: [`../../data/wct_moves_opponent`](../../data/wct_moves_opponent).

Held-out clips crossed with the robot on its feet at the end, of 185: 125 on SVM's terrain, 113 on terrain like the arena (the reference: 132 and 133). So the ten thousand iterations have cost it some of its climbing.

Against the other cerebellums, each robot under its own and the fixed rules on both sides: see [the leaderboard](../../LEADERBOARD.md#cerebellums).
