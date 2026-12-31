# platforms_crawl: a relay of two controllers in one robot

No network of its own: [`wct_platforms`](../wct_platforms/MODEL_CARD.md) has the robot while it is on its feet, and [SONIC](../sonic/MODEL_CARD.md) while it is on its hands and knees. So it runs up
stairs, climbs onto ledges and drops off them as `wct_platforms` does, and goes through [passages of 0.80 m](../../docs/ARENAS.md#arenas-whose-ground-goes-up-and-down) that a robot of 1.32 m
cannot walk through. It plays as `platforms-crawl` in `benchmark/play.py`; in arenas without low passages it is `wct_platforms`, state for state, and has no place of its own in the league.

SONIC's networks do not come with this folder: `python humanoid/fetch_sonic.py` puts them where they are found. Each part keeps its own licence: Apache-2.0 for `wct_platforms`, the NVIDIA Open
Model License for SONIC.

## How it works

| | |
|---|---|
| down | the driver has the robot stand square before the mouth, or walk straight at it, and gives the command `CRAWL` ([`humanoid/svm.py`](../../humanoid/svm.py)). SONIC takes over from the pose in which it finds the robot, with the gains of its own motors; its planner squats for 0.6 s, crawls slowly for 0.9 s and then at the 0.8 m/s that it is asked for, which gives about 0.45 |
| up | 0.55 m beyond the far mouth `wct_platforms` takes the robot over as it is, on its hands and knees, remembering nothing of what it did before, and stands up within 1.0 to 1.4 s. It was never trained for this: gets up in 5 of 5 trials where the planner's own way from the crawl to a walk did in 1 of 5 |
| code | `RelayPolicy` and `RelayPilot` in [`humanoid/guests.py`](../../humanoid/guests.py); [`meta.json`](meta.json) names the two parts. Any two controllers of this benchmark can be joined like this, the second one if its `meta.json` knows `crawl` |

## What was measured

[`humanoid/ground.py`](../../humanoid/ground.py), 24 trials each, a passage 1 m wide and 1.6 m long, from standing before it to standing behind it:

| roof | 0.70 m | 0.80 m | 0.90 m | 1.00 m |
|---|---|---|---|---|
| got through | 20 of 24 | 24 of 24 | 24 of 24 | 20 of 24 |

The driver uses it for roofs between 0.80 and 0.90 m, where it was done in 9 of 10 trials or more. Under a higher roof it goes in before it is down, and stumbles. The whole way through a wall of
0.4 m takes about six seconds, under a bridge of 1.6 m nine.
