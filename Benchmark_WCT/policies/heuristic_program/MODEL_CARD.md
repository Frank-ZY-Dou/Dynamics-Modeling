# heuristic_program: a cerebellum that is a program

A controller for the Unitree G1 (29 joints) **without a neural network at run time**: rules, a small map of the ground that it makes from the depth image, and tables of numbers, in 445 lines of NumPy
([`humanoid/heuristic.py`](../../humanoid/heuristic.py)). It plays as `heuristic-program` in `benchmark/play.py`. Code and tables are under the [Apache License 2.0](../../LICENSE).

**Where its numbers come from.** The rules were written as code; the 595,542 numbers in the tables were fitted by least squares to the answers of a neural teacher, which was trained for this purpose with PPO
([Schulman et al., 2017](../../docs/REFERENCES.md#schulman2017)). So this is no proof that a controller can do without neural networks: one was needed to find the numbers, and none is needed to play.
The way of working, a program that a coding agent improves from its failures and a ledger of trials, follows [Weng (2026)](../../docs/REFERENCES.md#weng2026). The agent was Claude Code with Claude Opus 5.6.

| file | what |
|---|---|
| `tables.npz` | `gains` (9 tables of 4,074 x 16 numbers), `speed` (2,962 x 3) |
| `grip.npz` | the weights of 14 signals that tell slippery ground |
| `meta.json` | joints, gains of the motors, speeds that the orders ask for |
| `SHA256SUMS` | checksums of the three |

## How it works

It gets what every controller here gets, every 20 ms: gravity, gyroscope, joints, its own last answer, a late depth image and the order. It is not told its speed, its place or the ground.

| part | what it does |
|---|---|
| `Grip` | notices from its own senses, above all a loaded foot that slides, that the ground is slippery, and then walks where it is told to run |
| `Course` | keeps account of what the robot has turned too little and of how far it is beside its line, and asks for that much more turn |
| `Map` | turns the depth image into points, and keeps a map of heights that moves along; the ground ahead of either foot is read from it |
| `Pace` | its speed, made by a table from the last speed and from what the legs feel |
| `Law` | joint targets = the sum, over conditions ("I am lifted", "the other leg pushes", a part of the stride), of condition x (signals x table) |

Both legs use the same tables: the right half of the robot is seen in a mirror. There are nine tables, one for each kind of order: stand, walk, walk round, run, run round, turn on the spot, step back, and two for setting off.
A step takes 2.6 ms on one core; no GPU and no ONNX Runtime.

## How it was made

1. **The teacher.** PPO with [mjlab](../../docs/REFERENCES.md#zakka2026), 4,096 robots on towns drawn anew by the rules of this benchmark's generator, half an hour to an hour on one NVIDIA A100 for each of its versions, each going on from an earlier one. It is told the true
   height of the ground around it, which no controller here may know; it made answers to learn from, and never plays. Later versions were also rewarded for staying near what the program could do.
2. **The fit.** The program itself is at the controls of 5,120 simulated robots; in each state the teacher says what it would have done, and the tables are solved for by least squares (DAgger). Five fits one after another, 90 to 100 rounds of 2 s each, half an hour each on one A100, with more and more practice of what it had fallen in:
   setting off, and a turn one way followed at once by a run the other way. Others were tried and dropped.
3. **The rules**, written and changed one at a time, from replays of falls and of robots that left the area. Each was kept only if it passed a test that was written down before.

**Development** used generated towns 113 to 199 and seeds from 10000 on. The league's towns 101 to 112, its starts and its games played no part in it.

## What was measured

The benchmark's own scripts, with the commands of [`CONTRIBUTING.md`](../../CONTRIBUTING.md#enter-a-cerebellum):

| | |
|---|---|
| speeds ([`motion.json`](../../data/heuristic_program/motion.json)) | walks at 1.79 m/s and runs at 2.61 m/s; 0 falls in 64 minutes |
| ledges, 24 trials each | climbs 0.45 m (0.60 m: 12 of 24) and drops off 0.75 m, the highest tried |
| stairs of 0.45 and 0.75 m, ramps of 10, 15 and 20 degrees, gate of 1.35 m | 24 of 24 each |
| platforms (`moves.py`, `doors.py`) | **no crossing is proven**: on the flat it runs round every platform |

Tests of ours in the same simulator:

- **Level ground:** 9 falls in 640 hours of orders that change at random.
- **Towns of development**, 2,272 chases in each role: it fell in 1.1 % as chaser and 0.7 % as evader, and left the area in 2.7 % and 3.6 %.
- **Running under a gate of 1.35 m:** 3 falls in 1,536 runs.
- **Very slippery ground** (friction 0.3; the arenas have 1.0): 15 falls in 13 hours, 131 without `Grip`.

## The league

| | rating | as chaser | as evader | falls, exits | second |
|---|---|---|---|---|---|
| nine flat arenas, 3,168 games | **+4.8 s (+4.2 to +5.4)** | +4.2 | +0.6 | 0.0%, 0.0% | `wct_platforms` +1.5 s |
| twelve towns on a hillside, 3,840 games | **+12.1 s (+11.1 to +13.0)** | +9.5 | +2.5 | 0%, 2% | `wct_platforms_getup` +3.1 s |

Ratings count from `wct_moves_robust_s2`; [the tables](../../LEADERBOARD.md#cerebellums). On the flat `wct_platforms` is the better evader (+1.1).

It has been played with more than one version, and all of it is said here:

| version | processor | nine flat arenas | twelve towns | games |
|---|---|---|---|---|
| first version | with AVX-512 | +4.8 s (+4.2 to +5.5) | +11.7 s (+10.7 to +12.7) | [`league_plays.json`](../../data/heuristic_program/tests/league_plays.json) |
| the same again | EPYC 7H12, no AVX-512 | +4.7 s (+4.1 to +5.3) | +11.6 s (+10.6 to +12.6) | the same file |
| the version handed in, its ledges not yet measured, so that the driver took it over none | EPYC 7H12, no AVX-512 | **+4.8 s (+4.2 to +5.4)** | +12.2 s (+11.3 to +13.1) | flat: `records/league`; towns: the same file |
| **the version handed in, with the ledges that `ground.py` measured** | EPYC 7H12, no AVX-512 | the same: all 3,168 games come out again as recorded | **+12.1 s (+11.1 to +13.0)** | `records/league_towns` |

The two versions differ in the tables for setting off, in two rules (back to the line, slippery ground) and in the practice that the tables were fitted with. In the league they are not shown to differ: before the ledges were measured, the later one was better by 0.5 s in the towns (−0.5 to +1.6) and by 0.2 s on the flat (−0.4 to +0.7), game against game.

## What it cannot do

- It crosses no platform and does not crawl.
- It does not get up. A fall ends its game.
- It is not shown to be the steadier body at equal speed. It walks at 1.8 m/s, the others here at 0.6 to 0.9, and the driver mostly tells a chaser to walk or to turn. In development, a teacher that walked at 1.6 m/s needed 3.6 s less for a chase in the towns than the first one, which walked slower and fell as rarely. So much of its lead comes from that speed.
- It has run in simulation only. Nothing here was tried on a robot.
