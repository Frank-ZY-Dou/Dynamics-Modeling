# holosoma_fastsac: the walking policy of Holosoma

The locomotion policy for the Unitree G1 (29 joints) that comes with [Holosoma](https://github.com/amazon-far/holosoma), the
training and deployment framework of Amazon FAR, at commit `efd76761bf77f864c73b54a09486c882d87638d5`. It was trained with
FastSAC to follow a speed ahead, a speed to the side and a turning rate; Holosoma's own deployment keeps it as the safe second
policy beside others. It is here as it was released. It is blind. Copyright Amazon.com, Inc. or its affiliates;
[Apache License 2.0](../../LICENSE).

| file | bytes | sha256 |
|---|---|---|
| `policy.onnx`, the maker's `fastsac_g1_29dof.onnx` | 895,618 | `8346fd90778439395922a8c7256f24125ae84b8dea949128bac9e23c02bc7717` |
| `meta.json`, written here | 2,877 | `bf6d6c8ca889428c6bddb30e3407c02505e399fb12276b165153d2b5f7156c9e` |

## What it is

| | |
|---|---|
| input | `actor_obs` (1, 100), one frame, in the order of the terms' names: last action 29, angular velocity of the pelvis x 0.25 3, turning rate 1, speed ahead and to the left 2, cosine of the two legs' phases 2, joint angles from the default pose 29, joint speeds x 0.05 29, gravity in the pelvis' frame 3, sine of the phases 2 |
| output | `action` (1, 29), x 0.25 radians from the default pose |
| clock | a period of 1.0 s, the legs half a period apart |
| motors | its own gains, which are those of the reference robot |
| runtime | ONNX Runtime on one CPU thread, 1 ms a control step |

It plays through `HolosomaPilot` in [`humanoid/guests.py`](../../humanoid/guests.py).

## What a command means to it

It was trained for speeds of -1 to 1 m/s and turning rates of -1 to 1 rad/s (`command_ranges` in its own metadata), and is not
asked for more. The table is `command_velocity` in `meta.json`.

| command | asked for |
|---|---|
| walk, run | 0.8 m/s, 1.0 m/s ahead |
| ... 45, ... 90 degrees | the same speed with 0.785 rad/s, with 1.0 rad/s, the most it knows |
| turn on the spot | 1.0 rad/s |
| step back | 0.6 m/s backwards |
| roll | stand |

## What was checked, and against what

| | |
|---|---|
| order of the 100 numbers | the means of the network's own normaliser: gravity's -0.995 stands at place 97, the actions' mirrored means at 0 to 28. That is the order of the names, not the one in which the maker's `observation.py` declares the terms; in that one the robot falls within a second |
| scales, default pose | `observation.py`, `robot.py`, and again the normaliser: under random commands our own means of the 100 numbers agree with those of its training |
| action scale 0.25 | `task.py`; the network's own bounds on its actions are the joint limits divided by 0.25 |
| gains, ranges of the command | the metadata of the file |
| the clock while standing | **assumed**: the code that sets it is not among the files we have. Both legs are held at half a period (cosine -1, sine 0), which fits the normaliser; the robot then stands still. With the clock running it treads on the spot |

## Evaluation

Alone on a flat floor ([`check_guest.py`](../../humanoid/check_guest.py), 3 runs of each command and each change of command):

| | this policy | `wct_moves_robust_s2` |
|---|---|---|
| walks | 0.63 m/s | 0.91 m/s |
| runs, highest over half a second | 0.73, 0.76 m/s | 2.20, 2.34 m/s |
| turns walking, asked for 57 (ours: 90) degrees a second | 49 | 84 to 87 |
| turns on the spot | 50 to 52 degrees a second | 77 to 93 |
| from a run to standing | 0.6 s, 0.3 m | 1.4 s, 1.5 m |
| falls | 0 of 72 | 0 (of 23, without the roll) |

In 8 minutes of random commands with pushes of up to 1 m/s every 1 to 3 s it did not fall. Its games in the arenas have not
been measured yet.

## Limits

- It is slow: it reaches 0.73 m/s when it is asked for its fastest, 1.0 m/s, and 0.78 m/s when asked for more.
- It is blind: it cannot step onto or over anything, and what lies on the floor is a danger to it.
- It has been driven here in simulation only.
