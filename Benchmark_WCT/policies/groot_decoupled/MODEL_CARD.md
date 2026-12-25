# groot_decoupled: the decoupled whole-body control of GR00T

The two policies for the legs and the waist of the Unitree G1 that NVIDIA published in
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) and used under GR00T N1.5 and N1.6, at commit
`1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`. One walks at a speed ahead, a speed to the side and a turning rate, the other keeps
the balance where the robot stands; the arms are held still. They are here as they were released. They are blind.

Licensed by NVIDIA Corporation under the NVIDIA Open Model License ([`LICENSE`](LICENSE)); it is not the licence of the rest
of this folder, and use has to agree with [NVIDIA's Trustworthy AI terms](https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/).

| file | bytes | sha256 |
|---|---|---|
| `policy.onnx`, the maker's `GR00T-WholeBodyControl-Walk.onnx` | 1,886,682 | `7c82255b6905ffcc4468fa7f8ddcf7b70db168cf1042107ccab887cb6a8e5407` |
| `balance.onnx`, the maker's `GR00T-WholeBodyControl-Balance.onnx` | 1,886,682 | `f645da599d4ca3d29ed273c8f4712620bb680d34977469ca3aeabe5bb9631c18` |
| `meta.json`, written here | 2,466 | `534995d5f109f5498b6f590e13b8e4bdb60e27b645a26a495eb2e3d1db08bdd5` |

## What it is

| | |
|---|---|
| input | `input` (1, 516): six frames of 86 numbers, the oldest first, all zero at the start. A frame: speed ahead x 2, to the left x 2, turning rate x 0.5; height 0.74 m; roll, pitch and yaw of the body, 0; angular velocity of the pelvis x 0.5 3; gravity in its frame 3; joint angles from the default pose 29; joint speeds x 0.05 29; last action 15 |
| output | `output` (1, 15), x 0.25 radians from the default pose: legs and waist |
| which of the two | `balance.onnx` while the asked speed and turning rate are at most 0.05 in norm, else `policy.onnx` |
| motors | its own gains, much stiffer than those of the reference robot: legs 150, 150, 150, 200, 40, 40 Nm/rad, waist 250, arms 100. The torque limits stay those of the reference robot, which are also those of its own model |
| default pose | its own: straighter knees than the reference robot's (0.3 rad), arms at zero |
| runtime | ONNX Runtime on one CPU thread, 1 ms a control step |

It plays through `GrootPilot` in [`humanoid/guests.py`](../../humanoid/guests.py), term by term after the maker's
`run_mujoco_gear_wbc.py` and `g1_gear_wbc.yaml`.

## What a command means to it

The files do not say what speeds it was trained for, so the fastest that is reliable was looked for on a flat floor. Asked for
1.5 m/s it falls in 10 of 15 runs of 15 s, asked for 1.4 in none; but pushed by up to 0.5 m/s every 1 to 3 s it falls 12 times
in 8 minutes at 1.4, twice at 1.3 and once at 1.2. So it runs at 1.3. The table is `command_velocity` in `meta.json`.

| command | asked for |
|---|---|
| walk, run | 0.9 m/s, 1.3 m/s ahead |
| ... 45, ... 90 degrees | the same speed with 0.785 rad/s, with 1.57 rad/s |
| turn on the spot | 1.57 rad/s |
| step back | 0.6 m/s backwards |
| roll | stand |

## What was checked, and against what

| | |
|---|---|
| layout, scales, default pose, gains, switch | the maker's script and configuration, line by line |
| the whole layout at once | the walking network estimates its own speed from the six frames before it acts. Over 60 s of random commands its estimate is 2.1 and 1.9 times the true speed ahead and to the side, with correlations of 0.99 and 0.97: 2 is the scale of a speed in these networks, so it reads the robot rightly |
| the range of commands | **not known**; see above |

Not the same as in the maker's simulation: the body is the reference robot (hands, motor inertias, no friction in the joints),
not the maker's model with its dexterous hands.

## Evaluation

Alone on a flat floor ([`check_guest.py`](../../humanoid/check_guest.py), 3 runs of each command and each change of command):

| | this policy | `wct_moves_robust_s2` |
|---|---|---|
| walks | 0.80 m/s | 0.91 m/s |
| runs, highest over half a second | 1.15, 1.22 m/s | 2.20, 2.34 m/s |
| turns walking, asked for 90 degrees a second | 74 to 78 | 84 to 87 |
| turns on the spot | 88 to 90 degrees a second | 77 to 93 |
| from a run to standing | 1.0 s, 0.6 m | 1.4 s, 1.5 m |
| falls | 0 of 72 | 0 (of 23, without the roll) |

In 16 minutes of random commands without pushes it did not fall. Its games in the arenas have not been measured yet.

## Limits

- It is blind: it cannot step onto or over anything, and what lies on the floor is a danger to it.
- On a straight run its heading drifts: about 1.3 m off the line after 6 s. The driver corrects that five times a second.
- Its arms do not swing or reach.
- It has been driven here in simulation only.
