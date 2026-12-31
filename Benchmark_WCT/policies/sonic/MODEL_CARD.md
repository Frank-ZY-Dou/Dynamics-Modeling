# sonic: GEAR-SONIC with its planner

The whole-body controller for the Unitree G1 (29 joints) that NVIDIA published as
[GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) (Luo et al., 2025,
[arXiv:2511.07820](https://arxiv.org/abs/2511.07820)), the default variant, at revision
`6733128a3d8a523b1418b06bca3cdf61c8b0987f`. A planner draws the motion of a robot that walks or runs where it is told; a tracker,
trained on a large collection of human motion, makes the robot do it. The networks play as they were released. They are
blind.

Licensed by NVIDIA Corporation under the NVIDIA Open Model License ([`LICENSE`](LICENSE), part 2); it is not the licence of the
rest of this folder, and use has to agree with
[NVIDIA's Trustworthy AI terms](https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/).

Its three networks are too large for this folder (865 MB). **Fetch them before the first game**: `python humanoid/fetch_sonic.py` puts them into `third_party/sonic/` and checks
them. If you have them already, name their folder in the environment variable `SONIC_FILES`.

| file | bytes | sha256 |
|---|---|---|
| `model_decoder.onnx` | 40,900,688 | `c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed` |
| `model_encoder.onnx` | 50,100,513 | `013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3` |
| `planner_sonic.onnx` | 773,952,989 | `39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea` |

[`meta.json`](meta.json), written here, says how they are driven.

## What it is

| | |
|---|---|
| planner | from four frames of a motion, a mode (0 idle, 1 slow walk, 2 walk, 3 run; of the others we use 4, a squat, and 8, on hands and knees), a speed, a direction to go and one to face: the next seconds of it, 2.1 at most, 30 frames a second. It never sees the robot |
| `model_encoder.onnx` | ten frames of that motion, now to 0.9 s ahead: joint angles, joint speeds, and the pelvis' orientation relative to the robot's own; gives 64 numbers |
| `model_decoder.onnx` | those 64 numbers and ten frames of the robot, the oldest first: angular velocity of the pelvis, joint angles from the default pose, joint speeds, last actions, gravity; gives `action` (1, 29), scaled into radians from the default pose |
| motors | the gains of the reference robot, but for the hip pitch: 99.1 Nm/rad instead of 40.2 (see below). The torque limits stay those of the reference robot |
| runtime | ONNX Runtime on one CPU thread, 55 ms a control step, of which the planner takes 40 (0.2 s, ten times a second); 1.5 GB of memory |

It plays through `SonicPilot` in [`humanoid/guests.py`](../../humanoid/guests.py).

## What a command means to it

An order to the planner, `command_plan` in `meta.json`: mode, speed, direction off the facing, and how far ahead of the motion's
present heading it is to face. The motion turns by a little more than twice that angle a second.

| command | order |
|---|---|
| stand, roll | idle |
| walk | walk at 0.65 m/s, which gives 0.92 |
| run | run at 2.5 m/s, the planner's own choice for a run; at 3.0 the robot falls within 3 s |
| ... 45, ... 90 degrees | the same, facing 20, 40 degrees ahead |
| turn on the spot | slow walk at 0.1 m/s, facing 40 degrees ahead |
| step back | slow walk at 0.4 m/s against the facing |
| crawl, only through [low passages](../../docs/ARENAS.md#arenas-whose-ground-goes-up-and-down) | a squat for 0.6 s, crawling at 0.3 m/s for 0.9 s, then at 0.8 m/s, which gives about 0.45; and up again by way of a squat of 1 s (`crawl` in `meta.json`). Alone it did not get up again often enough to be sent through; it is the knees of [`platforms_crawl`](../platforms_crawl/MODEL_CARD.md) |

## What was checked, and against what

The maker's deployment code is not among the files we have, only its configuration.

| | |
|---|---|
| **from the files** | `observation_config.yaml` and `config.yaml`: the terms, their number and order; frames 0.1 s apart; the pelvis as the anchor. The graph of `model_encoder.onnx`: its first number chooses the kind of motion, which inputs a robot's motion takes |
| **read off the networks' weights** | Isaac Lab's order of the joints (the left and right joint of a pair weigh the same); all angles before all speeds; the orientation as the first two columns of the rotation, row by row; the newest frame last |
| **found by tracking the same motions in different ways** | joint angles absolute, not from the default pose (else the arms are off by just that pose); the orientation of the motion in the robot's frame (the other way round it falls in 1.3 s); the hip pitch driven by the same motor as hip roll and knee, 99.1 Nm/rad and an action scale for 139 Nm (the legs are then 0.13 rad off the motion, else 0.23, and the other joints fit as they are) |
| **assumed** | default pose, the other gains and action scales: those of the reference robot. The planner asked every 0.1 s, its answer blended in over 8 control steps, as reported from the maker's code; that it goes on from 2 control steps ahead; the seed of the planner; all lengths of motion allowed |
| **ours** | a motion that ends in standing is drawn once and held, because asked again and again the planner wanders into odd poses; and the motion never faces more than 30 degrees off the robot, so that a robot held by a wall is not left behind (with nothing in the way the two were never more than 21 degrees apart) |

The planner gives the same motion wherever the robot stands and whichever way it faces. With the same seed it always answers the
same, and games replay exactly.

## Evaluation

Alone on a flat floor ([`check_guest.py`](../../humanoid/check_guest.py), one run of each command, six changes of command):

| | this policy | `wct_moves_robust_s2` |
|---|---|---|
| walks | 0.92 m/s | 0.91 m/s |
| runs, highest over half a second | 2.37, 2.58 m/s | 2.20, 2.34 m/s |
| turns walking, asked for 90 degrees a second | 96 to the left, 75 to the right | 84 to 87 |
| turns on the spot | 82 to the left, 71 to the right | 77 to 93 |
| from a run to standing | 1.1 s, 1.5 m | 1.4 s, 1.5 m |
| falls | 0 of 20 | 0 (of 23, without the roll) |

In four runs of 25 s of random commands it did not fall. In the league of cerebellums it is among those level at the top, and fell in 3 of its 480 games ([the table](../../version1/LEADERBOARD.md#who-beats-whom-cerebellum-against-cerebellum)); on the
human scale it comes to 10.3 % (8.7 to 11.7).

## Limits

- It is blind: it cannot step onto or over anything here, and what lies on the floor is a danger to it.
- Its robot in training was another build of the G1 (`g1_model_12_dex`), as far as we can tell with a stronger motor for the hip pitch;
  here it has the torque limits of the reference robot.
- In a running turn it slides outwards at about 0.7 m/s: the body faces ahead of the way it goes.
- A game with it takes about a minute and a half more of one CPU core for each robot that it drives.
- It has been driven here in simulation only.
