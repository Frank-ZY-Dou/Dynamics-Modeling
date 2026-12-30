# Agile WCT V11, Preview 1.0

A blind velocity controller for the benchmark's Unitree G1. The [pilot](../../humanoid/guests.py) and weights are under
the [Apache License 2.0](../../LICENSE). The [measurements](../../data/agile_wct_v11_v2cal) are under
[CC BY 4.0](../../LICENSES/CC-BY-4.0.txt). File sizes and hashes refer to the V2 calibration.

| file | bytes | SHA-256 |
|---|---:|---|
| `policy.onnx` | 1,884,247 | `b881aeb6fdc9314f65a406b522d50bcaced2569913cbfe6990e1590114ac0c16` |
| `meta.json` | 4,754 | `9d317c42189dc14944fb9c8c8d174a42144d2b6e4a0d6ae13517cff80e08ed2d` |

## What it does

Every 20 ms the actor reads six frames of 98 numbers each. A frame holds gravity in the pelvis frame, angular velocity,
29 joint angles, 29 joint speeds, the last 29 actions, the filtered velocity command and the sine and cosine of gait phase.
The clock follows the command and stops at rest. The actor has no camera, map or opponent input.

The ONNX graph normalizes the 588 inputs and runs four linear layers with 512, 256, 128 and 29 outputs, with ELU after
each hidden layer. There are 469,533 weights and biases in float32. The pilot scales the 29 actions into joint targets
using the pose, scales and servo gains in `meta.json`. ONNX Runtime uses one CPU thread.

Use spot turns (12 and 13). Command 11 requests a backward velocity and 14 requests zero velocity. The controller has
no roll, crouch or jump policy.

## How it was made

The contributor trained the controller by PPO on simulated velocity tracking with disturbances. Training started from
scratch with V9 and continued through V11 Ironcalm and V11 Turbo, carrying the actor and critic forward. The training
tools were mjlab 1.6.0 (Apache-2.0), RSL-RL 5.5.2 (BSD-3-Clause) and MuJoCo 3.16.0 (Apache-2.0). The G1 model is
from Unitree ([BSD 3-Clause](../../LICENSES/BSD-3-Clause-Unitree.txt)). The training trajectories were generated in simulation.

All ten ONNX tensors match the export from V11 Turbo iteration 279, including the two normalization arrays.
V2 calibration changed only `command_velocity` in `meta.json`. The training checkpoints and optimizer are omitted.

## Measurements

In 96 runs of [motion.py](../../humanoid/motion.py) the controller had no falls. It settled at 2.48 m/s running forward
and took 1.19 m to stop from a run. The mean position error one second ahead was 0.082 m. In all nine arenas
[course.py](../../humanoid/course.py) selected 0.24 m and 0.15 s. [doors.py](../../humanoid/doors.py) certified
no platform crossing. There is no league result for this preview.

## Try it

After the [benchmark setup](../../README.md), run from `Benchmark_WCT/`. This plays both roles at one development
start on the 12 m Quad with the fixed rules steering both robots, then checks the replay.

```bash
P=policies/agile_wct_v11_v2cal
M=data/agile_wct_v11_v2cal
(cd "$P" && sha256sum -c SHA256SUMS)
python benchmark/play.py --cerebellum "agile=$P,$M/quad12/moves.json,$M/quad12/doors.json,$M/motion.json" \
    --match rules@agile,rules@moves-robust-s2 --seeds 1 --from-seed 12000 --workers 2 --out runs/agile-preview
python benchmark/play.py --replay runs/agile-preview --workers 2 --out runs/agile-preview-replay
```
