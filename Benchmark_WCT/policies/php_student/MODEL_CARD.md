# php_student: the depth student of Perceptive Humanoid Parkour

The depth-sensing policy for the Unitree G1 (29 joints) that the makers of
[Perceptive Humanoid Parkour](https://github.com/amazon-far/php_parkour) ([Wu et al., 2026](../../docs/REFERENCES.md#wu2026))
released with their paper. It is here as it was released; nothing was trained or changed. The motions that the policies of
this benchmark learned from come from the same makers' motion matcher, so it knows almost the same commands, and it sees
through the same camera. Copyright Amazon.com, Inc. or its affiliates; [Apache License 2.0](../../LICENSE).

| file | bytes | sha256 |
|---|---|---|
| `policy.onnx`, the maker's `student.onnx` | 13,841,549 | `e426c4206181d511b838c76efc48e43636299b76cb5a15183977011589931628` |
| `depth_backbone.onnx` | 105,240 | `5b22466a218944e3b0ab0f4f82a910e3eec35375ee03e7fb94eb65fa88431b56` |
| `meta.json`, written here | 2,173 | `f59628deeaa0821ae89f120f107b7bac8cb5bb3d389c5ca82dc48bec4eac44d6` |

Both networks are those of the release `student-assets-v1`, byte for byte: the hashes are the ones in the maker's
`release-assets.json`.

## What it is

| | |
|---|---|
| inputs | `depth_backbone.onnx`: one 58 x 87 depth image, 60 to 80 ms old, gives 32 numbers; `policy.onnx`: `obs` (1, 140): last action 29, angular velocity of the pelvis 3, joint angles from the default pose 29, joint speeds 29, gravity in the frame of the torso 3, the command as one of 15, the 32 numbers of the image |
| output | `actions` (1, 29), radians from the default pose, cut at 100 |
| motors | its own gains, which are those of the reference robot to three decimals |
| runtime | ONNX Runtime on one CPU thread, 3 ms a control step |

It plays through `PhpPilot` in [`humanoid/guests.py`](../../humanoid/guests.py).

## What a command means to it

Commands 0 to 10 are its own codes: stand; walk or run forward, 45 or 90 degrees a second to the left or right. It has no
code for turning on the spot, so 12 and 13 become its walking turns, as its maker's deployment does with a pure turning
command; **its driver must be told that it does not turn on the spot** (`"spot_turns": false`, as for the released Super Visual
Mimic policy). Code 11 is the one that its maker gives to a roll off a box and calls `back` in the deployment; on a flat floor
the policy walks ahead under it, so stepping back (14) is standing here. The driver uses neither 11 nor 14.

## What was checked, and against what

| | |
|---|---|
| order of the joints, action scale | the metadata of `student.onnx`: the order of this benchmark, scale 1.0. In Isaac Lab's order, or with the scales of our own policies, it falls |
| order and frames of the observation | the maker's `depth_distillation.py` and `observation.py`; the same in `evaluate_php_student.py` of [Super Visual Mimic](https://github.com/SuperVisualMimic/SuperVisualMimic), whose authors ran this student in the simulator we use |
| depth image | one image, 0.3 to 3.0 m scaled to -0.5 to 0.5, 3 to 4 control steps late, the robot's own limbs in view: Super Visual Mimic's script, and the shape of the network's input. Scaled to -1 to 1 or 0 to 1 it crosses nothing (0 of 4 clips each) |
| the whole port | on Super Visual Mimic's 21 held-out clips of steps and 76 cm climbs, the obstacles this student was made for, it crosses 21 of 21 and stands at the end; those authors count 40 of 40 for it on its own clips |

## Evaluation

Alone on a flat floor ([`check_guest.py`](../../humanoid/check_guest.py), 3 runs of each command and each change of command):

| | this policy | `wct_moves_robust_s2` |
|---|---|---|
| walks | 0.70 m/s | 0.91 m/s |
| runs, highest over half a second | 2.05, 2.33 m/s | 2.20, 2.34 m/s |
| turns walking, asked for 90 degrees a second | 90 to 95 | 84 to 87 |
| from a run to standing | 1.2 s, 1.2 m | 1.4 s, 1.5 m |
| falls | 0 of 72 | 0 (of 23, without the roll) |

Its moves and crossings in the arenas have not been measured yet.

## Limits

- At what scale and on which clips it was trained is not published; Super Visual Mimic's authors say on steps and 76 cm climbs.
- It was trained with noise in the depth image. The benchmark's camera has none.
- It has been driven here in simulation only.
