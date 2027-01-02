# OpenManipulator-X results

The comparison uses full test trajectories. D is the validation-selected equation system. Rows A–C and the delay check are [ablations](../README.md#equations). The [task scores](tasks.csv) and [condition scores](condition.csv) include the validation split.

## 1. Free motion

J1–J4 and their mean are in degrees. Grip measures one slide in mm.

| Task set and method | J1 | J2 | J3 | J4 | Mean | Grip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No gripper (8), NeuralActuator | 0.1290 | 0.3878 | 0.3066 | 0.3860 | 0.3024 | — |
| No gripper (8), Heuristic (D) | 0.1007 | 0.2012 | 0.1749 | 0.1585 | 0.1588 | — |
| With gripper (2), NeuralActuator | 0.2642 | 0.3991 | 0.4810 | 0.6118 | 0.4390 | 0.2829 |
| With gripper (2), Heuristic (D) | 0.0859 | 0.0447 | 0.0495 | 0.0381 | 0.0546 | 0.0893 |

## 2. External force

Motion averages all 12 tasks. Force is the mean absolute component error in N over all frames of each of six pushes or six replays.

| Method | J1 | J2 | J3 | J4 | Mean | Grip | Push | Replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NeuralActuator | 0.8172 | 0.9984 | 1.0297 | 0.9534 | 0.9497 | 0.0885 | 0.4938 | 0.0003 |
| Heuristic (D) | 0.0834 | 0.0682 | 0.0793 | 0.0625 | 0.0733 | 0.0330 | 0.4989 | 0.0093 |

## 3. Payload

Motion and F (three components) average nine tasks. Z is the vertical MAE in N for the seven loaded tasks and the two empty tasks separately. The metric includes frames before pickup and after release.

| Method | J1 | J2 | J3 | J4 | Mean | Grip | F (9) | Z (7) | Z (2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NeuralActuator | 0.4084 | 0.4878 | 0.5858 | 0.6269 | 0.5272 | 0.1180 | 0.0803 | 0.3099 | 0.0000 |
| Heuristic (D) | 0.1103 | 0.1232 | 0.0845 | 0.1670 | 0.1213 | 0.1925 | 0.1460 | 0.5572 | 0.0213 |

## 4. Joint 3 restriction

Restricted is positive. Counts and scores pool frames from four trials. Tied pairs receive half credit for AUROC. See the [per-trial counts](condition_trials.csv).

| Method | Accuracy | Precision | Recall | F1 | AUROC | TP | FP | TN | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NeuralActuator | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2113 | 0 | 2949 | 0 |
| Heuristic (D) | 0.8979 | 0.8750 | 0.8812 | 0.8781 | 0.9604 | 1862 | 266 | 2683 | 251 |

## Paired differences

Counts give tasks where D has lower error. Differences are D minus NeuralActuator. The last two columns give the extreme mean differences when omitting one task at a time. These are sensitivity ranges.

| Metric | Lower | Mean difference | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| Free (deg) | 6/8 | -0.1436 | -0.1667 | -0.0853 |
| Gripper tasks (deg) | 2/2 | -0.3845 | -0.4676 | -0.3014 |
| Push and replay (deg) | 12/12 | -0.8763 | -0.9269 | -0.8102 |
| Payload (deg) | 9/9 | -0.4060 | -0.4299 | -0.3889 |
| Push (N) | 4/6 | +0.0051 | -0.0212 | +0.0245 |
| Replay (N) | 2/6 | +0.0090 | +0.0048 | +0.0109 |
| Loaded Z (N) | 2/7 | +0.2473 | +0.1788 | +0.3161 |

## Validation breakdown

The first four columns give arm MAE in degrees. The next three give force MAE in N. The final column gives restriction F1.

| Method | Free | With gripper | Push and replay | Payload | Push | Replay | Loaded Z | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NeuralActuator | 0.2836 | 0.4061 | 0.8895 | 0.5173 | 0.5016 | 0.0004 | 0.2346 | 0.9370 |
| A | 0.6025 | 0.5193 | 0.5223 | 1.0576 | 0.5945 | 0.2215 | 0.8620 | 0.0000 |
| B | 0.3188 | 0.1477 | 0.1325 | 0.2192 | 0.5934 | 0.2334 | 0.7790 | 0.5198 |
| C | 0.1610 | 0.0665 | 0.0721 | 0.1158 | 0.4687 | 0.0053 | 0.5337 | 0.5417 |
| Heuristic (D) | 0.1610 | 0.0665 | 0.0721 | 0.1158 | 0.4687 | 0.0053 | 0.5142 | 0.6836 |
| C, lag 1 | 0.1609 | 0.0673 | 0.0736 | 0.1173 | 0.4697 | 0.0053 | 0.5373 | 0.5438 |

## Test breakdown

The first four columns give arm MAE in degrees. The next three give force MAE in N. The final column gives restriction F1.

| Method | Free | With gripper | Push and replay | Payload | Push | Replay | Loaded Z | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NeuralActuator | 0.3024 | 0.4390 | 0.9497 | 0.5272 | 0.4938 | 0.0003 | 0.3099 | 1.0000 |
| A | 0.6047 | 0.5370 | 0.5131 | 1.0194 | 0.5688 | 0.2368 | 0.7225 | 0.0000 |
| B | 0.3198 | 0.1320 | 0.1382 | 0.2383 | 0.5400 | 0.2635 | 0.6487 | 0.8475 |
| C | 0.1588 | 0.0546 | 0.0733 | 0.1213 | 0.4989 | 0.0093 | 0.5553 | 0.8500 |
| Heuristic (D) | 0.1588 | 0.0546 | 0.0733 | 0.1213 | 0.4989 | 0.0093 | 0.5572 | 0.8781 |
| C, lag 1 | 0.1588 | 0.0555 | 0.0745 | 0.1235 | 0.5010 | 0.0088 | 0.5598 | 0.8508 |

## Matched push and replay

This post hoc [displacement check](deflection.csv) subtracts the no-contact trajectory from each push under the same commands. The observed column is the mean absolute measured difference in degrees. Each method column gives the mean absolute error in predicting that difference, also in degrees. Each pair keeps its own measured initial states.

The [current diagnostic](current_check.csv) bypasses the simulator. It uses the same pairs to check the sign and joint order of the proportional inversion. Channels 1234 give the actual ordering. For example, 1243 exchanges J3 and J4. All error columns are in degrees.
