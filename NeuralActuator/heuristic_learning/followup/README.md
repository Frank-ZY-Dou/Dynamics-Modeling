# Which parts of the fit transfer?

We ran these experiments after inspecting the [main comparison](../results/README.md). They reuse the OpenManipulator-X validation and test trajectories. Nothing here changes the original choice of D. The release provides suite-specific checkpoints. We did not retrain NeuralActuator with any data excluded.

## One calibration for the arm

We pooled 64 arm-only and 16 gripper training recordings from the free-motion suites. We fitted the seven-term correction in D once for each of the five joints. The same five equations then ran in MJX on all 12 push and replay tasks and all nine payload tasks, using currents and commands recorded during each target trial. The calibration used no push or payload trials. Control gains, feature definitions and the simulator stayed fixed.

| Motion model | Push/replay arm (°) | Payload arm (°) | Push/replay slide (mm) | Payload slide (mm) |
| --- | ---: | ---: | ---: | ---: |
| NeuralActuator, per suite | 0.9497 | 0.5272 | 0.0885 | 0.1180 |
| B, fixed current gain | 0.1382 | 0.2383 | 0.0662 | 0.3754 |
| D, free-motion fit | 0.1105 | 0.1643 | 0.0427 | 0.2569 |
| D, per suite | 0.0733 | 0.1213 | 0.0330 | 0.1925 |

On test, the free-motion fit gave lower arm MAE than the released networks in 21 trials out of 21. The suite-specific fit of D did better than the free-motion fit on 18 of those trials. For the finger slide under payload, both fits had higher mean error than NeuralActuator. This comparison changes the calibration data on one arm. It does not test transfer to another robot. [Task scores](motion.csv)

## Four alternatives for sensing

We held D's motion equations fixed. Sensor estimates never enter its feedback law. We fitted all readouts on the training split and chose among D and the four alternatives separately on validation. The three criteria were component MAE over six pushes and six replays together, vertical MAE over seven loaded tasks, and pooled restriction F1. Lower is better for MAE and higher for F1. The command control and the neural reference were excluded from selection.

| Test readout | Push (N) | Replay (N) | Combined (N) | Loaded Z (N) | Empty Z (N) | J3 F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NeuralActuator | 0.4938 | 0.0003 | 0.2471 | 0.3099 | 0.0000 | 1.0000 |
| D | 0.4989 | 0.0093 | 0.2541 | 0.5572 | 0.0213 | 0.8781 |
| Direct ridge | 0.4896 | 0.0239 | 0.2568 | 0.3973 | 0.0000 | 0.9535 |
| Sparse ridge | 0.5001 | 0.0312 | 0.2657 | 0.4143 | 0.0000 | 0.9447 |
| By state | 0.5037 | 0.0162 | 0.2599 | 0.3039 | 0.0000 | 0.9791 |
| Retrieval | 0.5188 | 0.0013 | 0.2600 | 0.3675 | 0.0000 | 0.8623 |
| Retrieval, commands only | 0.8145 | 0.4222 | 0.6184 | 0.4850 | 0.1973 | 0.9238 |

Validation selected direct ridge for pushes and replays, and retrieval for load and J3. On test, direct ridge reduced error on pushes but increased it on replays relative to NeuralActuator. The state-dependent fit had the lowest mean loaded error on test. Its advantage over NeuralActuator was 0.0060 N, with lower error on three out of seven tasks. Dropping one task at a time gives mean differences from −0.0581 to +0.0470 N. Each trial has equal weight and all frames count, including approach and release. [Validation and test](summary.csv) · [Per-task errors](tasks.csv)

- **Direct ridge** uses 79 terms built from commands, currents, their histories and the model Jacobian.
- **Sparse ridge** greedily adds 16 of those terms, choosing the largest reduction in standardized ridge loss at each step.
- **By state** fits a separate regression for each motion state. Arm reference speed switches the state on above 0.08 rad/s and off below 0.02 rad/s. For payloads, closing current defines a second state with thresholds of 200 and 120 mA. States with fewer than 128 training frames fall back to direct ridge.
- **Retrieval** averages targets at the 21 closest distinct training keys by Euclidean distance after scaling by training standard deviation. Each key contains five position references, their rates, mean currents and mean absolute current changes. We average targets at duplicate keys first. The command control retains only references and rates and omits D's current-based payload gate.

All regressions use a penalty of 0.001. The four alternatives use D's output filters. Each feature uses only the current and preceding samples within a trajectory. The retrieval control uses commands alone at inference. Neither its key nor its output filter uses measured currents.

## Leaving a mass out

For each target mass, we removed every corresponding training trial across both motions, then refitted all six non-neural readouts. This left 56 training trajectories for each of 200, 300 and 400 g, and 64 for 500 g, which appears only in pick-and-place. We scored the seven test tasks once each at their omitted mass.

| Vertical MAE (N) | D | Direct | Sparse | By state | Retrieval | Commands only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All masses in training | 0.5572 | 0.3973 | 0.4143 | 0.3039 | 0.3675 | 0.4850 |
| Target mass omitted | 0.6198 | 0.4873 | 0.4991 | 0.5911 | 0.8020 | 0.8809 |

Retrieval error rose on all seven tasks. Direct ridge had lower error than retrieval on six. The omitted-mass run changes the number of training trials as well as the masses available. It does not establish how a network would perform with the same exclusions. [Omission folds](omitted.csv)

## Reproduce

After [running the main comparison](../README.md#reproduce) with `--keep-rollouts`, run the following from `NeuralActuator/` with the same `$out` directory. Each script expects to create its own output directory.

```bash
python heuristic_learning/transfer.py "$out"
python heuristic_learning/sensing.py "$out"
```

The motion table is in `$out/transfer/motion.csv`. The three sensing tables are in `$out/sensing/` along with the validation choices and trial logs. The tables use `extended` for D, `current` for B, `free` for the pooled motion calibration, `phases` for the state-dependent regressions and `memory` for retrieval. Both scripts use the archived neural predictions. No neural weights are updated.
