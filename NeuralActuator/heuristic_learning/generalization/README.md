# Force estimation with missing training conditions

This directory contains seven refits on OpenManipulator-X. The original [full-data comparison](../force_study/) and the [simulation training protocol](DESIGN.md) have separate scopes. These development measurements reuse public data. No result below compares a group-deletion fit to an original checkpoint that saw the omitted group.

[Revising equations from training errors](synthesis/) compares equal numbers of revisions with and without feedback. The follow-up tests the effect of pooling joint torques over a single grasp.

[Load and replay diagnostics](identification/) separates a missed grasp from missing torque evidence and crosses the force vector with the decision to report a force. It includes the two-run feedback comparison and all ablations.

[Contact and load diagnostics](separation/) traces the +X empty replay error to the learned reference and tests independent equations for contact and force. The primary pair missed both targets.

## What the search selects

For each outer fit, first remove both signs of one push axis and their paired no-contact replays, or one mass in every motion that contains it. Then vary the inner validation problem. Both searches use the same programs, the same number of fits and the same counts of each trial type per fold. Each held training recording has one vote. The programs receive commands and motor currents through the scored frame. No recording ID, reference replay, motion name, force, true pose, or label history is an input to the estimator.

* **Repetitions** holds out repeats of conditions still represented in the fit.
* **Groups** holds out another complete axis or mass from the retained training pool.

Both searches refit the selected program on all remaining training data before evaluation. [Selection protocol](SELECTION.md) · [Choices and fold membership](results/feedback/) · [Executable candidates](../force_study/estimators.py)

| Query | Split | Repetitions | Groups | Lower with groups | Zero-force trials, repetitions → groups |
| --- | --- | ---: | ---: | ---: | ---: |
| Omitted push axis | Validation | 1.218 | 0.723 | 5/6 | 0.0896 → 0.0174 |
| Omitted push axis | Test | 1.253 | 0.805 | 5/6 | 0.1225 → 0.0588 |
| Omitted mass | Validation | 0.850 | 0.489 | 6/7 | 0.0000 → 0.0000 |
| Omitted mass | Test | 0.809 | 0.432 | 7/7 | 0.0000 → 0.0006 |

Values are MAEs in newtons. An active trial includes every step from 0 through T−2, including approach, pauses and release. The push endpoint averages XYZ component errors. The payload endpoint uses vertical force. Each recording contributes equally. The same two empty payload trials recur across mass omissions. [Paired comparisons](results/feedback/paired.csv) · [Per group](results/feedback/groups.csv) · [Per recording](results/feedback/trials.csv)

All three inner axis searches with group removal selected the joint reaction regression `constrained0.001`. The test error in **force magnitude** increased from 1.292 to 1.334 N even as component error decreased. On the positive Z push, component MAE increased from 0.710 to 0.958 N. All four mass searches selected `pooled`, a continuous ridge regression with a learned activity gate. The repetitions searches selected a median over training levels. On the 500 g test recording, the continuous estimate averaged only 3.421 N over the 262 loaded frames. The target was 4.90 N.

The [earlier four-fold search](results/measured_state/groups.csv) used four repeat folds for both suites. The table above uses two folds for pushes and three for payloads to match the corresponding group searches. The original fixed program, the four-fold search and the matched repetitions search are distinct references.

## Physical controls

The [static check](CALIBRATION.md) subtracts model gravity from a fixed conversion of current, then solves for tool force. The fitted controls estimate unloaded current, joint gains, or gains that depend on recent travel. The search above excludes these additional controls. The [matched cutoff check](POSTPROCESS.md) was added after observing both policies.

| Excluded axis, test | Component MAE | Magnitude MAE | No-contact MAE | Replay frames above 1 N |
| --- | ---: | ---: | ---: | ---: |
| Static, 10 mm damping, no threshold | 0.718 | 0.779 | 0.466 | 51.1% |
| Static, 50 mm damping, 1.3 N threshold | 0.650 | 0.856 | 0.222 | 33.9% |
| Selected reaction fit, 50 mm damping, 1.3 N threshold | 0.805 | 1.334 | 0.059 | 8.2% |

Replay fractions and errors average the six recording-level values. The static check gives lower error on pushes and higher false force in free motion. Here the fitted estimator reports most of its false force on the X+ replay. Neither result establishes the relative performance on a new manipulator.

[All calibration rows](results/feedback/aggregate.csv) · [Damping and cutoff](results/boundaries/cutoff.csv) · [Upper endpoint](results/boundaries/upper_endpoint.csv)

## Recording count and output support

The original force estimators refitted on fewer recordings **with all conditions represented** give 0.445 N on pushes and 0.224 N on loads. Excluding the queried conditions at the same counts gives 1.232 and 0.797 N. The former values average eight overlapping rotations. For the discrete load rule, even the nearest admissible output to every true test label incurs 0.657 N. Its restriction to the remaining levels rules out the correct nonzero answer in every mass omission. This lower bound applies only to the restricted outputs.

[Count controls](COVERAGE.md) · [Pushes](results/coverage/matched_force_sensor.csv) · [Loads](results/coverage/matched_weight_all.csv) · [Output restriction](results/coverage/levels.csv)

## Neural training

The [measured-state diagnostic](results/measured_state/paired.csv) uses one seed, the released Transformer architecture, measured state and force and gate supervision. It omits the simulation loss. On test, its six-push component error is 0.941 N and its seven-task vertical payload error is 0.984 N with group removal. The corresponding full-list diagnostic errors are 0.451 and 0.355 N. These estimates cannot answer how the full NeuralActuator trainer generalizes. The separate [full trainer](train.py) uses the same seven reduced manifests, starts from scratch and optimizes the joint and force objectives. Its results are pending. The [execution order](SCHEDULING.md) permits concurrent fits.

## Reproduce

Use the [public release environment](../../requirements.txt) from the NeuralActuator root. The commands write to fresh directories. The estimators used scikit-learn 1.7.2 and one BLAS thread. Evaluation compares all programs against the original CSV labels and checks the saved candidate and data digests.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
code=heuristic_learning/generalization
work=$(mktemp -d)
echo "$work"
groups="x y z 200g 300g 400g 500g"
python "$code/splits.py" "$work/folds"
python "$code/feedback.py" "$work/policy" $groups
python "$code/check_feedback.py" "$work/policy" "$work/scores" $groups all_push all_load
python "$code/pair_feedback.py" "$work/policy" "$work/scores" "$work/feedback"
python "$code/boundaries.py" "$work/scores" "$work/boundaries"
python "$code/refit.py" "$work/rules" $groups
for suite in force_sensor weight_all
do
    python "$code/coverage_controls.py" "$work/counts" "$work/rules" "$suite"
done
JAX_PLATFORMS=cpu python "$code/telemetry.py" "$work/models" $groups all_push all_load
JAX_PLATFORMS=cpu python "$code/measure.py" telemetry "$work/rules" "$work/models" "$work/measure"
python "$code/summarize.py" "$work/measure"
```

For the full experiment, use a CUDA-enabled JAX installation and make the allocated GPUs visible in the same shell. The nested loops enumerate independent jobs and can run on separate devices. Keep the manifests, logs and final training receipts with their checkpoints. Only load checkpoints from a trusted training run.

```bash
unset JAX_PLATFORMS
for seed in 0 1 2
do
    for fold in $groups
    do
        python "$code/train.py" "$work/folds" "$work/sim" "$fold" "$seed"
    done
done
python "$code/measure.py" simulation "$work/rules" "$work/sim" "$work/eval" --all-seeds
python "$code/summarize.py" "$work/eval"
```
