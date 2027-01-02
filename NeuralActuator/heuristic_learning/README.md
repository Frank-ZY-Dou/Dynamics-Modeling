# Heuristic learning on OpenManipulator-X

[Technical report](report/paper_heuristic_learning.pdf) · [BibTeX](report/citation.bib) · [Experimental evidence](report/README.md) · [Reproduce](#reproduce)

**Zhiyang Dou, Yuri Ivanov, Wojciech Matusik**

How much can we recover from motor commands and currents? We fit a servo model for motion and separate estimators for applied forces and payloads. We compare them with the published NeuralActuator rollout on the same OpenManipulator-X recordings.

## Results with all conditions represented in training

The table reports test MAE over full trajectories, except for J3 F1. Lower is better for errors and higher is better for F1. Our motion and restriction results use model D. Our force results use the estimators selected in the [force study](force_study/). The [original D results](results/) include its simpler force readout.

| Test metric | Trials | NeuralActuator | Ours |
|:---|---:|---:|---:|
| Arm, free motion without gripper | 8 | 0.302° | **0.159°** |
| Arm, free motion with gripper | 2 | 0.439° | **0.055°** |
| Arm, push and replay | 12 | 0.950° | **0.073°** |
| Arm, payload tasks | 9 | 0.527° | **0.121°** |
| Gripper, payload tasks | 9 | **0.118 mm** | 0.193 mm |
| Push, force per component | 6 | 0.494 N | **0.438 N** |
| Push, force magnitude | 6 | **0.554 N** | 0.651 N |
| No-contact replay, force per component | 6 | **0.310 mN** | 0.384 mN |
| Loaded trials, vertical force | 7 | 0.310 N | **0.204 N** |
| J3 restriction, pooled frame F1 | 4 | **1.000** | 0.878 |

The equations reduce arm MAE on 29 of 31 trajectories. NeuralActuator wins on both circles. For payloads the equations are more accurate on five of seven trajectories, but both 300 g trials favor NeuralActuator. Removing both 400 g trials reverses the average ranking. Each split contains just one trial per condition.

## When a condition is missing

We remove a [push axis or payload mass](generalization/) and refit on the remaining training data. We study [equation search with training feedback](generalization/synthesis/), [torque balance](generalization/identification/) and [separate contact and force estimators](generalization/separation/). The last study missed both of its targets. The 500 g pickup still reads low even when the estimator detects the grasp.

The released neural checkpoints saw all conditions. Matched NeuralActuator retraining on the reduced lists is pending. Tables IV and V compare heuristic estimators only. These are follow-up analyses of public data previously inspected during development.

## Matched pushes and replays

Six pushes have matching replays with identical commands and no contact. The measured angles differ by 0.366° on average across the test pairs. A proportional model predicts this displacement directly from the difference in motor current, without simulation or fitting.

$$\Delta\hat q_{j,t+1}\;[\mathrm{deg}] = -\frac{i^{\mathrm{push}}_{j,t} - i^{\mathrm{replay}}_{j,t}}{185\ \mathrm{mA}/\mathrm{deg}}$$

With currents in mA and angles in degrees, this rule beats zero displacement on every pair (0.138° test MAE, 0.137° validation). Reversing the sign gives 0.764° test MAE. The 23 other joint assignments average 0.517° (best 0.315°). Each assignment applies to all six pairs. See the [current check](results/current_check.csv).

We also compared model D’s fitted target with the next encoder sample before integrating the dynamics. This [post hoc control](report/README.md#additional-controls) gives lower arm MAE than its rollout on 30 of 31 trials in each evaluation split. The reported system comparison uses the rollout throughout.

In MJX rollouts, D reconstructs this [paired deflection](results/deflection.csv) at 0.088° MAE (0.365° for A, 0.138° for B). Both the raw current check and the paired rollout analysis were added after scoring.

## Protocol

Evaluation covers the five OpenManipulator-X suites in the [release tables](../README.md#results-openmanipulator-x) at [c984877](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/tree/c9848778e6e10b139086d666a5734007f98018c8/NeuralActuator). Each task has eight training trajectories, one validation trajectory and one test trajectory. The free-motion and motor-condition suites share one empty pick-and-place recording, giving 35 entries and 34 distinct recordings per evaluation split.

The equations and the released checkpoints run in the [released MJX evaluator](../evaluate_actuator.py) from initial measured pose with zero velocity and history. At frame `t`, equations use current and past commands plus recorded currents with feedback from the simulated state. Test-time inputs exclude measured force, later poses, mass, restriction labels and trial names. Reconstructing a trajectory this way requires its telemetry throughout the rollout.

Each motion score compares the simulated state after four substeps with the measured pose at `t + 1`. Force and J3 use labels at `t` (`T − 1` steps). MAE averages frames per trajectory then trajectories equally (J1–J4 equal in degrees, gripper slide in millimeters). Force spans all frames under the `-999` to zero convention, separating push and replay. For J3, we pool four trials and predict restriction when the normal score is below `0.5`. Ties earn half credit in AUROC. Leave-one-task-out [paired differences](results/README.md#paired-differences) capture single-trial sensitivity across correlated frames.

## Equations

A coding agent proposed these equation families from actuator physics, training traces, and validation errors, following [Learning Beyond Gradients](https://trinkle23897.github.io/learning-beyond-gradients/) and [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/). We fit the coefficients for each suite by standardized ridge regression on its training split (`0.001` squared-norm penalty, free intercept, [equations.py](equations.py)).

| ID | CLI | Motion | Sensor readouts |
| --- | --- | --- | --- |
| Neural | `released` | Released NeuralActuator weights | Released force, J3 models |
| A | `servo` | Arm commands limited to 0.48 rad/s | Affine current readouts |
| B | `current` | Subtract arm current divided by 185 mA/° from A | Joint reaction, damped inverse, short J3 |
| C | `calibrated` | A plus a seven-term fit per joint | Trailing currents, smoothed/thresholded force, 64-frame J3 |
| D | `extended` | Same as C | C for pushing, direct vertical regression for payload, 128-frame J3 with current differences |
| C, lag 1 | `delayed` | C, 1-step current lag, no refit | Same lag, first sample held |

In `C` and `D`, MJX tracks the corrected reference via PD feedback, damping compensation, and model gravity. For pushes, we fit the joint reaction $-J^\top F$ at the command reference and recover force by damped inversion with a regularization length of 0.01 m.

We compared A–C on validation using arm MAE per suite, component MAE over all 12 push and replay trials, loaded vertical MAE and restriction F1. C had the lowest arm and push-suite errors (0.237 N over all 12 trials). We revised the payload and J3 readouts to obtain `D`. This lowered validation vertical MAE (`0.534` to `0.514 N`) and raised J3 F1 (`0.542` to `0.684`). We froze `D` before testing, keeping `delayed` as a lag check. On test, the change from C to D instead raised vertical error from 0.555 to 0.557 N. The original public scores were known during development.

Per the [release protocol](../README.md#evaluation-openmanipulator-x), `released` uses test-selected motion/force checkpoints, a training-selected J3 checkpoint, and a payload-warm-started no-gripper model. Because supervision, history, optimization, and inputs differ, results compare full OpenManipulator-X systems.

## Reproduce

Run from `NeuralActuator/` with the bundled recordings and robot model.

In a Python 3.10 environment, install the CPU dependencies and run the tests.

```bash
python -m pip install jax==0.6.2 jaxlib==0.6.2 flax==0.10.7 optax==0.2.6 \
  mujoco==3.4.0 mujoco-mjx==3.4.0 numpy==2.2.6 pandas==2.3.3 \
  scipy==1.15.3 scikit-learn==1.7.2 pyyaml==6.0.3 pytest==9.0.2
export JAX_PLATFORMS=cpu
python -m pytest -q heuristic_learning
```

To regenerate Tables IV and V, run the following CPU script from `NeuralActuator/`. It uses the bundled data and archived equation proposals. No neural checkpoints or model service are required. It verifies both training locks before scoring and compares every generated table with its archived copy.

```bash
bash heuristic_learning/reproduction/replay.sh
```

For Tables I–III, download the five checkpoints listed in [protocol.py](protocol.py) from [neuralactuator-weights-v1.0](https://github.com/Frank-ZY-Dou/Dynamics-Modeling/releases/tag/neuralactuator-weights-v1.0) into `checkpoints/` (`omx_weight_all_ema.pkl` for payload). The loader verifies SHA-256 digests. Run validation then test in a fresh directory (existing scores are rejected).

```bash
set -eu
out=$(mktemp -d)
echo "$out"
for split in validation test
do
  for method in released servo current calibrated extended delayed
  do
    python heuristic_learning/benchmark.py --method "$method" --split "$split" \
      --weights checkpoints --keep-rollouts --out "$out"
  done
done
python heuristic_learning/audit.py "$out"
python heuristic_learning/tables.py "$out" "$out/results"
```

The audit recomputes scores from rollouts and CSVs, verifies 31,604 validation and 32,380 test transitions per method, and checks identical `C`/`D` motion. The original model tables go to `$out/results/`. Keep `out` set in the same shell and follow the [force study instructions](force_study/#reproduction) to reproduce the full estimator, measured-state baseline and short-history control. Floating-point reductions vary across hardware.

To check the published cells directly against the included score files, run `python heuristic_learning/reproduction/report_tables.py --check`. See the [evidence index](report/) for the source of each comparison.

[Follow-up experiments](followup/README.md) test one motion calibration across tasks and four alternative sensor readouts. These analyses reuse the test recordings and leave the original comparison unchanged.
