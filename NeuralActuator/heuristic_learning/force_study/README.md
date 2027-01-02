# External force estimation on OpenManipulator-X

Can the current measurements that explain joint deflection also recover the force at the tool? On the public test recordings, a friction model reduced mean absolute component error on all six pushes. A separate estimator that chooses among training loads reduced vertical error on five of the seven loaded recordings. The two advantages have different limits.

## Full trajectories

Values are mean absolute errors in newtons, with equal weight per recording. Push and replay use all three components. Payload uses the vertical component, including the approach and release. The earlier [main comparison](../results/README.md) remains unchanged.

| Test method | Push (6) | Replay (6) | Loaded (7) | Empty (2) |
| --- | ---: | ---: | ---: | ---: |
| NeuralActuator, paper rollout | 0.4938 | 0.000310 | 0.3099 | 0.000002 |
| NeuralActuator, measured state | 0.5060 | 0.000125 | 0.3299 | 0.000327 |
| Earlier equations D | 0.4989 | 0.009277 | 0.5572 | 0.021349 |
| Selected force estimators | 0.4382 | 0.000384 | 0.2038 | 0.000000 |
| Same estimators refit with nine frames | 0.4484 | 0.000000 | 0.3048 | 0.000000 |

On validation, the released rollout scored 0.5016 N on pushes and 0.2346 N on loaded trials. The selected estimates scored 0.4303 and 0.1371 N. The [paired comparisons](results/paired.csv) meet the [study criteria](PROTOCOL.md) against both reference paths. Previously published scores were known before this follow-up. This is a development comparison on one robot.

## Selection and controls

The two [selected estimators](selected.py) use current and command histories alone. Each fit uses the same recording list as its corresponding release, with 96 push and replay recordings or 72 payload recordings. Each of four folds withholds two repeat numbers across every task. Identical arm commands cannot occur on both sides. We developed the families on these folds, then fixed one choice per suite by the mean error over all withheld recordings, including zero-force tasks. The [selection table](results/selection.csv) contains 37 push configurations and 20 payload configurations. These ranks are part of model development.

* **Push.** The position loop gives a first approximation to joint angle from command and current. A spring with bounded travel models friction after reversals. Robust regression predicts force in a frame aligned with the base joint. A second regression fits joint torques through a damped Jacobian inverse. The selected rule combines their world-frame predictions with weights 0.75 and 0.25. A regression forest sets the force deadband to 0.82 or 1.45 N. It learns whether the force label is nonzero. All 29,417 training frames from push recordings have nonzero sensor readings, including approach and release. The 29,417 replay frames use a missing-value code that the evaluator maps to zero. These labels distinguish push recordings from replays without specifying the instant of contact.
* **Payload.** Separate regression forests estimate whether the arm carries a load and the probability of each nonzero force level in the training data. The estimate is zero when the first score is at most 0.5. Otherwise it is the weighted median of the levels after averaging the probabilities over up to four frames. No test mass is supplied. The method can only return a level it has seen.
* **Inputs.** Short histories, the command controller and the friction state are causal. Some statistics cover up to 240 frames. The released rollout propagates simulated state. The release's force-only path uses measured state and eight preceding frames. Both see additional telemetry. The separate nine-frame control recomputes every feature from scratch at each step and refits on the same restricted histories. Its higher payload error shows how much this comparison depends on available history.
* **References.** The published checkpoints used test scores during selection. We retain those weights, including the released payload EMA, and score their two inference paths separately. The comparisons measure complete force estimators. They do not match parameter count, compute, model-selection budgets or training objectives.

## Two candidates examined after scoring

The spring regression in [memory_laws.py](memory_laws.py) uses two bounded states per joint. For the angle estimate $q_t$ and travel limit $b$ in radians, it updates $h_t=\mathrm{clip}(h_{t-1}+q_t-q_{t-1},-b,b)$ from zero and uses $h_t/b$ as a feature. The two values of $b$ are 0.009 and 0.035. With a fixed 1.5 N threshold, this regression alone (`play1_1.5`) needs no tree model. It averaged 0.442 N on the test pushes, lower than the rollout on all six, and zero on the replays. Its magnitude error was 0.658 N.

For payloads, using the probability-weighted mean of the same four-frame distribution (`levels4_0`) instead of the median raised vertical error from 0.204 to 0.273 N. Both candidates were in the original training folds. These comparisons leave the selection unchanged.

## Limits

* For absolute error in force magnitude on the six pushes, NeuralActuator's rollout wins, 0.554 versus 0.651 N. The selected estimator exceeds 1 N on 2 of 3,899 replay frames. The rollout does so on none. Applying a 1.25 N deadband to the rollout improves its component MAE to 0.480 N.
* Both 300 g test recordings favor NeuralActuator's rollout. Removing the two 400 g recordings **from the test average** reverses the overall payload ranking by 0.047 N. Rounding the released vertical estimates to their nearest training levels gives 0.303 N.
* Removing one push axis or one weight **from training**, refitting and testing on the removed group gives 1.232 N on pushes and 0.797 N on loaded recordings, averaged over the respective queries. The fits lose recordings as well as coverage. A [separate study](../generalization/) controls for the number of training recordings and tests how the selection criterion affects transfer. The reduced-set simulation comparison is pending.
* The [sensitivity table](results/sensitivity.csv) includes the nine-frame fits and the ten tree seeds 718–727. The original choice uses seed 718. These follow-ups were run after scoring. They do not change the main ranking. Seeds share the same recordings.

The [trial table](results/trials.csv) covers the two reference paths, D and the selected estimators. The [complete table](results/summary.csv) includes every candidate and input control. `score_N` includes both active and zero-force tasks. `all_xyz_N` is the three-component metric over every task. `magnitude_N` is the mean absolute difference of vector norms on active trials. `strong_N` uses frames above 2 N on pushes and nonzero vertical labels on payload trials. The zero-force fraction above 1 N is averaged by trial. The [short-history control](short_history.py) is separate from model selection.

## Reproduction

From the public NeuralActuator directory, first run the [full benchmark](../README.md#reproduce) with retained rollouts. Keep `out` set to that directory. Use a fresh destination for each reproduction. The CPU run used scikit-learn 1.7.2 with one BLAS thread.

```bash
set -eu
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
code=heuristic_learning/force_study
study=$(mktemp -d)
echo "$study"
for fold in 0 1 2 3
do
    python "$code/select_rules.py" "$study/selection" --fold "$fold"
done
python "$code/select_rules.py" "$study/selection"
for suite in force_sensor weight_all
do
    for mode in main omit
    do
        python "$code/evaluate.py" "$study/selection" "$out" checkpoints "$study/raw" "$suite" "$mode"
    done
    for parity in 0 1
    do
        python "$code/replicate.py" "$study/raw" "$suite" "$parity"
    done
    python "$code/short_history.py" "$study/raw" "$suite"
done
python "$code/report.py" "$study/selection" "$study/raw" "$study/results"
```

The evaluation checks the training and code hashes recorded during selection. The report reads the original CSV targets and recomputes scores from retained predictions. Tiny differences across numerical libraries can affect tree splits and threshold decisions.
