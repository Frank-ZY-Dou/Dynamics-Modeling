# Revising force estimators from training failures

Can a program writer improve an estimator by inspecting its errors? We ran two searches on the same OpenManipulator-X recordings. The first allowed the writer to revise a force equation after each round of training feedback. The control allowed the same number of revisions, withholding the scores until selection. The comparison did not show a consistent benefit from feedback. A separate follow-up found a larger effect from treating weight as constant while an object is held.

[Search protocol](PROTOCOL.md) · [Equation interface](interface.txt) · [Revision histories](programs.json) · [Mechanical initialization](guided.json) · [Results by recording](results/trials.csv)

## Design

Remove one push axis with both signs and their paired replays, or one mass in all motions, before fitting any parameters. The retained lists contain 64 push recordings, 56 payload recordings for omissions of 200, 300 or 400 g, and 64 for the 500 g omission. The absent label is excluded across all repetitions. A push in another direction may still have a component on the omitted axis. The test set contains six pushes, six no-contact replays, seven loaded trials and two empty motions. Both empty motions recur in all four mass folds.

One program per task family starts the search. In each of the seven exclusions each branch then has three opportunities to write a new program. The writer can introduce state variables, change the geometry or combine the regressions, within a limit of 18 assignments. It receives only the [interface and task description](prompts.py), its own prior proposals and, in the feedback condition, grouped training diagnostics. A separate experiment supplies an initial estimate derived from mechanics and runs three further revisions per fold. This gives 2 + 42 + 21 = 65 generated programs. We used individual ephemeral Codex CLI calls at medium reasoning effort. There were no tool actions or repairs. The CLI default model was not pinned. There is one search trajectory per condition and fold. We cannot estimate the variability of a repeated search from these data.

The common inputs at prediction time are present and past commands and motor currents, including causal features fitted on retained training data. The estimator has no recording identifiers, labels or future frames. Its pose estimate comes from the commands and currents. In each inner fold all regressors, contact classifiers and motor calibrations are refitted. The selection score is the mean of whole-recording errors across inner queries, including unloaded ones. Both branches retain the lowest scoring program, including the start. All choices in each experiment were locked before evaluation of that experiment. The public benchmarks have been used in prior development, including in designing these follow-ups.

## Matched revisions

Errors are in N. The push error averages absolute errors over XYZ, then over time. The payload error is the absolute vertical error averaged over time. All methods include the first frame and end at frame T−2 with zero-based indexing. Each recording has one vote. Each pair of numbers below gives **validation / test**. The last column isolates no-contact replays of the push commands.

| Estimator | Push | Payload | Replay |
| --- | ---: | ---: | ---: |
| Earlier grouped selection | 0.723 / 0.805 | 0.489 / 0.432 | 0.017 / 0.059 |
| Shared generated start | 0.680 / 0.655 | 0.605 / 0.604 | 0.268 / 0.254 |
| Revisions without scores | 0.687 / 0.680 | 0.533 / 0.569 | 0.208 / 0.197 |
| Revisions with scores | 0.733 / 0.731 | 0.523 / 0.535 | 0.180 / 0.177 |
| Mechanical start, follow-up | 0.767 / 0.680 | 0.301 / 0.267 | 0.100 / 0.108 |
| Mechanical start with revisions | 0.720 / 0.679 | 0.319 / 0.270 | 0.095 / 0.109 |

For example, in the 200 g omission the second revision first projected joint torques onto the vertical Jacobian. It downweighted joints whose torques disagreed with that projection, projected again, and used gripper activity to release a persistent weight estimate. The training scores were 0.575, 0.529, 0.469 and 0.472 N. The third revision lost to the second. The full equations, proposed explanations and scores are in [programs.json](programs.json), under `200g → history → adapt`.

Feedback reduced mean payload error on both splits, with 3/7 lower errors on validation and 4/7 on test. It raised mean push error on both. Neither comparison satisfies the [joint criteria](../DESIGN.md) across splits. The earlier grouped search uses a different search budget. Mechanical initialization was designed after the matched experiment. Its effect cannot be attributed to the program writer.

## A constant load and a varying moment arm

Let $w$ denote a positive downward weight, $h$ the model gravity torque, and $a_j$ the vertical Jacobian for joint $j$. Quasi-static balance gives $T_j=h_j+a_j w$. A reversal changes the motor current required to support the same torque. On turning rows fit

$$u=b+\eta v+\kappa T + d(c+\lambda |T|), \qquad u=I/0.561, \quad d=\operatorname{sign}(v).$$

The units of current are A. With $\kappa>\lambda\geq0$, $z=u-b-\eta v-dc$ and $T$ have the same sign. Thus $T=z/(\kappa+d\lambda\operatorname{sign}z)$. The turning test uses a causal five-sample slope, speed above 3 degrees/s and travel of at least one degree in the current direction. We estimate the model on retained labeled recordings. See [calibration](FEASIBILITY.md) for the priors, bounds and loss.

To avoid dividing by a short moment arm, accumulate the numerator and denominator of a single weighted regression. For turning rows $i$ within a detected grasp, let $y_i=T_i-h_i$, $q_i=0.995^{t-t_i}/s_i^2$. Use a moving-row residual width $s_i$ estimated per joint. With a causal regression estimate $w_{0,t}$ and a fixed prior precision $\rho=1$ in inverse square newtons, read

$$\widehat w_t=\max\left(0,\frac{\rho w_{0,t}+\sum_i q_i a_i y_i}{\rho+\sum_i q_i a_i^2}\right).$$

The sums reset on loss of contact. A short arm contributes little curvature. Under independent, centered torque noise with variance $s_i^2$, no prior, no forgetting and a correct model, the unconstrained estimate has variance $1/\sum_i a_i^2/s_i^2$. A persistent torque error proportional to $a_i$ is indistinguishable from a weight offset in this model. The experimental widths are quantiles, the moments and current share measurement errors, and accelerations are omitted. This calculation explains the weighting without providing confidence intervals for the hardware.

| Changes to the weight estimator | Validation | Test |
| --- | ---: | ---: |
| Current turning rows only, same starter | 0.442 | 0.372 |
| Accumulate within a grasp | 0.301 | 0.267 |
| Remove starter after first informative row | 0.315 | 0.268 |
| Refit with a common width across joints | 0.285 | 0.253 |
| Common width, also remove the load-dependent loss term | 0.442 | 0.482 |

Accumulation reduced error on six of seven tasks on each split. The starter and detector still use labels during fitting. On the sole 500 g test trial, the estimator averaged 3.48 N on the loaded frames against 4.90 N. Of 262 loaded frames, 19 yielded zero. The remaining 243 averaged 3.75 N. Their contribution to the full-recording MAE was 0.388 N, larger than the 0.130 N from the zero readings. [Per-trial breakdown](payload.csv)

## Why projection can fail

An arbitrary push can change sign and magnitude during a grasp. Instead of accumulating a scalar weight, the [mechanical push estimator](START.md) solves the instantaneous inverse problem with $A=-J^\top$. The reduction in squared residual from allowing a nonzero force determines a learned scalar shrinkage. The new estimator reduced test push MAE by 0.125 N relative to grouped selection, but raised no-contact MAE by 0.0495 N. Validation push MAE rose by 0.044 N.

We also tried [enforcing torque intervals](FEASIBILITY.md) on each nonzero estimate. The projection reduces squared Euclidean error when the true force is inside the interval. On the six pushes and their six replays, the interval covered 27,439 of 31,192 eligible joint-frame pairs. Only 768 of 2,988 nontrivial corrections satisfied that premise. Squared error increased on 1,825 corrections. Test component MAE rose from 0.805 to 2.339 N. A coverage check must include the rows at which the estimator actually changes. [Conditional checks](results/bounds.csv) · [Correlated-error correction](MECHANICS.md)

## Reproduction

Use the NeuralActuator environment and data described in the [parent study](../README.md). Run from the NeuralActuator directory. The first command rebuilds the input channels and inner folds, reproduces every archived prompt digest and selection, then scores the locked methods. It verifies the seven tables against the checked-in results. The remaining commands recover the proposal histories from the 65 stored replies and reproduce the diagnostic breakdown. No API credentials are required.

```bash
code=heuristic_learning/generalization/synthesis
work=$(mktemp -d)/replay
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu
python "$code/replay.py" "$work" --jobs 4
python "$code/revise.py" "$work"
python "$code/breakdown.py" "$work"
python -m pytest -q "$code/test_synthesis.py"
```

For a new trajectory, use `revise.py --writer /path/to/adapter` with a fresh work directory containing only the two cross-fitted channel directories produced by `channels.py` and `origin.py`. A trusted writer reads a single prompt from standard input and returns a JSON object with two strings, `code` and `hypothesis`. The runner uses a temporary working directory and suppresses inherited configuration. Provide any necessary process isolation separately. Keep new results separate from the archived choices. Score new programs only after freezing all choices. Generated equations are parsed as a limited expression language and never run as Python.

The [per-recording table](results/trials.csv) includes a measured-state neural diagnostic under `telemetry`. It has a shorter training budget and lacks the simulation loss. For complete simulation retraining use the [parent protocol](../DESIGN.md). Pass a complete evaluation directory to `audit_search.py "$work" "$work/with_simulation" --simulation "$eval"`. The checker requires seven or 21 matched fits, validates training manifests and averages errors over seeds. No partial round enters these comparisons.
