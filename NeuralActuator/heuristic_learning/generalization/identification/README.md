# Where the weight and force estimates fail

A short grasp can leave little time for a robot to weigh an object. On the 500 g test recording the mechanical estimator reported zero on 19 of 262 labeled carrying frames. For another 45 frames it had detected a grasp but had yet to collect a sliding-joint observation. Even after collecting one, it read 4.20 N on average, short of 4.90 N. On the push benchmark the largest increase in false force came from a single no-contact replay. Its command came from a +X push, but most of the error was vertical.

[Protocol](PLAN.md) · [Additional controls](CONTROLS.md) · [Search history](archive.json) · [Frozen sources and training data digests](lock.json) · [Results by recording and run](results/trials.csv)

## Scope

This is a follow-up on the [mechanical starting point](../synthesis/). The public evaluation recordings had been examined in that study. They motivated the questions. In this round, proposals, diagnostics and selection used only the remaining training recordings in each outer exclusion. Both public splits were scored after the joint lock. These are development results. The two baselines below are calibrated equations. The corresponding NeuralActuator refits belong to a [separate study](../DESIGN.md).

Delete one complete mass across motions or both signs of one push axis and its empty replays. Each of the seven outer folds uses 56 or 64 retained training recordings. Within each, leave out another group for feedback, refitting the estimator and all trained channels. The deployment inputs are current and past motor currents and commands. Neither class labels nor the paired no-contact trajectory are available at prediction time.

## Weight during the heaviest grasp

For each sliding joint observation let $h_i$ be the signed vertical moment arm, $y_i$ the motor torque after directional friction inversion and gravity subtraction, and $r_i$ the residual scale. With $v_i=0.995^{t-t_i}/r_i^2$ within a continuous detected grasp, the unclipped estimate is

$$
u_t = \frac{P_t+\sum_i v_i h_i y_i}{1+B_t},\qquad B_t=\sum_i v_i h_i^2.
$$

The starter $P_t$ averages the latest 12 nonnegative regression estimates. A grasp requires a four-frame mean classifier response above 0.5. Loss of the grasp resets the sums. Let $w_i$ denote the training or scoring label at the time of the observation. On an open gate, the following identity separates the sources of signed error, including changes of label inside the detected grasp.

$$
w_t-\max(0,u_t) =
\frac{w_t-P_t + \sum_i v_i h_i(h_i w_i-y_i)+\sum_i v_i h_i^2(w_t-w_i)}
     {1+B_t} + \min(0,u_t).
$$

On a closed gate the deficit is $w_t$. The test mean deficit during carrying was 1.419 N. The terms were 0.355 from missed detection, 0.696 from the weighted starter and 0.368 from the joint observations. Joint 2 contributed 0.306 N. History across labels and clipping contributed zero within rounding. These are additive terms in the estimate. Their physical causes remain unresolved.

| State while carrying | Validation frames | Mean (N) | Test frames | Mean (N) |
| --- | ---: | ---: | ---: | ---: |
| Gate closed | 48 | 0 | 19 | 0 |
| Gate open, no sliding evidence yet | 45 | 3.058 | 45 | 1.772 |
| Gate open, at least one observation | 259 | 4.261 | 198 | 4.203 |
| All labeled frames | 352 | 3.526 | 262 | 3.481 |

[By state](results/states.csv) · [Signed terms and phases](results/phases.csv) · [Instantaneous moments by joint and velocity sign](results/joint_moments.csv). The last file groups by the sign of the four-frame backward speed. Direct moment ratios with very little information can be unstable. They are diagnostics only.

## Why an empty command replay can produce force

For a tool force $f$, write $A=-J^\top$ and stack the same matrix twice to match two motor residuals, one from modeled gravity and one from empty-motion regression. Both use the same currents. With diagonal training precision $W$ and residual $z$, the mechanical law solves $D=(A^\top W A+\lambda I)^{-1}A^\top Wz$. The new vector $L$ averages $D$ over four frames. A learned monotone gain $K$ uses the four-frame average of $\sqrt{D^\top A^\top Wz}$. Consequently a persistent modeling error along a force direction can drive both the estimate and its gain.

On the +X test replay, $K$ was positive on 94.1% of frames. The older fitted vector $F$ exceeded its 1.3 N threshold on 48.8%. At fixed realized gain, the vertical mean of −1.638 N included contributions of −0.548 and −1.072 N from the empty-model residual channels of joints 2 and 3. The corresponding validation replay averaged −1.540 N. These contributions hold the solve and gain fixed. They do not isolate the effects of retraining or identify a hardware fault.

| Vector | Multiplier | Validation push | Validation replay | Test push | Test replay |
| --- | --- | ---: | ---: | ---: | ---: |
| Earlier $F$ | Gate on $F$ | .7230 | .0174 | .8054 | .0588 |
| Earlier $F$ | Gain $K$ | .7584 | .0806 | .8450 | .0916 |
| Mechanical $L$ | Gate on $F$ | .7236 | .0119 | .6541 | .0611 |
| Mechanical $L$ | Gain $K$ | .7670 | .1002 | .6802 | .1083 |

The old gate always uses $F$, even when the output vector is $L$. All values are whole-recording MAE in N per component. Replacing both parts raised test replay error by .0495. Averaging the two substitution orders assigns .0400 to the gain and .0095 to the vector, sharing their interaction equally. Test push errors changed by +.0328 and −.1581 respectively. Whole-recording push error **rose** on validation, while error on frames above 2 N fell on both splits. The +X replay accounted for 93.5% of the net test replay increase. Removing it descriptively changes the other five means from .00086 to .00471 N per component.

[Changes by recording](results/components.csv) · [Fixed-gain projections](results/projection.csv). The components table's interaction is already included in the two allocations. Its last column is the mean absolute new output on frames the earlier gate rejected, divided by the full recording length.

## Matched program revisions

Separate ephemeral Codex CLI sessions wrote two expressions for each proposal. One maps measurements to an observation and the other performs the temporal update or computes the output gain. The starting pair is fixed. Each fold has two trajectories per condition and three new proposals per trajectory. This gives 84 proposals plus one shape repair. The sessions had no tool actions. The CLI used medium reasoning effort and the default model, which was not pinned. The [prompt builder](revision.py) reconstructs the exact text used in each call. The [interpreter](expressions.py) implements a restricted causal expression language. The training audit below checks the prompt digests, validity decisions, scores and winning indices. Reproduction uses the archived programs and needs no model service.

Only the feedback condition sees inner diagnostics while writing. Both branches use the same inner-score selection rule including the starter. Report the average of the two selected errors, never the better of the two. The no-feedback control has the same number of attempts. A program can change the meaning of its intermediate scalar, for example from a weight to a correction. Plugging that scalar into the old temporal equation can break the interface. Interpret the single-block replacements as compatibility checks.

Numbers below are validation / test in N. Payload scores cover seven active recordings, push and replay scores six each. Every public recording is weighted equally after averaging time indices 0 through T−2. Push MAE averages Cartesian components. Empty payload controls are separately averaged across the four exclusions, which reuse the same two recordings.

| Estimator | Payload | 500 g whole recording | Push | Replay |
| --- | ---: | ---: | ---: | ---: |
| Mechanical | .3014 / .2667 | .5559 / .6608 | .7670 / .6802 | .1002 / .1083 |
| No feedback | .3010 / .2675 | .5571 / .6589 | .7667 / .6799 | .0998 / .1080 |
| Feedback | .2921 / .2603 | .5517 / .6555 | .7553 / .6736 | .1005 / .1086 |
| Final proposal with feedback | .3077 / .2700 | .5519 / .6557 | .7524 / .6682 | .1005 / .1086 |

The selected feedback programs met the weight endpoint, reducing the absolute carrying bias by .0106 / .0146 N on the heaviest recording. On test the mean reading rose by about 1.5 g, leaving a shortfall of about 143 g. There is only one 500 g recording per split. Giving all joints a common residual scale achieved lower payload means (.2847 / .2528), but raised 500 g validation error.

The feedback programs missed the replay endpoint. Three of six replays improved in each split and both means increased slightly. No feedback met the endpoint with a reduction of about .0003 N per component on test. The predeclared crossed estimator $L$ with the old gate met the endpoint relative to the mechanical start. Uniform torque precision and a refitted gain yielded lower active means (.6657 / .6204) but only three test replays improved. These are secondary contrasts. None can replace the locked selection using evaluation scores.

[All ablations](results/summary.csv) · [Paired results](results/pooled.csv) · [Consistency and leave-one-group-out checks](results/comparisons.csv). Two search runs do not characterize search variance. The measurements support a small descriptive gain on loads and do not establish that feedback reliably improves both tasks.

## Reproduction

Run from the NeuralActuator directory with the [parent environment](../README.md) and public OMX recordings. Use an empty work directory outside any dataset folder. The audit stage is training-only. The score command evaluates the frozen programs and refuses to overwrite its output. The last command reads the saved feature arrays and the training replays to recover the projection weights.

~~~bash
set -eu
code=heuristic_learning/generalization/identification
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu
for fold in x y z 200g 300g 400g 500g; do
    python "$code/observations.py" "$work/inner" "$fold" || exit 1
done
python "$code/experiment.py" audit "$work/inner" --lock "$work/check.json"
cmp "$work/check.json" "$code/lock.json" || exit 1
python "$code/experiment.py" score "$work/predictions"
python "$code/endpoints.py" "$work/predictions" "$work/tables"
python "$code/diagnostics.py" "$work/predictions" "$work/tables"
diff -r "$code/results" "$work/tables"
python -m pytest -q "$code"
export PRIOR_SCORES="$work/predictions"
~~~

The digest check is byte-exact. Small numerical differences between environments may affect the final table diff. Test the statistical and algebraic invariants separately before interpreting any disagreement.
