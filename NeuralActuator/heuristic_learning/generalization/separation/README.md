# Can joint torque distinguish contact from an empty replay?

The +X command replay produced a sustained downward force even though the tool was unloaded. On the public test replay the previous observer reported **−1.638 N** vertically. The posture terms in the learned empty-current reference contributed **−1.700 N** at the original realized gain. Other terms partly canceled them. Using only gravity as the reference, without changing that gain, gave **−0.031 N**. This identifies a large term in the estimator. The physical source of the current residual remains ambiguous.

The primary experiment separated contact classification from conditional force estimation and searched for both equations independently. **The selected pair missed both prespecified targets.** The paired ablations include an encouraging secondary result on pushes. None of the weight controls met the 10% criterion for a material improvement at 500 g.

## Protocol and scope

Drop one complete axis with its replays or one weight across actions. Refit within each of seven training folds. Leave another group out inside that fold to provide program feedback. Each branch has three proposals per run, two runs with feedback and two score-free proposal runs, with the same selection rule. That yields 168 proposals across 56 trajectories. One malformed response needed the allowed formatting retry. A worker interruption left three requests unanswered. The same prompts resumed without discarding completed proposals. These folds produced 424 inner recording predictions, including repetitions across folds.

Only training-fold data entered the search or calibration. Both public evaluation splits had been studied previously and motivated these questions. The comparison is a development study. All choices were locked together before evaluating the saved signals. The comparison with separately retrained full NeuralActuator models is pending. No row here is a surrogate for that comparison.

Each entry below gives validation / test. The two program runs are averaged after evaluating each run. Whole-trial MAEs include approach and release, with recordings weighted equally. Push means cover six signed directions and six empty command replays. Strong frames have reference norm above 2 N. Load means cover seven loaded recordings, excluding the two unloaded trajectories separately evaluated with all four fits. Each split has only one 500 g recording.

### Push MAE in N per component

| Method | Six pushes | Strong frames | Six replays | +X replay |
|---|---:|---:|---:|---:|
| Previous mechanical observer | .767 / .680 | 1.042 / .931 | .100 / .108 | .575 / .626 |
| Previous vector with regression threshold | .724 / .654 | 1.017 / .931 | .012 / .061 | .051 / .365 |
| Separate starter | 1.433 / 1.451 | 2.410 / 2.450 | .242 / .258 | 1.449 / 1.542 |
| Gate revisions only | 1.439 / 1.473 | 2.414 / 2.483 | .260 / .271 | 1.541 / 1.615 |
| Vector revisions only | .958 / .907 | 1.424 / 1.352 | .174 / .196 | 1.045 / 1.171 |
| Both branches, no feedback | 1.450 / 1.484 | 2.473 / 2.498 | .224 / .274 | 1.335 / 1.639 |
| Both branches, feedback (primary) | .962 / .922 | 1.428 / 1.372 | .186 / .207 | 1.107 / 1.226 |
| Starter gate, previous vector | .752 / .661 | 1.008 / .885 | .093 / .103 | .560 / .617 |
| Starter gate, gravity reference | .673 / .630 | .922 / .873 | .013 / .017 | .078 / .096 |
| Starter gate, leverage weighting | .670 / .599 | .915 / .816 | .018 / .022 | .105 / .127 |

The last row is a [secondary control](CONTROLS.md), defined during training-only development. Its MAE was lower than the previous mechanical observer on five of six active recordings in both splits and five and four empty replays. The +Z push became slightly worse on both. Against the earlier regression-threshold combination, the secondary row had higher validation replay MAE and won only three of six test pushes. Neither comparison warrants a universal ordering.

**What changed on +X?** In validation and test, every frame had leverage above the 95th percentile of the retained empty training movements. Median ratios to this percentile were 19.8 and 23.4. At fixed gain the centered posture block contributed −1.668 and −1.700 N. The total from joint 3 was −1.022 and −1.080 N. These are two different decompositions of the same signal. The vertical inverse gain on the test trajectory, 4.15 N per N·m, lay within the range for the other directions.

The leverage rule scales the learned reference precision by 1/(1+h/h95). Its test +X detector was still open on **89.8%** of frames. The resulting force norm stayed below 1 N throughout. Lower false force and better contact recognition are distinct outcomes.

### Payload errors in N

| Method | Seven loaded trials | 500 g whole trial | Mean read while carrying, label 4.90 | 500 g carrying MAE |
|---|---:|---:|---:|---:|
| Previous mechanical observer | .301 / .267 | .556 / .661 | 3.526 / 3.481 | 1.374 / 1.420 |
| Previous search | .292 / .260 | .552 / .655 | 3.536 / 3.495 | 1.364 / 1.405 |
| Separate starter | .540 / .511 | .774 / .755 | 3.699 / 3.823 | 1.912 / 1.597 |
| Both branches, no feedback | .437 / .439 | .743 / .750 | 3.584 / 3.720 | 1.816 / 1.539 |
| Both branches, feedback (primary) | .430 / .445 | .642 / .770 | 3.649 / 3.603 | 1.488 / 1.437 |
| Label gate with primary conditional estimate | .371 / .364 | .585 / .525 | 3.691 / 3.603 | 1.446 / 1.437 |
| Starter gate with prior sliding observer | .296 / .269 | .527 / .651 | 3.598 / 3.630 | 1.302 / 1.270 |
| Revised gate with posture response control | .640 / .658 | .999 / .968 | 4.734 / 4.690 | 2.389 / 1.966 |

In the test trial the primary detector was open on 99.6% of labeled carrying frames, averaged over both runs. Of the 1.297 N signed shortfall, 0.019 N came from closed frames and 1.278 N from open frames. The first half-second was especially difficult, yet the subsequent mean was still 0.836 N low. With labels substituted for the decision, the whole-trial MAE fell to .525 N and the carrying mean remained 3.603 N. A separate posture-dependent correction brought that mean to 4.690 N at the cost of larger frame errors. The nominal label does not measure how much load was actually supported at the tool.
**A limit on any attenuating gate (post hoc).** For a fixed nonnegative ungated output $u_t$, even an oracle choosing a multiplier in $[0,1]$ at every sample incurs at least $(w_t-u_t)_+$ error. This is tight. Its whole-trial average equals half the difference between carrying MAE and signed carrying bias in the label-gated row, times the fraction of carrying frames. The two-run means are .537 N on validation and .499 N on test. The validation target for a 10% reduction is .500 N. The conditional estimate itself must change to reach both targets. This calculation uses the locked scores only.

## Experiment

All methods use commands and motor currents. None receives a force label at inference. The arm pose is estimated from rate-limited commands and current. This matters because both the geometric term and the current residual inherit current noise.

For pushes let $A=-J_v^\top$, with $J_v$ the translational tool Jacobian. Two descriptions of the joint residual are $r_g=i/0.561-H(q)$ and $r_e=i/0.561-b(x)/0.561$. The empty-motion fit $b$ predicts current. The two residuals share a sensor. The earlier observer inverts both with diagonal weights. For a fixed pose and a fixed realized gain,

$$
f_z = \big[k \,\mathrm{avg}_4\{(B_g+B_e)r_g + B_e(H-b/0.561)\}\big]_z .
$$

Here $B_j=(A^\top(W_g+W_e)A+\rho I)^{-1}A^\top W_j$. The first term is present even if the two references agree. The second measures the net shift from substituting one learned reference. [Attribution](attribution.py) further expands the centered regression terms. Their sum and the separate joint sum must each recover the original signed vertical force on every frame. Individual terms depend on the coordinate system and on the learned model. They do not identify a hardware fault.

### What makes a contact distinguishable?

If a residual includes an unknown additive motor torque $d$, a single sample $Af+d$ is also consistent with $f+u$ and $d-Au$. The four joint currents leave only one orthogonal consistency check when A has rank three. Changing pose helps when d is constant over a short interval. It cannot distinguish a gravity load error proportional to $J_z^\top$ from the corresponding vertical force.

[Residuals](residuals.py) stack 24 causal samples, whiten the four distinct motor signals by training empty scales, then remove a separate constant bias for each joint. For a design X, subtract the time mean from its columns and from the signal. The reduction in squared residual on fitting the centered columns is computed both for a constant force and a force acting over just the last eight samples. A fixed pose removes all information about constant force under this nuisance model. A step still has a contrast. Motion-dependent friction can mimic that contrast. The contrast is a contact feature and carries no probability guarantee.

### What is estimated when contact is present?

[The forward fit](residuals.py) regresses torque on the joint image of labeled force, controlling for gravity, posture, speed and bounded motion history. The load design uses $A=J_z^\top$ for positive downward weight. Residualizing the load column against passive terms gives a partial information statistic for each joint. A regularizer pulls weak slopes toward one, so a plausible fitted slope alone does not prove excitation. The inverse combines 4 push or 12 weight frames with per-joint precisions. The weight output has no upper bound set by the training masses.

[The program interface](design.py) isolates the two branches. The detector sees raw signals, residuals, geometry and causal support scores. The force program has no detector output or support history. Both can use common telemetry. Independence refers to execution and choice of objective, not statistical independence. The two branches meet in a single multiplication. `oracle_*` rows substitute labels for the decision and are diagnostics only. The old sliding observer integrates evidence inside its own predicted grasp, so its crossed control keeps that history.

## Reproduction

The [replay script](../../reproduction/replay.sh) runs both studies in order. For a manual run, first complete the [identification commands](../identification/#reproduction) in the same shell to set `PRIOR_SCORES`.

Run from the NeuralActuator directory with the public recordings, model and dependencies used for [the preceding study](../identification/). Use a fresh scratch directory. Keep CPU math single-threaded. The seven folds can be prepared in parallel. The audit replays archived proposals, never calls a model service and checks every feedback message and selection. The previous study's scored directory is required for the last two commands. The scoring program enforces the previous lock, training identities and the exact signature of each evaluation file in [the manifest](prior_files.txt).

~~~bash
set -eu
test -d "$PRIOR_SCORES"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
s=heuristic_learning/generalization/separation
work=$(mktemp -d)
for f in x y z 200g 300g 400g 500g; do
  python "$s/residuals.py" "$work/inputs" "$f"
done
python "$s/registered.py" audit "$work/inputs" --lock "$work/lock.json"
cmp "$s/lock.json" "$work/lock.json"
python "$s/registered.py" score "$PRIOR_SCORES" --out "$work/scores"
python "$s/reporting.py" "$work/scores" "$work/tables"
diff -r "$s/results" "$work/tables"
~~~

See [the design](PLAN.md), [additional controls](CONTROLS.md), [equation proposals](archive.json), [locked code](lock.json), [per-run push records](results/push.csv), [per-run load records](results/load.csv), [trial means](results/pooled.csv), [omission groups](results/groups.csv), [leave-one-group-out means](results/omissions.csv), [paired differences](results/paired.csv), [decision and force substitutions](results/effects.csv), [empty-reference decomposition](results/reference.csv) and [calibration diagnostics](results/calibration.csv).
