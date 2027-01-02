# Can force be read from a single conversion factor?

The previous measurements and the identities of the winners of both feedback policies were known when planning these checks. The scores of the new feedback policies were not used to set them. Nothing here enters either candidate pool. Report each row on the full training set and the seven omissions, including the no-contact controls. This is a development study on public recordings.

## Fixed physical check

Use the same causal angle estimate as the push estimator. Subtract the gravity torque of the released MJCF model from current divided by a nominal 0.561 A per N m. Invert the negative transposed tool Jacobian with 0.01 m damping. Constrain payload force to the downward vertical ray. Report each estimate directly. This is a quasi-static check with fixed constants, no identification, friction model, contact classifier or label-based adjustment. It is a local baseline, not a replication of the three prior baselines in the paper.

## Fitted checks

All three programs below first fit the original model of the no-contact current to the retained empty recordings. Call the measured excess current over that model u. At each joint write s = -J^T F for the reaction produced by a labeled force. Use these alternative models of u.

1. **Empty only.** Set u = 0.561 s.
2. **Gain.** Fit u = a s on frames with nonzero forces. Fit each joint independently.
3. **Travel.** Fit u = (a + b tanh(v / 0.05) + c h1 + d h2) s, using the two existing normalized slip states. Use the same nonzero frames and the same optimizer.

For each fitted gain, minimize the sum of squared current errors plus 0.01 times the summed squared moments times the squared distance from (0.561, 0, ...). Keep the nominal gain if the moment vanishes over the whole fit. The forward fit does not regress force on measured currents. For inversion solve for a continuous force that explains all currents jointly. The damping term in current units is 0.561 times 0.01. No motion category, allowed load values, measured pose, paired replay, temperature or force label enters inference. The suite specifies whether to solve in three dimensions or only vertically. The inferred angle and velocity depend on current. These are empirical response relations, not an identification of intrinsic actuator constants.

For every fitted row report the result both before and after applying the same learned contact gate. Average the force over the last 4 frames for pushes and 12 for loads. The gate uses the original 48-tree contact estimator, threshold 0.5 on the last 4 scores. The gated empty-only row therefore also uses contact labels. The raw empty-only row requires the identity of the empty training trials. As a further check on the value of gating, apply the same averaging and gate to the fixed physical check as a separate row.

## Comparisons

Evaluate force components, magnitude, nonzero loads or pushes above 2 N and false responses on the original validation and test splits. Use the same recordings and timestamps as in DESIGN.md. Do not rank physical models by the most favorable test setting or retune a gain after seeing the test outcomes. Synthetic unit checks cover the sign, inversion, conditioning, support between and beyond training levels, and causality. Use the recorded numbers for interpretation only.
