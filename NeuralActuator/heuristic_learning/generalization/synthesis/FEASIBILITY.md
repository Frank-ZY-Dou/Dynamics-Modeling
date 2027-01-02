# From virtual work to a correction with a checkable premise

This additional development study was specified after the initial equation search and the pooled moment study. Their test results are known. Both comparisons stand independently. No choice here can replace the earlier primary methods.

## Motor law

Current includes the torque that holds the arm up and the torque needed to move a geared joint. The sign of the latter depends on which way the joint turns. We use a piecewise affine approximation to that distinction, following earlier work on [load-dependent transmission losses](https://doi.org/10.1016/j.ifacol.2024.08.502). The transmission and its coefficients are not identified independently of these recordings.

With current in amperes let $u=I/0.561$, $T=h+Af$, $A=-J^\top$ for a push or $A=J_z^\top$ for downward weight. At a turning joint use

$$u=b+\eta v+\kappa T+d(c+\lambda |T|),\qquad d=\operatorname{sign}(v).$$

Estimate speed by the trailing five-point line slope on the current-derived joint angle. Require speed above three degrees per second and at least one degree of cumulative travel since reversal. Fit only accepted rows on retained training trials. Use a robust quadratic fit with four iteratively reweighted solves, a 0.06 Nm Huber breakpoint and ridge toward the nominal conversion with zero drag and offset. Parameterize $\kappa=\beta+\lambda$ with $\beta\ge0.2$ and $\lambda,c,\eta\ge0$. This makes both directional laws strictly increasing in $T$. With $z=u-b-\eta v-dc$, their exact inverses are

$$T_d=z/(\kappa + d\lambda \operatorname{sign} z).$$

When the direction is unreliable, keep the interval between the two inverses instead of using the last direction. This interval is a modeling assumption. In each joint and state expand it symmetrically by the training 90th percentile of the distance to the interval, with a minimum of 0.01 Nm. Calibration residuals are in-sample and do not guarantee coverage on a new direction or load.

## One projection step

For a joint with row $a^\top$ of $A$, subtract gravity from the torque endpoints to get $[l,h]$. Given estimate $x$, compute $r=a^\top x-\mathrm{clip}(a^\top x,l,h)$ and update

$$x^+=x-a\,r/(\|a\|^2+\delta^2),\qquad\delta=0.02\,\mathrm{m}.$$

If the true $f$ satisfies that interval then $r a^\top(x-f)\ge r^2$. Expanding the square gives

$$\|x-f\|^2-\|x^+-f\|^2
\ge r^2(\|a\|^2+2\delta^2)/(\|a\|^2+\delta^2)^2.$$

The result holds row by row even if the intervals were estimated using the same current as $x$. In one dimension it implies a nonincrease of absolute error. It does not guarantee component MAE for a three-dimensional push. A zero row conveys no information and a violated premise can make a correction harmful. We check the inequality on the actual eligible steps. The labels used for checking it are unavailable to the predictor.

## Predictions and tests

The primary follow-up applies one sweep in order J1 through J4 to the earlier group-selected estimates (the joint reaction fit for push, gated continuous regression for load), leaving the contact decision unchanged. Only adjust a nonzero estimate. Clamp the final weight below at zero. Compare with the exact unmodified estimate using the same criterion as the search. Give the same paired diagnostic on the feedback-selected programs. Check adding the directional term by also fitting the reduced law with $\lambda=0$. For the noise-width ablation set the expansion to zero. Show every variant including reversals. Do not tune the width on either public split.

A separate payload estimate assumes one constant nonzero weight during each detected carry. Use the nominal branch inverse on turning joints. Accumulate $\sum a(T_d-h)/s^2$ divided by $\sum a^2/s^2$ within a carry, discounting the sums by 0.995 per frame. Here $s$ is the training width on moving frames. Add the fixed starter precision of one inverse square newton on the current unprojected continuous estimate. Reset both sums whenever the original contact decision is off. This row tests whether excitation along the path makes weight easier to identify. Include no-memory and equal-precision controls, using one pooled width for the latter. It is inapplicable to an arbitrary time-varying push.

Mark these as follow-up estimates on reused recordings, including the prior choice of turning thresholds. No private recording, pretrained estimate from another dataset, angle measurement, target weight, task name, true motion or force label enters inference.
