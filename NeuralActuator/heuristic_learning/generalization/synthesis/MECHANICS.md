# What a second force estimate can add

This separate development experiment follows the training diagnostics of the free equation search. No outer results from that search have been used. The design addresses estimation from logged commands and current. All torque signals are proxies and use the same current sample as the fitted force.

## Virtual work

Let $f$ denote the external force on the tool. Joint equilibrium gives $\tau_m+J^\top f-h=\epsilon$, with unmodeled dynamics, gearing, friction and sensor errors in $\epsilon$. Consequently use $A=-J^\top$ and $y=I/0.561-h$ so $y=Af+\epsilon$. For a payload use its nonnegative weight $w$ and $A=J_z^\top$, since $f=-w e_z$. This is a vertical quasi-static proxy. It ignores translational acceleration of the load. We estimate $q$ from command and current before computing $J$ and model gravity $h$. We also have a second torque residual $R$ after fitting the zero-load response. Stack these two readings and repeat $A$ twice.

A force estimate carried by an unconstrained regressor can have the right magnitude in training but the wrong response to load changes. With a fixed pose, a new external force $\Delta f$ changes every joint's expected reaction by $A\Delta f$. The same map works on a missing direction as long as that direction generates measurable torque. A null direction provides no such signal.

## Correction with shared sensor noise

Let $F=f+b$ be the ungated fitted estimate. Subtract its implied torque from the two readings. The innovation $v=y-AF=\epsilon-Ab$ can be computed online. Consider $\widehat f=F+Gv$ at fixed $A$. Write $S_{uv}=E[uv^\top\mid A]$ for the **uncentered** second moment during contact. If $S_{vv}$ is invertible, $G_*=-S_{bv}S_{vv}^{-1}$. For every $G$,

$$
E[(b+Gv)(b+Gv)^\top\mid A] =
S_{bb}-S_{bv}S_{vv}^{-1}S_{vb}+(G-G_*)S_{vv}(G-G_*)^\top.
$$

This follows by expanding the products and using $S_{bv}+G_*S_{vv}=0$. The oracle reduction in squared error along direction $u$ is $\|S_{vv}^{-1/2}S_{vb}u\|^2$. A second, highly correlated measurement need not add anything. The equation does not require independent errors. A scalar example illustrates the danger of assuming independence. If $F=f+b$ and $y=f+2b$ with $A=1$, the innovation equals $b$. Subtracting it recovers $f$ exactly. An inverse-variance average that ignores the shared error instead produces $f+1.2b$.

We estimate a single pooled moment for $(b,\epsilon)$ from inner out-of-fold predictions, giving equal weight to each active recording. Use frames above 2 N on pushes and all loaded frames on payloads. Mix the empirical matrix with 5% of its diagonal and add a numerical floor of $10^{-8}$ in each channel's squared units. Form $S_{bv}=S_{b\epsilon}-S_{bb}A^\top$ and $S_{vv}=S_{\epsilon\epsilon}-AS_{b\epsilon}-S_{\epsilon b}A^\top+AS_{bb}A^\top$ at the current pose. Since the joint matrix is estimated rather than known and the pooled moment need not equal the conditional moment, the oracle result is not a guarantee about test MAE. A fitted readout biased in a new direction may also invalidate the pooled model.

## Matched controls

Freeze one primary implementation before the first outer evaluation. Use the full correction, then the same contact decision as the prior continuous load regression (four-sample trailing probability above 0.5), then the same temporal filter for every arm of this comparison. For pushes average the latest four force vectors. For payloads use a causal average of up to 96 samples of the current detected carry, reset on each disengagement. This additional assumption is plausible for weight and inappropriate for a changing push. Clamp downward load at zero after averaging.

Also report the fitted estimate with no correction, the same correction with only diagonal moments, and the full correction with short history (four for push, twelve for loads, averaging before applying the gate). For payloads include the uncorrected short history. Report the fixed 50 mm static inverse with the same gate and history. No search over these controls. In all cases evaluate all recordings and splits of the original protocol. Report squared error before temporal filtering on strong or loaded frames as a separate check on the derivation. The primary test of adding the correction compares it to the matched uncorrected estimate under the same MAE, majority and zero-force rules as the equation search. Comparisons to the original grouped selector also change postprocessing on pushes. No attribution of gains to theory by comparing unrelated systems.
