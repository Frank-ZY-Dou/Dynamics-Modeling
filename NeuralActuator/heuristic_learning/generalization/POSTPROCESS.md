# Matched inversion and reporting thresholds

Additional control specified after seeing the policy results. The raw static estimate had lower active push MAE and higher no-contact MAE than the program selected by holding out axes. All three inner axis searches chose the same candidate. Test the static current balance with its inversion and force cutoff. Do not select a threshold or replace any score.

1. For pushes, cross damping lengths 0.01 m and 0.05 m with norm cutoffs of 0 and 1.3 N. Keep commands, inferred joint angles, nominal current scale, gravity and timestamps identical. The small damping without a cutoff must reproduce the stored static row. The larger damping and 1.3 N cutoff match the joint reaction estimator selected by omitting an axis. It uses a fitted torque basis with state and friction terms. Only its force predictions are taken from the saved output. No fitting.
2. The payload analogue already has a row in CALIBRATION.md. The static and continuous regressions both average 12 frames and apply a four-frame mean contact score with threshold 0.5. The score is learned from training labels, including in the gated static row.
3. For the 500 g upper endpoint, report the mean downward force on nonzero-label frames separately. Also report the fraction above the heaviest retained level. Crossing that level on some frames does not establish accurate extrapolation.

Use both splits, score every trial, and keep empty and active trials separate. These checks are descriptive. They cannot determine whether the estimator learned individual friction parameters.
