# Does the validation problem change the selected estimator?

This is an additional development experiment. The results of the first search, group removal and recording-count controls motivated it. The original comparisons in DESIGN.md stand unchanged. We do not use the new scores to select a submission or tune the neural models.

## One change to model selection

Repeat the seven outer exclusions from DESIGN.md. In each, compare two policies for choosing from the **same** executable programs. Keep all 37 push candidates or all 20 payload candidates, their order-independent tie break, optimization, sensors and refit data. Rank by out-of-fold MAE over training recordings, with one vote per recording including empty ones. Select the lowest score, breaking exact ties by the name of the candidate. Use all retained training recordings for the final fit. Do not fit on any outer evaluation recording.

* **Repetitions.** For pushes split by repeat index, keeping the two signs and each replay together. For payloads, distribute the repeats of each mass as evenly as possible within each motion across the applicable folds. The empty recordings use the same assignment under both policies.
* **Groups.** Exclude an entire remaining axis with both signs and paired replays, or all loaded recordings of one remaining mass. Each empty payload recording enters one inner query by its repeat index.

Use two folds for pushes and three for loads in both policies, matching the number of fits and the counts of push, replay, loaded lift, loaded pick, empty lift and empty pick per fold. The 500 g group has no lifts. Never split a push from its replay. Every training recording is scored exactly once per policy. The identities, lengths and label distributions of those recordings can still differ between inner folds. Save the full rankings and choices for all outer exclusions before running either policy on the evaluation splits. The earlier four-fold refits are a separate reference.

## How to read the result

Per suite, compare the two policies on the identical omitted tasks. Use the same active, zero, vector magnitude and strong-force metrics as DESIGN.md. Show changes for every axis or mass and the result when weighting groups equally. Only describe a consistent reduction when both validation and test have lower active and equally weighted group errors, a strict majority of active recordings improve on each split and the zero-force MAE penalty is at most 0.010 N on each split. A tie is not an improvement. There is no pooling across suites.

These tests concern the feedback given to a finite search. They do not identify the effect of having a language model propose the candidates. The public splits have been used repeatedly. An absent named push axis does not guarantee zero Cartesian force on that axis in the other trials.
