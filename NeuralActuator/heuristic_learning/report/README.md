# Heuristic Learning for Robot Dynamics Modeling and External Force Estimation

Zhiyang Dou, Yuri Ivanov, Wojciech Matusik · Technical report · January 2027

[PDF](paper_heuristic_learning.pdf) · [Cite this report](citation.bib) · [Bibliography](references.bib) · [Code and instructions](../)

## Evidence for the tables

[Tables I–V](tables.csv) contain 164 scores. Each row gives the split, metric, unit, method, number of trajectories, numerical value, printed value and source path relative to `heuristic_learning/`. Run this check from `NeuralActuator/` with Python 3.10 or later. It uses only the standard library.

```bash
python heuristic_learning/reproduction/report_tables.py --check
```

The check rebuilds the entries from trial scores. Remove `--check` to print the CSV. To run the estimators on the original recordings, follow the [reproduction instructions](../#reproduce).

| Table | Comparison | Evidence |
|:---|:---|:---|
| I–II | Full training coverage, same test trajectories | [Motion](../results/tasks.csv), [J3 counts](../results/condition_trials.csv), [forces](../force_study/results/trials.csv) |
| III | Full estimator, short history, model D, neural rollout and measured state | [Selection](../force_study/results/selection.csv), [trial scores](../force_study/results/trials.csv), [nine-frame refits](../force_study/results/sensitivity.csv) |
| IV | Remove each push axis with both signs and replays, or a mass across motions | [Training proposals](../generalization/separation/archive.json), [push runs](../generalization/separation/results/push.csv), [load runs](../generalization/separation/results/load.csv), [trial means](../generalization/separation/results/pooled.csv) |
| V | Keep the contact decision fixed and change the reference | [Trial means](../generalization/separation/results/pooled.csv), [reference terms](../generalization/separation/results/reference.csv), [paired effects](../generalization/separation/results/effects.csv) |

In Tables I and II, **Ours** uses `extended` (D) for motion and restriction and `selected` for force. The measured-state neural baseline is `deployment`. Each trajectory counts once in a mean. Restriction F1 pools frame counts. The four individual trials in II(b) also contribute to the averages. Table III reports inactive errors in mN. Sub-millinewton differences have no established practical significance here.

Table IV rows in order are `anchor`, `mechanical`, `starter`, `gate_only`, `vector_only`, `blind`, `adaptive` and `oracle`. The label gate uses a force norm above 1 N on pushes and a positive weight on payload trials. We exclude this oracle from rankings. Table V uses `seed_prior`, `seed_gravity`, `seed_empty_fit` and `seed_leverage`. Strong frames have measured force norm above 2 N. Rankings precede rounding. Repeated runs are scored separately before averaging.

## Data for the figures

| Figure | Source | How to read it |
|:---|:---|:---|
| 1, 3, 4 | [+Z push and replay](traces/push_z_plus.csv) | World-frame forces at sample t. Paired J2 deflections at t + 1. The arrows show sample 528 at a nominal time of 8.976 s. |
| 2 | [Out-and-back motion](traces/free_motion.csv) | The two J2 errors are simulated minus measured, in degrees at t + 1. |
| 5 | [Per-trial pairs](../force_study/results/trials.csv) | Test, active trials, `primary_N`, methods `released` and `selected`. |
| 6 | [Push errors by force interval](traces/push_components.csv) | Each point gives the difference in MAE between our estimator and NeuralActuator for one test push. The two panels have different horizontal scales. |
| 7 | [Two searches](traces/search_x.csv) | Initial expression and three revisions. Inner training scores with the X axis excluded. |
| 8a | [+X no-contact replay](traces/replay_x_plus.csv) | Vertical force, gravity term at the original gain, reweighted inversion and gate. |
| 8b | [500 g pickup](traces/pick_500g.csv) | Positive weight in N. For each run, multiplying the open estimate by its gate gives the reported estimate. |

To rebuild the traces, retain the outputs from [motion](../#reproduce), [force](../force_study/#reproduction) and [both omission studies](../reproduction/replay.sh). Set `replay` to the scratch directory printed by the replay script. The plotting script for Fig. 6 also requires Matplotlib (tested with 3.10.7). The following writes to a fresh directory.

```bash
dest=$(mktemp -d)
python heuristic_learning/reproduction/figure_data.py "$out" "$study/raw" "$replay/scores" "$dest/traces"
python heuristic_learning/reproduction/push_components.py "$study/raw" "$dest/traces/push_components.csv"
MPLBACKEND=Agg python heuristic_learning/reproduction/plot_components.py "$dest/traces/push_components.csv" "$dest/strength.pdf"
diff -r heuristic_learning/report/traces "$dest/traces"
```

The diff is exact. Numerical libraries and hardware may cause small deviations. Compare unrounded scores before interpreting a difference.

## Additional controls

The [position target check](../results/target.csv) compares the controller's fitted reference at sample t with the encoder at t + 1. It scores the same recordings, joints and timestamps as the integrated trajectory of model D. The unintegrated reference has lower arm MAE on 30 of 31 validation trials and 30 of 31 test trials. This post hoc check leaves the rollout in Tables I and II unchanged. From the NeuralActuator directory, use the [benchmark environment](../#reproduce) and run

```bash
python heuristic_learning/target_check.py --check
```

For the posture correction on the withheld 500 g test pick, compare `gate_only` with `adaptive_pose` in the [trial means](../generalization/separation/results/pooled.csv). Both use the revised detector and the initial conditional estimator. The correction reduces the bias of the carrying mean (`carry_N`) while increasing MAE during carrying (`strong_N`). The `adaptive` row uses a different conditional estimator.

Figure 6 splits the same pushes at a measured force magnitude of 2 N. The lower interval includes light contact. We retain zero predictions and average the frame errors within each trial, giving the six trials equal weight. The CSV includes both splits. The columns for parallel and transverse errors give the absolute residual along the measured direction and the norm of the residual orthogonal to it, respectively, on frames above 2 N. For each trial, weight each interval by its fraction of frames to recover the whole-trial MAE. On test, the two intervals contribute +0.142 N and −0.045 N to the mean difference in magnitude MAE (ours minus NeuralActuator).

The [calibration transfer results](../followup/motion.csv) compare a single fit on 80 free-motion recordings (`free_deg`) with a separate fit for each suite (`extended_deg`). The [tree seed check](../force_study/results/sensitivity.csv) reports seeds 718 through 727 on the same test trials. Average each seed over the six pushes or seven loaded trajectories before taking the range. These checks did not change the estimators in Tables I and II.

## Scope

The [paired deflections](../results/deflection.csv) and [current signs and permutations](../results/current_check.csv) are follow-up diagnostics. The [coverage controls](../generalization/COVERAGE.md) keep trial counts matched. The [identification](../generalization/identification/PLAN.md) and [contact](../generalization/separation/PLAN.md) studies reuse previously examined public splits. They freeze training decisions before scoring each study. The matched NeuralActuator refits with axes or masses withheld are pending. No result from an incomplete refit enters this report.

[SHA-256 manifest](files.sha256) covers the technical report, all score tables, the figure data, frozen programs, documentation and scripts in this folder and its parent study. From `NeuralActuator/heuristic_learning/`, run `sha256sum -c report/files.sha256` on a fresh checkout with LF line endings.
