# Python and Rust optimization results

Use the candidate directories and summary table to review a grid run. See
[Examples](../examples/) for inputs and saved outputs.

## Python optimizer parameters

Start with the [shared optimizer YAML](../README.md#shared-optimizer-yaml).
For a config you plan to use with R, Python, and Rust, write `SLIDE_iter`,
`sampleCV_iter`, and `sampleCV_K`. Python and Rust also accept the snake-case
names in the table. Use one spelling per setting. The defaults below are for
Python.

| Name | Type | Description | Default |
| --- | --- | --- | --- |
| `x_path` | str | Feature matrix CSV | required |
| `y_path` | str | Response CSV | required |
| `out_path` | str | Output directory | current working directory |
| `delta` | list | LOVE thresholds | `[0.05, 0.1]` |
| `lambda` | list | LOVE penalty values | `[0.1]` |
| `fdr` | float | Knockoff FDR target | 0.1 |
| `thresh_fdr` | float | FDR threshold for LOVE correlations | 0.2 |
| `spec` | float | Minimum selection frequency for a factor | 0.1 |
| `y_factor` | bool | Treat `y` as categorical | True |
| `niter` | int | Knockoff iterations (`SLIDE_iter` alias) | 1000 |
| `sample_cv_iterations` | int | Screening holdouts (`sampleCV_iter` alias) | 500 |
| `sample_cv_k` | int | Screening holdout denominator (`sampleCV_K` alias), forced to n when n ≤ 20 | 4 |
| `eval_type` | str | Screening metric (`auc` or `corr`) | `auc` for at most two response levels, otherwise `corr` |
| `auto_select` | bool | Choose the highest finite sampleCV metric in grid order | false |
| `SLIDE_top_feats` | int | Top features per factor to plot | 20 |
| `pure_homo` | bool | Pure variables have loading 1 | True |
| `do_interacts` | bool | Select interactions | True |
| `n_workers` | int | Selection workers | 1 |

## Result files and plots

Open `summary_table.csv` for one row per candidate. Use the matching
`<delta>_<lambda>_out/` directory for that candidate's files.

| File | Contents |
| --- | --- |
| `A.csv` | Labelled factor loadings |
| `z_matrix.csv` | Sample-level factor scores |
| `sig_LFs.txt`, `sig_interacts.txt` | Selected factors and interactions |
| `scores.txt`, `run_params.txt` | Scores and run settings |
| `feature_list_Zi.txt` | Tab-separated R-style names, absolute loadings, Spearman correlations, colors, and raw-feature AUC for binary responses |
| `plotSigGenes_marginals.pdf` | Selected marginal-factor feature names in red and blue |
| `plotSigGenes.pdf` | Features for marginal and interacting factors when interactions are enabled |
| `ControlPerformance.csv` | `group,value` rows for the real model and random controls |
| `ControlPerformancePlot.png` | In-sample control plot. Runs with interactions disabled use PDF. |

Both backends use zero-based factor labels (`Z0`, `Z1`) and product labels
(`Z0.Z1`). Check alignment from the loadings and factor scores before comparing
factors across runs. When no marginal factors pass selection, both backends
write empty selection files and omit the control plot. Python also exports
network plots and pickled state. Rust retains checkpoints.

## Control performance and screening

`Control_Performance` summarizes the in-sample OLS fit, including for binary
responses. The control plot includes 1,000 full-random fits, plus 1,000
partial-random fits when selected interactions exist.

SampleCV fits unweighted intercept OLS to fixed raw marginals and products on
repeated uniform holdouts. It pools held-out predictions and uses
fixed-orientation AUC for binary responses or Spearman correlation for
continuous responses. The summary columns are `sampleCV_Performance`,
`sampleCV_Provenance`, `sampleCV_Status`, and `f_size`. Unavailable metrics
stay missing.

- `sampleCV_predictions.csv` contains pooled predictions and sample IDs.
- `sampleCV_model.json` contains the last holdout model, including its training
  IDs, ordered terms, and aliased coefficients. Terms use the same zero-based
  factor and product labels as the export.

## Candidate choice and final cross-validation

Both optimizers report candidates in grid order. Set `auto_select: true` to
choose the highest finite `sampleCV_Performance`, with ties resolved in favor
of the first candidate. If every score is missing, make a manual choice.
Python writes `selected_candidate.json` with a `status` of `manual`,
`selected`, or `no_scorable_candidate`. The nested `candidate` includes the
parameters, score, provenance and directory when Python selects a candidate.
Rust writes this file only when `auto_select` is enabled. It uses top-level
`status`, `delta`, `lambda`, `sampleCV_Performance`, and `provenance`. Rust
requires a new export directory.

Run [final SLIDEcv](native-cv.md) on a single saved candidate. Final CV repeats
selection within each fold and records observed and training-response-permuted
scores separately. The [Python CV guide](native-cv.md#native-python-api)
describes compatibility with historical exports.

Start a new optimization with a fresh checkpoint if your legacy Rust
checkpoint has completed candidates without sampleCV results. For old final-CV results and dashboard
compatibility, see [existing callers](native-cv.md#outputs-and-existing-callers).
