# SLIDE

SLIDE (Significant Latent Factor Interaction Discovery and Exploration) identifies
latent factors and their interactions that predict an outcome in high-dimensional
data. It combines LOVE overlapping clustering with knockoff-based selection.

This repository provides R, Python, and Rust implementations. The original R
package comes from [jishnu-lab/SLIDE](https://github.com/jishnu-lab/SLIDE).
You can install each implementation independently.

**Contents:** [Installation](#installation) · [Quick start](#quick-start) ·
[Outputs](#result-files-and-plots) · [Documentation](#documentation) ·
[Benchmarks](#benchmarks) · [Contributing](#development) · [License and citation](#license-and-citation)

| Implementation | Features | Entry point |
| --- | --- | --- |
| R | Original R package | `library(SLIDE)` |
| Rust | Native pipeline, terminal dashboard, and SLURM helpers | `slide run`, `slide run --tui`, `slide view`, `slide submit` |
| Python | Library and CLI with plotting and optional R backends | `slide-py run`, `slide_py.OptimizeSLIDE` |

## Installation

Use Pixi for Python and Rust source installations. Precompiled distributions
are not yet available as verified releases.

Choose an implementation: [R](#r-installation) · [Python](#python-installation) ·
[Rust](#rust-installation). You do not need to install all three.

### Source checkout and platform coverage

The working target is **Linux x86-64**. Install Git and [Pixi](https://pixi.sh/latest/).
Rust users also need [rustup](https://rustup.rs/). Clone the source and run the
commands below from the repository root. The quick starts use two small CSVs
in `examples/`; they do not need the large Git LFS datasets.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/TranscriptionFactory/SLIDE.git
cd SLIDE
```

### R installation

Requires R ≥ 4.2. To install the default branch from GitHub:

```r
install.packages("remotes") # if not already installed
remotes::install_github("TranscriptionFactory/SLIDE")
library(SLIDE)
```

To install the revision in your checkout, use `remotes::install_local(".")`
instead. R SLIDE does not need Python or Rust. The [vignettes](vignettes/)
and [examples](examples/) live in the repository, not in the R tarball.

### Python installation

Complete the [shared source setup](#source-checkout-and-platform-coverage).
Pixi supplies Python 3.11; Rust and R are not required for the native Python backend.

```bash
pixi install --locked -e default
pixi run --locked -e default check
```

Run Python commands through the same environment:

```bash
pixi run --locked -e default slide-py --version
```

Select `knockoff_backend: python` to run without R. For optional R integration,
see [Python development setup](CONTRIBUTING.md#python).

Alternative: [Python uv/pip and system packages](docs/python-source-alternatives.md).

### Rust installation

Complete the [shared source setup](#source-checkout-and-platform-coverage),
then install [rustup](https://rustup.rs/). Python and R installations are not
required. On Linux x86-64:

```bash
rustup toolchain install 1.99.1 --profile minimal
pixi install --locked -e rust
pixi run --locked -e rust build
```

Run the executable through Pixi so it can find its native libraries:

```bash
pixi run --locked -e rust ./target/release/slide --version
```

Keep the Pixi environment with the build. Copying the bare executable does not
copy its libraries. See [system-package and cluster alternatives](docs/rust-source-alternatives.md).

### Platform status

| Platform | Status |
| --- | --- |
| Linux x86-64 | Local Python 3.11 and Rust 1.99.1 source installs completed the quick starts. Hosted release validation is separate. |
| macOS 15+, Intel or Apple Silicon | Experimental. The Pixi recipes require Xcode Command Line Tools. |
| Native Windows x86-64 | Experimental. The recipes require MSVC Build Tools and the Windows SDK. No verified Windows Python wheel. |

See [candidate artifacts and their checks](CONTRIBUTING.md#candidate-builds-and-installation)
before installing a binary. A working source build is not a portability test.

## Quick start

### Rust usage

From the repository root, save this example config as `rust-quick.yaml`:

```yaml
x_path: examples/HIV+cytokines_X.csv
y_path: examples/HIV+cytokines_y.csv
out_path: out/rust-quick
delta: [0.1]
lambda: [0.1]
y_factor: true
pure_homo: true
spec: 0.1
fdr: 0.1
thresh_fdr: 0.2
SLIDE_iter: 10
do_interacts: true
knockoff_backend: rust
```

The ten iterations are for a quick demonstration, not a scientific analysis.
From the repository root, start the pipeline with the live dashboard:

```bash
pixi run --locked -e rust ./target/release/slide run --tui --config rust-quick.yaml --checkpoint out/checkpoint.json
```

For a headless batch job, omit `--tui`. Run one mode, not both: the export
directory must be new. After the run finishes, reopen its dashboard without
recomputing:

```bash
pixi run --locked -e rust ./target/release/slide view --config rust-quick.yaml --checkpoint out/checkpoint.json --no-follow
```

Wait for worker success. **Open `out/rust-quick/summary_table.csv` first**;
the `0.1_0.1_out/` subdirectory holds the selected factors and plots.
Use `out/checkpoint.json` for resume or dashboard viewing, not as a result table.
For a new run, choose a new checkpoint and output directory. Rust resolves input
paths against the working directory and refuses to overwrite an export.

See the [dashboard guide](docs/tui-guide.md) for controls, screenshots and
SLURM, [`slide fit`](docs/native-full-fit.md) for a full-data fit, and
[`slide cv`](docs/native-cv.md) for repeated CV on saved factors.

### Python usage

Save this as `python-quick.yaml` in the repository root:

```yaml
x_path: examples/HIV+cytokines_X.csv
y_path: examples/HIV+cytokines_y.csv
out_path: out/python-quick
delta: [0.1]
lambda: [0.1]
y_factor: true
pure_homo: true
spec: 0.1
fdr: 0.1
thresh_fdr: 0.2
niter: 10
knockoff_backend: python
do_interacts: true
n_workers: 1
```

```bash
pixi run --locked -e default slide-py run --config python-quick.yaml
```

**Open `out/python-quick/summary_table.csv` first.** For the loadings and
factor scores, open `A.csv` and `z_matrix.csv` in `out/python-quick/0.1_0.1_out/`.
Ten iterations suffice for a demonstration, not a scientific analysis.

Python resolves relative paths against the YAML file’s directory. Use
`--x-path`, `--y-path` and `--out-path` to override them.

### Parameters

Python quick-start parameters:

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
| `sample_cv_k` | int | Screening holdout denominator (`sampleCV_K` alias); K=n when n ≤ 20 | 4 |
| `eval_type` | str | Screening metric: `auc` or `corr`; infer from response if omitted | inferred |
| `auto_select` | bool | Choose highest finite sampleCV metric; first-grid tie break | false |
| `SLIDE_top_feats` | int | Top features per factor to plot | 20 |
| `pure_homo` | bool | Pure variables have loading 1 | True |

## Result files and plots

Python and Rust export per-cell `<delta>_<lambda>_out/` directories with labelled
`A.csv`, `z_matrix.csv`, `sig_LFs.txt`, `sig_interacts.txt`, `scores.txt`, and
`run_params.txt`. Factor labels use zero-based `Z0`, `Z1`, etc.; interaction
labels use `Z0.Z1`. A label match alone does not establish factor alignment.

For selected factors, both produce:

- `feature_list_Zi.txt`: tab-separated R-style feature names, absolute loadings,
  Spearman correlations, colors, and raw-feature AUC for binary responses.
- `plotSigGenes_marginals.pdf`: marginal-factor feature names in red/blue.
  With interactions enabled, `plotSigGenes.pdf` includes interaction partners
  and emphasizes marginal factors.
- `ControlPerformance.csv`: `group,value` rows for the real model and random
  controls. `ControlPerformancePlot.png` renders these when interactions are
  enabled; disabling interactions uses PDF, following R's format choice.

The control plot follows R's in-sample OLS calculation, including binary
responses, with 1,000 full-random fits and 1,000 partial-random fits when selected
interactions exist. It is **not held-out predictive performance**. The shared
`summary_table.csv` names this value `Control_Performance`; final CV is separate.

Both optimizers report candidates in grid order without choosing or ranking a
winner by default, matching R. Set `auto_select: true` to choose the highest
finite `sampleCV_Performance` (first-grid tie break). Python writes the manual
or automatic state in `selected_candidate.json`; Rust writes this file only for
opt-in auto-selection and refuses to overwrite prior result directories.
An unscorable grid has no automatic winner.
Single-candidate runs remain directly usable. Multi-candidate final CV requires
opt-in selection or a manual choice of saved factors.

SampleCV screens the fixed raw selected marginals and products with unweighted
intercept OLS on repeated uniform holdouts. It pools held-out AUC (fixed
orientation) or Spearman correlation, without rerunning selection. Summary
columns add `sampleCV_Performance`, `sampleCV_Provenance`, `sampleCV_Status` and
`f_size`; missing metrics stay missing. Per candidate, `sampleCV_predictions.csv`
retains pooled predictions and sample IDs. `sampleCV_model.json` retains the LAST
holdout model and its training IDs, ordered terms and aliased coefficients,
not a full-data predictor. Model terms match the native zero-based
`z_matrix.csv` headers (`Z0`, `Z1`, and products such as `Z0.Z1`). SampleCV is
screening, not rigorous SLIDEcv.

Python's [`SLIDEcv` API](docs/native-cv.md#native-python-api) performs method-4
reselection on saved factors within each fold, with Gaussian submodel/final
predictors for both continuous and binary responses. It retains observed and
training-y-permuted predictions and scores separately. Its results are not
interchangeable with historical Python CV or with sampleCV screening scores.

Legacy Rust checkpoints without screening results cannot resume optimization;
use a fresh checkpoint. Their control scores are not sampleCV metrics.
If no marginal factors pass selection, both backends write empty selection
files and omit the control plot.

Python also exports network plots and pickled state; Rust retains checkpoints.

## Documentation

- [R vignettes](vignettes/) and [examples](examples/)
- [Terminal dashboard and SLURM guide](docs/tui-guide.md)
- [Saved Python and Rust outputs](examples/README.md#saved-backend-examples)
- [Development and release guide](CONTRIBUTING.md)

## Benchmarks

The [CD4 benchmark](benchmarks/results/2026-11-09_cd4-qr-controls/README.md)
compares R, Python and Rust on one dataset. All 120 fits completed: ten seeds
for each of four delta/lambda settings per backend. Each fit used 1,000
knockoff draws, four workers, one BLAS thread per worker and 500 sampleCV
holdouts (K=4). All fits returned a sampleCV score. The benchmark excludes final CV.

Median wall time ranged from 8–16 s for Rust, 26–46 s for Python and 70–104 s
for R across those four settings. All three backends selected the same marginal
factors in all ten repeats of each setting. Interactions differed: at
delta=0.1 and lambda=1.0, Rust selected one additional pair in every repeat
(R–Rust interaction Jaccard 0.750).

See the [timing table](benchmarks/results/2026-11-09_cd4-qr-controls/README.md#runtime-and-memory)
and [selection counts and heatmaps](benchmarks/results/2026-11-09_cd4-qr-controls/README.md#selected-factors).
[Historical SSc results](benchmarks/README.md#interpretation-and-limits) remain
a small-sample diagnostic, not evidence of general backend equivalence.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the test commands and release gates,
[CHANGELOG.md](CHANGELOG.md) for changes, or [GitHub Issues](https://github.com/TranscriptionFactory/SLIDE/issues) to report a bug.

## License and citation

Project code uses the MIT license; see [LICENSE](LICENSE). Bundled components
have separate terms, including the [DSDP wrapper](src/slide_py/dsdp_solver/LICENSE)
and [glmnet wrapper](src/slide_py/knockoff/_vendor/glmnet/LICENSE).
The combined Python distribution is not MIT-only.

If you use SLIDE, cite:

Rahimikollu, J., Xiao, H., Rosengart, A. et al. **SLIDE: Significant Latent Factor
Interaction Discovery and Exploration across biological domains.**
*Nature Methods* **21**, 835–845 (2024).
[doi:10.1038/s41592-024-02175-z](https://doi.org/10.1038/s41592-024-02175-z).
