# SLIDE

SLIDE (Significant Latent Factor Interaction Discovery and Exploration) identifies
latent factors and their interactions that predict an outcome in high-dimensional
data. It combines LOVE overlapping clustering with knockoff-based selection.

This repository provides R, Python, and Rust implementations. The original R
package comes from [jishnu-lab/SLIDE](https://github.com/jishnu-lab/SLIDE).
Install the implementation you want. All three use the same flat YAML format
for the optimizer’s inputs and analysis settings. The [quick start](#quick-start)
shows one config and how to run it with R, Python, or Rust.

| Implementation | Use it for |
| --- | --- |
| [R](#r-installation) | The original package and [vignettes](vignettes/) |
| [Python](#python-installation) | A Python library and CLI, with plots and optional R integration |
| [Rust](#rust-installation) | A native CLI with a terminal dashboard and SLURM support |

[Quick start](#quick-start) · [Results](#result-files-and-plots) ·
[Benchmarks](#benchmarks) · [Contributing](#development)

## Installation
<!-- 
### Registry installation
%%%
If a registry has no release yet, use the source instructions below.
To install the Python package from PyPI, run

```bash
python -m pip install slide-py
slide-py --version
```

For Rust, install the [native build dependencies](https://github.com/TranscriptionFactory/SLIDE/blob/main/docs/rust-source-alternatives.md)
first. Then install the `slide` executable from crates.io.

```bash
cargo install --locked slide-rs
slide --version
```
-->

### Source checkout and platform coverage

The source quick starts target **Linux x86-64**. Install Git and, for Python or
Rust, [Pixi](https://pixi.sh/latest/). Run the commands from the repository
root. The quick starts use the small CSVs in `examples/`.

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

Use `remotes::install_local(".")` to install your checkout. The repository
contains the [vignettes](vignettes/) and [examples](examples/).

### Python installation

Complete the [shared source setup](#source-checkout-and-platform-coverage).
Pixi supplies Python 3.11; Rust and R are not required for the native Python backend.

```bash
pixi install --locked -e default
pixi run --locked -e default check
```

Select `knockoff_backend: python` to run without R. For optional R integration,
see [Python development setup](CONTRIBUTING.md#python).

For uv or pip, see the [Python source alternatives](docs/python-source-alternatives.md).

### Rust installation

Complete the [shared source setup](#source-checkout-and-platform-coverage),
then install [rustup](https://rustup.rs/). Python and R installations are not
required. On Linux x86-64:

```bash
rustup toolchain install 1.99.1 --profile minimal
pixi install --locked -e rust
pixi run --locked -e rust build
```

Run the executable through Pixi to load its native libraries. See the [Rust
source alternatives](docs/rust-source-alternatives.md) for system packages and
cluster setup.

### Platform and release status

The Python 3.11 and Rust 1.99.1 source quick starts ran on Linux x86-64.
macOS 15+ (Intel and Apple Silicon) and native Windows x86-64 are experimental.
The Pixi recipes require Xcode Command Line Tools on macOS and MSVC Build Tools
plus the Windows SDK on Windows. Precompiled Python and Rust builds are
candidate artifacts pending hosted Linux validation. See
[candidate builds and installation](docs/releasing.md#candidate-builds-and-installation).

## Quick start

### Shared optimizer YAML

Save this as `quick.yaml` in the repository root and run the commands below
from that directory. R and Rust resolve relative paths from the working
directory; the Python CLI resolves paths in the YAML from the file’s directory.

```yaml
x_path: examples/HIV+cytokines_X.csv
y_path: examples/HIV+cytokines_y.csv
out_path: out/quick
delta: [0.1]
lambda: [0.1]
y_factor: true
eval_type: auc
pure_homo: true  # Python and Rust setting
spec: 0.1
fdr: 0.1
thresh_fdr: 0.2
SLIDE_iter: 10
sampleCV_iter: 10
do_interacts: true
# knockoff_backend: python  # Uncomment for the native Python run only.
```

This fits one parameter pair to a binary outcome. Ten knockoff draws and ten
screening holdouts are enough to check the workflow, not to assess stability.
For a continuous outcome, see [the R example](examples/example_continuous.yaml).

Choose **one** runner below, then open `out/quick/summary_table.csv`. To compare
implementations, use a fresh `out_path` for each run. The runner determines
which implementation you use. In Python and Rust, `knockoff_backend` selects
only the knockoff engine.

### R usage

Read the shared YAML into an R list. On SLURM, request at least ten CPUs for
the optimizer's fixed ten R workers.

```r
Sys.setenv(OPENBLAS_NUM_THREADS = 1, OMP_NUM_THREADS = 1, MKL_NUM_THREADS = 1)
library(SLIDE)
config <- yaml::read_yaml("quick.yaml")
checkDataParams(config)
optimizeSLIDE(config)
```

The [R walkthrough](vignettes/SLIDE.pdf) shows how to compare parameter
settings and cross-validate a saved fit.

### Python usage

Uncomment `knockoff_backend: python` in `quick.yaml` to run without R:

```bash
pixi run --locked -e default slide-py run --config quick.yaml
```

Use `--x-path`, `--y-path`, or `--out-path` to override a path on the command
line. These overrides are relative to the working directory.

### Rust usage

Leave `knockoff_backend` commented out to use native Rust knockoffs.
Start the pipeline with the live dashboard:

```bash
pixi run --locked -e rust ./target/release/slide run --tui --config quick.yaml --checkpoint out/checkpoint.json
```

Omit `--tui` for a headless run. To reopen the dashboard:

```bash
pixi run --locked -e rust ./target/release/slide view --config quick.yaml --checkpoint out/checkpoint.json --no-follow
```

Keep the checkpoint for viewing or resuming. For a new run, pick a new
checkpoint and output directory. See the [dashboard guide](docs/tui-guide.md)
for controls and SLURM.

## Result files and plots

Start with `summary_table.csv`. The Python and Rust runs also export loadings,
factor scores, selections and plots in per-candidate directories such as
`0.1_0.1_out/`. See the [output and configuration reference](docs/results.md)
for the column and file schemas.

| Measure | How to read it |
| --- | --- |
| `Control_Performance` | Score of the selected model on its training data. The control plot compares this score with fits using randomly chosen terms. |
| `sampleCV_Performance` | Repeated holdout screening of a fixed set of selected factors and products |
| Final SLIDEcv | Repeated cross-validation with selection inside each fold, conditional on the saved factors |

For final CV, supply a chosen candidate's saved factors. Python and Rust
report candidates in grid order. Choose a candidate yourself or set
`auto_select: true` to choose the highest finite sampleCV score. See
[Rust `slide cv` and Python `SLIDEcv`](docs/native-cv.md) for details.

## Documentation

- [Example data and saved outputs](examples/)
- [R vignettes](vignettes/)
- [Rust terminal dashboard and SLURM](docs/tui-guide.md)
- [Rust fixed full-data fit](docs/native-full-fit.md)
- [Rust and Python saved-factor CV](docs/native-cv.md)

## Benchmarks

On the [CD4 dataset](benchmarks/results/2026-11-09_cd4-qr-controls/README.md),
median wall time across four parameter settings ranged from 8–16 s in Rust,
26–46 s in Python and 70–104 s in R. All three backends selected the same
marginal factors across ten seeds per setting. At one setting (`delta=0.1`,
`lambda=1.0`), Rust selected one additional interaction in all ten repeats.
Each fit used 1,000 knockoff draws, four workers, one BLAS thread per worker and
500 screening holdouts. The timings include screening and exclude final CV.
See the [benchmark guide](benchmarks/README.md) for the measurement details.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and tests,
[CHANGELOG.md](CHANGELOG.md) for changes, and [GitHub Issues](https://github.com/TranscriptionFactory/SLIDE/issues) to report a bug.

## License and citation

Project code uses the [MIT license](LICENSE). The Python distribution also
includes code under the [DSDP wrapper license](src/slide_py/dsdp_solver/LICENSE)
and [glmnet wrapper license](src/slide_py/knockoff/_vendor/glmnet/LICENSE).

If you use SLIDE, cite:

Rahimikollu, J., Xiao, H., Rosengart, A. et al. **SLIDE: Significant Latent Factor
Interaction Discovery and Exploration across biological domains.**
*Nature Methods* **21**, 835–845 (2024).
[doi:10.1038/s41592-024-02175-z](https://doi.org/10.1038/s41592-024-02175-z).
