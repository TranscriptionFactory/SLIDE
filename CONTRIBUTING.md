# Contributing to SLIDE

Hey! Thanks for wanting to help out. This doc covers how the project is set up, where the gaps are, and how to get going. It's informal — ask Aaron if anything's unclear.

---

## What is this?

This repository contains the R, Python and Rust implementations of SLIDE. Given a feature matrix X and a response y, SLIDE:

1. **LOVE decomposition** — finds latent factors (loading matrix A, factor scores Z)
2. **Knockoff selection** — picks which factors matter using FDR-controlled knockoff voting
3. **Interaction detection** — tests pairs of selected factors for multiplicative interactions
4. **Scoring** — reports AUC (binary y) or Pearson correlation (continuous y)

The Python package (`src/slide_py/`) implements the same pipeline in Python, with optional R backends via rpy2. The Rust code in `crates/` is the primary implementation.

---

## Repo layout

```
crates/                        # Rust workspace — the real implementation
├── slide-cli/                 #   CLI + TUI (run, view, submit)
├── slide-core/                #   Pipeline orchestrator, grid search
├── slide-love/                #   LOVE decomposition
├── slide-knockoff/            #   Knockoff generation + voting
├── slide-glmnet/              #   Lasso (coordinate descent, matching R glmnet)
├── slide-sdp/                 #   SDP solvers (Clarabel-backed)
├── slide-types/               #   Matrix/Vector types, linear algebra
├── slide-data-io/             #   CSV/TSV I/O
├── slide-cv/                  #   Final-model cross-validation
└── slide-score/               #   AUC / correlation scoring

src/slide_py/                  # Python package (`slide-py run`, OptimizeSLIDE)
├── plotting.py                #   Visualization (matplotlib, networkx)
├── slide.py                   #   SLIDE/OptimizeSLIDE classes
├── love.py                    #   LOVE via rpy2
├── knockoffs.py               #   Knockoffs class
└── ...

docs/                          # User docs
examples/                      # R examples and HIV cytokines dataset + Python notebook
tests/                         # Configs, fixtures, test scripts
```

---

## Building

### Rust

Use the preferred [Rust installation](README.md#rust-installation)
for the locked native libraries and compiler environment. Rust builds use the
isolated `rust` environment and rustup 1.99.1 (MSRV 1.88). See
[manual Rust source builds](docs/rust-source-alternatives.md) for system-package
and Pitt CRC wrapper alternatives. Check the README platform table before treating
any target as verified.

### Python

Use the preferred [Python installation](README.md#python-installation)
for native Python development. The default environment selects Python 3.11,
keeps CVXPY, and excludes R. Use `pixi install --locked -e dev` only for the
Linux x86-64 R-enabled development environment; R and `rpy2` are not native
Python build requirements.

For a uv/pip alternative, follow the
[manual Python source instructions](docs/python-source-alternatives.md) and
install development extras in the virtual environment:

```bash
uv pip install --python .venv/bin/python -e ".[dev]"
```

Select `knockoff_backend: python` when running without R. For R-backed execution,
install the `[r]` extra plus R and the required R packages; the Pixi development
environment includes `knockoff`, `glmnet`, `MASS`, `linprog`, and `lpSolve`.

---

### Rebuilding editable Python installations

The default Python installation is editable. After restoring or switching source
snapshots, force a native rebuild if needed with
`pixi reinstall --locked -e default slide-py`; an unchanged editable install can
reuse existing extension files.

## Candidate builds and installation

Run [Build candidates](.github/workflows/artifacts.yml) with `target=linux`
(the default) to build the Linux x86-64 candidate. It does not publish or
create a GitHub Release. A candidate must pass all of these jobs:

| Required artifact(s) | What the job tests |
| --- | --- |
| `slide-py-linux-x86_64-{cp39,cp310,cp311,cp312}` | Four repaired manylinux_2_28 wheels, each installed on its own CPython version outside the checkout. |
| `slide-py-sdist` | Source archive, native build inputs, isolated installation and solver tests. |
| `slide-rs-linux-x86_64-glibc235` | Ubuntu 22.04 CLI archive, native library closure, relocated run, export and terminal smoke. |
| `slide-rs-linux-x86_64-plot-review` | Rendered PNG and exported PDFs from the bundle test for a maintainer to inspect. |
| `slide-r-source` | R source tarball built from the same revision and checked with `R CMD check --no-manual`. Review warnings even when the check exits zero. |

Select `target=experimental` separately to exercise macOS and Windows. Windows
Python stops at its native compiler/runtime gate. These runs cannot substitute
for the Linux candidate. There is no Linux ARM or musl bundle. All Rust crates
are private (`publish = false`); distribute the tested CLI bundle, not a crate.

For a Python wheel, download the single artifact matching the OS, architecture,
and CPython version, extract the artifact, then install its `.whl` file. Require
binary wheels for dependencies with uv (Linux/macOS example; choose the Python
version matching your wheel):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --only-binary=:all: ./wheel-dir/*.whl
source .venv/bin/activate
slide-py --version
```

This checks dependency-wheel availability for the target separately from SLIDE
wheel availability: the command uses the exact downloaded SLIDE wheel, and uv
fails rather than building a dependency from source if no compatible wheel
exists. No PyPI wheel is promised by this candidate workflow.

For Rust, extract the whole downloaded archive and run its launcher, not the
naked executable:

```bash
tar -xzf slide-linux-x86_64.tar.gz
./slide-linux-x86_64/slide --version
```

Keep the whole Rust directory together. Archive users do not need rustup or
a compiler. The launcher sets the bundled font configuration.

### Local validation and limits

The Linux x86-64 Pixi quick starts used Python 3.11 and Rust 1.99.1.
Both wrote `summary_table.csv`; the Rust test also exercised dashboard
startup and reopening the completed checkpoint. Local Python artifact tests
install the actual sdist or wheel outside the checkout and run DSDP, Gaussian
and binomial glmnet, and the native pipeline. A local wheel built on RHEL 9
does **not** qualify as a manylinux_2_28 release wheel.

On this Linux host the Rust bundle also ran in a separate Ubuntu 22.04
userspace with no system BLAS or Cairo. The relocated launcher completed the
fixture, exported PDFs with embedded fonts and opened the dashboard in a PTY.
This tests the archive on glibc 2.35, not a hosted release or other platforms.

The R 4.4.0 package check on Linux reported four warnings and one note,
including unused call arguments, dependency references and Rd documentation
problems. The source tarball excludes repository examples, datasets and
vignettes that depend on checkout-specific paths. This is not a clean CRAN check.

Only a successful hosted Linux candidate run qualifies for promotion. Neither
local smoke tests nor the saved CD4 benchmark validate other interpreters,
platforms, or statistical equivalence. macOS and Windows remain experimental.

## Publishing Python releases

[Promotion](.github/workflows/publish.yml) takes `candidate_run_id` and
defaults to validation only. It requires the successful manual Linux build
from this repository on the **exact current `main` commit**. Every artifact
in the table above must be present, unexpired and from that run and SHA.
Only the four Python wheels and the sdist enter the PyPI upload; promotion
does not rebuild, publish R, or create a Rust release. If `main` moves, make
and review a new candidate.

Before release, choose an unused distribution version and keep `pyproject.toml`
and `src/slide_py/__init__.py` consistent. Do not publish the current `1.0.0`
as an alpha release without a versioning decision.

Before the first run, a repository administrator must configure GitHub:

1. Open `TranscriptionFactory/SLIDE` → Settings → Environments and verify the
   **`pypi`** environment has the intended reviewer and branch protections.
2. On PyPI, add or verify a pending publisher for project `slide-py`, owner
   `TranscriptionFactory`, repository `SLIDE`, workflow **`publish.yml`**,
   environment **`pypi`**. No API-token secret is needed.

The workflow names the `pypi` environment, but repository reviewer/branch
protections and the PyPI Trusted Publisher have not been verified. Confirm those
operator settings before enabling publication.

After approved integration and permission to dispatch, run the candidate on
`main`. Inspect its logs, the R check diagnostics and the actual Rust plot
previews. Validate its run ID with `publish=false`. Do not set `publish=true`
until the release owner approves the version, the qualified redistribution
review, runtime/terminal/visual review, and the operator settings above.
The two approval inputs default to false. Before uploading, the publish job
checks `main` again after the `pypi` environment gate.

See the [PyPA publishing guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
and [GitHub environment documentation](https://docs.github.com/en/actions/deployment/targeting-different-environments/managing-environments-for-deployment).

### Release checklist

- Resolve remaining statistical-selection differences before claiming backend
  equivalence; matching output formats does not establish matching selections.
- Choose one duplicate-feature-name policy. The bundled example contains repeated
  CSV headers: Python adds suffixes such as `.1`, while Rust preserves duplicates.
  Use unique feature names for unambiguous cross-backend exports meanwhile.
- Native platform builds and archive relocation await hosted CI. The Windows
  Python gate remains blocked on Flang and mixed C/Fortran runtime linking.
  macOS ad-hoc signatures are not notarization; Windows native console and
  desktop-minimum checks remain pending. No production-readiness claim follows
  from local builds or packaging alone.
- Qualified redistribution review remains open for GPLv2 glmnet and GPLv3-or-later
  DSDP against MIT metadata, Rust/native dependencies, fonts, and the OpenBLAS
  GCC/libgfortran/libquadmath and MinGW runtime notices. Bundled notices do not
  provide legal clearance.
- R package metadata/version and lockfile alignment, including optional `rpy2`,
  remain separate maintenance issues. Python rerun state restoration also needs
  repair and testing before that workflow is advertised.

```bash
gh workflow run artifacts.yml --ref main -f target=linux
gh workflow run publish.yml --ref main -f candidate_run_id=RUN_ID -f publish=false
# Publication only after the stated gates and explicit user approval:
gh workflow run publish.yml --ref main -f candidate_run_id=RUN_ID \
  -f publish=true -f redistribution_approved=true -f runtime_visual_approved=true
```

A scripted terminal smoke covers startup, rendering and quit. A maintainer
still needs to inspect the dashboard and the release plots.

## Running the pipeline

Create a YAML config:

```yaml
x_path: /path/to/features.csv
y_path: /path/to/response.csv

delta: [0.05, 0.1, 0.15]
lambda: [0.1, 0.5]

# Optional (these are defaults):
y_factor: true          # binary response → AUC scoring
do_interacts: true      # run interaction detection
pure_homo: true         # homogeneous LOVE path
spec: 0.1               # knockoff voting threshold
fdr: 0.1                # FDR target
thresh_fdr: 0.2         # covariance pre-filter threshold
SLIDE_iter: 500         # knockoff iterations per grid point
```

```bash
# Run:
slide run --config config.yaml --checkpoint results.json

# Watch in the TUI:
slide view --checkpoint results.json

# Or both at once (owned dashboard):
slide run --tui --config config.yaml --checkpoint results.json
```

Results are checkpointed after each (delta, lambda) evaluation. Restarting with the same checkpoint file skips completed evaluations.

---

## Running tests

With the locked Pixi environments:

```bash
pixi run --locked -e rust test
pixi run --locked -e rust check
pixi install --locked -e dev
pixi run --locked -e dev test
```

```bash
# Rust unit + integration tests:
cargo test --workspace

# With stdout visible:
cargo test --workspace -- --nocapture
```

```bash
# Python core suite (R-dependent tests skip when R/knockoff are missing):
pytest tests/tests -m "not slow"

# Slow end-to-end tests:
pytest tests/tests -m slow
```

The integration test in `slide-core` loads the HIV cytokines fixture from `tests/fixtures/` and checks that the Rust output is close to the R reference.

---

## The TUI

The terminal dashboard (`crates/slide-cli/src/tui.rs`) has five tabs:

| Tab | What it shows |
|-----|---------------|
| **Overview** | Grid search overview: progress, phase timeline, score/factor grids |
| **LOVE** | Five primary views: diagnostics, covariance, loadings, group and block correlation; advanced gamma and interaction rankings on keys 6/7 |
| **Factors** | Loading/response rankings, score distributions, signed feature text plots, and feature-correlation networks |
| **SLIDE** | Knockoff ranked frequency tables and response dots for marginal factor and interaction selection |
| **Performance** | Final-CV summary, fold scores, prediction bins, ROC/PR or residuals; exported OLS controls |

Navigation: `Tab`/`h`/`l` for tabs, `j`/`k` or arrows for the current list (factors on Factors, evaluations on Overview), `J`/`K` for evaluations globally, `Ctrl-d`/`Ctrl-u` for half a viewport, `PgDn`/`PgUp` as legacy factor aliases, `v` or `1-7` for sub-views, `q` to quit (confirmation before stopping an active owned worker). Press `?` for key help. Full details in `docs/tui-guide.md`.

Run `scripts/capture-tui-screenshots.sh` to regenerate the [visual/output gallery](docs/tui-guide.md#release-screenshots). It reuses the shared artifact fixture and exports controls before capture. Use a fresh fixture/output directory for each run.

---

## Where to contribute

### Visualizations that need work

The TUI has solid coverage, but the Python plotting layer (`src/slide_py/plotting.py`) is thin and some TUI views could be improved. Here's what exists and what's missing:

**TUI visualizations (Rust, in `tui.rs`):**

| Visualization | Status | Notes |
|---|---|---|
| Score/factor count/coverage grids | Done | |
| Phase timeline | Done | |
| Factor score histogram | Done | Sparkline, 20 bins |
| Factor Covariance (C matrix) | Done | Diverging color heatmap |
| Loading Matrix (A matrix) | Done | Ranked heatmap; top-window, pure-variable, and selected-factor row modes |
| Group Correlation | Done | Colored table |
| Block Correlation | Done | Blue-white-red half-block heatmap, capped at 300 vars |
| Gamma ranking | Done | Scrollable numeric top-30 table with stable feature IDs |
| Knockoff selection frequency | Done | Ranked numeric tables; separate fixed-axis response dots |
| Interaction network | Done | Selected LF products around the focus factor, up to 12 nodes; cyan edges do not encode correlation sign |
| Factor text/network | Done | Text colors encode response Spearman sign; network edges encode feature Pearson sign |
| Performance | Done | Fixed-axis fold dots, prediction bins, ROC/PR or residuals, and exported OLS controls |

**Python visualizations (`plotting.py`):**

| Visualization | Status | Notes |
|---|---|---|
| `plot_latent_factors()` | Exists | Text scatter of gene names by loading sign. Uses raw matplotlib — should use seaborn. Layout logic is fragile. |
| `plot_corr_network()` | Exists | Per-factor correlation network (networkx circular layout). No multi-factor summary view. |
| `plot_controlplot()` | Exists | KDE density of random vs real scores. |
| `plot_interactions()` | Exists | Interaction pair graph (networkx spring layout). |
| **Loading Matrix heatmap** | **Missing** | The TUI has this but Python doesn't. |
| **Factor Covariance heatmap** | **Missing** | Same — TUI-only. |
| **Gamma distribution plot** | **Missing** | Same. |
| **Knockoff frequency plot** | **Missing** | Same. |
| **Multi-factor summary** | **Missing** | Corr network only does one factor at a time. |

If you want to add Python visualizations, use **seaborn** for everything (project convention). Look at the TUI code for the data structures and what fields are available.

### Other gaps

- **`tests/fixtures/` regeneration** — the R fixture generation script (`.tmp/generate_slide_core_hiv_fixture.R`) needs an R environment. Making this portable or documenting the exact setup would help.

---

## Code conventions

- **Rust:** `#![forbid(unsafe_code)]` everywhere. Parallelism via rayon. Error handling with `thiserror`/`anyhow`.
- **Python:** use `logging` not `print`. Use seaborn not raw matplotlib. Vectorized ops over loops. Configurable paths, not hardcoded.
- **General:** keep it simple — no speculative abstractions, no features nobody asked for.

---

## Pipeline data flow (for context)

```
Config YAML → parse → (delta, lambda) grid
                         │
  For each grid point:   │
    X, y ──→ LOVE ──→ A (loadings), Z (factor scores)
                         │
              Z ──→ Knockoff voting ──→ selected marginal factors
                         │
              y, Z ──→ Interaction detection ──→ interaction pairs
                         │
              Z_selected ──→ Scoring (AUC or correlation)
                         │
              Results ──→ checkpoint.json (atomic write)
```

The best (delta, lambda) by score is selected at the end. Checkpoint files include SHA-256 hashes of the input data so resumed runs detect if data changed.

---

## Questions?

Ask Aaron, or check:
- `docs/tui-guide.md` — TUI user guide
- `examples/example.ipynb` — Jupyter notebook walkthrough
