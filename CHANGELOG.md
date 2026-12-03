# Changelog

## Unreleased

- Test Linux x86-64 candidates as installed artifacts: Python distributions,
  the Rust CLI archive, and the R source tarball. No production release or
  crates.io publication is recorded here.
- Keep checkout-only datasets and vignettes out of the R tarball. Remove
  private debug outputs and load the sequential foreach operator when needed.
- Write compact Rust checkpoints, create first-run dashboard log directories,
  and show the result path when the worker succeeds.
- Use fresh knockoff draws for Rust/Python full-fit marginal size-cap retries.
  Reserve separate marginal and interaction retry seed ranges; first-pass
  seeds stay unchanged, while seeded outputs after a size-cap retry can change.
- Add R-compatible sampleCV screening to Python and Rust: fixed raw selected
  terms, repeated holdout OLS, pooled metrics, explicit missing states, and
  last-holdout model/prediction exports with sample IDs.
- Report candidates in grid order with manual choice by default. Opt-in
  `auto_select` uses finite sampleCV scores and first-grid ties; legacy Rust
  checkpoints without screening results require a fresh run.
- Default `slide fit` to unweighted OLS without weights. Keep the strict
  weighted-binomial upsilon predictor behind `--predictor weighted-binomial`;
  preserve separate full-data and holdout model provenance.
- Align downstream optimizer defaults (`spec=0.1`, 1000 knockoff iterations),
  screening aliases and full-fit marginal block sizing. LOVE is unchanged.

- Breaking Rust CLI change: replace `slide monitor` with `slide run --tui`
  and `slide tui` with `slide view`; the old names are rejected, not aliases.
  Owned dashboards show worker exit status and ask before stopping an active
  worker. `view` only observes files; `run` remains headless by default.

- Renamed the Python distribution `loveslide` to `slide-py` and the import
  package `loveslide` to `slide_py`. The CLI is now `slide-py`. There is no
  compatibility alias; update `import loveslide` and any `loveslide ...`
  invocations.
- Build both DSDP and glmnet from source when producing Python artifacts;
  native build failures now stop installation instead of omitting a solver.
- Add independent Rust PNG/PDF rendering and labelled result export via
  `out_path`. Align both backends' feature rankings and control plots with R's
  in-sample OLS diagnostics; these are not cross-validation scores. Rename the
  summary column to `Control_Performance` and retain full random-control samples.
- Show initial checkpoint loading errors in the TUI and test narrow layouts.

## Development snapshot (2026-10-13)

The following notes describe the 1.0.0 source snapshot with the former
`loveslide` package and CLI names.

### Rust (`slide`)
- `slide --version`; `-v/--verbose` shows per-stage timing (library output now goes through `log`).
- `slide monitor` forwards `--threads` and exits non-zero when the pipeline fails or the TUI is closed before it finishes.
- Config files reject unknown keys and invalid `knockoff_backend` values before loading data.
- `SLIDE_KNOCKOFF_*` environment overrides print a warning and are recorded as `config.env_overrides` in the checkpoint.
- `paired_xtilde` moved from an installed binary to an example; all crates are `publish = false`.
- The Gaussian lasso preserves active-set entry order to reproduce R's near-duplicate knockoff ties (W = 0). Knockoff tolerance is now 1e-7 and max_iter 1e5 for both Gaussian and binomial fits; the binomial active-set algorithm is unchanged. See `archive/2026-10-17_production-cleanup/benchmark_results/2026-10-13_glmnet-tie-diagnosis`.
- `cargo test --workspace` passes on a clean clone (parity fixtures are now tracked; tests that need external CSVs are `#[ignore]`d); `cargo clippy --all-targets` is warning-free.

### Python (`loveslide`)
- New `loveslide run --config <yaml>` command.
- Knockoffs require the DSDP extension; pass `sdp_solver='cvxpy'` to opt into cvxpy. DSDP failures raise instead of returning an all-zero solution.
- `init_data` accepts numpy `x`/`y` with `y_factor=True`.
- Removed unused dependencies (`statsmodels`, `pqdm`), the unused `love_r` R package and duplicate DSDP wrappers.
- Core test suite passes; tests written against removed APIs were archived; R-dependent tests are marked `requires_r` and skip when R is unavailable.

### Repository
- Added LICENSE (MIT), CHANGELOG and GitHub Actions CI.
- Benchmark outputs, run scripts and build artifacts are no longer tracked; design and research notes moved to `docs/dev-notes/`.
- README rewritten to cover both implementations.

### Known issues
- `knockoff_filter_voting` (Python): if every knockoff iteration raises, each failure becomes a warning and the selection is silently empty.
