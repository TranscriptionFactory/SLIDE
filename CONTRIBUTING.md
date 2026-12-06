# Contributing to SLIDE

## Repository layout

- `R/`, `man/`, and `vignettes/` contain the R package, help pages, and
  checkout-only vignettes.
- `crates/` contains the Rust workspace and CLI.
- `src/slide_py/` contains the Python package.
- Python tests live in `tests/tests/` and Rust integration tests in
  `crates/*/tests/`. Shared reference data lives in `tests/fixtures/`.
- `docs/` contains user and developer guides.

## R

Install the checkout with `remotes::install_local(".")`. The vignettes and
examples live in the checkout and are not included in the release source
tarball. With dependencies installed, run these commands in a clean checkout. The
[R check workflow](.github/workflows/r-check.yml) builds from a snapshot of
tracked files.

```bash
R CMD build .
R CMD check --no-manual SLIDE_*.tar.gz
```

Review all warnings and notes, even when the check exits successfully.

## Python

Use the [Python installation](README.md#python-installation) for
native Python development. The default Pixi environment uses Python 3.11,
includes CVXPY, and excludes R. The Linux x86-64 `dev` environment includes R
and `rpy2` for tests that need the R backend:

```bash
pixi install --locked -e default
pixi install --locked -e dev
```

Pixi installs Python in editable mode. After switching or restoring source
snapshots, rebuild native extensions with
`pixi reinstall --locked -e default slide-py` when installed extension files
may be stale.

For a uv/pip source-build alternative and its compiler requirements, see
[`docs/python-source-alternatives.md`](docs/python-source-alternatives.md).
Select `knockoff_backend: python` to run without R. The `[r]` extra installs
the Python bridge; it does not install R or R packages.

## Rust

Use the [Rust installation](README.md#rust-installation). Rustup supplies Rust 1.99.1. The
`rust` Pixi environment supplies native libraries and build tools.
See [`docs/rust-source-alternatives.md`](docs/rust-source-alternatives.md) for
manual source-build options and [`docs/releasing.md`](docs/releasing.md) for
candidate platform status.

## Tests

Run the relevant suite from the repository root:

```bash
pixi run --locked -e rust test
pixi run --locked -e rust check
pixi run --locked -e dev test
```

The Pixi `dev` environment is Linux x86-64 only. You can also run Python tests
directly in an installed development environment:

```bash
pytest tests/tests -m "not slow"
pytest tests/tests -m slow
```

## Code conventions

- Rust crates generally forbid unsafe code. `slide-dsdp` contains a narrow,
  documented unsafe FFI call; follow the boundary and safety invariants there.
  Use Rayon for parallel work and `thiserror` or `anyhow` for errors, following
  the surrounding crate.
- Python uses `logging` for diagnostics and vectorized operations for arrays.
- Keep changes focused and follow the patterns in the code you touch.

## Candidate builds and installation

To build a candidate or publish a reviewed version, follow the
[release guide](docs/releasing.md).
