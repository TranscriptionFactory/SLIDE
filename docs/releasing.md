# Release candidates and publication

## Candidate builds and installation

Run [Build candidates](../.github/workflows/artifacts.yml) with `target=linux`
for the Linux x86-64 candidate. One successful run must contain all artifacts:

| Artifact | Validation |
| --- | --- |
| `slide-py-linux-x86_64-cp39`, `slide-py-linux-x86_64-cp310`, `slide-py-linux-x86_64-cp311`, `slide-py-linux-x86_64-cp312` | Repaired manylinux_2_28 wheels, each installed and tested on its own CPython version outside the checkout. |
| `slide-py-sdist` | Source inputs checked; actual archive installed with isolated PEP 517 build requirements and tested outside the checkout. |
| `slide-r-source` | Tarball built from the same revision and checked with `R CMD check --no-manual`; inspect warnings and notes. |
| `slide-rs-crate` | Standalone Cargo source archive. The Linux job installs this archive and uses its executable for the bundle tests. |
| `slide-rs-linux-x86_64-glibc235` | Ubuntu 22.04 CLI archive, native library closure, relocated run, exports, and terminal smoke. |
| `slide-rs-linux-x86_64-plot-review` | Bundle-test PNG and exported PDFs for manual inspection. |

Run `target=experimental` separately to exercise macOS and Windows.
Windows Python stops at the native compiler/runtime gate. Linux ARM and musl
bundles are unavailable. The Cargo workspace members stay private. The
`slide-rs` registry package includes their code and the native DSDP sources.

To install a downloaded Python wheel, select the artifact for the target OS,
architecture, and CPython version, then extract its wheel and require binary
dependency wheels with uv:

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --only-binary=:all: ./wheel-dir/*.whl
source .venv/bin/activate
slide-py --version
```

`--only-binary=:all:` makes uv stop if a dependency lacks a compatible wheel.

For Rust, extract the full archive and run its launcher:

```bash
tar -xzf slide-linux-x86_64.tar.gz
./slide-linux-x86_64/slide --version
```

Keep the Rust bundle directory intact. Its launcher selects the bundled font
configuration. Archive users need no rustup or compiler.

## Local validation and limits

Local checks recorded on 2026-12-03:

| Check | Result and limit |
| --- | --- |
| Linux x86-64 Pixi quick starts, Python 3.11 and Rust 1.99.1 | Both wrote `summary_table.csv`; Rust also started the dashboard and reopened a completed checkpoint. |
| Python source artifacts | The actual sdist or wheel installed outside the checkout; DSDP, Gaussian and binomial glmnet, and native pipeline checks ran. A local RHEL 9 wheel does not satisfy manylinux_2_28. |
| Rust bundle | Relocated run passed in Ubuntu 22.04 without system BLAS or Cairo; it exported PDFs with embedded fonts and opened the dashboard in a PTY. This local check covers glibc 2.35. |
| R 4.4.0 source package | `R CMD check --no-manual` reported four warnings and one note, including unused call arguments, dependency references, and Rd documentation problems. The tarball omits checkout-only examples, datasets, and vignettes; the check is not clean. |

Hosted candidate validation and the publishing account settings require a
separate check before release.

## Python publication gates

### Prepare the release

1. Choose an unused version for `slide-py` and set it in both `pyproject.toml`
   and `src/slide_py/__init__.py` before building the candidate. Both currently
   specify `1.0.0`. Choose a prerelease version if publishing an alpha.
2. In the repository that will publish, verify reviewer and branch protections
   for the GitHub environment `pypi`. Check that the PyPI Trusted Publisher for
   `slide-py` names that owner and repository, workflow `publish.yml`, and
   environment `pypi`. Trusted Publishing uses GitHub's identity token.
3. Obtain a qualified redistribution review covering bundled glmnet (GPLv2),
   DSDP (GPLv3-or-later), the project's MIT metadata, Rust dependencies, fonts,
   and the OpenBLAS, GCC, libgfortran, libquadmath, and MinGW runtime notices.

### Build and validate on main

Dispatch the Linux build from the publishing repository. After it succeeds,
replace `RUN_ID` with its Actions run ID.

```bash
gh workflow run artifacts.yml --ref main -f target=linux
gh workflow run publish.yml --ref main -f candidate_run_id=RUN_ID -f publish=false
```

[Promotion](../.github/workflows/publish.yml) verifies that the candidate came
from a successful manual `artifacts.yml` run on this repository's current
`main` commit. It requires the Python distributions, R source, Rust binary
bundle and plot review files from that run and SHA. It checks wheel interpreter, ABI and
manylinux tags, the sdist metadata, and a single distribution version across
all five Python files, then runs `twine check --strict`. The separate
`slide-rs-crate` artifact is for crates.io. If `main` advances,
build a new candidate.

### Publish the reviewed Python files

Review the R check diagnostics, exercise the Rust launcher and terminal
dashboard, and inspect the exported plots. The release owner approves the
version, redistribution review, and runtime and visual results. Both
attestation inputs default to false. After approval, dispatch promotion with
the same run ID.

```bash
gh workflow run publish.yml --ref main -f candidate_run_id=RUN_ID \
  -f publish=true -f redistribution_approved=true -f runtime_visual_approved=true
```

After the `pypi` environment gate, the publish job checks `main` again and
uploads the four tested wheels and sdist to PyPI. The R tarball and Rust
bundle stay in the candidate run.

See the [PyPA GitHub Actions publishing guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
and [GitHub environment documentation](https://docs.github.com/en/actions/deployment/targeting-different-environments/managing-environments-for-deployment).

## Rust publication

Install the [Rust build prerequisites](rust-source-alternatives.md). To build a
local candidate from the repository root, run the following in a native build
environment with uv and the release Rust toolchain available.

```bash
export RUSTUP_TOOLCHAIN=1.99.1
release_dir="$PWD/.scratch/$(date +%F)_crate-release"
mkdir -p "$release_dir/temp"
export TMPDIR="$release_dir/temp"
uv run --no-project --python 3.11 --script scripts/package-rust-crate.py "$release_dir/source"
cargo package --locked --manifest-path "$release_dir/source/Cargo.toml" --target-dir "$release_dir"
```

For production, download `slide-rs-crate` from the reviewed Linux candidate run.
Set `RUN_ID` to that run and authenticate Cargo with a crates.io credential
authorized to publish `slide-rs`. For version 1.0.0, verify the downloaded
source in the same native build environment.

```bash
gh run download "$RUN_ID" -n slide-rs-crate -D "$release_dir/reviewed"
tar -xzf "$release_dir/reviewed/slide-rs-1.0.0.crate" -C "$release_dir/reviewed"
crate_manifest="$release_dir/reviewed/slide-rs-1.0.0/Cargo.toml"
cargo publish --dry-run --locked --registry crates-io --manifest-path "$crate_manifest"
```

After the redistribution and runtime reviews, publish that source.

```bash
cargo publish --locked --registry crates-io --manifest-path "$crate_manifest"
cargo install --locked --version 1.0.0 slide-rs
slide --version
```

## Open release work

- Resolve statistical-selection differences before claiming backend
  equivalence. Choose a duplicate-feature-name policy: the example has repeated
  CSV headers, Python adds suffixes such as `.1`, and Rust preserves duplicates.
  Use unique feature names for unambiguous cross-backend exports meanwhile.
- Hosted CI must validate native builds and archive relocation. Windows Python
  needs Flang and mixed C/Fortran runtime linking; Windows console and desktop
  minimum checks remain pending. macOS ad-hoc signatures are not notarization.
- Align R package metadata/version and lockfiles, including optional `rpy2`.
  Repair and test Python rerun-state restoration before advertising that
  workflow.
