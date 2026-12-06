# Linux CV concurrency acceptance, 2026-11-01

Historical acceptance record from `634621c`. See the
[current CV verification commands](../native-cv.md#combined-concurrency-acceptance).
The evidence paths below refer to local records from that run.

The combined run passed 59 focused tests (seven opt-in tests skipped), resource
ceilings, inherited Linux process limits, default progress, queue admission and
failure handling, and exact-result checks across concurrency settings. The saved
778-cell/425-factor diagnostic used four queued folds and matched the accepted
result JSON, predictions CSV and scores CSV byte-for-byte. Its settings remained
two draws, one repeat and five folds; it was not a production CV run.

The existing 12-row/3-factor CLI fixture passed three alternating profile pairs
at 1,000 draws, one outer fold, four CPUs and a 2 GiB application budget:

| Pair | Serial seconds | Four voting workers, seconds | Baseline CPU budget used |
| --- | ---: | ---: | ---: |
| 1 | 1.668 | 0.637 | 24.2% |
| 2 | 1.667 | 0.628 | 24.3% |
| 3 | 1.657 | 0.647 | 24.3% |

Median paired elapsed improvement was 61.8%; all pairs were faster and their
outputs matched exactly. Peak RSS was at most 30.2 MiB. The small fixture made
zero DSDP calls: lock-wait and solve totals were zero, not evidence of improved
DSDP throughput. These results authorize the startup-budgeted inner-voting
default, not a production speedup claim.

Evidence: `.tmpfiles/2026-11-01_auto-cv-acceptance/combined/`, including the
command in `README.md`, per-check logs, and paired measurements in `summary.json`.
macOS, Windows, Rust 1.88 execution and production memory/runtime are unverified
locally. Native-platform CI is wired but has not been run in this session.

After enabling the default, the 44 affected CLI/CV/knockoff tests passed again,
including serial-versus-bounded equality for cached and uncached voting. The
small accepted fixture and the portable HIV fixture both passed the smoke;
a one-fold ceiling used four budgeted voting workers with identical outputs.
Only affected checks were repeated; the saved-factor diagnostic and paired
profiling were not rerun. See `enabled-default/` and `portable-fixture/` beside
the combined run for those checks.
