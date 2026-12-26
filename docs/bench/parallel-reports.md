# Time to update the live Elo report

A live watch with multiple pair workers can fit the 1,999 bootstrap
replicates in separate CPU processes. Use the smaller of four and the
launch's worker count. A single-worker launch, manual `--report`
and live reports at other bootstrap counts stay serial. No additional
flag or change to the statistical protocol is needed.

The parent holds the report lock, reads the cell records in order and
supplies them with the point estimate. Spawn fresh processes so none
inherits a CUDA context or running monitor thread. Split the replicate
indices into contiguous chunks of size `ceil(B / (4 * workers))`.
Each seed still depends only on the bootstrap seed and the replicate
index. Collect results in index order. A failed fit raises in the
parent before it publishes either file.

## Five complete reports

Use the [integrated build](https://github.com/oojBuffalo/alpha-games/commit/886b346f7dd4f36001654a0f7166542558891273)
with the [smaller Elo bracket](https://github.com/oojBuffalo/alpha-games/pull/137)
and the reader for the stored training config. The Micro-Blokus
rehearsal provided 30 checkpoints, 438 scored cells, 10,512 mirrored
pairs and evaluation seed 123. The searches used four simulations,
so this verdict remains provisional.

For each trial, make a fresh copy of the same rehearsal directory.
Under `core.eval_run.report_lock`, call `core.eval_stats.build_verdict`
on the copy with `B=1999`, `eval_seed=123` and the indicated
`bootstrap_workers`. Time the lock and report with
`time.perf_counter()`, including process startup and shutdown.
Store the point ratings first, then each replicate in order. Within
each set, pack the 94 ratings in sorted agent-name order as big-endian
binary64. Compare all 188,000 ratings with the saved serial result
as they arrive. After timing, compare the SHA-256 of every file
with the original.

| Trial | Processes | Seconds |
| ---: | ---: | ---: |
| 1 | 3 | 62.57 |
| 2 | 1 | 176.70 |
| 3 | 4 | 50.22 |
| 4 | 1 | 180.55 |
| 5 | 3 | 67.80 |

All ratings matched exactly. Each copy and the original retained
all 4,490 file digests, including the curve and verdict. Two
three-process runs averaged 65.18 seconds, 63.51% less than the
two serial runs at 178.62 seconds. The four-process result is a
single observation. These timings are from an Apple M3 Pro on
CPython 3.12.10 with other tests running. They measure reporting
only. Measure game throughput and concurrent training separately
on the target machine.

| Input or output | SHA-256 |
| --- | --- |
| Evidence | `20d0e2428c98df5214438d198e3927bf8bae0f3905a7fa36d15582745c20e41b` |
| Ratings | `8c5944ac84987ca60e7f16808d0b1fe64a5982a03f68a0158ffdd3024cefec8b` |
| Curve | `4e04a6203ae645e93567448af48adb5d11468f585f0981374ad2391a101078b5` |
| Verdict | `89d3d0b2f79e54533177aca1ba95e361fd3c3d87e8f20135f1771fc184480488` |

## Failure and retry

[Regression tests](../../tests/test_eval_stats.py) compare ordered
replicates across uneven chunks, byte-identical serial and parallel
reports, and preservation of an existing publication on a failed
fit. The [watch tests](../../tests/test_eval_orchestrator.py) check
dispatch and the report lock.

A separate four-member fixture used the test writer, three forms
against the random agent and 24 pairs per cell. End a child process
during a replacement report with 79 resamples. With both two and
four workers the executor reported a broken pool, all 21 file
digests stayed intact and no child remained active. A serial 39-draw
report and a parallel 1,999-draw rebuild then succeeded. The latter
restored the original verdict bytes.

## Time spent on reports across a full watch

A live watch calls the report hook as each member finishes. The
time to fit the final 30-member report leaves out 29 earlier
calls. Measure those calls before allocating the rest of the
publication interval to game play.

Use the [prepared game counts](elo-reporting.md#report-times-with-prepared-game-counts)
and the [synthetic schedule with draws](elo-reporting.md#full-report-with-draws).
This schedule has 438 cells with 24 mirrored pairs each. No model
plays those games. The first 12 cells belong to member 1, 13 more
to member 2, 14 each to members 3 through 9 and 15 each thereafter.
Use a fresh copy per run. Present the same evidence in that order
and leave the original configuration, scores and metrics untouched.

- Use the callback from `scripts/run_eval.py` with one worker and
  with three. Replace only the game loop with the fixed sequence of
  completed members. Include the report lock, check for a current
  report, fit of 1,999 bootstrap replicates, worker startup and
  shutdown, publication and lag read. Exclude fixture construction
  and result verification.
- Call the hook a second time at each prefix. Measure the cost of
  reuse separately. It must skip all fitting of bootstrap replicates
  and leave the report and both curve files unchanged.
- Compare the ordered binary64 ratings, snapshot fingerprints, curves
  and verdicts across worker counts. Require the confidence intervals
  for all completed members at each call and the delta contrast only
  at member 30. Check the final artifacts against the original files.

Report total elapsed time, the longest call and the cost for member
30. Include a breakdown over the schedule. This is a report-only
measurement on the Mac. It cannot establish training loss, live lag
or scoring capacity on the RTX host.
