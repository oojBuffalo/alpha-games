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

### Results across all 30 checkpoints

The three-worker watch spent **688.41 seconds** on fresh
reports, 60.73% less elapsed time than the serial watch at
1,753.07 seconds. The last report alone took 54.70 seconds with
three workers. Include earlier calls when accounting for the
whole run. When sizing a single publication interval, use the
duration of its own call.

| Checkpoints | One worker, s | Three workers, s |
| --- | ---: | ---: |
| 1–5 | 39.31 | 19.54 |
| 6–10 | 120.78 | 49.94 |
| 11–15 | 223.68 | 91.33 |
| 16–20 | 334.44 | 134.42 |
| 21–25 | 451.67 | 172.79 |
| 26–30 | 583.20 | 220.40 |
| All fresh calls | 1,753.07 | 688.41 |
| Longest call | 126.92 | 54.70 |
| Checkpoint 30 | 126.92 | 54.70 |
| All 30 cache hits | 3.42 | 3.55 |

The longest call in each watch was the final report.
Both watches ran at the same revision
(`1600284ca1af`) on an Apple M3 Pro with CPython 3.12.10.
We requested one numerical thread per worker. The serial watch
finished before the three-worker watch started. Other activity
on the Mac included short tests. Each watch ran once in this
order. The earlier interrupted watch provided output checks only.
Its timings do not enter the table.

Every prefix matched across worker counts. Each watch produced
3,030,000 ordered binary64 ratings including the point estimates.
We checked all 465 per-checkpoint intervals at the 30 prefixes
and the final contrast. Both runs reproduced the original final
curve and verdict, the 17 saved curves and the last verdict
from the interrupted run. All cache hits skipped resampling
and preserved the verdict, both curves and the manifest.

The [data](watch-reports.json) include the individual times in
nanoseconds and the output digests by checkpoint. For each
prefix, pack the point ratings and each replicate in index order
as big-endian binary64 in sorted agent-name order. The SHA-256
of the ordered list of member records, serialized by Python's
`json.dumps` with `sort_keys=True` and its default separators, is
`1a38d6deeb948083300023c73eff45a599a6638894992fbf465ed5e9a9cc2a6a`.

These are synthetic scores. The final verdict's protocol flag
does not establish learning. Repeat on the target hardware under
contention before using a reporting allowance for production.

### Full reports on the integrated build

Check the combined snapshot reader, [recovery path](m5_5-runbook.md#restore-missing-completion-records)
and [watch scheduling](watch-poll.md) separately from the times
above. On `44ee63d7a72a`, fit 1,999 replicates with three workers
on fresh copies of the two full fixtures. Check the order of all
94 ratings per fit, recompute interval endpoints for every member
and the final contrast, and compare every file with the source.
Reject any bootstrap fit on the cache check.

| Fixture | Seed | Ordered ratings matched | Intervals checked | Unchanged files |
| --- | ---: | ---: | ---: | ---: |
| Micro-Blokus rehearsal | 123 | 188,000 | 31 | 4,490 |
| Synthetic scores with draws | 271828 | 188,000 | 31 | 449 |

Both [checks](watch-validation.json) passed. The rehearsal used
four search simulations and kept its provisional status. We also
replaced a cell after reading a snapshot, changing the scores,
the search budget or both. In all three cases the in-progress
report retained the original scores and eligibility. The next
report used the new file.
