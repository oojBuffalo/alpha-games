# Evaluation with anchor masks

**Hold M5.5 production.** The fastest of 12 trials played 301.13 games/hour
on the RTX 4060 Ti with four workers and two intra-op threads each. At
this rate, 624 games take 2.07 hours. The reference training run published
checkpoints 1.13 hours apart. Keeping pace would require 553 games/hour.
Every trial returned `feasible: false`.

The best isolated rate rose 3.47× from the
[placement-scan benchmark](m4-execution-sizing.md). The faster training
loop also shortens the projected interval between checkpoints, to
[0.81–1.08 hours](m5-throughput.md#conditional-m55-schedule) if storage
throughput holds during paced training. Actual lag requires publish and
scoring records from a production run.

## Execution measurements

On 2026-12-14 UTC, commit `4393346` ran the
[registered sweep](https://github.com/oojBuffalo/alpha-games/pull/123)
on the i7-8700K and 16 GB RTX 4060 Ti under WSL with PyTorch 2.13.0+cu130.
Each trial ran alone. Both October checkpoints and all source config,
run record and learner metrics hashes were verified unchanged after
every trial.

Use the same [member identities and reproduction command](m4-execution-sizing.md#same-checkpoints-and-matchups)
as the original grid. Use the October run
`blokus_duo-20261022T070444222635-1fa824aa4f67`, member 2 against the
four frozen rungs in forms 5–7 plus form 7 against member 1. Keep
S = 512, seed 271828 and one mirrored pair per cell. Run CPU then CUDA
at each combination of workers and threads.

| Device | Workers | Threads each | Elapsed s | s/game | Games/h | h/checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 1 | 1 | 1753.717 | 67.451 | 53.372 | 11.691 |
| CPU | 1 | 2 | 1328.591 | 51.100 | 70.451 | 8.857 |
| CPU | 2 | 1 | 928.414 | 35.708 | 100.817 | 6.189 |
| CPU | 2 | 2 | 709.261 | 27.279 | 131.968 | 4.728 |
| CPU | 4 | 1 | 682.685 | 26.257 | 137.106 | 4.551 |
| CPU | 4 | 2 | 549.980 | 21.153 | 170.188 | 3.667 |
| CUDA | 1 | 1 | 828.523 | 31.866 | 112.972 | 5.523 |
| CUDA | 1 | 2 | 858.335 | 33.013 | 109.048 | 5.722 |
| CUDA | 2 | 1 | 436.943 | 16.805 | 214.216 | 2.913 |
| CUDA | 2 | 2 | 409.013 | 15.731 | 228.844 | 2.727 |
| CUDA | 4 | 1 | 320.783 | 12.338 | 291.786 | 2.139 |
| CUDA | 4 | 2 | 310.825 | 11.955 | 301.134 | 2.072 |

The harness measures elapsed time across workers with `time.perf_counter()`.
Each row covers 13 cells and 26 games, for 312 measured games overall.
Divide 93,600 by elapsed seconds for games/hour, then divide 624 by that
rate to project 24 mirrored pairs per cell. Later members can have more
historical opponents. The table rounds after computing both quantities.

## Concurrent evaluation

The first paired trial uses the fastest CUDA execution above. Restore
the same batch-32 snapshot in both arms, discard 50 new games, then
time the next 200 with the monotonic clock. Evaluation stays idle
throughout OFF and plays at S = 512 throughout ON. A slowdown above
5% requires the one-worker, one-thread CUDA fallback, then the same
CPU setting. Stop at the first pass. Replace an incomplete pair in full.

A throughput verdict requires both complete windows, positive learner
step counts and evidence of continuous play during ON. The isolated
table cannot establish that verdict.
