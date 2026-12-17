# Evaluation with anchor masks

**Hold M5.5 production.** The fastest of 12 trials played 301.13 games/hour
on the RTX 4060 Ti with four workers and two intra-op threads each. At
this rate, 624 games take 2.07 hours. The reference training run published
checkpoints 1.13 hours apart. Keeping pace would require 553 games/hour.
Every trial returned `feasible: false`. Only one CPU worker passed
the [concurrent throughput test](#concurrent-evaluation).

The best isolated rate rose 3.47× from the
[placement-scan benchmark](m4-execution-sizing.md). The faster training
loop also shortens the projected interval between checkpoints, to
[0.81–1.08 hours](anchor-throughput.md#conditional-m55-schedule) if storage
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

The [12 benchmark records](m4-grid-anchors.json) retain the unrounded
results in execution order. Each `finished_at` is the host wall clock.
The harness times play across workers with `time.perf_counter()`.
Each row covers 13 cells and 26 games, for 312 measured games overall.
Divide 93,600 by elapsed seconds for games/hour, then divide 624 by that
rate to project 24 mirrored pairs per cell. Later members can have more
historical opponents. The table rounds after computing both quantities.

## The full 30-member schedule

The reference benchmark covers member 2. To count the whole run, call
`core.eval_run.required_cell_ids` on the configured Blokus profile for
each published prefix of members 1–30. Each cell takes 24 mirrored pairs.

| Members | Cells per member | Games per member |
| --- | ---: | ---: |
| 1 | 12 | 576 |
| 2 | 13 | 624 |
| 3–9 | 14 | 672 |
| 10–30 | 15 | 720 |

This totals **438 cells and 21,024 games**. The last 21 members would
require **638.08 games/hour** to keep up with the reference interval of
1.128393 hours. The conditional M5 intervals at replay ratios 3 and 4
would require 664.61 and 886.15 games/hour respectively.

At a constant 301.134 games/hour the evaluation work alone would take
69.82 hours. For a simple lag estimate, make each member available one
publish interval after the preceding one. Start it at the later of its
publication and the previous member’s finish. Add its game count divided
by 301.134 to obtain its finish time. At each publication, count the
available members still unfinished.

With the reference cadence this model first exceeds four outstanding
members twice in a row at member 9. Sixteen remain at the last publish,
with 37.09 hours of work left. Those are projections. They assume the
member-2 rate persists even against later opponents, with no training
contention or reporting cost. The §9 lag decision uses recorded publish
and scoring events.

## Concurrent evaluation

**2026-12-17 UTC.** Only the one-worker CPU trial passed the 5% test.
Training slowed by 4.73%. At its isolated rate of 53.37 games/hour,
scoring one 624-game member takes an estimated 11.69 hours. Production
requires the same execution to pass both tests.

Each row restores the same batch-32 training snapshot twice, first with
evaluation idle (OFF), then with evaluation playing continuously (ON).
Both arms train on CUDA. The device in the first column applies only to
evaluation, followed by workers × intra-op threads. The first trial uses
the fastest CUDA setting in the isolated grid. The [registered order](https://github.com/oojBuffalo/alpha-games/pull/123)
then calls for one CUDA worker and finally one CPU worker, stopping at
the first pass. The December 14 attempt left an incomplete ON arm.
Neither arm of that attempt contributes a rate.

| Evaluation | OFF games/GPU-h | ON games/GPU-h | Slowdown | Learner steps OFF / ON | Verdict | Evidence |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| CUDA 4 × 2 | 1864.33 | 1244.75 | 33.23% | 57 / 61 | Breach | [Windows](anchor-cuda-w4-t2.json) |
| CUDA 1 × 1 | 1846.56 | 1685.07 | 8.75% | 62 / 59 | Breach | [Windows](anchor-cuda-w1-t1.json) |
| CPU 1 × 1 | 1772.00 | 1688.18 | 4.73% | 58 / 61 | Pass | [Windows](anchor-cpu-w1-t1.json) |

The snapshot restored 16 completed games, 14 learner steps and 90 replay
positions. Discard 50 further games in each arm. Read the monotonic clock
and learner counter at completions 66 and 266. Divide 720,000 by elapsed
seconds for each rate. Degradation is 1 − ON/OFF. Only a value strictly
above 0.05 breaches §9 pin 11. The evidence links include the training
and evaluation seeds, hashes, hardware and original counter readings.

### Timing and coverage

Both halves used the same build (`4393346`) as the isolated sweep.
The matched trials used the October checkpoints, evaluation seed 271828
and S = 512. The table shows the actor wall-clock cross-check alongside
the number of evaluation games and the minimum guaranteed seconds of
active play on each side of the ON measurement.

| Evaluation | OFF wall games/h | ON wall games/h | Eval games | Before, s | After, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA 4 × 2 | 1864.35 | 1244.75 | 104 | 148.983 | 460.874 |
| CUDA 1 × 1 | 1846.57 | 1685.07 | 52 | 112.325 | 1127.653 |
| CPU 1 × 1 | 1772.01 | 1688.17 | 26 | 110.476 | 1244.813 |

For a benchmark call starting at A and ending at B with play duration D,
the latest possible start of play is B − D. Its earliest possible end is
A + D. Both bounds cover the entire training window even if all overhead
fell on one side. The largest detection delay at any boundary was
5.25 ms. The two clocks differed in span by at most 0.0008%.

An independent check merged the four actor logs per arm, verified each
boundary against the completion timestamp and reconciled learner steps
through that instant. During the four-worker ON arm, one adjacent pair of
observations arrived in reverse timestamp order away from the two
boundaries. All boundary ordinals matched the sorted logs.
All runs stopped cleanly. The restore tree and five October inputs
retained their source hashes. A separate check on the Mac reproduced the
rates and decisions from the unrounded files. No production lag samples
were collected.
