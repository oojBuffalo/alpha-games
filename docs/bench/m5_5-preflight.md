# M5.5 evaluation preflight with placement scans

**Decision on 2026-12-14 — hold production.** No tested execution stayed
within 5% of its training-only baseline. The closest was 6.84%. Keep
the existing checkpoint, seed, search and sample-count pins for the next
measurement.

The [execution sweep](m4-execution-sizing.md) picked four CUDA workers
with two intra-op threads each. In the matched test, active evaluation
reduced training throughput by **30.24%**. This breaches the 5% limit
in design §9 pin 11. The [M5 acceptance](https://github.com/oojBuffalo/alpha-games/blob/c26e8b68fc47c65c78b48a8bad8e557b7f3487b6/docs/bench/m5-throughput.md) result still
stands. That test measured self-play without an evaluation load.

## Paired observations

Each row represents a separate OFF then ON pair. A positive percentage
means training slowed. Rates are completed self-play games per GPU-hour.
The evidence links contain the original monotonic readings, counters,
hardware, seeds and hashes.

| Eval device | Workers × threads | OFF | ON | Slowdown | Learner steps OFF / ON | Verdict | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| CUDA | 4 × 2 | 615.85 | 429.59 | 30.24% | 165 / 185 | Breach | [Windows](m5_5-cuda-w4-t2.json) |
| CPU | 4 × 2 | 619.58 | 420.85 | 32.07% | 165 / 179 | Breach | [Windows](m5_5-cpu-w4-t2.json) |
| CPU | 4 × 1 | 616.58 | 442.21 | 28.28% | 170 / 181 | Breach | [Windows](m5_5-cpu-w4-t1.json) |
| CPU | 2 × 2 | 620.91 | 501.15 | 19.29% | 168 / 175 | Breach | [Windows](m5_5-cpu-w2-t2.json) |
| CPU | 2 × 1 | 618.65 | 524.04 | 15.29% | 172 / 174 | Breach | [Windows](m5_5-cpu-w2-t1.json) |
| CPU | 1 × 2 | 611.41 | 550.84 | 9.91% | 167 / 166 | Breach | [Windows](m5_5-cpu-w1-t2.json) |
| CPU | 1 × 1 | 602.30 | 561.13 | 6.84% | 170 / 170 | Breach | [Windows](m5_5-cpu-w1-t1.json) |
| CPU, separate core | 1 × 1 | 619.41 | 559.69 | 9.64% | 173 / 175 | Breach | [Windows](m5_5-cpu-isolated.json) |

All six CPU settings in the fallback order also exceeded 5%. The best
was one worker with one thread at **6.84%**. The first seven pairs had
access to all 12 logical CPUs. No valid pair was repeated or omitted.

The last pair reserves a separate physical core for evaluation.
Training ran under `taskset -c 0-9` in both arms. The CPU evaluator ran
under `taskset -c 10-11`, the two siblings of core 5. The observer
checked the training parent and all six children at both boundaries,
and the evaluator during ON. The measured slowdown was 9.64%. Keeping
the workers on disjoint cores did not resolve the problem.

### Timing audit

The initial two-worker, one-thread CPU trial stopped during verification
of OFF. The observed completion at one boundary disagreed with the
merged per-actor timestamp order. It had no ON arm and contributes no
rate. The replacement restarted from the original snapshot and logged
each detected completion. Its OFF trace had two adjacent timestamp
inversions away from the boundaries. Both boundary ordinals, both
learner counters and the ON interval verified.

Across the seven complete pairs, the largest difference between a
boundary actor timestamp and detection on the wall clock was 4.87 ms.
Monotonic spans were 2.9–4.6% longer than the differences between the
corresponding wall-clock records on this WSL host. The paired results
use monotonic time throughout, as §9 requires. §12 uses wall-clock
records for its separate M5 gate.

### M5 clock cross-check

After detecting reversals in WSL timestamps, a further diagnostic on
2026-12-14 UTC repeated the selected full profile with the original
350-game stop. Run `blokus_duo-20261214T014946388655-c00972a05e06`
finished 354 games, stored 2,977 positions and passed `--verify-spike`.
The additional observer logged monotonic time as each complete actor
record arrived. The largest detection delay was 5.72 ms.

Both clocks chose the same boundary records. Warm-up ended at game 126
with 1,029 stored positions and measurement ended at game 326.

| Clock | Start (s) | End (s) | Elapsed (s) | Games/GPU-hour |
| --- | ---: | ---: | ---: | ---: |
| Actor wall time, §12 | 1797213705.7234797 | 1797214825.0567422 | 1119.333 | 643.240 |
| Observer monotonic | 171292.178478458 | 172449.702991704 | 1157.525 | 622.017 |

Wall time gave a 3.41% higher rate on this repeat. Both rates exceed
450. The [original verdict](https://github.com/oojBuffalo/alpha-games/blob/c26e8b68fc47c65c78b48a8bad8e557b7f3487b6/docs/bench/m5-throughput.md) and [selection](https://github.com/oojBuffalo/alpha-games/blob/c26e8b68fc47c65c78b48a8bad8e557b7f3487b6/docs/bench/m5-leaf-batch.md)
use the registered wall-clock rule. Batch 16 qualified by just 0.498
games/GPU-hour. The sweep has no paired monotonic readings, so this
repeat cannot establish how the seven candidates would rank on another
clock. Preserve both clocks in any future comparison.

## Procedure

- Use the full batch-16 M5 training profile and the same RTX 4060 Ti and
  i7-8700K as the sizing run. Set OMP, OpenBLAS and MKL threads to one.
  The evaluator sets its own PyTorch threads explicitly.
- Create a bounded seed run with `--spike-games 12`. Four in-flight
  completions brought the actual total to 16. The saved learner at step
  37 included the optimizer momentum and AMP scaler. Preserve that run
  and use a new byte-for-byte copy for each arm. The snapshot digest
  covers every file, including all replay shards. Verify it before
  each restore and again after each pair.
- Resume each copy with `--spike-games 266`. Discard 50 new completions.
  At run-wide games 66 and 266, read the monotonic clock and learner
  counter as the actor metrics arrive. An external reader checks for
  complete JSONL lines every 5 ms. Reconcile both observations afterward
  against all four actors in timestamp order and the learner's new epoch.
  The wall-clock timestamps only check detection delay and ordering.
  Require positive learner-step deltas and a clean stop in both arms.
- Keep evaluation idle throughout OFF. For ON, run the actual evaluation
  pair workers continuously through the benchmark handler against the
  same fixed October member 2, with S = 512, seed 271828 and all 13
  required cells. Size the sample from OFF and the isolated benchmark
  duration to cover the entire ON window. Confirm coverage after the
  benchmark finishes. No scores enter a production namespace.
- For each arm, divide 720,000 by its elapsed monotonic seconds. Apply
  `core.eval_run.compare_liveness_throughput` with the recorded device,
  workers and thread count. A slowdown of `1 − ON / OFF > 0.05` breaches.
  These observations decide the throughput test only. Lag requires
  the production publish and scoring history.

### Coverage check

The evidence records the clock immediately before and after the
benchmark call, plus the harness's internal elapsed time playing pairs.
Even if all call overhead came first, the play interval began no later
than `eval_call_end − eval_elapsed`. Even if all overhead came last,
play ended no earlier than `eval_call_start + eval_elapsed`. Both
bounds must cover the ON window.
