# M5.5 evaluation preflight

The [execution sweep](m4-execution-sizing.md) picked four CUDA workers
with two intra-op threads each. In the matched test, active evaluation
reduced training throughput by **30.24%**. This breaches the 5% limit
in design §9 pin 11. The [M5 acceptance](m5-throughput.md) result still
stands. That test measured self-play without an evaluation load.

## Paired observations

Each row represents a separate OFF then ON pair. A positive percentage
means training slowed. Rates are completed self-play games per GPU-hour.
The evidence links contain the original monotonic readings, counters,
hardware, seeds and hashes.

| Eval device | Workers × threads | OFF | ON | Slowdown | Learner steps OFF / ON | Verdict | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| CUDA | 4 × 2 | 615.85 | 429.59 | 30.24% | 165 / 185 | Breach | [Windows](m5_5-cuda-w4-t2.json) |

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
