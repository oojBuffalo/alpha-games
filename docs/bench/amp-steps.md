# AMP and completed learner steps

## Why the first update matters

A fresh run on the 16 GB RTX 4060 Ti warned that the scheduler ran
before the optimizer. PyTorch's [loss scaler](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#typical-mixed-precision-training)
can skip SGD when gradients overflow. The original training call still
returned the detached loss. The driver incremented the learner counter,
stepped the learning rate and charged the batch against replay.

The [original anchor run](https://github.com/oojBuffalo/alpha-games/blob/43933461e8f6dd904681eedc22b183df3c9dd8da/docs/bench/m5-throughput.md)
and the later preflight seed both show the discrepancy. Read the
`learner_step` and scaler state from the preserved checkpoints.

| Checkpoint | Reported steps | Scale | Consecutive updates since backoff |
| --- | ---: | ---: | ---: |
| Seed version 0 | 0 | 65,536 | 0 |
| Seed resume (`20261214T091705597932`) | 14 | 32,768 | 13 |
| Acceptance resume (`20261214T063754426307`) | 138 | 32,768 | 137 |

The stored backoff factor was 0.5 and the growth interval was 2,000.
Each run was too short for growth. One halving and a streak of one
less than the entire counter localize the skip to the first batch.
All eight final training snapshots from the [four frozen comparisons](https://github.com/oojBuffalo/alpha-games/blob/1e16964a020ad85074f7541b93d186e6388bc175/docs/bench/frozen-cuda-evaluation.md#training-with-evaluation-active)
retained the seed's scale and one-step offset. The measured deltas
within their windows therefore still counted real updates. The original
artifacts and all four slowdown verdicts stand as measured.

## Corrected run boundary

Keep the initial weights, D5 SGD, mixed precision, learning-rate
schedule, 200-step publish interval, K = 30 and replay definition.
Retry backward on the original forward graph. A skipped optimizer call
must neither consume another sampled batch nor change batch-normalization
statistics again. Require a completed optimizer call before returning
a loss to either driver. A persistent failure stops the run.

The discrepancy cannot be repaired by subtracting one from an old
checkpoint. That would leave the sample stream, momentum, scheduler
and published versions inconsistent. Preserve historical files unchanged.
Use fresh starts for the new sweep, independent acceptance and paired
restore seed. Frozen October opponents remain read-only reference data.

## Validation plan recorded before the corrected runs

Run on the same 16 GB RTX 4060 Ti and i7-8700K with WSL. Combine
[the actor and frozen evaluation build](https://github.com/oojBuffalo/alpha-games/blob/f0e1bcd25030818ece6b635e11ac364a9181dfcb/docs/bench/frozen-read.md#validation-source)
(`2434e69`) with the [optimizer change](https://github.com/oojBuffalo/alpha-games/commit/0f3d2fbf2b10ca8308141f46fbda956f19288373).
The merge `3d2ea19` changes only `core/train.py` among executable
files. Check `git rev-parse HEAD:core HEAD:games HEAD:scripts HEAD:configs`.

```text
ab54cfe8cb9a00c0141938abc76a96585e7faa79
1369a4268a5875891ca7a74e1520431b744a4fc2
a467a8952717147d40a2841e5d3a5932c3cfe638
48791e1caed3cbd0ad9625d256e0dcbfa965210d
```

1. Run the CPU and CUDA suites. Compare loss, weights, momentum and
   batch-normalization buffers after two forced overflows against a
   single clean update at the resulting scale. Check that one skip
   just before publication delays the publish until SGD succeeds.
   Check that persistent failures leave the schedule, recorded steps
   and published versions at zero.
2. Reproduce the first-step warning with the original D5 training
   function on a full-board batch. Count actual optimizer calls through
   an independent post-step hook, check the changed path against a
   successful single-pass control, and record peak allocated GPU memory.
3. Preserve the entire [actor sweep](https://github.com/oojBuffalo/alpha-games/blob/c74b77bcdb842d620145368e251f2eff1b6d4d6b/docs/bench/actor-hardware.md)
   already in flight when the discrepancy was identified. That sweep
   is a timing control. Run all seven caps **again on the corrected
   version** in new directories. Use four actors and one learner,
   seed 4096, AMP, D5, D6 at 512/256/64 and D12 throughout. Use caps
   1, 2, 4, 8, 16, 32, 64 in order and a bounded 350-game stop.
   Observe 200 games after both 50 completions and 1,024 stored
   positions. Require a complete window for every cap. A short point
   needs a fresh longer run. Keep every valid point.
4. Use the smallest cap reaching 95% of the maximum unrounded
   games/GPU-hour. Keep the original [selection protocol](amp-leaf-batch.md),
   including the fill histogram, stored positions/hour and 50-position
   root comparison at 64 simulations. Smaller wins ties. Neither top-1
   agreement nor total variation selects the cap. Record both actor and
   monotonic clocks. Actor timestamps determine the M5 result.
5. Move the independent 5,200-game acceptance and pacing run to the
   corrected build at the selected cap. Retain the separate 450 games
   per GPU-hour floor, spike checks, publish markers, first-to-last
   member interval and independent shard and time audits from the
   actor plan. If the cap changes, record the exact new config tree
   and config hash before running.
6. Create a fresh immutable restore seed at the selected cap. Follow
   the [registered replay and evaluation protocol](https://github.com/oojBuffalo/alpha-games/blob/f0e1bcd25030818ece6b635e11ac364a9181dfcb/docs/bench/frozen-read.md#full-match-checks-set-before-sizing)
   on the same corrected version. Require all 731 plies and 26 outcomes
   to match before sizing. Keep the October comparison and the newly
   observed cadence separate. Time the 200 completions after 50 new
   games from independent copies of the same seed with evaluation off
   and then continuously active. Preserve the 5% limit and the
   [predeclared order](https://github.com/oojBuffalo/alpha-games/blob/1e16964a020ad85074f7541b93d186e6388bc175/docs/bench/frozen-cuda-evaluation.md#execution-and-decisions-set-before-the-grid).
   Only a matching execution can qualify production.

## Recovery checks on the Mac

The CPU tests use an enabled CPU `GradScaler` to exercise rejection of
nonfinite gradients. Before the change a forced overflow returned after
one failed backward. The two-batch test sampled both batches but called
SGD just once. A persistent failure still produced a checkpoint. All
three tests now pass. When scaling is active the optimizer post-step
hook must fire before training returns, with at most 32 attempts to
avoid looping forever on a broken batch.

A separate micro-board replay exercised the full counter schedule on
CPython 3.12.10. This checks training mechanics only. It used a small
CPU network and a fixed replay window below the pacing threshold.

- Use `write_real_micro_shards` with defaults from
  [the learner tests](../../tests/test_learner.py). Both runs used the same
  48 positions. Use `make_micro_driver` with run seed 4096, batch size 4,
  learning rate 0.001, warm-up 600, cosine horizon 6,000, replay capacity
  250,000 and replay warm-up 1,024. Enable the default CPU gradient
  scaler at driver construction, including restarts. Use one torch thread.
- The first run was uninterrupted. For the second, replace the first
  stem weight's gradient with infinity on the first backward at zero-based
  step indices 199, 200, 2398, 2400 and 3999 and on the first **two**
  backwards at 0, 2399 and 5999.
- Restart after step 2,399 and again immediately after publishing
  member 12 at step 2,400, leaving the rolling resume file at 2,399.
  The second recovery chose the newer published checkpoint. The loss
  scale at each restart was 4,096 and 1,024 respectively.

| Counter | Control | Injected overflows |
| --- | ---: | ---: |
| Forward calls | 6,000 | 6,000 |
| Backward calls | 6,000 | 6,011 |
| Optimizer calls | 6,000 | 6,000 |
| Recorded learner steps | 6,000 | 6,000 |
| Training publishes | 30 | 30 |

All 6,000 learning rates and all four loss terms per step matched.
The 31 checkpoints including initialization matched exactly in all
1,116 model tensors and all optimizer states. The optimizer hook
recorded consecutive indices 0 through 5,999. Both drivers refused
a further step at the end of the schedule.

## First optimizer step on the 4060 Ti

The combined `3d2ea19` build passed 2,208 Mac tests and 2,212
WSL tests. The eight CUDA skips on the Mac and four no-CUDA skips
on WSL were complementary. All 2,216 cases ran at least once. Ruff
and formatting passed on both hosts.

Run four experiments, one per actor. Copy only that actor’s first
shard from the [earlier seed](#why-the-first-update-matters) into
each trial. Each trial starts from fresh D5 weights with
run seed 4096. Draw and augment 256 positions from that one shard
with the normal learner. Use the initial warm-up learning rate of
zero. The optimizer still initializes momentum at this rate.

For each shard, measure three fresh drivers. Use the previous training
function from `2434e69`, the corrected function with the same initial
scale, and the previous function starting at the first scale that
succeeded. Count calls with an independent SGD post-step hook, record
the scale on each backward pass and compare the resume snapshots.
The [record](amp-step-probe.json) includes input hashes, step counts,
losses, warnings and peak allocated bytes for all 12 runs.

| Actor | Loss | Scales tried by corrected step | Prior SGD calls | Corrected SGD calls |
| ---: | ---: | --- | ---: | ---: |
| 0 | 7.225913 | 65,536 → 32,768 | 0 | 1 |
| 1 | 6.999283 | 65,536 → 32,768 → 16,384 | 0 | 1 |
| 2 | 7.238937 | 65,536 → 32,768 | 0 | 1 |
| 3 | 7.594584 | 65,536 → 32,768 | 0 | 1 |

All three drivers recorded step 1, one forward and identical losses.
All four uncorrected runs at 65,536 emitted the scheduler warning.
The corrected runs and the successful single-pass controls recorded
identical learning rates, scaler states, model parameters, running
statistics and momentum. All 19 batch-normalization counters were 1.
The extra backward passes raised the measured peak from 550,483,968
to 579,369,472 allocated bytes, about 27.55 MiB on this batch.

The [seven uncorrected controls](https://github.com/oojBuffalo/alpha-games/blob/dfffa92cf7aa0d7dc20fd7c60a82918c25e1f9ab/docs/bench/actor-hardware.md#skipped-optimizer-calls)
also show why a warning check alone is inadequate. All seven runs
lost an SGD update. The cap-2 run lost it on its second batch,
after the scheduler had already seen a successful first call.

## Full-board sweep

All seven independent launches on `3d2ea19` stopped cleanly after
2,482 games in total. The [selection record](amp-leaf-batch.md)
contains unrounded rates, the batch histograms and root comparisons.
Each row below covers 200 completions between the two counts.
Both clocks use the same games. The learner column shows the step counters at the
two boundaries. The last three columns cover the entire launch.

| Leaves | Counts | Actor games/h | Monotonic games/h | Learner | End step | Scale reductions | Updates since reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 125–325 | 445.04 | 434.54 | 491–492 | 493 | 1 | 493 |
| 2 | 127–327 | 942.40 | 918.80 | 247–248 | 249 | 2 | 249 |
| 4 | 131–331 | 1,387.72 | 1,355.13 | 159–160 | 161 | 1 | 161 |
| 8 | 129–329 | 2,386.20 | 2,330.72 | 93–94 | 95 | 1 | 95 |
| 16 | 128–328 | 3,496.74 | 3,404.33 | 61–62 | 63 | 2 | 63 |
| 32 | 127–327 | 4,523.62 | 4,411.39 | 55–56 | 57 | 1 | 57 |
| 64 | 123–323 | 5,042.85 | 4,904.99 | 45–46 | 47 | 1 | 47 |

The smallest cap reaching 95% of 5,042.85 games per GPU-hour was
**64**. The [independent clock](amp-leaf-clocks.json) selected **64**.
The longest detection delay at a window boundary was
7.90 ms. The largest difference between durations was
2.734% of the monotonic span. On the Mac, recomputing all seven
config hashes, rates and selections agreed with WSL. The selected
cap matched the serial move on 42 of 50 fixed positions.
This check measures search agreement only.

The [checkpoint audit](amp-learner-audit.json) covers all published
versions and the final resume state for each cap. The seven runs
recorded 1,165 learner steps in total. All 19 batch-normalization
counters matched the step count. All nine scale reductions occurred
before the first successful update of their respective runs. Each final
streak equals the full step counter. The longest run was 493 steps,
below the 2,000-step scale growth interval. A later overflow would
have reset the streak. The [optimizer test](#first-optimizer-step-on-the-4060-ti)
counts calls directly during recovery.

### Selected profile

The [combined branch](https://github.com/oojBuffalo/alpha-games/commit/c6ec21fe1c6c12e8353a39e2268438552aa69fb4)
carries the same executable trees as the sweep. Its extra files
record the contributing experiments. The selected full-board config
hash is `adc196d6ceb2795bebfffd3f95983c77ca867ea42ae24a4aa3f463deebc31f6d`.
Use this config for the independent 5,200-game launch. Keep both
the [prior sweep](anchor-leaf-batch.md) and the [prior acceptance](anchor-throughput.md)
as evidence for the December 14 build.
