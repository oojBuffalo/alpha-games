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
   games/GPU-hour. Keep the original [selection protocol](m5-leaf-batch.md),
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
