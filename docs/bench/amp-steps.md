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
