# Blokus move generation and actor inputs on the RTX 4060 Ti

## Plan recorded before measurement

The [move lists](https://github.com/oojBuffalo/alpha-games/blob/9280355300859d446a55065077272d097f6a7c74/docs/bench/blokus-legality.md#enumerating-the-placement-masks)
affect evaluation and self-play. The [rollout change](https://github.com/oojBuffalo/alpha-games/blob/9280355300859d446a55065077272d097f6a7c74/docs/bench/blokus-legality.md#incremental-uniform-rollouts)
also affects the fixed UCT opponent. The [actor input change](actor-plane-input.md)
reuses repeated plane references within each member of a batch.
Keep the original [M5 selection rule](https://github.com/oojBuffalo/alpha-games/blob/9280355300859d446a55065077272d097f6a7c74/docs/bench/m5-leaf-batch.md#protocol-fixed-before-measurement)
and [§9 throughput test](../../metadocs/blokus-duo-az-design-v0_5.md).
Use the same 16 GB RTX 4060 Ti and i7-8700K under WSL. Set
`OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1.

### Source

Start from the [frozen evaluation build](https://github.com/oojBuffalo/alpha-games/blob/43e46881f53cde642bb66fe61bcd882967ae2f29/docs/bench/frozen-cuda-evaluation.md#reconstructing-the-validation-build).
Merge the [earlier evidence](https://github.com/oojBuffalo/alpha-games/commit/968931b7859439657668c6b2616c2ebe9561d33f),
[comparison protocol](https://github.com/oojBuffalo/alpha-games/commit/43e46881f53cde642bb66fe61bcd882967ae2f29)
and [placement lists](https://github.com/oojBuffalo/alpha-games/commit/9280355300859d446a55065077272d097f6a7c74).
The last commit includes [incremental UCT](https://github.com/oojBuffalo/alpha-games/commit/f0a91a0520d90226a35495e9000338c68bae41a3).
This local merge is `373ba15`. Add the [actor input change](https://github.com/oojBuffalo/alpha-games/commit/686c80abb2a14e51354210680294722c2a6736ca)
for the training build `b0695d1`. Verify executable tree IDs with
`git rev-parse HEAD:core HEAD:games HEAD:scripts HEAD:configs`.

```text
cdd73302b134c589201376bec0455e1591de97d4
1369a4268a5875891ca7a74e1520431b744a4fc2
a467a8952717147d40a2841e5d3a5932c3cfe638
48791e1caed3cbd0ad9625d256e0dcbfa965210d
```

### Training

1. Check the combined suite on the Mac and GPU host. Compare the
   original and new batch conversion with identical D5 weights on CUDA
   with actor AMP. Use torch seed 4098 and the positions from the
   [Mac control](actor-plane-input.md#complete-games-on-the-mac).
   Verify predictions at batch sizes 1 through 64 in powers of two and
   complete game records for game indices 0 through 7 at leaf cap 32.
   Alternate which evaluator runs first. These games exclude the learner.
2. Run the seven original leaf caps in ascending order, from 1 through
   64 in powers of two. Each point uses a new
   training directory and a bounded 350-game stop. Keep the four
   actors, seed 4096, full D5 network, D6 schedule and D12 storage.
   Repeat an incomplete point in a new directory with more games. Preserve every valid
   point. No sweep point counts as independent acceptance.
3. Recompute the winning cap from all seven exact rates. Use the
   smallest cap reaching at least 95% of the highest rate. Observe
   completed games and learner updates with a separate monotonic clock
   and match the same boundaries after shutdown. The actor timestamps
   remain the registered clock for selection and the 450 games/hour floor.
4. For a batched winner, use a fresh 5,200-game bounded run at that cap.
   Keep the M5 measurement window fixed at the next 200 games after both 50
   completions and 1,024 stored positions. Check the stopped directory
   with `scripts/run_selfplay.py --verify-spike` and
   `scripts/report_m5_throughput.py`.
5. Separately, report the times and counters at every publish.
   Exclude the seeded initial version when estimating the observed
   publish interval. Divide elapsed time between the first and last
   training publishes by the number of gaps. Check the same markers
   with the monotonic clock. A run with fewer than two members has no
   observed interval. Check the game count, dropped tiers and pinned
   model versions against the shards. Keep this directory separate from
   production. The long window measures pacing with evaluation idle and
   cannot satisfy the paired test or establish production lag.

### Evaluation

Before any new hardware sizing, replay all 13 reference cells with the
prescribed evaluation seed 271828, S = 512 and one mirrored pair per
cell. Require identical moves and results against the earlier recorded
games, with independent checks of legality, openings and scores. Run
the isolated grid and paired preflight on the same executable version.
If the new sweep selects a different batch, create a matching fresh
restore snapshot at that batch before testing contention.
Record the exact evaluation tree if changing the frozen inference path.
Retain the [reference order, coverage checks and stopping rule](https://github.com/oojBuffalo/alpha-games/blob/43e46881f53cde642bb66fe61bcd882967ae2f29/docs/bench/frozen-cuda-evaluation.md#execution-and-decisions-set-before-the-grid).
Report the October reference comparison and the implications of the
new observed cadence separately. A throughput pass applies only to
the training profile, device, worker and thread counts tested.
