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

## CUDA actor control

The combined build passed 2,205 tests on the Mac and 2,206 on WSL.
The five CUDA-only and four CPU-only skips were complementary. Ruff
and formatting passed on both hosts. The RTX checks used PyTorch
2.13.0+cu130 on the NVIDIA GeForce RTX 4060 Ti.

[Per-game measurements](actor-cuda-games.json) list the original and
updated times in that order. Each pair used the same model in evaluation
mode with CUDA autocast. Only the batched conversion function changed.
We synchronized before and after each game and alternated which function
ran first. The 127 values and legal logit maps from the seven
batch sizes matched exactly.

| Game index | Moves | Stored | Skips | Simulations | Forwards | Original, s | Updated, s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 26 | 8 | 2 | 3712 | 111 | 5.552 | 2.622 |
| 1 | 23 | 10 | 2 | 3904 | 119 | 6.717 | 3.237 |
| 2 | 27 | 8 | 1 | 3776 | 114 | 6.761 | 3.617 |
| 3 | 27 | 10 | 0 | 4160 | 127 | 6.929 | 3.472 |
| 4 | 24 | 5 | 3 | 3008 | 87 | 5.343 | 2.983 |
| 5 | 27 | 7 | 1 | 3584 | 104 | 6.005 | 2.973 |
| 6 | 28 | 6 | 0 | 3456 | 111 | 6.173 | 3.284 |
| 7 | 28 | 8 | 2 | 3840 | 114 | 6.866 | 3.439 |
| Total | 210 | 62 | 11 | 29,440 | 887 | 50.345 | 25.626 |

All eight game records matched including every move, stored sample,
terminal result and the 887 batch lengths covering 26,923 leaves.
The updated single actor took 49.10% less time. These games excluded
learner work, disk writes and contention among actors. The sweep
measures the complete loop separately.

## Seven training controls on the earlier learner

The [complete sweep](actor-leaf-batch.md) used `b0695d1`. All seven
fresh launches stopped cleanly. The actors finished 2,483 games, including
games already in flight at the stop. In each row the two counts mark
the start and end of the 200-game interval. Both rates use those same
completions. The learner column gives the counters at those same boundaries.
The last three columns refer to the entire launch.

| Leaves | Counts | Actor games/h | Monotonic games/h | Learner | End counter | Scale reductions | Updates since reduction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 125–325 | 460.05 | 450.66 | 502–503 | 504 | 1 | 503 |
| 2 | 127–327 | 918.11 | 898.03 | 251–252 | 253 | 1 | 251 |
| 4 | 130–330 | 1627.36 | 1591.18 | 142–143 | 144 | 1 | 143 |
| 8 | 130–330 | 2375.55 | 2326.00 | 95–96 | 97 | 1 | 96 |
| 16 | 129–329 | 3582.56 | 3507.00 | 63–64 | 65 | 1 | 64 |
| 32 | 127–327 | 4631.92 | 4526.16 | 51–51 | 52 | 1 | 51 |
| 64 | 123–323 | 5111.52 | 5006.02 | 45–46 | 47 | 1 | 46 |

The 95% cutoff for this sweep was 4,855.94 games per GPU-hour. Only 64 leaves
met it. The [independent clock](actor-leaf-clocks.json) selected 64 as
well. It observed each game record on arrival, with at most
8.43 ms delay at the boundaries. The largest absolute difference
between the two durations was 2.283% of the monotonic interval.
Recomputing the seven config hashes, exact rates and selections on
the Mac agreed with the GPU host. The selected cap matched the
serial move on 42 of 50 fixed positions. This diagnostic does not
measure playing strength.

### Skipped optimizer calls

A warning during the first launch led to a [checkpoint audit](actor-learner-audit.json).
Every initial scaler used 65,536. It halved once in each launch and
none ran long enough for growth at 2,000 consecutive updates. All 19
batch-normalization counters matched the forward count in each saved
checkpoint. The learner had counted 1,162 forward passes as steps across
seven runs, including seven calls where the scaler skipped SGD.

The streak of successful updates after the reduction locates the
skipped call at the first batch in six runs and the second batch at
cap 2. The cap-2 job gave no first-step warning. Its first member
shows 198 consecutive successes at counter 200. No optimizer skip
fell inside the timed windows. With zero or one timed learner step
these windows say little about steady training or publish cadence.

Preserve all seven runs and leave the production config unchanged
here. The [updated plan](https://github.com/oojBuffalo/alpha-games/blob/de1df6f4aa9f67b094c551ac422ae8e858bd658f/docs/bench/amp-steps.md#validation-plan-recorded-before-the-corrected-runs)
moves batch selection, independent acceptance, cadence measurement
and evaluation preflight to fresh runs with the corrected learner.
