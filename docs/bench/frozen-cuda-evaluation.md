# Frozen checkpoint evaluation on CUDA

The harness captures the fixed batch-one forward of a published network
once, then replays it with a fresh input for each leaf. Each process owns
its networks, inputs, outputs and graphs. Capture takes place in an idle
worker on a side stream following the [PyTorch capture rules](https://docs.pytorch.org/docs/2.12/notes/cuda.html#constraints).
The evaluator gathers the current legal logits outside capture, under
the same lock as replay. Returned values and logits are Python numbers.
Only a frozen CUDA checkpoint opts in. Training and CPU evaluation keep
their existing inference paths.

## Comparison with eager inference

On 2026-12-17 UTC, compare the two October members on the target GPU.
Both paths use the same plane conversion. Use a uniform walk with Python
seed 4096, restarting at terminal positions. Compare all 50 states on
each member, then search indices 0, 10 and 20 with both uniform and
learned priors. Use a fresh tree, S = 512 and no root noise.

Every network value and legal logit matched exactly. Every action,
visit count and action value agreed on all three alternating repeats.
Each time below is the median for six searches, with CUDA synchronized
before and after timing. The [original observations](frozen-cuda-probe.json)
include the individual times and checkpoint hashes.

| Member | Eager, s | Replay, s | Speedup | Load and capture, s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 13.602 | 3.347 | 4.06× | 0.096 |
| 2 | 12.444 | 3.730 | 3.34× | 0.080 |

The synchronized searches exclude setup. Loading each additional frozen
evaluator increased live tensor allocation by 18,378,240 bytes while
the eager network was still resident. The execution benchmark
includes setup and opponents.

## Execution and decisions set before the grid

Use the same [October checkpoints and 13 matchups](https://github.com/oojBuffalo/alpha-games/blob/968931b7859439657668c6b2616c2ebe9561d33f/docs/bench/anchor-evaluation.md)
with evaluation seed 271828. Keep the production budget S = 512, all four
network-free opponents and the historical matchup. Use the 16 GB RTX
4060 Ti, i7-8700K and PyTorch 2.13.0+cu130 on WSL. Set `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 1.

1. Compare complete play against the previous measured version
   `4393346` before timing. Use one CUDA worker and one torch thread.
   Play one mirrored pair in every cell. Require identical seeds,
   openings, moves, scores and utilities. Confirm terminal scores by
   applying the chosen moves again. Exclude this instrumented comparison
   from sizing.
2. Run one clean trial per execution. For 1, 2, then 4 workers, try
   1 then 2 intra-op threads each, CPU then CUDA at each combination.
   Use `cmd_bench` with the unrounded result object. Its CLI equivalent is
   `python3 scripts/run_eval.py "$CONFIG" --bench --bench-pairs 1 --workers "$W" --torch-threads "$T"`.
   In each copy of `configs/m4_eval.json`, set `run_dir` to the reference
   directory and `device` to `cpu` or `cuda`. Keep all other fields fixed.
   Time all 26 games, including checkpoint loading and graph capture.
   Check the two weights, configuration, run record and learner metrics
   hashes before and after every trial.
3. Compare 624 games at each unrounded rate against 1.128393 hours
   using the exact cadence in the reference run. Also report the rate
   required by later members with 720 games. Do not equate a projection
   with measured production lag.
4. Start the [paired preflight](https://github.com/oojBuffalo/alpha-games/blob/c25d5ae0c81d51097816403d8203f33a44d77c5b/docs/bench/m5_5-runbook.md)
   with the fastest CUDA setting. If necessary, try the other feasible
   settings by descending rate. Break ties by fewer workers, then fewer
   threads, then CPU. Stop at the first execution that passes both tests
   or after exhausting those settings. Even if sizing falls short across
   the grid, keep the fastest CUDA comparison to measure contention.
   Keep the immutable batch-32 training snapshot from the prior comparison,
   seed 4096, 50 fresh warm-up games, 200 measured games and the strict
   5% limit. Set the number of pairs per cell to 1,375 seconds divided
   by the isolated trial time, rounded up and capped at 24. This reserves
   a target of 2.5 times a 550-second training run for continuous play.
   Increase the pair count if necessary to cover the complete window.
   Only replace an invalid attempt, always with a whole new OFF/ON pair.
   Preserve every valid result.

These checks concern operational settings. The scoring protocol still
requires all 24 pairs per cell. No measurement here authorizes production
under a different device or a different worker or thread count.

## Reconstructing the validation build

The validation checkout contains the following commits. Start with the
rollout branch and merge the other heads with Git's default merge strategy.
The checks and benchmarks use the same source on the Mac and WSL.

| Change | Source |
| --- | --- |
| Rules, training acceptance and UCT | [`dfa16b9`](https://github.com/oojBuffalo/alpha-games/commit/dfa16b9d6fe07092dac51b1151d8e435c3ba2cca) |
| Evidence validation | [`c7f1811`](https://github.com/oojBuffalo/alpha-games/commit/c7f181164ec9d47b496f2d5bbccef0fcf44f5be8) |
| Preflight command | [`c25d5ae`](https://github.com/oojBuffalo/alpha-games/commit/c25d5ae0c81d51097816403d8203f33a44d77c5b) |
| Bounded checkpoint retention | [`e8ec1ad`](https://github.com/oojBuffalo/alpha-games/commit/e8ec1ada56b691f5f28ac879afedbeea2b81205d) |
| Elo fitting | [`81bc020`](https://github.com/oojBuffalo/alpha-games/commit/81bc020a7aec57af8b60320cfc6faa7c7de71c88) |
| Selection | [`c582a1c`](https://github.com/oojBuffalo/alpha-games/commit/c582a1c69900d9279a652dd185543540a2dd278a) |
| Checkpoint plane conversion and graph replay | [`a9297b3`](https://github.com/oojBuffalo/alpha-games/commit/a9297b32de239fb19320238629dab101cd5c26f6) |

Check the executable tree IDs with
`git rev-parse HEAD:core HEAD:games HEAD:scripts HEAD:configs` in order.

```text
072d750dbe9bbc74be9f42354824878959b938dc
a1049125113a2dc4a7012668de6270ce9585c643
a467a8952717147d40a2841e5d3a5932c3cfe638
48791e1caed3cbd0ad9625d256e0dcbfa965210d
```

## Complete games under both builds

The combined validation build `c16bf4f` passed Ruff and formatting.
The Mac ran 2,191 tests with five skips and the RTX host ran 2,192
with four skips. Together the two runs exercised all 2,196 tests.

With one CUDA worker and one torch thread, `4393346` and `c16bf4f`
agreed on all 13 pair seeds, both openings of each pair, every agent,
mover and action across 731 plies, and all 26 terminal utility vectors.
An independent replay through the cell-grid oracle verified every
choice was legal, including 74 consecutive moves by the same player.
It also checked the mirrored start squares, final scores and pair
points. The replay derived each pair seed from the scheduled cell
identity, evaluation seed 271828 and pair index 0.

The [replay record](frozen-cuda-replay.json) lists action IDs in play
order, scores and utilities in seat order, and pair seeds as decimal
strings to preserve 64-bit precision. In each pair the candidate moves
first in game one and second in game two. Each time array follows the
build order at the top of the file. The pair times cover `play_pairs`.
The full instrumented benchmarks took 776.646 and 197.715 seconds,
including setup and replay checks. These observations compare all
combined changes. The independent grid below supplies the sizing rates.

## Isolated execution grid

The [12 unrounded results](frozen-cuda-grid.json) cover 312 complete games.
Each clean process ran one pair per cell at S = 512. Times include
loading the checkpoints and, on CUDA, capturing the graphs. Projecting
from each 26-game sample to all 24 pairs per cell, member 2 needs
553.00 games/hour to finish 624 games in 1.128393 hours.
The 720-game members need 638.08 games/hour at that cadence.

| Device, workers × threads | Elapsed, s | Games/hour | 624 games, h | 720 games, h | Member 2 feasible |
| --- | ---: | ---: | ---: | ---: | --- |
| CPU 1 × 1 | 1437.640 | 65.11 | 9.584 | 11.059 | No |
| CUDA 1 × 1 | 200.903 | 465.90 | 1.339 | 1.545 | No |
| CPU 1 × 2 | 1058.311 | 88.44 | 7.055 | 8.141 | No |
| CUDA 1 × 2 | 197.956 | 472.83 | 1.320 | 1.523 | No |
| CPU 2 × 1 | 764.761 | 122.39 | 5.098 | 5.883 | No |
| CUDA 2 × 1 | 117.547 | 796.28 | 0.784 | 0.904 | Yes |
| CPU 2 × 2 | 599.483 | 156.13 | 3.997 | 4.611 | No |
| CUDA 2 × 2 | 119.672 | 782.14 | 0.798 | 0.921 | Yes |
| CPU 4 × 1 | 574.277 | 162.99 | 3.829 | 4.418 | No |
| CUDA 4 × 1 | 84.448 | 1108.37 | 0.563 | 0.650 | Yes |
| CPU 4 × 2 | 522.127 | 179.27 | 3.481 | 4.016 | No |
| CUDA 4 × 2 | 83.133 | 1125.90 | 0.554 | 0.639 | Yes |

Four settings met the reference cadence for member 2, all on CUDA.
At 1,125.90 games/hour the fastest execution, four workers and two
threads each, projects to 33.25 minutes for member 2.

The same four settings would also fit 720 games at a constant game
rate. The actual schedule has 576 games for member 1, 624 for
member 2, 672 each for members 3–9 and 720 each for members 10–30.
The 21,024 games include a changing mix of opponents. In the
single-worker replay, the historical pair took 27.71 seconds against
a mean of 15.15 across all 13 pairs. These projections omit that mix
change, GPU contention and changes to the training cadence.

The paired test order from unrounded rates is CUDA 4 × 2, 4 × 1,
2 × 1 and 2 × 2, stopping at the first pass.

## Training with evaluation active

Each trial ran training alone, then repeated it with evaluation active
from an independent copy of the same snapshot. The starting counts
were 16 games and 14 learner steps. The measurement covered 200 games after 50
new completions, from count 66 through count 266. Each rate is 720,000
divided by the monotonic elapsed seconds. A loss strictly above 5%
breaches §9 pin 11. The two step counts are changes within those windows.

| Evaluation | OFF games/GPU-h | ON games/GPU-h | Slowdown | Steps OFF / ON | Verdict | Evidence |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| CUDA 4 × 2 | 1907.46 | 1395.68 | 26.83% | 58 / 58 | Breach | [Windows](frozen-cuda-w4-t2.json) |
| CUDA 4 × 1 | 1919.30 | 1404.34 | 26.83% | 56 / 58 | Breach | [Windows](frozen-cuda-w4-t1.json) |
| CUDA 2 × 1 | 1870.58 | 1656.49 | 11.45% | 59 / 59 | Breach | [Windows](frozen-cuda-w2-t1.json) |
| CUDA 2 × 2 | 1903.31 | 1672.42 | 12.13% | 55 / 59 | Breach | [Windows](frozen-cuda-w2-t2.json) |

### Independent checks

The wall-clock cross-check uses the timestamps of the same completions
in all four actor logs. For an evaluation call covering [A, B] with
measured play duration D, B − D is the latest possible start and A + D
the earliest possible end. The margins below use those bounds. Each
evaluation game count covers the complete benchmark call, including
play outside the measured training window.

| Evaluation | OFF wall games/h | ON wall games/h | Eval games | Before, s | After, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA 4 × 2 | 1939.11 | 1421.49 | 442 | 129.864 | 798.660 |
| CUDA 4 × 1 | 1954.12 | 1431.83 | 442 | 131.040 | 794.516 |
| CUDA 2 × 1 | 1907.30 | 1689.48 | 312 | 113.377 | 911.239 |
| CUDA 2 × 2 | 1938.45 | 1707.52 | 312 | 112.797 | 922.168 |

The largest boundary detection delay was 5.104 ms. The actor clock
reported shorter spans by up to 2.056% of the monotonic span. The independent audit matched every boundary
to its learner counter and durable actor record and checked the closed
training segments, AMP state and original input hashes. Recomputing
each verdict from its JSON on the Mac gave the same result.

The actor timestamps imply losses of 26.69%, 26.73%, 11.42% and
11.91% respectively. Both clocks agree on all four verdicts.
Monotonic time determines the paired result.

### Decision

All four executions that could fit the October member 2 cadence
exceeded the 5% throughput limit during concurrent training. The
smallest measured loss was 11.45% with two CUDA workers and one
thread each. A single worker missed the cadence in the isolated grid.
This build therefore has no qualifying execution for the production
run. The 1,508 evaluation games in the four matched trials measure
contention only. They count toward neither the official scores nor a
lag observation. These results predate the incremental UCT rollout,
placement list and actor input changes.
