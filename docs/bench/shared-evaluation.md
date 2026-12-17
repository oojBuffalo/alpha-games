# Inference across independent evaluation games

The [current third checkpoint](amp-acceptance.md#timing-on-the-third-trained-checkpoint)
needed 26.85 minutes per 672 games with four CUDA workers. The two
observed training intervals averaged 18.24 minutes. The
[previous comparisons](frozen-read.md#training-with-evaluation-active)
also found more than 5% training slowdown for all six CUDA settings.
Keep the production run on hold while checking a different execution.

## Execution

The opt-in `--pairs-per-worker` count is the maximum number of concurrent
pairs assigned to one worker process. At one, keep the existing
worker pool, including in-process play with one worker. At larger
counts, spawn the requested workers and give each active pair its
own game, opening balancer, agents and communication channel. Use
one Torch thread setting throughout. Keep the parent as the only
owner of the loaded networks and the only evaluation file writer.

Run the existing mirrored pair function with the original cell seed
and absolute pair index. Request one evaluation at a time per game.
At most eight requests for the same network can share a forward.
A small group may repeat its last input to reach the next graph
width. Discard the extra outputs. Never share a choice, value, policy,
visit count or subtree between searches. Bound processing to one
candidate and its selected historical opponents at a time. Each
worker must propagate errors. The parent must detect worker exits,
stop the others and leave unfinished pairs resumable.

The parent may schedule expensive historical pairs together and
overlap one transfer with processing of another independent group.
Finish each group's transfers before reusing its buffers. Write
completed records in the original order within each cell. Recheck
the schedule and prior reports on restart exactly as for ordinary
parallel evaluation.

## Numerical checks

An exploratory check on the RTX 4060 Ti found that simply stacking
inputs changed some values at widths two and four. At eight it also
changed legal logits. Keep the value convolution separate per row
and apply the stem separately at eight. Share the residual trunk.
Use the original spatial policy flattening, the mover's value and
the caller's ordered legal actions. Leave all training paths unchanged.
Use individual forwards for CPU execution and inputs outside the
supported graph format. Keep devices explicit.

Compare the evaluation path against the original single-row FP32
forward. For both October members use the 50-position uniform walk
with seed 4096. Check all legal logits and every value, then visits,
action values and choices in both prior modes at plies 0, 10 and 20
with 512 simulations. Include the restricted opening, unequal legal
counts, partial groups and both buffer slots. Verify complete matches
against the [recorded October games](frozen-cuda-replay.json) and
the [third member](amp-current-pairs.json). Repeat with extra pair
indices. Check every record against the original worker pool.

## Admission to production

Benchmark full launches with actual model loading, graph capture and
pair execution. Measure more than one pair per matchup as well as
the short reference sample. Keep all measured settings, including
any that fail. Include additional historical opponents and reporting
time when judging the available interval.

Use the [paired preflight](m5_5-runbook.md) on a fixed build and
restore before considering production. Carry the measured device,
worker count, thread count and pairs per worker into both the ON arm
and the actual launch. The 5% bound, publication lag checks, 24
mirrored pairs per cell and all other protocol pins remain fixed.

## Shared evaluation preflight

Use the corrected third member, its two historical opponents and the
[original evaluation profile](../../configs/m4_eval.json). Before the
paired comparisons keep the observation rule, measured build, restore,
reference, evaluation seed and Torch settings fixed. Use the
[16-game restore](amp-eval-restore.json) and one intra-op thread.
Run the real evaluator with production S and no scoring writes.

For sizing, start with three workers and eight concurrent pairs per
worker. Also test three by twelve, four by eight and two by sixteen.
Play three pairs per matchup and check all 42 records against the
four-worker control. Include graph capture and all network loads in the
timed interval. Keep the small first-pair sample and report every
setting, including those that are slower. Use an independent invocation
of the uninstrumented CLI before the first simultaneous trial.

Compare a full checkpoint's 672 games against the measured 18.24-minute
interval. Later checkpoints require up to 720 games. Account for the
extra search opponent and the cost of generating a report when judging
headroom. Isolated sizing can rule out a setting. It cannot demonstrate
that training and evaluation fit on the same machine.

Use the [paired command](m5_5-runbook.md) with ten pairs per matchup
on member three for the eligible executions. Start with the fewest
workers that fit the interval, breaking ties by higher throughput. Keep
the same worker count, thread count and pair concurrency from sizing
through launch. If a setting misses the training or evaluation bound,
retain the result and continue in order. Stop at the first setting with
a valid training pass and sustainable evaluation. If monitoring cannot
prove coverage, repeat both arms in a new directory with more pairs.
Do not replace a valid breach. Check training against the strict 5%
limit, then reassess the evaluator's rate during contention. Only an
actual production run can demonstrate the publication lag bound.

## Results on the RTX 4060 Ti

The [measured build](https://github.com/oojBuffalo/alpha-games/commit/00a2d791ad54e2c0e696db21db1e8565573fd581)
used PyTorch 2.13.0+cu130 on the 16 GB card. All four settings
fit the observed interval in the isolated sizing grid. The slowest
missed it on a separate CLI run. All four slowed training by more
than 5% in the paired test. The smallest observed slowdown was 26.68%. **Keep M5.5 production on hold.**

### Equivalence

For each of the two October networks the [checks](shared-execution.json)
covered 50 positions and the restricted opening. Both buffer slots at
each group size from one through eight matched the original FP32
evaluation exactly. Each network had 854 value comparisons and 221,189
legal logit comparisons across the repeated inputs. All eight searches
per member reproduced their actions, visits and action values, including
the opening restriction and both prior modes. Each used 512 simulations.

On the October games the grouped path reproduced all 731 moves of the
26-game control. It needed 38.369 seconds at three workers with eight
pairs each. On the newer third member the 140 pair records agreed
across the ordinary pool and the first ten pairs of every cell in each
trial. That covers 280 games and 7,990 plies.
The compared fields were cell, index, seed,
opening, length and pair score. Only the October check compared the
full move trace.

### Interrupted evaluation

A [Mac restart check](shared-restart.json) used the micro board and
four simulations per move to exercise all 30 members. It used the full
24 pairs per cell and 1,999 bootstrap resamples. We sent an interrupt
to the CLI after the second report at W = 3 and P = 8. All 438 cell
files matched prefixes of their controls, including 600 saved pairs.

After restart at W = 4 and P = 4, the CLI accepted the second report
and appended the remaining 9,912 pairs. All 438 final cell files matched
byte for byte. The curve and verdict matched an independent serial fit.
A further launch with two workers and P = 1 played zero new pairs.
This was a CPU recovery check on a reduced game. Its verdict was
non-authoritative.

### Isolated timing

In the initial pilot three workers at eight pairs per worker took
43.476 seconds for one pair per cell and 99.827 for three. Both used
the third published member and its first two historical opponents.
For the four-worker pool without grouping, the 84-game control took
190.731 seconds before the placement change and 188.521 after it.

The [registered sizing runs](https://github.com/oojBuffalo/alpha-games/blob/b1a5f88e3d9aa4daa8fae986efaf3ac6b912700c/docs/bench/shared-evaluation.md#shared-evaluation-preflight) used 84
games each and one Torch thread. W counts processes and P counts
pairs per process. The original pool uses P = 1.

| W | P | Seconds | Games/hour | Minutes for 672 | Minutes for 720 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 188.521 | 1604.06 | 25.14 | 26.93 |
| 3 | 8 | 101.745 | 2972.13 | 13.57 | 14.54 |
| 3 | 12 | 103.630 | 2918.07 | 13.82 | 14.80 |
| 4 | 8 | 100.409 | 3011.68 | 13.39 | 14.34 |
| 2 | 16 | 136.057 | 2222.60 | 18.14 | 19.44 |

The 720-game column applies the observed average to the larger
schedule. A third historical opponent plays search on both sides.
That can make later games slower. The final
[report fit](parallel-reports.md) also needs time. Do not count the
entire difference to the 18.24-minute interval as spare capacity.

The separate uninstrumented CLI run at two workers and 16 pairs each
reported 2203.1 games/hour and `feasible: False`. That is 18.30
minutes for 672 games at the displayed rate. We kept the paired
measurement as evidence for this borderline setting. It cannot
qualify that setting for production. The longer independent control
at four workers and P = 1 took 620.692 seconds for 280 games.

### Paired training

Each row links to the two measured windows. Restore the
[same snapshot](amp-eval-restore.json) for each arm. Discard 50
self-play games, then time 200 more. The ON run used S = 512. The
actor and learner logs reproduced the boundaries. Each benchmark
covered the training window even after allowing for all call overhead.

The first three-worker launch with 12 concurrent pairs per worker
returned exit 2. All 34 learner steps from 5 through 38 were present.
Step 38 was stamped 181.1 milliseconds after the ON segment ended.
The command wrote no paired windows or verdict. We kept the rejected
logs and repeated both arms from the original snapshot in a new
directory with 12 pairs per matchup (336 games). The other three
settings used ten pairs per matchup (280 games).

| W × P | OFF games/GPU-hour | ON games/GPU-hour | Slowdown | Learner steps OFF / ON | Evaluator games/hour | Pairs completed inside ON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [2 × 16](shared-w2-p16.json) | 5690.17 | 4172.06 | 26.68% | 19 / 17 | 2203.18 | 25 |
| [3 × 8](shared-w3-p8.json) | 5682.64 | 4031.91 | 29.05% | 18 / 19 | 2703.22 | 47 |
| [3 × 12](shared-w3-p12.json) | 5675.65 | 3943.43 | 30.52% | 17 / 17 | 2832.80 | 38 |
| [4 × 8](shared-w4-p8.json) | 5735.49 | 3937.97 | 31.34% | 18 / 18 | 2995.79 | 57 |

Training slowdown uses only the two self-play rates. The evaluator rate
covers the whole benchmark, which continued after the training
window. Pair completions inside ON depend on the mix of opponents and
how much of each pair falls outside the window. Neither column measures
steady concurrent evaluation speed or publication lag. No scored
evaluation namespace was opened.
