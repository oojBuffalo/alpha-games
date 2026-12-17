# Reading frozen CUDA results in one transfer

## Scope

Use the same frozen FP32 graph as the [previous build](frozen-cuda-evaluation.md).
A search leaf needs the value and an ordered list of raw legal logits.
The previous worker waited for a scalar read before it queued the legal
gather. Upload the legal IDs before replay and read one flat vector
afterward. One element holds the value and the remaining elements
follow the caller's legal action order. Preserve all filtered openings.
An empty list still returns the value. The input and legal IDs stay
alive through the read. Only the frozen CUDA path changes.

## Exploratory measurement

On the same RTX 4060 Ti, use the two October checkpoints on the combined
build `c16bf4f` with one torch thread. Compare four implementations in
rotating order over four repeats per checkpoint. Check 50 nonterminal
states from uniform random play (seed 4096), then a restricted opening.
Compare the value and all legal logits exactly against eager inference.
Each timing covers six fresh 512-simulation searches at state indices
0, 10 and 20, with uniform and network priors. Verify the chosen move,
visit counts and action values against the original graph path for
every repeat. Synchronize CUDA before and after each group.

The [record](frozen-read-probe.json) contains seconds in run order for
each method, medians, chosen moves and checkpoint hashes. The alternatives
included pinned host staging and a fixed-size transfer inside a graph.
These were exploratory implementations only. The one-read variant
kept variable-length inputs and had the lowest median for both members.

| Member | Prior graph, s | One read, s | Reduction |
| ---: | ---: | ---: | ---: |
| 1 | 2.886 | 2.618 | 9.29% |
| 2 | 3.318 | 3.026 | 8.80% |

Both members passed every exact comparison. These short search timings
exclude capture and serve only to select the implementation for testing.

## Full-match checks set before sizing

Run the combined build with the [actor measurement plan](https://github.com/oojBuffalo/alpha-games/blob/c74b77bcdb842d620145368e251f2eff1b6d4d6b/docs/bench/actor-hardware.md).
Use the same 13 mirrored reference pairs and require the recorded
actions, scores and seeds to match. Exercise the new path on both
checkpoint architectures in the CUDA regression suite. Keep the
execution grid, trial order, coverage rule and 5% limit from the
[previous plan](frozen-cuda-evaluation.md#execution-and-decisions-set-before-the-grid).
Record both the October sizing comparison and the new publish interval.
A successful short search alone cannot qualify production.

### Validation source

Start with `b0695d1`, the [actor comparison build](https://github.com/oojBuffalo/alpha-games/blob/c74b77bcdb842d620145368e251f2eff1b6d4d6b/docs/bench/actor-hardware.md#source).
Merge [the transfer change](https://github.com/oojBuffalo/alpha-games/commit/ff4f81b08832139855c54e9c3b1a2c03bda0dfb7),
which includes [the four previous training comparisons](https://github.com/oojBuffalo/alpha-games/blob/1e16964a020ad85074f7541b93d186e6388bc175/docs/bench/frozen-cuda-evaluation.md#training-with-evaluation-active).
In this combined build (`2434e69`), only the captured network path
differs from the actor build in the executable trees. Verify with
`git rev-parse HEAD:core HEAD:games HEAD:scripts HEAD:configs`.

```text
dd37e85f299e920fc60c7ef0bf783be0355cb8c7
1369a4268a5875891ca7a74e1520431b744a4fc2
a467a8952717147d40a2841e5d3a5932c3cfe638
48791e1caed3cbd0ad9625d256e0dcbfa965210d
```

The branch passed 2,047 Mac tests with seven CUDA skips. On the RTX
host all 126 evaluator and evaluation-agent tests passed on the
combined build. For each of the two head layouts, the regression
tests counted one read of length 1 + the legal count for reversed,
single, empty and full action lists. A separate scalar read would
fail the test. The CUDA replay results agreed with eager evaluation
for two distinct checkpoints per layout.

## Full-board replay after the learner fix

We ran the [corrected plan](https://github.com/oojBuffalo/alpha-games/blob/de1df6f4aa9f67b094c551ac422ae8e858bd658f/docs/bench/amp-steps.md#validation-plan-recorded-before-the-corrected-runs)
on [the combined build](https://github.com/oojBuffalo/alpha-games/commit/4f12e195397af154e5b441d769a9e55c460b927c).
The learner now counts completed optimizer updates. A new sweep selected
a training leaf batch of 64. The frozen worker still performs one fresh
FP32 forward per request. These tests include the single read and exclude
later changes to the UCT opponent and the input representation.

With one CUDA worker and one torch thread, all 13 mirrored pairs matched
the [reference](frozen-cuda-replay.json). All 731 actions, both openings
per pair, the seeds, the utilities and the paired outcomes agreed. The
replay walked every move again and checked both terminal utilities.
The serialized trace retained SHA-256
`a82ad9922c2a60e442b8d0918a99ccf5b08de8faee4002034036c08c0d74f13a`.

The [instrumented run](amp-eval-replay.json) took 142.10 seconds.
The 364 network decisions used 111,665 forwards and 22,457,378
legal logits. The evaluator used 83.17 seconds, including 15.18 in
tensor conversion. The 97 UCT decisions used 26.81 seconds and
the mobility agent used 3.91. The nested times overlap. The trials
below ran without these timers.

## Sizing against both publication rates

The [unrounded grid](amp-eval-grid.json) used the original two
October members, seed 271828, S = 512 and one mirrored pair in
each of the 13 cells. Each row covers all 26 games, including model
loads. Worker startup precedes the benchmark clock. The production
protocol still requires 24 pairs per cell.

The reference criterion compares 624 games with the observed October
interval of 1.128393 hours. At that interval, 624 games need 553.00
games/hour and 720 need 638.08. The
[corrected training run](https://github.com/oojBuffalo/alpha-games/blob/690f72eba3dec837eba80bb48fc3084231db0b86/docs/bench/amp-acceptance.md#observed-publish-interval)
averaged 0.304006 hours per publish over two intervals. At that rate,
624 games need 2,052.59 games/hour and 720 need 2,368.37. The 720-game
column extends the observed game cost to 15 cells. It does not measure
the extra historical opponents. Neither comparison measures actual lag.

| Device | Workers | Threads | Seconds | Games/h | Hours for 624 | Hours for 720 | October test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CPU | 1 | 1 | 1436.97 | 65.14 | 9.580 | 11.054 | Fail |
| CUDA | 1 | 1 | 140.04 | 668.38 | 0.934 | 1.077 | Pass |
| CPU | 1 | 2 | 1035.37 | 90.40 | 6.902 | 7.964 | Fail |
| CUDA | 1 | 2 | 144.51 | 647.70 | 0.963 | 1.112 | Pass |
| CPU | 2 | 1 | 750.30 | 124.75 | 5.002 | 5.772 | Fail |
| CUDA | 2 | 1 | 79.52 | 1177.10 | 0.530 | 0.612 | Pass |
| CPU | 2 | 2 | 581.83 | 160.87 | 3.879 | 4.476 | Fail |
| CUDA | 2 | 2 | 77.08 | 1214.34 | 0.514 | 0.593 | Pass |
| CPU | 4 | 1 | 531.95 | 175.96 | 3.546 | 4.092 | Fail |
| CUDA | 4 | 1 | 57.13 | 1638.36 | 0.381 | 0.439 | Pass |
| CPU | 4 | 2 | 455.68 | 205.41 | 3.038 | 3.505 | Fail |
| CUDA | 4 | 2 | 57.49 | 1628.17 | 0.383 | 0.442 | Pass |

The fastest execution was CUDA 4 × 1 at 1,638.36 games/hour.
Six settings met the October criterion. The fastest covered 79.8% of the
624-game demand and 69.2% of the 720-game demand at the new cadence.

These 312 games used one mirrored pair per matchup per setting. Each
rate is 93,600 divided by elapsed seconds. Even with no training load
the fastest trial took 57.13 seconds. The corresponding budgets at
the new pace are 45.60 seconds for a 13-cell workload and 39.52 seconds
for the same sample at the rate needed for 15 cells.

### Paired comparison order

Use the [paired command](https://github.com/oojBuffalo/alpha-games/blob/690f72eba3dec837eba80bb48fc3084231db0b86/docs/bench/m5_5-runbook.md) with the
[fresh snapshot](amp-eval-restore.json) at leaf batch 64. The corrected
learner took four optimizer steps before the snapshot at 16 games.
The SHA-256 of the resolved training configuration, computed by
`core.run_identity.compute_config_hash`, was
`adc196d6ceb2795bebfffd3f95983c77ca867ea42ae24a4aa3f463deebc31f6d`.
The evaluation opponents remain the October reference.

Start with the fastest CUDA setting. Continue in descending order of
unrounded rate among the other settings that met the October criterion.
Break ties by fewer workers, then fewer threads, then CPU. Divide
1,375 seconds by the isolated sample duration, round up and cap at 24
pairs per cell. Stop at the first setting that passes both registered
checks or when the list is exhausted. Keep every valid result. A pass
at the October cadence alone would leave production on hold.

| Device | Workers | Threads | Bench pairs per cell | Planned games |
| --- | ---: | ---: | ---: | ---: |
| CUDA | 4 | 1 | 24 | 624 |
| CUDA | 4 | 2 | 24 | 624 |
| CUDA | 2 | 2 | 18 | 468 |
| CUDA | 2 | 1 | 18 | 468 |
| CUDA | 1 | 1 | 10 | 260 |
| CUDA | 1 | 2 | 10 | 260 |

## Training with evaluation active

Each trial ran training alone, then repeated it with evaluation active
from an independent copy of the same snapshot. The starting counts
were 16 games and 4 learner steps. We timed 200 games after 50 new
completions, from count 66 through count 266. Each rate is 720,000
divided by the monotonic elapsed seconds. A loss strictly above 5%
breaches §9 pin 11. The two step counts are changes within those windows.

| Evaluation | OFF games/GPU-h | ON games/GPU-h | Slowdown | Steps OFF / ON | Verdict | Evidence |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| CUDA 4 × 1 | 4844.51 | 3169.13 | 34.58% | 21 / 21 | Breach | [Windows](amp-cuda-w4-t1.json) |
| CUDA 4 × 2 | 4947.30 | 3127.12 | 36.79% | 20 / 22 | Breach | [Windows](amp-cuda-w4-t2.json) |
| CUDA 2 × 2 | 4874.76 | 4148.14 | 14.91% | 23 / 20 | Breach | [Windows](amp-cuda-w2-t2.json) |
| CUDA 2 × 1 | 4852.40 | 4087.58 | 15.76% | 22 / 21 | Breach | [Windows](amp-cuda-w2-t1.json) |
| CUDA 1 × 1 | 4849.78 | 4480.25 | 7.62% | 22 / 21 | Breach | [Windows](amp-cuda-w1-t1.json) |
| CUDA 1 × 2 | 4800.68 | 4504.05 | 6.18% | 20 / 23 | Breach | [Windows](amp-cuda-w1-t2.json) |

### Independent checks

The wall-clock cross-check uses the timestamps of the same completions
across the four actor logs. For an evaluation call covering [A, B] with
measured play duration D, B − D is the latest possible start and A + D
the earliest possible end. The margins below use those bounds. Each
evaluation game count covers the complete benchmark call, including
play outside the measured training window.

| Evaluation | OFF wall games/h | ON wall games/h | Eval games | Before, s | After, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA 4 × 1 | 4993.33 | 3261.36 | 624 | 51.077 | 1130.882 |
| CUDA 4 × 2 | 5076.24 | 3217.78 | 624 | 51.335 | 1125.438 |
| CUDA 2 × 2 | 5040.21 | 4263.94 | 468 | 44.465 | 1233.091 |
| CUDA 2 × 1 | 5012.59 | 4201.46 | 468 | 44.610 | 1223.469 |
| CUDA 1 × 1 | 5013.00 | 4620.95 | 260 | 44.008 | 1260.064 |
| CUDA 1 × 2 | 4931.43 | 4649.13 | 260 | 44.609 | 1261.132 |

The largest boundary detection delay was 27.907 ms. Clock spans
differed by at most 3.28277%. This difference does not enter the
verdict. The independent audit matched every boundary
to its learner counter and durable actor record and checked the closed
training segments, AMP state and original input hashes. Recomputing
each verdict from its JSON on the Mac gave the same result.

### Decision

All six settings that met the October timing target exceeded the
5% training slowdown limit.
CUDA 1 × 2 came closest at 6.18%. This concludes the registered
comparisons for this build.

The trials played 2,704 evaluation games in all, separate from the
312 games in the sizing grid. The evaluator continued after each
training window to finish its assigned pairs. Its complete call
duration includes that extra play. Dividing the complete game count
by the shorter training interval would overstate the evaluation rate.

Even without concurrent training the fastest sample reached
1,638.36 games/hour. Holding that rate for the October mix
would take 22.85 minutes to score a 624-game member.
The corrected learner averaged 18.24 minutes between publications.
Later members add games between two search agents. The 720-game
estimate assumes constant cost per game and leaves out report fitting.
The preflight supports neither a production launch nor a claim about
lag across all 30 members.

M5 passed. Keep production on hold. Test independent
searches sharing a frozen forward pass, keeping one outstanding leaf
per search. Compare full-precision values, legal logits, actions,
visits and outcomes against the serial control before repeating sizing
and the paired comparison on a new execution.
