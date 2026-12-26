# Evaluation after the actor transfer change

The [transfer checks](actor-transfers.md) tested individual games and
the cost of network calls. The next question is whether the complete
training loop leaves enough time to score a checkpoint. Keep the
[paired comparison](m5_5-runbook.md) and the scoring rules in
[§9](../../metadocs/blokus-duo-az-design-v0_5.md) fixed. Keep M5.5
production on hold during these checks. Before each run, follow
the [GPU host and storage checks](m5_5-runbook.md#before-using-the-gpu-host).

## Training reference

Run the seven registered self-play widths in ascending order on the
16 GB RTX 4060 Ti. Stop each run at 350
completed games plus work in flight. Use the registered 200 games
after warmup to select the smallest width reaching 95% of the fastest
rate. Repeat the calculation on the same game boundaries using the
observing process's monotonic clock. Investigate a disagreement before
continuing.

Use a new run at the selected width and a 5,200-game stop target.
Keep the shared learner, four actors, seed 4096, optimizer, AMP,
replay and 200-step checkpoint schedule. Verify the ordinary M5
acceptance report. Check the source logs, replay files and optimizer
state after shutdown. Report the first publication separately and
measure subsequent intervals on both clocks. Use the mean steady
interval between publication timestamps for sizing. Check the result
again using the monotonic duration. Report both the reference's own
cadence and the new one when the reference comes from an older run.

## Matched execution

Use the same six physical cores with both siblings of a core assigned
together. Train on logical CPUs 0–7 in both arms and evaluate on
8–11. Use one Torch thread, CUDA FP32, S = 512 and evaluation seed
271828. Create a separate short training snapshot with a 12-game
stop target. Require an optimizer step, replay, scaler state and
unchanged source hashes through the tests.

First use the third published checkpoint and two historical opponents
from the [earlier run](amp-acceptance.md#timing-on-the-third-trained-checkpoint).
This fixes the evaluation work across builds, including openings and
the 14 matchups. Keep all 24 mirrored pairs per matchup for scoring.
Use the following smaller samples for timing.

1. Size two workers with twelve pairs per worker and three workers
   with eight pairs per worker. These had the two lowest training
   losses in the [previous comparison](evaluation-service.md#paired-training-comparisons).
   For each, measure three pairs per matchup from a fresh process.
   Require the same 42 records as the ordinary worker pool.
2. Start with two workers. Check ten pairs per matchup against all
   140 ordinary records, including the first 42. Run the full OFF
   then ON comparison at that setting. Retain the result even if
   the isolated projection already misses the new deadline. This
   comparison tests the effect of the actor change on training.
3. If that execution misses the training or capacity requirement,
   repeat with three workers. Use the same snapshot and reference.
   Compare every pair in the common ten-pair sample. Replace both
   arms of an invalid observation in a new directory with two more
   pairs per matchup, up to the configured 24. Retain invalid
   observations and every valid breach. Never repeat a valid pair
   to improve its verdict.

Measure the training loss on the monotonic clock and check the
same two boundaries using actor timestamps. Inspect the learner steps,
CPU assignments and evaluation coverage in the original events.
Report absolute training speeds. The 5% limit applies even when
both arms improve on the earlier build.

## Capacity

Measure at least one mirrored pair in each matchup on the new third
checkpoint. Compare the ordinary pool with whichever grouped setting
played more games per hour in step 1. Favor fewer workers on a tie.
Verify the pair
seeds, openings, lengths and scores on those same weights. Preserve
the original checkpoints and keep all benchmark output outside their
scoring namespaces.

A call that ends after training includes time alone on the GPU.
Count completed pairs during ON to verify progress, but use neither
that partial count nor the whole call as a sustained concurrent rate.
Measure a separate complete three-pair sample on the fixed reference
under continuous self-play at the faster grouped setting. Start after
at least 150 fresh training games, keep training through the last
return and compare all 42 records. Verify training advanced on both
sides of the sample. Use a longer training run if coverage is short.

Before production, require a passing paired result and evidence at the
same setting that scoring fits the measured interval under contention.
Allow for 672 games at the third checkpoint, 720 games with the later
historical opponent and the cost of writing the reports. Confirm a
promising rate on a larger sample. Only a production run can establish
the publication-time lag history.

## Sweep on the installed actor

All seven runs used [the same build](https://github.com/oojBuffalo/alpha-games/commit/a6cff62d29f2c1301d6bf45ae3f2fcc6b33f7dae).
Each started with seed 4096 and its own four actors and learner.
The [registered report](m5-leaf-batch.md) uses the actor timestamps.
The [second clock](transfer-leaf-clocks.json) measures the same
completion boundaries as observed by a separate reader. Both rates
are games per GPU-hour. The first game number in a range is excluded.
The step counts include updates through the end of the window and
exclude updates through its start.

| Leaves | Full run games | Window | Actor rate | Monotonic rate | Steps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 355 | 129–329 | 2,621.75 | 2,543.14 | 1 |
| 2 | 355 | 128–328 | 4,660.25 | 4,517.39 | 1 |
| 4 | 355 | 130–330 | 6,336.28 | 6,106.40 | 6 |
| 8 | 354 | 129–329 | 6,910.43 | 6,721.83 | 9 |
| 16 | 356 | 128–328 | 8,178.03 | 7,900.84 | 14 |
| 32 | 354 | 127–327 | 8,525.77 | 8,234.38 | 16 |
| 64 | 354 | 124–324 | 8,646.54 | 8,340.31 | 16 |

Batch 64 measured 8,646.54 games/GPU-hour on the
registered clock. The 95% cutoff was 8,214.22. The smallest batch
to reach it was **32** at 8,525.77. The monotonic cutoff was
7,923.29. It also selected **32** at 8,234.38.
Use the unrounded rates to repeat the decision.

An independent reader matched the recorded wall and monotonic times
to the original events. It checked the warmup position count, all four
actor histories, learner steps, losses and replay ratio at the end of
each window. The [second verifier](https://github.com/oojBuffalo/alpha-games/commit/6acf27d9bbd19b61ed9812801df90981ce326fd4)
read the stored runs and replay shards in place. The [receipts](transfer-leaf-checks.json)
cover 2,483 completed games, 20,407 stored positions
and 2,432,141 inference batches. File digests matched before and
after verification.

The [preceding sweep](amp-leaf-batch.md) used the previous actor.
The sweep determines the batch size. Use the independent run below
for training speed and publication times.

## Independent training result

The [separate run](m5-throughput.md) passed at batch 32. Use
**11.28 minutes** per member for the new execution and
18.24 minutes for the earlier evaluation reference. The
[publication times](transfer-acceptance.md#publication-intervals) use the
same events on the monotonic clock. The evaluation benchmark reads
the reference configuration and its own publication times. Compare its
observed speed with the new deadline separately.

## Paired results

Both executions exceeded the **5%** training loss limit. Neither
scored fast enough in isolation to match the new publication interval.
Keep M5.5 production on hold.

See [the selected revision](https://github.com/oojBuffalo/alpha-games/commit/4b4ed6e9d4c41f5afcc2b6705571f4878d04b824)
and the [recorded measurements](transfer-measurements.json). The training
snapshot included 19 games and 3 learner steps after draining the
actors. Both executions restored that snapshot for each arm.
All runs used the same 16 GB RTX 4060 Ti.

### Scoring alone

The first two rows compare 42 pairs and 2,393 plies. They selected
three workers for the capacity check. The longer samples cover
140 pairs and 7,990 plies each. Every pair record matched the
ordinary pool on the reference checkpoint, including the seed,
openings, game lengths and score. The records do not contain a
move-by-move trace.

| Workers × pairs per worker | Pairs | Seconds | Games/h | Games/h with startup | Minutes for 672 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 12 | 42 | 120.72 | 2505.07 | 2450.47 | 16.10 |
| 3 × 8 | 42 | 105.19 | 2874.91 | 2799.54 | 14.02 |
| 2 × 12 | 140 | 354.92 | 2840.10 | 2818.57 | 14.20 |
| 3 × 8 | 140 | 292.37 | 3447.68 | 3413.60 | 11.69 |

The benchmark excludes worker setup and includes network loading
and first use. The adjacent column times the whole call. The last
column projects the benchmark rate to a full member. The earlier
reference allows 18.24 minutes, so all four benchmark rates would
fit that interval. The new publication interval is shorter.

### Cost to training

Each row links the original observation file. Both arms discard
the first 50 games after restore and measure the next 200. OFF
and ON are training games per GPU-hour. Steps count completed
learner updates between those same two boundaries. The loss is
calculated as `1 − ON / OFF` on the monotonic clock. The last
column uses actor timestamps at the same game boundaries.

| Workers × pairs per worker | Pairs per cell | OFF | ON | Steps OFF / ON | Training loss | Actor loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [2 × 12](transfer-w2-p12.json) | 10 | 8334.59 | 6398.03 | 21 / 21 | **23.24%** | 22.98% |
| [3 × 8](transfer-w3-p8.json) | 12 | 8307.26 | 6373.85 | 21 / 21 | **23.27%** | 22.67% |

The observer [rejected one attempt](transfer-rejected.json) before
issuing a verdict. Both arms were repeated in a new directory with
two more pairs per matchup. The original evidence was retained.

| Execution | Pairs per cell | Why the observation failed |
| --- | ---: | --- |
| 3 × 8 | 10 | ON start reading matched game 48 after restore instead of game 50. |

An independent check reconstructed game and step counts from the
actor and learner events. It checked the CPU assignments and
recalculated both rates. Observation rules v7 and [v8](https://github.com/oojBuffalo/alpha-games/commit/bbd738555653422f8175436690b2663d00cde276)
gave the same verdicts and scoring fingerprint. Changing the
declared worker count invalidated each observation.

The margins below are the minimum seconds of measured evaluation
before and after the ON window. CPU use is CPU seconds per elapsed
second for processes present at both boundaries. Pairs count when
the parent received the result. Some pairs started before the
window and many finished after training stopped.

| Workers × pairs per worker | Before | After | Returned in ON | Training CPU OFF / ON | Evaluation CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 12 | 27.7 | 264.0 | 4 / 140 | 4.41 / 4.41 | 2.41 |
| 3 × 8 | 27.2 | 260.5 | 0 / 168 | 4.44 / 4.40 | 2.45 |

The three-worker execution returned its first complete pair
0.386 seconds after the ON window. The parent used
108.78 CPU seconds during the interval between readings. The workers
used 56.30, 55.83, 56.10 CPU seconds respectively. All advanced while
the benchmark covered the training window. The separate capacity check
below covers an entire call under load.

### Newly trained weights

On the third trained checkpoint of the new run, three ordinary
workers and three grouped workers with eight pairs each produced
[the same 14 records](transfer-current-pairs.json). The two samples
used the same openings and seeds on those weights. Each covered
799 plies in 28 games, one pair per matchup. They took
63.57 and 61.68 benchmark seconds respectively.
The small sample checks agreement on a different network. It does
not establish concurrent capacity.

## Continuous scoring capacity

A separate restore kept all four actors and the learner running
for the entire 42-pair sample. The observer launched evaluation
after counting 151 new training games. Six more games
finished before the benchmark call began. All 42 records matched
the historical control. Each actor and the learner reported progress
before, during and after the call.

| Count from event timestamps | Before | During | After |
| --- | ---: | ---: | ---: |
| Training games | 157 | 303 | 395 |
| Learner updates | 21 | 38 | 52 |

At three workers and eight pairs per worker, the benchmark took
**173.06 seconds** for 84 games, or **1747.39 games/hour**.
The whole call took 176.85 seconds, or 1709.92 games/hour
including setup and shutdown. A separate verifier rejected 28 altered
copies of the evidence, including changed pair seeds, early training
shutdown, missing actors, shifted boundaries and incorrect rates.

| Games to score | Projected minutes | Games/h needed in 11.28 min | Games/h needed in 11.67 min |
| ---: | ---: | ---: | ---: |
| 672 | 23.07 | 3573.59 | 3455.35 |
| 720 | 24.72 | 3828.85 | 3702.16 |

These projections omit reporting and use the fixed reference mix.
The later opponent changes the work per game. The measured rate would
already miss the earlier 18.24-minute interval. Measure the time spent
in individual searches and the GPU time per request next. Keep the
ordinary pool as a control and preserve the per-move search, the
scoring schedule and both gates.
