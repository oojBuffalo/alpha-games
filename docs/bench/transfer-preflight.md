# Evaluation after the actor transfer change

The [transfer checks](actor-transfers.md) tested individual games and
the cost of network calls. The next question is whether the complete
training loop leaves enough time to score a checkpoint. Keep the
[paired comparison](m5_5-runbook.md) and the scoring rules in
[§9](../../metadocs/blokus-duo-az-design-v0_5.md) fixed. Keep M5.5
production on hold during these checks.

## Training reference

The sweep in progress on the 16 GB RTX 4060 Ti runs the seven
registered self-play widths in ascending order. Each stops at 350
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
