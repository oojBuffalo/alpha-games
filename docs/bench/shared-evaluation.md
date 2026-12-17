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
