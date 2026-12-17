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
