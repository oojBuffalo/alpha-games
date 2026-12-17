# Sharing the GPU during evaluation

The [first grouped trials](shared-evaluation.md#paired-training) exceeded
the training slowdown limit at all four settings. Even the two-worker
execution took 26.68% off self-play throughput. Keep M5.5 on hold.
This experiment measures the cost of serving a fresh observation from
each independent search and tests ways to reduce that cost.

## Where the time went

On [the measured build](https://github.com/oojBuffalo/alpha-games/commit/00a2d791ad54e2c0e696db21db1e8565573fd581)
a [profile](service-profile.json) of the 84-game sample recorded
412,177 requests in 163,156 groups. A group averaged 2.53 requests.
The parent used 101.89 CPU seconds over 111.04 seconds of wall time.
Three worker processes with eight pairs each used 264.35 CPU seconds,
including 52.90 sending and receiving messages and 12.99 in Python's
cyclic garbage collector. These figures include measurement overhead.
The workers can run at the same time. Their CPU times do not add up
to the elapsed time.

## Precision and group size

The RTX 4060 Ti check used the same 512 positions from a seeded
uniform walk on each of eight FP32 networks. These were the two
October checkpoints, versions 0 through 3 of the corrected M5 run,
and two initializations with seeds 17 and 4098. Each pass covered
122,030 legal actions. We fed the same single-row results into the
next layer to locate independent discrepancies.

| Width | Layers with differences from single rows |
| ---: | --- |
| 2 or 4 | Value convolution |
| 8 | Stem and value convolution |
| 16, 32 or 64 | Stem, all eight residual blocks and value convolution |

Preserve the value convolution per row. At width eight, pass two
groups of four through the stem and all eight through the residual
blocks. Larger unsplit blocks changed legal logits. Running several
eight-row blocks together offered no material timing advantage.
Keep eight as the largest width.

On version 3, the median time per row of an eight-row CUDA graph
fell from 114.02 to 102.56 microseconds when the stem switched from
one to four rows per call. Both variants matched every policy logit
and value. Each timed series ran 256 graph replays. The three series
exclude CPU preparation and data transfer. Test complete inference
and fresh searches separately before sizing an execution.

## Service experiments

Use the third published member, its two historical opponents, S = 512
and one Torch thread. For each exploratory timing run, check all 42
pair records against the four-worker ungrouped control. The benchmark
clock starts after worker setup and stops after the last pair. It
includes model loading, graph capture and first-use table construction.
Keep an additional clock around the full call to include process startup
and cleanup. Leave the timing probes out of the implementation.

- Measure garbage collection with the normal thresholds and with a
  higher generation-zero threshold in the spawned workers. Keep
  cyclic collection enabled and honor an existing disabled setting.
- Compare a blocking CUDA event with the default wait. Allow a short
  collection interval for ready requests. End it early for a full
  group, an available pair result or a worker failure. Finish pending
  transfers before waiting for new requests.
- Measure the fixed placement tables prepared as the first pair starts.
  Keep position-dependent masks private and bounded. Check that
  ordinary game construction and training still allocate lazily.
- Compare the full CPU set with a separate evaluation allocation
  on the same host. The six physical cores have two logical CPUs
  each. If using a partition for a paired test, give training the
  same cores in both arms. Retain the CPU sets with both the measured
  and production launches.

The ordinary pool remains the control. Do not reuse a trained
network output, choice, visit or search tree. Keep D1–D12, the
scoring schedule and pin 11 unchanged. In particular, keep all 24
mirrored pairs per cell for scoring and the 5% training limit.

## Matched CPU allocations

Use observation rule v7 in [§9](../../metadocs/blokus-duo-az-design-v0_5.md)
and the [Linux preflight](m5_5-runbook.md#compare-a-separate-cpu-allocation-on-linux).
Keep this build, S = 512, one Torch thread, the [16-game restore](amp-eval-restore.json),
and the third member from [M5](m5-throughput.md) fixed. Use all four self-play
actors, the same model, optimizer, replay, seed and configuration as before.
Reserve whole physical cores. Report absolute training rates as well as the
change when evaluation comes online.

On this build the grouped workers raise the first GC threshold to
80,000 if it was lower and positive. A worker builds the fixed placement
index on its first pair. Each lane retains a private transition cache.
For CUDA, allow up to two milliseconds to collect leaves before requesting
a forward. Prefer a full batch and serve the oldest waiting checkpoint
when its deadline expires. Do not wait to fill a group if a reply is
outstanding, all lanes are waiting or a pair has finished. Keep the
original CUDA completion event.

First repeat the [single-row, search and complete-game checks](shared-evaluation.md#numerical-checks)
on the October checkpoints. Then measure three pairs per cell on the
corrected third member and compare the 42 records to the ungrouped
four-worker control. Start each grid in a new process under the assigned
evaluation CPU mask. Include first use, loading and graph capture. All
settings use one inference owner.

| Training CPUs, OFF and ON | Evaluation CPUs | Workers × concurrent pairs per worker |
| --- | --- | --- |
| 0–7 | 8–11 | 2 × 12, 2 × 16, 3 × 8 |
| 0–5 | 6–11 | 2 × 12, 2 × 16, 3 × 8, 3 × 12 |

Start with the four-core training allocation. Within each allocation
prefer fewer evaluation workers, then the faster measured execution,
then lower concurrency. Require the 672-game projection to fit the
observed interval. Check the first qualifying execution with the
unmodified benchmark CLI and a larger ten-pair sample before running
the paired command. Keep every timing and valid breach. For each
comparison verify the ten pairs per cell against all 140 records from
the ordinary control, including the first 42. Replace both arms if
the observer rejects a trial, using two more pairs per cell for coverage.
Keep the rejected data as well.

Stop the comparisons at the first training pass that can sustain the
schedule. Account for 720 games on later checkpoints, the additional
historical search opponent, and report time. If a comparison looks
viable, confirm the available capacity over a larger sample with
training active before starting production. Only production can
establish the lag history. Keep the measured CPU allocations on any
production launch.
