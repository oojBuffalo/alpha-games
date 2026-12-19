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
and the third member from [M5](amp-throughput.md) fixed. Use all four self-play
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

## Timing the individual changes

The [timing data](service-timings.json) cover 12 diagnostic runs
on the original grouped build. Each played the same 84 games and
returned the same 42 pair records as the ordinary control. Every
run made 412,177 independent requests. Each group belongs to one
checkpoint. The eight-row column counts real requests sent through
the widest graph. Padding counts the extra rows across all widths.
The clock includes initial model and graph setup.

First use two workers and twelve pairs each. Each row retains the
previous changes, replacing the previous wait where shown. These
early waits count requests across all networks. Each network still
gets its own forward.

| Change | Groups | Real rows at width 8 | Padding | Games/hour |
| --- | ---: | ---: | ---: | ---: |
| Original | 228,128 | 101,733 | 36,816 | 2429.54 |
| Raise first GC threshold | 213,964 | 121,467 | 37,020 | 2613.47 |
| Also use a blocking event | 212,248 | 127,618 | 36,564 | 2612.85 |
| Wait up to 1 ms for four requests | 116,983 | 212,139 | 62,298 | 2526.02 |
| Wait up to 2 ms for eight requests | 95,699 | 311,264 | 39,051 | 2423.17 |

Next use a two-millisecond deadline for the oldest waiting checkpoint
and prefer the fullest group until that deadline. Keep the higher
GC threshold and start with the blocking event, two workers, twelve
pairs per worker and the original stem. The first four rows use all
twelve logical CPUs. The last three use CPUs 8–11. The last two rows
change the worker and pair counts only.

| Change | Groups | Real rows at width 8 | Padding | Games/hour |
| --- | ---: | ---: | ---: | ---: |
| Wait by checkpoint | 88,879 | 324,518 | 31,516 | 2309.75 |
| Prepare tables on first use | 93,480 | 324,155 | 28,148 | 2391.22 |
| Group the stem in fours | 88,426 | 325,393 | 28,797 | 2475.65 |
| Return to the default event | 87,421 | 325,256 | 28,631 | 2483.79 |
| Use two cores and a blocking event | 89,075 | 325,969 | 23,909 | 2571.33 |
| Three workers with eight pairs each | 89,776 | 329,412 | 17,261 | 2929.68 |
| Two workers with sixteen pairs each | 101,233 | 316,052 | 18,349 | 2371.03 |

There was little difference between the two event types. Retain the
default. The wait trades time in isolation for fewer GPU submissions.
In the second experiment with the default event, the parent used
97.09 CPU seconds and its workers used 203.43. The group count fell
from 213,964 after the GC change to 87,421 with the new scheduling,
preparation and stem. Only a paired training comparison can show
whether this reduces the slowdown enough.

## Results on the RTX 4060 Ti

[This build](https://github.com/oojBuffalo/alpha-games/commit/4c144565486f466ec4ee7d60be9ea3e77c2e50e5)
passed 2,533 tests on the GPU host with four skips. On macOS it passed
2,526 tests with eleven skips. [Push CI](https://github.com/oojBuffalo/alpha-games/actions/runs/50152409806)
passed lint, formatting and tests.

The [numerical checks and sizing data](service-sizing.json) use the
unchanged scoring settings. For each October network, all 854 values
and 221,189 legal policy logits matched single-row inference.
Eight S = 512 searches per network retained their actions, visits and
action values. The 13 complete mirrored pairs matched ordinary play
on all 731 plies.

### Recovery partway through a matchup

The [recovery test](service-restart.json) ran the real command on
a reduced board at S = 4. It used 24 pairs per cell and B = 1,999.
We interrupted two workers with twelve concurrent pairs each after
they wrote pair eight of member 12 against member 1. Members 1–11
were complete. On relaunch, three workers with eight pairs each kept
the 3,680 committed pairs and played the remaining 6,832.

All 438 cell files were byte-identical to the uninterrupted control.
The final curve and verdict matched the serial report. A third launch
with two ordinary workers added zero pairs. The 30 published members
had a final lag of zero. This checks recovery on a pre-existing set of
members. It cannot establish live lag or a production result.

### Isolated timing

Every row returned the same 42 pairs as the ordinary four-worker
control. The final column uses the mean rate over this 84-game
sample to project 672 games, before later historical opponents or
reporting. The reference interval was 18.24 minutes.

| Evaluation CPUs | Workers | Pairs per worker | Seconds | Games/hour | Projected minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6–11 | 2 | 12 | 120.44 | 2510.90 | 16.06 |
| 6–11 | 2 | 16 | 125.73 | 2405.12 | 16.76 |
| 6–11 | 3 | 8 | 104.44 | 2895.57 | 13.92 |
| 6–11 | 3 | 12 | 102.20 | 2958.93 | 13.63 |
| 8–11 | 2 | 12 | 117.03 | 2583.91 | 15.60 |
| 8–11 | 2 | 16 | 125.74 | 2404.89 | 16.77 |
| 8–11 | 3 | 8 | 102.20 | 2958.93 | 13.63 |

The first eligible setting used 2 workers and 12 pairs per worker
on CPUs 8–11. The independent benchmark command reported
2578.3 games/hour. With ten pairs per cell, the larger sample
measured 3000.42 games/hour. All 140 pairs matched the ordinary
control across 7,990 plies.

## Paired training comparisons

Training slowed by 21.54% to 28.16% across the seven settings.
The smallest loss came with three workers and eight pairs per worker
on CPUs 8–11. All settings exceeded the 5% limit. Keep M5.5 on hold.
There are no production checkpoints or production lag observations.

[The results](service-ab-runs.json) are in test order. Each link below
contains the original counters and timestamps. A setting names the
evaluation CPUs, worker count and pairs per worker. The four training
actors and learner used the other logical CPUs in both arms. OFF ran
first. Each arm started at 16 completed games and four learner steps
on a private copy of the same restore. We timed completions 66 to 266
after discarding 50 new games.

The primary rates below are training games per GPU-hour. The training
loss is one minus the ON rate divided by the OFF rate. The last column
repeats the calculation on actor wall timestamps. Only the monotonic
measurement decides the 5% limit.

| CPUs / W / P | Pairs per cell | OFF | ON | Steps OFF / ON | Training loss | Wall loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [8–11 / 2 / 12](service-cpus-two-w2-p12.json) | 10 | 5734.02 | 4498.15 | 17 / 18 | **21.55%** | 21.60% |
| [8–11 / 2 / 16](service-cpus-two-w2-p16.json) | 10 | 5758.13 | 4443.11 | 16 / 17 | **22.84%** | 22.93% |
| [8–11 / 3 / 8](service-cpus-two-w3-p8.json) | 14 | 5707.22 | 4477.68 | 19 / 18 | **21.54%** | 21.57% |
| [6–11 / 2 / 12](service-cpus-three-w2-p12.json) | 10 | 5550.25 | 4300.78 | 18 / 18 | **22.51%** | 22.58% |
| [6–11 / 2 / 16](service-cpus-three-w2-p16.json) | 10 | 5710.65 | 4252.18 | 18 / 18 | **25.54%** | 25.73% |
| [6–11 / 3 / 12](service-cpus-three-w3-p12.json) | 10 | 5612.38 | 4032.00 | 18 / 18 | **28.16%** | 27.95% |
| [6–11 / 3 / 8](service-cpus-three-w3-p8.json) | 10 | 5687.33 | 4210.19 | 18 / 17 | **25.97%** | 26.18% |

The observer also [rejected 2 attempts](service-rejected.json). The table
uses game numbers counted from the restore. Both arms were replaced
after each rejection. None produced a throughput verdict.

| CPUs / W / P | Pairs per cell | Rejected arm | Reason |
| --- | ---: | --- | --- |
| 8–11 / 3 / 8 | 10 | ON | The start reading recorded game 52 instead of 50 and step 18 instead of 19. |
| 8–11 / 3 / 8 | 12 | OFF | A game timestamp fell 81.079 ms after segment end. |

Evaluation used all 14 cells and S = 512. It covered both endpoints
of every ON window by at least 40 seconds. Every comparison
matched all 140 reference pair records, including the first 42.
The match covers 7,990 plies. The active sample continues after
the training arm stops. Its overall rate includes this time without
competition and cannot predict sustained concurrent service.

### CPU use during training

Each figure gives CPU seconds divided by elapsed seconds for the
processes present at both boundaries. The observer checked the
affinity of each visible thread. It sampled after recording the
training counters, within 4 ms of each boundary. These observations
do not attribute a slowdown to a particular kernel or processor.

| CPUs / W / P | Training OFF | Training ON | Evaluation ON | Pairs returned during ON | Pairs in sample |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8–11 / 2 / 12 | 4.19 | 4.19 | 2.47 | 33 | 140 |
| 8–11 / 2 / 16 | 4.17 | 4.18 | 2.69 | 28 | 140 |
| 8–11 / 3 / 8 | 4.18 | 4.19 | 2.63 | 35 | 196 |
| 6–11 / 2 / 12 | 4.17 | 4.17 | 2.63 | 38 | 140 |
| 6–11 / 2 / 16 | 4.18 | 4.18 | 2.87 | 28 | 140 |
| 6–11 / 3 / 12 | 4.17 | 4.18 | 3.49 | 54 | 140 |
| 6–11 / 3 / 8 | 4.17 | 4.17 | 2.96 | 48 | 140 |

A pair counts on return to the parent. A long pair can cross one or
both endpoints. The active portion also has a different mix of
opponents from the full schedule. Use those counts to check progress.
They do not measure the cost of completing a member.

## Live catch-up on the small board

A separate [CPU exercise](service-live.json) started evaluation before
the first of 30 checkpoints. Four actors played 3,968 games while the
learner completed 6,000 updates. Evaluation used two workers, 12 pairs
per worker, four simulations, 24 mirrored pairs per cell and 1,999
bootstrap replicates. It published reports for six members before
training ended. The lag reached 23 checkpoints. Catch-up completed all 438
cells and 10,512 mirrored pairs. The serial restart added no pairs
and reproduced the curve and verdict byte for byte.

The live summary on this build could still show an old backlog after
the last publication. A separate observer recomputed lag from the
manifest. The [record](service-live.json) uses the 30 publication
samples and final state. Catch-up left the breach recorded. This
exercise checks the watch loop and restart. It cannot establish
production timing or playing strength.
