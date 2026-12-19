# Self-play inference while evaluation is active

## Decision to test

[All seven comparisons on separate cores](evaluation-service.md#paired-training-comparisons)
lost more than 5% of training throughput. The smallest loss was 21.54%.
The observer counted similar CPU time on the training side in both arms.
It could not separate making inputs, issuing a forward and waiting for
results. Profile those costs and test a shorter path through CUDA. Keep
the training rate with evaluation off as a separate result. Slowing that
baseline would defeat the purpose of the comparison.

The [last optimization](actor-plane-input.md) converts repeated planes
once per leaf and constructs the remaining planes in their original
order. Keep that path as the control. The [byte representation](frozen-input.md)
is already available on adapters that can encode observations exactly.

## Time the overlap

Use the [measured service build](https://github.com/oojBuffalo/alpha-games/commit/4c144565486f466ec4ee7d60be9ea3e77c2e50e5)
on the 16 GB RTX 4060 Ti. Restore the [16-game state](amp-eval-restore.json)
with four actors and a shared learner on CPUs 0–7. Use the third M5
member, two evaluation workers on CPUs 8–11, twelve concurrent pairs
per worker, one Torch thread and 512 simulations. Start evaluation after
150 new training games. Keep the actors running through the last pair.
Repeat the same 84 evaluation games in isolation. Require the same
42 pair records in both calls and in the ordinary control.

Record host times around each actor call, network entry, network return
and final read. On the evaluator record graph submission and reply
times. Distinguish work on the calling thread from elapsed time.
These intervals include Python operations and waiting. They cannot
attribute time to a CUDA kernel or measure device utilization. Compare
the middle of the overlap with a minute on each side. Exclude the two
seconds next to each transition. Use these sections for diagnosis only.
All timing and tracing hooks stay outside the normal launch path.

### Repeating the shorter trials

The ordinary control used 630 new training games plus in-flight
completions. It covered both one-minute intervals. In the first trial
with blocking completion, the shortest actor trace covered 45.02 seconds
of the final minute. Keep both original transfer trials, including
their pair and replay checks. Exclude the short trial from comparisons
that require two complete minutes.

Repeat both completion policies with the same inputs and hardware.
Set the target to 850 new training games. Start the evaluation once
at least 150 games have finished and 72 seconds have elapsed since
the first observed game completion. Require all four actors to cover
the complete intervals, using their monotonic timestamps. The
evaluation workload and thresholds stay fixed. On this host, wall
timestamps and monotonic timestamps can advance at different rates.
Use one clock throughout each comparison.

Match the four streams of calls to the four actor histories using
the entire sequence of per-game counts of calls, observations and
batch sizes. Require exactly one assignment. For each actor measure
from the first network request of a game to the first request of
its next game. Omit the final game and any interval crossing a
boundary. Group by the same actor and game index across trials.
Require matching training data and counters before comparing times.

## Check transfers before changing an actor

Use the two October checkpoints and versions 0–3 from the corrected M5
run. Verify their hashes first. For each model, walk 256 nonterminal
full-board positions using uniform choices and seed 4096. Reset on a
terminal state. Compare the current CUDA autocast evaluators with these
experiments.

- Pack all per-row legal coordinates together, gather only legal logits
  and return the values and logits in one read. Try ordinary and pinned
  buffers.
- Compare exact byte planes converted per leaf or joined before conversion.
- Test a captured forward at each power of two between 1 and 64. Try
  conversion on the host and device. Also capture transfers and a sparse
  gather with fixed space for up to 1,024 action IDs per row. Compare
  default and blocking completion events.

For every width from 1 through 64, then 96, 128, 256 and selected repeat
widths, check the mover's value and every legal logit in action order.
Include repeated positions. Check the scalar evaluator separately on
every state. Every comparison requires exact floating-point agreement.
Use rotating timing order on warmed evaluators. Measure scalar reads
and batches of 1, 32 and 64. The individual timings guide the choice of
whole-game experiments. They cannot establish a training pass.

For each candidate, play four games on each checkpoint. Use run seed
4096, actors 0–3, game index 0 for the first two actors and 31 for the
other two. Match the control on every inference, every root visit and
action value, the move sequence, final score, search counts, storage
decisions and complete training samples. Repeat with the installed code
before treating a diagnostic as a supported implementation.

## Bounds on a change

The captured kernels use addresses from the checkpoint. Each slot
must keep its model alive through the last possible replay, even if
the caller drops its own reference first. Keep the model immutable.
Check both the FP32 and autocast paths with two slots for one model.
Discard one slot and the caller's reference, allocate a different
model, then compare another replay with the original bytes. Releasing
the last slot must allow the original model to be collected.

Keep one model version throughout each game. Preserve CUDA autocast in
both actor evaluators and count the original roots and leaves. A graph
must be private to its model and run exactly the requested number of
rows in order. Extra slots in a sparse gather can repeat a legal ID
only when their results are discarded. Do not pad the network batch.
No neural result, visit, or tree is reusable. Keep the original fallback
for unsupported inputs. Preserve the separate FP32 evaluation policy,
the learner, D1–D12 and the publication schedule.

A change to the actor path requires a fresh [batch sweep](m5-leaf-batch.md)
and independent M5 acceptance before promotion. Recheck the measured
publication cadence, evaluation sizing, the [paired training comparison](m5_5-runbook.md)
and capacity under contention on the intended build. The 5% training
limit and complete scoring requirement remain in force.

## What the transfer tests found

[The installed actor](https://github.com/oojBuffalo/alpha-games/commit/a6cff62d29f2c1301d6bf45ae3f2fcc6b33f7dae)
reproduced all six models and all 24 games on the RTX 4060 Ti.
It uses a blocking CUDA event, private to the actor's frozen version,
batch width and autocast dtype. Scalar calls and batches use the
actual number of network rows. Unsupported calls use the
ordinary evaluators. The learner and the FP32 evaluation policy are
unchanged.

### Exact replay

The [per-model digests and counts](actor-transfer-parity.json) cover
the following two independent comparisons. The installed build had
to match both its own eager path and the recorded control on the
[earlier service build](https://github.com/oojBuffalo/alpha-games/commit/4c144565486f466ec4ee7d60be9ea3e77c2e50e5).

- The uniform walk produced 18,060 observations and 4,451,352 legal
  logits. Each value, logit and action order matched. The sequence
  after width 256 was 1, 64, 32, 64, 1, 32. At batch indices divisible
  by three we repeated the first row at the end whenever the batch
  had multiple rows. We numbered the batches from zero.
- The 24 games lasted 696 plies. They used 94,080 simulations, 1,626
  actor calls, 85,382 evaluated positions and 24,869,999 legal logits.
  The checks covered the ordered network responses, search results,
  moves, final scores and 194 retained samples. The combined game
  digest matched the control.

### Warm calls

Each number is the median of the six model medians in milliseconds
per call. The two installed-build paths alternated order for eight
rounds. Each round timed 64 scalar or single-row calls or 16 calls
at the larger widths. In the [record](actor-transfer-parity.json),
timings use microseconds and key `0` denotes a scalar call.

| Call | Eager | Installed |
| --- | ---: | ---: |
| Scalar | 6.575 | 0.965 |
| One row | 5.722 | 0.919 |
| 32 rows | 15.441 | 7.284 |
| 64 rows | 26.800 | 15.717 |

The earlier nine-way rotation favored a blocking event at widths
32 and 64 on all six models. At width 64 the two medians were
13.55 ms blocking and 14.43 ms with the default event. The longer
whole-game trials below favored the default event. Much of that
difference occurred outside the measured calls. The installed build
retains the blocking policy for the independent sweep and training
tests. Use those tests to judge the build.

### Overlap on the service build

These are instrumented prototypes. Each row used a fresh copy of
the same 16-game restore. Times cover the entire 84-game evaluation
call, including setup and teardown. Each call supplied 412,177
requests and returned the same 42 mirrored pairs, including both
historical opponents. The last column measures usable time after the two-second
exclusion, ending at the earliest actor's final recorded read.

| Actor path | New games | Updates | Concurrent seconds | Isolated seconds | Trailing seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 636 | 82 | 170.63 | 120.71 | 166.89 |
| Blocking, short | 634 | 82 | 182.39 | 121.36 | 45.02 |
| Default, short | 637 | 82 | 183.94 | 121.85 | 42.56 |
| Blocking | 857 | 111 | 252.37 | 139.41 | 162.32 |
| Default | 854 | 111 | 226.83 | 138.77 | 139.86 |

An independent replay check covered 3,618 new game records across
the five runs. There were 857 distinct actor and game indices, all
on version zero. For each distinct game it checked retained positions,
legal actions, visit totals, tiers and adjacent transitions against the
reference rules. The 7,302 samples included 1,714 full and 5,588
middle-tier positions. Every repeated game had identical shard bytes
and counters.

The [profile record](actor-transfer-profile.json) indexes cases from
zero in table order. Both short trials miss the required final minute.
The three eligible runs each had a unique mapping of traces to actors.
The next table uses only games present in the same phase in both runs.
Each duration is the mean time in milliseconds between successive games'
first network calls. The two ordinary samples cover different game sets.

| Phase | Paths | Games | First path | Second path |
| --- | --- | ---: | ---: | ---: |
| Before | Ordinary, blocking | 91 | 2,499 | 2,140 |
| Before | Ordinary, default | 91 | 2,499 | 1,824 |
| Before | Blocking, default | 108 | 2,127 | 1,811 |
| During | Ordinary, blocking | 204 | 3,164 | 2,918 |
| During | Ordinary, default | 196 | 3,151 | 2,413 |
| During | Blocking, default | 347 | 2,752 | 2,440 |
| After | Blocking, default | 89 | 2,196 | 1,845 |

During evaluation the ordinary and blocking paths spent 1,094 and
502 ms preparing inputs, 425 and 124 ms issuing forwards, then 554
and 552 ms reading results per matched game. Work outside the calls
rose from 1,092 to 1,740 ms. The two event policies differed by
only 4 ms in read time on their 347 shared games. The runs were
sequential, so other changes in host load could affect these times.

On the long blocking run, the evaluation parent averaged 4.11
requests per replay during training and 4.26 alone. Its mean
elapsed time from beginning a graph read to the end of the reply
was 753 microseconds during training and 468 alone. The profile
includes copying the answers. The faster actor calls leave the
cost of serving independent evaluation requests unresolved.

Keep M5.5 on hold. None of these comparisons measures the registered
OFF and ON training windows or completion of an entire member.

The [next comparison](transfer-preflight.md) fixes the reference
weights and observations for measuring the installed build.
