# Training time during grouped evaluation

The [search investigation](evaluation-search.md) found a cost in the
training processes as well as in the GPU wait. In the first trace,
playing and publishing a game took 1.750 seconds before evaluation,
2.281 during evaluation and 1.776 afterwards. Time outside the actor
inference calls rose from 0.959 to 1.210 seconds and returned to
0.973 seconds. Waiting for the graph cannot by itself explain that
change.

Keep the [paired test](transfer-preflight.md#matched-execution) and
[capacity requirement](transfer-preflight.md#capacity) separate from
the diagnostics below. Keep the four actors, learner, single RTX 4060
Ti, weights, scoring protocol and D1–D12. Preserve every measured
breach. None of the following probes can qualify a production launch.

## Check the actor workload

Compare the instrumented 42-pair call at three workers with an
independent training restore on the same build with scoring off.
Use the same training snapshot, four actors, batch 32, learner, CPU
assignment and instrumentation. Allow at least 800 more training
games in the concurrent run. Finish enough games in the separate run
to cover the selected windows.

For each training game wholly inside one of the three registered
windows, match the actor ID and game index to the training-only run.
Check its model version, replay shard, search counters and the ordered
widths and types of network calls. Report coverage and any differences.
Keep the original windows and the full training logs. Compare the
elapsed time and CPU time inside and outside the inference functions.
The CPU time reported for the whole game includes time the process
spends polling the device.

## Isolate CPU contention

Run four copies of the same deterministic search workload on logical CPUs
0–7 with fixed replies, no CUDA and no learner. Use 128 simulations and batches
of up to 32 on four fixed positions. Check every root digest. Use
the same workload on the other cores to test what can change when
there is no competing GPU work.

Let the scheduler choose among CPUs 0–7, then compare with one thread
on each of 0, 2, 4 and 6. For each assignment use no other search, CPU
8, CPUs 8 and 9, CPUs 8 and 10, CPUs 8 through 10, and CPUs 8 through
11. Shuffle the twelve cases with seed 271828 and repeat in reverse
order. Calibrate the repetition count once to about 1.5 seconds. Keep
every process busy until all four measured workers finish. Use the
same count and measure both elapsed and process CPU time. The guest
CPU topology describes the assignment the application can request.

## Isolate GPU scheduling

Keep both the scoring and actor models alive for all replays. Check
the packed legal outputs against individual FP32 calls for scoring
and the same batch under autocast for actors. Verify the final bytes
again after timing. Compare one transfer in flight with two slots
and both event modes. Use five sets of 192 replays and report the
median. Discard the timing if any output changes.

Use the middle 12 seconds of each 44-second window without scoring
to replay the four actors' submission order and gaps through a single
process. Keep direct calls at their original duration without charging
their GPU cost. Reuse fixed inputs for kernel timing only. Supply
independent scoring calls at the rate implied by 412,177 requests per
84 games and 672 games per 676.97 seconds. Test full groups of eight
and the observed group mix. Compare serial submissions with separate
streams and priorities. Reverse the case order for the second window.

Check whether moving fewer bytes is worth testing in complete games.
On the same inputs, independently test packing in-range legal IDs into
16 bits, transmitting each constant plane once, and transferring FP16
actor results only if the tensors already have that dtype. Keep scores
in FP32 throughout. Require the same readback at both ends of each
trial. Use five sets of 128 replays per case. These checks omit live
encoding, search, process handoff, learner work and report fitting.

## CPU results

The WSL guest showed a six-core i7-8700K with two logical CPUs
per core, paired as 0 and 1 through 10 and 11. For each repetition
we selected the initial position and the positions after 3, 11
and 18 uniform moves from a walk seeded with 4096. We encoded the
boards at each evaluation. All legal logits were zero. The value
was half the first byte of the encoded board. The digest covered
each chosen move, the root counts, Q and P. All four roots had
127 visits on their edges.

Each worker ran 11 repetitions. The four measured workers
kept searching until the slowest one finished. All other active
workers continued through the same boundary. The values below
are mean seconds per measured worker over both orders. Loss is
one minus the baseline time divided by the loaded time for that
assignment. The [measurements](training-host.json) include the
per-order data.

| Other CPUs | 0–7 elapsed | CPU | Rate loss | 0, 2, 4, 6 elapsed | CPU | Rate loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 1.596 | 1.537 | 0.00% | 1.540 | 1.483 | 0.00% |
| 8 | 1.644 | 1.583 | 2.90% | 1.664 | 1.603 | 7.46% |
| 8, 9 | 1.813 | 1.746 | 11.94% | 1.791 | 1.725 | 14.00% |
| 8, 10 | 1.779 | 1.713 | 10.26% | 1.806 | 1.740 | 14.74% |
| 8, 9, 10 | 1.929 | 1.857 | 17.24% | 1.951 | 1.879 | 21.05% |
| 8, 9, 10, 11 | 2.073 | 1.996 | 22.98% | 2.076 | 1.999 | 25.80% |

With all four additional workers the scheduler-selected group
lost 22.98% of its rate.
Assigning each measured worker to a distinct core improved
the idle baseline. The loaded time stayed within 1% of that
with the wider mask. Process CPU time increased along with
elapsed time in both cases. Distinct guest cores do not
isolate this search workload. These loops have no data transfers,
neural evaluation or learner. The result cannot apportion the
loss of a live training loop among the host, device and driver.

## Time per GPU call

Use two sets of positions starting at offsets 0 and 120 in the
[512-position walk](evaluation-search.md#what-to-compare) after
filtering out positions with more than 1,024 legal moves. Keep
each set in its own graph slot. We checked every legal logit
and value before the timed calls and hashed the complete
padded readbacks again afterwards.

The first calibration let the scoring model go out of scope.
A readback changed. We discarded all of those timings, retained
both models for the full test and repeated all 40 cases.
The corrected measurements below include pinned transfers.
They exclude filling the host slot and interpreting the result.
The worker and actor paths already retain their models.

The table reports median microseconds per replay. One slot waits
for every read before the next launch. Two slots launch the next
call before waiting on the first. The actor uses a blocking
completion event and scoring uses the default event. The last
two columns switch the event setting for each role.

| Role | Width | One slot | Two slots | Switched, one | Switched, two |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actor | 1 | 406.5 | 308.0 | 402.6 | 305.9 |
| Actor | 2 | 409.1 | 313.5 | 398.0 | 310.9 |
| Actor | 4 | 471.7 | 389.1 | 473.1 | 385.5 |
| Actor | 8 | 671.4 | 628.0 | 659.2 | 627.1 |
| Actor | 16 | 920.6 | 876.7 | 911.8 | 876.8 |
| Actor | 32 | 1468.0 | 1437.3 | 1466.4 | 1431.4 |
| Scoring | 1 | 434.5 | 343.0 | 438.1 | 343.4 |
| Scoring | 2 | 457.3 | 359.9 | 460.9 | 359.9 |
| Scoring | 4 | 663.2 | 579.4 | 691.7 | 579.1 |
| Scoring | 8 | 981.4 | 940.5 | 992.7 | 943.5 |

For an estimate of the time needed on one device, weight the two-slot
actor medians by replay counts from the 193 games wholly inside the
two scoring-off windows. That gives 153.57
milliseconds per game, or 35.41% of the time available at 8,300
games/hour. This calculation omits eager calls and learner work.
It counts games wholly inside the two windows.

At 672 games per 676.97 seconds the observed request count implies
4,870.9 rows per second. The two-slot scoring medians at the
measured group sizes need 71.66%
of the available time. Full groups of eight need
57.26%. Adding the actor estimate gives
107.06% and 92.67% respectively,
before setup, direct calls, the learner or reports. These estimates add
independent elapsed times. They cannot determine how much the device
can overlap. See the [case data](training-replay-costs.json).

## One process serving both streams

Each [replay](training-arrivals.json) used the actual submission
gaps after the previous call returned to each actor. A new delay
in one actor postponed that actor's subsequent submissions.
The first recording supplied 2,868
graph calls and the second supplied 2,984.
The recorded widths selected the actor graphs. For scoring, use the
third checkpoint and the same demand of 4,870.9 rows per second.
For the observed mix, shuffle the recorded sizes with seed 271828.
Exclude unfinished scoring work at the last actor completion.

Rate loss compares summed actor durations across both windows
with the same replays without scoring. The other three columns
average the window results. Turnaround includes queuing and
completion from the moment an actor becomes ready. CPU is
process time as a fraction of elapsed time.

| Submission | Scoring | Rate loss | Demand served | 95th percentile turnaround, ms | CPU |
| --- | --- | ---: | ---: | ---: | ---: |
| Serial | None | 0.00% | — | 3.141 | 38.16% |
| Serial | Full groups | 2.36% | 99.00% | 3.498 | 95.60% |
| Actor priority | Full groups | 2.65% | 99.99% | 4.236 | 89.87% |
| Equal priority | Full groups | 2.64% | 99.99% | 4.225 | 89.98% |
| Actor priority | Observed mix | 1.38% | 84.09% | 3.661 | 96.34% |

Equal and higher actor priority gave nearly the same results.
Full groups met almost all of the requested rate with two streams.
With the observed group sizes, fewer scoring rows completed and
the load on actors was lower. This process used prepared inputs without
any worker handoff or training updates. These figures describe GPU
traffic under those conditions only.

## Transfer size

We measured 66,560 replays in 520 sets. We checked the legal
outputs before timing and the full padded readbacks at the beginning
and end. The [transfer table](training-transfers.json)
includes both slot counts. Below are median microseconds per
replay at one slot for actors and two for scoring.

- **IDs** refers to using 16-bit legal indices in place of 32-bit indices.
- **Planes** sends the two occupancy planes and one byte per
  constant plane. The graph expands the constant planes.
- **Both** includes these input changes together.
- **Short** returns the native FP16 actor result and widens it on
  the host. **All** adds that change to both input changes.

| Role | Width | Original | IDs | Planes | Both | Short | All |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Actor | 1 | 396.5 | 413.5 | 401.2 | 406.7 | 405.3 | 401.4 |
| Actor | 2 | 398.0 | 399.5 | 403.1 | 413.3 | 400.5 | 406.7 |
| Actor | 4 | 472.4 | 469.9 | 504.9 | 476.1 | 479.3 | 538.4 |
| Actor | 8 | 661.2 | 657.6 | 666.8 | 657.3 | 687.3 | 687.0 |
| Actor | 16 | 905.8 | 913.1 | 898.4 | 896.6 | 950.4 | 934.1 |
| Actor | 32 | 1452.6 | 1457.8 | 1420.7 | 1407.4 | 1490.7 | 1439.5 |
| Scoring | 1 | 344.3 | 344.7 | 343.0 | 344.3 | — | — |
| Scoring | 2 | 358.2 | 358.7 | 359.5 | 356.4 | — | — |
| Scoring | 4 | 576.5 | 575.6 | 575.0 | 572.0 | — | — |
| Scoring | 8 | 935.5 | 883.9 | 878.2 | 875.3 | — | — |

At eight scoring rows, sending both compact inputs reduced the
upload from 104,896 to 19,872 bytes. The readback remained
32,800 bytes. With two slots this saved 6.43% of elapsed time.
At the observed group mix the scoring estimate within this test falls
from 71.38% to 68.28% of the available time. At 32 actor rows,
compact inputs saved 3.11% with one slot. Shorter outputs did
not improve that result.

Keep actor transfers unchanged. For scoring, test whether fuller
groups and smaller requests recover any of this time after including
the CPU cost of encoding, collection and dispatch. Check the same
search traces and complete calls before considering another production
change. Measure [preparation on the host](scoring-uploads.md)
separately from the device timings above.

## Matching the same training games

We compared two builds separately. **Pipes** used the original
search. **Packets** used ordered replies, deferred expansion and
local packet sockets. On each build, we compared two restores
from the same snapshot. One ran scoring during training and the
other ran training alone. Both used four actors on CPUs 0–7,
seed 4096, the learner, batch 32 and the same timing code. Both
scoring calls reproduced the same 42 pair records and 412,177
requests and replies.

The SHA-256 digests of the replay shards matched in all 1,608
comparisons. The model version (0), game index, seed, plies,
stored positions, simulations, leaf counts and the sequence of
inference call types and widths also matched. The two runs can
stop at different game indices for each actor.
We matched all 969 games selected by the
[three time windows](evaluation-search.md#where-the-training-time-goes).
The last column counts positions evaluated by training actors in
the middle window. See the [measurements](training-paired.json)
for the game indices, input hashes, excluded run and timing sums.

| Build | With scoring | Training alone | Shared games | Selected games | Positions during scoring |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pipes | 806 | 804 | 804 | 496 | 1,094,346 |
| Packets | 805 | 806 | 804 | 473 | 1,023,257 |

We took only games that began and finished inside each window.
We located those games in the training-only run by actor and game
index. The two time columns give seconds per game. A positive
change means the game took longer in the run with scoring.
All 586 games during the scoring calls took longer.

| Build | Window | Games | Training alone | With scoring | Mean change, ms | Median change, ms | Longer games |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pipes | Before | 97 | 1.763 | 1.750 | -13.0 | -8.8 | 46 |
| Pipes | During | 303 | 1.777 | 2.281 | 504.3 | 505.9 | 303 |
| Pipes | After | 96 | 1.769 | 1.776 | 7.7 | 2.8 | 49 |
| Packets | Before | 96 | 1.771 | 1.779 | 8.3 | 0.4 | 48 |
| Packets | During | 283 | 1.779 | 2.275 | 496.5 | 495.0 | 283 |
| Packets | After | 94 | 1.779 | 1.784 | 4.6 | 1.2 | 48 |

### Where the additional time went

All columns are changes in milliseconds per matched game. The
first two measure elapsed time inside and outside inference.
Actor CPU includes all threads. Inference CPU counts the calling
thread. Other CPU is their difference. The final column measures
elapsed time inside the graph read, a subset of inference that
includes waiting for completion. CPU time can include polling.

| Build | Window | Inference | Outside | Actor CPU | Inference CPU | Other CPU | Graph read |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pipes | Before | -10.6 | -2.5 | -11.5 | -9.6 | -1.9 | -7.1 |
| Pipes | During | 263.7 | 240.6 | 482.0 | 252.4 | 229.6 | 140.9 |
| Pipes | After | 0.7 | 7.0 | 7.6 | 0.6 | 7.0 | -0.6 |
| Packets | Before | 5.9 | 2.3 | 9.2 | 6.1 | 3.1 | 2.4 |
| Packets | During | 271.7 | 224.8 | 478.4 | 261.9 | 216.5 | 154.2 |
| Packets | After | 1.6 | 3.0 | 4.9 | 1.9 | 3.0 | 2.6 |

During scoring, 47.7% of the additional time for pipes and
45.3% for packets fell outside inference. Graph reads accounted
for 27.9% and 31.1% respectively. Optimizing graph completion
alone would leave much of the slowdown in place. The measurements
include tracing and compare each build to its own control. Use the
[untraced comparison](evaluation-search.md#training-loss) for
the launch decision.

### Excluded timing

The first instrumented packet restore completed 805 training games and
104 learner updates. It reproduced the scoring trace.
More than 86 seconds after the call ended, each actor logged a
completion with a wall timestamp earlier than its previous one.
The reversals ranged from 18.47 to 111.67 ms.
The monotonic game intervals stayed ordered. We retained the
failure, excluded that run and repeated the full restore using
the same snapshot and byte-identical driver.

The comparison rejected 19 altered inputs on each build. Separate
checks changed a model version and a replay array. Each removed only
the affected game from the match. A copy compared with itself gave
zero time differences in every window.
