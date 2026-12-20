# Time spent evaluating fresh searches

With the [batch 32 actor](transfer-preflight.md#paired-results), the
three-worker execution took 23.07 minutes of projected scoring time for
an 11.28-minute publication interval. Its paired training loss was
23.27%. Measure what the workers do between evaluations and what the
parent spends serving them. Keep M5.5 on hold.

## Control

Use the [selected build](https://github.com/oojBuffalo/alpha-games/commit/4b4ed6e9d4c41f5afcc2b6705571f4878d04b824)
on the same RTX 4060 Ti. Keep seed 271828, 512 simulations per search,
one Torch thread, FP32 evaluation and logical CPUs 8–11. Keep the
14 matchups, openings and the [same frozen reference](transfer-measurements.json).
Use three workers with eight pairs per worker for the first comparison.
Leave checkpoints, training logs and the scoring namespace untouched.

## What to compare

- Start with the 42 ordinary pair records from three pairs per matchup.
  Require the same ordered requests and replies within each pair as the
  grouped control. Hash length-prefixed messages in order. Include each
  search's root action order, visit counts, value sums, means and selected
  action. Include policy priors for network search. Compare by matchup
  and pair index so completion order cannot affect the result.
- Check all 412,177 network requests and 2,393 plies. Each network search
  starts at the current position and uses one simulation to expand the
  root, leaving 511 edge visits. Keep the mirrored opening restriction.
  Preserve the exact order of random draws for rollout opponents.
- Check graph arithmetic over 512 positions from a uniform walk seeded
  with 123456789. Use the two October and four M5 checkpoints and two
  fresh initializations from the [service comparison](evaluation-service.md#precision-and-group-size).
  A changed value or policy bit rules out that variant at that width.
  Test the ordinary single-row FP32 result for scoring and the original
  same-width AMP result for actors. Keep both distinct.
- In a worker, compare preparing every edge immediately with retaining
  a new leaf's validated ordered logits until its first selection.
  A leaf value goes through the usual player-aware backup immediately.
  A malformed reply or invalid prior must fail before backup. Expand
  the root immediately. Keep every observation, value and search local
  to the corresponding call or tree. Check unvisited leaves by
  materializing the entire tree after the comparison.
- Time local message transport on the same CPU partition. Include empty
  and large messages, byte agreement in both directions and peer exits.
  Keep the existing pipe if shorter transport time alone fails to improve
  complete evaluations.

## Reproducing the sample

The CLI and JSON benchmark results include `pair_records_sha256`.
To reproduce it, sort rows of `[cell_id, pair_index, record]` by cell ID
and then numeric pair index. Use the full `PairRecord.to_dict()` in each
row, including the two games in seat order. Keep integer seeds exact.
Hash the UTF-8 bytes of the list encoded with Python's
`json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)`.
Exclude timing, worker counts and completion order. This digest can
catch different outcomes even when two runs finish the same number
of games. Compare the frozen inputs and search traces separately.

## Timing and decisions

Measure elapsed time from worker readiness to the last pair, and time
the entire call separately. In the instrumented runs collect process
CPU time, request counts by group size, copies made for partial groups
and the time spent in submission and completion. Sample GPU stream
elapsed time between events around replay. This includes transfers
and scheduling waits. Worker CPU times can overlap. A function's time
can include a timed callee, so do not add nested measurements.

Repeat promising comparisons without tracing, reverse the order and
check the full ten-pair sample against the 140 ordinary records.
Keep disagreements and failed trials. Use only complete calls for speed
and test sustained scoring during training separately.

Any installed change needs its own correctness tests and a fresh
comparison on the selected build. Use the [matched execution](transfer-preflight.md#matched-execution)
and [capacity check](transfer-preflight.md#capacity) with a new restore
for that build. The scoring run still requires 24 mirrored pairs per
matchup. Neither a faster isolated run nor a faster training baseline
can relax the 5% limit or establish the live lag history.

## Where the training time goes

The first 42-pair traces reproduced all requests. Compare the installed
control, the [search worker](https://github.com/oojBuffalo/alpha-games/commit/03f50e7221ab71f58b9b77458164dcbf435f7dd7)
and a Linux packet transport on that worker, then repeat in reverse
order. Use elapsed time over complete calls with all three configurations.
Retain the individual rates and pool equal workloads by adding the
elapsed times. Check both the short sample and ten pairs per matchup.
A transport experiment must improve full evaluations to justify a new
platform-specific path.

Next run a separate instrumented call inside ongoing training. Use the
same frozen opponents, CPU sets, four actors and three scoring workers.
Use an independent copy of the matching build's restore. Start scoring
after at least 150 additional training games. Keep training active until
at least 48 seconds after the call. Check the complete 42 pairs against
the same records and trace. Count training games in each actor's log
and compare the counts to observed calls that published a shard.

For each complete actor game record the monotonic time from entering
play through publishing the shard. For calls served by the actor graph
measure host preparation, submission, completion and decoding. Count
the rest of the game separately, including search, any ordinary
forwards, metrics and storage. These spans describe elapsed time in
the caller. The completion wait cannot isolate kernel time from driver
or scheduling costs.

Compare complete games in three intervals on that clock. Use seconds
48 to 4 before the call, the call excluding its first and last four
seconds, then seconds 4 to 48 afterwards. Compare costs per graph at
the same width. Report the number of games, sum of elapsed time and
process CPU time for each part. Discard no slow games inside those
intervals. Record any failure of coverage. Use these results to choose
what to investigate next. Only the separate matched OFF and ON arms
determine the training slowdown.


## Search equivalence

The Mac check used a deterministic reply function with one mirrored
pair per matchup. The ordinary and grouped workers sent the same
134,198 requests. We materialized 108,385 policies still pending when
their searches finished. Across 304 network searches, all 135,339
nodes and 26,949,221 edges matched. Across 98 UCT searches, all
82,953 nodes and 4,938,190 edges matched. We checked the random
generator state as well. This exercises both prior modes without
timing a GPU.

On the RTX 4060 Ti the control and both worker variants returned the
same 42 records. For each pair we hashed the request then its reply,
each prefixed by its four-byte big-endian length. A second stream
records root actions, visit counts, Q and W in legal order, P for
network search, the number of edges and the selected move. We hashed
these digests and counts in cell and index order. The three runs
matched across 2,393 plies, 979 network searches and 289 UCT searches.
Each network search used 512 simulations with exactly 511 root edge
visits. The [trace results](evaluation-search-traces.json) include the
hashes and group counts. The check used 4,058,463,601 request bytes and
341,863,592 reply bytes per run.

The first control observer assumed all groups would use a graph.
A leaf with 1,065 legal moves exceeded the limit of 1,024. The engine
ran that group one position at a time. The observer failed its final
accounting check. All 42 worker traces survived and matched the repeat.
We counted the direct path separately and reran the control before
comparing timings.

## Time under observation

| Execution | Elapsed seconds | Parent CPU seconds | Worker CPU seconds | Groups | Padded rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing workers | 111.70 | 93.60 | 210.08 | 92,641 | 19,504 |
| Ordered replies | 110.32 | 92.48 | 192.11 | 90,600 | 20,761 |
| Ordered replies and packets | 105.16 | 88.02 | 182.26 | 91,332 | 18,624 |

The observer timed every 31st call to selected worker methods and
every 17th replay at each width. Worker totals include setup and
cleanup. Each row includes one direct group. Graph timing accounts
for about 65 seconds in each run. The largest worker used 820,800 KiB
on the control, 730,572 KiB with ordered replies and 729,800 KiB with
packets. The training actors used neither change.

## Arithmetic and transport

The [arithmetic checks](evaluation-search-probes.json) covered 122,030
legal logits per model. The existing graph calculation matched single
rows at widths 1, 2 and 4 through 8. Using exactly three rows changed
976,116 legal logits and 3,669 values across eight models. Keep
padding to four. At widths 5 through 7 the independent graph medians
would save about 0.66 second on the control group counts before extra
captures. Keep the existing widths. Changing the memory layout also
lost exact agreement. Converting the immutable actor weights ahead
of time preserved results in the test but reduced the width-32 median
only from 1,184 to 1,157 microseconds. Keep actor arithmetic unchanged.

At three workers and eight lanes each, the local messaging test
measured 15,043 round trips per second with pipes, 16,962 with stream
sockets and 27,189 with local packet sockets. The two- and three-worker
tests checked 368,640 round trips across all transports. These rates
exclude game play and inference. The next comparison measures how much
of that gain reaches complete games.

## Full evaluations without tracing

Both sets used three workers with eight concurrent pairs apiece. Each
row combines two complete calls in new processes. At each sample size
we ran the rows from top to bottom, then from bottom to top. Forward,
reverse and pooled rates give games per hour from worker readiness
through the last return. The whole-call rate includes startup and
cleanup. Both pooled rates use total games divided by summed time.
CPU columns are mean seconds per call. The worker column adds the
child process times.

| Pairs per cell | Execution | Forward | Reverse | Pooled | Whole call | Parent CPU | Worker CPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | Existing workers | 2,858.94 | 2,869.76 | 2,864.34 | 2,787.13 | 90.25 | 186.69 |
| 3 | Ordered replies | 2,958.39 | 2,965.14 | 2,961.76 | 2,880.60 | 88.75 | 167.04 |
| 3 | Ordered replies and packets | 3,072.84 | 3,081.62 | 3,077.23 | 2,986.63 | 85.02 | 160.01 |
| 10 | Existing workers | 3,465.18 | 3,481.86 | 3,473.50 | 3,438.11 | 248.19 | 604.49 |
| 10 | Ordered replies | 3,547.17 | 3,616.29 | 3,581.39 | 3,544.09 | 242.52 | 543.70 |
| 10 | Ordered replies and packets | 3,802.40 | 3,800.42 | 3,801.41 | 3,759.29 | 230.19 | 513.07 |

The [individual calls](evaluation-search-timing.json) matched all
42 or 140 ordinary records, including both games in each pair. The
larger sample covered 7,990 plies each time. Only the smaller, traced
comparison above checked the intermediate decisions.

On 140 pairs, using ordered replies cut worker CPU by 10.06%
and raised the pooled benchmark rate by 3.11%. Changing
the transport then added 6.14% over ordered replies with
pipes. It shortened the entire call in both orders at both sample sizes.
Together the two changes increased the rate by 9.44%
on the larger sample and 7.43% on the smaller one.

The packet timings used a replacement channel in the measurement
process on the search commit. They justify testing the same method
in the grouped CUDA worker on Linux. Even the longer sample's
3,801.41 games per hour projects to
11.36 minutes for 720 games before fitting a report.
The measured training interval was 11.28 minutes. Test the installed
path while training runs.

## Installed worker and transport

We ran the [installed code](https://github.com/oojBuffalo/alpha-games/commit/3c31a0ca780c40b56cfea0e858f56d1ee590f94c)
on the same RTX 4060 Ti. The [measurements](packet-measurements.json)
include the inputs, the reference hashes and the training and
evaluation CPU assignments. One fresh restore supplied both arms at
both settings. It contained 16 games and 3 learner updates.

The separate 42-pair trace reproduced all 412,177 requests and replies,
979 network searches, 289 UCT searches and 500,269 root edge
visits from the network searches. We checked the decisions as well
as the scores. All 24 worker channels used Linux packet sockets.
Of 91,352 submissions, one group covering 8 rows took the direct path.
Graph submissions used 19,253 padding rows.

The two historical opponents accounted for 16.61%
of the requests and 45.46% of the submissions.
Each historical model can receive requests from only three
concurrent pairs in this sample. A group of eight for that model
is impossible here. The larger sample changes that constraint.

### Timings on the installed code

Each row is one complete call without tracing. The first column
gives worker processes and simultaneous pairs per worker.
Play time excludes setup and cleanup. Rates count games per hour.
The last two columns give process CPU seconds, summed across
children in the worker column. Every row matched the ordinary
records, including the 42-pair prefix of each 140-pair call.

| Execution | Pairs | Play, s | Call, s | Play rate | Call rate | Parent CPU | Worker CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × 12 | 42 | 110.36 | 113.15 | 2,740.10 | 2,672.57 | 87.75 | 164.83 |
| 3 × 8 | 42 | 98.43 | 101.31 | 3,072.11 | 2,985.01 | 85.21 | 159.73 |
| 2 × 12 | 140 | 313.68 | 316.51 | 3,213.51 | 3,184.69 | 245.78 | 538.08 |
| 3 × 8 | 140 | 268.81 | 271.67 | 3,749.88 | 3,710.40 | 230.43 | 515.20 |

At 3,749.88 games per hour, 672 games project to
10.75 minutes and 720 to
11.52 minutes. These estimates exclude startup,
reporting and concurrent training. The measured interval between
checkpoints was 11.28 minutes with evaluation off.

We also changed the weights to the third checkpoint of the
[batch 32 run](transfer-acceptance.md). The ordinary pool and
the faster grouped setting both reproduced the [14 previous pairs](packet-current-pairs.json),
including the opening, length and score of each game across
799 plies. The ordinary rate was 1,575.91 games/hour.
The grouped rate was 1,762.01. With only one pair per
matchup this checks the new weights without filling every group.

### Training loss

The [paired comparison](transfer-preflight.md#matched-execution)
excludes 50 fresh training games and times the next 200. OFF and
ON are training games per GPU-hour on the monotonic clock. Actor
loss uses the timestamps at the same two completions. The updates
column gives OFF then ON. Returns gives the number of complete pairs
received inside ON. A pair in progress at either boundary can take
substantial time outside this interval.

| Execution | Total pairs | OFF | ON | Loss | Actor loss | Updates | Returns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [2 × 12](packet-w2-p12.json) | 140 | 8,354.20 | 6,445.31 | 22.85% | 23.62% | 21 / 20 | 4 |
| [3 × 8](packet-w3-p8.json) | 168 | 8,288.71 | 6,360.51 | 23.26% | 23.23% | 21 / 20 | 15 |

Every process serving evaluation accrued CPU time during ON.
All 140 common records matched, covering 7,990 plies per trial.
Both saved-window readers agreed on each rate and breach. The
independent checks rejected 68 changes to the two accepted
comparisons, including altered records, incorrect step counts, different
restores and shortened coverage.

The first three-worker comparison used ten pairs per matchup.
Its [saved window](packet-rejected-w3-n10.json) reported a
23.04% breach. The [event check](packet-rejected.json)
found that actor 0's seventeenth completed game in OFF had an
earlier timestamp than its sixteenth by
120.56 milliseconds. Sorting the four logs together hid the
reversal. The check now runs [before merging](https://github.com/oojBuffalo/alpha-games/commit/91fe4de6a60e76d8ae0b503e2cdc1cf6b74a43e6)
in the preflight reader. We retained the reported failure, excluded
that comparison and started both arms again with twelve pairs per
matchup. That gave the 168-pair result above.

### Scoring during continuous training

With three workers, the call played all 84 games in
154.21 seconds at 1,960.94 games per hour. The whole
call took 158.10 seconds at 1,912.69 games per hour.
The same 42 pair records and 2,393 plies matched. Each actor
completed games before, during and after the call. Across all four
actors we counted 155, 280, and 370 games in those periods, with
23, 32, and 49 learner updates respectively.
The capacity audit rejected 28 altered inputs.

The [previous continuous sample](transfer-preflight.md#continuous-scoring-capacity)
reached 1,747.39 games per hour. The new play rate was
12.22% higher. Each rate comes from one complete call
with its build's own restore.

At the play rate, 672 games project to 20.56 minutes
and 720 to 22.03 minutes before reporting.
Both exceed the measured 11.28-minute interval. Both paired
training losses exceeded 5%. Keep M5.5 on hold. The projection
does not measure publication lag.

## Scanning a pending policy

For wide replies, check the original FP32 view with NumPy before
deferring a policy. Keep the scalar check through 64 entries to avoid
setting up an array for the shortest replies. Both paths check every
entry for finiteness on a valid policy. Neither path changes the
logits, their order or how they are normalized.

As before, normalize a policy containing any nonfinite value before
backup. This distinguishes a legal negative-infinity mask from an
invalid reply even if the node is never selected. Keep the existing
root, uniform-prior and terminal paths.

Check both sides of the cutoff, invalid values at the end of a wide
reply and exact agreement on the [full search trees](#search-equivalence).
Measure the scan alone and all 14 fixed-reply matchups in both orders
at 512 simulations. The registered training and scoring trials stay
on their original build.

### Cost of checking a pending policy

On an Apple M3 Pro with CPython 3.12.10, a random walk with seed
123456789 supplied 1,024 positions and 241,706 legal logits. We
assigned fixed scores in legal order using member 3 and the
[worker formula](scoring-workers.md#cpu-time-for-fixed-games).
Each entry below gives median CPU nanoseconds per reply across 11
rounds of 12 passes each. We shuffled the order of the checks in
each round. The last two rows are subsets of the first.

| Legal scores | Replies | Previous | Updated |
| --- | ---: | ---: | ---: |
| All | 1,024 | 3,546.63 | 856.77 |
| Up to 64 | 350 | 368.33 | 378.33 |
| Over 256 | 419 | 7,041.57 | 1,084.73 |

The scan agreed with the scalar check on 2,894 additional cases,
including arbitrary FP32 bits, extreme values and masks. A separate
replay reproduced the requests and replies in order for all 14
matchups, the 108,385 pending policies, all 304 network and 98
rollout search trees and the final random generator states.

We timed one pair per matchup at seed 271828 with the
[previous worker](https://github.com/oojBuffalo/alpha-games/commit/fb1c2b2cab3d35c873a31fd6ee2811f46dc4a7ba)
and with the updated scan. Both used the same rollout lookup.
All 16 calls made 134,198 requests each and matched every pair
record. The columns below are process CPU seconds for all 14 pairs.

| Round | First | Previous | Updated |
| ---: | --- | ---: | ---: |
| 1 | Updated | 11.8847 | 11.5988 |
| 2 | Previous | 11.8660 | 11.6585 |
| 3 | Updated | 11.6441 | 12.1131 |
| 4 | Previous | 11.7651 | 11.9518 |
| 5 | Updated | 11.2144 | 11.5482 |
| 6 | Previous | 11.2917 | 11.1253 |
| 7 | Updated | 11.2914 | 11.1645 |
| 8 | Previous | 11.3791 | 10.9978 |

Mean CPU time fell from 11.5420 to 11.5198 seconds (0.19%).
The updated scan was faster in 5 of 8 rounds. This difference is
small relative to the variation between runs.
An earlier six-round trial during the test suite measured
12.0155 and 11.7649 seconds (2.08%). We kept it separate because
other processes were active. Neither trial includes GPU inference.

To isolate the work affected, we saved the 85,899 policies checked
during one call. Their 17,687,477 scores included 28,449 replies
with at most 64 legal moves. Across 12 passes in alternating order,
the median CPU cost of checking that sequence fell from 0.2652 to
0.0745 seconds. The new scan took less time on every pass. This
measures only the checks on saved replies. Use the whole games
above to assess the effect on search.

## Normalizing the split convolution outputs

Test a separate FP32 graph outside the engine. Keep the stem
convolutions in groups of at most four and the value convolutions in
groups of one. Concatenate the results of each split before running
the corresponding batch normalization and ReLU in evaluation mode.
Try only the value head, only the stem, then both. Leave the residual
blocks, actor graphs, weights and inputs unchanged.

Check the bits before and after both activations, then compare all
logits and values against single-row inference. Use the same eight
models, 512 positions, padded groups and two live slots as the
[residual block check](scoring-workers.md#check-the-residual-blocks).
Keep width one on the ordinary path. A changed bit at any width
excludes that variant. For variants that pass, time each graph and
its transfers on checkpoint three in both orders using five sets of
192 replays. Check the actual evaluation calls during training
separately before changing the engine.

The Mac check used every sixteenth board of the 512-position walk.
We tested the three variants at widths 1, 2, 4 and 8 with seeds 17
and 4098. For the second model we also varied the frozen batch
normalization parameters and running statistics. Across the 24 cases
all 768 rows matched the CPU control at the same width. We checked
the intermediate tensors, all logits and values, and every model
parameter and buffer after the calls. The GPU checks remain open.
