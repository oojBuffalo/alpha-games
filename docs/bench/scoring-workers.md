# CPU work between scoring requests

The [transfer measurements](training-interference.md#cpu-results) showed
a change in search speed even when the competing jobs made no GPU
calls. The next question is how much work we can remove from the
existing workers while keeping the device, CPU assignment, games,
search decisions and scoring rules fixed. Keep M5.5 on hold.

## What must agree

- During a fresh serial PUCT search, each completed descent adds
  exactly one visit to each node on its path. Check a running count
  against the actual visits at every indexed choice and after
  backup. Never retain an index into a second search. Preserve the
  lower-index tie rule, the fallback for small nodes and every
  batch with virtual losses in flight.
- Use the ordered legal reply directly when computing PUCT priors.
  Preserve the same FP32 logit order, Python arithmetic, finite
  checks and treatment of masked moves. Keep dictionary lookup for
  ordinary evaluations and mapping inputs with missing keys.
- Compare packed messages byte for byte. Keep the same 32-bit
  legal IDs, wrapping and decoding on both sides. Do not change
  the opening filter or allow a request to bypass the model.
- Keep each rollout local. If inventory updates are delayed, the
  free and legal masks must still reflect every piece immediately.
  Check the mover, skipped turns, final state, both bonuses and
  every random draw against the existing loop. Include games with
  no monomino. Compare each rank with the grid oracle.
- For all 14 matchups use a deterministic reply function on the Mac
  and one pair per matchup at S = 512. Compare the entire trees in
  both prior modes, reconstructing deferred leaves, and check all
  UCT trees and their final random states. Compare request, reply
  and record bytes with the original pool. Use fresh processes for
  the timing and tree checks.

## Timing and adoption

Start with CPU time on the same fixed games. Alternate run order
to check for startup effects. Measure costs independently and in
combination. Keep direct observations separate from estimates of
what they could save with real searches and checkpoint inference.

On the RTX 4060 Ti, use the same three-worker, eight-lane reference
as the [search investigation](evaluation-search.md#control).
Check all 42 records and every intermediate request, reply and
root decision. Use the same seeds and opening schedule. Compare
the complete uninstrumented call on 140 pairs in both orders
before claiming a speedup. Keep every valid observation.

Check GPU scheduling separately. When testing 16-bit signed
storage for legal IDs, all possible IDs must be representable and
the original validated IDs must be recovered before the gather.
Keep host messages, output precision and actor graphs unchanged.
Retain the original layout where it is required. Compare legal
scores, values and padded readbacks at every graph width. Use
the same clock, references and complete games for each timing
comparison.

A faster isolated result does not authorize production. Use the
[registered comparison](transfer-preflight.md#matched-execution)
and measure full calls during self-play on the selected build.
Check training cost, scoring time and the room for reporting at
the same setting.

## Checks on the Mac

The [host data](scoring-workers-host.json) cover a single process
on arm64 with Python 3.12.10. For fixed replies we used the 14 cells
from the [third-checkpoint comparison](amp-current-pairs.json)
in sorted cell order, seed 271828 and pair index 0 in each.
For legal list `a` and member `v`, the value is
`((a[0] * 7919 + len(a) + v * 373) % 47 - 23) / 32`.
The logit for action `i` is
`((i * 937 + v) % 23 - 11) / 8`. Both are exactly representable
in FP32. These replies isolate CPU costs. They cannot test playing
strength or predict a GPU rate.

After each of the three commits we compared complete trees
with the original search. All 134,198 requests and replies and
all 14 records agreed. We filled 108,385 deferred policies
for inspection. Across 304 PUCT searches, all
135,339 nodes and 26,949,221 edges agreed. Across
98 UCT searches, all 82,953 nodes and
4,938,190 edges agreed, including the final RNG states.

For the packet check we used a random walk seeded with 123456789.
All 1,024 messages matched, including 241,706 action IDs. The
test started with encoded board bytes and raw legal IDs. Over
11 shuffled rounds of 12 passes, the median CPU time per message
fell from 4.99 to 2.53 microseconds using a signed 32-bit struct.
Fractional and string IDs now fail during packing.

The rollout comparison used 240 full games, 600 micro games
and 600 micro games without the monomino. At each position,
including terminal states, we compared the old and new loops
from the same fresh random seed. We checked the returned state,
the length of the legal list at every draw, the chosen rank,
the final RNG state and the starting state. All 14,410 positions
and 113,583 draws matched. For 628 positions a third check played
the recorded ranks using the ordinary legal list and move function.

## CPU time for fixed games

Each call ran in a fresh process without the tree observer.
The two CPU columns give seconds. The reduction compares
the original with the changed worker within each round.

| Round | First | Original | Changed | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 1 | Original | 12.523 | 11.450 | 8.57% |
| 2 | Changed | 12.633 | 11.362 | 10.06% |
| 3 | Original | 12.678 | 11.482 | 9.43% |
| 4 | Changed | 12.712 | 11.370 | 10.55% |

Mean CPU time fell from 12.636 to
11.416 seconds, a 9.66% reduction.
Each run made the same number of requests per matchup.

## Further experiments outside the worker

After every UCT root edge has a visit, actions with exactly equal
visit counts and Q have the same UCB1 score. We tried computing
it once per distinct pair of values. The lowest action ID in each
group represents its ties. We still compare equal scores across
groups by action ID. Updating these groups on each root backup
reduced mean CPU time by 4.10% over four more rounds with the same games and alternating order.

We also tried two operations in a local C module on the full
board. One walks the 64-bit words of a legal mask to get sorted
action IDs. The other selects the requested rank and updates the
two players' masks during a rollout. Python still makes every
random draw. The two orders give CPU seconds and process peak
memory in MiB. All four experimental variants prepared
the additional table of placement effects, including the variant
that only used the action lists.

| Operation | Forward | Reverse | Mean | Peak forward | Peak reverse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 11.953 | 11.458 | 11.705 | 367.4 | 371.5 |
| Select and update rollout masks | 10.552 | 10.069 | 10.310 | 459.6 | 467.5 |
| List set bits in action order | 10.407 | 10.068 | 10.238 | 465.3 | 462.4 |
| Both mask operations | 8.838 | 8.863 | 8.851 | 462.6 | 465.5 |
| Both and group equal root scores | 8.483 | 8.463 | 8.473 | 458.2 | 463.3 |

The combined experiment used 27.62%
less CPU time. Its complete tree, reply and RNG checks matched
the original. An independent comparison of the mask operations
covered 1,827 rollout results, 24,835 draws and 3,788 masks.
Both experiments were confined to the measurement process.
The installed worker keeps the Python implementation and needs
no compiler.

## Tests during training

The current [training comparison](transfer-preflight.md#paired-results)
measures a complete execution. We need a way to distinguish costs
inside the search from costs that persist even with work prepared
in advance.

First compare the installed Python worker on the RTX 4060 Ti with
the preceding version as above. In addition to the 42-pair check,
trace all 140 pairs once on each build. Check the shorter trace as
a prefix within each matchup. Count groups separately for each
model. The two historical models see only three active pairs each
in the shorter sample. Check whether the longer sample changes
the attainable group sizes and the extrapolated transfer cost.
Test narrower legal IDs separately from worker changes.

Next run the mask and UCT experiments in disposable processes on
the same x86-64 host. Check the tree and RNG digests before timing
complete games. Time both orders at the same worker count and
measure peak worker memory. An improvement on an ARM Mac alone
cannot justify a new compiler requirement or a production switch.

### Cost of sharing the GPU

Keep all four training actors, the learner, batch size 32, their
CPUs 0–7 and the measured snapshot. Run an isolated diagnostic on
CPUs 8–11 with no pair workers. Use prefilled inputs, CUDA with
FP32 scoring, the historical third checkpoint and groups of eight.
Verify every legal score and value against ordinary FP32 before
timing. Verify the readbacks again afterwards. Keep the model and
both graph slots alive through the test.

Use the request rate implied by the 42-pair trace and the observed
11.28-minute interval for 672 games. Drive one case at that rate
and one at half that rate. Include an idle case with the model
resident. For each load compare the current completion event with
a blocking event. Do not build up an unbounded queue. Report
requests actually completed, turnaround and host CPU time.

Use a fresh bounded restore for each series. After at least 150
new games, use equal 48-second periods with four seconds excluded
at either end. Start and finish with the idle case. Run the four
active cases in a fixed shuffled order seeded with 271828 and
reverse it on a second restore. Compare whole actor games and
learner progress inside each period, with the same measurement
code in idle and active periods. Invalidate missing periods or
incomplete training coverage. Keep the timed results separate
from real scoring rates and from the paired launch decision.

## Waiting for replies in a worker

In the [matched training games](training-interference.md#matching-the-same-training-games),
45.3% of the additional elapsed time with packet sockets was outside
inference. Check whether changing how a worker waits for replies can
free CPU time. Keep this experiment outside the installed worker.

Use a single Python thread per worker to run the active games.
When a game needs a network result, suspend that game and let the
next ready channel run. Resume it only with the reply on its own
channel. Each game retains its original board, opening filter, RNG,
tree and pending request. Keep one outstanding request per game,
a single owner of the models, at most eight requests per group
and two transfer slots. Preserve the order of updates within
each search. A synchronous opponent move can hold up the other
games in that worker. Include this time.

On the Mac, the same [fixed replies](#checks-on-the-mac) reproduced
the complete trees and RNG states. With two worker processes,
eight channels apiece and local pipes, we compared all 134,198
request and reply pairs, all root decisions and all 14 mirrored
pair records. They agreed. Time from readiness to the last
record was 14.28 seconds with a thread per channel and 14.30 with
one thread serving all eight. These calls included tracing and no
GPU work. The parent also detected a setup error, a failure during
play and a worker exiting with a pair in progress. We checked that
the pool stopped its remaining workers.

Use the installed Python worker as the control on the RTX 4060 Ti.
Run the same 42-pair trace, then the 140-pair timing in both
orders. Account for thread CPU only while that game is active.
Include worker initialization, exit and monitoring in total process
CPU time. Check the record digests before interpreting the timings.
Keep the existing worker unless the complete calls improve.

## Check the effect of the sample length

Each historical checkpoint has only three active pairs in the
short sample. Ten pairs allow it to fill groups of eight.
Measure a complete 140-pair call on the installed Python worker
during training, in addition to the required 42 pairs. Use the
same restore as the paired test, the same CPUs, the selected
worker setting and the original third checkpoint for scoring.
Start after at least 150 training games. Allow 1,700 new training
games and any work already in flight. Verify complete coverage
and retain all results. If training ends too soon, extend the
training allowance on a fresh restore and record both attempts.

Compare every record with the 140-pair control. Report both time
playing and the full call with setup. A larger sample can test
how the projection changes. It cannot replace the training-loss
comparison, a complete checkpoint or the reporting budget.

## Check the residual blocks

The [two-slot measurement](training-interference.md#time-per-gpu-call)
left little time for scoring and training to overlap even with
complete groups of eight. Test whether a single GPU kernel can
carry out frozen batch normalization and ReLU, including the skip
addition in the second half of each block. Keep all convolutions,
the stem split, the value branch and the policy output unchanged.
Use only FP32 evaluation. Keep this test outside the package.

First compare 52 ways of evaluating the fixed affine transform on
the three trained M5 checkpoints, at widths 1, 2, 4 and 8. They
differ in when rounding occurs in the scale, shift and product.
Check every output bit of both normalizations in each of the eight
blocks. A single mismatch excludes a formula. If none agree, test
combining only the skip addition and ReLU.

Check any resulting kernel against the existing block outputs and
the [eight reference models](evaluation-search.md#what-to-compare)
on the 512-position walk. Require identical policy logits and values
to single-row inference. Retain partial groups, both graph slots
and padded readbacks in the checks. Keep coefficients, weights
and inputs alive until both slots are idle.

For a passing candidate compare the original and changed graphs
on the third checkpoint using the same positions as the two-slot
measurement. Use five sets of 192 replays, in shuffled then reversed
case order. Report the median for each width and order. Count host
transfers. Exclude search, dispatch and worker time. A shorter
kernel timing alone cannot qualify a new execution.

## Playing pairs in the inference process

The [CPU comparison](training-interference.md#cpu-results) found
a slowdown with two competing CPU workers even without GPU traffic.
Check whether the inference process can also play the games. This
would avoid moving a position and its scores between processes on
every request.

Use a single thread and up to 24 independent pairs. Keep the pool's
member order, historical opponent validation, seed checks and two
transfer slots. Resume each game after its own reply. A full group of
eight can launch while the next games are running. With no runnable
game, finish the oldest transfer or launch a partial group. Account
for opponent moves, including UCT, that can stall the entire thread.
Use no helper processes for play.

On the Mac we ran all 14 fixed-reply matchups with limits of 2, 8
and 24 pairs. Every call matched the multiset of 134,198 requests
and replies and all 14 pair records. With 24 lanes we also checked
all requests in order within each game pair and the root decision
digests. Tests rejected failed setup, model loading, play, submission
and readback, a short reply list, a request for the wrong member, an
invalid packet type, an empty schedule and early close. The tests
checked that the owner released its models and all suspended games.

Compare this prototype with the installed three-worker execution on
the same CPUs. Match the 42-pair trace before timing the full
140 pairs. Include model loading and shutdown. Count CPU time in
the owner only once. Compare both orders before interpreting a rate
change. Keep this experiment outside the installed evaluator.

### Let other games run during a UCT search

A UCT turn makes no inference requests. A single thread playing that
turn can leave completed transfers unread and other games waiting.
Compare the process above with a second version that pauses a UCT
search after every four completed simulations. Pause only after
backup and never after the final simulation. Retain that search's
tree, random state and remaining budget.

Put paused searches at the end of a separate queue. After launching a
transfer, resume one of them for up to four more simulations. When
there is no ready game or outstanding inference work, resume another
paused search. Apply the same 24-pair limit. Include the cost of
switching games. Check for unfinished searches at shutdown.

The Mac comparison reproduced all 304 PUCT trees, 98 UCT trees and
the final RNG states. The 24-lane test preserved the order of requests,
replies and root decisions within each pair and returned the same
14 records. We also checked this scheduling change with the local mask
operations and grouped UCT scores. All 134,198 request and reply pairs
and all 14 results still matched.

On the RTX 4060 Ti use the same 42-pair check, then time 140 pairs in
both orders against the installed workers and the uninterrupted
single-thread version. Compare the native mask prototype separately
after its x86-64 checks. For every version report play time, total
elapsed time and CPU time, including the process serving the models.

### How much work can fit in groups of eight

The short trace has six pairs against historical checkpoints. No
historical checkpoint can fill a group of eight with only three
pairs. Check whether changing the order of work could help at the
full sample size before spending GPU time on more scheduling changes.

On the Mac, play all 24 mirrored pairs in each of the 14 matchups
with the fixed replies above. Record the requested member, number
of legal actions and time spent in the game between requests. Keep
the initial and final work, including pairs with few requests.
Replay the same games with the pauses during UCT and compare every
request, reply and final record by pair. Use the first 3, first 10
and all 24 pairs per matchup.

Compare the current ordering with a version that keeps a partial
group waiting while a full one is available. Limit the number of
times a waiting model can be passed over. Compare 24 lanes with 48
to test whether more simultaneous games can help. Keep at most
two submitted groups and one outstanding request per game.
Check that every request runs once on its own model and all games
finish. Measure the fraction of requests in full groups, the number
of padded rows and the work left when fewer than eight games remain.

Use the [two-slot timings](training-interference.md#time-per-gpu-call)
only to estimate GPU work. Separate requests above the legal-ID
limit. Do not count a partial group as eight useful evaluations or
convert a model of device time into a measured scoring rate.
A change to the installed scheduler still needs complete games on
the target GPU and the training tests above.

## Group sizes across all 672 games

The [Mac replay](scoring-order.json) suggests keeping the existing
dispatch rule and 24 lanes for the single-thread GPU experiment.
Pausing UCT after four simulations needs one change. After launching
a group, give up to **three** paused searches a turn in queue order.
A search that still has work can rejoin the queue. Compare this
choice with both the uninterrupted version and the original one-turn
plan. Keep the installed evaluator unchanged.

We first played 336 pairs twice with the [fixed replies](#checks-on-the-mac),
first uninterrupted and then with 558,507 pauses. Both runs used
S = 512 and seed 271828. For each pair index from 0 to 23, submit
one pair from each of the 14 matchups in sorted order. All 336
results and all 3,099,052 request and reply byte sequences matched
in order within each pair. The largest legal list held 966 actions.
No request needed the direct path. Real checkpoint games can exceed
the 1,024-action graph limit.

### How sample size affects the estimate

We measured CPU time in the game between requests and at pauses.
We replayed that work on one simulated clock. The same process
plays the games and serves the models, with two transfer slots.
Use one serial device queue and the measured two-slot cost at the
next power of two for each group. Exclude host submission overhead
in the base estimate. The estimates below sum device work only.
They cannot establish elapsed time, a scoring rate or training loss.

The first three pairs per matchup allow at most three simultaneous
requests for each historical model. At 24 pairs per matchup, all
526,320 requests to the two historical models fit in groups of
eight with the uninterrupted schedule. All 15,468 requests in
smaller groups came when fewer than eight pairs remained unfinished.

| Pairs per matchup | Lanes | Requests | In groups of eight | Padded rows | Estimated device seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 24 | 393,477 | 73.32% | 32,034 | 53.050 |
| 10 | 24 | 1,302,467 | 96.80% | 3,691 | 154.679 |
| 24 | 24 | 3,099,052 | 99.50% | 3,491 | 365.358 |
| 24 | 48 | 3,099,052 | 99.73% | 2,187 | 364.892 |

Doubling the number of lanes saved less than half a second of
estimated device work over 672 games. Normally the fullest queue
goes first until the oldest queue has waited two milliseconds.
Letting a full group pass that waiting queue up to three times
had no effect with 24 lanes and the full schedule. At three pairs
per matchup it reduced the uninterrupted full-group share to
67.84%.

### How much UCT work to resume

One turn after each launch allowed the queue of paused games to
grow until it held all 24 lanes. That left too few games making
inference requests. The short test missed much of this effect.
With one turn per launch, 69.17% of requests ran in full groups
on the short test and 49.47% did so over the full schedule.

| Turns per launch | Most games paused | In groups of eight | Padded rows | Estimated device seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 49.47% | 381,784 | 454.923 |
| 2 | 19 | 94.84% | 34,743 | 373.158 |
| 3 | 8 | 99.19% | 4,881 | 365.857 |
| 4 | 7 | 99.19% | 6,269 | 365.852 |

Three turns brought the estimate within 1% of uninterrupted play
at 24 lanes. One and two turns both exceeded that margin.
This is an exploratory choice for the next test.
Halving and doubling simulated game costs preserved the dispatch
sequence for each of the four limits. So did adding 40 microseconds
per submission and 6 per game resume, then doubling both additions.
These are sensitivity checks with assumed costs.

We then ran the game code with three turns per launch and 24 lanes,
using the recorded CPU intervals and simulated device clock. The
42-pair run matched all 66,979 group submissions. The 336-pair run
matched all 392,094 submissions, including slot, model, group size,
pair and request order. Both runs reproduced the original request
and reply bytes and all pair results.

In the [data](scoring-order.json), each member's eight counts give
the numbers of groups of sizes one through eight. Zero slices means
uninterrupted play. `installed` and `limited` identify the two queue
rules within this single-process experiment. `tail_rows` counts
requests submitted with fewer than eight unfinished pairs.
The sensitivity rows use 24 lanes and the original queue rule.

### Check the last member separately

The third member used above has two historical opponents. Members
10 through 30 have three. At member 30 they are members 1, 22 and
29. Test whether the choice of three turns holds for the last
member's full 15 matchups and 720 games.

Use the same seed, fixed replies, four-simulation pauses, 24 lanes,
two slots and group costs. Recompute the cells from the evaluator
and check the first pair of every cell with ordinary synchronous
play. Compare the uninterrupted and paused games for all 360 pairs.
Require identical pair results and ordered request and reply bytes
within each pair. Keep any group over the graph limit separate from
the device estimate.

The live evaluator submits by cell, then pair index. The previous
replay submitted by pair index, then cell. Before play the pool
sorts its pending tasks. Check that both submission orders lead to
the same dispatch sequence. Compare zero, one, two, three and four
turns. Use the same 1% margin on estimated device work relative to
uninterrupted play. Finally run the actual game code with three
turns in live submission order against the simulated clock. Check
every batch and result. Reserve throughput and training conclusions
for the hardware test.

### Results for member 30

Three turns also met the 1% margin at member 30. Continue with
that limit in the single-thread GPU test. Two turns exceeded the
margin by 0.39 percentage points. Allowing a fourth turn saved
0.24 seconds of estimated device work over 720 games.

The synchronous control covered all 360 pairs. The uninterrupted
and paused runs agreed with it on every result and all 3,742,798
request and reply byte sequences in order within each pair. There
were 568,218 pauses. The largest list contained 958 actions.
No request exceeded the graph limit.

| Turns per launch | Most games paused | In groups of eight | Padded rows | Estimated device seconds |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 99.82% | 821 | 440.387 |
| 1 | 23 | 57.16% | 388,486 | 530.811 |
| 2 | 18 | 97.06% | 19,797 | 446.518 |
| 3 | 8 | 99.60% | 2,937 | 440.787 |
| 4 | 7 | 99.69% | 2,560 | 440.546 |

At three turns, all 813,960 requests to the three historical models
ran in groups of eight. The two submission orders gave the same
dispatch sequence at each limit. For zero and three turns we
halved and doubled game time, then tested both sets of submission
and resume costs above. All eight checks kept the same order as
their controls. Running the game code with three turns in live
order reproduced all 470,169 submissions, all ordered request
and reply bytes and all 360 pair results.

The last member required 20.77% more requests and an estimated
20.48% more device work at three turns than member 3. The pair
seeds and opponent list both changed. These two samples cannot
isolate the cost of one more historical opponent. Use the full
15-matchup schedule when checking the room left for reporting.
This [replay](scoring-late.json) uses fixed responses and the
same simulated device costs as above. It gives no measurement
of live scoring speed or training loss.

In the data, each list in `groups_by_model` gives counts by group
size from one through eight. Turn zero means uninterrupted play.

### Can a single queue keep up with the last member?

Use the whole member 30 workload to size the next hardware test.
First count the requests per second needed in the two
[measured publication intervals](transfer-pace.json). Leave the
two clocks separate. Check how much time remains if the measured
[two-slot call costs](training-replay-costs.json) add without
overlap. Use the actor replay counts per game and the actual
number of training games between publications. Show the effect
of reserving 30 and 60 seconds for setup and reports.

Then test the timing assumption on the two 12-second
[recordings](training-arrivals.json). Use each actor's first
submission, call sizes and gaps after its own completions.
Keep the original duration for eager calls and assign them no
device cost. Compare a serial calculation with the measured
actor-only and full-group controls before using it for planning.

Replay all 720 fixed-response games with a single serial device
queue. Start the four actor traces together, preserving their
relative offsets. Repeat each trace after its last completion,
including its measured time outside the first and last requests.
Keep each recording separate. Measure time to finish scoring and
compare actor time for the same completed calls with no scoring.
Compare arrival order with giving ready actor calls priority
before each new group. Never interrupt a running group.

Check uninterrupted play and three turns, with two scoring slots.
Halve and double game CPU costs as a sensitivity check. Compare
with no actor work and match the dispatch log from the earlier
replay. Count every actor and scoring call. If the actor control
differs from the hardware, give the discrepancy along with the
simulated results. The calculation omits the learner, operating
system scheduling and GPU overlap. It cannot qualify a launch.

### Time available at member 30

Use **5,529 requests per second** as the next full-group device
load. Retain the 4,871 requests/s control and its half-load case.
At the measured cadence even a 30-second allowance for startup
and reports raises the first target to 5,785. Size the actual run
with real model replies and include the learner and reporting.

The two clocks covered the same 2,900 training games and two
publication intervals. At 153.57 ms of graph time per game,
1,450 games need about 222.67 seconds. The three-turn replay
needs another 440.79 seconds for scoring graphs. The last column
subtracts both estimates and the allowance from one interval.
These estimates exclude training calls outside the captured
graphs and assume the device cannot overlap the two jobs.

| Clock | Interval, s | Allowance, s | Requests/s needed | Seconds left |
| --- | ---: | ---: | ---: | ---: |
| Actor | 676.97 | 0 | 5528.8 | 13.51 |
| Actor | 676.97 | 30 | 5785.2 | -16.49 |
| Actor | 676.97 | 60 | 6066.5 | -46.49 |
| Observer | 700.13 | 0 | 5345.9 | 36.67 |
| Observer | 700.13 | 30 | 5585.2 | 6.67 |
| Observer | 700.13 | 60 | 5846.9 | -23.33 |

On the two 12-second recordings, the serial simulation of the
[hardware controls](training-interference.md#one-process-serving-both-streams)
underestimated summed actor time by 1.30–1.52% alone and by
0.97–0.98% with scoring. It gave 2.79% pooled actor rate loss with
full groups compared with 2.36% measured. This control uses
single-slot times and the original scoring demand. Treat small
differences between the simulated times with caution.

The next table uses two-slot call times and plays all 720 games
on the simulated clock. For each of the four actors, compare
the same number of completed calls alone and with scoring.
Rate loss is one minus the ratio of the summed actor durations.
We replayed each recording separately for a whole schedule.

| Turns | Queue rule | First, s | Second, s | First loss | Second loss |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | Arrival order | 775.30 | 783.80 | 8.82% | 9.30% |
| 0 | Actors first | 803.56 | 814.87 | 2.38% | 2.51% |
| 3 | Arrival order | 669.31 | 677.70 | 9.57% | 10.09% |
| 3 | Actors first | 696.23 | 708.28 | 2.74% | 2.86% |

Three turns reduced idle time to 13–15 seconds from 82–85 seconds
at the original CPU costs. Prioritizing the actors with three
turns kept both simulated actor losses under 3%, but scoring took
longer than the 676.97-second interval in both cases. Even halving
game CPU time left 677.77 and 689.90 seconds of elapsed work.
The 700.13-second clock would leave 3.90 seconds for other work
on the first trace and fall 8.14 seconds short on the second.

An independent replay reconstructed all 30 cases from six ordered
logs of submissions, waits and game time. It matched all 4,813,379
simulated actor calls in aggregate, the completion times and the
count of each group size. The [data](scoring-traffic.json) use
recordings 0 and 1 in the order above. The input clocks and
calibration durations use nanoseconds where marked.

Keep the three-turn experiment. Measure actual GPU cost at the
higher load before drawing conclusions about the training limit.
The queue model cannot establish the live training loss.

The [follow-up with narrow IDs](scoring-margin.md) uses the same
three-turn workload with matched transfer measurements and a
preparation charge for each group. Keep those estimates separate
from the full-group GPU checks above.

## Test build and restore

On the [tested code](https://github.com/oojBuffalo/alpha-games/commit/cb1534b125031452c4c20f1ddf6dacb39dd1f5f9)
the targeted suite passed 849 tests on the RTX 4060 Ti. The full
suite passed 2,596 tests with four skips for tests that require
a host without CUDA. Ruff passed on both hosts. The Mac passed
2,587 tests with 13 skips.

We kept [both attempts](worker-restore.json) to create the training
snapshot. Both used the same script, four actors, seed 4096 and the
batch 32 configuration. The target was 12 games plus work in flight.

- **Excluded.** Seventeen games completed. Actor 1, actor 2 and the
  learner had records 638.91, 158.71 and 493.85 milliseconds past the
  recorded end of the segment. The launcher rejected this snapshot
  before either arm of the training comparison.
- **Selected.** Sixteen games completed. All five child logs were
  ordered within the segment. The resume bundle and the learner
  log both showed three steps. All 19 batch normalization counters
  agreed. The optimizer, AMP scaler and replay passed the restore
  checks.
