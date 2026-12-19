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
