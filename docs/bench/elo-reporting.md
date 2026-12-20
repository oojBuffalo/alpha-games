# Time to fit an evaluation report

The evaluator scores a member, then recomputes the joint Elo curve
and its confidence intervals from all completed members. The final
30-member report fits 94 ratings to 438 cells, once for the point
estimate and once for each of 1,999 paired bootstrap replicates.
Game benchmarks exclude this work. A slow report can still delay
evaluation of the next member.

## Locating the crossing

The procedure below describes the December 17 solver. The
[new predictor](#predicting-a-rounded-score) uses the same
comparison with a longer walk and a wider range of guesses.

The solver uses up to five Newton steps to predict a rating. The
prediction can be wrong. Score it with the ordinary sum and walk
toward the crossing in steps of 1, 2, 4, 8, 16, 32 and 64 times the
spacing at the estimate. Stop on the first change of comparison.
This brackets the exact threshold even if several ratings give
the same rounded expected score. A tie always belongs to the upper
side. Both endpoints must be inside the original bracket.

Keep the original 80 bisections when either bound on magnitude
fails, a probe would leave the bracket or no crossing is found.
That includes any case requiring bracket expansion. The solver
does not use an error tolerance to accept a predicted rating.

## Why the final midpoint is unchanged

In either bracket the lower score is strictly below the target and
the upper score is greater than or equal to it. As in the earlier
shortcut, monotonicity keeps the same first representable rating
that reaches the target. Once the endpoints are adjacent, the
rounded midpoint is fixed. The iteration limit matters near zero,
where 80 halvings can end before this happens.

1. The current rating has magnitude at most 8,192. Both brackets
   lie within ±16,384 and start at most 1,600 points wide. Each
   rounded midpoint adds at most 2⁻⁴⁰ to half the previous width.
   After 60 halvings the width is below 2⁻³⁸.
2. The prediction has magnitude between 2 and 8,192. The walk
   stays within 127 spacings of this value. The crossing therefore
   has magnitude above 1. By step 60 the remaining interval, if
   still open, is far from zero. Its smallest representable spacing
   `h` is at least 2⁻⁵². Even across a power of two the largest
   spacing is at most `2h`.
3. At most 2¹⁴ units of `h` remain. Each further halving adds at
   most one unit of rounding to half the width. After 16 more
   halvings fewer than three units remain. Two units are either
   one gap or two equal gaps. One further step suffices in the
   latter case. Both searches have reached the same adjacent
   endpoints by step 77.

## Checks on the smaller bracket

Run the [reproduction command](#reproduce-one-scenario) below on CPython
3.12.10, Apple M3 Pro. Each trial replays all 438 cells with 24 pairs
apiece and fits all 94 ratings on the point sample and every bootstrap
replicate. The same byte ordering reproduced all three digests below.
The timings include the fit and resampling. Each is one observation
with other local tests active. The earlier timings came from a separate
run on December 14.

| Final assumed Elo | Seconds on December 17 | Ratings matching the 80-step reference |
| ---: | ---: | ---: |
| 900 | 270.49 | 188,000 / 188,000 |
| 1,300 | 315.14 | 188,000 / 188,000 |
| 1,800 | 388.79 | 188,000 / 188,000 |

A separate scalar comparison checked 109,720 coordinates per interpreter
on CPython 3.11.12, 3.12.10, 3.13.5 and 3.14.0. It included neighboring
floats at powers of two, nearly tied scores, bracket expansion and large
warm starts. The new solver, the earlier shortcut and the original
80 steps matched exactly within each interpreter. The expected-score
sum can differ across Python versions.

### Full report with draws

The CLI check used an entirely synthetic store. Starting from the
1,300 trajectory below, for each game draw a uniform random number
and award half a point if it is below 0.1. Otherwise use a second
uniform draw to award a win with probability `p`. Store the two-game
sum under the cell's seed and pair index using the normal writer.
Use one-ply placeholder game records. With the last cell still open
the snapshot covered 29 members, excluded member 30 and reported
no contrast. After completion all 10,512 pair records were present.

Run `scripts/run_eval.py <config> --report` against this same snapshot,
with evaluation seed 271828 and 1,999 resamples. The earlier code
at `81bc020` took 546.70 seconds and the smaller bracket took 259.41
seconds. Both commands emitted byte-identical terminal output,
Elo curves and verdicts, including the confidence intervals, trend
and decision. These synthetic reports exercise calculation only.
No played game, production score or liveness observation came from them.

| Artifact | SHA-256 |
| --- | --- |
| Snapshot fingerprint | `6652f8cf6f509f38fcbdf4501a50230d1157a183994b08c535f5f68a95f08480` |
| Curve | `6882515d6c760bb497035c7fe606af8dac812ed24b217fabb5da3930bf3008dc` |
| Verdict | `a7d012ab01ecd3e1ba54dd34f3ae493d8598eceba0a1ea33ce36c59a62dc3a6a` |
| Terminal output | `b0a7f02bab0dc2d65dae606b02c267e45fa31af4db83391f88cf3ff50643f9e7` |

## Earlier shortcut in [#129](https://github.com/oojBuffalo/alpha-games/pull/129)

Each coordinate update searches for the rating whose expected score
matches its observed score, holding all other ratings fixed. In
[the earlier fitter](https://github.com/oojBuffalo/alpha-games/blob/81bc020a7aec57af8b60320cfc6faa7c7de71c88/core/elo.py), up to five Newton steps predict which
half to take in each of the first 48 bisections. The estimate itself
never becomes a rating.

Run those 48 halvings on a copy of the bracket. If the resulting
endpoints are `a` and `b`, every proposed lower midpoint was at most
`a` and every proposed upper midpoint was at least `b`. Expected score
increases with rating. Checking `expected(a) < actual <= expected(b)`
with the original sum verifies all 48 decisions, including the side of
an exact tie. On a miss the fitter starts over from the untouched
bracket. Once a midpoint rounds to an endpoint, either update yields
the same final midpoint.

## Full synthetic schedules on December 14

On 2026-12-14 UTC, the CPU test used CPython 3.12.10 on an Apple M3 Pro
and the three illustrative trajectories from the
[joint precision diagnostic](../../scripts/verify_joint_precision.py).
All forms start at 100 Elo. Each scenario draws 24 pairs of independent
win/loss outcomes per cell, then resamples the pairs together. The
assumed strengths and outcomes serve only to exercise the calculation.

| Final assumed Elo | Original s | Updated s | Speedup |
| ---: | ---: | ---: | ---: |
| 900 | 3433.43 | 638.22 | 5.38× |
| 1,300 | 3692.02 | 688.36 | 5.36× |
| 1,800 | 4262.36 | 839.88 | 5.07× |

The timer covers the point fit and all warm-started resamples, excluding
game play, file I/O and the final summaries. Each table entry is the elapsed time
for one run. The original cases ran concurrently. A fourth process ran
the updated cases in sequence. Other tests ran concurrently, so CPU load varied.
These timings do not establish GPU throughput, lag or production
readiness.

All 564,000 ratings (94 binary64 values × 2,000 fits × 3 scenarios)
matched the output of the
[original implementation](https://github.com/oojBuffalo/alpha-games/blob/92426468a6eab438498be02350e3d9ff0b72205f/core/elo.py) bit for bit.
The per-checkpoint intervals, final contrast, confidence interval,
decision and trend statistics agreed as well. The SHA-256 digests below
cover the ratings, sorted by agent within each fit, point estimate first.

| Final assumed Elo | SHA-256 of both rating streams |
| ---: | --- |
| 900 | `24b40bdb084123791b33f8bbd33dfb7a96eb7dd5df4f3aa69e26838da6f28ab0` |
| 1,300 | `d55709701685dec92237102303ce07b43c9d6203cf6e770a5189a043478abd04` |
| 1,800 | `cdd1ae4d7a7ad89c6c98249b73e7e68f5e0ddedbfd3ab3f07e3ff5d71fe17609` |

The [coordinate tests](../../tests/test_elo_bisection.py) include wrong
predictions, expanded brackets, draws and mixed-direction matches.
A separate end-to-end check regenerated the 1,999-replicate report
from 936 actual micro-board pairs across three test checkpoints. The
CLI produced byte-identical Elo and verdict files.

## Reproduce one scenario

Run this from each checkout on the same interpreter. Substitute
`1300` or `1800` for `900` to check the other trajectories. The
example resamples the score of each mirrored pair directly. A full
report resamples the records carrying those scores. The example reproduced
all three digests.

```sh
python3 - 900 <<'PY'
import hashlib, random, struct, sys, time
from core.elo import fit_elo
from core.eval_run import required_cell_ids
from core.eval_stats import bootstrap_seed
from core.seeding import derive_seed
from games.registry import build_eval_profile

end = int(sys.argv[1])
profile = build_eval_profile("blokus_duo")
truth = {"random": 0, "largest-piece": 120, "mobility": 250, "uct-rollout-v1": 380}
stream = random.Random(4096)
cells = {}
for j in range(1, 31):
    for f in (5, 6, 7):
        truth[f"rung{f}-v1-{j}"] = 100 + (end - 100) * (j - 1) / 29
    for cid in required_cell_ids(j, profile, tuple(range(1, j + 1)), 30,
                                 (5, 6, 7), eval_sims=512):
        a, b = cid.split("|")
        p = 1 / (1 + 10 ** ((truth[b] - truth[a]) / 400))
        cells[cid] = [(stream.random() < p) + (stream.random() < p) for _ in range(24)]
assert len(cells) == 438

def fit(rng=None, start=None):
    matches = []
    for cid in sorted(cells):
        scores = cells[cid]
        if rng is not None:
            scores = rng.choices(scores, k=len(scores))
        matches.append((*cid.split("|"), sum(scores), 48))
    return fit_elo(matches, anchor="random", initial_ratings=start)

t = time.perf_counter()
point = fit()
rows = [point]
for i in range(1999):
    seed = derive_seed(bootstrap_seed(271828), "replicate", i)
    rows.append(fit(random.Random(seed), point))
print("elapsed", time.perf_counter() - t)
data = b"".join(struct.pack(">d", row[a]) for row in rows for a in sorted(point))
print(len(data), hashlib.sha256(data).hexdigest())
PY
```

## Work repeated in every fit

Keep the [same search for the score crossing](#locating-the-crossing)
and the [same parallel fit order](parallel-reports.md). Reduce the
cost of work surrounding those comparisons. The point estimate and
each of the 1,999 bootstrap replicates have a different set of scores.
Build the following data separately for each fit.

- Use the existing opponent lists to walk the graph from the anchor.
  Visit both directions of each matchup once. Retain the sorted error
  message for a disconnected component.
- Sum an agent's scores once after aggregating reversed matchups and
  adding the virtual draws. Preserve each opponent's game count and
  position in that list. Resolve the opponent's current rating at every
  coordinate update, including earlier moves in the same sweep.
- Evaluate each expected score with the same operations and the same
  ordered Python `sum`. Materialize the terms once per probe to avoid
  resuming a generator for every opponent.

Compare fresh copies of the 30-member Micro-Blokus rehearsal. Use
one process and three processes for the baseline and the changed
build. Alternate the builds at each process count. Require exact
agreement with the serial control for all 188,000 binary64 ratings,
the full published curve, verdict and original input files. Treat
these timings as a check on reporting alone. They cannot qualify a
self-play or evaluation execution.

## Replaying the full report

On macOS with CPython 3.12.10, compare [the grouped evaluator](https://github.com/oojBuffalo/alpha-games/commit/d8df5e49882dc4bedd98f90c3139273af31a560b)
with [the updated solver](https://github.com/oojBuffalo/alpha-games/commit/9aabbc59dee39e4c1d88a74003ed134aa4f91da2).
Each process count has one comparison in each order. The [measurements](elo-neighbors.json)
time the locked report call, including publication. They exclude creating
the private copy and hashing files before and after the call. Each run
checked the ratings against the same serial control as they arrived.

| Processes | Previous runs (s) | Updated runs (s) | Previous mean (s) | Updated mean (s) | Time saved |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | 170.91, 170.61 | 142.58, 142.12 | 170.76 | 142.35 | 16.64% |
| 3 | 60.91, 61.31 | 51.25, 51.14 | 61.11 | 51.20 | 16.22% |

All eight runs reproduced all 188,000 ordered binary64 ratings and both
published files exactly. All 4,490 files in each copy matched the original
afterward. The 30 members played 10,512 pairs on the reduced board at
S = 4. That verdict remains non-authoritative. Two observations per
setting give a local timing comparison. They do not predict the cost
of the final report on the RTX host.

## Interpreter checks

Generate 96 connected graphs with seed 261217. Each starts with a
spanning tree on 3, 6, 12 or 24 agents. Include reversed and repeated
matchups, extra edges, one-sided outcomes and draws. Vary the anchor,
start with or without initial ratings and run with sweep limits of
1, 6 and 10,000. Compare the previous and updated solvers in the same
interpreter, feeding each a fresh iterator.

All 576 fits and 6,480 ratings matched bit for bit on each of CPython
3.11.12, 3.12.10 and 3.13.5. The last two interpreters also agreed
with each other. On both builds, Python 3.11.12 differed from 3.12.10
on 3,475 ratings by at most 7.498e-9 Elo. Keep the interpreter
fixed when checking the exact binary results.

## Predicting a rounded score

A slow report uses time the live evaluator needs for the next
checkpoint. The single-thread scoring experiment would use the
serial reporting path. Improve both serial and parallel reports
without changing a rating, the 1,999 resamples or how the evaluator
publishes them.

### What the prediction can change

Use the fact that the score comparison puts a tie on the upper
side. In real arithmetic the sum can reach the rounding boundary
half a spacing below the target. Estimate that gap from the
preceding representable score. Sum the negative target with the
expected contributions to keep more of the residual. The size
of the improvement depends on how the interpreter sums floats.
Use the natural exponential for the prediction only. Neither the
estimated gap nor the Newton stopping point determines a rating.

For every comparison keep the original power of ten, reciprocal,
multiplication by game count and ordered Python sum. Require
both sides of the crossing to be verified. If the prediction
fails, keep the original fallback including bracket expansion.

### Extending the verified interval

Try up to ten steps of doubling size for guesses with magnitude
from 0.25 through 8,192. Keep the original limit on the current
rating. The [midpoint argument](#why-the-final-midpoint-is-unchanged)
still gives a width below 2⁻³⁸ after 60 halvings. Even at the
largest allowed spacing, a walk of at most 1,023 spacings from
the guess leaves the crossing above 0.125 in magnitude.

At that point the smallest spacing `h` in the remaining interval
is at least 2⁻⁵⁵ and the largest is at most `2h`. The width in
units of `h` is below 2¹⁷. Each step at most halves that width
and adds one unit, so 17 more steps leave fewer than three units.
Two units are either one gap or two equal gaps. One more step
suffices. Both searches therefore finish within 78 steps. Keep
all 80 iterations available near zero, when a bound fails or
when a crossing cannot be verified.

### Comparison plan

Compare the current [report implementation](https://github.com/oojBuffalo/alpha-games/commit/bf9179c6b3e657f73c8b25925e8ace8b27d00ebd)
with the candidate on fresh copies of the same 30-member rehearsal.
Check all 188,000 ratings against the original serial byte stream
while building each report. Include acquiring the report lock,
publishing the files and shutting down the workers. Exclude copying
and hashing the inputs. Use one and three processes, once per
build in each order. Verify all 4,490 files after each call.
The earlier experiments choosing a predictor used short prefixes
of these data. Keep those timings separate.

Compare individual coordinates with the original 80 steps on
CPython 3.11 through 3.14. Exercise both signs, powers of two,
the new cutoffs, deliberately bad predictions, initial bracket
expansion and tied scores. Compare complete fits and forced early
stops in the same interpreter. Replay all three
[synthetic schedules](#reproduce-one-scenario) on CPython 3.12
and check the draw-heavy CLI example separately. This tests
reporting cost and accuracy. It cannot establish scoring capacity
during training.

### Full report results

On an Apple M3 Pro with CPython 3.12.10, the [updated predictor](https://github.com/oojBuffalo/alpha-games/commit/17fcd069bd98bd795b811033737212d4ec10d868)
saved about a third of the time to publish the report. The
[measurements](elo-prediction.json) list the eight runs in order.

| Processes | Previous runs (s) | Updated runs (s) | Previous mean (s) | Updated mean (s) | Time saved |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | 141.36, 140.99 | 92.71, 92.41 | 141.17 | 92.56 | 34.43% |
| 3 | 50.93, 50.91 | 34.02, 33.72 | 50.92 | 33.87 | 33.49% |

All eight runs reproduced every rating in order and left all 4,490
files byte-identical to the control, including the curve and verdict.
On a shorter report with 39 replicates, the checker detected a
change to the next representable rating in the point estimate and
in the first, middle and last replicates. It also caught a swap
of the first two replicates.

The rehearsal contains 10,512 mirrored pairs on Micro-Blokus at
S = 4. Its verdict remains non-authoritative. Two measurements per
setting on the Mac cannot predict the report time while sharing
the RTX host with training.

### Fewer score calculations

We separately counted visits to opponent entries for the point fit
and first 48 resamples on CPython 3.12.10. Both solvers made 380,556
coordinate updates. Each visit computes one opponent's contribution
to the score.

| Work over 49 fits | Previous | Updated |
| --- | ---: | ---: |
| Contributions in score comparisons | 16,945,870 | 10,082,925 |
| Contributions in predictions | 6,290,918 | 5,760,165 |
| Updates needing just two comparisons | 102,654 | 197,023 |
| Updates needing at least 50 comparisons | 6,450 | 355 |

The new predictor reduced contributions in comparisons by 40.50%
and total contributions by 31.82%. The two kinds of contribution
have different costs. The timing runs above exclude this counting.

### Accuracy checks

We compared both solvers with the original 80 bisections on
CPython 3.11.12, 3.12.10, 3.13.5 and 3.14.0. Each interpreter
gave exact matches on 134,160 coordinates and 1,512 forced
predictions at and near boundary values. The first set includes
85,525 results more than 800 points from the current rating.

We also tested both solvers on 128 connected graphs with 3 to 24
agents, two starting conditions and sweep limits of 1, 6 and 10,000.
All 8,640 ratings matched across the 768 fits. The 49 rehearsal fits
matched as well. Compare results within one interpreter. Python 3.11
gave different rating bytes from Python 3.12 on both solvers.

On CPython 3.12.10, all 564,000 ratings from the [three synthetic
schedules](#full-synthetic-schedules-on-december-14) matched the
original digests. The [CLI example with draws](#full-report-with-draws)
reproduced the terminal output and all 449 files.

## Reusing game counts in score comparisons

After combining repeated matchups and adding the virtual draw, convert
each game count to a float once when preparing the coordinate updates.
Keep the exact integer counts during aggregation. The same count
multiplies many expected win fractions during a fit. Python already
converts the integer to a float for each of those multiplications.

Compute the exponent with `other - rating` in place of
`-(rating - other)`. For finite binary64 inputs, subtraction with
rounding to nearest preserves the magnitude when the arguments swap.
An exact tie can change the sign of zero. Both exponents give one
when raising ten to that power. Preserve the subsequent division,
power of ten, reciprocal, multiplication and ordered sum, including
the comparison at equality. Leave the predictor and stopping rules
fixed.

Compare the new code with the [previous solver](https://github.com/oojBuffalo/alpha-games/commit/9dfef39f749bfe33ea802f7d39ef201bea9cc253)
on the same 30-member rehearsal. Run the complete report twice per
build with one process and twice with three, reversing build order.
Require matching bits for all 188,000 ratings in each run. Check
every file against the original 4,490 digests. Repeat the coordinate
and graph comparisons on each supported test interpreter. Include
ties, repeated and reversed matchups and counts near the boundary
of exact integer representation in binary64.

### Report times with prepared game counts

The [eight calls](elo-weights.json) used the same 30-member
Micro-Blokus rehearsal on the Apple M3 Pro with CPython 3.12.10.
Each call timed the complete report under the lock, including
1,999 bootstrap replicates. The pairs were already on disk.
The [updated build](https://github.com/oojBuffalo/alpha-games/commit/11fc6420f309cd6ca667139116d1d83785e002aa)
kept the predictor from the preceding comparison.

| Order | Build | Processes | Elapsed seconds |
| ---: | --- | ---: | ---: |
| 1 | Previous | 1 | 93.80 |
| 2 | Updated | 1 | 83.80 |
| 3 | Updated | 3 | 32.42 |
| 4 | Previous | 3 | 36.31 |
| 5 | Previous | 3 | 35.36 |
| 6 | Updated | 3 | 31.43 |
| 7 | Updated | 1 | 85.65 |
| 8 | Previous | 1 | 93.49 |

| Processes | Previous mean | Updated mean | Time saved |
| ---: | ---: | ---: | ---: |
| 1 | 93.64 s | 84.73 s | 9.52% |
| 3 | 35.83 s | 31.93 s | 10.91% |

All eight calls reproduced the same 188,000 binary64 ratings in
order. Each copy matched the original 4,490 file digests after the
call. We checked each measurement against its solver and driver
and rejected 138 altered sets of records. These timings exclude
game search. This four-simulation fixture cannot establish how fast
a training checkpoint can be evaluated on the GPU.

Both solvers matched the 80-bisection reference on each interpreter
in the [accuracy checks](#accuracy-checks). In addition to the
134,160 coordinates and 1,512 forced estimates, we checked 2,394
cases with game counts within nine of powers of two from 2^43
through 2^63. The 768 graph fits and the first 49 rehearsal fits
matched within each interpreter. On CPython 3.12.10 the three
synthetic schedules matched the original 564,000 ratings, and
the CLI with draws reproduced all 449 files and its terminal output.
