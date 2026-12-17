# Serial PUCT selection on wide boards

The evaluation ladder starts a new 512-simulation search at every
network search move. On the full board the opening has 828 legal
actions, and a simulation visits at most one root edge. Scanning every
unvisited edge repeatedly costs CPU time while the GPU waits for the
next observation.

## Selection rule

Keep D11 unchanged. In one serial descent, no earlier simulation is
still in flight. An unvisited edge has Q and N equal to zero. Its
score is therefore `c * P * sqrt(total)`. For finite positive c,
multiplication by the same nonnegative factors is monotone in P.
The highest remaining prior supplies the best unvisited score.
Different priors can round to the same score. Check the tied scores
in the same arithmetic order as the full scan and choose the lowest
legal action ID. Compare against every visited edge with the original
formula. At zero visits every score is zero.

Use this shortcut only for a fresh, noise-free, batch-one search
with a scalar evaluator and at least 32 legal edges at the node.
Keep ordering data local to one call. A retry, a new root or a
resumed search must never see a stale index. The ordinary scan handles
virtual visits, batched evaluation, root noise, continuations and
narrow nodes. Neither branch changes priors, visits, backups, game
state, inference or the number of simulations.

## Validation before measuring

1. Compare the selected edge with a full scan at every descent in
   fresh searches. Include both prior modes, zero priors, equal
   logits, adjacent floats that tie only after multiplication, no
   remaining unvisited edges and cancellation of a failed evaluation.
   Check that continuations, noisy roots and parallel batches take
   the ordinary path.
2. On full Blokus Duo, take positions 0, 5, 10, 15, 20 and 24 from
   a uniform walk seeded with 4096, resetting on terminal states.
   Use a fixed D5 network at S = 512 for both prior modes. Record each
   evaluation in order, including its exact position. Replay the same
   responses in fresh searches with each implementation. Require exact
   leaf order, root visits, action values and chosen actions.
3. For the host timing, alternate which implementation runs first
   over eight rounds of the complete sample. Report medians by prior
   mode. The timing excludes network computation. Only retain an
   optimization that reduces median time in each mode. Record the
   timing limits separately from production throughput.

## Recorded checks

On the M3 Pro, Python 3.12.10 and PyTorch 2.9.0, use one torch thread,
`torch.manual_seed(17)` and `Network(NetworkConfig.from_game(game)).eval()`
with the full Blokus Duo board. The walk samples uniformly from sorted
legal IDs with `random.Random(4096)`. The six positions have 828, 451,
322, 126, 30 and 5 legal actions.

Run the [original selector](https://github.com/oojBuffalo/alpha-games/blob/c582a1c69900d9279a652dd185543540a2dd278a/core/mcts.py)
against the network and retain the ordered leaf states, values and
legal logits for each of the twelve searches. For each timed run,
start a fresh tree. Have the evaluator assert the next state and
supply that exact reply. Require that it exhausts the sequence and
that the final action, root values and visit counts match the
original. This replay is a timing fixture only. The running harness
still evaluates every requested state.

Both builds produced identical decisions across 5,190 leaf evaluations
and 1,272,157 legal logits. The digest in the [measurements](serial-puct.json)
covers each chosen action, action values, visit counts and budget in
sample order, serialized by `json.dumps(results, sort_keys=True)`.
Each comparison ran all twelve searches eight times per selector.
Time the search call with `time.perf_counter()`. Sum the six times
per prior mode in each round, then take the median. The original scan
ran first on even rounds starting at zero.

| Adapter | Priors | Scan, s | Ordered, s | Time saved |
| --- | --- | ---: | ---: | ---: |
| Branch base | Learned | 2.9603 | 2.9272 | 1.12% |
| Branch base | Uniform | 2.8613 | 2.8410 | 0.71% |
| Combined | Learned | 0.2907 | 0.2419 | 16.77% |
| Combined | Uniform | 0.2278 | 0.1764 | 22.58% |

The branch base uses the original rules implementation. The second test
uses the [combined board and network](https://github.com/oojBuffalo/alpha-games/tree/d0c49f987ab98d2874a77142085e3cf2ce8a6cd2),
including faster legal move generation. The four files for reporting
and evaluation recovery differed in the local combined checkout. None
participated in these searches. The selector code was identical across
the two comparisons. Other tests ran on the Mac during measurement.
The small differences on the branch base overlap the variation between
rounds. With the combined adapter the ordered version was faster in
all eight rounds in both modes.

An independent comparison checked 115,584 edge selections at widths
32 through 828, with 48,263 exact score ties and 39,570 decisions
after every action had a visit. All choices matched a full scan. The
sample included zero probabilities, floating-point underflow and
adjacent priors. The regression tests also compare every descent
in complete 512-simulation searches.

These are CPU timings for selection, expansion, backup and the rules
engine. Only full games at the intended cadence and the paired
training test can establish production readiness.

## Gathering the prior logits in legal order

The ordinary network evaluator produces a dictionary whose keys are
the leaf's legal action IDs in that order. For a plain dictionary,
compare the complete ordered key list before taking its values. Equal
lengths or equal sets alone would mix up actions. Other evaluators can
return a different order, omit actions, supply extra scores or override
`get`. Those cases retain the per-action lookup with a default logit of
zero. Extra actions never enter the softmax. Uniform priors bypass it.

The softmax still subtracts the maximum logit, exponentiates, sums
and divides in the same order. If all logits are finite or negative
infinity and one is finite, the largest contributes exactly one.
Every term is in [0, 1]. A NaN, a positive infinity or a list entirely
of negative infinities produces a NaN term and a non-finite sum.
Checking this sum detects invalid priors without a second pass over
the probabilities. An invalid evaluation still unwinds the batch.

### Checks and timings

Use the same CPU fixture and leaf checks as above with the
[combined search build](https://github.com/oojBuffalo/alpha-games/commit/6cbb9dcb7556749c8837d35080aa75affac91c53).
Change only `MCTS._priors` between builds. Run twelve rounds with the
original first on odd rounds, counting from one. The
[measurements](ordered-priors.json) alternate learned then uniform
priors at each of the six positions. Sum each mode within a round
before taking its median. The decisions digest matched the earlier
5,190-reply reference.

| Six 512-simulation searches | Original median (ms) | Updated median (ms) | Rounds faster |
| --- | ---: | ---: | ---: |
| Learned priors | 236.40 | 211.06 | 12/12 |
| Uniform priors | 167.48 | 165.60 | 7/12 |

The learned-prior searches took 10.72% less time in this fixture.
The uniform branch is unchanged and serves as a control. Network
inference is outside the timer. Other tests ran on the Mac during
some of these measurements.

Separately, repeat the [26-game D5 control](https://github.com/oojBuffalo/alpha-games/blob/18b8d61a272d2827014c9212d57e7a4caddbc8d1/docs/bench/blokus-legality.md#independent-check-with-live-inference)
with inference active. At every expansion, pack the old and new
probabilities as binary64 in the leaf's action order and require equal
bytes. All 24,639,414 entries matched across 112,195 expansions. All
64,028 learned-prior results arrived in legal order. The other 48,167
expansions used uniform priors. The 244 searches and 94 direct
policy moves reproduced the entire 715-ply control trace, including
visits, values and outcomes. Neither test measures concurrent GPU
throughput.
