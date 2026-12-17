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
