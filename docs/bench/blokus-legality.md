# Blokus Duo move generation

The [placement list results](#enumerating-the-placement-masks) cover
the current implementation. The earlier measurements below describe
the steps leading to it.

The search and evaluation paths both ask for legal moves. The previous
engine checked each placement separately. Resolving a pass also built
and sorted a complete list just to test whether it was empty.

For each orientation, the anchor implementation precomputes a board-sized mask
of valid anchors from the action codec. A cell at offset `d` from an
anchor covers a blocked square exactly when that anchor is set in
`blocked >> d`. Union these masks over the shape's cells to exclude
collisions. Apply the same operation to the contact squares to require
at least one contact. The final mask contains all legal anchors of that
orientation. Forced-pass detection stops at the first nonempty mask.

## Local control

On 2026-12-14 UTC, an Apple M3 Pro running CPython 3.12.10 compared
the rules implementation at `5250903` with the new one. Each repetition
ran the same three 1,000-simulation UCT searches, alternating which
implementation ran first. Build the positions by choosing uniformly
from sorted legal moves with `random.Random(4096)` on the full board.
Start a fresh `UCTSearcher` at plies 0, 10 and 20 with a new
`random.Random(4096 + ply)`. Time only the three calls to `search`
with `time.perf_counter()`.

| Engine | Trial 1 (s) | Trial 2 (s) | Trial 3 (s) | Median (s) |
| --- | ---: | ---: | ---: | ---: |
| Placement scan | 38.049 | 38.080 | 38.223 | 38.080 |
| Anchor masks | 2.831 | 2.832 | 2.863 | 2.832 |

The median speedup was **13.45×** for these UCT searches. Both engines
chose action IDs 393, 761 and 570, with identical root action order,
visits, value sums, values and final RNG state. This measures a local
CPU workload. The end-to-end rates require the separate GPU trials.

For a second check, replay the same uniform policy with seed 4096 for
100 full games, 1,000 micro games and 150 games on a 3×3 board with
all pieces and start squares (0, 2) and (2, 0). Reset the RNG between
configs. At every state, including the terminal state, compare both
players' complete ordered move lists and whether any legal move exists.
All 20,992 player-position comparisons matched, as did every successor
state and final score. The independent cell-grid oracle, complete micro
tree and pinned perft fixtures are also exercised by the test suite.

## RTX 4060 Ti results

On 2026-12-14 UTC, the [fresh sweep](anchor-leaf-batch.md) at `f7ce00f`
selected **32 leaves**. The [separate acceptance run](anchor-throughput.md)
used that profile at `24b819f`. Both reports include the run IDs and
config hashes. The [protocol](https://github.com/oojBuffalo/alpha-games/pull/123)
fixed the decision rule before the first run.

At the same batch of 16, throughput rose from
[641.61](https://github.com/oojBuffalo/alpha-games/blob/c26e8b68fc47c65c78b48a8bad8e557b7f3487b6/docs/bench/m5-leaf-batch.md)
to 1,687.58 games/GPU-hour. The seeded 50-position checks gave the
same top-1 agreement and mean TV to the reported precision at every
batch size. This compares the two engines at fixed search settings.
Batch 32 itself agreed with the serial control on 42 of 50 positions.

### Clock audit

An observer read complete actor JSONL records every 5 ms. It took
a monotonic reading at each completion and kept the actor ID and
byte offset for reconciliation against the final files. Sorting by
actor wall time and independently by observation time gave the same
two boundary records and stored-position count in each run. Some
adjacent wall timestamps arrived out of order. The largest delay
between a boundary timestamp and its detection was 4.79 ms.

The start game is excluded. Divide 720,000 by elapsed seconds to
recover games/GPU-hour for the next 200 games. Monotonic timestamps
are in seconds on this host.

| Leaves | Games | Stored | Wall s | Monotonic start | Monotonic end | Wall rate | Monotonic rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | (127, 327] | 1720 | 1671.829391 | 180041.58172559 | 181794.163300304 | 430.666 | 410.823 |
| 2 | (125, 325] | 1755 | 1017.812627 | 182718.370898824 | 183775.014529642 | 707.399 | 681.403 |
| 4 | (130, 330] | 1729 | 695.884442 | 184457.9803353 | 185184.831223785 | 1034.655 | 990.575 |
| 8 | (129, 329] | 1638 | 493.008040 | 185632.267389495 | 186148.769294834 | 1460.422 | 1393.993 |
| 16 | (128, 328] | 1671 | 426.645290 | 186509.790907554 | 186956.038237424 | 1687.585 | 1613.455 |
| 32 | (127, 327] | 1671 | 386.034605 | 187277.362236566 | 187683.213466246 | 1865.118 | 1774.049 |
| 64 | (124, 324] | 1698 | 382.389455 | 187996.777295609 | 188397.704313835 | 1882.897 | 1795.838 |
| Acceptance (32) | (127, 327] | 1673 | 382.307050 | 188861.755630513 | 189264.470488265 | 1883.303 | 1787.865 |

The §12 decision used actor wall time. The 95% cutoff was 1788.752
games/GPU-hour. Applying the same rule to the diagnostic clock gives
a cutoff of 1706.046 and the same winner. The acceptance run cleared
450 on both clocks. None of these windows measures the §9 cost of
playing evaluation games during training.

### What the acceptance run covers

Of 354 games, the first 127 brought storage past 1,024 positions. The
next 200 games used all three search tiers. The learner had already
run ahead of the replay ceiling during warm-up and advanced by one
step in that window. The end-of-window replay ratio was 12.98. The
0.81–1.08 h per publish estimates assume the measured storage rate
holds during paced training.

The initial AMP scale fell from 65,536 to 32,768. The resume snapshot
recorded 138 learner steps and 137 consecutive successful updates
since the scale change, consistent with one skipped initial update.
Learner steps count batches. No member checkpoint was due yet at the
200-step interval. The production verifier correctly rejected the
bounded run.

## Uniform UCT rollouts on CPU

This section records the ranked sampler through `dfa16b9`. The
[incremental rollout](#incremental-uniform-rollouts) builds on it.

The fixed rung-4 rollout needs one uniformly chosen move. A bit in a
temporary integer now represents one legal action ID. The sampler
intersects remaining pieces with placements covering a contact square,
then removes every placement covering a blocked square. It selects the
same rank in ascending action order as `rng.choice(list(legal_moves))`.
The opening filter still applies before drawing from a restricted set.

Only geometry is cached. The table groups four board squares at a time,
so each group needs 16 unions. The full-board table took 0.012 seconds
to build and less than 1 MB in CPython 3.12.10, counting the sizes of
the tuples and integers recursively. A worker retains one configuration.
Larger boards and the grid oracle use the ordinary list.

### Equivalence

With separate seed-4096 streams for the bitboard and grid oracle, check
the selected ID, RNG state, successor state and final utilities. Restart
the streams for each configuration. The following 1,215 complete games
agreed on all 8,195 moves, including 437 forced skips.

| Board | Games | Moves | Skips |
| --- | ---: | ---: | ---: |
| 14×14 full | 60 | 1,639 | 106 |
| 5×5 micro | 1,000 | 6,202 | 321 |
| 3×3 with all pieces | 150 | 334 | 10 |
| 15×15 with I1 and I2 | 5 | 20 | 0 |

The test in [test_blokus_rollouts.py](../../tests/test_blokus_rollouts.py)
also checks every rank at each position of one seeded game per board.
It covers both the normal and mirrored openings through the runner.

### Fixed searches

Repeat the [local control](#local-control) on the Apple M3 Pro with
the table already built. To run the list control, assign
`sample_legal_move = Game.sample_legal_move` in a subclass of `BlokusDuo`.
Alternate which implementation starts each repetition. For the second
case wrap each game with `_OpeningRestricted` using the start-square
balancer for the first legal opening. The filter applies at ply zero.

| Three 1,000-simulation searches | List median (s) | Ranked median (s) | Speedup |
| --- | ---: | ---: | ---: |
| Ordinary, four repetitions | 2.951 | 1.205 | 2.45× |
| Balanced, two repetitions | 2.967 | 1.242 | 2.39× |

Both paths chose 393, 761 and 570. The ordered root actions, visit counts,
value sums, values and final RNG state matched exactly. The earlier GPU
measurements predate this change. The isolated evaluation grid and the
concurrent training comparison still need to run on any proposed
production build.

### Complete mirrored games

A separate CPU replay combined this sampler with the checkpoint
[memory fix](https://github.com/oojBuffalo/alpha-games/pull/126) and
[input conversion](https://github.com/oojBuffalo/alpha-games/pull/127).
Generate two untrained full D5 networks with torch seeds 4097 and 4098.
Use member 2, one mirrored pair per required cell, S = 512, evaluation
seed 271828 and three single-threaded processes. Log the mover, agent and
action at every ply, plus each pair’s result.

All 719 moves and all 26 game outcomes matched the earlier list control.
Replay the three cells facing UCT with both samplers in the same worker,
alternating which ran first. Summing the three pair durations gave
181.35 seconds for the list and 156.89 for ranked selection. Other cells
do not use this sampler. These timings measure the six UCT games on local
synthetic weights. Only the frozen hardware benchmark measures the
aggregate rate against the reference cadence.

## Reusing legal moves and occupancy rows

A serial MCTS expansion enumerates a leaf’s moves. The network then
requests the same moves to gather sparse logits. The bitboard engine
keeps the most recent immutable state, player and sorted list. Callers
get fresh lists, so the mirrored opening filter cannot alter another
request. Board encoding reuses up to 1,024 immutable rows keyed by width
and bits. Neither optimization reuses network outputs or search visits.

On 2026-12-17 UTC, compare with `835fdda` on the M3 Pro using Python
3.12.10 and a single torch thread. Generate 50 states by drawing uniform
legal moves with `random.Random(4096)`, restarting at terminal positions.
Start a fresh noiseless search at indices 0, 10 and 20 with each of the
two prior settings. Run 512 simulations per search and alternate the order
of the builds. Each time below covers all six searches.

| Evaluator | Repeats | Before, median s | After, median s |
| --- | ---: | ---: | ---: |
| Encode state and return fixed test logits | 7 | 0.826 | 0.518 |
| Full D5 CPU network, torch seed 4098 | 3 | 13.077 | 12.759 |

The first row isolates host work. It uses value 0.125 and logit
`(action % 601) * 0.004` for every legal action. The second row uses
`make_network_evaluator` on the same weights for both builds.
All 50 network values and legal logit maps agreed. All six selected
moves, visit maps and action values agreed on every repeat with each
evaluator. These timings cover individual searches. The production
decision still requires the full hardware sweep and matched preflight.

## Incremental uniform rollouts

UCT still expands a node using its sorted move list. For each random
playout, initialize two sets per player. A free placement uses a piece
in hand and avoids occupied cells and the player's own side neighbors.
A legal placement also touches a corner or, before that player's first
move, covers a start square.

The free set can only shrink. After a move, remove all placements using
the spent piece or covering a newly blocked cell. Retain previous legal
contacts except on the first move, add the new corner contacts and
intersect with the smaller free set. The opponent loses only overlaps.
A blocked opponent has no way to gain a contact, so the mover continues
if possible. Both sets expire at the end of the playout.

The [rollout tests](../../tests/test_blokus_rollouts.py) compare every
rank along seeded games with the independent cell-grid oracle, then
restart playouts from each prefix of a separate game. The same suite
covers mirrored openings, a completed board, monomino-last scoring,
subsets without a monomino and the list fallback above size 14.

### Independent replay

On 2026-12-17 UTC, restart two Python RNGs at seed 4096 for each board.
Continue the streams across games. At every draw, compare the entire
legal action mask to the grid oracle, the selected ID and RNG state to
its ordered list draw, and the resulting occupancies, inventories and
completion flags. Compare the player and pass decision on the next
draw and the complete state and scores at termination.

| Board | Games | Moves | Skips | Legal IDs checked |
| --- | ---: | ---: | ---: | ---: |
| 14×14 full | 150 | 4,066 | 241 | 964,131 |
| 5×5 micro | 2,500 | 15,460 | 733 | 201,359 |
| 5×5 with I2 and V3 | 500 | 1,948 | 0 | 10,372 |
| 4×4 with I1 | 100 | 200 | 0 | 300 |
| 3×3 with all pieces | 250 | 571 | 16 | 20,574 |
| **Total** | **3,500** | **22,245** | **990** | **1,196,736** |

All comparisons matched. Use the start squares in the test fixtures.

### Local search timings

Use the [fixed positions and search seeds](#local-control) on the same
M3 Pro and Python 3.12.10. Run six repetitions in fresh processes,
alternating which build starts. Exclude imports and table construction.
The second row wraps both boards with the start-square balancer for the
first legal opening.

| Three 1,000-simulation searches | Ranked at `dfa16b9`, median s | Incremental, median s | Speedup |
| --- | ---: | ---: | ---: |
| Ordinary | 1.156 | 0.483 | 2.40× |
| Balanced | 1.175 | 0.512 | 2.30× |

The selected IDs remained 393, 761 and 570. All ordered root actions,
visits, value sums, action values and final random streams matched on
every repeat. Building the full-board table took a median 18 ms, up
from 11 ms. Its reachable objects occupied 5,204,652 bytes, up from
959,300, summing `sys.getsizeof` once per distinct object including
references also held by the placement tables. One configuration stays
cached per worker. These CPU timings cover only the UCT opponent.
The complete hardware trials must measure the effect on evaluation
and concurrent training separately.

## Enumerating the placement masks

A full move list can reuse the two masks that initialize a rollout.
Intersect the unblocked placements of the remaining pieces with
placements that make the required contact. Take the highest 256 bits
at a time and clear them in the original mask. Read the actions from
high to low in each group, then reverse the complete list once. The
group width bounds work on large Python integers. It never limits
the number of actions returned.

The early-exit pass check still visits orientations. Boards larger
than 14×14 use the orientation scan for their lists too. Only UCT
requests the extra table of placement effects. Search nodes still
store edges for legal moves alone.

### Checks against the grid

Use the board configurations from the [rollout tests](../../tests/test_blokus_rollouts.py).
Restart `random.Random(4096)` for each board and keep the stream
across games. Choose uniformly from the oracle's sorted move list.
At every position including terminal, compare both players' complete
ordered lists and pass decisions to the oracle. Check each successor
state and both terminal scores. All comparisons matched.

| Board | Games | Moves | Skips | Player positions | Legal IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 14×14 full | 120 | 3,236 | 201 | 6,712 | 1,532,062 |
| 5×5 micro | 2,000 | 12,364 | 594 | 28,728 | 292,775 |
| 5×5 with I2 and V3 | 500 | 1,948 | 0 | 4,896 | 19,353 |
| 4×4 with I1 | 100 | 200 | 0 | 600 | 500 |
| 3×3 with all pieces | 250 | 571 | 16 | 1,642 | 39,476 |
| 15×15 with I1 and I2 | 250 | 1,000 | 0 | 2,500 | 11,098 |
| **Total** | **3,220** | **19,319** | **811** | **45,078** | **1,895,264** |

### Search timings

Compare the implementation at `f0a91a0` with placement enumeration
on the M3 Pro, CPython 3.12.10, one torch thread. For each build and
repetition, start a fresh process. Alternate which build runs first.
Generate positions with `random.Random(4096)` on the full board. Run a
fresh noiseless search at plies 0, 10 and 20 with both uniform and
learned priors, 512 simulations each. Time only the six `MCTS.run`
calls with `time.perf_counter()`. Keep the leaf cap the same within
each comparison.

| Evaluator | Leaf cap | Repeats | Before, median s | After, median s |
| --- | ---: | ---: | ---: | ---: |
| Fixed logits | 1 | 6 | 0.496 | 0.389 |
| Fixed logits | 32 | 6 | 0.698 | 0.476 |
| Full D5 on CPU | 1 | 4 | 12.810 | 12.798 |
| Full D5 on CPU | 32 | 4 | 28.403 | 28.103 |

The fixed evaluator encodes each state and returns 0.125 and legal
logits `(action % 601) * 0.004`. The D5 network uses torch seed 4098,
the default scalar evaluator at cap 1 and its batched sibling at cap 32.
All actions, visit maps and action values matched the corresponding
baseline on every repeat.

Isolating the host work shows a 22% and 32% time saving at caps 1 and
32 respectively. With the full CPU network the medians moved by about
1% or less. Neither result establishes the impact on a CUDA actor or
on the concurrent workload.

## Reusing action order in UCT

The frozen rung 4 still performs 1,000 simulations for every move and
breaks ties by action ID. Once a node expands, its legal list stays
fixed and backup can only increase the visit counts. Keep the indices
in ascending action order and advance past visited edges once. Selecting
an edge without backing it up leaves the same edge available. Preserve
the adapter's original storage order, even with unsorted IDs.

In a Blokus playout, draw the same uniform rank as before. For rank zero,
isolate the lowest set bit. For other ranks, enclose the action mask in
a power-of-two range, split in halves and subtract the lower count only
when taking the upper half. Finish with a byte lookup. The cached split
masks depend on the bit width alone.

### Correctness

I repeated the [five-board replay](#independent-replay) above. The
independent grid implementation agreed at every rank of every draw
across 3,500 games. That covered all 1,196,736 legal IDs, 22,245 plies,
5,345 rank-zero draws and 990 skipped turns. The chosen action, RNG
state, occupation, inventory and completion flags agreed at each move.
Every terminal state, utility and training target matched.

I also replayed the [recorded pairs](https://github.com/oojBuffalo/alpha-games/blob/1e16964a020ad85074f7541b93d186e6388bc175/docs/bench/frozen-cuda-replay.json)
against rungs 1–4. I supplied the recorded neural moves, instantiated
each opponent with its own derived seed and applied the opening filter
in game two. All 367 opponent decisions matched, including all 97 UCT
searches. Both engines agreed on legality, state and terminal outcome
across the 672 plies. This replay leaves the network path unmeasured.

### Timings on the M3 Pro

Repeat the [local control](#local-control) against
[`9280355`](https://github.com/oojBuffalo/alpha-games/commit/9280355300859d446a55065077272d097f6a7c74)
with CPython 3.12.10, once normally and once with the opening balancer
for the first legal action. Start a fresh process per build per trial
and run the baseline first on odd trials. Initialize the tables with a
separate playout before timing. Each value is the sum of three search
times in seconds. Some trials overlapped other CPU tests.

| Trial | Ordinary before | Ordinary after | Balanced before | Balanced after |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.46444 | 0.37880 | 0.47218 | 0.38090 |
| 2 | 0.47429 | 0.36780 | 0.48853 | 0.38762 |
| 3 | 0.48664 | 0.36074 | 0.48872 | 0.38089 |
| 4 | 0.48181 | 0.36069 | 0.47855 | 0.38070 |
| 5 | 0.46500 | 0.35293 | 0.48150 | 0.37245 |
| 6 | 0.46873 | 0.35223 | 0.48040 | 0.37383 |
| 7 | 0.46333 | 0.37553 | 0.47777 | 0.37232 |
| 8 | 0.46481 | 0.35227 | 0.47332 | 0.37056 |
| Median | 0.46686 | 0.36071 | 0.47947 | 0.37726 |

Median time fell by **22.74%** and **21.32%** respectively. For both
settings the selected actions remained 393, 761 and 570. The comparisons
covered the final RNG state and, throughout each tree, the mover, terminal
and expansion flags, ordered actions, visits, value sums, action values
and child indices. All 48 search comparisons matched.

The six trees each contained 1,001 nodes. Ascending actions used one
`range` per expanded node. In the widest measured case the 359 ranges
occupied 17,232 bytes by `sys.getsizeof`, excluding the two new slots
per node. No order survives into the next search. The M5 training actors
use PUCT and do not run these searches. Measure concurrent evaluation
on the target host separately.

## Aligned move enumeration

The placement mask already encodes every legal action. The older
decoder repeatedly chose a block below the highest remaining bit.
The new one aligns each block on a multiple of 256. For a given
block the absolute IDs and the mask of earlier blocks are constant.
A bounded table stores these integers. It never holds a position,
a generated list or a search result. The caller still receives a
fresh list in ascending order.

### Correctness checks

The rules and encoding tests include the grid oracle, forced passes,
both players, nonstandard boards and exhaustive micro perft. A
separate comparison covered every single bit of the 17,836-slot head,
all 65,536 patterns at each of six offsets, and masks exercising
eviction and reuse. All 411,382 cases agreed with the original decoder
and expected IDs even after clearing the returned list.

### Timing setup

These [measurements](aligned-moves.json) use the M3 Pro with CPython
3.12.10 and one PyTorch thread. In the
[combined build](https://github.com/oojBuffalo/alpha-games/commit/869f8c62e8401c672a7107119150c911835a4d3d)
only the action decoder changed between comparisons. The original
ran first on odd rounds, counting from one.

For the extraction fixture, take the 13 cells in
[frozen replay order](https://github.com/oojBuffalo/alpha-games/blob/869f8c62e8401c672a7107119150c911835a4d3d/docs/bench/frozen-cuda-replay.json), one mirrored pair
per cell with `cell_seed(271828, cell_id)` and 512 simulations.
Keep the ladder opponents. To isolate the host work replace the network
with a deterministic function. For version `v`, the value is
`((ids[0] * 7919 + len(ids) + v * 373) % 47 - 23) / 32`
and the logit of action `a` is `((a * 937 + v) % 23 - 11) / 8`.
Sample every 37th call to the decoder, starting with the first of
163,533 calls. The digest covers each sampled mask in order as 2,240
little-endian bytes. All 4,420 lists and 939,299 action IDs agreed.

For the search fixture, use the [six full-board positions](https://github.com/oojBuffalo/alpha-games/blob/780c1f4b73b468a21939587469e846715eaeb4a2/docs/bench/serial-puct.md)
at plies 0, 5, 10, 15, 20 and 24 of the sorted legal walk with
`random.Random(4096)`. Use a fresh D5 network with
`torch.manual_seed(17)` in evaluation mode. Record each leaf and its
network reply from the original 512-simulation search, first with
learned priors then with uniform priors per position. In each timed
repetition start a new tree and return those replies only after
checking the leaf state. Require identical choices, visit counts and
action values and exhaust the replies in order. The twelve searches
used 5,190 replies and 1,272,157 legal logits. The fixture excludes
inference to measure time in the search itself.

| Work per round | Original median (ms) | Aligned median (ms) | Time saved |
| --- | ---: | ---: | ---: |
| Extract 4,420 lists | 93.48 | 63.69 | 31.87% |
| Six searches with learned priors | 234.79 | 220.71 | 6.00% |
| Six searches with uniform priors | 169.97 | 154.48 | 9.12% |

The aligned version took less time in every round (12 for extraction,
eight per prior mode for search). Search times sum the six positions
within each round before taking the median. Some measurements shared
the Mac with test runs.

### Independent check with live inference

Repeat the 13 mirrored pairs on CPU using D5 networks initialized
with seeds 17 and 4098 for members 1 and 2. Compare every decoded
list with the original as play proceeds. All 173,077 lists
(40,312,854 IDs) matched. Each of the 244 searches completed
512 simulations. The two decoders produced the same control trace
across 715 plies, 112,289 forward calls and 24,660,533 legal logits,
including every root visit count.

These checks establish local equivalence and timing. The full
evaluation rate and concurrent training slowdown require separate
measurements on the target hardware.

## Fixed placement effects in UCT

A placement always removes the same options. Both players lose moves
that overlap the new piece. The mover also loses the used piece and
side contacts, and gains corner contacts. Only the first move replaces
the starting-square constraint. The engine now computes three masks
per in-bounds placement from the existing piece, side and corner
geometry. Two filters intersect the current options. The third supplies
new contacts. The rollout still draws a rank from the current legal
set and advances the board one move at a time.

Build this table on the first uniform rollout in a worker. Keep one
board configuration. The table contains no positions, evaluated
moves, random choices or scores. Ordinary network searches and
self-play never request it. Custom boards above 14 still use lists.

### Geometry and playback

For each square, build an independent union of all in-bounds action
IDs covering that square. Compare the three masks for every placement
with the unions for its squares and halos, removing the played piece
only from the mover's options. This covered 13,729 placements on the
full board and 407 on four smaller configurations.

As a separate check, use starts at plies `j % 26` for zero-based
trial number `j`, stopping early at terminal positions. Start a
random prefix stream at 271828 and two rollout streams at 4096 for
each configuration and reference, keeping them across trials.
Compare the complete ordered move list and each random choice against
list play, then compare the terminal board and the RNG state. Calling
the rollout a second time on the terminal position must leave both
unchanged.

Use 2,048 full-board starts with the previous bitboard and 128 with
the cell-grid oracle. Also run the oracle on the [rollout fixtures](../../tests/test_blokus_rollouts.py)
in this order, with 1,024 starts on the micro board, 1,024 without
the monomino, 104 with just the monomino and 520 on the 3×3 board.
Of the 4,848 starts, 2,248 were already terminal. The other 2,600
covered 33,211 plays, 2,959 skips and 3,949,752 legal IDs. Every
comparison matched. The choice digest covers the selected actions
in order as four-byte little-endian integers.

### Six full-board games with the UCT opponent

Use the [October traces](https://github.com/oojBuffalo/alpha-games/blob/3544196e27f7b3a1d3ee73b45389e8b5b2df6733/docs/bench/frozen-cuda-replay.json)
for rungs 5, 6 and 7 against UCT. Recompute the mirrored pair seed
at index zero from evaluation seed 271828 and the cell ID. Give the
UCT agent a fresh RNG from the pair's `b` seed in both seats. Supply
the network agent's recorded actions after checking legality. Apply
the opening balancer in game two. Require all selected actions,
utilities and final board scores to match.

Time each UCT search alone at 1,000 simulations. Compare the old and
new engines in the [same build](https://github.com/oojBuffalo/alpha-games/commit/3544196e27f7b3a1d3ee73b45389e8b5b2df6733),
alternating the first engine over six rounds, starting with the old
one. After each search feed `[action, actions, N, W, Q, rng.getstate()]`
as compact JSON into SHA-256, using ordered root arrays and no
separators between records. The digest matched for all 97 searches
in every round.

| Mac M3 Pro, CPython 3.12.10 | Per-square effects | Per-placement effects |
| --- | ---: | ---: |
| Median UCT time over six games | 9.308 s | 6.987 s |
| Median time to build tables | 18.54 ms | 82.65 ms |
| Reachable table storage | 7.13 MiB | 88.25 MiB |

The [raw measurements](rollout-effects.json) show a 24.94% reduction
in median UCT time. The placement table took less search time in
every round. Build times start with the ordinary piece geometry in
memory and empty action and rollout caches. Sum `sys.getsizeof`
once per distinct reachable object across the piece, action and
rollout tables. This scope includes the geometry shared by both
engines. Peak process memory may be higher.

Allow about 81 MiB extra per worker that plays UCT, about 325 MiB
if all four workers do. The test excludes the network, disk writes,
worker startup and learner. Full evaluation and paired training
measurements remain necessary.

## Decoding repeated groups of moves

The full legal mask changes between neighboring leaves. Many of its
aligned 256-bit groups stay the same. The absolute IDs in one group
depend only on its index and bits. Retain up to 4,096 group expansions
per process, each an immutable tuple in descending order. Never retain
a position, evaluator response or search node in that table. Build the
ascending output list anew on every call.

A preliminary host test on two seeded networks indicated less time
spent in search. Use the following comparison to decide whether to
keep the change.

1. Compare all IDs with the uncached decoder across block boundaries,
   repeated patterns, mutations of the returned list and more distinct
   inputs than fit in the table. Include the full and micro oracle
   checks. Measure retained allocations on the full-board sample and a
   synthetic set of densely populated groups.
2. Use the same [4,420 masks and six search positions](#timing-setup).
   Clear the new table before every timed sample. Alternate order for
   12 extraction rounds and eight search rounds. Repeat the search
   check with network seeds 17 and 4098. Require the same leaves,
   choices, visits and action values and a lower median with both
   prior modes on both networks. Exclude network time in this test.
3. Include the complete 13-pair schedule with 512 simulations, both
   seeded D5 networks and mirrored openings. Check all lists against
   the old decoder and compare the full decisions and visits with the
   saved control. The replay checks use fresh network calls at every
   leaf.
4. Recheck host cost over complete games with the deterministic
   function from the original extraction test. Alternate implementations
   over four runs each, using every required cell and a cold group
   table per run. Require identical records and a lower median.
   Keep these host timings separate from hardware qualification.

### Repeated group results

The [raw comparison](move-groups.json) uses the combined engine on the
M3 Pro. For the control, restore the previous decoder from
[the preceding build](https://github.com/oojBuffalo/alpha-games/commit/886b346f7dd4f36001654a0f7166542558891273).
The other code in the measured module is identical. The new table
starts empty before each timed group. Earlier decoder measurements
stay with their original build.

All 354,732 extra cases agreed, including 21,704,791 action IDs. Test
each individual slot of the full head and, at offsets of 0, 1, 2, 13 and
68 blocks, expand each of the 65,536 patterns
`k * sys.hash_info.modulus + 5`. These integers have identical Python
hashes at a given offset. Include 1,024 random masks at each of nine
widths from 1 to 17,836 using seed 20261217. Clear each returned list.
An eviction test also covers the first entry after 4,096 other keys.

The 4,420 recorded masks yielded 939,299 IDs. Median extraction
time fell from 63.94 to 53.25 ms over 12 rounds, a 16.71% reduction.
Using `tracemalloc` after warming the fixed tables, the new entries
retained 1.58 MiB in this sample. A separate cold fill of
4,096 patterns formed by XORing a full 256-bit block with integers
0 through 4,095 retained 8.78 MiB. These increments exclude the
fixed ID tables and other worker allocations.

The search timings sum six positions per round and report the median
of eight rounds. For each network, first record the ordered replies
from a new search. Check each leaf before returning its recorded reply
in the timed runs. Verify that every reply was consumed and that the
root action, visits and action values still agree.

| Network seed | Priors | Prior median, ms | With reuse, ms | Reduction |
| ---: | --- | ---: | ---: | ---: |
| 17 | Learned | 199.30 | 171.52 | 13.94% |
| 17 | Uniform | 149.34 | 123.02 | 17.62% |
| 4098 | Learned | 201.63 | 170.74 | 15.32% |
| 4098 | Uniform | 150.16 | 121.37 | 19.17% |

In complete games with the [deterministic scorer](#timing-setup),
all eight runs produced the same 717 plies and 116,327 evaluations.
The median for 13 pairs fell from 16.966 to 15.917 seconds
(6.18%). The new version took less time in all four comparisons.
The placement tables for UCT were warm in both executions.

With fresh D5 inference the two decoders agreed on all 173,077 lists
and 40,312,854 IDs. All 715 plies matched the saved control, including
the mirrored openings, pair scores, legal logits, values and root
visits. The 338 network decisions comprised 94 policy moves and 244
searches. Four searches needed only one network call because their
remaining simulations reached terminal nodes. The comparison covers
112,289 network calls and 24,660,533 legal logits.

These host timings exclude GPU contention. A new production execution
still needs matched sizing and simultaneous training measurements.

## Search after a uniform playout

A UCT simulation expands a child and starts a rollout there. Computing
both sides' available placements from the entire board on each descent
repeats work already done at the parent. The question is whether the
same placement effects used inside a playout can reduce this cost
between ordinary moves.

Use the [previous engine](https://github.com/oojBuffalo/alpha-games/tree/bcd3e3c0e3e40ae4747d563cf739ff2adff47314)
as the control. Compare raw successor tuples and both players' masks
against full reconstruction at every tested placement. Check ordinary
list play, forced skips, the mirrored opening, different piece sets and
the grid oracle. Run beyond the 256-position limit and revisit evicted
positions. Check that search without uniform playouts does not build
the rollout index. Measure the incremental retained memory with that
index already warm.

Replay all 13 reference matchups at 512 simulations with the seeded
CPU networks and compare actions, network request digests, root
visits, values and outcomes. Time the same matchup list with a
deterministic scorer to separate CPU work from neural inference.
Alternate control and candidate order across four rounds. Use a
fresh game instance and a warm rollout index in each sample.
Include the complete games and report the median for each engine.
Hold the game rules, paired seeds and search settings fixed.

### Ordinary placements and forced passes

The [host record](search-transitions.json) compares the previous
[combined build](https://github.com/oojBuffalo/alpha-games/tree/ebfe6d21e6521d12941b972ce574d54f6a8ebb09)
with the [new engine](https://github.com/oojBuffalo/alpha-games/tree/48e7b4bdeb724d515f1f3bf5e9e9b684f8f94b4b).
The instance begins with the ordinary geometry. Its first uniform
playout activates the update path for future moves. A playout never
adds its random intermediate positions to the table. To keep space
bounded, the engine clears the table when fewer than two slots
remain for a parent and child. Misses use the board and remaining inventories.

With seed 731388, all 36,216 ordinary moves and 1,628 forced skips
matched across 3,112 games. Of those games, 2,088 used the grid
oracle, including 40 on the full board. The other 1,024 used the
previous bitboard. Both players' 78,656 move lists agreed through
terminal states, covering 13,833,457 IDs. In 508 additional rollouts,
the terminal tuples and random streams matched and the saved
positions were unchanged.

With the placement index already warm, a full table of 256 positions
retained 2,315,400 bytes (2.21 MiB) by Python allocation tracing.
The recursively counted keys and values, including shared objects
once, occupied 2,319,592 bytes with the dictionary. The second count
overlaps the first. Neither includes the separate rollout index.
An instance that never rolls out does not build the rollout index.

### Complete games after the first rollout

In a 26-game replay with the same CPU D5 seeds (17 and 4098), the
previous engine checked the successor tuple for each of the
228,734 placements. Rebuilding both players' masks from the board
gave exact agreement on 215,456 incremental updates. All
285,272 legal lists and 64,952,682 IDs agreed, including repeated
requests for the same state. The replay matched the saved 715 plies,
244 network searches, root visits, action values and pair outcomes.
It covered 112,289 network requests and 24,660,533 legal logits.

For timing, the [deterministic scorer](#timing-setup) removed neural
inference from the comparison. Each timed series used the same
717 plies and 116,327 evaluations. The move decoder started empty
in each sample. These are seconds for all 13 mirrored pairs on the Mac.

| Round | First engine | Previous, s | Updated, s |
| ---: | --- | ---: | ---: |
| 1 | Previous | 16.291 | 14.067 |
| 2 | Updated | 16.283 | 14.098 |
| 3 | Previous | 16.343 | 13.980 |
| 4 | Updated | 16.361 | 14.268 |
| Median | | 16.317 | 14.083 |

Median elapsed time fell 13.69%. The comparison measures CPU work
in a sequence of complete games. It does not measure concurrent
training, CUDA throughput or live report lag.

## Stopping a rollout lookup at a partition boundary

When selecting a rank in the action mask, count the set bits in the
lower half as usual. If the target is the last of these, the highest
bit in that half gives the answer. If the target is the next rank,
use the lowest set bit in the upper half. In both cases include the
offset from all earlier splits. Neither case needs another count.

Check against ascending action lists, the grid oracle, the full
sequence of draws and the terminal state. Compare the same 14
[fixed-reply matchups](scoring-workers.md#cpu-time-for-fixed-games)
in alternating order at 512 simulations per search. Include the
three matchups with the rollout opponent in the full timing and
report their CPU time separately. Keep the registered GPU comparison
on its original build. A local CPU timing cannot qualify a new build
for production.

### Results at the two edges of a split

The candidate returned the expected action at 652,224 ranks in 66,126
masks. This covered every nonempty 16-bit mask and sparse and dense
masks across power-of-two boundaries. With and without the population
count supplied, the selected IDs matched an ascending list.

Starting at 14,410 positions on three board configurations, 113,583
random draws, the final RNG states and the terminal states matched
the previous implementation. This included 585 monomino completions.
A separate replay applied each action to the game adapter in 628
rollouts. The grid oracle tests also passed.

On the Apple M3 Pro with CPython 3.12.10, we tested the [previous build](https://github.com/oojBuffalo/alpha-games/commit/c159bc4742fec811512a25fa1722be4d3d41d917)
with its installed rank lookup and with the replacement function.
We used fixed replies at evaluation seed 271828 and one pair per
matchup. Times are process CPU seconds. The last two columns cover just the
three UCT matchups within each full sample.

| Round | First | All, previous | All, updated | UCT, previous | UCT, updated |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Previous | 11.4125 | 11.3674 | 6.2632 | 6.1368 |
| 2 | Updated | 11.4338 | 11.2779 | 6.2973 | 6.0631 |
| 3 | Previous | 11.4460 | 11.3624 | 6.2607 | 6.1573 |
| 4 | Updated | 11.3816 | 11.2801 | 6.2416 | 6.1536 |
| 5 | Previous | 11.3568 | 11.1777 | 6.2614 | 6.0375 |
| 6 | Updated | 11.3051 | 11.2521 | 6.1740 | 6.0819 |
| 7 | Previous | 11.5228 | 11.3181 | 6.3671 | 6.1601 |
| 8 | Updated | 11.6634 | 11.5598 | 6.3189 | 6.2716 |

Each of the 16 samples made 134,198 requests and produced the same
pair records. Mean CPU time across all matchups fell from 11.4403
to 11.3244 seconds (1.01%). In the UCT matchups it fell from 6.2730
to 6.1327 seconds (2.24%). The comparison excludes model inference.

## Reusing runs of legal moves

At neighboring leaves, a move can change the opponent’s options
on one part of the board while leaving other options intact. The
worker already reuses the IDs of a 256-bit block. Try reusing the
combined IDs of 16 adjacent blocks. On a miss, decode the blocks
exactly as before. Keep 128 regions, which limits their tuples to
524,288 references even for dense masks. The table contains no
board state, opening restrictions, search decisions or model data.
Skip this extra table when the whole mask fits in the first region.

Use the [current decoder](https://github.com/oojBuffalo/alpha-games/commit/325bcd2053130f05ad2f2be021ec4fb55c2777e3)
as the control. A pilot compared region widths and table sizes on
the 14 fixed-reply matchups. Use fresh measurements for the decision.

- Check every list in the pilot sequence. Include dense and sparse
  boundaries, equal hashes, independent return values, eviction and
  cold fills. Measure retained allocations for the sample and for
  dense regions. Check both players against the grid oracle through
  terminal positions on the full and smaller boards.
- Time eight alternating rounds on the recorded legal masks with
  cold tables. Compare the median CPU time to extract all IDs.
- Use independent processes for eight alternating rounds on the
  [14 fixed-reply matchups](scoring-workers.md#cpu-time-for-fixed-games).
  Include the rollout opponent. Record the mean CPU time per full
  schedule and compare the pair results and request counts. Inspect
  the complete PUCT and UCT trees and random states separately.
- Also use live CPU inference at 512 simulations with seeded D5
  networks. Check both prior modes at the six [search positions](#timing-setup).
  Compare every legal list, value, legal logit and root decision.
  Check the complete 13 matchups against the two networks, including
  mirrored opening moves, visits and final scores.

Require exact agreement and reductions in both extraction time
and complete fixed-reply CPU time. Keep the registered RTX comparison
on its original build. A change in CPU time on the Mac cannot qualify
the M5.5 execution.

### Results for aligned regions

On the Mac, [aligned regions](https://github.com/oojBuffalo/alpha-games/commit/1790553af48fe6b45c0f14449928f407eb515b85)
cut median extraction CPU time by **22.83%** and mean CPU time
for the 14 fixed matchups by **4.16%**. Keep the change.
The full schedule took less CPU time in all eight rounds.
The [measurements](move-regions.json) include elapsed time and
the checksums for both comparisons.

We used an Apple M3 Pro with CPython 3.12.10 and PyTorch 2.9.0
on one thread. Both experiments used the same alternating order.
Each decoder started with empty tables. The first two columns of
times cover all 206,063 lists. Each of the last two covers 28
games, including UCT opponents. PUCT used 512 simulations.
All times are process CPU seconds.

| Round | First | Lists, blocks | Lists, regions | Games, blocks | Games, regions |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Blocks | 1.4903 | 1.1626 | 11.7628 | 10.8482 |
| 2 | Regions | 1.5074 | 1.1603 | 11.1728 | 10.7899 |
| 3 | Blocks | 1.4996 | 1.1602 | 11.3041 | 10.9722 |
| 4 | Regions | 1.4678 | 1.1856 | 11.1709 | 10.7829 |
| 5 | Blocks | 1.4646 | 1.1470 | 11.1539 | 10.7680 |
| 6 | Regions | 1.5104 | 1.1736 | 11.1235 | 10.7823 |
| 7 | Blocks | 1.5213 | 1.1541 | 11.6599 | 10.8755 |
| 8 | Regions | 1.5200 | 1.1440 | 12.0255 | 11.7506 |
| Median or mean | | 1.5035 | 1.1603 | 11.4217 | 10.9462 |

The table uses medians for lists and means for games. The mean
elapsed times for games were 11.4677 and 10.9783 seconds.
The region table recorded 563,469 hits and 136,716 misses during
one extraction pass. After warming the fixed block tables, clearing
the regions released 80,220 bytes of traced allocations on
the sample and 4,288,224 bytes with 128 nearly full regions.
These figures exclude the interpreter and the rest of the worker.

The original decoder, the new decoder and independent NumPy bit
unpacking agreed on all 50,168,565 IDs in the sample and
11,636,401 more across 45,231 boundary and stress cases.
For the fixed replies, all 134,198 requests and replies, all
14 mirrored pairs, 304 PUCT trees, 98 UCT trees and the random
states matched.

For a separate FP32 check, we initialized two D5 networks with
seeds 17 and 4098. We ran 24 searches at the six positions,
then played the [13 matchups](frozen-cuda-replay.json) at pair
index zero with evaluation seed 271828. The 26 games agreed on
all 715 moves and scores. The two checks together matched all
122,648 requests and values, 27,249,409 legal logits and
268 root decisions, including the visit counts. The networks
were untrained. This checks preservation of CPU play only.
The RTX training and capacity checks are still required.
