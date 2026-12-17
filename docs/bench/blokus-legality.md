# Blokus Duo move generation

The search and evaluation paths both ask for legal moves. The previous
engine checked each placement separately. Resolving a pass also built
and sorted a complete list just to test whether it was empty.

For each orientation, the current engine precomputes a board-sized mask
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

On 2026-12-14 UTC, the [fresh sweep](m5-leaf-batch.md) at `f7ce00f`
selected **32 leaves**. The [separate acceptance run](m5-throughput.md)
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
