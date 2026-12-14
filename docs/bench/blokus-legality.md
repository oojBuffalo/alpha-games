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
