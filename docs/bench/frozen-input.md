# Compact inputs for frozen evaluation

A frozen CUDA worker can turn integer planes into FP32 inputs without
converting thousands of individual Python numbers. The standard
`Game.encode_state` still defines every observation. An adapter may
supply the identical unsigned values as one contiguous byte array in
channel, row, column order. The default declines this fast path.
A game with signed or fractional inputs uses the standard conversion.
Keep training, self-play, CPU evaluation, checkpoint identity, legal
actions and the neural network unchanged.

## Validation before timing

1. Compare every byte to the ordinary nested planes. Include the full
   and micro boards, an instance without the monomino, both movers,
   forced skips, terminal states, flags and transformed boards. Compare
   with the independent cell-grid representation. Check short and
   oversized buffers and fallback adapters.
2. Load both frozen October checkpoints on the RTX 4060 Ti. Compare
   values and ordered raw legal logits to the existing FP32 path on
   50 uniform-walk positions per checkpoint, seed 4096, and on a
   restricted opening. At indices 0, 10 and 20 compare fresh searches
   with 512 simulations under both prior modes. Require exact actions,
   visits and action values. Repeat the groups in alternating order.
3. Replay the 13 [reference pairs](frozen-cuda-replay.json) at the
   original seeds. Require the 731 actions and all outcomes to agree.
   Measure the input conversion separately from complete games.
   Local conversion times alone say nothing about concurrent training.

Hold the new execution out of production until it passes the sizing and
paired tests in [the preflight protocol](m5_5-runbook.md). Earlier
measurements belong to their respective builds.

## Offline verification

For each configuration, start the random generator at seed 4096.
Choose uniformly from the cell-grid engine's sorted legal actions.
Play the same choices on the bitboard. Keep the generator across games.
The comparisons include both initial and terminal states. A skip counts
a nonterminal move that returns the turn to the same player.

| Board | Games | Moves | Skips | States | Values |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full | 150 | 4,066 | 241 | 4,216 | 38,011,456 |
| Micro | 2,500 | 15,460 | 733 | 17,960 | 5,388,000 |
| Monomino only | 100 | 200 | 0 | 300 | 28,800 |
| No monomino | 500 | 1,948 | 0 | 2,448 | 367,200 |
| Tiny | 250 | 571 | 16 | 821 | 339,894 |
| Total | 3,500 | 22,245 | 990 | 25,745 | 44,135,350 |

Independently write occupancy from grid coordinates, then inventory
membership in ascending piece order, then the completion flags when
the instance has a monomino. Visit the current player first within
each group. The resulting bytes matched the compact representation
and both engines' ordinary planes. After conversion, every FP32 value
matched the original tensor. The four symmetry transforms agreed on
all 4,216 full-board states, including the 150 terminal states.

The [offline record](frozen-input-offline.json) hashes each concatenated
byte stream and the action sequence (four bytes per ID, big endian,
followed by one `ff` byte per game). The board definitions are the ones
in [the rollout tests](../../tests/test_blokus_rollouts.py).

### Conversion only

On an arm64 Mac with Python 3.12.10 and PyTorch 2.9.0, replay the
[13 reference pairs](frozen-cuda-replay.json). At every turn of a
network-based agent, collect the position before its move. The 364
inputs comprised 3,281,824 FP32 values. Both paths produced identical
bytes, dimensions and strides. The ordinary path converts each shared
plane once and restores the channel order. The new path reads a fresh
byte array and converts it to FP32.

Use one torch thread and ten passes over these inputs per observation.
Alternate which method runs first. The compact path was faster in all
12 trials. Median time fell from 60.17 to 8.34 microseconds per input
(86.14%). Other tests were running on this machine. This isolates the
conversion and excludes search, inference and GPU transfers.

### Full CPU searches

A separate replay used two freshly initialized D5 models, torch seeds
17 and 4098, with one CPU thread. Play the 13 reference matchups with
their original pair seeds. The weights differ from the October models,
so the serial control established its own expected moves and scores.

The control issued single-position requests with ordinary planes.
Two diagnostic programs supplied identical observations as bytes.
One grouped requests from up to eight independent games. The other
used four worker processes and grouped requests for the same model.
Each search had at most one unanswered request. Both used the same
convolutions and applied the final value layer to one row at a time.
Neither program is part of the harness.

All three runs matched on 715 plies in 26 games. The 338 neural moves
included 244 fresh 512-simulation searches. Comparisons covered every
mover-relative value and ordered legal logit across 112,289 requests
and 24,660,533 logits. We also compared the ordered root action IDs,
visits and action values, each move, pair seed and outcome. The
[record](frozen-input-offline.json) includes the SHA-256 of the common
results and the per-model batch counts. This checks serialization and
search behavior. It does not establish CUDA equivalence or speed.

## RTX validation build

Use [the combined source](https://github.com/oojBuffalo/alpha-games/commit/d0c49f987ab98d2874a77142085e3cf2ce8a6cd2),
which adds the [byte path](https://github.com/oojBuffalo/alpha-games/commit/cd6323853cb82e6fe2d340c71e78861fd3c5c338)
to the selected batch-64 configuration, evidence checks, production
stop and UCT changes. On macOS this combination passed 2,338 tests
with eight CUDA skips. The input branch alone passed 2,219 with the
same skips.

In the search comparison, keep one frozen graph per checkpoint.
Switch only the adapter hook between the byte array and `None`.
Use one torch thread, compare each position with eager inference,
then make an untimed comparison of the six searches. Capture each
search's ordered values and logits as well as the root visits,
action values and decision. Use six timed rounds per member, starting
with the ordinary representation on even rounds numbered from zero.
Synchronize before and after each group. Compare every round to the
same control. Record both medians even if either case regresses.

The complete replay also includes the UCT optimization. Its
instrumented times cannot isolate the effect of the new representation.
Keep the measurements from the [previous attempt](frozen-read.md)
with their original execution. A production decision requires its
own end-to-end measurements.

### Search results on the RTX 4060 Ti

The [combined build](https://github.com/oojBuffalo/alpha-games/tree/d0c49f987ab98d2874a77142085e3cf2ce8a6cd2)
passed 2,342 tests on the GPU host with four skips. Both checkpoints
matched eager evaluation for all 51 inputs and all 12,984 ordered
legal logits per checkpoint. This included 414 legal choices under
the mirrored opening restriction. Independent enumeration of the
polyominoes on the Mac reproduced the ordered input bytes after FP32
conversion, the move counts and the legal roots for the search checks.

In the [six rounds per checkpoint](frozen-input-search.json) both paths
produced identical values, legal logits, root visits, action values and
choices. Each time below is the median for the group of six searches
at 512 simulations. A positive reduction means the group took less
time with the byte representation.

| Member | Ordinary planes, s | Bytes, s | Reduction |
| ---: | ---: | ---: | ---: |
| 1 | 2.5644 | 2.2760 | 11.24% |
| 2 | 3.0036 | 2.6489 | 11.81% |

### Complete reference replay

The [instrumented replay](frozen-input-replay.json) used 13 mirrored pairs
and one worker. All 731 actions, openings, pair seeds and outcomes
matched the [original trace](frozen-cuda-replay.json). The 111,665
network calls returned 22,457,378 legal logits. The measured time
inside conversion was 6.71 seconds. The 26 games took
126.75 seconds including the measurement overhead.

This replay checks behavior across the combined changes. The table
above isolates the input change. Neither test measures production lag
or interference with simultaneous training.
