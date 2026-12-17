# Shared planes in batched self-play

Blokus Duo encodes 46 planes per position. The adapter represents the
42 inventory planes and two completion flags using references to the
same all-zero and all-one planes. The [checkpoint input conversion](https://github.com/oojBuffalo/alpha-games/pull/127)
can also serve a batch of actor leaves. Convert each distinct plane
object once within its state. Restore the full channel order on the CPU
and stack one row per leaf before transferring the batch. Keep the
network, AMP policy, forward count and sparse logit selection unchanged.

## Input cost on the Mac

Use CPython 3.12.10 on an Apple M3 Pro, one torch thread. Generate
64 states from uniform moves drawn with Python seed 4096, restarting
at terminal positions. For each batch size, compare the first states
against literal `torch.as_tensor` conversion of every plane. Time
encoding, conversion and stacking on the CPU. Each value is the
median of nine groups of five calls, in milliseconds per call.
Rotate the order with a third diagnostic that also shared planes
across states. The implementation keeps all sharing within a state.

| Leaves | Original, ms | Shared within each state, ms |
| ---: | ---: | ---: |
| 1 | 0.473 | 0.058 |
| 16 | 7.378 | 0.908 |
| 32 | 14.635 | 1.793 |
| 64 | 29.503 | 3.638 |

Every input tensor matched exactly. The [regression tests](../../tests/test_network_evaluator.py)
also inspect the batch received by the network, including repeated states,
changes of mover and a game with a flat policy head.

## Complete games on the Mac

Use the same [placement code](https://github.com/oojBuffalo/alpha-games/commit/9280355300859d446a55065077272d097f6a7c74)
with the [PUCT update](https://github.com/oojBuffalo/alpha-games/commit/c582a1c69900d9279a652dd185543540a2dd278a)
and registered M5 settings for both cases. Swap only the batched
evaluator function from `9b5ed2b` for the new one. Use a full D5
network in CPU evaluation mode, torch seed 4098. Before timing, check
values and every legal logit on the same state sequence in batches
of 1, 2, 4, 8, 16, 32 and 64. All 127 outputs matched exactly.

Use `GameRNGs.for_game(4096, game_index)`, the D6 schedule, leaf cap 32
and D12 storage. Alternate which implementation runs first, starting
with the original. Time the entire `play_game` call on one CPU thread
with `time.perf_counter()`.

| Game index | Plies | Stored | Simulations | Forwards | Leaves | Original, s | Shared, s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 26 | 8 | 3,712 | 111 | 3,456 | 31.489 | 30.140 |
| 1 | 23 | 10 | 3,904 | 119 | 3,621 | 33.116 | 31.589 |
| 2 | 27 | 8 | 3,776 | 114 | 3,462 | 31.891 | 30.386 |
| 3 | 27 | 10 | 4,160 | 127 | 3,668 | 33.540 | 32.038 |
| Total | 103 | 36 | 15,552 | 471 | 14,207 | 130.036 | 124.152 |

The complete game results and the ordered leaf counts of all 471
forwards matched. This includes all moves, sparse visit targets,
encoded states, utilities, tier counts and five consecutive-mover
transitions. Total time fell by 4.52%. This small CPU comparison
excludes the asynchronous learner and GPU contention. Use a fresh
hardware sweep to select a batch for the changed actor.
