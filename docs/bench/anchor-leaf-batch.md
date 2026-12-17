# M5 leaf batch sweep

## Protocol fixed before measurement

Run 1, 2, 4, 8, 16, 32 and 64 leaves per forward pass in order on the
RTX 4060 Ti 16 GB. Each point starts a fresh full-board run with four
actors and a shared learner. Use seed 4096, D6 PCR (512/256/64), D12
storage and the run-wide 350-game stop. Keep the original run directories.

Start after both 50 completed games and 1,024 stored positions. Measure
the next 200 completed games. Incomplete windows require a longer fresh
run. Keep the same window and never rank a partial ladder.

Record games/GPU-hour, stored positions/hour and the batch-fill histogram.
For search agreement, take 50 nonterminal positions in sequence from
uniform random playouts with seed 4096. Restart at the initial state
after a terminal position. Use identical seeded initial weights, CUDA
autocast, no root noise and a fresh 64-simulation search per position.
Report top-1 agreement (lowest action ID breaks ties) and mean total
variation distance from batch 1 over normalized root visits.

Select the smallest batch reaching at least 95% of the best unrounded
games/GPU-hour. Smaller wins ties. Search agreement is diagnostic only.
Batch 1 remains the control. If it wins, report that outcome and revisit
the §12 requirement for batching before claiming M5 acceptance.

The separate acceptance spike requires all three tiers in its measured
window and a mid-tier fraction in [0.15, 0.35] after the opening plies.
This band checks for a gross scheduling error. It does not test playing
strength or determine the sweep winner.

## Measurement results

2026-12-14 UTC, NVIDIA GeForce RTX 4060 Ti, PyTorch 2.13.0+cu130.

**Selected leaf batch size = 32**

| Leaves | Games/GPU-hour | Stored/hour | Mean fill | Top-1 agreement | Mean TV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 430.665954 | 3703.73 | 1.000 | 100.00% | 0.000000 |
| 2 | 707.399359 | 6207.43 | 1.963 | 96.00% | 0.011111 |
| 4 | 1034.654544 | 8944.59 | 3.858 | 96.00% | 0.027619 |
| 8 | 1460.422429 | 11960.86 | 7.884 | 88.00% | 0.034921 |
| 16 | 1687.584549 | 14099.77 | 15.635 | 84.00% | 0.051746 |
| 32 | 1865.117767 | 15583.06 | 30.626 | 84.00% | 0.056508 |
| 64 | 1882.897112 | 15985.80 | 56.604 | 84.00% | 0.058413 |

Forward-pass counts by batch size. Each row covers its measured window.

| Leaves | 1 | 2–3 | 4–7 | 8–15 | 16–31 | 32–63 | 64+ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 702734 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 12992 | 334791 | 0 | 0 | 0 | 0 | 0 |
| 4 | 5330 | 6004 | 163452 | 0 | 0 | 0 | 0 |
| 8 | 737 | 320 | 1754 | 84547 | 0 | 0 | 0 |
| 16 | 564 | 162 | 197 | 1175 | 42719 | 0 | 0 |
| 32 | 404 | 115 | 168 | 280 | 1008 | 21363 | 0 |
| 64 | 383 | 107 | 186 | 300 | 568 | 1128 | 10307 |

### Preserved runs

The selection rule uses these unrounded measurements.

| Leaves | Run ID | Config SHA-256 | Exact games/GPU-hour |
| ---: | --- | --- | ---: |
| 1 | `blokus_duo-20261214T040256490497-7a000f1a45f8` | `7a000f1a45f8b0a14fa992a3fa11e9bcbd76c3559018163386fe921a876bdd98` | 430.66595429984 |
| 2 | `blokus_duo-20261214T045322032385-37eff3ac10a7` | `37eff3ac10a75f900887e488666bcfa27cec5fc41aa0b2e1a3a6383e1f7b8a9a` | 707.399359188845 |
| 4 | `blokus_duo-20261214T052352824782-b8f3ad72f5a4` | `b8f3ad72f5a441a1c88d7c31f7502b5db9a56bf03d40d87759a0ca42b7df13f6` | 1034.6545441987903 |
| 8 | `blokus_duo-20261214T054512356722-eb07dc2a4800` | `eb07dc2a4800382f0ab58298e1ec3fcfb7f7184d95c8cac82d7000b3ddb5cc21` | 1460.4224291650562 |
| 16 | `blokus_duo-20261214T060009113656-c00972a05e06` | `c00972a05e06d17033be00ba5c6b3d0044464e6c089486342b3553cc9f293728` | 1687.5845491404998 |
| 32 | `blokus_duo-20261214T061253454329-5d593a11f420` | `5d593a11f4206935be77d5d4269e29c0186864592566138a0d3124c31710c0c0` | 1865.1177668274804 |
| 64 | `blokus_duo-20261214T062424377911-adc196d6ceb2` | `adc196d6ceb2795bebfffd3f95983c77ca867ea42ae24a4aa3f463deebc31f6d` | 1882.8971115278923 |
