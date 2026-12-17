# M5 throughput acceptance

**Verdict — PASS** on 2026-12-14 UTC.

Run `blokus_duo-20261214T063754426307-5d593a11f420` on NVIDIA GeForce RTX 4060 Ti with PyTorch 2.13.0+cu130.
Stored config SHA-256 `5d593a11f4206935be77d5d4269e29c0186864592566138a0d3124c31710c0c0`.

## Measurement

Window (1797230531.9633672, 1797230914.2704177] UTC epoch seconds, games (127, 327].
The later start condition was `replay_warmup_positions`. The window contains 200 completed games.

| Measurement | Value |
| --- | --- |
| Games/GPU-hour | 1883.302960595073 against a floor of 450.0 |
| Stored positions/hour | 15753.829265377786 |
| Fill 250,000 positions | 15.87 h |
| Simulations/s | 2032.2931503665943 |
| Network evaluations/s | 1870.8129999883488 |
| Learner steps/s | 0.002615698556382046 |
| Learner steps in window | 1 |
| End replay ratio | 12.980014803849 |
| Full / mid / fast plies | 400 / 1273 / 3848 |
| Mid fraction after opening | 0.2485842608865456 |
| Stored / played¹ | 8.365 / 27.605 |
| Batch cap / mean fill | 32 / 30.630620985010708 |
| Batch fill percentile bounds | {10: (32, 63), 50: (32, 63), 90: (32, 63)} |
| Device / real CUDA | cuda / True |
| Observed actor AMP / learner AMP | True / True |

¹ Mean positions per game.

Forward-pass histogram

- `inference_batch_size_1` — 402
- `inference_batch_size_2_3` — 114
- `inference_batch_size_4_7` — 170
- `inference_batch_size_8_15` — 277
- `inference_batch_size_16_31` — 1012
- `inference_batch_size_32_63` — 21375
- `inference_batch_size_64_plus` — 0

M2.5 projected 151.2 games/hour at fixed 128 simulations with all plies
stored and batch 1. The two rates are not directly comparable.

## Conditional M5.5 schedule

At 200 steps per publish and K = 30, the budget is 6,000 steps.
The window can include zero paced updates. The end replay ratio uses
actor-side stored positions and cannot prove that pacing was exercised.

- Observed learner rate — 21.24 h per publish, 637.18 h total.
- If storage throughput holds at replay ratio 3 — 1.08 h per publish, 32.50 h total.
- If storage throughput holds at replay ratio 4 — 0.81 h per publish, 24.38 h total.

## Verification

```text
[PASS] shards readable: 2933 sample(s) across 354 game(s) decoded
[PASS] at least 20 completed games: 354 distinct game id(s) observed across all shards
[PASS] at least one consecutive-mover (blocked-skip) sequence: consecutive_mover_transitions=465.0
[PASS] fresh D12 run identity: run=blokus_duo-20261214T063754426307-5d593a11f420, shard runs=['blokus_duo-20261214T063754426307-5d593a11f420']
[PASS] seeded checkpoint used: published=(0,), played=[0]
[PASS] shards ingested and sampled: 354 game(s) ingested from shards; samples_drawn=35328 (learner_step=138, batch_size=256)
[PASS] every documented series present with a positive total: all present and positive
[PASS] checkpoints x-axis coordinates recorded: 1 checkpoint marker(s) in the reduced report
[PASS] D6 schedule with batched inference: leaf_batch_size=32 (must exceed one)
[PASS] windowed games/GPU-hour after 50 games and 1024 stored positions: 1883.302960595073 vs floor 450.0, games 127 to 327 (replay_warmup_positions)
[PASS] PCR tier mix: window full=400, mid=1273, fast=3848, mid fraction=0.2485842608865456 (0.15–0.35)
[PASS] D6 budget matches completed simulations: simulations=1369728.0 vs 1369728.0 from tier counts
[PASS] D12 counters agree with shards: games=354.0 vs 354 ids, stored=2933.0 vs 2933 samples, played=9771.0, full+mid=2933.0, fast=6838.0
[PASS] real CUDA and observed actor AMP on RTX 4060 Ti 16 GB: CUDA=True, GPU=NVIDIA GeForce RTX 4060 Ti, bytes=17175019520, AMP=True, missing or inactive actors=[]
[PASS] observed learner AMP: autocast and GradScaler through window end=True
[PASS] fresh spike_stop then segment_end without shutdown_forced: orchestrator records=['segment_start', 'spike_stop', 'segment_end']

verdict: PASS
```
