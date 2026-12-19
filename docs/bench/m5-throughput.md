# M5 throughput acceptance

**Verdict — PASS** on 2026-12-19 UTC.

Run `blokus_duo-20261219T191935169094-5d593a11f420` on NVIDIA GeForce RTX 4060 Ti with PyTorch 2.13.0+cu130.
Stored config SHA-256 `5d593a11f4206935be77d5d4269e29c0186864592566138a0d3124c31710c0c0`.

## Measurement

Window (1797708037.064429, 1797708121.162734] UTC epoch seconds, games (127, 327].
The later start condition was `replay_warmup_positions`. The window contains 200 completed games.

| Measurement | Value |
| --- | --- |
| Games/GPU-hour | 8561.40917598392 against a floor of 450.0 |
| Stored positions/hour | 71359.34548182598 |
| Fill 250,000 positions | 3.50 h |
| Simulations/s | 9224.25249974232 |
| Network evaluations/s | 8486.651426693072 |
| Learner steps/s | 0.20214438332184256 |
| Learner steps in window | 17 |
| End replay ratio | 3.893175074183976 |
| Full / mid / fast plies | 400 / 1267 / 3853 |
| Mid fraction after opening | 0.2474609375 |
| Stored / played¹ | 8.335 / 27.6 |
| Batch cap / mean fill | 32 / 30.623573328756542 |
| Batch fill percentile bounds | {10: (32, 63), 50: (32, 63), 90: (32, 63)} |
| Device / real CUDA | cuda / True |
| Observed actor AMP / learner AMP | True / True |

¹ Mean positions per game.

Forward-pass histogram

- `inference_batch_size_1` — 403
- `inference_batch_size_2_3` — 116
- `inference_batch_size_4_7` — 171
- `inference_batch_size_8_15` — 277
- `inference_batch_size_16_31` — 1005
- `inference_batch_size_32_63` — 21334
- `inference_batch_size_64_plus` — 0

M2.5 projected 151.2 games/hour at fixed 128 simulations with all plies
stored and batch 1. The two rates are not directly comparable.

## Conditional M5.5 schedule

At 200 steps per publish and K = 30, the budget is 6,000 steps.
The window can include zero paced updates. The end replay ratio uses
actor-side stored positions and cannot prove that pacing was exercised.

- Observed learner rate — 0.27 h per publish, 8.24 h total.
- If storage throughput holds at replay ratio 3 — 0.24 h per publish, 7.17 h total.
- If storage throughput holds at replay ratio 4 — 0.18 h per publish, 5.38 h total.

## Verification

```text
[PASS] shards readable: 45305 sample(s) across 5206 game(s) accounted for
[PASS] at least 20 completed games: 5206 distinct game id(s) observed across all shards
[PASS] at least one consecutive-mover (blocked-skip) sequence: consecutive_mover_transitions=7186.0
[PASS] fresh D12 run identity: run=blokus_duo-20261219T191935169094-5d593a11f420, shard runs=['blokus_duo-20261219T191935169094-5d593a11f420']
[PASS] seeded checkpoint used: published=(0, 1, 2, 3), played=[0, 1, 2, 3]
[PASS] shards ingested and sampled: 5206 game(s) ingested from shards; samples_drawn=180992 (learner_step=707, batch_size=256)
[PASS] every documented series present with a positive total: all present and positive
[PASS] checkpoints x-axis coordinates recorded: 4 checkpoint marker(s) in the reduced report
[PASS] D6 schedule with batched inference: leaf_batch_size=32 (must exceed one)
[PASS] windowed games/GPU-hour after 50 games and 1024 stored positions: 8561.40917598392 vs floor 450.0, games 127 to 327 (replay_warmup_positions)
[PASS] PCR tier mix: window full=400, mid=1267, fast=3853, mid fraction=0.2474609375 (0.15–0.35)
[PASS] D6 budget matches completed simulations: simulations=20977920.0 vs 20977920.0 from tier counts
[PASS] D12 counters agree with shards: games=5206.0 vs 5206 ids, stored=45305.0 vs 45305 samples, played=150217.0, full+mid=45305.0, fast=104912.0
[PASS] real CUDA and observed actor AMP on RTX 4060 Ti 16 GB: CUDA=True, GPU=NVIDIA GeForce RTX 4060 Ti, bytes=17175019520, AMP=True, missing or inactive actors=[]
[PASS] observed learner AMP: autocast and GradScaler through window end=True
[PASS] fresh spike_stop then segment_end without shutdown_forced: orchestrator records=['segment_start', 'spike_stop', 'segment_end']

verdict: PASS
```
