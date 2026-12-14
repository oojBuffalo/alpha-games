# M5 throughput acceptance

**Verdict — PASS** on 2026-12-13 UTC.

Run `blokus_duo-20261213T061535554028-c00972a05e06` on NVIDIA GeForce RTX 4060 Ti with PyTorch 2.13.0+cu130.
Stored config SHA-256 `c00972a05e06d17033be00ba5c6b3d0044464e6c089486342b3553cc9f293728`.

## Measurement

Window (1797143248.0118475, 1797144344.095721] UTC epoch seconds, games (126, 326].
The later start condition was `replay_warmup_positions`. The window contains 200 completed games.

| Measurement | Value |
| --- | --- |
| Games/GPU-hour | 656.8840372535544 against a floor of 450.0 |
| Stored positions/hour | 5603.220837772819 |
| Fill 250,000 positions | 44.62 h |
| Simulations/s | 721.7549852881054 |
| Network evaluations/s | 626.4812543960024 |
| Learner steps/s | 0.0009123389406299366 |
| Learner steps in window | 1 |
| End replay ratio | 33.945787545787546 |
| Full / mid / fast plies | 400 / 1306 / 3937 |
| Mid fraction after opening | 0.24909403013541864 |
| Stored / played¹ | 8.53 / 28.215 |
| Batch cap / mean fill | 16 / 14.790126647712587 |
| Batch fill percentile bounds | {10: (8, 15), 50: (16, 31), 90: (16, 31)} |
| Device / real CUDA | cuda / True |
| Observed actor AMP / learner AMP | True / True |

¹ Mean positions per game.

Forward-pass histogram

- `inference_batch_size_1` — 1635
- `inference_batch_size_2_3` — 1095
- `inference_batch_size_4_7` — 927
- `inference_batch_size_8_15` — 1877
- `inference_batch_size_16_31` — 40894
- `inference_batch_size_32_63` — 0
- `inference_batch_size_64_plus` — 0

M2.5 projected 151.2 games/hour at fixed 128 simulations with all plies
stored and batch 1. The two rates are not directly comparable.

## Conditional M5.5 schedule

At 200 steps per publish and K = 30, the budget is 6,000 steps.
The window can include zero paced updates. The end replay ratio uses
actor-side stored positions and cannot prove that pacing was exercised.

- Observed learner rate — 60.89 h per publish, 1826.81 h total.
- If storage throughput holds at replay ratio 3 — 3.05 h per publish, 91.38 h total.
- If storage throughput holds at replay ratio 4 — 2.28 h per publish, 68.53 h total.

## Verification

```text
[PASS] shards readable: 2983 sample(s) across 354 game(s) decoded
[PASS] at least 20 completed games: 354 distinct game id(s) observed across all shards
[PASS] at least one consecutive-mover (blocked-skip) sequence: consecutive_mover_transitions=479.0
[PASS] fresh D12 run identity: run=blokus_duo-20261213T061535554028-c00972a05e06, shard runs=['blokus_duo-20261213T061535554028-c00972a05e06']
[PASS] seeded checkpoint used: published=(0, 1), played=[0, 1]
[PASS] shards ingested and sampled: 354 game(s) ingested from shards; samples_drawn=92928 (learner_step=363, batch_size=256)
[PASS] every documented series present with a positive total: all present and positive
[PASS] checkpoints x-axis coordinates recorded: 2 checkpoint marker(s) in the reduced report
[PASS] D6 schedule with batched inference: leaf_batch_size=16 (must exceed one)
[PASS] windowed games/GPU-hour after 50 games and 1024 stored positions: 656.8840372535544 vs floor 450.0, games 126 to 326 (replay_warmup_positions)
[PASS] PCR tier mix: window full=400, mid=1306, fast=3937, mid fraction=0.24909403013541864 (0.15–0.35)
[PASS] D6 budget matches completed simulations: simulations=1387840.0 vs 1387840.0 from tier counts
[PASS] D12 counters agree with shards: games=354.0 vs 354 ids, stored=2983.0 vs 2983 samples, played=9904.0, full+mid=2983.0, fast=6921.0
[PASS] real CUDA and observed actor AMP on RTX 4060 Ti 16 GB: CUDA=True, GPU=NVIDIA GeForce RTX 4060 Ti, bytes=17175019520, AMP=True, missing or inactive actors=[]
[PASS] observed learner AMP: autocast and GradScaler through window end=True
[PASS] fresh spike_stop then segment_end without shutdown_forced: orchestrator records=['segment_start', 'spike_stop', 'segment_end']

verdict: PASS
```
