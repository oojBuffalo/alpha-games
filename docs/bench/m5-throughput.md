# M5 throughput acceptance

**Verdict — PASS** on 2026-12-17 UTC.

Run `blokus_duo-20261217T123934377986-adc196d6ceb2` on NVIDIA GeForce RTX 4060 Ti with PyTorch 2.13.0+cu130.
Stored config SHA-256 `adc196d6ceb2795bebfffd3f95983c77ca867ea42ae24a4aa3f463deebc31f6d`.

## Measurement

Window (1797511274.7771256, 1797511413.5639675] UTC epoch seconds, games (124, 324].
The later start condition was `replay_warmup_positions`. The window contains 200 completed games.

| Measurement | Value |
| --- | --- |
| Games/GPU-hour | 5187.811685186738 against a floor of 450.0 |
| Stored positions/hour | 43811.069681402005 |
| Fill 250,000 positions | 5.71 h |
| Simulations/s | 5666.934915489762 |
| Network evaluations/s | 5283.216983136123 |
| Learner steps/s | 0.0 |
| Learner steps in window | 0 |
| End replay ratio | 4.042600073448402 |
| Full / mid / fast plies | 400 / 1289 / 3933 |
| Mid fraction after opening | 0.24684029107621602 |
| Stored / played¹ | 8.445 / 28.11 |
| Batch cap / mean fill | 64 / 56.64717243510507 |
| Batch fill percentile bounds | {10: (16, 31), 50: (64, None), 90: (64, None)} |
| Device / real CUDA | cuda / True |
| Observed actor AMP / learner AMP | True / True |

¹ Mean positions per game.

Forward-pass histogram

- `inference_batch_size_1` — 383
- `inference_batch_size_2_3` — 107
- `inference_batch_size_4_7` — 181
- `inference_batch_size_8_15` — 296
- `inference_batch_size_16_31` — 564
- `inference_batch_size_32_63` — 1120
- `inference_batch_size_64_plus` — 10293

M2.5 projected 151.2 games/hour at fixed 128 simulations with all plies
stored and batch 1. The two rates are not directly comparable.

## Conditional M5.5 schedule

At 200 steps per publish and K = 30, the budget is 6,000 steps.
The window can include zero paced updates. The end replay ratio uses
actor-side stored positions and cannot prove that pacing was exercised.

- Observed learner rate — unavailable.
- If storage throughput holds at replay ratio 3 — 0.39 h per publish, 11.69 h total.
- If storage throughput holds at replay ratio 4 — 0.29 h per publish, 8.76 h total.

## Verification

```text
[PASS] shards readable: 44999 sample(s) across 5204 game(s) decoded
[PASS] at least 20 completed games: 5204 distinct game id(s) observed across all shards
[PASS] at least one consecutive-mover (blocked-skip) sequence: consecutive_mover_transitions=7851.0
[PASS] fresh D12 run identity: run=blokus_duo-20261217T123934377986-adc196d6ceb2, shard runs=['blokus_duo-20261217T123934377986-adc196d6ceb2']
[PASS] seeded checkpoint used: published=(0, 1, 2, 3), played=[0, 1, 2, 3]
[PASS] shards ingested and sampled: 5204 game(s) ingested from shards; samples_drawn=179968 (learner_step=703, batch_size=256)
[PASS] every documented series present with a positive total: all present and positive
[PASS] checkpoints x-axis coordinates recorded: 4 checkpoint marker(s) in the reduced report
[PASS] D6 schedule with batched inference: leaf_batch_size=64 (must exceed one)
[PASS] windowed games/GPU-hour after 50 games and 1024 stored positions: 5187.811685186738 vs floor 450.0, games 124 to 324 (replay_warmup_positions)
[PASS] PCR tier mix: window full=400, mid=1289, fast=3933, mid fraction=0.24684029107621602 (0.15–0.35)
[PASS] D6 budget matches completed simulations: simulations=20852864.0 vs 20852864.0 from tier counts
[PASS] D12 counters agree with shards: games=5204.0 vs 5204 ids, stored=44999.0 vs 44999 samples, played=149197.0, full+mid=44999.0, fast=104198.0
[PASS] real CUDA and observed actor AMP on RTX 4060 Ti 16 GB: CUDA=True, GPU=NVIDIA GeForce RTX 4060 Ti, bytes=17175019520, AMP=True, missing or inactive actors=[]
[PASS] observed learner AMP: autocast and GradScaler through window end=True
[PASS] fresh spike_stop then segment_end without shutdown_forced: orchestrator records=['segment_start', 'spike_stop', 'segment_end']

verdict: PASS
```
