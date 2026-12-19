# Self-play throughput at batch 32

The [fresh M5 run](m5-throughput.md) passed all 16 checks on the
16 GB RTX 4060 Ti. It completed **8,561.41 games per GPU-hour**
over the registered window. Four actors shared the GPU with the learner.
Evaluation was off. M5.5 still needs a [separate paired comparison](transfer-preflight.md#matched-execution).

Use [`4b4ed6e`](https://github.com/oojBuffalo/alpha-games/commit/4b4ed6e9d4c41f5afcc2b6705571f4878d04b824) for this run and
[`a6cff62`](https://github.com/oojBuffalo/alpha-games/commit/a6cff62d29f2c1301d6bf45ae3f2fcc6b33f7dae) for the
[seven-width sweep](m5-leaf-batch.md). The sweep fixed the width before
this run started. The [run record](transfer-pace.json) identifies the
stored configuration, metrics, checkpoints and both clocks.

## Timed window

After the 50-game and 1,024-position warmup conditions were both met,
the next 200 games took 84.10 seconds on actor timestamps.
The observer measured 86.15 seconds between the same
two events. It saw the boundaries 4.462 ms and 3.483 ms after the
corresponding timestamps.

| Measurement | [Previous actor](amp-throughput.md) | This run |
| --- | ---: | ---: |
| Selected batch | 64 | 32 |
| Completed games, start excluded | 124–324 | 127–327 |
| Learner steps at the boundaries | 43–43 | 24–41 |
| Games per GPU-hour on actor timestamps | 5,187.81 | 8,561.41 |
| Games per hour on the monotonic clock | 5,039.63 | 8,357.55 |
| Stored positions per GPU-hour | 43,811.07 | 71,359.35 |

The measured actor rate was 65.0% higher than on December 17.
Both actor execution and batch size changed between these runs. They
also completed different numbers of learner updates in the timed
window. The difference describes these two configurations. It cannot
isolate the effect of the transfer code.

## Publication intervals

A publication occurs every 200 learner steps. Version 0 contains the
seeded weights. Exclude the first interval when estimating how much
time is available for scoring. Count games after the earlier timestamp
through the later one.

| Versions | Completions | Games | Stored | Actor seconds | Monotonic seconds | Actor games/h | Monotonic games/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–1 | 0–1,540 | 1,540 | 12,872 | 659.10 | 680.69 | 8,411.42 | 8,144.65 |
| 1–2 | 1,540–2,996 | 1,456 | 12,800 | 675.56 | 697.72 | 7,758.95 | 7,512.44 |
| 2–3 | 2,996–4,440 | 1,444 | 12,782 | 678.38 | 702.54 | 7,663.00 | 7,399.44 |

Across 2 intervals between trained checkpoints the actors completed
2,900 games and retained 25,582 positions.
The average publication interval was **11.28 minutes**
on publication timestamps and **11.67 minutes** on the
monotonic clock. The [December 17 reference](amp-acceptance.md#observed-publish-interval)
averaged 18.24 minutes on publication timestamps.

| Scored games per checkpoint | Required games/h on publication timestamps | Required games/h on the monotonic clock |
| --- | ---: | ---: |
| 672 at checkpoint 3 | 3,573.59 | 3,455.35 |
| 720 with the later opponent | 3,828.85 | 3,702.16 |

These are minimum rates before report fitting and checkpoint loading.
Keeping the initial interval and extrapolating another 29 at the
measured mean gives 5.64 hours through checkpoint 30,
or 5.83 on the monotonic clock. This projection excludes
evaluation and recovery. Changes in game length, replay eviction
and host load can change the result. Only training with the harness
running can measure lag.

## Checks after shutdown

The stop request came at 5,202 games. The final total was
5,206 games after draining actor writes. All 5,917 observed
events matched the original logs. Each of the 707 consecutive
learner steps had a corresponding loss record. All 19 batch
normalization counters matched the step at each publication and in
the resume snapshot. Trained states had finite momentum and a
positive loss scale.

- The [replay checks](transfer-replay-audit.json) cover 150,217 plies
  and 20,977,920 simulations. The 10,412 full and 34,893
  middle-tier positions were retained. The 104,912 fast positions
  were absent. All samples in a game agreed on the checkpoint.
- For each actor and game index starting at zero, regenerate the
  [seed stream](../../core/seeding.py) with seed 4096 and the labels
  `("actor", actor_id, "game", index, "pcr-tier")`. Keep plies 0 and 1.
  Draw once per following ply with Python's `random.Random` and keep
  draws below 0.25. For each actor, hash the concatenated bytes
  `[played, version, count, *retained_plies]` in game order with SHA-256.
  Independent regeneration on the Mac reproduced all four digests.
- Decoding the stored planes and checking the ordered legal actions
  covered 13,631,189 entries, including 8,205,494 with zero visits.
  The independent grid implementation agreed on all 217,765
  entries at 750 positions sampled every 64th game per actor.
- Replaying move selection confirmed the successor and visit total
  for 14,885 adjacent retained pairs, including 482 consecutive
  turns by the same player. Applying a retained final move reproduced
  the score in 1,269 games. Gaps from discarded fast moves
  prevent a complete reconstruction of every trajectory.

A [second reader](https://github.com/oojBuffalo/alpha-games/commit/6acf27d9bbd19b61ed9812801df90981ce326fd4)
verified all seven sweep runs again and passed all 17 checks on
the independent run. Its [evidence](transfer-run-checks.json) includes
game-by-game reconciliation from warmup through shutdown. The
source digests matched before and after verification. On the Mac,
an independent reader recovered both clock intervals and rejected
17 altered copies, including changed game lengths, version changes,
step counters and rates.

An initial audit compared the two floating-point rates directly
and stopped on a one-unit difference in the last binary place.
The report divides 200 by the elapsed hours. The timing audit divides
720,000 by the elapsed seconds. A second audit checked identical
event numbers, timestamps, game counts and elapsed seconds, then
reproduced each rate using its original operation order. Both audits
read the same run. Neither audit required a new training run.
