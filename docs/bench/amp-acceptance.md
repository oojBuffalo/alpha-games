# Independent M5 timing and replay checks

The [acceptance report](amp-throughput.md) is the §12 result.
This audit covers the same stopped run on
[`4f12e19`](https://github.com/oojBuffalo/alpha-games/commit/4f12e195397af154e5b441d769a9e55c460b927c).
The [selection](amp-leaf-batch.md) used different runs.
The four actors and learner shared the RTX 4060 Ti. Evaluation was
off. No game or checkpoint in this directory is production evidence.

## Clocks and counters

The stop target was 5,200 completed games. The parent recorded
5,200 at the stop and 5,204 after draining actor writes.
All 5,911 sampled events matched their log entries.
The [clock record](amp-pace.json) includes the boundary observations,
marker times, checkpoint hashes and stored configuration identity.

The §12 window began after game 124 and ended after game 324.
It measured **5,187.81 games/GPU-hour** on the registered actor
timestamps and **5,039.63** on the independent monotonic clock.
The two boundary detections followed the events by
2.491 and 0.719 ms.
**The learner remained at step 43 throughout this window.** It had
already sampled 11,008 positions and paused under the replay ceiling.
The §12 rule allows a window with no updates. For planning, use the
observed publications below. The §9 comparison requires a positive
step delta in each arm and its own count-based warm-up.

For each interval, count actor completions after the first publication
through the second. The last column divides 200 × 256 sampled positions
by new stored positions in that interval. Pacing uses the cumulative ratio,
so a single interval can exceed 4 by a small amount.

| Versions | Counts | Games | Stored | Actor clock, s | Monotonic, s | Games/h | Interval ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–1 | 0–1506 | 1,506 | 12,815 | 1,076.95 | 1,105.49 | 5,034.23 | 3.995 |
| 1–2 | 1506–2982 | 1,476 | 12,818 | 1,089.61 | 1,117.81 | 4,876.62 | 3.994 |
| 2–3 | 2982–4458 | 1,476 | 12,797 | 1,099.24 | 1,128.51 | 4,833.90 | 4.001 |

### Observed publish interval

Each trained member advanced by exactly 200 updates. Excluding seeded
version 0 leaves **2 intervals** across members 1–3, with 2,952
games and 25,615 stored positions. The average was 0.304006
hours per member on the actor clock, or 18.24 minutes.
The same publications observed on the monotonic clock averaged
0.311988 hours. The corresponding rates were 4,855.16
and 4,730.95 games per hour.

At the observed training cadence the evaluator would need
**2,052.59 games/hour** for a 624-game member and
**2,368.37** for a 720-game member.
The October reference cadence of 1.128393 hours remains the registered
comparison for the evaluation grid. The new rates express the planning
requirement on this build. Neither is a measurement of lag.

Keeping the initial interval and projecting 29 more at the observed
mean gives **9.12 hours** through member 30.
This assumes constant timing, game lengths and replay behavior.
It excludes evaluation, recovery time and the cost of replay evictions.
A longer run may have different throughput.

At shutdown, 703 consecutive learner steps had matching loss
records. For each checkpoint and the resume snapshot, all 19
batch-normalization counters matched the recorded step. Trained states had
momentum and a positive loss scale. This checks forward counts and
state continuity. The [instrumented comparison](amp-steps.md#first-optimizer-step-on-the-4060-ti)
independently observed optimizer calls.

## Replay reconstruction

Each complete game wrote one shard and one actor metrics record.
The [per-actor evidence](amp-replay-audit.json) includes game lengths
and the game indices at each model change. Version 0 played 1,510 games, versions 1 and 2 each played 1,476
and version 3 played 742. Every stored sample in a game agreed on
its version.

- Recreate the D6 stream from seed 4096 and labels
  `("actor", actor_id, "game", game_index, "pcr-tier")`. Use the
  [seed encoding](../../core/seeding.py), Python's `random.Random` and
  one draw for each ply from 2 onwards. Retain 0, 1 and every later
  ply with draw below 0.25. In this fresh run each actor's indices
  start at zero with no gaps.
- All 149,197 plies matched the schedule. There were
  10,408 full and 34,591 mid positions on disk.
  The 104,198 fast moves were absent. Check the stored ply list for
  every game, including games outside the timed window. For each actor
  hash the concatenated unsigned bytes `[played, version, count, *stored_plies]`
  in game order with SHA-256. Independent regeneration on the Mac
  reproduced all four digests and the counters.
- Decode occupancy, inventory and flags from the 46 planes of every
  stored position. Check remaining piece counts against ply, occupied
  squares against inventory and each ordered policy list against the
  legal actions. This covered 13,989,280 legal entries,
  including 7,706,741 with zero visits. For each actor's game
  indices divisible by 64, the independent cell-grid oracle agreed on
  all 225,406 entries across 744 positions.
- Reconstruct the D10 selection from the independent move stream,
  including the draws consumed at unrecorded opening plies. The
  opening root has 511 edge visits. For 14,811 pairs of
  consecutive retained plies, check the exact successor and verify
  that the new root's visits equal the chosen edge count plus the
  new budget minus one. This includes 500 genuine
  consecutive turns by the same player. The actor logs count
  7,851 across the full sequences.
- The sign and mover-relative score difference agreed across each
  game's stored targets. In 1,297 games with a retained
  final move, applying it and scoring the terminal board independently
  reproduced the target. Fast moves have no policy record. Across a
  gap only the surviving occupancy and inventory changes can be checked.

The clock checks and replay reconstruction ran after shutdown.
The authoritative artifacts stay in the separate training directory
`blokus_duo-20261217T123934377986-adc196d6ceb2`. The generated acceptance report has SHA-256
`3300b950aa121f8709b50c5fc9304574e032b1e82549539b6c7fe29baf62aafd`.

## Timing on the third trained checkpoint

The registered comparisons used the October reference. A separate
check used the published weights from this 5,204-game trial. The
latest candidate was version 3 at step 600, facing versions 1 and 2
as historical opponents. That makes 14 matchups and 672 scoring
games at 24 pairs per matchup.

The benchmark played one mirrored pair per matchup with four CUDA
workers, then with one. Both used S = 512, evaluation seed 271828
and one torch thread per worker. The [pair comparison](amp-current-pairs.json)
covered openings, pair seeds, game lengths and scores. The hashes of
the four checkpoints, the config and metrics matched before and after
each sample. Neither execution created a scored evaluation directory.

| Workers | Seconds for 28 games | Games/hour | Projected minutes for 672 games |
| ---: | ---: | ---: | ---: |
| 4 | 67.13 | 1501.61 | 26.85 |
| 1 | 171.48 | 587.83 | 68.59 |

The two sets of 14 pairs matched exactly. The table uses the
benchmark clock. Including setup and shutdown, the two calls took
70.36 and 171.63 seconds respectively. Their [timings and source
hashes](amp-current-member.json) refer to the same weights used to
measure publication. Both returned `feasible: false` against the
18.24-minute interval. The required rate here is 2210.48 games/hour
before fitting the reports. One pair per matchup is a sizing sample.
It gives no concurrent training or production lag measurement.
