# Reproduce one M5.5 evaluation preflight

Run a single OFF then ON pair on the idle 16 GB RTX 4060 Ti used for
M5. The [comparison after the AMP correction](frozen-read.md#paired-comparison-order)
uses a different grid and restore from the [earlier run](anchor-evaluation.md).
Hold the build, training snapshot and frozen reference directory fixed
within a comparison. The command only writes
to a new experiment directory. It leaves the original snapshot and
scored evaluation namespace alone.

## Before using the GPU host

These commands describe bounded diagnostics. Production training
requires a separate decision. For unattended work on the project
host, follow the owner's storage safety rules before any setup,
seed run or comparison.

1. Use a dedicated agent environment. The personal WSL distribution
   is outside scope. On a VM, verify the actual backing volume,
   its filesystem and the maximum disk size on the host. For WSL
   require NTFS, a cap below the volume's capacity, a separate
   agent distribution, a tested backup on another physical disk,
   the storage guard on each client and the minute watchdog.
2. State a write budget in GiB. The [paired driver](../../scripts/bench_eval_preflight.py)
   copies the seed twice and keeps the first arm while the second
   runs. Include both copies, new checkpoints, replay, staging,
   logs and temporary files. Include the work in flight after a
   stop request. Budget the seed job and any result copies separately.
3. Run `disk-gate.sh` with that budget on every machine receiving
   writes, covering all affected volumes before **each** job. In
   WSL verify that `/etc/disk-gate.paths` names the mounted Windows
   drive containing this particular virtual disk. Check that drive
   and the guest in the gate output. Stop if either check is missing
   or fails. Leave the 20 GiB reserve intact.
4. Use `tmux -L agent` for remote background work so the watchdog
   can stop it. On an I/O error, read-only remount, space error or
   VM connection reset, stop work and alert the owner. Leave the VM,
   WSL and its disks alone. Never restart them to investigate.
5. Preserve commits and verified results on the Mac, including
   failed measurements and exclusion reasons. Before the next job
   remove only the completed job's disposable outputs and check
   free space again on the host. Deleting guest files can leave
   the backing disk at its previous size.

If the exit record or the required measurements are missing, keep
the outcome unknown. A disconnected terminal cannot establish
that a detached job stopped.

## Prepare the inputs

1. Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1`
   in the environment. Start a short seed run with
   `python3 scripts/run_selfplay.py configs/blokus_duo.json --spike-games 12`.
   Keep the printed directory as `SEED`. The run must have a resume
   checkpoint with optimizer and scaler state, stored replay and at
   least one learner step.
2. Set `REFERENCE` to the immutable training directory containing the
   already published evaluation checkpoints. The sizing run used
   October members 1 and 2. The newest schedulable member will be the
   candidate. Use a trusted local run, as for `scripts/run_eval.py`.
3. Size `--bench-pairs` to keep evaluation running past the entire ON
   interval. The value controls the number of mirrored pairs played
   per cell during the benchmark. It does not change the 24-pair scoring
   protocol. The example reproduces the first execution from the grid
   after the AMP correction. That comparison used a restore with 16
   completed games and four successful optimizer steps. See the
   [snapshot record](amp-eval-restore.json) and the execution table for
   the remaining bench pair counts.

```sh
python3 scripts/bench_eval_preflight.py "$SEED" "$REFERENCE" runs/paired-cuda \
  --device cuda --workers 4 --torch-threads 1 --bench-pairs 24
```

## Compare a separate CPU allocation on Linux

Launch the paired command under `taskset` with the training CPUs.
Use `--eval-cpus` for the dedicated benchmark process. The IDs must
be nonnegative, in increasing order and distinct. This example reserves
two physical cores for evaluation on the six-core test host where each
pair of consecutive logical CPUs shares a core.

```sh
taskset -c 0-7 python3 scripts/bench_eval_preflight.py "$SEED" "$REFERENCE" runs/paired-split \
  --device cuda --workers 2 --torch-threads 1 --pairs-per-worker 12 \
  --bench-pairs 10 --eval-cpus 8 9 10 11
```

Without the option, the evaluator inherits training's CPU allocation.
On systems with affinity support the preflight checks training's
allocation before and after both restores and the evaluator's before
and after play. The two training windows carry `training_cpu_ids`.
The ON window also carries `eval_cpu_ids`. Verify both sets against
the intended launch. Preserve the training allocation with `taskset`
on self-play and use the measured evaluation set on `scripts/run_eval.py`.
For this example those prefixes are `taskset -c 0-7` and `taskset -c 8-11`.

The launch records the actual evaluator CPU IDs in `eval/execution.json`.
A difference, including a missing set on only one side, disqualifies
the comparison under observation rule v9. The evaluator cannot observe
a separately launched trainer's CPU assignment. Keep the production
training command with the trial evidence. A passing comparison and a
sustainable evaluation rate are still required before starting M5.5.

## Read the result

The two training launches use independent byte-for-byte copies of the
same snapshot. They stop at the original completed-game count plus the
configured warm-up and measurement counts. Each arm observes complete
actor records as they arrive, reading the monotonic clock and learner
step at the two boundaries. The observer polls every 5 ms, orders
simultaneous actor flushes by their timestamps and excludes learner
updates after each game. It rejects a boundary detected 100 ms or more
late and verifies both observations against the complete event logs.

Check each actor's game deltas and the learner's step totals in file
order before merging them. Each game delta must equal one. Use finite
numeric times throughout the segment. Ties are valid. For the stop
count, add the games in the restored snapshot to the completions
timestamped at or before the stop. The orchestrator cannot have seen
more than this sum. Games and updates in flight may finish afterwards,
through the segment end. Retain the observations and repeat both arms
if reconciliation fails.

Self-play continues on CUDA in both arms. Only ON starts the real
evaluation benchmark. Its measured play time must cover the entire
window even if all setup and teardown time fell on one side.

A complete pair produces `windows.json` and `verdict.json`. Keep both
even for a breach. The command exits 0 for a pass, 1 for a valid breach
and 2 for invalid arguments or rejected measurements. A slowdown
strictly above 5% breaches the throughput bound. The benchmark cannot
establish publish-time lag. Production also needs a feasible evaluator
and matching device, worker count, thread count and pairs per worker.

For [grouped inference](shared-evaluation.md) set the same
`--pairs-per-worker P` on the preflight, the sizing benchmark and the
evaluation launch. P controls concurrent independent pairs per process.
The benchmark still samples `--bench-pairs` per matchup. Production
still plays all 24 pairs. Check `eval_pairs_per_worker` in the ON
window against `pairs_per_worker` in the launch's `eval/execution.json`.
An omitted value means one. Mismatched settings give insufficient data.

The October reference averaged 1.128393 hours per publication. The
[corrected learner](amp-acceptance.md#observed-publish-interval) averaged
0.304006 hours over two intervals. Evaluate the same games against both
intervals. A feasible flag from the October reference alone cannot
qualify a production launch. Account for the additional historical
opponents later in the run and leave time to generate reports.

Read `feasible` for the checkpoint named by `candidate_version`.
The full schedule estimate assumes each checkpoint will have every
earlier opponent available. It uses the configured number of pairs,
even if you sampled just one. `peak_checkpoint_version` is the first
checkpoint with the largest game count. `peak_margin_seconds` subtracts
its projected play time from the mean publication interval. It stays
unknown without a complete, increasing series of at least two markers.

For example, at one second per game and a 677-second interval,
checkpoint 3 would fit with five seconds left. The first 720-game
checkpoint would need 43 more seconds. The 30-checkpoint schedule
has 21,024 games. The estimate assumes the same average game time
throughout. A positive margin still has to cover changes in game
length, startup, reporting and contention with training.

During catch-up, use `current_lag` in `eval/liveness.json` to track the
remaining checkpoints. The monitor refreshes it on the next successful
tick after the complete prefix advances, even during the final report.
Several completions can share a refresh. The lag limit still uses the
samples recorded at publication. Catch-up can bring the backlog to zero
without clearing a prior breach. The [catch-up check](live-progress.md)
compares the saved count with the fully evaluated checkpoints.

Only when a corresponding evaluation launch exists, attach the measured
windows to its liveness report. This updates the launch's
`eval/liveness.json`. Set `EVAL_CONFIG` to that launch's configuration.

```sh
python3 scripts/run_eval.py "$EVAL_CONFIG" --liveness \
  --throughput-windows runs/paired-cuda/windows.json
```

An incomplete arm, a changed input, a missing learner update or an
evaluation interval too short to prove coverage invalidates the pair.
Retain the directory for diagnosis. Each arm saves its resumed training
logs and a successful observation in `observed.json`. A completed
benchmark saves `active.json`. Only `windows.json` indicates both arms
passed validation.

Check the failed arm's actor, learner and orchestrator logs. A gap in
step numbers and a timestamp outside the launch segment are different
failures. Even with consecutive steps, a game or update before segment
start or after segment end invalidates the comparison. Each actor's
game timestamps and the learner's step timestamps must also stay in
order within that process. A backward step can disappear when merging
actor logs, even when both boundary readings match. Ties are allowed.
The error identifies the file, the record and both timestamps. The
game number here counts that actor's resumed games from one. The step
number includes updates before the restore. Keep the logs.
Do not clip the final step or change its timestamp to obtain a verdict.

For a rejected boundary, check which arm and endpoint failed. The
message compares the observed timestamp with the final actor logs.
Game numbers count from the restore. A range means multiple games
shared a timestamp. The completed-game counter includes restored
games. The learner comparison uses the observed actor timestamp.
The detection delay must be at least zero and below 100 ms. An
incorrect timestamp alone invalidates a boundary even when its
learner step and detection delay pass.

Retry both arms in a new directory, increasing `--bench-pairs` if
coverage was short. Never repeat a valid breach to replace it with a
better result. For a subsequent execution, reuse the original seed,
never a resumed copy.

### Check the publication record

Use the learner's `checkpoint_published` records for both sizing and
lag. An actor's log cannot fill a missing learner event. A repeated
JSON field invalidates the whole line, including a grouped write.
The live monitor can pick up a later valid event. Offline reduction
rejects a damaged log instead of publishing an ambiguous Elo curve.

If `eval/manifest.json` is unreadable or repeats a field, stop.
The manifest supplies each cell's completion time for both lag
and scoring. Keep it intact and check a verified backup before
resuming. The last saved report predates this failed read.

Check `invalid_lag_samples` in `eval/liveness.json`. It counts complete
lines in `eval/liveness.jsonl` that the reader could not use. The
monitor keeps these lines and continues sampling. A nonzero count
prevents a pass even if the harness catches up. Two verified adjacent
lags above four still establish a breach. Keep the original files for
diagnosis. Only the writer can discard an unterminated final fragment
on restart.

The two live rates are descriptive. If a game count is missing,
nonintegral or negative, report its interval's rate as `null`. If
a damaged game record has no usable time, it cannot be assigned to
one interval. The same applies to an unreadable actor log line.
Leave game rates unknown for the log. Keep a valid
learner rate, lag readings and the independent A/B result. Unusable
learner steps or nonfinite calculations likewise give `null` for
the affected measurement.

### Check a damaged scoring file

A cell starts with a header and adds one line for each mirrored
pair. Every complete line must be a JSON object with unique field
names, including inside each game. A repeated score, seed or
opening makes the line ambiguous even when both values agree.

On a read error, keep the original file and use the reported line
number to inspect a copy. Verify a backup against the run and
checkpoint before restoring it. Never choose which repeated value
should count. A writer can recover a partial last line left by an
interrupted append after it verifies the complete lines.

### Keep one set of scores throughout a report

Read each completed cell once per snapshot. Check its header and
pairs and compute the content hash from the same bytes. Retain
the scores, agent identities and search budget of the contiguous
prefix in sorted cell order. Use that evidence for the point fit,
resampling, production checks and plateau windows. An earlier
window uses only its own members and their hashes.

Completed files must remain unchanged. A file restored or replaced
while a report runs cannot contribute scores or settings under an
older fingerprint. A new snapshot must still read and validate the
files on disk. If previously published evidence has changed, preserve
the files and follow the recovery procedure below.

### Restore missing completion records

Preserve the original evidence and work on a verified copy. If a
published verdict and at least one matching curve still identify the
scored games, the watch can restore a missing manifest, a missing
member or a lost completion flag. A damaged or ambiguous manifest
still stops the read. Do not remove it to force this path.

Check the complete proposed schedule, headers, seeded pairs and the
published fingerprint under the writer and manifest locks. Persist the
recovered cell files and their directory before replacing the manifest
once. A failure before replacement must leave the prior manifest intact
or absent. If directory sync fails after replacement, the whole prefix
may be visible. The next launch must sync it before starting the monitor.
Neither case requires replaying a scored game.

Keep the original timestamps of intact entries. A recovered completion
records the recovery time. It cannot establish when the game originally
finished. Preserve the old lag samples and treat any resulting mismatch
as insufficient evidence under the existing observation rule.

In a [recovery check](watch-validation.json) on a disposable copy
of the 30-member Micro-Blokus rehearsal, the writer synced 438
cell files, restored the manifest in one replacement and played
zero pairs. A second launch made zero manifest replacements.
All 30 lag samples survived. The original rehearsal had breached
the lag bound. Its recovered timestamps could not prove the
historical bound, so the new result was unknown. Keep the original
breach in the record.

### Resume after a damaged report

The watch can reuse a report when its evidence still matches, the
shared curve and the archived copy named by the verdict agree, and
the point results and publication status are consistent. Check the
archived filename against the expected SHA-256 before opening it.
If either copy still matches the published digest, the watch checks
previously published cell bytes against that evidence before it
can issue a replacement report.

Keep the original files for diagnosis. A missing curve copy, a stale
verdict or ambiguous fields in a report require a fresh report.
Resume the watch to rebuild from verified records. Completed cells
need no new games. A repeated field in the launch configuration,
recorded configuration or schedule is an input error. Restore the
verified original before relaunching.

The reuse check compares the point estimates and the decision with
the saved intervals. It cannot independently verify the bootstrap
endpoints. To recompute those as well, run the full report.

```sh
python3 scripts/run_eval.py "$EVAL_CONFIG" --report
```

### Verify the GPU time behind a plateau reading

`--plateau` reads the completed scores and the shared Elo curve. It
checks the curve’s snapshot fingerprint and compares GPU time for
each member with the run’s checkpoint markers. If a coordinate in
the current window is missing, disagrees with the markers or moves
backwards, the result is `insufficient_data`. A gap confined to the
previous window prevents confirmation. Duplicate member versions
in the curve and invalid numbers stop the read.

A repeated publication in the learner log keeps the original time
and position count. Conflicting learner steps, missing or invalid
timestamps and segment boundaries outside the orchestrator logs
are errors. Even an ordinary observation can affect the GPU time
credited to a launch interrupted by a crash.

Read `ci_equivalent` alongside `ci_narrow`. A narrow interval can
still extend beyond the equivalence margin. Check `gpu_hours_span`
for both windows. A missing span cannot satisfy the eight-hour rule.

Preserve the original curve and metrics. Check the run directory
and its learner and orchestrator logs before rebuilding the report.
A fresh report can replace a stale curve. It cannot recreate lost
markers. The following check writes nothing and takes no action.

```sh
python3 scripts/run_eval.py "$EVAL_CONFIG" --plateau
```

### Recover a missing or invalid execution record

The watch loop writes the schedule before playing the first pair.
From then on, a missing or invalid `eval/execution.json` leaves
throughput unverified. Publication lag can still update. A standalone
preflight recorded before a launch cannot establish which settings the
harness actually used.

Preserve the original files. Check the launch record and window files
for duplicate keys, including inside each arm. Keep checkpoint and
hardware identities as strings or structured records. Restore a verified copy
of the latest launch record or use the next real launch to record its
execution. Compare those settings with the ON arm. A mismatch requires
a new paired comparison for that execution. Rewriting the launch record
by hand cannot establish what ran.
