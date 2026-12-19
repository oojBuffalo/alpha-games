# AlphaZero × Blokus Duo

An AlphaZero replication built as a **game-agnostic engine** with thin per-game adapters
behind a stable `Game` interface, targeting a single consumer GPU.

[![CI](https://img.shields.io/github/actions/workflow/status/oojBuffalo/alpha-games/ci.yml?label=CI)](https://github.com/oojBuffalo/alpha-games/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/oojBuffalo/alpha-games)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white)

Proof-of-concept game: Blokus Duo (14×14, 2-player). The design doc is the source of truth —
[`metadocs/blokus-duo-az-design-v0_5.md`](metadocs/blokus-duo-az-design-v0_5.md); `CLAUDE.md`
is the compressed operational digest. The milestone plan lives in §12.
The [actor sweep](docs/bench/m5-leaf-batch.md) selected **batch 32**.
A [separate run](docs/bench/m5-throughput.md) passed M5 at
**8,561.41 games/GPU-hour**. The [timing audit](docs/bench/transfer-acceptance.md#publication-intervals)
measured 11.28 minutes between trained checkpoints.
[Concurrent evaluation](docs/bench/transfer-preflight.md#paired-results) slowed training by
23.24% and 23.27% in the two comparisons. The faster scoring setup
managed 1,747 games/hour during training. The third checkpoint needs
at least 3,574. **M5.5 remains on hold.**

> [!IMPORTANT]
> The design doc is the source of truth. Decisions D1–D12 are pinned — if the code needs to
> contradict it, update the doc first, then the code.

## Highlights

- **Game-agnostic core** — a stable `Game` ABC with thin per-game adapters; adding a game
  touches only `games/` and `configs/`.
- **Sparse, player-aware MCTS** — `{N,W,Q,P}` over legal actions only, never dense over the
  17,836-action space; Q is stored in the parent-mover's perspective, so PUCT selection needs
  no negamax flip.
- **Single-GPU target** — built for one consumer GPU (RTX 4060 Ti 16GB); self-play throughput,
  not network size, is the binding constraint.
- **Oracle-first correctness** — a slow, independently-implemented reference engine is
  differential-tested against the fast path before anything ships.

## Setup

Requires Python 3.11+ (CI runs 3.12). `core/` is pure-stdlib through M0; NumPy/torch
are needed from M2 onward for encoding/training.

```sh
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -r requirements-dev.txt
```

`requirements.txt` / `requirements-dev.txt` mirror the dependencies declared in
`pyproject.toml` (the source of truth); an editable install works the same way:

```sh
python3 -m pip install -e ".[dev]"   # pytest + ruff (optional: pyproject sets pythonpath)
```

On a machine without a CUDA GPU (e.g. CI), install the CPU-only torch wheels first so
the editable/requirements install doesn't resolve the multi-GB CUDA build:

```sh
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements-dev.txt
```

## Usage

```sh
python3 -m pytest                     # full battery
python3 -m pytest -m "not slow"       # fast subset (skips the high-sim search sweeps)
python3 -m ruff check . && python3 -m ruff format --check .
```

CI (`.github/workflows/ci.yml`) runs lint, format check, and the full battery on push/PR.

Fixture generation (M1 Blokus battery) — both write to `tests/fixtures/blokus/*.json` with
the orientation hash + encoding conventions embedded; regeneration on unchanged code must be
byte-identical:

```sh
python3 scripts/gen_blokus_symmetry_table.py   # orientation/symmetry table (seconds)
python3 scripts/gen_blokus_perft.py            # perft(3), Klein-4 orbit-reduced (~3 min)
```

Optional, GPU-only, manual (RTX 4060 Ti 16GB): the D5 batch-size sweep behind the batch-256
pin, `docs/bench/m2-train-step.md` is observational only, and CI never runs it.

```sh
python3 scripts/bench_train_step.py --out docs/bench/m2-train-step.md
```

### M5 hardware protocol

The [seven-point sweep](docs/bench/m5-leaf-batch.md) selected **batch 32**.
It reached 8,525.77 games/GPU-hour against a cutoff of 8,214.22.
The [second clock](docs/bench/transfer-preflight.md#sweep-on-the-installed-actor)
also selected 32. The full profile uses the 512/256/64 schedule and drops
fast-tier positions. An M3 run cannot resume under these settings.
Use `--fork-from` for a new lineage.

To reproduce the sweep, use an idle RTX 4060 Ti 16 GB with CUDA and
preserve the seven independent run directories under `runs/blokus_duo/`.

```sh
python3 scripts/bench_leaf_batch.py --out docs/bench/m5-leaf-batch.md
```

After interruption, repeat `--reuse RUN_DIR` for each completed point.
A point with an insufficient window needs a fresh longer run. Never reduce
the 50-game warm-up or the following 200-game measurement. The start also
requires 1,024 stored positions, which can take longer than 50 games.

The evidence table retains unrounded rates, launch IDs and config hashes.
Run `python3 -m pytest tests/test_blokus_duo_config_file.py` to check
the production config against the measured selection. A serial winner
requires revisiting §12 before promotion.

Launch a **separate** bounded acceptance run. The report checks the selection
and rejects every sweep run ID, even if a directory was moved or renamed.
Use the new directory for verification and reporting.

```sh
python3 scripts/run_selfplay.py configs/blokus_duo.json --spike-games 5200
python3 scripts/run_selfplay.py --verify-spike RUN_DIR
python3 scripts/report_m5_throughput.py RUN_DIR --out docs/bench/m5-throughput.md
```

The launch command prints the run directory. It exits 1 if the game target
was missed or a worker failed. A `child_failed` record preserves an unexpected
exit code even if the remaining actors reached the target. Both verification
and `--reuse` reject such a run. Start that point again in a fresh directory.

The [December 19 run](docs/bench/m5-throughput.md) passed all 16 checks.
It measured 71,359 stored positions/hour. The [replay checks](docs/bench/transfer-acceptance.md#checks-after-shutdown)
cover the full run, including 707 learner updates.

The [December 17 run](docs/bench/amp-throughput.md) passed all 16 checks.
The window measured 43,811 stored positions/hour with no learner updates.
The [clock and replay audit](docs/bench/amp-acceptance.md) covers the
full run. Its publish interval uses the markers at 200-step boundaries.
The [December 14 sweep](docs/bench/anchor-leaf-batch.md) and
[acceptance run](docs/bench/anchor-throughput.md) used the earlier learner.

The [earlier M5 pass](https://github.com/oojBuffalo/alpha-games/blob/c26e8b68fc47c65c78b48a8bad8e557b7f3487b6/docs/bench/m5-throughput.md) and
[evaluation preflight](docs/bench/m5_5-preflight.md) used placement scans.
Keep those timings separate from the anchor-mask measurements.

The measured floor is 450 games/GPU-hour. The checklist also requires
the recorded 16 GB GPU, observed mixed precision, D6 simulation counts,
genuine skipped turns, agreement between metrics and replay shards, and a
clean bounded stop. A failure returns to §12 before production.
The 100 games/hour projection floor belongs to M2.5.

Without test caps or `--spike-games`, the launcher waits for the learner
to finish its scheduled updates. Actors finish in-flight games and stop
before playing at K. After the learner exits, the launcher signals any
remaining actors and closes the GPU-hour segment. On resume, the learner
repairs a missing or stale `latest` pointer from the published checkpoints.
An early worker exit also stops the other processes. The command exits
1 on incomplete training, a child failure or a forced shutdown. A clean
stop requires the complete sequence of published checkpoints from 0
through K. Evaluation can finish its remaining pairs independently.
Run the separate acceptance checks before using these results.

### Replay evidence

Keep the whole `shards/` directory when moving a PCR run, including
`replay-manifest.json` and `evicted/`. Before deleting a payload, the
learner writes a small JSON record with the original game index and
model version of each sample, the shard identity, the adapter fingerprint
digest and a checksum. The record contains no planes or policy targets.
On restart the learner checks the record before retrying an interrupted
delete. A surviving older payload can supply a missing record. A failed
check or write leaves the payload in place.

Verification counts the available payloads first, including the last
actor writes. Only a missing shard marked evicted can use its matching
record. A run that already discarded an older shard without saving its
identities lacks enough evidence for the D12 check. The verifier
leaves the run untouched.

`--verify-acceptance RUN_DIR` preserves the ten checks for an M3 run.
On a PCR production run it also checks M5 evidence and rejects spike runs.
Launch JSON uses schema 4. Stored config versions 1–3 migrate in memory
without rewriting their provenance. Use `--fork-from RUN_DIR` to change
search budgets, PCR or batch size.

### M5.5 evaluation preflight

For a reproducible timing comparison, run `scripts/run_eval.py` with
`--bench` on the same frozen checkpoints, seeds and sample size. Compare
`pair_records_sha256` across serial, parallel and grouped runs. It covers
each matchup, pair index, seed, score and both games' openings and lengths.
The parent checks the schedule and computes this digest after timing
play. The benchmark writes no scored games. The [search checks](docs/bench/evaluation-search.md)
also compare the requests and choices inside each pair.

Follow the [paired measurement runbook](docs/bench/m5_5-runbook.md) to
measure the training slowdown from concurrent evaluation. Run
`scripts/bench_eval_preflight.py` once per execution, using the same
frozen training seed and published checkpoints. Preserve the result
even if the slowdown exceeds 5%. The [isolated timings](docs/bench/evaluation-service.md#results-on-the-rtx-4060-ti)
size the evaluator. Also budget for scoring, later historical opponents
and contention during training. Keep the CPU assignments fixed and
retain both arms for every [paired measurement](docs/bench/evaluation-service.md#paired-training-comparisons).

## Project Layout

- `core/` — game-generic engine: the `Game` ABC + v1-envelope assertion (`core/game.py`)
  and the sparse, player-aware PUCT search (`core/mcts.py`). No game- or network-specific
  logic. Pure-stdlib through M0.
- `games/` — one package per adapter. M0 ships `tictactoe/` and `connect4/` (reference
  games); Blokus (M1) and Othello (M1.5) follow. **Adding a game touches only `games/`
  and `configs/`.**
- `tests/` — the test battery, incl. an independent max-n reference solver
  (`tests/reference/`) and the synthetic pass-game / bad-adapter fixtures (`tests/fixtures/`).
- `scripts/` — fixture generation (`gen_blokus_*.py`) and the manual GPU training-step
  benchmark (`bench_train_step.py`).
- `docs/` — AlphaZero background reading (design outline + preprint).
- `metadocs/` — the design doc; source of truth for architecture and the milestone plan.

## Contributing

Follow `CLAUDE.md` — the project's compressed operational digest (working principles,
milestone process, invariants). At minimum, both of these must pass before opening a PR — CI
re-runs the full battery (without `-m "not slow"`):

```sh
python3 -m pytest -m "not slow"
python3 -m ruff check . && python3 -m ruff format --check .
```

## License

MIT — see [LICENSE](LICENSE).

## References

- Silver et al., *A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play* (AlphaZero), Science 2018; preprint under
  [`docs/alphazero_preprint.pdf`](docs/alphazero_preprint.pdf) (arXiv:1712.01815).
- KataGo (Wu, 2020) — playout-cap randomization and the deferred auxiliary-target bundle.
