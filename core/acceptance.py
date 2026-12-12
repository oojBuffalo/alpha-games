"""M3 and M5 GPU-acceptance-run verification (§12 M3's actual milestone evidence, issue #63).

The tiny CPU tests elsewhere in this repo prove the actor/learner/IPC
*mechanics*; the milestone's real evidence is a recorded run of the full
Blokus config on the human's GPU (``configs/blokus_duo.json``). This module
is the checker the human runs afterward (``scripts/run_selfplay.py
--verify-acceptance``): it reads a run directory's durable artifacts --
shards, checkpoints, and the reduced metrics report -- and validates every
property the milestone's acceptance criteria list, printing a PASS/FAIL
checklist rather than asserting blindly, so a failing run says exactly what
is missing.

Takes an already-constructed :class:`~core.game.Game` rather than importing
one -- the same pattern every other ``core/`` module reading shards or
checkpoints follows (``core.replay_shard.read_shard``,
``core.checkpoint.load_checkpoint``) -- so this module never imports
``games/``; the caller (``scripts/run_selfplay.py``, via
``games.registry``) builds the adapter the run's stored config names.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from core import observability as obs
from core.actor import VALIDATE_TIER_SIMS, validate_actor_self_play_config
from core.artifact_fingerprint import FingerprintMismatchError
from core.checkpoint import list_published_versions
from core.game import Game
from core.metrics import iter_epoch_records, list_procs
from core.observability import (
    SERIES_CONSECUTIVE_MOVER_TRANSITIONS,
    SERIES_GAMES_COMPLETED,
    SERIES_LEARNER_STEP,
    SERIES_POSITIONS_EVALUATED,
    SERIES_SIMS_RUN,
    reduce_run,
)
from core.replay_shard import GameId, ShardInvariantError, read_shard
from core.replay_window import samples_drawn
from core.runconfig import RunConfig

#: The milestone's floor for "at least 20 full games" (design constraints).
MIN_COMPLETED_GAMES = 20

#: Every series design doc §1/§12 M3 documents; :func:`verify_acceptance`
#: checks each is present with a positive cumulative value.
_REQUIRED_POSITIVE_SERIES = (
    SERIES_GAMES_COMPLETED,
    SERIES_POSITIONS_EVALUATED,
    SERIES_SIMS_RUN,
    SERIES_LEARNER_STEP,
)


@dataclass(frozen=True)
class CheckResult:
    """One named acceptance check's outcome.

    Attributes:
        name: Short, stable check name.
        passed: Whether it passed.
        detail: Human-readable evidence or failure reason.
    """

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class AcceptanceReport:
    """The full PASS/FAIL checklist :func:`verify_acceptance` produces.

    Attributes:
        checks: Every check, in evaluation order.
    """

    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        """Whether every check passed."""
        return all(c.passed for c in self.checks)

    def render(self) -> str:
        """Render the checklist as human-readable text.

        Returns:
            One ``[PASS]``/``[FAIL]`` line per check, plus a final verdict
            line.
        """
        lines = [f"[{'PASS' if c.passed else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks]
        lines.append("")
        lines.append(f"verdict: {'PASS' if self.passed else 'FAIL'}")
        return "\n".join(lines)


@dataclass(frozen=True)
class _ShardEvidence:
    games: set[GameId]
    samples: int
    versions: set[int]
    consecutive_game: GameId | None


def _scan_shards(shard_dir: Path, game: Game, *, all_plies: bool) -> _ShardEvidence:
    """Decode one shard at a time. Keep no planes or visit vectors across shards."""
    games: set[GameId] = set()
    versions: set[int] = set()
    samples = 0
    movers: dict[GameId, list[tuple[int, int]]] = {}
    for path in sorted(shard_dir.glob("shard-*.npz")):
        shard = read_shard(path, game)
        samples += len(shard.records)
        for record in shard.records:
            games.add(record.game_id)
            versions.add(record.model_version)
            if all_plies:
                movers.setdefault(record.game_id, []).append((record.ply, record.mover))
    # Under D12 adjacent stored samples can have intervening dropped plies.
    # Only an all-stored run can supply this evidence directly.
    for game_id, rows in movers.items():
        rows.sort()
        if any(a[1] == b[1] for a, b in zip(rows, rows[1:], strict=False)):
            return _ShardEvidence(games, samples, versions, game_id)
    return _ShardEvidence(games, samples, versions, None)


def _m5_checks(
    root: Path,
    config: RunConfig,
    totals: dict[str, float],
    games: int,
    samples: int,
    actors: set[str],
    spike: bool,
) -> list[CheckResult]:
    """Check the §12 window, then reconcile whole-run counters with durable games."""
    play = config.self_play
    try:
        validate_actor_self_play_config(play)
        valid = play.leaf_batch_size > 1
        detail = f"leaf_batch_size={play.leaf_batch_size} (must exceed one)"
    except ValueError as exc:
        valid, detail = False, str(exc)
    checks = [CheckResult("D6 schedule with batched inference", valid, detail)]
    protocol = config.throughput
    window = obs.reduce_window(
        root,
        batch_size=config.training.batch_size,
        warmup_games=protocol.warmup_games,
        measure_games=protocol.measure_games,
        replay_warmup_positions=config.training.replay_warmup_positions,
    )
    rate = window.games_per_hour
    floor = protocol.min_measured_games_per_hour
    checks.append(
        CheckResult(
            f"windowed games/GPU-hour after {protocol.warmup_games} games and "
            f"{config.training.replay_warmup_positions} stored positions",
            rate is not None
            and math.isfinite(rate)
            and rate >= floor
            and window.games_in_window == protocol.measure_games,
            window.reason
            or (
                f"{rate} vs floor {floor}, games {window.start_game_ordinal} "
                f"to {window.end_game_ordinal} ({window.binding_condition})"
            ),
        )
    )

    full = totals.get(obs.SERIES_MOVES_FULL_512, 0)
    mid = totals.get(obs.SERIES_MOVES_MID_256, 0)
    fast = totals.get(obs.SERIES_MOVES_FAST_64, 0)
    fraction = window.mid_tier_fraction
    # Pre-registered sanity band, not a statistical test of D6's p=0.25.
    checks.append(
        CheckResult(
            "PCR tier mix",
            all(
                x is not None and x > 0
                for x in (window.moves_full_512, window.moves_mid_256, window.moves_fast_64)
            )
            and fraction is not None
            and 0.15 <= fraction <= 0.35,
            f"window full={window.moves_full_512}, mid={window.moves_mid_256}, "
            f"fast={window.moves_fast_64}, mid fraction={fraction} (0.15–0.35)",
        )
    )
    stored = totals.get(obs.SERIES_POSITIONS_STORED)
    played = totals.get(obs.SERIES_POSITIONS_PLAYED)
    completed = totals.get(SERIES_GAMES_COMPLETED)
    checks.append(
        CheckResult(
            "D12 counters agree with shards",
            stored == samples == full + mid
            and played == samples + fast
            and completed == games
            and full == games * play.pcr_full_plies,
            f"games={completed} vs {games} ids, stored={stored} vs {samples} samples, "
            f"played={played}, full+mid={full + mid}, fast={fast}",
        )
    )

    # The reducer checks every observed gauge. Also require a reading from
    # each actor, so a missing actor cannot hide behind a healthy peer.
    missing = []
    for actor in sorted(actors):
        gauges = [
            r
            for r in iter_epoch_records(root, f"actor-{actor}")
            if r.get("kind") == obs.KIND_GAUGE and r.get("series") == obs.SERIES_ACTOR_AMP_ACTIVE
        ]
        if (
            not gauges
            or any(r.get("value") != 1 for r in gauges)
            or (window.window_end is not None and gauges[0]["timestamp"] > window.window_end)
        ):
            missing.append(actor)
    checks.append(
        CheckResult(
            "real CUDA and observed actor AMP",
            window.is_cuda is True
            and window.actor_amp_active is True
            and bool(actors)
            and not missing,
            f"CUDA={window.is_cuda}, AMP={window.actor_amp_active}, "
            f"missing or inactive actors={missing}",
        )
    )

    learner_amp = [
        r["value"]
        for r in iter_epoch_records(root, "learner")
        if r.get("kind") == obs.KIND_GAUGE
        and r.get("series") == obs.SERIES_LEARNER_AMP_ACTIVE
        and (window.window_end is None or r["timestamp"] <= window.window_end)
    ]
    checks.append(
        CheckResult(
            "observed learner AMP",
            bool(learner_amp) and all(v == 1 for v in learner_amp),
            f"autocast and GradScaler per launch={learner_amp}",
        )
    )
    markers = list(iter_epoch_records(root, "orchestrator"))
    kinds = [r["kind"] for r in markers]
    if spike:
        complete = kinds == [obs.KIND_SEGMENT_START, obs.KIND_SPIKE_STOP, obs.KIND_SEGMENT_END]
        if complete:
            start, stop, end = markers
            target = stop.get("target")
            seen = stop.get("games_completed")
            complete = (
                type(target) is int
                and type(seen) is int
                and 0 < target <= seen <= games
                and start["timestamp"] <= stop["timestamp"] <= end["timestamp"]
                # Check the actual segment, independently of whether a
                # throughput window could be formed. In-flight games may
                # finish after spike_stop, but never after segment_end.
                and all(
                    start["timestamp"] <= row["timestamp"] <= end["timestamp"]
                    for proc in list_procs(root)
                    if proc == "learner" or proc.startswith("actor-")
                    for row in iter_epoch_records(root, proc)
                )
            )
        checks.append(
            CheckResult(
                "fresh spike_stop then segment_end without shutdown_forced",
                complete,
                f"orchestrator records={kinds}",
            )
        )
    else:
        checks.append(
            CheckResult(
                "production run",
                obs.KIND_SPIKE_STOP not in kinds and obs.KIND_SHUTDOWN_FORCED not in kinds,
                f"orchestrator records={kinds}",
            )
        )
    return checks


def verify_acceptance(
    run_dir: Path | str,
    game: Game,
    run_config: RunConfig,
    *,
    spike: bool = False,
    num_actors: int | None = None,
) -> AcceptanceReport:
    """Read M3 baseline or PCR production evidence, or explicitly a bounded M5 spike.

    A spike can end before the first 200-step publish. Its actors must have
    played the seeded checkpoint but cannot be required to reload a successor.
    """
    root = Path(run_dir)
    play = run_config.self_play
    pcr = play.playout_cap_randomization
    if spike and not pcr:
        return AcceptanceReport(
            (CheckResult("M5 spike", False, "requires playout-cap randomization"),)
        )
    checks = []
    if not pcr:
        checks.append(
            CheckResult(
                f"self-play at the fixed-{VALIDATE_TIER_SIMS}-sim validate tier (D6)",
                play.sims == VALIDATE_TIER_SIMS,
                f"sims={play.sims}, playout_cap_randomization={pcr}",
            )
        )
    try:
        evidence = _scan_shards(root / "shards", game, all_plies=not pcr)
    except (
        OSError,
        ValueError,
        KeyError,
        BadZipFile,
        ShardInvariantError,
        FingerprintMismatchError,
    ) as exc:
        return AcceptanceReport((CheckResult("shards readable", False, str(exc)),))
    num_games = len(evidence.games)
    checks.append(
        CheckResult(
            "shards readable",
            True,
            f"{evidence.samples} sample(s) across {num_games} game(s) decoded",
        )
    )
    checks.append(
        CheckResult(
            f"at least {MIN_COMPLETED_GAMES} completed games",
            num_games >= MIN_COMPLETED_GAMES,
            f"{num_games} distinct game id(s) observed across all shards",
        )
    )
    reduced = reduce_run(root)
    if pcr:
        count = reduced.totals.get(SERIES_CONSECUTIVE_MOVER_TRANSITIONS, 0)
        skip = count >= 1
        detail = f"{SERIES_CONSECUTIVE_MOVER_TRANSITIONS}={count}"
    else:
        skip = evidence.consecutive_game is not None
        detail = (
            f"game {evidence.consecutive_game}"
            if skip
            else "no game had two consecutive stored samples sharing a mover"
        )
    checks.append(
        CheckResult("at least one consecutive-mover (blocked-skip) sequence", skip, detail)
    )

    published = list_published_versions(root / "checkpoints")
    if spike:
        checks.append(
            CheckResult(
                "seeded checkpoint used",
                0 in published and 0 in evidence.versions and 0 in reduced.checkpoints,
                f"published={published}, played={sorted(evidence.versions)}",
            )
        )
    else:
        checks.append(
            CheckResult(
                "actor reload observed (some game played at model_version >= 1)",
                any(v >= 1 for v in evidence.versions),
                f"model_version(s) played: {sorted(evidence.versions)}",
            )
        )
    learner_step = int(reduced.totals.get(SERIES_LEARNER_STEP, 0.0))
    drawn = samples_drawn(learner_step, run_config.training.batch_size)
    checks.append(
        CheckResult(
            "shards ingested and sampled",
            num_games > 0 and drawn > 0,
            f"{num_games} game(s) ingested from shards; samples_drawn={drawn} "
            f"(learner_step={learner_step}, batch_size={run_config.training.batch_size})",
        )
    )

    if not spike:
        checks.append(
            CheckResult(
                "at least one published checkpoint beyond the seeded v0",
                any(v >= 1 for v in published),
                f"published versions: {list(published)}",
            )
        )
        checks.append(
            CheckResult(
                "at least one full publish interval of learner steps",
                learner_step >= run_config.training.publish_interval,
                f"learner_step={learner_step}, "
                f"publish_interval={run_config.training.publish_interval}",
            )
        )

    missing_series = [
        name for name in _REQUIRED_POSITIVE_SERIES if reduced.totals.get(name, 0.0) <= 0
    ]
    checks.append(
        CheckResult(
            "every documented series present with a positive total",
            not missing_series,
            "all present and positive"
            if not missing_series
            else f"missing or zero: {missing_series}",
        )
    )
    checks.append(
        CheckResult(
            "checkpoints x-axis coordinates recorded",
            bool(reduced.checkpoints),
            f"{len(reduced.checkpoints)} checkpoint marker(s) in the reduced report",
        )
    )

    if pcr:
        actors = {gid[1] for gid in evidence.games}
        if num_actors is not None:
            actors.update(str(i) for i in range(num_actors))
        checks.extend(
            _m5_checks(root, run_config, reduced.totals, num_games, evidence.samples, actors, spike)
        )
    return AcceptanceReport(checks=tuple(checks))
