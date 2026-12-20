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
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, KeysView
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

from core import observability as obs
from core.actor import VALIDATE_TIER_SIMS, validate_actor_self_play_config
from core.artifact_fingerprint import (
    FingerprintMismatchError,
    build_fingerprint,
    fingerprint_digest,
)
from core.benchmark_hardware import is_canonical_hardware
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
from core.replay_window import (
    ReplayManifestError,
    evicted_positions,
    manifest_path,
    read_manifest,
    samples_drawn,
)
from core.run_identity import STORAGE_POLICY_D12_DROP, read_run_record
from core.runconfig import RunConfig, SelfPlayConfig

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
    samples_by_game: Counter[GameId]
    versions: set[int]
    consecutive_game: GameId | None
    plies_by_game: dict[GameId, list[int]]

    @property
    def games(self) -> KeysView[GameId]:
        return self.samples_by_game.keys()

    @property
    def samples(self) -> int:
        return self.samples_by_game.total()


_SHARD_ERRORS = (
    OSError,
    ValueError,
    KeyError,
    BadZipFile,
    ShardInvariantError,
    ReplayManifestError,
    FingerprintMismatchError,
)


def _scan_shards(shard_dir: Path, game: Game, *, all_plies: bool) -> _ShardEvidence:
    """Decode one shard at a time. Keep no planes or visit vectors across shards."""
    samples: Counter[GameId] = Counter()
    versions: set[int] = set()
    movers: dict[GameId, list[tuple[int, int]]] = {}
    pinned: dict[GameId, int] = {}
    plies: dict[GameId, list[int]] = defaultdict(list)

    def record_sample(game_id: GameId, version: int, ply: int | None) -> None:
        samples[game_id] += 1
        versions.add(version)
        if not all_plies:
            if pinned.setdefault(game_id, version) != version:
                raise ValueError(
                    f"{game_id} changed model_version from {pinned[game_id]} to {version}"
                )
            if ply is not None:
                plies[game_id].append(ply)

    # A final actor flush may be newer than the learner's last rescan.
    # Inspect every payload, including marked files still awaiting unlink.
    missing = {}
    if not all_plies:
        manifest = read_manifest(manifest_path(shard_dir))
        missing = {entry.shard_id: entry for entry in manifest.shards}
    for path in sorted(shard_dir.glob("shard-*.npz")):
        shard = read_shard(path, game)
        if (entry := missing.pop(path.name, None)) is not None:
            entry.check_shard(shard)
        for record in shard.records:
            record_sample(record.game_id, record.model_version, record.ply)
            if all_plies:
                movers.setdefault(record.game_id, []).append((record.ply, record.mover))
    if missing:
        fingerprint = fingerprint_digest(build_fingerprint(game))
        for entry in missing.values():
            for game_id, version, ply in evicted_positions(shard_dir, entry, fingerprint):
                record_sample(game_id, version, ply)
    # Under D12 adjacent stored samples can have intervening dropped plies.
    # Only an all-stored run can supply this evidence directly.
    for game_id, rows in movers.items():
        rows.sort()
        if any(a[1] == b[1] for a, b in zip(rows, rows[1:], strict=False)):
            return _ShardEvidence(samples, versions, game_id, plies)
    return _ShardEvidence(samples, versions, None, plies)


def fresh_run_id(root: Path) -> str:
    """Use the launch identity even when the evidence directory has been moved."""
    record = read_run_record(root)
    if record.lineage is not None or record.storage_policy != STORAGE_POLICY_D12_DROP:
        raise ValueError(f"{root}: expected a fresh run under D12")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", record.run_id):
        raise ValueError(f"{root}: invalid run id")
    return record.run_id


def check_actor_amp(root: Path, actors: set[str], window: obs.WindowedRun) -> CheckResult:
    """Require real CUDA and an observation from every expected actor."""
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
    # Check the recorded device of the measured segment, independent of
    # the host running verification. Old fixed-tier runs never need this.
    start = {}
    for marker in iter_epoch_records(root, "orchestrator"):
        if marker.get("kind") == obs.KIND_SEGMENT_START and (
            window.window_end is None or marker["timestamp"] <= window.window_end
        ):
            start = marker
    gpu = start.get("gpu_name")
    memory = start.get("gpu_memory_bytes")
    return CheckResult(
        "real CUDA and observed actor AMP on RTX 4060 Ti 16 GB",
        window.is_cuda is True
        and is_canonical_hardware(gpu, memory)
        and window.actor_amp_active is True
        and bool(actors)
        and not missing,
        f"CUDA={window.is_cuda}, GPU={gpu}, bytes={memory}, AMP={window.actor_amp_active}, "
        f"missing or inactive actors={missing}",
    )


def _event_time(proc: str, row: dict) -> float:
    stamp = row.get("timestamp")
    if type(stamp) not in (int, float) or not math.isfinite(stamp):
        raise ValueError(f"{proc} event needs a finite numeric timestamp")
    return stamp


def _progress_records(root: Path, proc: str) -> Iterator[dict]:
    """Check progress in writer order before relying on the merged timeline."""
    series = SERIES_LEARNER_STEP if proc == "learner" else SERIES_GAMES_COMPLETED
    previous = None
    count = 0
    for row in iter_epoch_records(root, proc):
        if row.get("series") == series:
            count += 1
            stamp = _event_time(proc, row)
            if previous is not None and stamp < previous:
                raise ValueError(f"{proc} {series} record {count} at {stamp} precedes {previous}")
            previous = stamp
        yield row


def check_spike_stop(root: Path, games: int | float, *, minimum_target: int = 1) -> CheckResult:
    """Check the bounded stop against all child timestamps, including in-flight work."""
    markers = list(iter_epoch_records(root, "orchestrator"))
    kinds = [r["kind"] for r in markers]
    complete = kinds == [obs.KIND_SEGMENT_START, obs.KIND_SPIKE_STOP, obs.KIND_SEGMENT_END]
    detail = f"orchestrator records={kinds}"
    if complete:
        lower, stopped, upper = (_event_time("orchestrator", row) for row in markers)
        stop = markers[1]
        target = stop.get("target")
        seen = stop.get("games_completed")
        complete = (
            type(target) is int
            and type(seen) is int
            and minimum_target <= target <= seen <= games
            and lower <= stopped <= upper
        )
        # The observer can miss another simultaneous completion. Every game
        # it did count must already exist at the stop, up to timestamp ties.
        at_stop = 0
        for proc in sorted(list_procs(root)):
            if proc != "learner" and not proc.startswith("actor-"):
                continue
            outside = False
            for row in _progress_records(root, proc):
                stamp = _event_time(proc, row)
                if not outside and not lower <= stamp <= upper:
                    detail += f", {proc} event at {stamp} outside segment [{lower}, {upper}]"
                    outside = True
                    complete = False
                if (
                    proc.startswith("actor-")
                    and row.get("kind") == obs.KIND_DELTA
                    and row.get("series") == SERIES_GAMES_COMPLETED
                    and stamp <= stopped
                ):
                    at_stop += 1
        complete = complete and at_stop >= seen
        if not complete:
            detail += (
                f", target={target}, claimed={seen}, completed by stop={at_stop}, final={games}"
            )
    return CheckResult(
        "fresh spike_stop then segment_end without shutdown_forced",
        complete,
        detail,
    )


def _actor_games(root: Path, proc: str) -> Iterator[dict[str, int]]:
    """Read one actor's game boundaries in writer order, including earlier epochs."""
    counters: dict[str, int] = {}
    timestamp = None
    for row in _progress_records(root, proc):
        name = row.get("series")
        if name not in obs.ACTOR_GAME_SERIES:
            if isinstance(name, str) and name.startswith("inference_batch_size_"):
                raise ValueError(f"{proc}: unknown inference bucket {name}")
            continue
        if not proc.startswith("actor-") or row.get("kind") != obs.KIND_DELTA:
            raise ValueError(f"{proc}: {name} must be an actor delta")
        if name == SERIES_GAMES_COMPLETED:
            if counters:
                yield counters
            counters = {}
            timestamp = row["timestamp"]
        elif not counters or row["timestamp"] != timestamp:
            raise ValueError(f"{proc}: {name} outside a game flush")
        count = row["value"]
        if (
            type(count) not in (int, float)
            or not math.isfinite(count)
            or count < 0
            or count != int(count)
        ):
            raise ValueError(f"{proc}: invalid {name} count {count!r}")
        if name in counters:
            raise ValueError(f"{proc}: duplicate {name} in one game")
        counters[name] = int(count)
    if counters:
        yield counters


def _check_game(counts: dict[str, int], play: SelfPlayConfig, *, sweep: bool) -> str | None:
    """Return the first contradiction in one D6/D12 game, even outside the window."""
    if counts[SERIES_GAMES_COMPLETED] != 1:
        return "expected one game per flush"
    full = counts.get(obs.SERIES_MOVES_FULL_512, 0)
    mid = counts.get(obs.SERIES_MOVES_MID_256, 0)
    fast = counts.get(obs.SERIES_MOVES_FAST_64, 0)
    played = full + mid + fast
    if full != play.pcr_full_plies or counts.get(obs.SERIES_POSITIONS_PLAYED) != played:
        return "played positions disagree with D6 tiers"
    if counts.get(obs.SERIES_POSITIONS_STORED) != full + mid:
        return "stored positions disagree with D12"
    if counts.get(SERIES_CONSECUTIVE_MOVER_TRANSITIONS, 0) >= played:
        return "impossible consecutive-mover count"
    budget = full * play.sims + mid * play.pcr_mid_sims + fast * play.pcr_fast_sims
    if counts.get(SERIES_SIMS_RUN) != budget:
        return "simulation count disagrees with D6 tiers"
    # A backed-up simulation evaluates at most one leaf. Terminal leaves
    # cost a simulation but do not call the network.
    if not 0 < counts.get(SERIES_POSITIONS_EVALUATED, 0) <= budget:
        return "missing or impossible number of evaluated positions"
    if (
        sweep
        or obs.SERIES_INFERENCE_BATCHES in counts
        or any(k.startswith("inference_batch_size_") for k in counts)
    ):
        if not obs.inference_counts_match(counts, play.leaf_batch_size):
            return "inference batches cannot account for the evaluated positions"
    return None


def _check_plies(plies: list[int], counts: dict[str, int]) -> str | None:
    if any(ply < 0 or ply >= counts[obs.SERIES_POSITIONS_PLAYED] for ply in plies):
        return "stored ply outside the played game"
    if len(set(plies)) != len(plies):
        return "duplicate stored ply"
    # The stored count already equals full + mid. Too many distinct
    # later plies necessarily displaced an always-full opening move.
    later = sum(ply >= counts[obs.SERIES_MOVES_FULL_512] for ply in plies)
    if later > counts.get(obs.SERIES_MOVES_MID_256, 0):
        return "missing full-budget opening ply"
    return None


def check_game_records(
    root: Path,
    play: SelfPlayConfig,
    samples: Counter[GameId],
    *,
    num_actors: int | None = None,
    require_batches: bool = False,
    plies_by_game: dict[GameId, list[int]] | None = None,
) -> CheckResult:
    """Reconcile each game's counters before trusting the warm-up boundary.

    One actor publishes in increasing game-index order. Reserved indices
    may have gaps and a shard may hold more than one game. Across actors,
    simultaneous completions need no tie-breaking here.
    """
    title = "per-game D6 and D12 records"
    legacy = 0
    expected: dict[str, list[GameId]] = defaultdict(list)
    for game_id in sorted(samples):
        expected[f"actor-{game_id[1]}"].append(game_id)
    procs = list_procs(root) | expected.keys()
    if num_actors is not None:
        actors = {f"actor-{i}" for i in range(num_actors)}
        extra = sorted(p for p in procs if p.startswith("actor-") and p not in actors)
        if extra:
            return CheckResult(title, False, f"outside the registered actor set: {extra}")

    for proc in sorted(procs):
        recorded = 0
        for i, counts in enumerate(_actor_games(root, proc)):
            if i >= len(expected[proc]):
                return CheckResult(title, False, f"{proc}: game flush missing from replay")
            game_id = expected[proc][i]
            index, stored = game_id[2], samples[game_id]
            problem = _check_game(counts, play, sweep=require_batches)
            if problem:
                return CheckResult(title, False, f"{proc} game {index}: {problem}")
            if counts[obs.SERIES_POSITIONS_STORED] != stored:
                return CheckResult(
                    title, False, f"{proc} game {index}: stored count differs from replay"
                )
            if plies_by_game is not None:
                plies = plies_by_game.get(game_id, [])
                if problem := _check_plies(plies, counts):
                    return CheckResult(title, False, f"{proc} game {index}: {problem}")
                legacy += stored - len(plies)
            recorded += 1
        if len(expected[proc]) != recorded:
            return CheckResult(
                title, False, f"{proc}: {recorded} flushes for {len(expected[proc])} replay games"
            )
    detail = f"{len(samples)} games checked"
    if legacy:
        detail += f", {legacy} legacy samples without ply numbers"
    return CheckResult(title, bool(samples), detail)


def check_sweep_games(
    root: Path, game: Game, play: SelfPlayConfig, num_actors: int, run_id: str
) -> CheckResult:
    """Validate a sweep candidate's replay without applying the M5 speed or batching floor."""
    try:
        evidence = _scan_shards(root / "shards", game, all_plies=False)
    except _SHARD_ERRORS as exc:
        return CheckResult("sweep replay readable", False, str(exc))
    if {key[0] for key in evidence.games} != {run_id}:
        return CheckResult("sweep replay identity", False, f"expected games from {run_id}")
    if missing := evidence.versions.difference(list_published_versions(root / "checkpoints")):
        return CheckResult(
            "sweep replay identity", False, f"unpublished versions: {sorted(missing)}"
        )
    return check_game_records(
        root,
        play,
        evidence.samples_by_game,
        num_actors=num_actors,
        require_batches=True,
        plies_by_game=evidence.plies_by_game,
    )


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
    expected_sims = full * play.sims + mid * play.pcr_mid_sims + fast * play.pcr_fast_sims
    sims = totals.get(SERIES_SIMS_RUN)
    checks.append(
        CheckResult(
            "D6 budget matches completed simulations",
            sims == expected_sims,
            f"simulations={sims} vs {expected_sims} from tier counts",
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

    checks.append(check_actor_amp(root, actors, window))
    learner_amp = obs.observed_learner_amp(root, window.window_end)
    checks.append(
        CheckResult(
            "observed learner AMP",
            learner_amp is True,
            f"autocast and GradScaler through window end={learner_amp}",
        )
    )
    if spike:
        checks.append(check_spike_stop(root, games))
    else:
        kinds = [r["kind"] for r in iter_epoch_records(root, "orchestrator")]
        checks.append(
            CheckResult(
                "production run",
                not {
                    obs.KIND_SPIKE_STOP,
                    obs.KIND_SHUTDOWN_FORCED,
                    obs.KIND_CHILD_FAILED,
                }.intersection(kinds),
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
    except _SHARD_ERRORS as exc:
        return AcceptanceReport((CheckResult("shards readable", False, str(exc)),))
    try:
        return _verify_metrics(root, run_config, evidence, checks, spike, num_actors)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        # Complete but malformed records are evidence failures. The reader
        # already ignores an unterminated last line after a crash.
        return AcceptanceReport((CheckResult("metrics readable", False, str(exc)),))


def _verify_metrics(
    root: Path,
    run_config: RunConfig,
    evidence: _ShardEvidence,
    checks: list[CheckResult],
    spike: bool,
    num_actors: int | None,
) -> AcceptanceReport:
    pcr = run_config.self_play.playout_cap_randomization
    num_games = len(evidence.games)
    checks.append(
        CheckResult(
            "shards readable",
            True,
            f"{evidence.samples} sample(s) across {num_games} game(s) accounted for",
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
        skip = math.isfinite(count) and count >= 1 and int(count) == count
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
    if pcr and (missing := evidence.versions.difference(published)):
        checks.append(
            CheckResult("game versions", False, f"unpublished versions: {sorted(missing)}")
        )
    if spike:
        try:
            run_id = fresh_run_id(root)
            ids = {game_id[0] for game_id in evidence.games}
            provenance = CheckResult(
                "fresh D12 run identity",
                ids == {run_id},
                f"run={run_id}, shard runs={sorted(ids)}",
            )
        except (OSError, KeyError, ValueError, TypeError) as exc:
            provenance = CheckResult("fresh D12 run identity", False, str(exc))
        checks.append(provenance)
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
                any(v >= 1 and (not pcr or v in published) for v in evidence.versions),
                f"model_version(s) played: {sorted(evidence.versions)}",
            )
        )
    steps = reduced.totals.get(SERIES_LEARNER_STEP, 0.0)
    if not math.isfinite(steps) or steps < 0 or steps != int(steps):
        raise ValueError(f"invalid learner_step total: {steps}")
    learner_step = int(steps)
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
        name
        for name in _REQUIRED_POSITIVE_SERIES
        if not 0 < reduced.totals.get(name, 0.0) < math.inf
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
        checks.append(
            check_game_records(
                root,
                run_config.self_play,
                evidence.samples_by_game,
                num_actors=num_actors,
                plies_by_game=evidence.plies_by_game,
            )
        )
        actors = {gid[1] for gid in evidence.games}
        if num_actors is not None:
            actors.update(str(i) for i in range(num_actors))
        checks.extend(
            _m5_checks(root, run_config, reduced.totals, num_games, evidence.samples, actors, spike)
        )
    return AcceptanceReport(checks=tuple(checks))
