"""The M3/M5 self-play run entrypoint: launch, resume, fork, verify (§12 M3, issue #63).

One config-driven CLI that launches -- or resumes, or forks -- the configured
self-play loop (actors + learner + metrics, ``core.ipc.launch_run``)
from a single recorded ``core.run_identity.LaunchConfig``, and separately
checks a completed run's durable artifacts against the milestone's GPU-
acceptance criteria (``core.acceptance``).

Usage::

    # Fresh launch. Stop actors when the learner exits after the last
    # scheduled publish. Independently capped tests wait for both caps.
    python3 scripts/run_selfplay.py configs/blokus_duo.json

    # Resume an existing run directory. Refuses (no override flag) if
    # configs/blokus_duo.json now differs from the run's stored config in
    # any material field; a non-material difference (paths, poll cadences)
    # proceeds, logged.
    python3 scripts/run_selfplay.py configs/blokus_duo.json --resume runs/blokus_duo/<run-id>

    # Fork: a brand-new run identity with recorded lineage, never mutating
    # the parent. The passed config may freely differ from the parent's,
    # including in material fields -- that is a fork's whole purpose.
    python3 scripts/run_selfplay.py configs/blokus_duo.json --fork-from runs/blokus_duo/<run-id>

    # A bounded run: stop every process once 350 games have completed
    # run-wide (all actors together), recording a ``spike_stop`` marker.
    python3 scripts/run_selfplay.py configs/blokus_duo.json --spike-games 350
    python3 scripts/run_selfplay.py --verify-spike runs/blokus_duo/<run-id>

    # After a GPU acceptance run completes:
    python3 scripts/run_selfplay.py --verify-acceptance runs/blokus_duo/<run-id>

``core/`` and ``games/`` are both imported here (the script layer, never
``core/`` itself -- ``games.registry`` resolves the config's game name to a
picklable ``core.ipc.GameFactory``); ``core/run_identity.py``'s own docstring
documents the material/non-material config classification this CLI's resume
refusal is built on.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.acceptance import verify_acceptance  # noqa: E402
from core.ipc import DEFAULT_SHUTDOWN_GRACE_SECONDS, LaunchedRun, launch_run  # noqa: E402
from core.network import NetworkConfig  # noqa: E402
from core.run_identity import (  # noqa: E402
    ENTRY_CONDITION,
    LaunchConfig,
    MaterialConfigDiffError,
    RunRecord,
    generate_run_id,
    iso_now,
    load_launch_config,
    read_stored_config,
    resolve_fork,
    resolve_resume,
    run_root,
    write_provenance,
)
from games.registry import build_game_factory  # noqa: E402

DEFAULT_WAIT_POLL_INTERVAL = 1.0


def _launch(
    launch_config: LaunchConfig,
    run_id: str,
    root: Path,
    *,
    max_games_per_actor: int | None,
    max_learner_steps: int | None,
    network_config: NetworkConfig | None,
    spike_games: int | None,
) -> LaunchedRun:
    """Start every process for one run identity (the shared tail of launch/resume/fork).

    Args:
        launch_config: The config to run with (already validated).
        run_id: The run identity every process is launched under.
        root: The concrete run directory (``core.run_identity.run_root``).
        max_games_per_actor: Test-facing cap forwarded to every actor;
            ``None`` in production.
        max_learner_steps: Test-facing cap forwarded to the learner;
            ``None`` in production.
        network_config: Network architecture override. ``None`` (the
            production default) builds the pinned D5 8x128 trunk
            (``core.network.NetworkConfig.from_game``); tests pass a tiny
            override, mirroring every other driver/IPC test in this repo.
            Not exposed as a CLI flag -- the architecture is design-doc
            pinned, not a runtime choice.
        spike_games: Run-wide completed-game target for a bounded run
            (``core.ipc.launch_run``); ``None`` for no run-wide stop.

    Returns:
        The live process handles.
    """
    root.mkdir(parents=True, exist_ok=True)
    game_factory = build_game_factory(launch_config.run)
    return launch_run(
        game_factory=game_factory,
        run_config=launch_config.run,
        self_play=launch_config.run.self_play,
        run_id=run_id,
        num_actors=launch_config.num_actors,
        shard_dir=root / "shards",
        ckpt_dir=root / "checkpoints",
        run_dir=root,
        run_seed=launch_config.run.run_seed,
        device=launch_config.device,
        network_config=network_config,
        refresh_poll_interval=launch_config.runtime.refresh_poll_interval,
        pacing_poll_interval=launch_config.runtime.pacing_poll_interval,
        ceiling_poll_interval=launch_config.runtime.ceiling_poll_interval,
        max_games_per_actor=max_games_per_actor,
        max_learner_steps=max_learner_steps,
        spike_games=spike_games,
    )


def wait_for_completion(
    launched: LaunchedRun,
    poll_interval: float = DEFAULT_WAIT_POLL_INTERVAL,
    shutdown_grace: float = DEFAULT_SHUTDOWN_GRACE_SECONDS,
) -> None:
    """Block until the run ends, or until interrupted, then shut down.

    Uncapped actors stop at the final publication. The learner exits
    after saving the last step. An early departure stops the run. Independently
    capped tests wait for both caps. A run with ``--spike-games`` stops
    at the configured game total. All modes support Ctrl-C. In each case,
    :meth:`~core.ipc.LaunchedRun.shutdown` always runs -- signaling every
    process (a no-op for one already dead), waiting until all are gone
    (killing, and recording, any that outlive the grace period) and only then
    closing the GPU-hour segment. All of it is
    :meth:`~core.ipc.LaunchedRun.wait`.

    Args:
        launched: The live run to wait on.
        poll_interval: Seconds between polls.
        shutdown_grace: Seconds a signaled process may take to finish its
            in-flight game or step before it is killed.
    """
    launched.wait(poll_interval, shutdown_grace)


def _check_stop_arguments(spike_games: int | None, shutdown_grace_seconds: float) -> None:
    """Refuse a stop argument no run could honour, before a run exists.

    Every launch mode calls this first, so a refusal leaves no run directory
    and no process behind.

    Args:
        spike_games: The run-wide completed-game target, or ``None``.
        shutdown_grace_seconds: The shutdown grace period.

    Raises:
        ValueError: If ``spike_games`` is given and not positive, or
            ``shutdown_grace_seconds`` is negative, ``nan`` or infinite.
    """
    if spike_games is not None and spike_games < 1:
        raise ValueError(f"--spike-games must be >= 1, got {spike_games}")
    if not math.isfinite(shutdown_grace_seconds) or shutdown_grace_seconds < 0:
        raise ValueError(
            f"--shutdown-grace-seconds must be finite and >= 0, got {shutdown_grace_seconds}"
        )


def cmd_launch(
    config_path: Path | str,
    *,
    max_games_per_actor: int | None = None,
    max_learner_steps: int | None = None,
    block: bool = True,
    now: float | None = None,
    network_config: NetworkConfig | None = None,
    spike_games: int | None = None,
    shutdown_grace_seconds: float = DEFAULT_SHUTDOWN_GRACE_SECONDS,
) -> LaunchedRun:
    """Launch a brand-new run from a config file.

    Generates a fresh run id, records the config verbatim plus the entry
    condition into the new run directory (:func:`~core.run_identity.write_provenance`),
    and starts every process.

    Args:
        config_path: Path to a ``core.run_identity.LaunchConfig`` JSON file.
        max_games_per_actor: Test-facing cap; ``None`` in production.
        max_learner_steps: Test-facing cap; ``None`` in production.
        block: Whether to wait for completion before returning
            (:func:`wait_for_completion`). ``False`` is test-facing: the
            caller owns shutdown.
        now: Launch timestamp override, for deterministic run ids in tests.
        network_config: See :func:`_launch`. Not exposed as a CLI flag.
        spike_games: See :func:`_launch`; ``None`` in production.
        shutdown_grace_seconds: See :func:`wait_for_completion`; used only
            when ``block`` is true.

    Returns:
        The live run.

    Raises:
        ValueError: If a stop argument is unusable
            (:func:`_check_stop_arguments`); raised before anything is
            written or started.
    """
    _check_stop_arguments(spike_games, shutdown_grace_seconds)
    launch_config = load_launch_config(config_path)
    run_id = generate_run_id(launch_config, now=now)
    root = run_root(launch_config, run_id)
    write_provenance(
        root,
        launch_config,
        RunRecord(run_id=run_id, created_at=iso_now(now), entry_condition=ENTRY_CONDITION),
    )
    launched = _launch(
        launch_config,
        run_id,
        root,
        max_games_per_actor=max_games_per_actor,
        max_learner_steps=max_learner_steps,
        network_config=network_config,
        spike_games=spike_games,
    )
    if block:
        wait_for_completion(launched, shutdown_grace=shutdown_grace_seconds)
    return launched


def cmd_resume(
    config_path: Path | str,
    run_dir: Path | str,
    *,
    max_games_per_actor: int | None = None,
    max_learner_steps: int | None = None,
    block: bool = True,
    network_config: NetworkConfig | None = None,
    spike_games: int | None = None,
    shutdown_grace_seconds: float = DEFAULT_SHUTDOWN_GRACE_SECONDS,
) -> LaunchedRun:
    """Resume an existing run directory.

    Refuses (:class:`~core.run_identity.MaterialConfigDiffError`, no override
    flag) if ``config_path`` differs from the run's stored ``config.json`` in
    any material field. A non-material difference proceeds, logged to
    stdout.

    Args:
        config_path: Path to the config to resume with.
        run_dir: The existing run directory (as returned by a prior launch's
            :func:`~core.run_identity.run_root`).
        max_games_per_actor: Test-facing cap; ``None`` in production.
        max_learner_steps: Test-facing cap; ``None`` in production.
        block: See :func:`cmd_launch`.
        network_config: See :func:`_launch`. Not exposed as a CLI flag.
        spike_games: See :func:`_launch`; ``None`` in production.
        shutdown_grace_seconds: See :func:`wait_for_completion`; used only
            when ``block`` is true.

    Returns:
        The live run.

    Raises:
        core.run_identity.MaterialConfigDiffError: On any material config
            difference.
        ValueError: If a stop argument is unusable
            (:func:`_check_stop_arguments`); raised before anything is
            read, written or started.
    """
    _check_stop_arguments(spike_games, shutdown_grace_seconds)
    new_launch_config = load_launch_config(config_path)
    resolution = resolve_resume(run_dir, new_launch_config)
    for path, (old, new) in sorted(resolution.non_material_diff.items()):
        print(f"resume: non-material field {path!r} changed {old!r} -> {new!r}; proceeding")
    launched = _launch(
        resolution.effective_config,
        resolution.run_id,
        resolution.run_root,
        max_games_per_actor=max_games_per_actor,
        max_learner_steps=max_learner_steps,
        network_config=network_config,
        spike_games=spike_games,
    )
    if block:
        wait_for_completion(launched, shutdown_grace=shutdown_grace_seconds)
    return launched


def cmd_fork(
    config_path: Path | str,
    parent_run_dir: Path | str,
    *,
    max_games_per_actor: int | None = None,
    max_learner_steps: int | None = None,
    block: bool = True,
    now: float | None = None,
    network_config: NetworkConfig | None = None,
    spike_games: int | None = None,
    shutdown_grace_seconds: float = DEFAULT_SHUTDOWN_GRACE_SECONDS,
) -> LaunchedRun:
    """Fork a brand-new run identity from an existing run directory.

    The parent run directory is never written to. The new run's
    ``run_record.json`` carries the parent's identity and config hash as
    lineage (:class:`~core.run_identity.Lineage`) -- weights are never
    imported in this milestone (documented seam, ``core.run_identity.Lineage``'s
    docstring).

    Args:
        config_path: Path to the fork's own config (may differ from the
            parent's in any field, material or not).
        parent_run_dir: The existing run directory to fork from.
        max_games_per_actor: Test-facing cap; ``None`` in production.
        max_learner_steps: Test-facing cap; ``None`` in production.
        block: See :func:`cmd_launch`.
        now: Fork timestamp override, for deterministic run ids in tests.
        network_config: See :func:`_launch`. Not exposed as a CLI flag.
        spike_games: See :func:`_launch`; ``None`` in production.
        shutdown_grace_seconds: See :func:`wait_for_completion`; used only
            when ``block`` is true.

    Returns:
        The live run.

    Raises:
        ValueError: If a stop argument is unusable
            (:func:`_check_stop_arguments`); raised before anything is
            written or started.
    """
    _check_stop_arguments(spike_games, shutdown_grace_seconds)
    new_launch_config = load_launch_config(config_path)
    resolution = resolve_fork(parent_run_dir, new_launch_config, now=now)
    write_provenance(
        resolution.run_root,
        new_launch_config,
        RunRecord(
            run_id=resolution.run_id,
            created_at=iso_now(now),
            entry_condition=ENTRY_CONDITION,
            lineage=resolution.lineage,
        ),
    )
    launched = _launch(
        new_launch_config,
        resolution.run_id,
        resolution.run_root,
        max_games_per_actor=max_games_per_actor,
        max_learner_steps=max_learner_steps,
        network_config=network_config,
        spike_games=spike_games,
    )
    if block:
        wait_for_completion(launched, shutdown_grace=shutdown_grace_seconds)
    return launched


def cmd_verify_acceptance(run_dir: Path | str, *, spike: bool = False) -> int:
    """Check a run directory against the selected GPU-acceptance criteria and print the result.

    Args:
        run_dir: The run directory to verify.

    Returns:
        ``0`` if every check passed, ``1`` otherwise.

    Raises:
        FileNotFoundError: If ``run_dir`` has no stored ``config.json``.
        ValueError: If the stored config is of a schema with no migration.
    """
    root = Path(run_dir)
    # A stored config, not a launch JSON: read through the versioned reader, so
    # a run launched under an older schema still verifies.
    launch_config = read_stored_config(root)
    game = build_game_factory(launch_config.run)()
    report = verify_acceptance(
        root, game, launch_config.run, spike=spike, num_actors=launch_config.num_actors
    )
    print(report.render())
    return 0 if report.passed else 1


def build_arg_parser() -> argparse.ArgumentParser:
    """Build this script's argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="run_selfplay.py",
        description="Launch, resume, fork, or verify self-play for M3 or M5.",
    )
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="path to a launch-config JSON file (omit when verifying a run)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", metavar="RUN_DIR", default=None, help="resume an existing run")
    mode.add_argument(
        "--fork-from", metavar="RUN_DIR", default=None, help="fork a new run from an existing one"
    )
    mode.add_argument(
        "--verify-acceptance",
        metavar="RUN_DIR",
        default=None,
        help="check a run directory as an M3 baseline or an M5 production run and exit",
    )
    mode.add_argument(
        "--verify-spike", metavar="RUN_DIR", help="verify a completed bounded M5 throughput spike"
    )
    parser.add_argument(
        "--max-games-per-actor",
        type=int,
        default=None,
        help="test-facing cap on games played per actor; unset in production",
    )
    parser.add_argument(
        "--max-learner-steps",
        type=int,
        default=None,
        help="test-facing cap on learner steps trained; unset in production",
    )
    parser.add_argument(
        "--spike-games",
        type=int,
        default=None,
        metavar="N",
        help=(
            "stop the whole run once N games have completed run-wide (all actors "
            "together); a stop condition, not a config field"
        ),
    )
    parser.add_argument(
        "--shutdown-grace-seconds",
        type=float,
        default=DEFAULT_SHUTDOWN_GRACE_SECONDS,
        metavar="SECONDS",
        help=(
            "how long a signaled process may take to finish its in-flight game or "
            "step before it is killed and the kill recorded (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--no-block",
        action="store_true",
        help="return immediately after starting processes, without waiting (test-facing)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """The CLI entrypoint.

    Args:
        argv: Argument vector, excluding the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_spike is not None or args.verify_acceptance is not None:
        if (
            args.config is not None
            or args.spike_games is not None
            or args.no_block
            or args.max_games_per_actor is not None
            or args.max_learner_steps is not None
            or args.shutdown_grace_seconds != DEFAULT_SHUTDOWN_GRACE_SECONDS
        ):
            parser.error("verification reads a run directory and accepts no launch options")
        try:
            if args.verify_spike is not None:
                return cmd_verify_acceptance(args.verify_spike, spike=True)
            return cmd_verify_acceptance(args.verify_acceptance)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"cannot read run evidence: {exc}")

    if args.config is None:
        parser.error("config is required unless verifying a run")
    # Refused here, before any mode writes a run's provenance.
    try:
        _check_stop_arguments(args.spike_games, args.shutdown_grace_seconds)
    except ValueError as exc:
        parser.error(str(exc))
    if args.spike_games is not None and args.no_block:
        parser.error("--spike-games needs a blocking run: with --no-block nothing enforces it")

    block = not args.no_block
    try:
        if args.resume is not None:
            launched = cmd_resume(
                args.config,
                args.resume,
                max_games_per_actor=args.max_games_per_actor,
                max_learner_steps=args.max_learner_steps,
                block=block,
                spike_games=args.spike_games,
                shutdown_grace_seconds=args.shutdown_grace_seconds,
            )
        elif args.fork_from is not None:
            launched = cmd_fork(
                args.config,
                args.fork_from,
                max_games_per_actor=args.max_games_per_actor,
                max_learner_steps=args.max_learner_steps,
                block=block,
                spike_games=args.spike_games,
                shutdown_grace_seconds=args.shutdown_grace_seconds,
            )
        else:
            launched = cmd_launch(
                args.config,
                max_games_per_actor=args.max_games_per_actor,
                max_learner_steps=args.max_learner_steps,
                block=block,
                spike_games=args.spike_games,
                shutdown_grace_seconds=args.shutdown_grace_seconds,
            )
    except MaterialConfigDiffError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.spike_games is not None:
        root = launched.metrics_writer.run_dir
        if not launched.spike_completed:
            print(f"Spike did not reach a clean bounded stop in {root}", file=sys.stderr)
            return 1
        print(f"Spike completed in {root}")
    elif block and args.max_games_per_actor is None and args.max_learner_steps is None:
        root = launched.metrics_writer.run_dir
        if not launched.training_completed:
            print(f"Training stopped before clean completion in {root}", file=sys.stderr)
            return 1
        print(f"Training completed in {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
