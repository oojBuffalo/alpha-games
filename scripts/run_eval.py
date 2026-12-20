"""The M4 eval harness's CLI entrypoint: launch, report, plateau, bench (§9; tasks/m4/009.3).

A thin CLI over ``core.eval_run``/``core.eval_stats`` -- the ``scripts/run_selfplay.py``
pattern, applied to the eval namespace instead of the training run: this script owns
argument parsing, resolving the watched run's game/eval profile through
``games.registry`` (the one place this module imports ``games.*`` -- ``core/`` never
does), and human-readable rendering; every actual decision (scheduling, playing,
fitting, gating, benching) lives in ``core/``.

Usage::

    # Default mode: launch (or resume) the concurrent watch/report loop. Blocks
    # until every member 1..K is complete (production: effectively forever, since
    # K grows no further once the watched run finishes; a bounded test run passes
    # --max-idle-polls or --single-pass instead). After every checkpoint the loop
    # itself completes, regenerates elo_curve.json/verdict.json from a fresh
    # snapshot and prints the refreshed eval lag -- the loop hook, zero manual
    # steps.
    python3 scripts/run_eval.py configs/m4_eval.json

    # Load one task-5 snapshot, regenerate elo_curve.json/verdict.json from it,
    # and print the eval lag alongside -- no gate and delta: null before the
    # K-set completes (task 7); a partial cell is never read.
    python3 scripts/run_eval.py configs/m4_eval.json --report

    # A read-only design doc §12 M4 profiled-plateau reading -- triggers nothing,
    # writes nothing; the tri-state outcome is rendered as one of
    # "plateau"/"no_plateau"/"insufficient_data", never coerced to a bool.
    python3 scripts/run_eval.py configs/m4_eval.json --plateau

    # Play a small, fixed pair count against the newest published member at the
    # configured production S and device, and report seconds/game, games/hour,
    # and the projected hours per (checkpoint x full required cell set) against
    # the watched run's own publish cadence -- the task 1 pin 11 feasibility
    # number, measured rather than asserted. Writes nothing to the eval store.
    python3 scripts/run_eval.py configs/m4_eval.json --bench

    # Launch and --bench record their worker, pair and thread counts.
    # For grouped inference pass --pairs-per-worker greater than one.
    # A relaunch can change execution. Liveness requires a matching A/B.
    python3 scripts/run_eval.py configs/m4_eval.json --bench --workers 4 --torch-threads 3

``core/`` never imports ``games.*`` (design doc §Repo layout); this script is the
one call site that resolves ``EvalConfig.run_dir``'s stored game name
(``core.run_identity.read_stored_config``) to a live ``Game`` instance
(``games.registry.build_game_factory``) and the game's declared
``core.eval_profile.EvalProfile`` (``games.registry.build_eval_profile``), then
hands both to ``core.eval_run``'s game-generic functions -- mirroring exactly how
``scripts/run_selfplay.py`` resolves a training run's own game factory.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.eval_profile import EvalProfile  # noqa: E402
from core.eval_protocol import BOOTSTRAP_B_PRODUCTION, PLATEAU_CONFIRMATION_COUNT  # noqa: E402
from core.eval_run import (  # noqa: E402
    BenchResult,
    EvalConfig,
    EvalExecution,
    WatchLoopResult,
    WorkerSetup,
    bench_candidate,
    build_liveness_report,
    eval_lag,
    load_eval_config,
    read_liveness_evidence,
    report_is_current,
    report_lock,
    run_watch_loop,
    validate_eval_provenance,
    watched_k_total,
)
from core.eval_stats import PlateauResult, build_verdict, detect_plateau  # noqa: E402
from core.eval_store import CorruptedCellError, ManifestError  # noqa: E402
from core.game import Game  # noqa: E402
from core.run_identity import read_stored_config  # noqa: E402
from games.registry import (  # noqa: E402
    build_eval_profile,
    build_eval_worker_setup,
    build_game_factory,
)

#: Production watch-loop poll cadence -- generous, since a completed member's
#: worth of games (24 pairs x up to 5 opponents x 3 forms, at S = 512 sims for
#: two of those forms) dwarfs it; tests pass a far smaller value.
DEFAULT_POLL_INTERVAL = 5.0

#: Default mirrored pairs sampled per required cell during ``--bench`` -- small
#: on purpose (the *production* ``pairs_per_cell`` is used only for the
#: projection, never actually played by the bench itself).
DEFAULT_BENCH_PAIRS = 1


def _resolve_watched_game(run_dir: Path | str) -> tuple[Game, EvalProfile, WorkerSetup]:
    """Resolve the watched run's live game adapter and declared eval profile.

    Args:
        run_dir: The watched run's root directory (must already carry
            ``core.run_identity``'s recorded ``config.json``).

    Returns:
        ``(game, profile, worker_setup)`` -- exactly what
        ``core.eval_run.run_watch_loop`` and ``core.eval_run.bench_candidate``
        need, ``worker_setup`` being the picklable rebuild their spawned pair
        workers run. This function, and the module-level imports above, are
        the only place this script reaches into ``games.*``.

    Raises:
        FileNotFoundError: If ``run_dir`` has no recorded ``config.json`` yet.
        ValueError: If the stored game name has no registry entry, or (for
            ``build_eval_profile``) no declared M4 eval profile.
    """
    stored = read_stored_config(run_dir)
    game = build_game_factory(stored.run)()
    profile = build_eval_profile(stored.run.game)
    return game, profile, build_eval_worker_setup(stored.run)


def _build_report(config: EvalConfig, *, bootstrap_workers: int = 1) -> dict:
    """Regenerate the §1 report artifacts from one fresh snapshot, plus the eval lag.

    Shared by :func:`cmd_report` and :func:`cmd_launch`'s own loop hook, so
    there is exactly one report-regeneration call site (``core.eval_stats.
    build_verdict`` already refreshes ``elo_curve.json`` from the identical
    snapshot object it fits -- see that function's docstring).

    Args:
        config: The harness's resolved :class:`~core.eval_run.EvalConfig`.
        bootstrap_workers: CPU processes for the independent Elo fits.

    The caller must hold :func:`~core.eval_run.report_lock` for the run, so
    the snapshot load and both artifact writes form one transaction.

    Returns:
        ``{"verdict": <verdict.json payload>, "eval_lag": int}``.
    """
    validate_eval_provenance(config.run_dir, config)
    verdict = build_verdict(
        config.run_dir,
        B=config.bootstrap_b,
        eval_seed=config.eval_seed,
        production_schedule=config.production_schedule,
        bootstrap_workers=bootstrap_workers,
    )
    lag = eval_lag(config.run_dir, watched_k_total(config.run_dir))
    return {"verdict": verdict, "eval_lag": lag}


def cmd_report(config_path: Path | str) -> dict:
    """``--report``: load one task-5 snapshot and regenerate the §1 report artifacts.

    Args:
        config_path: Path to an :class:`~core.eval_run.EvalConfig` JSON file.

    Serialized with the live watch loop's report hook (and any other
    ``--report``) through :func:`~core.eval_run.report_lock`.

    Returns:
        :func:`_build_report`'s payload.
    """
    config = load_eval_config(config_path)
    with report_lock(config.run_dir):
        return _build_report(config)


def cmd_plateau(config_path: Path | str) -> PlateauResult:
    """``--plateau``: a read-only ``detect_plateau`` reading -- triggers nothing.

    Args:
        config_path: Path to an :class:`~core.eval_run.EvalConfig` JSON file.

    Returns:
        The tri-state :class:`~core.eval_stats.PlateauResult`.
    """
    config = load_eval_config(config_path)
    validate_eval_provenance(config.run_dir, config)
    return detect_plateau(config.run_dir, B=config.bootstrap_b, eval_seed=config.eval_seed)


def cmd_liveness(config_path: Path | str, throughput_windows: Path | str | None = None) -> dict:
    """Report publish-time lag and optional matched off/on learner throughput.

    Readable while the harness is live (computed from its durable samples,
    writing nothing); recording ``throughput_windows`` evidence is a write and
    is refused while a harness holds the writer lock.
    """
    config = load_eval_config(config_path)
    validate_eval_provenance(config.run_dir, config)
    windows = None
    if throughput_windows is not None:
        windows = read_liveness_evidence(throughput_windows)
    return build_liveness_report(
        config.run_dir, throughput_windows=windows, eval_device=config.device
    )


def cmd_bench(
    config_path: Path | str,
    *,
    n_pairs: int = DEFAULT_BENCH_PAIRS,
    execution: EvalExecution | None = None,
) -> BenchResult:
    """``--bench``: measure real throughput against the newest published member.

    Args:
        config_path: Path to an :class:`~core.eval_run.EvalConfig` JSON file.
        n_pairs: Mirrored pairs sampled per required cell (small; see
            ``core.eval_run.bench_candidate``).
        execution: Workers and intra-op threads to measure under (``None``:
            one in-process worker at torch's default threads).

    Returns:
        The measured :class:`~core.eval_run.BenchResult`.
    """
    config = load_eval_config(config_path)
    game, profile, worker_setup = _resolve_watched_game(config.run_dir)
    return bench_candidate(
        config.run_dir,
        config,
        profile,
        game,
        n_pairs=n_pairs,
        execution=execution,
        worker_setup=worker_setup,
    )


def cmd_launch(
    config_path: Path | str,
    *,
    poll_interval: float = DEFAULT_POLL_INTERVAL,
    max_idle_polls: int | None = None,
    single_pass: bool = False,
    execution: EvalExecution | None = None,
) -> WatchLoopResult:
    """Default mode: launch (or resume) the concurrent watch/report loop.

    Wires ``core.eval_run.run_watch_loop``'s ``on_member_complete`` hook to
    :func:`_build_report`, so every checkpoint the loop itself finishes
    scoring is immediately followed by a fresh §1 report regeneration and a
    printed eval-lag line -- the report is never more than one poll behind
    the store, with zero manual steps (design doc §9's coupling requirement,
    subtask 9.3).

    Args:
        config_path: Path to an :class:`~core.eval_run.EvalConfig` JSON file.
        poll_interval: Seconds between polls (production default
            :data:`DEFAULT_POLL_INTERVAL`; tests pass a far smaller value).
        max_idle_polls: Test-facing stop condition; ``None`` (production)
            runs until every member ``1..K`` is complete.
        single_pass: Test-facing: run exactly one poll cycle and return,
            regardless of completeness.
        execution: Workers and intra-op threads to play under (``None``: one
            in-process worker at torch's default threads).

    Returns:
        The loop's summary (``core.eval_run.WatchLoopResult``).
    """
    config = load_eval_config(config_path)
    game, profile, worker_setup = _resolve_watched_game(config.run_dir)

    def _on_member_complete(member_version: int) -> None:
        with report_lock(config.run_dir):
            if report_is_current(
                config.run_dir,
                B=config.bootstrap_b,
                eval_seed=config.eval_seed,
                production_schedule=config.production_schedule,
            ):
                lag = eval_lag(config.run_dir, watched_k_total(config.run_dir))
                print(
                    f"[run_eval] checkpoint {member_version} complete -- eval_lag={lag} "
                    "(report already current)"
                )
                return
            # Short reports finish quickly in the parent. Bound larger fits by the launch size.
            fits = 1
            if execution is not None and config.bootstrap_b == BOOTSTRAP_B_PRODUCTION:
                fits = min(4, execution.workers)
            report = _build_report(config, bootstrap_workers=fits)
        print(
            f"[run_eval] checkpoint {member_version} complete -- eval_lag="
            f"{report['eval_lag']} authoritative={report['verdict']['authoritative']}"
        )

    return run_watch_loop(
        config.run_dir,
        config,
        profile,
        game,
        poll_interval=poll_interval,
        max_idle_polls=max_idle_polls,
        single_pass=single_pass,
        on_member_complete=_on_member_complete,
        execution=execution,
        worker_setup=worker_setup,
    )


def _render_report(payload: dict) -> str:
    """Render :func:`cmd_report`'s payload as human-readable lines."""
    verdict = payload["verdict"]
    lines = [
        f"eval_lag: {payload['eval_lag']}",
        f"checkpoints_evaluated: {verdict['checkpoints_evaluated']}/{verdict['k_target']}",
        f"authoritative: {verdict['authoritative']}",
    ]
    delta = verdict["delta"]
    if delta is None:
        lines.append(f"delta: null ({verdict['reason']})")
    else:
        lines.append(
            f"delta_hat: {delta['delta_hat']:.2f} "
            f"ci=[{delta['ci'][0]:.2f}, {delta['ci'][1]:.2f}] gate={delta['gate']}"
        )
    mk = verdict["mann_kendall"]
    lines.append(f"mann_kendall: insufficient_data={mk['insufficient_data']} p={mk['p']}")
    return "\n".join(lines)


def _render_plateau(result: PlateauResult) -> str:
    """Render a :class:`~core.eval_stats.PlateauResult` as human-readable lines.

    ``outcome`` is always printed verbatim as one of ``"plateau"``,
    ``"no_plateau"``, or ``"insufficient_data"`` -- never coerced to a
    ``True``/``False``/count-like rendering (the tri-state contract).
    """
    lines = [
        f"outcome: {result.outcome}",
        f"window_m: {result.window_m}",
        f"confirmation_count: {result.confirmation_count}/{PLATEAU_CONFIRMATION_COUNT}",
    ]
    for label, window in (("current", result.current), ("previous", result.previous)):
        if window is not None:
            lines.append(
                f"{label} window (ending at member {window.newest_version}, "
                f"versions {list(window.versions)}): "
                f"mk_non_significant={window.mk_non_significant} "
                f"ci_narrow={window.ci_narrow} "
                f"ci_equivalent={window.ci_equivalent} "
                f"gpu_hours_span={window.gpu_hours_span} "
                f"gpu_span_sufficient={window.gpu_span_sufficient} "
                f"satisfied={window.satisfied}"
            )
    if result.reason is not None:
        lines.append(f"reason: {result.reason}")
    return "\n".join(lines)


def _render_bench(result: BenchResult) -> str:
    """Render a :class:`~core.eval_run.BenchResult` as human-readable lines."""
    return "\n".join(
        [
            f"candidate_version: {result.candidate_version}",
            f"device: {result.device}  eval_sims: {result.eval_sims}",
            f"workers: {result.workers}  torch_threads: {result.torch_threads}",
            f"pairs_per_worker: {result.pairs_per_worker}",
            f"cells_benched: {result.cells_benched}  "
            f"games_played: {result.games_played} "
            f"({result.bench_pairs_per_cell} pair(s)/cell sampled)",
            f"pair_records_sha256: {result.pair_records_sha256}",
            f"seconds_per_game: {result.seconds_per_game:.3f}",
            f"games_per_hour: {result.games_per_hour:.1f}",
            f"projected per checkpoint (production {result.pairs_per_cell} pairs/cell): "
            f"{result.games_per_checkpoint} games, "
            f"{result.projected_hours_per_checkpoint:.2f}h",
            f"publish_cadence_hours: {result.publish_cadence_hours}",
            f"feasible: {result.feasible}",
            "schedule_estimate: sampled rate before startup and reports",
            f"schedule_games: {result.schedule_games}",
            f"peak_checkpoint_version: {result.peak_checkpoint_version}",
            f"peak_games_per_checkpoint: {result.peak_games_per_checkpoint}",
            f"projected_peak_hours: {result.projected_peak_hours}",
            f"peak_margin_seconds: {result.peak_margin_seconds}",
        ]
    )


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return parsed


def build_arg_parser() -> argparse.ArgumentParser:
    """Build this script's argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="run_eval.py",
        description=(
            "Launch (or resume) the M4 concurrent eval harness, or read its "
            "report/plateau/bench modes."
        ),
    )
    parser.add_argument(
        "config", help="path to an EvalConfig JSON file (e.g. configs/m4_eval.json)"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--report",
        action="store_true",
        help=(
            "regenerate elo_curve.json/verdict.json from the latest snapshot, print "
            "the eval lag alongside, and exit"
        ),
    )
    mode.add_argument(
        "--plateau",
        action="store_true",
        help="print a read-only detect_plateau reading and exit (triggers nothing)",
    )
    mode.add_argument(
        "--bench",
        action="store_true",
        help=(
            "play a small fixed pair count at the configured production S and report "
            "sampled throughput, feasibility and the largest scheduled game count, then exit"
        ),
    )
    mode.add_argument(
        "--liveness",
        action="store_true",
        help="refresh liveness.json and print lag/throughput bounds",
    )
    parser.add_argument(
        "--throughput-windows",
        help="JSON matched harness_off/harness_on learner-update windows (requires --liveness)",
    )
    parser.add_argument(
        "--bench-pairs",
        type=_positive_int,
        default=DEFAULT_BENCH_PAIRS,
        help=(
            "mirrored pairs sampled per required cell during --bench "
            f"(default: {DEFAULT_BENCH_PAIRS})"
        ),
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=1,
        help="pair worker processes for launch/--bench (default: 1)",
    )
    parser.add_argument(
        "--pairs-per-worker",
        type=_positive_int,
        default=1,
        help="independent pairs per worker with shared inference above one (launch/--bench)",
    )
    parser.add_argument(
        "--torch-threads",
        type=_positive_int,
        default=None,
        help="torch intra-op threads per playing process for launch/--bench (default: torch's)",
    )
    parser.add_argument(
        "--poll-interval",
        type=_nonnegative_float,
        default=DEFAULT_POLL_INTERVAL,
        help="seconds between watch-loop polls (default launch mode only)",
    )
    parser.add_argument(
        "--max-idle-polls",
        type=_positive_int,
        default=None,
        help=(
            "test-facing: stop the watch loop after this many idle polls in a row; "
            "unset in production"
        ),
    )
    parser.add_argument(
        "--single-pass",
        action="store_true",
        help="test-facing: run exactly one watch-loop poll cycle and return",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """The CLI entrypoint.

    Args:
        argv: Argument vector, excluding the program name. Defaults to
            ``sys.argv[1:]``.

    Returns:
        The process exit code (``0`` on success).
    """
    parser = build_arg_parser()
    values = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(values)
    flags = {value.split("=", 1)[0] for value in values if value.startswith("--")}
    if args.report or args.plateau or args.bench or args.liveness:
        invalid = flags & {"--poll-interval", "--max-idle-polls", "--single-pass"}
        if invalid:
            parser.error(f"watch flags do not apply to this mode: {', '.join(sorted(invalid))}")
    if not args.bench and "--bench-pairs" in flags:
        parser.error("--bench-pairs requires --bench")
    if args.report or args.plateau or args.liveness:
        invalid = flags & {"--workers", "--torch-threads", "--pairs-per-worker"}
        if invalid:
            parser.error(
                f"execution flags apply to launch/--bench only: {', '.join(sorted(invalid))}"
            )
    execution = EvalExecution(
        workers=args.workers,
        torch_threads=args.torch_threads,
        pairs_per_worker=args.pairs_per_worker,
    )

    if args.throughput_windows and not args.liveness:
        parser.error("--throughput-windows requires --liveness")

    try:
        if args.liveness:
            print(json.dumps(cmd_liveness(args.config, args.throughput_windows), indent=2))
        elif args.report:
            print(_render_report(cmd_report(args.config)))
        elif args.plateau:
            print(_render_plateau(cmd_plateau(args.config)))
        elif args.bench:
            print(
                _render_bench(cmd_bench(args.config, n_pairs=args.bench_pairs, execution=execution))
            )
        else:
            result = cmd_launch(
                args.config,
                poll_interval=args.poll_interval,
                max_idle_polls=args.max_idle_polls,
                single_pass=args.single_pass,
                execution=execution,
            )
            print(
                f"[run_eval] stopped: {result.stopped_reason} (polls={result.polls}, "
                f"pairs_played={result.pairs_played}, "
                f"completed_members={list(result.completed_members)})"
            )
    except (ValueError, FileNotFoundError, CorruptedCellError, ManifestError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
