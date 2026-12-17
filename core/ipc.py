"""Actor–learner filesystem IPC on one GPU (design doc §12 M3, issue #61).

Wires ``core.actor.ActorDriver`` and ``core.learner.LearnerDriver`` -- both
already built, both already sparse/idempotent/atomic on their own artifacts --
into separate OS processes that coordinate **only** through the filesystem
artifacts those two modules already define:

* **Weight publication (learner → actors).** :func:`build_actor_refresh`
  reads ``core.checkpoint``'s atomically-updated ``latest`` pointer and loads
  the published checkpoint it names (``core.checkpoint.load_checkpoint``,
  full fingerprint validation included), caching the built evaluator by
  version so an unchanged ``latest`` never re-hits the disk or rebuilds a
  net. This *is* ``ActorDriver``'s ``refresh`` seam -- issue #59 built the
  hook, this issue is the real implementation behind it.
* **Sample flow (actors → learner).** Unchanged from issue #59/#60:
  ``ShardWriter`` publishes temp-then-renamed shards; ``ReplayWindow``
  rescans and picks them up. This module adds no new step to that path --
  the same ``shard_dir`` is simply the directory both processes' drivers are
  pointed at.
* **Pacing (learner → actors).** :func:`build_actor_pacing` reads the
  learner's ``pacing.json`` (``core.learner.read_pacing_file``) and is the
  real implementation behind ``ActorDriver``'s ``pacing`` seam; a missing
  file (fresh start, or still in warm-up) reads as "go", never "hold" --
  exactly ``read_pacing_file``'s documented contract.

**No locks, no queues, no pipes carry data.** Atomic replace
(temp-name-then-``os.replace``, already how every artifact above is written)
is the only cross-process synchronization primitive on either path;
collision-freedom, idempotent rescans, and durable ordering come from the
shard-naming/state-file protocol and the replay manifest (``core.replay_shard``/
``core.replay_window``), never from anything this module adds. The only
thing this module's processes exchange directly with each other is a Unix
signal (below) -- a stop notification, never a payload.

**Process model.** :func:`run_actor_process` / :func:`run_learner_process`
are the picklable, module-level ``multiprocessing.Process`` targets;
:func:`launch_run` starts ``N`` actors + one learner under
``multiprocessing.get_context("spawn")`` **explicitly** -- CUDA forbids
``fork`` (a forked child inherits a CUDA context it cannot safely reuse), so
this module never relies on the platform default (``fork`` on Linux). Every
entrypoint takes a ``game_factory: Callable[[], Game]`` rather than a
``Game`` instance or a game name: this keeps ``core/`` importing nothing from
``games/`` (the repo-wide rule), and defers construction to *inside* each
spawned process rather than pickling a possibly-heavy adapter (Blokus's
precomputed bitboard tables) across the process boundary. ``device`` is
always an explicit argument -- CPU in CI, a caller-chosen CUDA device in
production; nothing here inspects ``torch.cuda.is_available()`` to decide.

**Clean shutdown.** :class:`ShutdownFlag` installs a ``SIGTERM``/``SIGINT``
handler that only ever sets an in-process flag -- it is the producer behind
both drivers' existing ``should_stop`` seam, never a new shutdown mechanism.
All actual shutdown *behavior* already lives in the drivers: ``ActorDriver.run``
checks ``should_stop`` between games (never mid-search), so a signaled actor
finishes its in-flight game and flushes its shard before exiting;
``LearnerDriver.run`` checks between steps, so a signaled learner finishes
its in-flight step (train, advance, publish-if-due, write the rolling resume
snapshot) before exiting -- and **never** performs a publish as a
shutdown-specific action, because the only shutdown-specific write this
module ever makes is setting a boolean. A shutdown landing strictly between
two publish-interval boundaries therefore writes ``resume.pt`` and nothing
under ``ckpt-*.pt``. This issue additionally closes three gaps real
concurrent-process wiring exposed in the M3 drivers (all minimal,
backward-compatible, default-``None``-preserving extensions):

1. A pacing hold has no other exit condition, so
   ``ActorDriver._await_pacing`` now polls ``should_stop`` from inside the
   hold too, not only between games.
2. The D5 replay ceiling's wait has the same gap, so
   ``LearnerDriver._enforce_ceiling`` now does the same.
3. A learner started concurrently with (or before) its actors has no other
   guarantee any shard exists yet -- ``core.replay_window.ReplayWindow.sample_batch``
   raises against a genuinely empty window -- so ``LearnerDriver.run`` now
   blocks (``_await_first_data``, also ``should_stop``-aware) until the
   window holds at least one position before training its first step,
   rather than assuming a caller always seeds the window first.

``LaunchedRun.shutdown`` sends ``SIGTERM`` (``Process.terminate()``) to every
live process and waits for all of them, under one grace period sized for a
whole in-flight game (:data:`DEFAULT_SHUTDOWN_GRACE_SECONDS`), so every
process normally runs its own clean path. A child still alive when the grace
period ends is killed (``SIGKILL``) and a ``shutdown_forced`` record names
it. A child that crashed independently gets a ``child_failed`` record even
if the other actors reached the spike target. The final ``segment_end``
is written only once no child is alive.

**GPU memory envelope (documented, not engineered around -- issue #61's own
constraint).** The D5 trunk is 8 residual blocks × 128 channels; the
learner's training batch (256, AMP) peak-allocates 0.52 of 16.0 GiB (~3%) of
the RTX 4060 Ti's device memory (``docs/bench/m2-train-step.md``). Each
actor process built here runs only leaf inference -- batch-1 through
``core.network.make_network_evaluator``, or one forward per within-search
leaf batch of at most ``self_play.leaf_batch_size`` positions through
``core.network.make_batched_network_evaluator`` (§12 M5; batching never
crosses a game or an actor) -- a smaller resident footprint than the
learner's own training step at any leaf batch below the learner's 256, and
the learner's headroom above already leaves ample room for several such
actors to share the device concurrently.
No memory scheduler, cgroup, or MPS configuration is built here; §3's
"single consumer GPU" framing is satisfied by this arithmetic, not by code.
"""

from __future__ import annotations

import math
import multiprocessing
import signal
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any

from core.actor import ActorDriver, PacingFn, RefreshFn, RefreshResult, StopFn, WaitFn
from core.amp import AmpMode, amp_evaluator
from core.checkpoint import (
    list_published_versions,
    load_checkpoint,
    published_checkpoint_path,
    read_latest_pointer,
)
from core.game import Game
from core.learner import PACING_HOLD, LearnerDriver, pacing_file_path, read_pacing_file
from core.metrics import EpochMetricsWriter
from core.network import (
    Network,
    NetworkConfig,
    make_batched_network_evaluator,
    make_network_evaluator,
)
from core.observability import (
    KIND_CHILD_FAILED,
    KIND_SHUTDOWN_FORCED,
    SERIES_ACTOR_AMP_ACTIVE,
    SERIES_GAMES_COMPLETED,
    InferenceBatchCounter,
    PositionCounter,
    child_failed_record,
    count_positions,
    gauge_record,
    reduce_run,
    segment_end_record,
    segment_start_record,
    shutdown_forced_record,
    spike_stop_record,
)
from core.runconfig import RunConfig, SelfPlayConfig

# A zero-argument, picklable callable that builds a fresh adapter instance.
# Module-level functions, classes (``TicTacToe`` itself, called with no args),
# and ``functools.partial`` wrappers around either all satisfy this and are
# picklable under the ``spawn`` context; a lambda or closure is not (see the
# module docstring's process-model section).
GameFactory = Callable[[], Game]

# The signals a process-local ShutdownFlag catches by default: SIGTERM is
# what LaunchedRun.shutdown sends; SIGINT covers Ctrl-C on a single process
# run directly (e.g. under a future #63 CLI, or by hand in development).
_DEFAULT_SHUTDOWN_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGINT)

# How long LaunchedRun.shutdown waits, after signaling, before it kills a
# child. An actor polls for stop only between games, so the wait has to cover
# a whole in-flight game: ten minutes is several times the slowest full-game
# time on record (128.8 s for an evaluation game at 512 sims on CPU,
# docs/bench/m4-exit-bench.md).
DEFAULT_SHUTDOWN_GRACE_SECONDS = 600.0


def _check_grace_period(seconds: float) -> None:
    """Refuse a shutdown grace period that is not a finite, non-negative number.

    ``nan`` would compare as already expired and kill every child at once;
    ``inf`` cannot be handed to ``Process.join``.

    Args:
        seconds: The grace period.

    Raises:
        ValueError: If ``seconds`` is negative, ``nan`` or infinite.
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"shutdown grace period must be finite and >= 0, got {seconds}")


def _leaf_count(game: Game, states: Sequence[Any]) -> int:
    """Return how many positions one batched-evaluator call evaluates.

    The ``batch_size`` reader ``core.observability.count_positions`` needs for
    the ``BatchEvaluator`` call shape: positions evaluated are *leaves*, not
    forward passes (the §1 x-axis).

    Args:
        game: The adapter (unused; part of the call shape).
        states: The batch's leaf states.

    Returns:
        ``len(states)``.
    """
    del game
    return len(states)


def _default_wait(poll_interval: float) -> None:
    """The production poll backoff -- a real sleep; every test injects its own.

    Args:
        poll_interval: Seconds to sleep.
    """
    time.sleep(poll_interval)


# --- signal-based clean shutdown --------------------------------------------


class ShutdownFlag:
    """A signal-settable flag realizing both drivers' ``should_stop`` seam.

    The installed handler only ever *sets* an in-process boolean -- no
    cleanup, no driver calls, nothing that could itself fail or re-enter a
    search/training step -- so it is safe to fire at any point in a process's
    lifetime. Every actual shutdown behavior (finishing in-flight work,
    flushing a shard, writing the resume snapshot, never publishing) lives in
    ``core.actor.ActorDriver`` / ``core.learner.LearnerDriver`` themselves;
    this class is only the seam's producer.

    Never pickle an instance across a process boundary -- construct and
    :meth:`install` one *inside* the target process's own entrypoint
    (:func:`run_actor_process` / :func:`run_learner_process`), never in the
    launching process, so the handler is installed in whichever process will
    actually receive the signal.
    """

    def __init__(self) -> None:
        self._flag = False

    def __call__(self) -> bool:
        """Return whether a handled signal has fired -- the ``StopFn`` seam."""
        return self._flag

    def _handle(self, signum: int, frame: Any) -> None:
        """The installed handler: set the flag and do nothing else.

        Args:
            signum: The signal number received (unused; every installed
                signal has the same effect).
            frame: The interrupted stack frame (unused; required by
                ``signal.signal``'s handler contract).
        """
        del signum, frame
        self._flag = True

    def install(self, signals: Sequence[int] = _DEFAULT_SHUTDOWN_SIGNALS) -> ShutdownFlag:
        """Install this flag's handler for ``signals`` in the current process.

        Args:
            signals: Signals to catch. Defaults to ``SIGTERM`` and ``SIGINT``
                (module docstring).

        Returns:
            ``self`` -- so construction and installation chain at process
            start: ``stop = ShutdownFlag().install()``.
        """
        for sig in signals:
            signal.signal(sig, self._handle)
        return self


# --- actor-side wiring: refresh (checkpoint IO) and pacing (pacing-file IO) --


def build_actor_refresh(
    *,
    game: Game,
    ckpt_dir: Path | str,
    device: str = "cpu",
    network_config: NetworkConfig | None = None,
    poll_interval: float = 1.0,
    wait: WaitFn | None = None,
    position_counter: PositionCounter | None = None,
    batch_counter: InferenceBatchCounter | None = None,
    metrics_writer: EpochMetricsWriter | None = None,
    should_stop: StopFn | None = None,
    final_version: int | None = None,
) -> RefreshFn:
    """Build the real ``refresh`` seam: the learner's ``latest`` pointer, live.

    A pure closure over ``ckpt_dir`` -- no process, no signal, no driver
    dependency -- so it is directly unit-testable and reusable by anything
    that wants ``ActorDriver``'s ``RefreshFn`` shape (``core.actor``) without
    the process layer this module also builds.

    Each call rereads :func:`core.checkpoint.read_latest_pointer`. While no
    checkpoint has been published yet, it blocks on ``wait`` and rereads --
    the learner's mandatory version-0 publish at construction
    (``core.learner.LearnerDriver.__init__``) means this is normally a single
    short wait at the very start of a run, not a steady-state condition. Once
    a version is named, its checkpoint is loaded and fingerprint-validated
    via :func:`core.checkpoint.load_checkpoint` -- a mismatch raises
    ``core.artifact_fingerprint.FingerprintMismatchError`` straight through,
    uncaught, exactly the "loud failure" the checkpoint module already
    promises. Two evaluators are built over the one loaded ``Network`` -- the
    scalar ``core.mcts.Evaluator`` and the batched ``core.mcts.BatchEvaluator``
    -- and cached by version, so repeated calls naming the same ``latest``
    (the common case -- most games are played between publishes, not across
    one) neither touch the disk again nor rebuild a ``Network``. Which of the
    two a game searches with is the caller's decision
    (``core.actor.ActorDriver``: the batched one iff
    ``self_play.leaf_batch_size > 1``).

    **Actor-side AMP.** Both evaluators run under the run's inference
    autocast policy (``core.amp.AmpMode.resolve(device)``: live on CUDA, an
    exact no-op elsewhere -- the train step's own rule, derived from the
    device, never a config field). ``core.amp.amp_evaluator`` is the outermost
    wrapper, so the counter and the forward both run inside the context.

    Args:
        game: The adapter every loaded checkpoint's fingerprint is validated
            against, and every built evaluator is wired for.
        ckpt_dir: The checkpoint directory (``core.checkpoint``) the learner
            publishes into -- shared with it, read-only from here.
        device: Torch device for inference (``"cpu"`` in CI; module
            docstring's GPU-envelope note).
        network_config: The network architecture to build. **Must match
            whatever the learner this run's checkpoints came from was
            constructed with** (``core.network.NetworkConfig.from_game(game)``
            by default on both sides) -- a caller that overrides one without
            the other gets a ``state_dict`` shape mismatch from
            ``load_state_dict``, not a silent misload.
        poll_interval: Seconds between retries while no checkpoint has been
            published yet. Ignored if ``wait`` is given.
        wait: The backoff strategy invoked while blocked on a first
            checkpoint. Defaults to a real sleep of ``poll_interval``; tests
            inject their own no-sleep fake.
        position_counter: Optional (issue #62). When given, every built
            evaluator is wrapped with ``core.observability.count_positions``
            before caching, so every call this actor makes adds the positions
            it evaluated to the counter: ``1`` through the scalar evaluator,
            the number of leaves in the batch -- not ``1`` per forward pass --
            through the batched one. ``None`` (the default) counts nothing.
            Wrapped once per newly-built version, never re-wrapped on a
            cache hit.
        batch_counter: Optional. When given, the same calls are recorded as
            inference batches (``core.observability.InferenceBatchCounter``):
            every scalar call is a batch of one, every batched call a batch
            of its leaf count. ``None`` (the default) records nothing.
        metrics_writer: Optional. When given, the *observed* autocast state
            -- read from inside the context at this closure's first leaf
            evaluation, not inferred from ``device`` -- is appended to it as
            one ``core.observability.SERIES_ACTOR_AMP_ACTIVE`` gauge record:
            once per closure (so once per actor epoch), however many
            checkpoint versions are loaded afterwards.
        should_stop: Shut down even while waiting for the first checkpoint.
        final_version: In uncapped training, stop at K before loading
            weights for a game the learner could never sample.

    Returns:
        A zero-argument ``RefreshFn`` returning ``(evaluator, model_version,
        evaluate_batch)`` or None to stop between games.
    """
    directory = Path(ckpt_dir)
    net_config = network_config if network_config is not None else NetworkConfig.from_game(game)
    wait_fn = wait if wait is not None else lambda: _default_wait(poll_interval)
    cache: dict[str, Any] = {"version": None, "evaluator": None, "evaluate_batch": None}
    amp = AmpMode.resolve(device)
    amp_recorded = False

    def record_amp(live: bool) -> None:
        """Persist the observed autocast state, the first time only.

        Args:
            live: Whether autocast was live inside the evaluation context.
        """
        nonlocal amp_recorded
        if metrics_writer is not None and not amp_recorded:
            metrics_writer.append(gauge_record(SERIES_ACTOR_AMP_ACTIVE, float(live)))
        amp_recorded = True

    def refresh() -> RefreshResult | None:
        while True:
            if should_stop is not None and should_stop():
                return None
            version = read_latest_pointer(directory)
            if version is not None:
                break
            wait_fn()
        if final_version is not None and version >= final_version:
            return None
        if version != cache["version"]:
            bundle = load_checkpoint(published_checkpoint_path(directory, version), game)
            net = Network(net_config).to(device)
            net.load_state_dict(bundle.model_state_dict)
            evaluator = make_network_evaluator(net, game, device=device)
            evaluate_batch = make_batched_network_evaluator(net, game, device=device)
            for counter in (position_counter, batch_counter):
                if counter is not None:
                    evaluator = count_positions(evaluator, counter)
                    evaluate_batch = count_positions(
                        evaluate_batch, counter, batch_size=_leaf_count
                    )
            cache["evaluator"] = amp_evaluator(evaluator, amp, observe=record_amp)
            cache["evaluate_batch"] = amp_evaluator(evaluate_batch, amp, observe=record_amp)
            cache["version"] = version
        return cache["evaluator"], cache["version"], cache["evaluate_batch"]

    return refresh


def build_actor_pacing(run_dir: Path | str) -> PacingFn:
    """Build the real ``pacing`` seam: the learner's pacing file, live.

    A pure closure over ``run_dir`` -- same reusability argument as
    :func:`build_actor_refresh`. Mirrors
    ``core.learner.read_pacing_file``'s documented contract exactly: a
    missing file (fresh start, or the learner still in warm-up) reads as
    "go", never "hold" -- an actor must never be paused by a learner that
    has not yet made a floor decision.

    Args:
        run_dir: The run's root directory (``core.learner.pacing_file_path``).

    Returns:
        A zero-argument ``PacingFn``: ``True`` iff the learner's most recent
        decision is :data:`core.learner.PACING_HOLD`.
    """
    path = pacing_file_path(run_dir)

    def pacing() -> bool:
        payload = read_pacing_file(path)
        if payload is None:
            return False
        return payload["state"] == PACING_HOLD

    return pacing


# --- process entrypoints (module-level: picklable multiprocessing targets) --


def run_actor_process(
    *,
    game_factory: GameFactory,
    self_play: SelfPlayConfig,
    run_id: str,
    actor_id: int,
    shard_dir: Path | str,
    ckpt_dir: Path | str,
    run_dir: Path | str,
    run_seed: int,
    device: str = "cpu",
    network_config: NetworkConfig | None = None,
    refresh_poll_interval: float = 1.0,
    pacing_poll_interval: float = 1.0,
    max_games: int | None = None,
    final_version: int | None = None,
) -> None:
    """One actor's entire process body -- a ``multiprocessing.Process`` target.

    Builds the adapter, installs the signal-based :class:`ShutdownFlag`, wires
    :func:`build_actor_refresh` / :func:`build_actor_pacing` over the shared
    ``ckpt_dir`` / ``run_dir``, constructs ``core.actor.ActorDriver``, and
    runs it until the final publication or shutdown signal, or to
    ``max_games`` (test-facing). Every argument is picklable so this function
    is a valid ``spawn``-context ``Process`` target (module docstring).

    Every real actor process is observed unconditionally (issue #62: "captured
    live from step zero of every run") -- unlike ``core.actor.ActorDriver``'s
    own ``metrics_writer``/``position_counter`` constructor parameters, which
    stay optional/``None``-default so a driver built directly (most of
    ``tests/test_actor.py``) is unaffected. This process entrypoint opens this
    actor's ``run_dir/metrics/actor-<actor_id>-<epoch>.jsonl`` writer, a fresh
    :class:`~core.observability.PositionCounter` and
    :class:`~core.observability.InferenceBatchCounter`, and wires all three
    into :func:`build_actor_refresh` so every leaf-inference call this actor
    makes is counted, its batch size recorded, and the autocast state its
    forwards ran under persisted.

    Args:
        game_factory: Builds this process's adapter instance.
        self_play: The self-play scalars, in one of the two D6 shapes an
            actor runs (``core.actor.validate_actor_self_play_config``).
        run_id: This run's identity (constant across every actor/the learner).
        actor_id: This actor's durable identity within the run.
        shard_dir: Directory this actor's shards and writer-state file
            publish into; also the directory the learner's replay window
            scans.
        ckpt_dir: The learner's checkpoint directory (read-only from here).
        run_dir: The run's root directory (the pacing file lives here).
        run_seed: The run's recorded root seed.
        device: Torch device for leaf inference; also decides inference
            autocast (:func:`build_actor_refresh`).
        network_config: Network architecture for loaded checkpoints -- must
            match the learner's (see :func:`build_actor_refresh`).
        refresh_poll_interval: Seconds between retries while no checkpoint
            has been published yet.
        pacing_poll_interval: Seconds between pacing-hold retries.
        max_games: Optional test cap on games played.
        final_version: Stop before playing a game with this version.
            Only set for uncapped training.
    """
    game = game_factory()
    stop = ShutdownFlag().install()
    metrics_writer = EpochMetricsWriter(run_dir, f"actor-{actor_id}")
    position_counter = PositionCounter()
    batch_counter = InferenceBatchCounter()
    refresh = build_actor_refresh(
        game=game,
        ckpt_dir=ckpt_dir,
        device=device,
        network_config=network_config,
        poll_interval=refresh_poll_interval,
        position_counter=position_counter,
        batch_counter=batch_counter,
        metrics_writer=metrics_writer,
        should_stop=stop,
        final_version=final_version,
    )
    pacing = build_actor_pacing(run_dir)
    driver = ActorDriver(
        game=game,
        self_play=self_play,
        run_id=run_id,
        actor_id=actor_id,
        out_dir=shard_dir,
        run_seed=run_seed,
        refresh=refresh,
        pacing=pacing,
        wait=lambda: _default_wait(pacing_poll_interval),
        max_games=max_games,
        should_stop=stop,
        metrics_writer=metrics_writer,
        position_counter=position_counter,
        batch_counter=batch_counter,
    )
    driver.run()


def run_learner_process(
    *,
    game_factory: GameFactory,
    run_config: RunConfig,
    shard_dir: Path | str,
    ckpt_dir: Path | str,
    run_dir: Path | str,
    network_config: NetworkConfig | None = None,
    device: str = "cpu",
    ceiling_poll_interval: float = 1.0,
    max_steps: int | None = None,
) -> None:
    """The learner's entire process body -- a ``multiprocessing.Process`` target.

    Builds the adapter, installs the signal-based :class:`ShutdownFlag`,
    constructs ``core.learner.LearnerDriver`` over the shared ``shard_dir`` /
    ``ckpt_dir`` / ``run_dir``, and runs it to its pinned stop condition
    (``checkpoint_count * publish_interval``) or ``max_steps``
    (test-facing). Every argument is picklable (module docstring).

    Args:
        game_factory: Builds this process's adapter instance.
        run_config: The run's full protocol (``core.runconfig.RunConfig`` or
            an equivalent picklable duck-typed stand-in exposing ``training``/
            ``run_seed``/``to_dict()`` -- see ``core.learner.LearnerDriver``).
        shard_dir: Directory the replay window scans -- shared with every
            actor's ``ShardWriter``.
        ckpt_dir: Directory published/resume checkpoints are written to.
        run_dir: The run's root directory (pacing file, epoch metrics).
        network_config: Network architecture to build -- must match every
            actor's (see :func:`build_actor_refresh`).
        device: Torch device for training.
        ceiling_poll_interval: Seconds between D5 replay-ceiling retries.
        max_steps: Optional cap on steps trained -- the test-facing stop
            condition; a production learner leaves this unset and relies on
            the pinned stop condition plus the installed :class:`ShutdownFlag`.
    """
    game = game_factory()
    stop = ShutdownFlag().install()
    driver = LearnerDriver(
        game=game,
        run_config=run_config,
        shard_dir=shard_dir,
        ckpt_dir=ckpt_dir,
        run_dir=run_dir,
        network_config=network_config,
        device=device,
        wait=lambda: _default_wait(ceiling_poll_interval),
        should_stop=stop,
        max_steps=max_steps,
    )
    driver.run()


# --- the launcher: spawn-context process management ------------------------


def new_spawn_context() -> BaseContext:
    """Return the ``"spawn"`` multiprocessing context, explicitly.

    CUDA forbids ``fork``: a forked child inherits a CUDA context it cannot
    safely reuse (undefined behavior, not merely inefficiency), so every
    process this module starts is spawned explicitly rather than trusting
    the platform default (``fork`` on Linux).

    Returns:
        The ``"spawn"`` context.
    """
    return multiprocessing.get_context("spawn")


def start_actor_process(ctx: BaseContext, **kwargs: Any) -> multiprocessing.process.BaseProcess:
    """Start one actor process under ``ctx`` and return its live handle.

    A thin, reusable building block under :func:`launch_run` -- also the
    right call for restarting a single killed actor under the same
    ``(run_id, actor_id, shard_dir)`` identity, without relaunching the rest
    of the run.

    Args:
        ctx: A multiprocessing context (:func:`new_spawn_context`).
        **kwargs: Forwarded to :func:`run_actor_process`.

    Returns:
        The started process handle.
    """
    process = ctx.Process(
        target=run_actor_process, kwargs=kwargs, name=f"actor-{kwargs.get('actor_id')}"
    )
    process.start()
    return process


def start_learner_process(ctx: BaseContext, **kwargs: Any) -> multiprocessing.process.BaseProcess:
    """Start the learner process under ``ctx`` and return its live handle.

    Args:
        ctx: A multiprocessing context (:func:`new_spawn_context`).
        **kwargs: Forwarded to :func:`run_learner_process`.

    Returns:
        The started process handle.
    """
    process = ctx.Process(target=run_learner_process, kwargs=kwargs, name="learner")
    process.start()
    return process


@dataclass
class LaunchedRun:
    """Live process handles for one launched actor–learner run (:func:`launch_run`).

    Attributes:
        ctx: The spawn context every process was started under -- reused to
            start a replacement process for a restarted actor under the same
            identity (``start_actor_process(launched.ctx, ...)``).
        learner: The learner process handle.
        actors: Live actor process handles, keyed by ``actor_id``. A caller
            restarting a killed actor re-keys this dict with the new handle:
            ``launched.actors[actor_id] = start_actor_process(launched.ctx, **kwargs)``.
        metrics_writer: This run's ``orchestrator`` epoch-metrics writer
            (issue #62) -- the single, coordinator-owned source of GPU-hour
            segment records. :func:`launch_run` already appended this run's
            ``segment_start`` record before returning; :meth:`shutdown`
            appends the matching ``segment_end``.
        spike_games: The run-wide completed-game target :meth:`wait` stops
            the run at, or ``None`` for no game target.
        training_target: Checkpoint directory and final member K for an
            uncapped training run. Actors stop before starting a game at K.
    """

    ctx: BaseContext
    learner: multiprocessing.process.BaseProcess
    actors: dict[int, multiprocessing.process.BaseProcess]
    metrics_writer: EpochMetricsWriter
    spike_games: int | None = None
    training_target: tuple[Path, int] | None = None
    _ended: bool = field(default=False, init=False, repr=False)
    _spike_stop: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _spike_stop_written: bool = field(default=False, init=False, repr=False)
    _final_records: list[dict[str, Any]] | None = field(default=None, init=False, repr=False)
    _final_written: int = field(default=0, init=False, repr=False)
    _attempt: dict[str, Any] | None = field(default=None, init=False, repr=False)

    def all_processes(self) -> tuple[multiprocessing.process.BaseProcess, ...]:
        """Return every process handle this run currently tracks."""
        return (self.learner, *self.actors.values())

    @property
    def spike_completed(self) -> bool:
        """Whether this launch met its target and every child exited cleanly."""
        return self._spike_stop_written and self._clean_shutdown

    @property
    def _clean_shutdown(self) -> bool:
        return self._ended and not any(
            record["kind"] in (KIND_CHILD_FAILED, KIND_SHUTDOWN_FORCED)
            for record in self._final_records or ()
        )

    @property
    def training_completed(self) -> bool:
        """Check orderly shutdown and the scheduled publications, including v0.

        A stopped learner alone could mean an interrupt, a worker failure
        or an early return. Validating checkpoint contents and the rest of
        the experiment remains the responsibility of the acceptance checks.
        """
        if self.training_target is None or not self._clean_shutdown or self.learner.exitcode != 0:
            return False
        directory, final_version = self.training_target
        versions = list_published_versions(directory)
        return len(versions) == final_version + 1 and all(
            index == version for index, version in enumerate(versions)
        )

    def games_completed(self) -> int:
        """Return the run-wide completed-game total the run's durable metrics record.

        Read from the run directory, never from a child: the sum of every
        actor's ``games_completed`` deltas across every epoch file
        (``core.observability.reduce_run``, the one sanctioned aggregation
        point). On a resumed run directory that includes the games of its
        earlier launches.

        Returns:
            The total, as of the records durable when this was called.
        """
        # Each call re-reads every metrics record in the run directory. That
        # is fine for a bounded run of a few hundred games; a long polled run
        # would want an incremental reader.
        return int(reduce_run(self.metrics_writer.run_dir).totals[SERIES_GAMES_COMPLETED])

    def wait(
        self,
        poll_interval: float = 1.0,
        shutdown_grace: float = DEFAULT_SHUTDOWN_GRACE_SECONDS,
    ) -> None:
        """Block until the run ends, then shut it down.

        Uncapped training ends when the learner exits after its last
        publish. Signal the actors then, even if pacing holds them. If
        any child exits early, shut down its siblings too. See
        :attr:`training_completed` for the separate success check.
        Independently capped tests wait for every child to exit.
        A caller interrupt (``KeyboardInterrupt``) ends any run. With
        :attr:`spike_games` set it also ends when the run-wide completed-game
        total reaches that target, or when the total is below it and a
        child fails, every actor exits, or the learner exits. The orchestrating
        process checks the target against the run's durable metrics
        (:meth:`games_completed`); no child is told about it. On reaching it
        one ``spike_stop`` record (``core.observability.spike_stop_record``)
        is appended before the shutdown it triggers.

        Each poll reads every process's liveness first and the total second.
        Only actors complete games, so a total read after every actor was
        seen gone is final: at or above the target the stop is recorded, even
        if the last game landed as its actor exited. Below the target, three
        states end the run with **no** ``spike_stop`` -- the record's absence
        is the durable sign the target did not trigger the shutdown:

        - a child exited abnormally: a smaller producer set would no longer
          measure the configured loop, even if surviving actors could continue;
        - every actor is gone (each at its own cap, or dead): no game can
          complete;
        - the learner is gone (its own cap, or dead): what remains is not
          the actor-and-learner loop the target bounds, and actors a
          departed learner left paced at hold would wait forever.

        Nothing else is detected: a run whose processes are all alive but
        completing no games is polled until interrupted. :meth:`shutdown`
        always runs. Actors still playing when it starts finish their
        in-flight games, so a run stopped below the target can still end
        with a durable total at or above it; the absence of ``spike_stop``
        says only that something else ended the run.

        Once the run has shut down, a further call returns at once and
        writes nothing. Once :meth:`shutdown` has begun, a call retried
        after a failed write does not judge the target again: it writes the
        ``spike_stop`` already decided, if any, and finishes the shutdown.
        Each record is built once and skipped on a retry if the failed
        attempt wrote it in full, so one launch has at most one.

        With :attr:`spike_games` unset this reads no metrics and writes no
        record of its own.

        Args:
            poll_interval: Seconds between polls of the target and of process
                liveness.
            shutdown_grace: The grace period :meth:`shutdown` is given.

        Raises:
            ValueError: If ``shutdown_grace`` is negative or not finite.
                Raised before the first poll.
        """
        _check_grace_period(shutdown_grace)
        if self._ended:
            return
        if self._final_records is not None:
            # A retry after a failed finalization write: the run is already
            # stopped, so the target is not judged again.
            self.shutdown(shutdown_grace)
            return
        try:
            while True:
                actors_alive = any(actor.is_alive() for actor in self.actors.values())
                learner_alive = self.learner.is_alive()
                if self.spike_games is not None:
                    completed = self.games_completed()
                    if completed >= self.spike_games:
                        if self._spike_stop is None:
                            self._spike_stop = spike_stop_record(
                                target=self.spike_games, games_completed=completed
                            )
                        self._write_spike_stop()
                        break
                    if not (actors_alive and learner_alive):
                        break
                    if any(p.exitcode not in (None, 0) for p in self.all_processes()):
                        break
                elif self.training_target is not None:
                    # An actor may see K before the learner has synced
                    # its marker and resume snapshot. Let that write finish.
                    # Otherwise any departure stops the remaining workers.
                    if not learner_alive:
                        break
                    codes = [actor.exitcode for actor in self.actors.values()]
                    if any(code not in (None, 0) for code in codes):
                        break
                    if (not actors_alive or 0 in codes) and not published_checkpoint_path(
                        *self.training_target
                    ).is_file():
                        break
                if not (actors_alive or learner_alive):
                    break
                time.sleep(poll_interval)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown(shutdown_grace)

    def shutdown(self, timeout: float = DEFAULT_SHUTDOWN_GRACE_SECONDS) -> None:
        """Stop every process, wait until all are gone, then close the GPU-hour segment.

        ``Process.terminate()`` sends ``SIGTERM`` -- exactly the signal
        :class:`ShutdownFlag` catches, so every process runs its own
        clean-shutdown path (module docstring) rather than being killed
        mid-write. Every process is signaled before any join, so they shut
        down concurrently, under one shared grace period.

        Postconditions, in order:

        1. **A child that outlives the grace period is killed, and that is
           recorded.** Every such child gets ``SIGKILL`` and is joined
           without a timeout before any record is written; then each one
           whose exit status is ``SIGKILL`` (not one that exited on its own
           just before the signal) gets one ``shutdown_forced`` record
           (``core.observability.shutdown_forced_record``) naming it. A killed
           child ran no clean path, so the record is how the run directory
           says its evidence may be incomplete.
        2. **``segment_end`` is never written while any child is alive.** It
           is appended last, after every join above, and it marks the
           orchestrator's single-counted GPU-hour segment (issue #62) as
           complete -- which it is not while a process this run started
           still holds the device.
        3. **This returns only when every child is gone.**

        An exception raised while waiting (a second ``KeyboardInterrupt``)
        propagates with the segment left open, never closed over a live
        child. A run whose ``shutdown`` is never called (or that crashes
        first) likewise never closes its segment -- ``core.observability
        .reduce_run``'s documented, conservative "an unterminated segment
        contributes zero" rule, not a special case here.

        A child signaled while already exiting on its own reports
        ``-SIGTERM`` as its exit code rather than ``0``: the interpreter
        restores the default handler early in its teardown. Its work was
        complete, it is gone, and it is not an escalation.

        A call after a completed shutdown returns at once and writes nothing.
        The records are fixed when the children are gone -- led by a
        ``spike_stop`` that :meth:`wait` decided but failed to write -- and
        the run counts as shut down only once all are written and synced. A call
        retried after a write failed signals nothing and writes those
        records not yet in the epoch file, so each lands exactly once.

        Args:
            timeout: The grace period, in seconds, shared by every process:
                how long after the signal a child may still be finishing
                before it is killed. An actor finishes its in-flight game
                first, so this must cover a whole game.

        Raises:
            ValueError: If ``timeout`` is negative or not finite. Raised
                before any process is signaled.
        """
        _check_grace_period(timeout)
        if self._ended:
            return
        if self._final_records is None:
            # A decided spike_stop whose write failed stays first in line.
            unwritten_stop = (
                [self._spike_stop]
                if self._spike_stop is not None and not self._spike_stop_written
                else []
            )
            self._final_records = [*unwritten_stop, *self._stop_children(timeout)]
        while self._final_written < len(self._final_records):
            record = self._final_records[self._final_written]
            self._append_once(record)
            self._final_written += 1
            if record is self._spike_stop:
                self._spike_stop_written = True
            self._attempt = None
        self._ended = True

    def _write_spike_stop(self) -> None:
        """Write the decided ``spike_stop`` record, if any and not yet written."""
        if self._spike_stop is not None and not self._spike_stop_written:
            self._append_once(self._spike_stop)
            self._spike_stop_written = True
            self._attempt = None

    def _append_once(self, record: dict[str, Any]) -> None:
        """Append ``record``, unless its own failed attempt already wrote it in full.

        Only the record last attempted and not yet marked done by its caller
        is checked, against the file's last complete line: an append that
        raised after its line was complete (a failed ``fsync``), or an
        interrupt between the append and the caller's progress update,
        leaves exactly that line last. Such a line is synced before it
        counts as written. The caller clears the attempt once it has
        recorded the record as written.

        Args:
            record: One finalization record, built once and reused by retries.
        """
        if self._attempt is record and self.metrics_writer.last_record() == record:
            self.metrics_writer.sync()  # readable, but maybe never synced
            return
        self._attempt = record
        self.metrics_writer.append(record)

    def _stop_children(self, timeout: float) -> list[dict[str, Any]]:
        """Signal, join and, past the grace period, kill and reap every child.

        Args:
            timeout: The shared grace period.

        Returns:
            One failure record per abnormal exit, then ``segment_end``.
            Only a kill by this controller counts as ``shutdown_forced``.
        """
        processes = self.all_processes()
        signaled = []
        for process in processes:
            if process.is_alive():
                process.terminate()
                signaled.append(process)
        deadline = time.monotonic() + timeout
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
        # Every survivor is killed and reaped before any record is written, so
        # a failing append (a full disk) cannot leave a later child alive.
        survivors = [process for process in processes if process.is_alive()]
        for process in survivors:
            process.kill()
        for process in survivors:
            process.join()
        # A signal during normal interpreter teardown is benign only when
        # we sent it. A prior crash must remain visible to offline readers.
        failures = []
        for process in processes:
            code = process.exitcode
            if code == 0 or (code == -signal.SIGTERM and process in signaled):
                continue
            if code == -signal.SIGKILL and process in survivors:
                failures.append(shutdown_forced_record(process=process.name, pid=process.pid))
            else:
                failures.append(
                    child_failed_record(process=process.name, pid=process.pid, exitcode=code)
                )
        return [*failures, segment_end_record()]


def launch_run(
    *,
    game_factory: GameFactory,
    run_config: RunConfig,
    self_play: SelfPlayConfig,
    run_id: str,
    num_actors: int,
    shard_dir: Path | str,
    ckpt_dir: Path | str,
    run_dir: Path | str,
    run_seed: int,
    device: str = "cpu",
    network_config: NetworkConfig | None = None,
    actor_ids: Sequence[int] | None = None,
    refresh_poll_interval: float = 1.0,
    pacing_poll_interval: float = 1.0,
    ceiling_poll_interval: float = 1.0,
    max_games_per_actor: int | None = None,
    max_learner_steps: int | None = None,
    spike_games: int | None = None,
) -> LaunchedRun:
    """Start ``num_actors`` actor processes and one learner process.

    All processes share ``shard_dir`` / ``ckpt_dir`` / ``run_dir`` -- the
    filesystem artifacts that are this module's entire coordination surface
    (module docstring) -- and are started under one ``spawn`` context
    (:func:`new_spawn_context`). This is the ``#63`` run-entrypoint issue's
    launch primitive: the CLI it builds resolves a ``RunConfig`` and calls
    this; this module makes no config-file or CLI-argument decisions itself.

    This is also where the run's GPU-hour segment starts (issue #62): the
    orchestrator -- this calling process, never a spawned child -- is the one
    entity that knows about every process sharing the device, so it is the
    only sanctioned writer of GPU-hour records (module docstring's
    "single-counted regardless of process count"). The ``segment_start``
    record is appended before any child process starts, so the segment's
    span is a strict superset of every actor/learner process's lifetime;
    :meth:`LaunchedRun.shutdown` appends the matching ``segment_end``.

    Args:
        game_factory: Builds each process's own adapter instance (called
            once per process, not shared).
        run_config: The learner's full protocol.
        self_play: Every actor's self-play scalars, in one of the two D6
            shapes an actor runs.
        run_id: This run's identity.
        num_actors: Number of actor processes to start. Ignored if
            ``actor_ids`` is given.
        shard_dir: Shared replay-shard directory.
        ckpt_dir: Shared checkpoint directory.
        run_dir: Shared run root directory.
        run_seed: The run's recorded root seed.
        device: Torch device for every process (CPU in CI).
        network_config: Network architecture shared by every process. Must
            agree with whatever ``run_config``'s learner actually trains
            (see :func:`build_actor_refresh`).
        actor_ids: Explicit actor identities to start, e.g. when resuming a
            run with a specific surviving set. Defaults to
            ``range(num_actors)``.
        refresh_poll_interval: Forwarded to every actor.
        pacing_poll_interval: Forwarded to every actor.
        ceiling_poll_interval: Forwarded to the learner.
        max_games_per_actor: Forwarded to every actor (test-facing).
        max_learner_steps: Forwarded to the learner (test-facing).
        spike_games: Optional run-wide completed-game target, counted over
            every actor together. A stop condition like the two caps above,
            not run identity, so it is not a config field. No process is
            given it: :meth:`LaunchedRun.wait` enforces it from this side.

    Returns:
        A :class:`LaunchedRun` with live handles for the learner and every
        started actor.

    Raises:
        ValueError: If ``spike_games`` is given and is not positive. Raised
            before the segment is opened or any process is started.
    """
    if spike_games is not None and spike_games < 1:
        raise ValueError(f"spike_games must be >= 1, got {spike_games}")
    training_target = None
    if spike_games is None and max_games_per_actor is None and max_learner_steps is None:
        training_target = (Path(ckpt_dir), run_config.training.checkpoint_count)
    metrics_writer = EpochMetricsWriter(run_dir, "orchestrator")
    metrics_writer.append(segment_start_record(device=device))
    ctx = new_spawn_context()
    learner = start_learner_process(
        ctx,
        game_factory=game_factory,
        run_config=run_config,
        shard_dir=shard_dir,
        ckpt_dir=ckpt_dir,
        run_dir=run_dir,
        network_config=network_config,
        device=device,
        ceiling_poll_interval=ceiling_poll_interval,
        max_steps=max_learner_steps,
    )
    ids = tuple(actor_ids) if actor_ids is not None else tuple(range(num_actors))
    actors = {
        actor_id: start_actor_process(
            ctx,
            game_factory=game_factory,
            self_play=self_play,
            run_id=run_id,
            actor_id=actor_id,
            shard_dir=shard_dir,
            ckpt_dir=ckpt_dir,
            run_dir=run_dir,
            run_seed=run_seed,
            device=device,
            network_config=network_config,
            refresh_poll_interval=refresh_poll_interval,
            pacing_poll_interval=pacing_poll_interval,
            max_games=max_games_per_actor,
            final_version=training_target[1] if training_target else None,
        )
        for actor_id in ids
    }
    return LaunchedRun(
        ctx=ctx,
        learner=learner,
        actors=actors,
        metrics_writer=metrics_writer,
        spike_games=spike_games,
        training_target=training_target,
    )
