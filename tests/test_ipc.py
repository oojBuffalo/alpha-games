"""Actor–learner filesystem IPC: ``core/ipc.py`` (§12 M3, issue #61).

Three layers, cheapest first:

1. **The seams in isolation** -- :class:`~core.ipc.ShutdownFlag`,
   :func:`~core.ipc.build_actor_pacing`, :func:`~core.ipc.build_actor_refresh` --
   pure closures over paths, unit-tested without any driver or process.
2. **The artifact protocol, exhaustively, single-process.** Both drivers
   wired through ``core.ipc``'s real seams (never test doubles) in one
   process, interleaved by hand: publishes flow into real games, no game's
   records ever mix model versions, a restarted actor never reissues a
   durable identity, and a shutdown strictly between publish boundaries
   writes only the rolling resume snapshot -- the acceptance test's every
   invariant, proved deterministically.
3. **Process mechanics, real multiprocessing (slow).** The same protocol
   under real ``spawn``-context processes and a real ``SIGTERM``: publishes
   still flow, a killed-and-restarted actor still resumes cleanly, and every
   process exits on its own after being signaled -- proving the wiring
   survives actual process/signal boundaries, not just the artifact
   contracts layer 2 already covers exhaustively.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from core import actor_inference, ipc
from core.actor import ActorDriver
from core.amp import AmpMode
from core.artifact_fingerprint import FingerprintMismatchError
from core.checkpoint import (
    list_published_versions,
    load_checkpoint,
    published_checkpoint_path,
    resume_path,
)
from core.ipc import (
    ShutdownFlag,
    build_actor_pacing,
    build_actor_refresh,
    launch_run,
    start_actor_process,
)
from core.learner import (
    PACING_GO,
    PACING_HOLD,
    LearnerDriver,
    pacing_file_path,
    write_pacing_file,
)
from core.metrics import EpochMetricsWriter, iter_epoch_records
from core.network import NetworkConfig
from core.observability import (
    KIND_SEGMENT_END,
    KIND_SHUTDOWN_FORCED,
    KIND_SPIKE_STOP,
    SERIES_ACTOR_AMP_ACTIVE,
    SERIES_GAMES_COMPLETED,
    SERIES_INFERENCE_BATCHES,
    SERIES_POSITIONS_EVALUATED,
    SERIES_SIMS_RUN,
    InferenceBatchCounter,
    PositionCounter,
    delta_record,
    inference_batch_size_series,
    reduce_run,
)
from core.replay_shard import SampleRecord, read_shard, shard_filename, write_shard
from core.replay_window import ReplayWindow
from core.runconfig import TrainingConfig, load_run_config
from games.blokus_duo import BlokusDuo
from games.blokus_duo.config import MICRO_CONFIG
from games.othello import Othello
from games.tictactoe import TicTacToe

TTT = TicTacToe()
TTT_NET_CONFIG = NetworkConfig(2, (3, 3), (9,), trunk_blocks=1, trunk_channels=4)
OTHELLO = Othello()


def _ttt_self_play(**overrides):
    """A D6-validate-tier :class:`~core.runconfig.SelfPlayConfig` over TTT."""
    base = dataclasses.replace(load_run_config().self_play, sims=128)
    return dataclasses.replace(base, **overrides) if overrides else base


def _ttt_training_config(**overrides):
    """A ``TrainingConfig`` sized for fast TTT-based IPC tests."""
    base = dict(
        games=1,
        learner_steps=1,
        steps_per_game=1,
        batch_size=4,
        replay_window=10_000,
        learning_rate=1e-2,
        warmup_steps=0,
        cosine_total_steps=100,
        aux_loss_weight=0.0,
        checkpoint_selection="final",
        publish_interval=1000,
        checkpoint_count=1,
        replay_warmup_positions=1,
    )
    base.update(overrides)
    return TrainingConfig(**base)


def _stub_run_config(training, run_seed=1):
    """A minimal duck-typed run-config stand-in (mirrors ``tests/test_learner.py``)."""
    return SimpleNamespace(
        training=training,
        run_seed=run_seed,
        to_dict=lambda: {"training": dataclasses.asdict(training), "run_seed": run_seed},
    )


def _write_ttt_shard(shard_dir, run_id, actor_id, seq, num_positions):
    """Write one synthetic TTT shard of exactly ``num_positions`` records."""
    state = TTT.initial_state()
    planes = TTT.encode_state(state)
    legal_action = next(iter(TTT.legal_moves(state)))
    records = tuple(
        SampleRecord(
            planes=planes,
            sparse_pi=((legal_action, 1),),
            z=0.0,
            aux=(),
            mover=0,
            model_version=0,
            ply=ply,
            game_id=(run_id, actor_id, seq),
        )
        for ply in range(num_positions)
    )
    shard_id = shard_filename(run_id, actor_id, seq)
    write_shard(shard_dir / shard_id, TTT, records, run_id=run_id, actor_id=actor_id, seq=seq)
    return shard_id


def _make_learner(shard_dir, ckpt_dir, run_dir, *, training=None, **kwargs):
    """Build a :class:`~core.learner.LearnerDriver` over TTT with a tiny net."""
    training = training if training is not None else _ttt_training_config()
    return LearnerDriver(
        game=TTT,
        run_config=_stub_run_config(training),
        shard_dir=shard_dir,
        ckpt_dir=ckpt_dir,
        run_dir=run_dir,
        network_config=TTT_NET_CONFIG,
        **kwargs,
    )


# ==============================================================================
# 1. ShutdownFlag
# ==============================================================================


def test_shutdown_flag_starts_clear():
    assert ShutdownFlag()() is False


def test_shutdown_flag_catches_sigterm_and_sigint():
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        term_flag = ShutdownFlag().install()
        os.kill(os.getpid(), signal.SIGTERM)
        assert term_flag() is True

        int_flag = ShutdownFlag().install()
        os.kill(os.getpid(), signal.SIGINT)
        assert int_flag() is True
    finally:
        for sig, handler in saved.items():
            signal.signal(sig, handler)


def test_shutdown_flag_install_returns_self_for_chaining():
    saved = signal.getsignal(signal.SIGTERM)
    try:
        flag = ShutdownFlag()
        assert flag.install() is flag
    finally:
        signal.signal(signal.SIGTERM, saved)


# ==============================================================================
# 2. build_actor_pacing
# ==============================================================================


def test_pacing_missing_file_reads_as_go(tmp_path):
    assert build_actor_pacing(tmp_path)() is False


def test_pacing_reflects_the_live_file_every_call(tmp_path):
    path = pacing_file_path(tmp_path)
    pacing = build_actor_pacing(tmp_path)

    write_pacing_file(
        path, state=PACING_HOLD, ratio=0.5, positions_stored=10, samples_drawn=5, learner_step=1
    )
    assert pacing() is True

    write_pacing_file(
        path, state=PACING_GO, ratio=3.0, positions_stored=10, samples_drawn=30, learner_step=3
    )
    assert pacing() is False  # same closure, re-reads the file each call


# ==============================================================================
# 3. build_actor_refresh
# ==============================================================================


def test_refresh_blocks_until_the_first_checkpoint_lands(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    calls = {"n": 0}

    def wait():
        calls["n"] += 1
        if calls["n"] == 2:
            _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0 as a side effect

    refresh = build_actor_refresh(
        game=TTT, ckpt_dir=ckpt_dir, network_config=TTT_NET_CONFIG, wait=wait
    )
    evaluator, version, _ = refresh()

    assert calls["n"] == 2
    assert version == 0
    assert evaluator is not None


def test_shutdown_stops_refresh_even_when_the_first_publish_never_arrives(tmp_path):
    waits = []

    def wait():
        assert not waits, "refresh ignored shutdown"
        waits.append(1)

    refresh = build_actor_refresh(
        game=TTT, ckpt_dir=tmp_path, wait=wait, should_stop=lambda: bool(waits)
    )
    assert refresh() is None
    assert waits == [1]


def test_refresh_never_loads_the_final_checkpoint_for_another_game(tmp_path):
    from core.checkpoint import write_latest_pointer

    # The last file is intentionally unreadable as a network.
    published_checkpoint_path(tmp_path, 3).touch()
    write_latest_pointer(tmp_path, 3)
    assert build_actor_refresh(game=TTT, ckpt_dir=tmp_path, final_version=3)() is None


def test_refresh_returns_growing_versions_and_caches_the_unchanged_case(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _write_ttt_shard(shard_dir, "run", "a", 0, 10)
    training = _ttt_training_config(
        publish_interval=1, checkpoint_count=3, replay_warmup_positions=1
    )
    learner = _make_learner(shard_dir, ckpt_dir, run_dir, training=training)

    def unreachable():
        raise AssertionError("must not block: a checkpoint already exists")

    refresh = build_actor_refresh(
        game=TTT, ckpt_dir=ckpt_dir, network_config=TTT_NET_CONFIG, wait=unreachable
    )
    eval0, v0, batch0 = refresh()
    eval0_again, v0_again, batch0_again = refresh()
    assert (v0, v0_again) == (0, 0)
    # cache hit: an unchanged `latest` never rebuilds either evaluator
    assert eval0 is eval0_again and batch0 is batch0_again

    learner._run_step()  # step 0 -> 1, publish_interval=1 -> publishes v1
    eval1, v1, batch1 = refresh()
    assert v1 == 1
    # cache miss: a new `latest` rebuilds both
    assert eval1 is not eval0 and batch1 is not batch0


def test_refresh_raises_loudly_on_fingerprint_mismatch(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0 under TTT's fingerprint

    mismatched = build_actor_refresh(game=OTHELLO, ckpt_dir=ckpt_dir)
    with pytest.raises(FingerprintMismatchError):
        mismatched()


def _amp_records(run_dir, proc="actor-0"):
    """Every persisted ``actor_amp_active`` value for one actor, in append order."""
    return [
        rec["value"]
        for rec in iter_epoch_records(run_dir, proc)
        if rec.get("series") == SERIES_ACTOR_AMP_ACTIVE
    ]


def test_refresh_persists_the_observed_amp_state_once_per_actor_epoch(tmp_path):
    """On CPU autocast is an exact no-op, and the durable record says so."""
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _write_ttt_shard(shard_dir, "run", "a", 0, 10)
    training = _ttt_training_config(
        publish_interval=1, checkpoint_count=3, replay_warmup_positions=1
    )
    learner = _make_learner(shard_dir, ckpt_dir, run_dir, training=training)  # publishes v0
    refresh = build_actor_refresh(
        game=TTT,
        ckpt_dir=ckpt_dir,
        network_config=TTT_NET_CONFIG,
        metrics_writer=EpochMetricsWriter(run_dir, "actor-0"),
    )
    state = TTT.initial_state()

    eval0, _, _ = refresh()
    assert _amp_records(run_dir) == []  # building an evaluator observes nothing
    eval0(TTT, state)
    eval0(TTT, state)
    assert _amp_records(run_dir) == [0.0]

    learner._run_step()  # publishes v1 -> a freshly built evaluator
    eval1, version, _ = refresh()
    assert version == 1 and eval1 is not eval0
    eval1(TTT, state)
    assert _amp_records(run_dir) == [0.0]  # one record per actor epoch, not per version
    assert reduce_run(run_dir).gauges[SERIES_ACTOR_AMP_ACTIVE] == 0.0


def test_refresh_amp_record_is_the_observed_state_not_the_device(tmp_path, monkeypatch):
    """The record reads torch's live state from inside the context.

    CPU autocast is real (bfloat16), so forcing the mode on while the device
    stays ``"cpu"`` separates the two: a record re-derived from the device
    would read ``0.0`` here.
    """
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0
    forced = AmpMode(device_type="cpu", enabled=True)
    monkeypatch.setattr(AmpMode, "resolve", classmethod(lambda cls, device: forced))
    refresh = build_actor_refresh(
        game=TTT,
        ckpt_dir=ckpt_dir,
        device="cpu",
        network_config=TTT_NET_CONFIG,
        metrics_writer=EpochMetricsWriter(run_dir, "actor-0"),
    )
    evaluator, _, _ = refresh()
    evaluator(TTT, TTT.initial_state())
    assert _amp_records(run_dir) == [1.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_refresh_on_cuda_persists_a_live_amp_record(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0
    refresh = build_actor_refresh(
        game=TTT,
        ckpt_dir=ckpt_dir,
        device="cuda",
        network_config=TTT_NET_CONFIG,
        metrics_writer=EpochMetricsWriter(run_dir, "actor-0"),
    )
    evaluator, _, batched = refresh()
    batched(TTT, [TTT.initial_state()])  # the batched path first: it must be live on its own
    assert _amp_records(run_dir) == [1.0]
    evaluator(TTT, TTT.initial_state())
    assert _amp_records(run_dir) == [1.0]
    assert reduce_run(run_dir).gauges[SERIES_ACTOR_AMP_ACTIVE] == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_refresh_counts_search_requests_and_replaces_the_graph_on_publish(tmp_path, monkeypatch):
    def exact_bytes(state):
        return bytearray(v for plane in TTT.encode_state(state) for row in plane for v in row)

    monkeypatch.setattr(TTT, "encode_state_bytes", exact_bytes)
    launches = []
    original = actor_inference.SparseGraph.launch

    def observe(graph):
        launches.append(graph)
        original(graph)

    monkeypatch.setattr(actor_inference.SparseGraph, "launch", observe)
    shards, checkpoints, root = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _write_ttt_shard(shards, "run", "a", 0, 10)
    training = _ttt_training_config(
        publish_interval=1, checkpoint_count=3, replay_warmup_positions=1
    )
    learner = _make_learner(shards, checkpoints, root, training=training)
    positions, batches = PositionCounter(), InferenceBatchCounter()
    refresh = build_actor_refresh(
        game=TTT,
        ckpt_dir=checkpoints,
        device="cuda",
        network_config=TTT_NET_CONFIG,
        position_counter=positions,
        batch_counter=batches,
        metrics_writer=EpochMetricsWriter(root, "actor-0"),
    )
    s = TTT.initial_state()
    t = TTT.apply(s, 4)
    one, version, batch = refresh()
    assert version == 0
    before = one(TTT, s)
    assert batch(TTT, [s]) == [before]
    pair = batch(TTT, [s, t])
    assert batch(TTT, []) == []
    assert refresh() == (one, version, batch)
    learner._run_step()
    newer, version, _ = refresh()
    assert version == 1
    newer(TTT, s)
    assert batch(TTT, [t, s]) == pair[::-1]
    assert [graph.width for graph in launches] == [1, 1, 2, 1, 2]
    assert launches[0] is launches[1] and launches[0] is not launches[3]
    assert launches[2] is launches[4]
    assert positions.total == 7
    assert batches.drain() == {
        SERIES_INFERENCE_BATCHES: 5,
        inference_batch_size_series(1): 3,
        inference_batch_size_series(2): 2,
    }
    assert _amp_records(root) == [1.0]


def test_refresh_builds_a_batched_evaluator_that_counts_leaves(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0
    counter = PositionCounter()
    refresh = build_actor_refresh(
        game=TTT, ckpt_dir=ckpt_dir, network_config=TTT_NET_CONFIG, position_counter=counter
    )
    scalar, _, batched = refresh()
    s0 = TTT.initial_state()
    s1 = TTT.apply(s0, 4)

    results = batched(TTT, [s0, s1, s0])  # equal states are legal in one batch
    assert counter.total == 3  # three leaves, one forward pass
    assert len(results) == 3
    assert results[0][0] == pytest.approx(scalar(TTT, s0)[0], abs=1e-5)  # the same weights
    assert counter.total == 4


def _spy_on_batched_factory(monkeypatch):
    """Make every batched evaluator ``core.ipc`` builds log its batches' leaf counts.

    Args:
        monkeypatch: The pytest fixture.

    Returns:
        ``(sizes, forwards)``: the leaf count of every batched call, and the
        batch size of every forward the built networks actually ran.
    """
    sizes, forwards = [], []
    real = actor_inference.make_batched_network_evaluator

    def factory(net, game, device="cpu"):
        """Build the real batched evaluator, logging its calls and the net's forwards."""
        net.register_forward_hook(lambda _m, args, _o: forwards.append(len(args[0])))
        inner = real(net, game, device=device)

        def spy(game_, states):
            """Log the batch's leaf count, then evaluate it for real."""
            sizes.append(len(states))
            return inner(game_, states)

        return spy

    monkeypatch.setattr(actor_inference, "make_batched_network_evaluator", factory)
    return sizes, forwards


def _run_counted_actor(tmp_path, monkeypatch, *, leaf_batch_size):
    """Run two real-evaluator TTT games through the IPC refresh, fully observed.

    Args:
        tmp_path: The pytest fixture.
        monkeypatch: The pytest fixture.
        leaf_batch_size: The actor's ``self_play.leaf_batch_size``.

    Returns:
        ``(totals, sizes, forwards)``: the reduced run's totals, the leaf
        count of every batched call, and the batch size of every network
        forward actually run.
    """
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0
    sizes, forwards = _spy_on_batched_factory(monkeypatch)
    counter = PositionCounter()
    batch_counter = InferenceBatchCounter()
    writer = EpochMetricsWriter(run_dir, "actor-0")
    actor = ActorDriver(
        game=TTT,
        self_play=_ttt_self_play(leaf_batch_size=leaf_batch_size),
        run_id="run-1",
        actor_id=0,
        out_dir=shard_dir,
        run_seed=7,
        refresh=build_actor_refresh(
            game=TTT,
            ckpt_dir=ckpt_dir,
            network_config=TTT_NET_CONFIG,
            position_counter=counter,
            batch_counter=batch_counter,
            metrics_writer=writer,
        ),
        max_games=2,
        metrics_writer=writer,
        position_counter=counter,
        batch_counter=batch_counter,
    )
    assert len(actor.run()) == 2
    return reduce_run(run_dir).totals, sizes, forwards


def test_a_batched_actor_counts_leaves_evaluated_not_forward_passes(tmp_path, monkeypatch):
    totals, sizes, forwards = _run_counted_actor(tmp_path, monkeypatch, leaf_batch_size=8)

    assert forwards == sizes  # one real network forward per leaf batch
    assert totals[SERIES_POSITIONS_EVALUATED] == sum(sizes)  # the x-axis counts leaves
    assert sum(sizes) > len(sizes)  # ...which is more than the forward passes run
    assert max(sizes) > 1 and all(1 <= n <= 8 for n in sizes)
    # Terminal leaves are simulations but never reach the network.
    assert 0 < totals[SERIES_POSITIONS_EVALUATED] <= totals[SERIES_SIMS_RUN]
    # The durable batch accounting is the forward passes and their fill.
    assert totals[SERIES_INFERENCE_BATCHES] == len(sizes)
    histogram = {}
    for n in sizes:
        histogram[inference_batch_size_series(n)] = (
            histogram.get(inference_batch_size_series(n), 0) + 1
        )
    assert {k: v for k, v in totals.items() if k.startswith("inference_batch_size_")} == histogram


def test_a_serial_actor_never_touches_the_batched_evaluator(tmp_path, monkeypatch):
    totals, sizes, forwards = _run_counted_actor(tmp_path, monkeypatch, leaf_batch_size=1)
    assert sizes == []
    assert forwards and set(forwards) == {1}  # every scalar forward holds one leaf
    assert 0 < totals[SERIES_POSITIONS_EVALUATED] <= totals[SERIES_SIMS_RUN]
    # Serial inference is accounted too: every evaluation is a batch of one.
    assert totals[SERIES_INFERENCE_BATCHES] == totals[SERIES_POSITIONS_EVALUATED]
    assert totals["inference_batch_size_1"] == totals[SERIES_INFERENCE_BATCHES]


def test_the_batched_evaluator_also_runs_inside_the_amp_context(tmp_path, monkeypatch):
    """Both evaluators sit under the wrapper: a batched first call is observed live too."""
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0
    forced = AmpMode(device_type="cpu", enabled=True)
    monkeypatch.setattr(AmpMode, "resolve", classmethod(lambda cls, device: forced))
    refresh = build_actor_refresh(
        game=TTT,
        ckpt_dir=ckpt_dir,
        network_config=TTT_NET_CONFIG,
        metrics_writer=EpochMetricsWriter(run_dir, "actor-0"),
    )
    scalar, _, batched = refresh()
    batched(TTT, [TTT.initial_state()])
    assert _amp_records(run_dir) == [1.0]  # recorded by the batched call itself
    scalar(TTT, TTT.initial_state())  # the second evaluator's first call records nothing
    assert _amp_records(run_dir) == [1.0]


# ==============================================================================
# 4. Single-process integration: the artifact protocol, exhaustively (TTT)
# ==============================================================================


def test_publishes_flow_and_no_game_ever_mixes_model_versions(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    # replay_warmup_positions kept high on purpose: this test isolates publish
    # flow / version-mixing / shard-uniqueness, not D5 pacing dynamics (that's
    # test_learner.py's job) -- with only one actor and a manual step-for-step
    # interleave, real floor/ceiling enforcement would starve on so little
    # data and deadlock the very pacing wiring under test.
    training = _ttt_training_config(
        publish_interval=1, checkpoint_count=6, replay_warmup_positions=1000
    )
    learner = _make_learner(shard_dir, ckpt_dir, run_dir, training=training)  # publishes v0

    refresh = build_actor_refresh(game=TTT, ckpt_dir=ckpt_dir, network_config=TTT_NET_CONFIG)
    pacing = build_actor_pacing(run_dir)
    actor = ActorDriver(
        game=TTT,
        self_play=_ttt_self_play(),
        run_id="run-1",
        actor_id=0,
        out_dir=shard_dir,
        run_seed=7,
        refresh=refresh,
        pacing=pacing,
        max_games=1,
    )

    all_paths = []
    versions_seen = set()
    for _ in range(4):
        (path,) = actor.run()  # plays exactly one game at whatever is currently latest
        all_paths.append(path)
        game_versions = {r.model_version for r in read_shard(path, TTT).records}
        assert len(game_versions) == 1  # (b) one model_version per game_id
        versions_seen |= game_versions
        learner._run_step()  # advances one step; publish_interval=1 -> a new version

    assert len(list_published_versions(ckpt_dir)) >= 5  # (a) publishes actually flowed
    assert versions_seen >= {0, 1}  # actor played under >= 2 distinct versions

    names = [p.name for p in all_paths]
    assert len(names) == len(set(names))  # (c) shard names unique

    # The learner's own window (constructed above) is exactly "the learner's
    # window" the design doc says picks shards up on its next rescan -- a
    # second, freshly constructed ReplayWindow over the same shard_dir would
    # see them as already-ingested via the persisted manifest, not newly
    # discovered, so this checks the real window rather than a bystander one.
    learner.window.rescan()
    ingested_ids = {entry.shard_id for entry in learner.window.shard_entries}
    assert ingested_ids == set(names)  # (c) every actor shard ingested cleanly
    assert learner.window.positions_stored == sum(
        len(read_shard(p, TTT).records) for p in all_paths
    )


def test_restarted_actor_resumes_its_persisted_sequence_without_duplicate_identity(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _make_learner(shard_dir, ckpt_dir, run_dir)  # publishes v0

    def make_actor():
        # Fresh closures each call -- exactly what a real process restart gets.
        refresh = build_actor_refresh(game=TTT, ckpt_dir=ckpt_dir, network_config=TTT_NET_CONFIG)
        pacing = build_actor_pacing(run_dir)
        return ActorDriver(
            game=TTT,
            self_play=_ttt_self_play(),
            run_id="run-restart",
            actor_id=1,
            out_dir=shard_dir,
            run_seed=99,
            refresh=refresh,
            pacing=pacing,
            max_games=2,
        )

    first_paths = make_actor().run()
    first_indices = [read_shard(p, TTT).records[0].game_id[2] for p in first_paths]
    assert first_indices == [0, 1]

    # "Restart": a brand-new ActorDriver (+ brand-new refresh/pacing closures)
    # over the same (run_id, actor_id, shard_dir) identity.
    second_paths = make_actor().run()
    second_indices = [read_shard(p, TTT).records[0].game_id[2] for p in second_paths]
    assert second_indices == [2, 3]

    all_indices = first_indices + second_indices
    assert len(all_indices) == len(set(all_indices))  # no duplicate (actor_id, game_index)


def test_shutdown_between_publish_boundaries_writes_a_snapshot_never_a_publish(tmp_path):
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    _write_ttt_shard(shard_dir, "run", "a", 0, 20)

    training = _ttt_training_config(
        publish_interval=5, checkpoint_count=4, replay_warmup_positions=1
    )
    stop = {"n": 0}

    def should_stop():
        stop["n"] += 1
        return stop["n"] > 2  # stop after 2 trained steps -- strictly inside [0, 5)

    learner = _make_learner(
        shard_dir, ckpt_dir, run_dir, training=training, should_stop=should_stop
    )
    assert list_published_versions(ckpt_dir) == (0,)  # only the mandatory fresh-start v0
    assert not resume_path(ckpt_dir).exists()

    learner.run()

    assert learner.step == 2  # stopped strictly between publish boundaries
    assert list_published_versions(ckpt_dir) == (0,)  # shutdown never adds a ckpt-*.pt
    snapshot = load_checkpoint(resume_path(ckpt_dir), TTT)
    assert snapshot.learner_step == 2  # the rolling snapshot reflects the in-flight step


# ==============================================================================
# 5. Real multiprocessing: process mechanics + a real SIGTERM (slow)
# ==============================================================================

MICRO = BlokusDuo(config=MICRO_CONFIG)


def _build_micro_game():
    """A picklable, module-level game factory for spawn-context processes.

    Must be a real top-level function (never a lambda/closure) -- pickle
    resolves it by ``module.qualname`` in the child process (module
    docstring of ``core.ipc``).
    """
    return BlokusDuo(config=MICRO_CONFIG)


def _micro_net_config():
    """A tiny net over the micro-Blokus encoding surface -- speed, not throughput."""
    base = NetworkConfig.from_game(MICRO)
    return dataclasses.replace(base, trunk_blocks=1, trunk_channels=4)


MICRO_NET_CONFIG = _micro_net_config()


def _acceptance_run_config():
    """A tiny-but-real micro-Blokus ``RunConfig`` for the multiprocess acceptance run."""
    cfg = load_run_config()
    self_play = dataclasses.replace(cfg.self_play, sims=128)  # D6 tier (ActorDriver requires it)
    training = dataclasses.replace(
        cfg.training,
        batch_size=4,
        replay_window=2000,
        learning_rate=1e-3,
        warmup_steps=0,
        cosine_total_steps=200,
        publish_interval=1,
        # Deliberately large: the tiny net / tiny board here trains fast
        # enough that a small checkpoint_count could let the learner reach
        # its own pinned stop condition before this test gets around to
        # signaling it -- checked separately and precisely by the
        # single-process shutdown test above. This test's job is proving the
        # signal actually crosses the process boundary while the learner is
        # still genuinely mid-run.
        checkpoint_count=100_000,
        replay_warmup_positions=1,
    )
    return dataclasses.replace(cfg, self_play=self_play, training=training)


def _wait_until(predicate, timeout, interval=0.2):
    """Poll ``predicate`` until it is true or ``timeout`` seconds have passed.

    Args:
        predicate: Zero-argument callable.
        timeout: Seconds to keep polling.
        interval: Seconds between polls.

    Returns:
        The last value of ``predicate()`` (so a caller gets a truthy/falsy
        result either way, never an exception from timing out).
    """
    deadline = time.monotonic() + timeout
    while True:
        result = predicate()
        if result or time.monotonic() >= deadline:
            return result
        time.sleep(interval)


@pytest.mark.slow
def test_multiprocess_acceptance_actors_and_learner_share_the_filesystem(tmp_path):
    """The full #61 acceptance scenario: real spawn-context processes, a real signal.

    Two actor processes + one learner process, wired entirely through
    ``core.ipc.launch_run``. Proves process *mechanics* -- the single-process
    tests above already prove the artifact protocol exhaustively (module
    docstring): publishes actually cross the process boundary, a real
    ``SIGTERM`` reaches a specific actor and it restarts cleanly under its
    old identity, and every process exits on its own once signaled.
    """
    run_config = _acceptance_run_config()
    shard_dir, ckpt_dir, run_dir = tmp_path / "shards", tmp_path / "ckpt", tmp_path / "run"
    run_id = "accept-run"

    launched = launch_run(
        game_factory=_build_micro_game,
        run_config=run_config,
        self_play=run_config.self_play,
        run_id=run_id,
        num_actors=2,
        shard_dir=shard_dir,
        ckpt_dir=ckpt_dir,
        run_dir=run_dir,
        run_seed=4242,
        device="cpu",
        network_config=MICRO_NET_CONFIG,
        refresh_poll_interval=0.2,
        pacing_poll_interval=0.2,
        ceiling_poll_interval=0.2,
    )

    try:

        def enough_progress():
            if len(list_published_versions(ckpt_dir)) < 3:  # v0 + >= 2 real publishes
                return False
            seen = set()
            for path in shard_dir.glob("shard-*.npz"):
                seen |= {r.model_version for r in read_shard(path, MICRO).records}
            return len(seen) >= 2

        assert _wait_until(enough_progress, timeout=120.0), (
            "no publishes / version diversity within the timeout"
        )

        # (d) SIGTERM one actor mid-run, then restart it under the same identity.
        killed_id = 0
        killed = launched.actors[killed_id]
        killed.terminate()  # SIGTERM -- ShutdownFlag catches it, not SIGKILL
        killed.join(60.0)
        assert not killed.is_alive()
        assert killed.exitcode == 0  # clean exit through its own should_stop path

        # actor_id is reused by the restart, so shard filenames alone cannot
        # distinguish "produced before the restart" from "produced after
        # it" -- snapshot the set only *after* the killed process's own
        # graceful shutdown (which flushes its own final in-flight shard) has
        # fully finished, then watch for a genuinely new member.
        shards_before_restart = {
            p.name for p in shard_dir.glob(f"shard-{run_id}-{killed_id}-*.npz")
        }

        restarted = start_actor_process(
            launched.ctx,
            game_factory=_build_micro_game,
            self_play=run_config.self_play,
            run_id=run_id,
            actor_id=killed_id,
            shard_dir=shard_dir,
            ckpt_dir=ckpt_dir,
            run_dir=run_dir,
            run_seed=4242,
            device="cpu",
            network_config=MICRO_NET_CONFIG,
            refresh_poll_interval=0.2,
            pacing_poll_interval=0.2,
        )
        launched.actors[killed_id] = restarted

        def restarted_produced_a_shard():
            current = {p.name for p in shard_dir.glob(f"shard-{run_id}-{killed_id}-*.npz")}
            return bool(current - shards_before_restart)

        assert _wait_until(restarted_produced_a_shard, timeout=90.0), (
            "the restarted actor never published a shard"
        )
    finally:
        launched.shutdown(timeout=60.0)

    for process in launched.all_processes():
        assert process.exitcode == 0  # every process shut down cleanly, none crashed/hung

    # --- post-shutdown: the artifact protocol held across the real run ------
    shard_paths = sorted(shard_dir.glob("shard-*.npz"))
    assert shard_paths
    names = [p.name for p in shard_paths]
    assert len(names) == len(set(names))  # (c) shard names unique across both actors

    per_actor_game_ids: set[tuple[str, int]] = set()
    versions_seen: set[int] = set()
    for path in shard_paths:
        data = read_shard(path, MICRO)
        by_game: dict[tuple, set[int]] = {}
        for record in data.records:
            by_game.setdefault(record.game_id, set()).add(record.model_version)
            versions_seen.add(record.model_version)
        for game_id, versions in by_game.items():
            assert len(versions) == 1, f"{game_id} mixed model versions {versions}"  # (b)
            key = (game_id[1], game_id[2])  # (actor_id, game_index)
            assert key not in per_actor_game_ids, f"duplicate identity {key}"  # (d)
            per_actor_game_ids.add(key)

    assert versions_seen  # (a) publishes flowed into actual play
    assert len(versions_seen) >= 2

    window = ReplayWindow(shard_dir, MICRO, capacity=100_000)
    window.rescan()
    assert {e.shard_id for e in window.shard_entries} == set(names)  # (c) all ingested cleanly

    # (e) shutdown never publishes -- only the rolling resume snapshot.
    assert resume_path(ckpt_dir).exists()
    for version in list_published_versions(ckpt_dir):
        load_checkpoint(published_checkpoint_path(ckpt_dir, version), MICRO)  # no torn write


# ==============================================================================
# 6. LaunchedRun.wait: the run-wide spike stop, over stand-in process handles
# ==============================================================================


class _ExitedProcess:
    """A stand-in handle for a child that has already exited on its own."""

    name = "exited"
    pid = 0
    exitcode = 0

    def is_alive(self):
        return False

    def terminate(self):
        raise AssertionError("an exited process is never signaled")

    def join(self, timeout=None):
        del timeout

    def kill(self):
        raise AssertionError("an exited process is never killed")


def _exited_run(run_dir, *, spike_games=None):
    """A :class:`~core.ipc.LaunchedRun` whose children have all exited already."""
    return ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _ExitedProcess(), 1: _ExitedProcess()},
        metrics_writer=EpochMetricsWriter(run_dir, "orchestrator"),
        spike_games=spike_games,
    )


def _write_completed_games(run_dir, per_actor):
    """Append one ``games_completed`` delta per finished game, per actor."""
    for actor_id, games in enumerate(per_actor):
        writer = EpochMetricsWriter(run_dir, f"actor-{actor_id}")
        for game in range(games):
            writer.append(delta_record(SERIES_GAMES_COMPLETED, 1, timestamp=float(game)))


def _orchestrator_kinds(run_dir):
    return [rec["kind"] for rec in iter_epoch_records(run_dir, "orchestrator")]


def test_wait_records_one_spike_stop_when_the_run_wide_total_reaches_the_target(
    tmp_path, monkeypatch
):
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [2, 1])  # 3 run-wide: no single actor reaches 3
    launched = _exited_run(tmp_path, spike_games=3)
    assert launched.games_completed() == 3

    launched.wait(poll_interval=0.0)

    records = list(iter_epoch_records(tmp_path, "orchestrator"))
    assert [rec["kind"] for rec in records] == [KIND_SPIKE_STOP, KIND_SEGMENT_END]
    stop = records[0]
    assert (stop["target"], stop["games_completed"]) == (3, 3)
    assert stop["timestamp"] <= records[1]["timestamp"]


@pytest.mark.parametrize("exitcode", [1, -signal.SIGKILL, -signal.SIGTERM])
def test_crash_is_durable_even_when_other_actors_met_the_target(tmp_path, exitcode):
    from core.acceptance import check_spike_stop

    _write_completed_games(tmp_path, [0, 3])
    run = _exited_run(tmp_path, spike_games=3)
    run.metrics_writer.append({"kind": "segment_start", "timestamp": 0})
    actor = run.actors[0]
    actor.name = "actor-0"
    actor.exitcode = exitcode
    run.wait(poll_interval=0)
    run.shutdown()
    records = list(iter_epoch_records(tmp_path, "orchestrator"))
    assert [r["kind"] for r in records] == [
        "segment_start",
        "spike_stop",
        "child_failed",
        "segment_end",
    ]
    assert (records[2]["process"], records[2]["exitcode"]) == ("actor-0", exitcode)
    assert not check_spike_stop(tmp_path, 3).passed
    assert not run.spike_completed


def test_wait_below_the_spike_target_records_no_stop(tmp_path, monkeypatch):
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [1, 1])
    _exited_run(tmp_path, spike_games=3).wait(poll_interval=0.0)
    assert _orchestrator_kinds(tmp_path) == [KIND_SEGMENT_END]


def test_wait_without_a_spike_target_records_no_stop(tmp_path, monkeypatch):
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [5, 5])
    _exited_run(tmp_path).wait(poll_interval=0.0)
    assert _orchestrator_kinds(tmp_path) == [KIND_SEGMENT_END]


class _HeldProcess:
    """A stand-in handle that stays alive through any signal or join until killed.

    Args:
        clock: Optional one-item list holding a fake monotonic time; a join
            advances it.
        join_takes: Seconds a join consumes on ``clock`` (capped at its
            timeout).
    """

    name = "actor-0"
    pid = 4242

    def __init__(self, clock=None, join_takes=0.0):
        self.alive = True
        self.calls = []
        self.clock = clock
        self.join_takes = join_takes

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.calls.append("terminate")

    def join(self, timeout=None):
        self.calls.append(("join", timeout))
        if self.clock is not None and timeout is not None:
            self.clock[0] += min(timeout, self.join_takes)

    exitcode = None

    def kill(self):
        self.calls.append("kill")
        self.alive = False
        self.exitcode = -signal.SIGKILL


def _bound_polls(monkeypatch, limit=20):
    """Make a ``wait`` that keeps polling fail, instead of spinning forever.

    Returns:
        The list every poll's sleep is appended to.
    """
    polls = []

    def sleep(seconds):
        polls.append(seconds)
        if len(polls) > limit:
            raise AssertionError(f"wait() was still polling after {limit} polls")

    monkeypatch.setattr(ipc.time, "sleep", sleep)
    return polls


def test_own_signal_during_interpreter_teardown_keeps_a_clean_spike(tmp_path):
    class Finishing(_HeldProcess):
        def terminate(self):
            self.alive = False
            self.exitcode = -signal.SIGTERM

    _write_completed_games(tmp_path, [2, 1])
    run = _exited_run(tmp_path, spike_games=3)
    run.actors[0] = Finishing()
    run.wait(poll_interval=0)
    assert run.spike_completed
    assert _orchestrator_kinds(tmp_path) == [KIND_SPIKE_STOP, KIND_SEGMENT_END]


def test_one_failed_actor_stops_a_spike_before_the_other_actors_finish(tmp_path, monkeypatch):
    polls = _bound_polls(monkeypatch)
    run = _exited_run(tmp_path, spike_games=3)
    run.actors[0].exitcode = 1
    run.actors[1] = _HeldProcess()
    run.learner = _HeldProcess()
    run.wait(poll_interval=0, shutdown_grace=0)
    assert not polls
    assert "child_failed" in _orchestrator_kinds(tmp_path)
    assert KIND_SPIKE_STOP not in _orchestrator_kinds(tmp_path)
    assert not run.spike_completed


def test_wait_ends_a_run_whose_actors_have_all_exited_below_the_target(tmp_path, monkeypatch):
    """Every game writer is gone, so the target is out of reach: stop, and record no stop."""
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [1, 1])
    learner = _HeldProcess()  # e.g. waiting at its replay-ratio ceiling for shards
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=learner,
        actors={0: _ExitedProcess(), 1: _ExitedProcess()},
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
        spike_games=3,
    )
    launched.wait(poll_interval=0.0, shutdown_grace=1.0)

    assert learner.calls[0] == "terminate"  # the run was shut down
    kinds = _orchestrator_kinds(tmp_path)
    assert KIND_SPIKE_STOP not in kinds  # its absence: the target did not trigger the shutdown
    assert kinds[-1] == KIND_SEGMENT_END


@pytest.mark.parametrize("missing", [None, 0, 1, 2])
def test_training_stop_requires_the_entire_checkpoint_sequence(tmp_path, monkeypatch, missing):
    _bound_polls(monkeypatch)
    launched = _exited_run(tmp_path)
    launched.training_target = (tmp_path, 2)
    for version in range(3):
        if version != missing:
            published_checkpoint_path(tmp_path, version).touch()
    assert not launched.training_completed
    launched.wait(poll_interval=0)
    launched.wait(poll_interval=0)
    assert launched.training_completed is (missing is None)
    assert _orchestrator_kinds(tmp_path) == [KIND_SEGMENT_END]


@pytest.mark.parametrize("failed", ["exit", "forced"])
def test_training_with_all_publications_still_requires_clean_actors(tmp_path, monkeypatch, failed):
    _bound_polls(monkeypatch)
    run = _exited_run(tmp_path)
    run.training_target = (tmp_path, 1)
    for version in (0, 1):
        published_checkpoint_path(tmp_path, version).touch()
    if failed == "exit":
        run.actors[0].exitcode = 7
    else:
        run.actors[0] = _HeldProcess()
    run.wait(poll_interval=0, shutdown_grace=0)
    assert not run.training_completed
    expected = "child_failed" if failed == "exit" else "shutdown_forced"
    assert _orchestrator_kinds(tmp_path) == [expected, KIND_SEGMENT_END]


@pytest.mark.parametrize("role", ["learner", "actor"])
def test_failed_training_child_stops_siblings_and_preserves_failure(tmp_path, monkeypatch, role):
    _bound_polls(monkeypatch)
    run = _exited_run(tmp_path)
    run.training_target = (tmp_path, 1)
    for version in (0, 1):
        published_checkpoint_path(tmp_path, version).touch()
    failed = _ExitedProcess()
    failed.name, failed.exitcode = role, 7
    held = _HeldProcess()
    run.learner = failed if role == "learner" else _HeldProcess()
    run.actors = {0: held, 1: failed if role == "actor" else _HeldProcess()}
    run.wait(poll_interval=0, shutdown_grace=0)
    assert held.calls[0] == "terminate"
    assert not run.training_completed
    kinds = _orchestrator_kinds(tmp_path)
    assert "child_failed" in kinds and "shutdown_forced" in kinds
    assert KIND_SPIKE_STOP not in kinds
    assert kinds[-1] == KIND_SEGMENT_END


def test_wait_ends_a_spike_run_whose_learner_has_exited_below_the_target(tmp_path, monkeypatch):
    """Without its learner the run is not the loop the target bounds: stop, record no stop.

    The actors here are alive and would wait forever on a pacing file a
    departed learner left at hold.
    """
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [1, 1])
    actors = [_HeldProcess(), _HeldProcess()]
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors=dict(enumerate(actors)),
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
        spike_games=3,
    )
    launched.wait(poll_interval=0.0, shutdown_grace=1.0)

    assert [actor.calls[0] for actor in actors] == ["terminate", "terminate"]
    kinds = _orchestrator_kinds(tmp_path)
    assert KIND_SPIKE_STOP not in kinds
    assert kinds[-1] == KIND_SEGMENT_END


class _ExpiringProcess(_ExitedProcess):
    """A stand-in child that is alive for its first ``alive_for`` liveness reads."""

    def __init__(self, alive_for):
        self.alive_for = alive_for

    def is_alive(self):
        self.alive_for -= 1
        return self.alive_for >= 0


def test_actors_seeing_k_leave_the_learner_time_to_finish_its_marker(tmp_path, monkeypatch):
    polls = _bound_polls(monkeypatch)
    run = _exited_run(tmp_path)
    run.training_target = (tmp_path, 1)
    run.learner = _ExpiringProcess(3)
    for version in (0, 1):
        published_checkpoint_path(tmp_path, version).touch()

    run.wait(poll_interval=0)

    assert len(polls) == 3
    assert run.training_completed


@pytest.mark.parametrize("survivor", ["learner", "actor"])
def test_wait_without_a_spike_target_polls_until_the_last_process_has_exited(
    tmp_path, monkeypatch, survivor
):
    """With no target, neither side's exit ends the wait while the other is alive."""
    polls = _bound_polls(monkeypatch)
    learner = _ExpiringProcess(3) if survivor == "learner" else _ExitedProcess()
    actor = _ExpiringProcess(3) if survivor == "actor" else _ExitedProcess()
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=learner,
        actors={0: actor},
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
    )
    launched.wait(poll_interval=0.0)

    assert len(polls) == 3  # one per poll that still saw the survivor alive
    assert _orchestrator_kinds(tmp_path) == [KIND_SEGMENT_END]


class _FinishingProcess(_ExitedProcess):
    """An actor whose last game lands, and which exits, as its liveness is first read."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.finished = False

    def is_alive(self):
        if not self.finished:
            self.finished = True
            writer = EpochMetricsWriter(self.run_dir, "actor-1")
            writer.append(delta_record(SERIES_GAMES_COMPLETED, 1, timestamp=9.0))
        return False


def test_wait_records_a_target_reached_by_the_game_that_ended_the_last_actor(tmp_path, monkeypatch):
    """The total is read after the actors are seen gone, so it is the final one."""
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [1])  # 1 of 2 until the last game lands
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _ExitedProcess(), 1: _FinishingProcess(tmp_path)},
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
        spike_games=2,
    )
    launched.wait(poll_interval=0.0)

    records = list(iter_epoch_records(tmp_path, "orchestrator"))
    assert [rec["kind"] for rec in records] == [KIND_SPIKE_STOP, KIND_SEGMENT_END]
    assert (records[0]["target"], records[0]["games_completed"]) == (2, 2)


def test_wait_shuts_the_run_down_when_interrupted(tmp_path, monkeypatch):
    def interrupted(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(ipc.time, "sleep", interrupted)
    held = _HeldProcess()
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=held,
        actors={0: _ExitedProcess()},
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
    )
    launched.wait(poll_interval=0.0, shutdown_grace=1.0)  # returns: the interrupt is the stop

    assert held.calls[0] == "terminate"
    assert not held.is_alive()
    assert _orchestrator_kinds(tmp_path)[-1] == KIND_SEGMENT_END


@pytest.mark.parametrize("grace", [float("nan"), float("inf"), -1.0])
@pytest.mark.parametrize("method", ["wait", "shutdown"])
def test_a_grace_period_that_is_not_finite_and_non_negative_is_refused_before_any_signal(
    tmp_path, monkeypatch, method, grace
):
    polls = _bound_polls(monkeypatch)
    held = _HeldProcess()
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=held,
        actors={0: _ExitedProcess()},
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
    )
    with pytest.raises(ValueError, match="grace"):
        if method == "wait":
            launched.wait(poll_interval=0.0, shutdown_grace=grace)
        else:
            launched.shutdown(grace)
    assert polls == []  # refused before the first poll, not after the run's whole course
    assert held.calls == []  # nothing signaled, nothing killed
    assert not (tmp_path / "metrics").exists() or _orchestrator_kinds(tmp_path) == []


@pytest.mark.parametrize("spike_games", [0, -1])
def test_launch_run_refuses_a_non_positive_spike_target_before_starting_anything(
    tmp_path, spike_games
):
    run_config = _acceptance_run_config()
    launched = None
    try:
        with pytest.raises(ValueError, match="spike_games"):
            launched = launch_run(
                game_factory=_build_micro_game,
                run_config=run_config,
                self_play=run_config.self_play,
                run_id="refused",
                num_actors=1,
                shard_dir=tmp_path / "shards",
                ckpt_dir=tmp_path / "ckpt",
                run_dir=tmp_path / "run",
                run_seed=1,
                max_games_per_actor=1,  # were it accepted, the run would still end
                max_learner_steps=1,
                spike_games=spike_games,
            )
    finally:
        if launched is not None:  # accepted: the test fails, and leaves no process behind
            _kill_leftovers(launched.all_processes())
    assert not (tmp_path / "run").exists()  # no segment opened, no process started


# ==============================================================================
# 7. LaunchedRun.shutdown: every child gone before the GPU-hour segment closes
# ==============================================================================


def _lingering_child(ready_path, exit_path, linger):
    """A child that, once signaled, takes ``linger`` seconds to finish and exit.

    Stands in for an actor finishing its in-flight game. Module-level, so it
    is a valid spawn-context target.

    Args:
        ready_path: Touched once the signal handler is installed.
        exit_path: Written with ``time.time()`` as the child's last act.
        linger: Seconds of work left to do after the signal.
    """
    stop = ShutdownFlag().install()
    Path(ready_path).touch()
    deadline = time.monotonic() + 60.0  # never outlive a failed test
    while not stop() and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(linger)
    Path(exit_path).write_text(repr(time.time()))


def _stubborn_child(ready_path):
    """A child that ignores SIGTERM: only SIGKILL (or its own bound) ends it.

    Args:
        ready_path: Touched once SIGTERM is being ignored.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(ready_path).touch()
    time.sleep(60.0)  # never outlive a failed test


def _start_double(ctx, target, name, tmp_path, *args):
    """Start one child double and wait until it reports its handler installed."""
    ready = tmp_path / f"{name}.ready"
    process = ctx.Process(target=target, args=(str(ready), *args), name=name)
    process.start()
    assert _wait_until(ready.exists, timeout=60.0, interval=0.01), f"{name} never started"
    return process


class _LivenessSpyWriter(EpochMetricsWriter):
    """An orchestrator writer that notes which children are alive at each append."""

    def __init__(self, run_dir):
        super().__init__(run_dir, "orchestrator")
        self.processes = ()
        self.alive_at_append = []

    def append(self, record):
        alive = sorted(p.name for p in self.processes if p.is_alive())
        self.alive_at_append.append((record["kind"], alive))
        super().append(record)


def _launched_doubles(tmp_path, learner, actors):
    """Wrap already-started child doubles in a :class:`~core.ipc.LaunchedRun`."""
    writer = _LivenessSpyWriter(tmp_path / "run")
    launched = ipc.LaunchedRun(
        ctx=ipc.new_spawn_context(), learner=learner, actors=actors, metrics_writer=writer
    )
    writer.processes = launched.all_processes()
    return launched, writer


def _kill_leftovers(processes):
    """Never leave a child double behind, whatever the test concluded."""
    for process in processes:
        if process.is_alive():
            process.kill()
            process.join(10.0)


def test_spike_preserves_a_real_worker_failure_after_other_workers_finish(tmp_path):
    import sys

    worker = ipc.new_spawn_context().Process(target=sys.exit, args=(7,), name="actor-0")
    run = _exited_run(tmp_path, spike_games=3)
    run.actors[0] = worker
    _write_completed_games(tmp_path, [0, 3])
    worker.start()
    try:
        worker.join(30)
        assert worker.exitcode == 7
        run.wait(poll_interval=0)
        assert not run.spike_completed
        stop, failure, end = iter_epoch_records(tmp_path, "orchestrator")
        assert stop["kind"] == KIND_SPIKE_STOP and end["kind"] == KIND_SEGMENT_END
        assert failure == {
            "kind": "child_failed",
            "process": "actor-0",
            "pid": worker.pid,
            "exitcode": 7,
            "timestamp": failure["timestamp"],
        }
        assert stop["timestamp"] <= failure["timestamp"] <= end["timestamp"]
    finally:
        _kill_leftovers((worker,))


def test_shutdown_closes_the_segment_only_after_the_last_child_has_exited(tmp_path):
    ctx = ipc.new_spawn_context()
    last_exit = tmp_path / "actor-0.exit"
    learner = _start_double(ctx, _lingering_child, "learner", tmp_path, str(tmp_path / "l"), 0.0)
    actor = _start_double(ctx, _lingering_child, "actor-0", tmp_path, str(last_exit), 1.0)
    launched, writer = _launched_doubles(tmp_path, learner, {0: actor})
    try:
        launched.shutdown(timeout=60.0)

        assert [p.exitcode for p in launched.all_processes()] == [0, 0]  # nobody was killed
        (end,) = iter_epoch_records(tmp_path / "run", "orchestrator")
        assert end["kind"] == KIND_SEGMENT_END
        assert writer.alive_at_append == [(KIND_SEGMENT_END, [])]
        assert end["timestamp"] >= float(last_exit.read_text())  # after its in-flight work
    finally:
        _kill_leftovers(launched.all_processes())


def test_shutdown_escalates_a_child_that_outlives_the_grace_period_and_records_it(tmp_path):
    ctx = ipc.new_spawn_context()
    learner = _start_double(ctx, _lingering_child, "learner", tmp_path, str(tmp_path / "l"), 0.0)
    stubborn = _start_double(ctx, _stubborn_child, "actor-7", tmp_path)
    launched, writer = _launched_doubles(tmp_path, learner, {7: stubborn})
    try:
        started = time.monotonic()
        launched.shutdown(timeout=0.5)
        elapsed = time.monotonic() - started

        assert elapsed >= 0.5  # the grace period was given before escalating
        assert not any(p.is_alive() for p in launched.all_processes())  # returns with all gone
        assert learner.exitcode == 0
        assert stubborn.exitcode == -signal.SIGKILL
        forced, end = iter_epoch_records(tmp_path / "run", "orchestrator")
        assert forced == {
            "kind": KIND_SHUTDOWN_FORCED,
            "process": "actor-7",
            "pid": stubborn.pid,
            "timestamp": forced["timestamp"],
        }
        assert end["kind"] == KIND_SEGMENT_END
        assert forced["timestamp"] <= end["timestamp"]
        # Neither record was written while the stubborn child was still alive.
        assert writer.alive_at_append == [(KIND_SHUTDOWN_FORCED, []), (KIND_SEGMENT_END, [])]
    finally:
        _kill_leftovers(launched.all_processes())


def test_wait_gives_shutdown_its_grace_period_as_one_deadline(tmp_path, monkeypatch):
    _bound_polls(monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(ipc.time, "monotonic", lambda: clock[0])
    held = [_HeldProcess(clock, join_takes=3.0), _HeldProcess(clock, join_takes=3.0)]
    _write_completed_games(tmp_path, [1])
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors=dict(enumerate(held)),
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
        spike_games=1,
    )
    launched.wait(poll_interval=0.0, shutdown_grace=5.0)

    for process in held:
        terminate, _grace_join, kill, final_join = process.calls
        assert (terminate, kill, final_join) == ("terminate", "kill", ("join", None))
    # One deadline shared by all: the caller's grace for the first join, and only
    # what the first left of it for the second.
    assert [process.calls[1] for process in held] == [("join", 5.0), ("join", 2.0)]
    assert _orchestrator_kinds(tmp_path) == [
        KIND_SPIKE_STOP,
        KIND_SHUTDOWN_FORCED,
        KIND_SHUTDOWN_FORCED,
        KIND_SEGMENT_END,
    ]


class _FailingWriter(EpochMetricsWriter):
    """An orchestrator writer whose appends fail, as on a full disk."""

    def append(self, record):
        raise OSError(28, "No space left on device")


def test_shutdown_kills_every_survivor_before_a_record_write_can_fail(tmp_path):
    actors = [_HeldProcess(), _HeldProcess()]
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors=dict(enumerate(actors)),
        metrics_writer=_FailingWriter(tmp_path, "orchestrator"),
    )
    with pytest.raises(OSError, match="No space"):
        launched.shutdown(0.0)
    assert [actor.is_alive() for actor in actors] == [False, False]
    assert all(actor.calls[-1] == ("join", None) for actor in actors)  # each reaped


def test_a_second_wait_on_a_finished_spike_run_writes_nothing(tmp_path, monkeypatch):
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [3])
    launched = _exited_run(tmp_path, spike_games=3)
    launched.wait(poll_interval=0.0)
    launched.wait(poll_interval=0.0)
    launched.shutdown(0.0)
    assert _orchestrator_kinds(tmp_path) == [KIND_SPIKE_STOP, KIND_SEGMENT_END]


def test_a_torn_record_ending_an_earlier_epoch_does_not_abort_a_resumed_spike_run(
    tmp_path, monkeypatch
):
    """A crash mid-append leaves an unterminated last line; the resumed run reads past it."""
    _bound_polls(monkeypatch)
    old = EpochMetricsWriter(tmp_path, "actor-0")
    old.append(delta_record(SERIES_GAMES_COMPLETED, 1, timestamp=1.0))
    with open(old.path, "a", encoding="utf-8") as fh:
        fh.write('{"kind": "delta", "series": "games_')  # the crash cut this record short
    EpochMetricsWriter(tmp_path, "actor-0").append(
        delta_record(SERIES_GAMES_COMPLETED, 1, timestamp=2.0)
    )
    launched = _exited_run(tmp_path, spike_games=2)
    assert launched.games_completed() == 2
    launched.wait(poll_interval=0.0)
    assert _orchestrator_kinds(tmp_path) == [KIND_SPIKE_STOP, KIND_SEGMENT_END]


def test_a_malformed_complete_metrics_line_still_raises(tmp_path):
    writer = EpochMetricsWriter(tmp_path, "actor-0")
    with open(writer.path, "a", encoding="utf-8") as fh:
        fh.write("not json\n")
    writer.append(delta_record(SERIES_GAMES_COMPLETED, 1, timestamp=1.0))
    with pytest.raises(ValueError):
        list(iter_epoch_records(tmp_path, "actor-0"))


class _FlakyWriter(EpochMetricsWriter):
    """An orchestrator writer whose first ``shutdown_forced`` append fails, then recovers."""

    failed = False

    def append(self, record):
        if record["kind"] == KIND_SHUTDOWN_FORCED and not self.failed:
            self.failed = True
            raise OSError(28, "No space left on device")
        super().append(record)


def test_a_wait_retried_after_a_failed_shutdown_write_keeps_its_evidence(tmp_path, monkeypatch):
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [3])
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _HeldProcess()},
        metrics_writer=_FlakyWriter(tmp_path, "orchestrator"),
        spike_games=3,
    )
    with pytest.raises(OSError, match="No space"):
        launched.wait(poll_interval=0.0, shutdown_grace=0.0)
    launched.wait(poll_interval=0.0, shutdown_grace=0.0)  # the disk has recovered
    assert _orchestrator_kinds(tmp_path) == [
        KIND_SPIKE_STOP,
        KIND_SHUTDOWN_FORCED,
        KIND_SEGMENT_END,
    ]


class _ExitsBeforeTheKill(_HeldProcess):
    """A child that finishes cleanly just as the kill is sent."""

    def kill(self):
        self.calls.append("kill")
        self.alive = False
        self.exitcode = 0


def test_a_child_that_exits_cleanly_before_the_kill_is_not_recorded_as_forced(tmp_path):
    clean, killed = _ExitsBeforeTheKill(), _HeldProcess()
    clean.name, clean.pid = "actor-0", 1001
    killed.name, killed.pid = "actor-1", 1002
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: clean, 1: killed},
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
    )
    launched.shutdown(0.0)
    records = list(iter_epoch_records(tmp_path, "orchestrator"))
    assert [rec["kind"] for rec in records] == [KIND_SHUTDOWN_FORCED, KIND_SEGMENT_END]
    assert (records[0]["process"], records[0]["pid"]) == ("actor-1", 1002)


class _FailsOnceAt(EpochMetricsWriter):
    """A real-format writer whose first append of one record kind fails.

    Args:
        run_dir: The run directory.
        proc: The process name.
        kind: The record kind whose first append fails.
        how: ``"short_write"`` -- part of the line reaches the file, then
            ENOSPC; ``"fsync"`` -- the whole line reaches the file, then the
            fsync fails.
    """

    def __init__(self, run_dir, proc, kind, how):
        super().__init__(run_dir, proc)
        self.kind, self.how, self.failed = kind, how, False

    def append(self, record):
        if record["kind"] != self.kind or self.failed:
            return super().append(record)
        self.failed = True
        if self.how == "fsync":
            super().append(record)
            raise OSError(5, "Input/output error")
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write('{"kind": "shutdown_fo')
        raise OSError(28, "No space left on device")


@pytest.mark.parametrize("how", ["short_write", "fsync"])
def test_a_retried_shutdown_writes_each_record_exactly_once_in_a_readable_file(tmp_path, how):
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _HeldProcess()},
        metrics_writer=_FailsOnceAt(tmp_path, "orchestrator", KIND_SHUTDOWN_FORCED, how),
    )
    with pytest.raises(OSError):
        launched.shutdown(0.0)
    launched.shutdown(0.0)
    assert _orchestrator_kinds(tmp_path) == [KIND_SHUTDOWN_FORCED, KIND_SEGMENT_END]
    assert launched.metrics_writer.path.read_text().endswith("\n")


class _FinishesAGameWhenSignaled(_HeldProcess):
    """An actor that completes its in-flight game, then exits, once signaled."""

    def __init__(self, run_dir):
        super().__init__()
        self.run_dir = run_dir

    def terminate(self):
        self.calls.append("terminate")
        _write_completed_games(self.run_dir, [0, 1])  # a second writer: one more game
        self.alive = False
        self.exitcode = 0


def test_a_wait_retried_after_shutdown_began_does_not_judge_the_target_again(tmp_path, monkeypatch):
    """The learner's exit ended the run; a game landing during shutdown does not change that."""
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [1])
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _FinishesAGameWhenSignaled(tmp_path)},
        metrics_writer=_FailsOnceAt(tmp_path, "orchestrator", KIND_SEGMENT_END, "short_write"),
        spike_games=2,
    )
    with pytest.raises(OSError):
        launched.wait(poll_interval=0.0, shutdown_grace=0.0)
    assert launched.games_completed() == 2  # the target is met now, but did not stop the run
    launched.wait(poll_interval=0.0, shutdown_grace=0.0)
    assert _orchestrator_kinds(tmp_path) == [KIND_SEGMENT_END]


def test_two_identical_forced_records_are_both_written(tmp_path, monkeypatch):
    """Records equal in every field (one clock tick, one name and pid) are still distinct."""
    import core.observability as observability

    monkeypatch.setattr(observability.time, "time", lambda: 1234.5)
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _HeldProcess(), 1: _HeldProcess()},  # same name and pid
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
    )
    launched.shutdown(0.0)
    assert _orchestrator_kinds(tmp_path) == [
        KIND_SHUTDOWN_FORCED,
        KIND_SHUTDOWN_FORCED,
        KIND_SEGMENT_END,
    ]


def test_a_spike_stop_whose_write_failed_is_written_before_the_segment_closes(
    tmp_path, monkeypatch
):
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [3])
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _HeldProcess()},
        metrics_writer=_FailsOnceAt(tmp_path, "orchestrator", KIND_SPIKE_STOP, "short_write"),
        spike_games=3,
    )
    with pytest.raises(OSError):
        launched.wait(poll_interval=0.0, shutdown_grace=0.0)
    launched.wait(poll_interval=0.0, shutdown_grace=0.0)
    assert _orchestrator_kinds(tmp_path) == [
        KIND_SPIKE_STOP,
        KIND_SHUTDOWN_FORCED,
        KIND_SEGMENT_END,
    ]


class _FsyncFailsOnceAt(EpochMetricsWriter):
    """A writer whose first append of ``kind`` writes the whole line, then fails to sync it."""

    def __init__(self, run_dir, proc, kind):
        super().__init__(run_dir, proc)
        self.kind, self.failed, self.syncs = kind, False, 0

    def append(self, record):
        if record["kind"] != self.kind or self.failed:
            return super().append(record)
        self.failed = True
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
        raise OSError(5, "Input/output error")

    def sync(self):
        self.syncs += 1
        super().sync()


def test_a_retry_syncs_a_last_record_whose_own_fsync_failed(tmp_path):
    writer = _FsyncFailsOnceAt(tmp_path, "orchestrator", KIND_SEGMENT_END)
    launched = ipc.LaunchedRun(
        ctx=None, learner=_ExitedProcess(), actors={0: _ExitedProcess()}, metrics_writer=writer
    )
    with pytest.raises(OSError):
        launched.shutdown(0.0)
    launched.shutdown(0.0)
    assert writer.syncs == 1  # the line was there, unconfirmed: synced, not rewritten
    assert _orchestrator_kinds(tmp_path) == [KIND_SEGMENT_END]


def test_an_interrupt_after_the_spike_stop_append_does_not_duplicate_it(tmp_path, monkeypatch):
    """Ctrl-C lands after the marker is durable and before the caller records that."""
    _bound_polls(monkeypatch)
    _write_completed_games(tmp_path, [3])
    launched = ipc.LaunchedRun(
        ctx=None,
        learner=_ExitedProcess(),
        actors={0: _HeldProcess()},
        metrics_writer=EpochMetricsWriter(tmp_path, "orchestrator"),
        spike_games=3,
    )
    append_once, fired = launched._append_once, []

    def interrupted_after(record):
        append_once(record)
        if record["kind"] == KIND_SPIKE_STOP and not fired:
            fired.append(True)
            raise KeyboardInterrupt

    launched._append_once = interrupted_after
    launched.wait(poll_interval=0.0, shutdown_grace=0.0)  # wait absorbs the interrupt
    assert _orchestrator_kinds(tmp_path) == [
        KIND_SPIKE_STOP,
        KIND_SHUTDOWN_FORCED,
        KIND_SEGMENT_END,
    ]
