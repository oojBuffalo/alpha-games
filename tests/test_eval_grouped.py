"""Real spawned pair loops, execution records and liveness matching."""

import hashlib
import json
import multiprocessing
import os
from dataclasses import replace

import pytest
import torch

from core import eval_run as ev
from core.eval_store import GameRecordSnapshot, PairRecord, read_cell
from core.seeding import derive_seed
from tests.test_eval_orchestrator import (
    _UNIT_COUNTS,
    FAST_PROFILE,
    GAME,
    _build_watched_run,
    _cell_bytes,
    _eval_config,
    _fast_worker_setup,
    _throughput_windows,
)


def _watch(root, execution, setup=_fast_worker_setup):
    return ev.run_watch_loop(
        root,
        _eval_config(root),
        FAST_PROFILE,
        GAME,
        execution=execution,
        worker_setup=setup,
        single_pass=True,
    )


@pytest.mark.parametrize("value", [0, False, 1.0, -1, None])
def test_invalid_pair_concurrency_is_rejected(value):
    with pytest.raises(ValueError, match="pairs_per_worker"):
        ev.EvalExecution(pairs_per_worker=value)


def test_grouped_cells_preserve_serial_order_and_load_only_active_members(tmp_path, monkeypatch):
    a, b = tmp_path / "serial", tmp_path / "grouped"
    for root in (a, b):
        _build_watched_run(root, k_total=4)
    result = _watch(a, ev.EvalExecution(torch_threads=1))
    execution = ev.EvalExecution(workers=2, torch_threads=1, pairs_per_worker=3)
    before = torch.get_num_threads()
    history = []
    original = ev.load_frozen_batch
    active = set()

    def track(*args, **kwargs):
        model = original(*args, **kwargs)
        assert model.version not in active
        active.add(model.version)
        history.append((model.version, sorted(active)))
        close = model.close

        def release():
            active.remove(model.version)
            close()

        model.close = release
        return model

    monkeypatch.setattr(ev, "load_frozen_batch", track)
    grouped = _watch(b, execution)
    assert torch.get_num_threads() == before
    assert grouped.completed_members == result.completed_members == (1, 2, 3, 4)
    assert grouped.pairs_played == result.pairs_played
    assert _cell_bytes(a) == _cell_bytes(b)
    assert ev.read_eval_execution(b)["pairs_per_worker"] == 3
    assert not active and [v for v, m in history if len(m) == 1] == [1, 2, 3, 4]
    assert max(len(m) for v, m in history) <= 4
    assert _watch(b, ev.EvalExecution()).pairs_played == 0
    assert "pairs_per_worker" not in ev.read_eval_execution(b)


def test_interrupted_group_can_resume_under_a_different_lane_count(tmp_path, monkeypatch):
    a, b = tmp_path / "control", tmp_path / "partial"
    for root in (a, b):
        _build_watched_run(root, k_total=2)
    ordinary = _watch(a, ev.EvalExecution())
    before = {p.pid for p in multiprocessing.active_children()}
    original = ev.append_pair_record
    calls = 0

    def fail(path, record):
        nonlocal calls
        if calls == 3:
            raise RuntimeError("interrupt grouped play")
        original(path, record)
        calls += 1

    with monkeypatch.context() as ctx:
        ctx.setattr(ev, "append_pair_record", fail)
        with pytest.raises(RuntimeError, match="interrupt grouped play"):
            _watch(b, ev.EvalExecution(workers=2, torch_threads=1, pairs_per_worker=4))
    assert {p.pid for p in multiprocessing.active_children()} <= before
    resumed = _watch(b, ev.EvalExecution(workers=1, torch_threads=1, pairs_per_worker=2))
    assert resumed.pairs_played + calls == ordinary.pairs_played
    assert _cell_bytes(a) == _cell_bytes(b)


def _child_fails():
    if multiprocessing.parent_process() is not None:
        raise RuntimeError("intentional child setup failure")
    return _fast_worker_setup()


def _child_exits():
    if multiprocessing.parent_process() is not None:
        os._exit(9)
    return _fast_worker_setup()


@pytest.mark.parametrize("setup", [_child_fails, _child_exits])
def test_worker_loss_fails_without_orphans_or_scored_pairs(tmp_path, setup):
    _build_watched_run(tmp_path, k_total=2)
    before = {p.pid for p in multiprocessing.active_children()}
    with pytest.raises(ev.EvalWorkerError):
        _watch(tmp_path, ev.EvalExecution(workers=2, torch_threads=1, pairs_per_worker=2), setup)
    assert {p.pid for p in multiprocessing.active_children()} <= before
    assert not list((tmp_path / "eval" / "cells").glob("*.jsonl"))


def _sample_records():
    games = (GameRecordSnapshot(plies=9, opening=3), GameRecordSnapshot(plies=8, opening=5))
    return [
        (cell, PairRecord(index, derive_seed(ev.cell_seed(42, cell), "pair", index), 1.5, games))
        for cell in ("rung6-v1-2|random", "rung7-v1-2|random")
        for index in (0, 1)
    ]


def test_benchmark_record_hash_uses_every_pair_in_cell_and_absolute_index_order():
    sample = _sample_records()
    cells = [sample[2][0], sample[0][0]]
    expected = [
        [
            cell,
            r.pair_index,
            {
                "pair_index": r.pair_index,
                "pair_seed": r.pair_seed,
                "score_a": 1.5,
                "games": [{"opening": 3, "plies": 9}, {"opening": 5, "plies": 8}],
            },
        ]
        for cell, r in sample
    ]
    encoded = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
    digest = ev._bench_records_sha256(sample[::-1], cells, 2, 42)
    assert digest == hashlib.sha256(encoded).hexdigest()
    cell, last = sample[-1]
    first, other = last.games
    for changed in (
        replace(last, score_a=1.0),
        replace(last, games=(replace(first, plies=10), other)),
        replace(last, games=(first, replace(other, opening=6))),
        replace(last, games=(other, first)),
    ):
        mutated = [*sample[:-1], (cell, changed)]
        assert ev._bench_records_sha256(mutated, cells, 2, 42) != digest


def test_benchmark_rejects_missing_duplicate_unrequested_or_wrongly_seeded_results():
    sample = _sample_records()
    cell, last = sample[-1]
    cells = [sample[0][0], cell]
    for invalid in (
        sample[:-1],
        [*sample, sample[0]],
        [*sample[:-1], sample[0]],
        [*sample[:-1], ("rung5-v1-2|random", last)],
        [*sample[:-1], (cell, replace(last, pair_index=2))],
        [*sample[:-1], (cell, replace(last, pair_seed=last.pair_seed + 1))],
    ):
        with pytest.raises(ev.EvalWorkerError, match="benchmark"):
            ev._bench_records_sha256(invalid, cells, 2, 42)


def test_grouped_bench_keeps_every_pair_and_writes_no_evaluation(tmp_path):
    _build_watched_run(tmp_path, k_total=2)
    config = _eval_config(tmp_path, pairs_per_cell=3)
    plain = ev.bench_candidate(tmp_path, config, FAST_PROFILE, GAME, n_pairs=2)
    sample = ev.bench_candidate(
        tmp_path,
        config,
        FAST_PROFILE,
        GAME,
        n_pairs=2,
        execution=ev.EvalExecution(workers=1, torch_threads=1, pairs_per_worker=3),
        worker_setup=_fast_worker_setup,
    )
    assert sample.games_played == plain.games_played == sample.cells_benched * 4
    assert sample.pairs_per_worker == sample.to_dict()["pairs_per_worker"] == 3
    digest = sample.to_dict()["pair_records_sha256"]
    assert digest == sample.pair_records_sha256 == plain.pair_records_sha256
    assert len(bytes.fromhex(digest)) == 32
    assert (sample.workers, sample.torch_threads) == (1, 1)
    assert not (tmp_path / "eval").exists()


@pytest.mark.parametrize(
    ("recorded", "launched", "agrees"),
    [
        (None, None, True),
        (None, 1, True),
        (1, None, True),
        (None, 4, False),
        (4, None, False),
        (4, 3, False),
        (4, 4, True),
        (1, True, False),
    ],
)
def test_grouped_execution_must_match_on_arm(recorded, launched, agrees):
    windows = _throughput_windows(120)
    if recorded is not None:
        windows["harness_on"]["eval_pairs_per_worker"] = recorded
    execution = {"device": "cpu", "workers": 1, "torch_threads": 6}
    if launched is not None:
        execution["pairs_per_worker"] = launched
    report = ev.compare_liveness_throughput(
        windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS, eval_execution=execution
    )
    if agrees:
        assert report["throughput_breached"] is True
    else:
        assert report["throughput_breached"] is None
        assert report["throughput_reason"].startswith("insufficient_data")


@pytest.mark.parametrize("invalid", [True, 0, None, -1, 1.5])
def test_bad_on_count_is_invalid_evidence(invalid):
    windows = _throughput_windows()
    windows["harness_on"]["eval_pairs_per_worker"] = invalid
    with pytest.raises(ValueError, match="pairs_per_worker"):
        ev.compare_liveness_throughput(windows, eval_device="cpu", throughput_counts=_UNIT_COUNTS)


def test_grouped_even_with_one_worker_requires_setup(tmp_path):
    _build_watched_run(tmp_path, k_total=1)
    with pytest.raises(ValueError, match="picklable worker_setup"):
        ev.bench_candidate(
            tmp_path,
            _eval_config(tmp_path),
            FAST_PROFILE,
            GAME,
            n_pairs=1,
            execution=ev.EvalExecution(pairs_per_worker=2),
        )


def test_wrong_member_is_rejected_in_both_roles(tmp_path):
    from core.checkpoint import CheckpointFormatError

    _build_watched_run(tmp_path, k_total=2)
    path = ev.checkpoint_dir(tmp_path)
    ev.published_checkpoint_path(path, 1).write_bytes(
        ev.published_checkpoint_path(path, 2).read_bytes()
    )
    for historical in (True, False):
        with pytest.raises(CheckpointFormatError, match="expected version 1"):
            ev.load_frozen_batch(1, historical, ckpt_dir=path, game=GAME, device="cpu")


def test_parent_failure_aborts_pending_inference_and_releases_workers(tmp_path, monkeypatch):
    from core.eval_inference import FrozenBatch

    _build_watched_run(tmp_path, k_total=1)
    before = {p.pid for p in multiprocessing.active_children()}
    original = FrozenBatch.submit
    pending = []

    def fail(self, requests, slot):
        pending.append(original(self, requests, slot))
        raise RuntimeError("after dispatch")

    monkeypatch.setattr(FrozenBatch, "submit", fail)
    with pytest.raises(RuntimeError, match="after dispatch"):
        _watch(tmp_path, ev.EvalExecution(workers=1, torch_threads=1, pairs_per_worker=3))
    assert {p.pid for p in multiprocessing.active_children()} <= before
    # Poll setup writes resumable headers before any pair can complete.
    files = list((tmp_path / "eval" / "cells").glob("*.jsonl"))
    assert files and all(not read_cell(path)[1] for path in files)
    assert len(pending) == 1
    with pytest.raises(RuntimeError):
        pending[0]()


@pytest.mark.parametrize("bench", [True, False])
def test_cli_carries_grouping_to_both_execution_paths(monkeypatch, bench):
    from scripts import run_eval

    seen = []

    def capture(path, *, execution, **kwargs):
        seen.append(execution)
        raise ValueError("stop before loading inputs")

    monkeypatch.setattr(run_eval, "cmd_bench" if bench else "cmd_launch", capture)
    args = ["unused.json", "--pairs-per-worker", "8", "--workers", "3", "--torch-threads", "1"]
    assert run_eval.main(args + (["--bench"] if bench else [])) == 1
    assert seen == [ev.EvalExecution(workers=3, torch_threads=1, pairs_per_worker=8)]


@pytest.mark.parametrize("value", ["0", "-1", "1.0"])
def test_cli_rejects_invalid_group_size(value):
    from scripts import run_eval

    with pytest.raises(SystemExit, match="2"):
        run_eval.main(["unused.json", "--pairs-per-worker", value])
