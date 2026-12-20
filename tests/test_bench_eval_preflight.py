"""Matched preflight measurements over independent, durable metrics streams."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event, local
from types import SimpleNamespace

import pytest

from core.metrics import EpochMetricsWriter, epoch_metrics_path
from core.observability import delta_record, total_record
from core.replay_window import ReplayWindow
from core.run_identity import compute_config_hash
from scripts import bench_eval_preflight as bench
from tests.test_m5_acceptance import TTT, make_run


def _segment(target=4):
    return [
        {"kind": "segment_start", "timestamp": 0},
        {"kind": "spike_stop", "target": target, "games_completed": target, "timestamp": 18},
        {"kind": "segment_end", "timestamp": 19},
    ]


def _metrics(root, stamps=(4.0, 5.0, 6.0, 7.0)):
    actors = [EpochMetricsWriter(root, f"actor-{i}") for i in range(2)]
    learner = EpochMetricsWriter(root, "learner")
    for i, stamp in enumerate(stamps):
        actors[i % 2].append_many([delta_record("games_completed", 1, timestamp=stamp)])
        learner.append(total_record("learner_step", 20 + i, timestamp=3.5 + i))
    return [epoch_metrics_path(root, name, 0) for name in ("actor-0", "actor-1", "learner")]


def test_observer_retries_a_partial_line_and_captures_the_step_at_detection(tmp_path, monkeypatch):
    actors = [EpochMetricsWriter(tmp_path, "actor-0")]
    learner = EpochMetricsWriter(tmp_path, "learner")
    actor = epoch_metrics_path(tmp_path, "actor-0", 0)
    steps = epoch_metrics_path(tmp_path, "learner", 0)
    actors[0].append_many([delta_record("games_completed", 1, timestamp=10)])
    learner.append(total_record("learner_step", 14, timestamp=9))
    with actor.open("ab") as f:
        f.write(b'[{"kind":"delta","series":"games_completed","value":1')
    times = iter((100.5, 106.0))
    walls = iter((10.004, 15.001))
    monkeypatch.setattr(bench, "monotonic", lambda: next(times))
    monkeypatch.setattr(bench, "time", lambda: next(walls))

    class Finish:
        def wait(self, _timeout):
            learner.append(total_record("learner_step", 15, timestamp=14))
            with actor.open("ab") as f:
                f.write(b',"timestamp":15}]\n')
            return False

    result = bench.observe([actor], steps, 16, 1, 1, Finish())
    assert result["start_completed_games"] == 17 and result["end_completed_games"] == 18
    assert result["start_learner_steps"] == 14 and result["end_learner_steps"] == 15
    assert result["end_monotonic"] - result["start_monotonic"] == 5.5
    bench.reconcile(
        [actor], steps, 1, 1, result, {"restored_games": 16, "restored_steps": 13}, _segment(18)
    )


def test_short_arm_never_yields_a_window(tmp_path):
    done = Event()
    done.set()
    with pytest.raises(ValueError, match="incomplete"):
        bench.observe([tmp_path / "missing"], tmp_path / "missing", 16, 50, 200, done)


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"start_actor_timestamp": 4.0}, "resumed game 1, expected game 2"),
        ({"end_actor_timestamp": 7.5}, "timestamp 7.5 is absent"),
        ({"end_learner_steps": 22}, "learner step 22, expected 23"),
        ({"start_detection_seconds": -0.01}, "detection delay -0.01"),
        ({"end_detection_seconds": 0.1}, "detection delay 0.1"),
        ({"start_completed_games": 1}, "completed games 1, expected 2"),
        ({"end_monotonic": 1.0}, "positive elapsed time"),
    ],
)
def test_reconciliation_checks_both_actor_streams_and_the_learner(tmp_path, change, expected):
    a, b, steps = _metrics(tmp_path)
    marks = {
        "start_monotonic": 1.0,
        "end_monotonic": 3.0,
        "start_completed_games": 2,
        "end_completed_games": 4,
        "start_actor_timestamp": 5.0,
        "start_learner_steps": 21,
        "start_detection_seconds": 0.004,
        "end_actor_timestamp": 7.0,
        "end_learner_steps": 23,
        "end_detection_seconds": 0.002,
    }
    snapshot = {"restored_games": 0, "restored_steps": 19}
    bench.reconcile([a, b], steps, 2, 2, marks, snapshot, _segment())
    with pytest.raises(ValueError) as exc:
        bench.reconcile([a, b], steps, 2, 2, marks | change, snapshot, _segment())
    assert expected in str(exc.value)
    if "end_monotonic" not in change:
        assert "repeat the full pair" in str(exc.value)


def test_wrong_timestamp_reports_tied_games_and_the_step_with_a_restore(tmp_path):
    # Game 1 and game 2 have the same stamp. The start belongs to game 3.
    a, b, steps = _metrics(tmp_path, stamps=(4.0, 4.0, 6.0, 7.0))
    marks = {
        "start_completed_games": 22,
        "start_actor_timestamp": 4.0,
        "start_learner_steps": 22,
        "start_detection_seconds": 0.005,
    }
    snapshot = {"restored_games": 19, "restored_steps": 19}
    with pytest.raises(ValueError) as exc:
        bench.reconcile([a, b], steps, 3, 1, marks, snapshot, _segment(23))
    detail = str(exc.value)
    assert "unverified start boundary" in detail
    assert "resumed games 1–2, expected game 3" in detail
    assert "learner step 22, expected 20" in detail
    assert "completed games" not in detail


def test_digest_covers_replay_bytes_and_refuses_links(tmp_path):
    root = tmp_path / "seed"
    shard = root / "shards" / "shard.npz"
    shard.parent.mkdir(parents=True)
    shard.write_bytes(b"one")
    before = bench.fingerprint(root)
    shard.write_bytes(b"two")
    assert bench.fingerprint(root) != before
    (root / "other").symlink_to(shard)
    with pytest.raises(ValueError, match="symlink"):
        bench.fingerprint(root)


def test_benchmark_must_cover_the_window_even_if_overhead_was_at_one_end():
    window = {"start_monotonic": 11.0, "end_monotonic": 21.0}
    active = {"call_start": 10.0, "call_end": 22.0, "elapsed_seconds": 11.0}
    bench.check_coverage(window, active)
    with pytest.raises(ValueError, match="cover"):
        bench.check_coverage(window, active | {"elapsed_seconds": 10.99})


def test_poll_merges_concurrent_actor_flushes_and_excludes_later_steps(tmp_path, monkeypatch):
    a, b, steps = _metrics(tmp_path)
    # Actor 0 has games 1 and 3. Actor 1 has games 2 and 4. The learner
    # has already flushed step 23 by the time the observer reads game 2.
    wall = iter((5.002, 7.004))
    mono = iter((100.0, 102.0))
    monkeypatch.setattr(bench, "time", lambda: next(wall))
    monkeypatch.setattr(bench, "monotonic", lambda: next(mono))
    marks = bench.observe([b, a], steps, 0, 2, 2, Event())
    assert marks["start_actor_timestamp"] == 5.0
    assert marks["start_learner_steps"] == 21
    assert marks["end_actor_timestamp"] == 7.0
    assert marks["end_learner_steps"] == 23
    snapshot = {"restored_games": 0, "restored_steps": 19}
    bench.reconcile([a, b], steps, 2, 2, marks, snapshot, _segment())
    with pytest.raises(ValueError, match="restored step"):
        bench.reconcile([a, b], steps, 2, 2, marks, snapshot | {"restored_steps": 20}, _segment())
    with pytest.raises(ValueError, match="bounded stop"):
        bench.reconcile([a, b], steps, 2, 2, marks, snapshot, _segment(3))
    with pytest.raises(ValueError, match="segment"):
        bench.reconcile([a, b], steps, 2, 2, marks, snapshot, _segment()[:-1])


@pytest.fixture
def pair(tmp_path, monkeypatch):
    """Exercise the live file formats, copy, resume, bench and verdict plumbing without CUDA."""
    seed, reference, output = (tmp_path / name for name in ("seed", "reference", "trial"))
    cfg = bench.load_launch_config(bench.CONFIG)
    make_run(seed, games=12)
    (seed / "config.json").write_text(json.dumps(cfg.to_dict()))
    replay = ReplayWindow(seed / "shards", TTT)
    replay.rescan()
    (seed / "checkpoints" / "resume.pt").write_bytes(b"restore")
    (reference / "checkpoints").mkdir(parents=True)
    for name in ("run_record.json", "config.json"):
        (reference / name).write_bytes((seed / name).read_bytes())
    for v in (1, 2):
        (reference / "checkpoints" / f"ckpt-{v}.pt").write_text(str(v))
    bundle = SimpleNamespace(
        artifact_kind="resume",
        learner_step=5,
        optimizer_state_dict={"state": {"t": 5}},
        scaler_state_dict={"scale": 1},
    )
    monkeypatch.setattr(bench, "select_resume_bundle", lambda *args: bundle)
    monkeypatch.setattr(bench, "require_gpu", lambda: "test")
    monkeypatch.setattr(bench, "ProcessPoolExecutor", lambda n, **kwargs: ThreadPoolExecutor(n))
    settings = SimpleNamespace(
        bench_end=460,
        elapsed=240,
        on_duration=100,
        amp=1,
        device="cuda",
        change=None,
        concurrency=None,
        last_update=None,
        stop_stamp=251,
        late_game=None,
        observed_start=50,
        game_stamps={},
        step_stamps={},
    )
    execution = bench.EvalExecution(workers=4, torch_threads=2)
    calls = []

    def resume(config, root, *, spike_games):
        assert config == root / "config.json" and spike_games == 262
        assert bench.fingerprint(root) == bench.fingerprint(seed)
        assert root.parent.name == ("harness_off", "harness_on")[len(calls)]
        calls.append(root)
        driver = EpochMetricsWriter(root, "orchestrator")
        driver.append(next(bench.iter_epoch_records(seed, "orchestrator")))
        learner = EpochMetricsWriter(root, "learner")
        learner.append({"series": "learner_amp_active", "value": 1, "timestamp": 1})
        for step in range(6, 31):
            stamp = settings.step_stamps.get(step, (step - 5) * 10 - 1)
            learner.append(total_record("learner_step", step, timestamp=stamp))
        if root.parent.name == "harness_on" and settings.last_update is not None:
            learner.append(total_record("learner_step", 31, timestamp=settings.last_update))
        actors = [EpochMetricsWriter(root, f"actor-{i}") for i in range(4)]
        for writer in actors:
            writer.append({"series": "actor_amp_active", "value": settings.amp, "timestamp": 1})
        for i in range(250):
            stamp = settings.game_stamps.get(i + 1, i + 1)
            actors[i % 4].append_many([delta_record("games_completed", 1, timestamp=stamp)])
        if root.parent.name == "harness_on" and settings.late_game is not None:
            actors[2].append_many(
                [delta_record("games_completed", 1, timestamp=settings.late_game)]
            )
        driver.append(
            {
                "kind": "spike_stop",
                "timestamp": settings.stop_stamp,
                "target": spike_games,
                "games_completed": spike_games,
            }
        )
        driver.append({"kind": "segment_end", "timestamp": 252})
        (root / "checkpoints" / "resume.pt").write_text("advanced")
        if settings.change:
            settings.change(root)
        return SimpleNamespace(spike_completed=True)

    def observer(actors, learner, base, warmup, count, done):
        assert (base, warmup, count) == (12, 50, 200) and learner.name == "learner-1.jsonl"
        active = learner.parents[2].name == "harness_on"
        return dict(
            start_actor_timestamp=settings.observed_start if active else 50,
            end_actor_timestamp=250,
            start_detection_seconds=0.005,
            end_detection_seconds=0.005,
            start_completed_games=62,
            end_completed_games=262,
            start_learner_steps=10,
            end_learner_steps=30,
            start_monotonic=300 if active else 100,
            end_monotonic=300 + settings.on_duration if active else 200,
        )

    def play(path, *, execution, n_pairs):
        cfg = bench.load_eval_config(path)
        assert cfg.run_dir == str(reference.resolve()) and cfg.production_schedule and n_pairs == 4
        return SimpleNamespace(
            to_dict=lambda: dict(
                candidate_version=2,
                eval_sims=512,
                device=settings.device,
                workers=execution.workers,
                torch_threads=execution.torch_threads,
                pairs_per_worker=execution.pairs_per_worker
                if settings.concurrency is None
                else settings.concurrency,
                pairs_per_cell=24,
                bench_pairs_per_cell=n_pairs,
                cells_benched=13,
                games_played=104,
                elapsed_seconds=settings.elapsed,
            )
        )

    ticks = iter([210, None])
    monkeypatch.setattr(bench, "monotonic", lambda: next(ticks) or settings.bench_end)
    monkeypatch.setattr(bench, "cmd_resume", resume)
    monkeypatch.setattr(bench, "observe", observer)
    monkeypatch.setattr(bench, "cmd_bench", play)
    return SimpleNamespace(
        seed=seed,
        reference=reference,
        output=output,
        settings=settings,
        calls=calls,
        bundle=bundle,
        run=lambda **kwargs: bench.run(seed, reference, output, "cuda", execution, 4, **kwargs),
    )


@pytest.mark.parametrize("proc", ["actor-0", "learner"])
def test_seed_identifies_child_outside_segment_before_starting_either_arm(pair, proc):
    from core.observability import gauge_record

    EpochMetricsWriter(pair.seed, proc).append(gauge_record("diagnostic", 1, timestamp=108.625))
    with pytest.raises(ValueError, match=rf"{proc}.*108\.625 outside segment \[0, 108\]"):
        pair.run()
    assert not pair.calls and not pair.output.exists()


def test_seed_rejects_decreasing_game_times_but_allows_ties(pair):
    path = epoch_metrics_path(pair.seed, "actor-0", 0)
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for stamp in (10, 9):
        for record in rows[2]:
            record["timestamp"] = stamp
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if stamp == 10:
            assert bench.identify_seed(pair.seed)[2]["restored_games"] == 12
        else:
            with pytest.raises(
                ValueError, match="actor-0 games_completed record 2 at 9 precedes 10"
            ):
                pair.run()
    assert not pair.calls and not pair.output.exists()


@pytest.mark.parametrize("seconds,breached", [(100, False), (125, True)])
def test_both_arms_restore_the_seed_and_preserve_valid_breaches(pair, seconds, breached):
    original = bench.fingerprint(pair.seed), bench.fingerprint(pair.reference)
    pair.settings.on_duration = seconds
    result = pair.run()
    assert result["throughput_breached"] is breached
    assert result["throughput_degradation"] == pytest.approx(1 - 100 / seconds)
    assert len(pair.calls) == 2
    assert json.loads((pair.output / "active.json").read_text())["games_played"] == 104
    assert original == (bench.fingerprint(pair.seed), bench.fingerprint(pair.reference))
    assert not (pair.reference / "eval").exists()
    assert json.loads((pair.output / "verdict.json").read_text()) == result
    windows = json.loads((pair.output / "windows.json").read_text())
    assert windows == result["throughput_windows"]
    off, on = windows["harness_off"], windows["harness_on"]
    assert off["restored_checkpoint"]["sha256"] == original[0]
    assert on["config_identity"] == compute_config_hash(bench.load_launch_config(bench.CONFIG))
    assert on["eval_checkpoint"]["member"] == 2 and on["eval_games"] == 104
    assert not off["eval_active"] and on["eval_active"]
    assert on["eval_pairs_per_worker"] == 1
    with pytest.raises(ValueError, match="new trial"):
        pair.run()


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("amp", 0, "missing active AMP"),
        ("elapsed", 100, "cover ON"),
        ("late_game", 252.081, r"harness_on.*resumed game 251.*252\.081.*outside.*segment.*252"),
        (
            "observed_start",
            48,
            r"harness_on.*game 48, expected game 50.*learner step 10, expected 9",
        ),
        ("last_update", 252.181, r"learner step 31.*252\.181.*outside.*segment.*252"),
        ("device", "cpu", "requested execution"),
        ("concurrency", True, "requested execution"),
        ("concurrency", 2, "requested execution"),
    ],
)
def test_invalid_trial_cannot_publish_evidence(pair, key, value, message):
    setattr(pair.settings, key, value)
    with pytest.raises(ValueError, match=message):
        pair.run()
    assert len(pair.calls) == (1 if key == "amp" else 2)
    assert (pair.output / "harness_off" / "observed.json").is_file()
    assert not (pair.output / "windows.json").exists()
    assert not (pair.output / "verdict.json").exists()


@pytest.mark.parametrize(
    "stream,stamps,expected",
    [
        ("game_stamps", {65: 69, 69: 65}, r"actor-0.*game 18.*65.*before.*69"),
        ("step_stamps", {12: 79, 13: 69}, r"learner.*step 13.*69.*before.*79"),
    ],
)
def test_backwards_clock_inside_one_process_invalidates_the_pair(pair, stream, stamps, expected):
    # Swapping two timestamps preserves both boundaries and all counters.
    setattr(pair.settings, stream, stamps)
    with pytest.raises(ValueError, match=rf"harness_off.*{expected}.*repeat both arms"):
        pair.run()
    assert len(pair.calls) == 1
    assert (pair.output / "harness_off" / "observed.json").is_file()
    assert not (pair.output / "windows.json").exists()
    assert not (pair.output / "verdict.json").exists()


def test_equal_timestamps_and_overlapping_streams_remain_valid(pair):
    pair.settings.game_stamps = {69: 65}
    pair.settings.step_stamps = {13: 69}
    assert pair.run()["throughput_breached"] is False


def test_final_step_at_segment_end_keeps_the_observed_counter(pair):
    # The worker can finish another update during the bounded stop. Validation
    # includes this update, but the measured window still ends at game 262.
    pair.settings.last_update = 252
    result = pair.run()
    assert result["throughput_windows"]["harness_on"]["end_learner_steps"] == 30


@pytest.mark.parametrize(
    "proc,series,patch,reason",
    [
        ("actor-0", "games_completed", {"kind": "gauge"}, "game 1"),
        ("actor-0", "games_completed", {"value": 2}, "game 1"),
        ("actor-0", "games_completed", {"value": True}, "game 1"),
        ("actor-0", "games_completed", {"timestamp": True}, "actor-0.*timestamp"),
        ("learner", "learner_step", {"kind": "delta"}, "step 6"),
        ("learner", "learner_step", {"timestamp": False}, "learner.*timestamp"),
        ("orchestrator", "spike_stop", {"timestamp": 249.9}, "262.*261.*stop"),
        ("orchestrator", "spike_stop", {"games_completed": 262.0}, "bounded stop"),
        ("orchestrator", "segment_start", {"timestamp": False}, "segment_start.*timestamp"),
        ("orchestrator", "segment_end", {"timestamp": float("inf")}, "segment_end.*timestamp"),
    ],
)
def test_impossible_resumed_progress_cannot_publish_a_pass(pair, proc, series, patch, reason):
    def change(root):
        path = epoch_metrics_path(root, proc, 1)
        lines = [json.loads(line) for line in path.read_bytes().splitlines()]
        for line in lines:
            row = line[0] if isinstance(line, list) else line
            if row.get("series", row.get("kind")) == series:
                row.update(patch)
                break
        else:
            pytest.fail(f"missing {series} in {proc}")
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))

    pair.settings.change = change
    with pytest.raises(ValueError, match=rf"harness_off.*{reason}"):
        pair.run()
    assert len(pair.calls) == 1
    assert (pair.output / "harness_off" / "observed.json").is_file()
    assert not (pair.output / "windows.json").exists()
    assert not (pair.output / "verdict.json").exists()


def test_stop_can_include_ties_and_omit_games_in_flight(pair):
    pair.settings.stop_stamp = 250
    pair.settings.late_game = 251.25
    pair.settings.last_update = 251.5
    assert not pair.run()["throughput_breached"]


def test_changed_reference_blocks_on_and_preserves_completed_off(pair):
    pair.settings.change = lambda root: (pair.reference / "checkpoints" / "ckpt-3.pt").touch()
    with pytest.raises(ValueError, match="inputs changed"):
        pair.run()
    assert len(pair.calls) == 1
    assert (pair.output / "harness_off.json").is_file()
    assert not (pair.output / "windows.json").exists()


def test_seed_requires_matching_optimizer_step_and_live_replay(pair):
    pair.bundle.learner_step = 4
    with pytest.raises(ValueError, match="resume state"):
        pair.run()
    pair.bundle.learner_step = 5
    next((pair.seed / "shards").glob("*.npz")).unlink()
    with pytest.raises(ValueError, match="live replay"):
        pair.run()
    assert not pair.output.exists()


def test_trial_never_follows_a_dangling_output_link_or_writes_inside_inputs(pair):
    outside = pair.output.with_name("outside")
    pair.output.symlink_to(outside)
    with pytest.raises(ValueError, match="new trial"):
        pair.run()
    assert not outside.exists()
    for root in (pair.seed, pair.reference):
        with pytest.raises(ValueError, match="outside"):
            bench.run(pair.seed, pair.reference, root / "trial", "cuda", bench.EvalExecution(), 4)
        assert not (root / "trial").exists()


def test_final_flush_can_arrive_between_poll_and_clean_stop(tmp_path, monkeypatch):
    actor = EpochMetricsWriter(tmp_path, "actor-0")
    learner = EpochMetricsWriter(tmp_path, "learner")
    actor.append(delta_record("games_completed", 1, timestamp=3))
    learner.append(total_record("learner_step", 11, timestamp=2))
    wall = iter((3.001, 4.003))
    monkeypatch.setattr(bench, "time", lambda: next(wall))

    class Stopped:
        def wait(self, timeout):
            learner.append(total_record("learner_step", 12, timestamp=3.5))
            actor.append(delta_record("games_completed", 1, timestamp=4))
            return True

    observed = bench.observe(
        [epoch_metrics_path(tmp_path, "actor-0", 0)],
        epoch_metrics_path(tmp_path, "learner", 0),
        10,
        1,
        1,
        Stopped(),
    )
    assert observed["end_learner_steps"] == 12


def test_config_change_in_private_bench_cannot_pass_as_requested_execution(pair):
    def change(root):
        path = pair.output / "eval.json"
        raw = json.loads(path.read_text())
        raw["eval_seed"] += 1
        path.write_text(json.dumps(raw))

    pair.settings.change = change
    with pytest.raises(ValueError, match="inputs changed"):
        pair.run()
    assert len(pair.calls) == 1 and not (pair.output / "windows.json").exists()


@pytest.mark.parametrize("seconds,code", [(100, 0), (125, 1)])
def test_cli_reports_a_valid_pass_or_breach(pair, monkeypatch, seconds, code):
    pair.settings.on_duration = seconds
    monkeypatch.setattr(
        bench.sys,
        "argv",
        [
            "bench_eval_preflight",
            str(pair.seed),
            str(pair.reference),
            str(pair.output),
            "--device",
            "cuda",
            "--workers",
            "4",
            "--pairs-per-worker",
            "6",
            "--torch-threads",
            "2",
            "--bench-pairs",
            "4",
        ],
    )
    assert bench.main() == code
    assert (
        json.loads((pair.output / "windows.json").read_text())["harness_on"][
            "eval_pairs_per_worker"
        ]
        == 6
    )


def test_cpu_split_is_verified_and_attached_to_both_windows(pair, monkeypatch):
    # The fixture uses a thread for the benchmark. Model per-thread masks so
    # an accidental reallocation in the training caller is visible.
    state = local()
    monkeypatch.setattr(bench, "current_cpu_ids", lambda: getattr(state, "ids", [0, 1]))
    monkeypatch.setattr(bench, "pin_evaluator", lambda ids: setattr(state, "ids", ids))
    result = pair.run(eval_cpus=[2, 3])
    windows = result["throughput_windows"]
    for side in ("harness_off", "harness_on"):
        assert windows[side]["training_cpu_ids"] == [0, 1]
    assert "eval_cpu_ids" not in windows["harness_off"]
    assert windows["harness_on"]["eval_cpu_ids"] == [2, 3]
    assert json.loads((pair.output / "active.json").read_text())["cpu_ids"] == [2, 3]
    assert not hasattr(state, "ids")


def test_cannot_record_a_different_cpu_set_than_requested(pair, monkeypatch):
    monkeypatch.setattr(bench, "current_cpu_ids", lambda: [0, 1])
    monkeypatch.setattr(bench, "pin_evaluator", lambda ids: None)
    with pytest.raises(ValueError, match="CPU"):
        pair.run(eval_cpus=[2, 3])
    assert not (pair.output / "windows.json").exists()


def test_change_in_training_affinity_invalidates_trial(pair, monkeypatch):
    calls = iter(([0, 1], [0, 1], [0]))
    monkeypatch.setattr(bench, "current_cpu_ids", lambda: next(calls))
    with pytest.raises(ValueError, match="CPU"):
        pair.run()
    assert not (pair.output / "windows.json").exists()


def test_missing_affinity_support_allows_only_default_execution(pair, monkeypatch):
    monkeypatch.setattr(bench, "current_cpu_ids", lambda: None)
    with pytest.raises(ValueError, match="CPU"):
        pair.run(eval_cpus=[2, 3])
    assert not pair.output.exists()
    windows = pair.run()["throughput_windows"]
    assert "eval_cpu_ids" not in windows["harness_on"]
    assert "training_cpu_ids" not in windows["harness_off"]


def test_bad_eval_cpu_ids_fail_before_restore(pair):
    with pytest.raises(ValueError, match="cpu_ids"):
        pair.run(eval_cpus=[1, 1])
    assert not pair.output.exists()


def test_pin_evaluator_checks_each_live_thread_and_kernel_restrictions(monkeypatch):
    seen = []

    def set_affinity(tid, ids):
        if tid == 42:
            raise ProcessLookupError
        seen.append((tid, ids))

    monkeypatch.setattr(bench, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(
        bench,
        "os",
        SimpleNamespace(sched_setaffinity=set_affinity, sched_getaffinity=lambda tid: {2, 3}),
    )
    tasks = [SimpleNamespace(name=str(tid)) for tid in (41, 42, 43)]
    monkeypatch.setattr(bench, "Path", lambda _: SimpleNamespace(iterdir=lambda: tasks))
    bench.pin_evaluator([2, 3])
    assert seen == [(41, [2, 3]), (43, [2, 3])]
    with pytest.raises(ValueError, match="kernel restricted"):
        bench.pin_evaluator([2, 3, 4])


def test_cli_forwards_sorted_evaluation_cpus(monkeypatch):
    observed = {}

    def run(*args, **kwargs):
        observed.update(kwargs)
        return {"throughput_breached": False}

    monkeypatch.setattr(bench, "run", run)
    line = "preflight seed ref out --device cuda --workers 2 --torch-threads 1 --bench-pairs 10"
    monkeypatch.setattr(bench.sys, "argv", line.split() + ["--eval-cpus", "2", "3"])
    assert bench.main() == 0
    assert observed["eval_cpus"] == [2, 3]
