"""No CUDA needed for protocol, ranking or agreement checks."""

import math
from dataclasses import replace

import pytest

from core.run_identity import LaunchConfig, load_launch_config
from scripts import bench_leaf_batch as bench


def test_smallest_at_inclusive_cutoff_wins():
    rates = dict.fromkeys(bench.LADDER, 100.0)
    assert bench.select_batch(rates) == 1
    rates.update({1: 94.999999, 2: 95.0})
    assert bench.select_batch(rates) == 2
    rates[2] = 94.999999
    assert bench.select_batch(rates) == 4


@pytest.mark.parametrize("bad", [0, -1, math.inf, math.nan, None])
def test_missing_or_invalid_rate_never_ranks(bad):
    rates = dict.fromkeys(bench.LADDER, 100.0)
    if bad is None:
        del rates[8]
    else:
        rates[8] = bad
    with pytest.raises(ValueError):
        bench.select_batch(rates)


def test_root_distribution_uses_union_normalization_and_stable_ties():
    assert bench.agreement({3: 1, 1: 1}, {1: 5, 3: 5}) == (True, 0)
    assert bench.agreement({3: 1, 1: 1}, {1: 3, 2: 1}) == (True, 0.5)
    assert bench.agreement({7: 1}, {1: 10}) == (False, 1)
    with pytest.raises(ValueError):
        bench.agreement({7: 0}, {1: 1})


def test_all_candidates_are_valid_launch_configs_differing_only_by_batch():
    base = load_launch_config(bench.CONFIG)
    for batch in bench.LADDER:
        cfg = bench.candidate_config(base, batch)
        play = cfg.run.self_play
        assert play.playout_cap_randomization and play.sims == 512 and play.leaf_batch_size == batch
        assert replace(cfg.run, self_play=base.run.self_play) == base.run
        assert LaunchConfig.from_dict(cfg.to_dict()) == cfg


def test_no_cpu_fallback(monkeypatch):
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA"):
        bench.require_gpu()


def test_recorded_hardware_must_match_even_on_the_right_host():
    with pytest.raises(ValueError):
        bench.validate_hardware({"is_cuda": False})
    header = dict(
        is_cuda=True, torch_version="2.9", gpu_name="RTX 4060 Ti", gpu_memory_bytes=8 * 2**30
    )
    with pytest.raises(SystemExit):
        bench.validate_hardware(header)
    bench.validate_hardware(dict(header, gpu_memory_bytes=16 * 2**30))


def test_report_uses_measured_window_and_handles_no_paced_steps(tmp_path):
    from core.acceptance import verify_acceptance
    from scripts.report_m5_throughput import render
    from tests.test_m5_acceptance import TTT, make_run

    run = make_run(tmp_path)
    config = replace(load_launch_config(bench.CONFIG), run=run, num_actors=1)
    window = bench.measure(tmp_path, config)
    verdict = verify_acceptance(tmp_path, TTT, run, spike=True)
    hardware = dict(gpu_name="RTX 4060 Ti", torch_version="2.9")
    body = render("example", config, "example-hash", window, verdict, hardware, True)
    assert "450.0 against a floor of 450.0" in body
    assert "M2.5 projected 151.2" in body
    assert "Observed learner rate — unavailable" in body
    assert "verdict: PASS" in body
    assert "example-hash" in body
    assert "250,000" in body and "6,000" in body
    assert str(window.replay_ratio_at_window_end) in body
    with pytest.raises(ValueError, match="rerun longer"):
        render(
            "example",
            config,
            "example-hash",
            replace(window, reason="short"),
            verdict,
            hardware,
            True,
        )


def _sweep_run(tmp_path, *, learner_time=1, end_time=401):
    from core.metrics import EpochMetricsWriter
    from core.observability import delta_record, gauge_record, segment_end_record, spike_stop_record
    from core.replay_shard import shard_filename, write_shard
    from core.run_identity import RunRecord, write_provenance
    from games.registry import build_game_factory
    from tests.test_acceptance_checker import _game_records, _write_checkpoints

    # Exercise the real writer, fingerprint and replay reader on small planes.
    cfg = bench.candidate_config(load_launch_config(bench.CONFIG), 8)
    cfg = replace(cfg, run=replace(cfg.run, game_config="MICRO_CONFIG"))
    game = build_game_factory(cfg.run)()
    for actor in range(cfg.num_actors):
        records = [
            row
            for i in range(actor, 350, cfg.num_actors)
            for row in _game_records(
                "sweep-8", str(actor), i // cfg.num_actors, [0, 1] * 5, 0, game
            )
        ]
        path = tmp_path / "shards" / shard_filename("sweep-8", str(actor), 0)
        write_shard(path, game, records, run_id="sweep-8", actor_id=str(actor), seq=0)
    _write_checkpoints(tmp_path / "checkpoints", (0,))
    write_provenance(tmp_path, cfg, RunRecord("sweep-8", "2026-01-01T00:00:00Z", {}))
    writer = EpochMetricsWriter(tmp_path, "orchestrator")
    writer.append(
        dict(
            kind="segment_start",
            timestamp=0,
            device="cuda",
            is_cuda=True,
            gpu_name="NVIDIA GeForce RTX 4060 Ti",
            gpu_memory_bytes=16 * 2**30,
            torch_version="2.9",
        )
    )
    writer.append(spike_stop_record(target=350, games_completed=350, timestamp=400))
    writer.append(segment_end_record(timestamp=end_time))
    EpochMetricsWriter(tmp_path, "learner").append(
        gauge_record("learner_amp_active", 1, timestamp=learner_time)
    )
    actors = [EpochMetricsWriter(tmp_path, f"actor-{i}") for i in range(4)]
    for actor in actors:
        actor.append(gauge_record("actor_amp_active", 1, timestamp=1))
    for i in range(350):
        actors[i % 4].append_many(
            delta_record(k, v, timestamp=2 + i)
            for k, v in [
                ("games_completed", 1),
                ("positions_stored", 10),
                ("positions_played", 30),
                ("moves_full_512", 2),
                ("moves_mid_256", 8),
                ("moves_fast_64", 20),
                ("sims_run", 4352),
                ("positions_evaluated", 80),
                ("inference_batches", 10),
                ("inference_batch_size_8_15", 10),
            ]
        )
    return cfg, writer, actors


def test_read_point_requires_the_whole_registered_window(tmp_path):
    cfg, writer, _ = _sweep_run(tmp_path)
    point = bench.read_point(tmp_path, cfg)
    assert point.window.start_game_ordinal == 103
    assert point.window.games_per_hour == 3600
    assert point.window.mean_batch_fill == 8
    writer.append(dict(kind="shutdown_forced", timestamp=402))
    with pytest.raises(ValueError, match="clean"):
        bench.read_point(tmp_path, cfg)


def test_reuse_rejects_a_crashed_actor_even_with_all_350_games(tmp_path):
    import json

    from core.observability import child_failed_record

    cfg, writer, _ = _sweep_run(tmp_path)
    lines = writer.path.read_text().splitlines()
    lines.insert(
        -1, json.dumps(child_failed_record(process="actor-0", pid=10, exitcode=7, timestamp=400))
    )
    writer.path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="child_failed"):
        bench.read_point(tmp_path, cfg)


def test_reuse_rejects_first_learner_amp_observation_after_window(tmp_path):
    cfg, _, _ = _sweep_run(tmp_path, learner_time=350)
    with pytest.raises(ValueError, match="AMP"):
        bench.read_point(tmp_path, cfg)


def test_reuse_rejects_child_evidence_after_segment_end(tmp_path):
    from core.observability import gauge_record

    cfg, _, actors = _sweep_run(tmp_path)
    actors[0].append(gauge_record("actor_amp_active", 1, timestamp=402))
    with pytest.raises(ValueError, match="segment_end"):
        bench.read_point(tmp_path, cfg)


def test_evidence_table_replays_rule_and_separates_acceptance_from_sweep(tmp_path):
    from core.run_identity import RunRecord, compute_config_hash, write_provenance
    from scripts.report_m5_throughput import validate_acceptance_run

    cfg, _, _ = _sweep_run(tmp_path)
    template = bench.read_point(tmp_path, cfg)
    rates = dict.fromkeys(bench.LADDER, 94.9999999)
    rates.update({8: 95.0, 32: 100.0})
    points = {
        b: bench.Point(
            f"sweep-{b}",
            compute_config_hash(bench.candidate_config(cfg, b)),
            replace(template.window, games_per_hour=rate),
        )
        for b, rate in rates.items()
    }
    report = bench.render(points, dict.fromkeys(rates, (1.0, 0.0)), "fixture")
    assert bench.recorded_selection(report, cfg) == (8, {p.run_id for p in points.values()})
    with pytest.raises(ValueError, match="separate run"):
        validate_acceptance_run(tmp_path, cfg, report)
    with pytest.raises(ValueError, match="95%"):
        bench.recorded_selection(report.replace("size = 8", "size = 32"), cfg)
    with pytest.raises(ValueError, match="distinct"):
        bench.recorded_selection(report.replace("sweep-32", "sweep-8"), cfg)
    with pytest.raises(ValueError, match="config"):
        bench.recorded_selection(report.replace(points[1].digest, "0" * 64), cfg)
    with pytest.raises(ValueError, match="winner"):
        validate_acceptance_run(tmp_path, bench.candidate_config(cfg, 32), report)
    with pytest.raises(ValueError, match="every registered"):
        bench.recorded_selection(report.partition(bench.RESULTS)[0], cfg)
    with pytest.raises(ValueError, match="95%"):
        bench.recorded_selection(report + "\n**Selected leaf batch size = 32**\n", cfg)
    with pytest.raises(ValueError, match="evidence"):
        bench.recorded_selection(report + "| 64 | `extra` | `bad` | 9999.0 |\n", cfg)
    with pytest.raises(ValueError, match="evidence"):
        bench.recorded_selection(report + "\n" + bench.RESULTS + "\n", cfg)
    with pytest.raises(ValueError, match="rounded"):
        bench.recorded_selection(report.replace("| 8 | 95.000000 |", "| 8 | 96.000000 |"), cfg)
    fresh = tmp_path / "renamed-directory"
    write_provenance(fresh, cfg, RunRecord("acceptance", "2026-01-02T00:00:00Z", {}))
    assert validate_acceptance_run(fresh, cfg, report) == "acceptance"


def test_schedule_reports_measured_and_conditional_rates_separately():
    from core.observability import WindowedRun

    train = load_launch_config(bench.CONFIG).run.training
    # §12's 450-game floor at 9.5 stored positions per game. The measured
    # step rate is deliberately different from both storage projections.
    window = WindowedRun(
        reason=None, unavailable={}, stored_positions_per_hour=4275, learner_steps_per_sec=0.05
    )
    plan = window.schedule(train)
    assert plan.total_steps == 6000
    assert plan.replay_fill_hours == pytest.approx(250000 / 4275)
    assert plan.observed.per_publish == pytest.approx(200 / 180)
    assert plan.observed.total == pytest.approx(6000 / 180)
    for ratio in (3, 4):
        assert plan.by_replay_ratio[ratio].per_publish == pytest.approx(200 * 256 / (4275 * ratio))
        assert plan.by_replay_ratio[ratio].total == pytest.approx(6000 * 256 / (4275 * ratio))
    parked = replace(window, learner_steps_per_sec=0).schedule(train)
    assert parked.observed is None
    assert parked.by_replay_ratio == plan.by_replay_ratio
    absent = replace(window, stored_positions_per_hour=None).schedule(train)
    assert absent.replay_fill_hours is None
    assert absent.by_replay_ratio == {3: None, 4: None}
    with pytest.raises(ValueError, match="incomplete"):
        replace(window, reason="short").schedule(train)


@pytest.mark.parametrize("report", [False, True])
def test_cpu_cli_never_overwrites_an_existing_report(tmp_path, monkeypatch, report):
    import sys

    from scripts import report_m5_throughput

    out = tmp_path / "evidence.md"
    out.write_text("kept")
    module = report_m5_throughput if report else bench
    argv = [module.__file__, "--out", str(out)]
    if report:
        argv.append(str(tmp_path))
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(bench.torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA"):
        module.main()
    assert out.read_text() == "kept"


@pytest.mark.parametrize(
    "change",
    [
        {"positions_evaluated": 81},
        {"positions_evaluated": 79},
        {"inference_batch_size_8_15": 9, "inference_batch_size_16_31": 1},
        {"inference_batch_size_8_15": 9.5, "inference_batch_size_4_7": 0.5},
    ],
)
def test_sweep_rejects_impossible_game_fill_even_when_bucket_totals_match(tmp_path, change):
    import json

    cfg, _, actors = _sweep_run(tmp_path)
    path = actors[0].path
    lines = path.read_text().splitlines()
    rows = json.loads(lines[40])
    values = {r["series"]: r for r in rows}
    for name, count in change.items():
        values[name] = dict(rows[-1], series=name, value=count)
    lines[40] = json.dumps(list(values.values()))
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="actor-0"):
        bench.read_point(tmp_path, cfg)


@pytest.mark.parametrize("cap", [1, 3, 7, 8, 48, 64, 65, 113, 128])
def test_bucket_bounds_include_only_feasible_leaf_counts(cap):
    from core import observability as obs

    counter = obs.InferenceBatchCounter()
    for width in range(1, cap + 1):
        counter.add(width)
    counts = counter.drain()
    buckets = [obs.inference_batch_size_series(i) for i in range(1, cap + 1)]
    low = sum(buckets.index(name) + 1 for name in buckets)
    high = sum(cap - buckets[::-1].index(name) for name in buckets)
    for leaves, allowed in [(low - 1, False), (low, True), (high, True), (high + 1, False)]:
        counts["positions_evaluated"] = leaves
        assert obs.inference_counts_match(counts, cap) is allowed


def test_sweep_rejects_completions_from_an_unregistered_actor(tmp_path):
    cfg, _, actors = _sweep_run(tmp_path)
    # Keep a valid gauge under each expected name, but move all of actor 0's games.
    old = actors[0].path
    lines = old.read_text().splitlines()
    old.rename(old.with_name("actor-5-0.jsonl"))
    old.write_text(lines[0] + "\n")
    with pytest.raises(ValueError, match="actor-5"):
        bench.read_point(tmp_path, cfg)


@pytest.mark.parametrize("damage", ["missing", "redistributed", "renamed"])
def test_reuse_needs_the_same_durable_games_and_stored_counts(tmp_path, damage):
    import json

    cfg, _, actors = _sweep_run(tmp_path)
    if damage == "missing":
        next((tmp_path / "shards").glob("shard-*.npz")).unlink()
    elif damage == "renamed":
        record = tmp_path / "run_record.json"
        record.write_text(json.dumps(dict(json.loads(record.read_text()), run_id="different")))
    else:
        path = actors[0].path
        lines = path.read_text().splitlines()
        for index, direction in [(1, 1), (60, -1)]:
            rows = json.loads(lines[index])
            for row in rows:
                row["value"] += direction * {
                    "positions_stored": 1,
                    "moves_mid_256": 1,
                    "moves_fast_64": -1,
                    "sims_run": 256 - 64,
                }.get(row["series"], 0)
            lines[index] = json.dumps(rows)
        path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="replay"):
        bench.read_point(tmp_path, cfg)


def test_sweep_rejects_decreasing_times_within_one_actor(tmp_path):
    import json

    cfg, _, _ = _sweep_run(tmp_path)
    path = tmp_path / "metrics/actor-2-0.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    for record in rows[2]:
        record["timestamp"] = 3
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="actor-2 games_completed record 2 at 3 precedes 4"):
        bench.read_point(tmp_path, cfg)


@pytest.mark.parametrize(
    "field,offset,value,expected",
    [
        ("model_versions", 1, 1, "changed model_version"),
        ("plies", 1, 0, "duplicate stored ply"),
        ("plies", 9, 30, "outside the played game"),
    ],
)
def test_sweep_checks_replay_identities_with_unchanged_totals(
    tmp_path, field, offset, value, expected
):
    import numpy as np

    cfg, _, _ = _sweep_run(tmp_path)
    path = tmp_path / "shards/shard-sweep-8-0-0.npz"
    with np.load(path, allow_pickle=False) as raw:
        arrays = dict(raw)
    arrays[field][offset] = value
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match=expected):
        bench.read_point(tmp_path, cfg)
