"""The M5 spike and production gates over durable, synthetic run dirs."""

import json
from dataclasses import replace

import pytest

from core import observability as obs
from core.acceptance import verify_acceptance
from core.metrics import EpochMetricsWriter
from core.run_identity import RunRecord, load_launch_config
from tests.test_acceptance_checker import TTT, _write_checkpoints, _write_game_shard
from tests.test_blokus_duo_config_file import CONFIG


def m5_config():
    run = load_launch_config(CONFIG).run
    run = replace(
        run,
        self_play=replace(
            run.self_play, sims=512, playout_cap_randomization=True, leaf_batch_size=4
        ),
        training=replace(run.training, replay_warmup_positions=12),
        throughput=replace(run.throughput, warmup_games=3, measure_games=20),
    )
    return run


def make_run(
    root,
    *,
    seconds=8,
    amp=1,
    learner_amp=1,
    cuda=True,
    gpu_name="NVIDIA GeForce RTX 4060 Ti",
    gpu_memory_bytes=16 * 2**30,
    skip=1,
    spike=True,
    forced=False,
    end=True,
    counts=None,
    games=25,
    production=False,
    game=TTT,
):
    run = m5_config()
    writer = EpochMetricsWriter(root, "orchestrator")
    record = RunRecord("run", "2026-01-01T00:00:00Z", {})
    (root / "run_record.json").write_text(json.dumps(record.to_dict()))
    writer.append(
        dict(
            kind=obs.KIND_SEGMENT_START,
            device="cuda" if cuda else "cpu",
            timestamp=0,
            is_cuda=cuda,
            gpu_name=gpu_name,
            gpu_memory_bytes=gpu_memory_bytes,
            torch_version="2.9",
        )
    )
    actor = EpochMetricsWriter(root, "actor-0")
    if amp is not None:
        actor.append(obs.gauge_record(obs.SERIES_ACTOR_AMP_ACTIVE, amp, timestamp=1))
    learner = EpochMetricsWriter(root, "learner")
    if learner_amp is not None:
        learner.append(obs.gauge_record("learner_amp_active", learner_amp, timestamp=1))
    learner.append(obs.total_record(obs.SERIES_LEARNER_STEP, 200 if production else 5, timestamp=2))
    versions = (0, 1) if production else (0,)
    _write_checkpoints(root / "checkpoints", versions)
    for version in versions:
        learner.append(
            dict(
                kind=obs.CHECKPOINT_PUBLISHED_KIND,
                model_version=version,
                learner_step=version * 200,
                timestamp=3,
            )
        )
    for i in range(games):
        _write_game_shard(
            root / "shards",
            "run",
            "0",
            i,
            [0, 1, 1],
            int(production and i > 10),
            game,
            plies=[0, 1, 3],
        )
        values = dict(
            games_completed=1,
            positions_evaluated=300,
            sims_run=1472,
            positions_played=6,
            positions_stored=3,
            moves_full_512=2,
            moves_mid_256=1,
            moves_fast_64=3,
            consecutive_mover_transitions=skip if i == 0 else 0,
        )
        values.update(counts or {})
        actor.append_many(
            obs.delta_record(k, v, timestamp=10 + i * seconds)
            for k, v in values.items()
            if v is not None
        )
    stop = 10 + games * seconds
    if spike:
        writer.append(obs.spike_stop_record(target=games, games_completed=games, timestamp=stop))
    if forced:
        writer.append(dict(kind="shutdown_forced", timestamp=stop + 1))
    if end:
        writer.append(obs.segment_end_record(timestamp=stop + 2))
    return run


def test_spike_at_floor_with_no_reload_and_no_paced_steps(tmp_path):
    cfg = make_run(tmp_path)
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert report.passed, report.render()
    assert "450" in report.render()
    assert not verify_acceptance(tmp_path, TTT, cfg).passed


def test_full_union_excludes_even_a_long_spike(tmp_path):
    cfg = make_run(tmp_path, production=True)
    assert not verify_acceptance(tmp_path, TTT, cfg).passed
    cfg = make_run(tmp_path / "full", production=True, spike=False)
    report = verify_acceptance(tmp_path / "full", TTT, cfg)
    assert report.passed, report.render()
    assert not verify_acceptance(tmp_path / "full", TTT, cfg, spike=True).passed


@pytest.mark.parametrize(
    "options,reason",
    [
        (dict(seconds=8.01), "games/GPU-hour"),
        (dict(games=23), obs.WINDOW_TOO_FEW_GAMES),
        (dict(seconds=0), obs.WINDOW_ZERO_SPAN),
        (dict(counts={"positions_stored": 0}), obs.WINDOW_REPLAY_WARMUP_NOT_REACHED),
        (dict(skip=0), "blocked-skip"),
        (dict(amp=None), "AMP"),
        (dict(learner_amp=None), "learner AMP"),
        (dict(learner_amp=0), "learner AMP"),
        (dict(amp=0), "AMP"),
        (dict(cuda=False), "CUDA"),
        (dict(gpu_name="NVIDIA GeForce RTX 4090"), "4060 Ti"),
        (dict(gpu_memory_bytes=8 * 2**30), "4060 Ti"),
        (dict(gpu_name=None), "4060 Ti"),
        (dict(counts={"sims_run": 128}), "D6 budget"),
        (dict(spike=False), "spike_stop"),
        (dict(end=False), "segment_end"),
        (dict(forced=True), "shutdown_forced"),
        (dict(counts={"moves_mid_256": 0}), "tier mix"),
        (dict(counts={"moves_fast_64": 1, "positions_played": 4}), "tier mix"),
        (dict(counts={"positions_played": 7}), "D12"),
        (dict(counts={"positions_stored": 4}), "D12"),
        (dict(counts={"moves_full_512": 1}), "D12"),
    ],
)
def test_fails_closed(tmp_path, options, reason):
    report = verify_acceptance(tmp_path, TTT, make_run(tmp_path, **options), spike=True)
    assert any(reason in c.name + c.detail for c in report.checks if not c.passed), report.render()


def test_production_evidence_does_not_hide_a_child_crash(tmp_path):
    run = make_run(tmp_path, production=True, spike=False, end=False)
    writer = EpochMetricsWriter(tmp_path, "orchestrator")
    writer.append(dict(kind="child_failed", process="actor-0", exitcode=1, timestamp=211))
    writer.append(obs.segment_end_record(timestamp=212))
    report = verify_acceptance(tmp_path, TTT, run)
    assert not report.passed and "child_failed" in report.render()


def test_shard_published_before_crash_is_counted_even_if_all_counters_balance(tmp_path):
    cfg = make_run(tmp_path)
    _write_game_shard(tmp_path / "shards", "run", "0", 25, [0, 1, 0], 0)
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert any("D12" in c.name and not c.passed for c in report.checks)


def test_each_actor_must_supply_its_own_amp_evidence(tmp_path):
    cfg = make_run(tmp_path)
    assert not verify_acceptance(tmp_path, TTT, cfg, spike=True, num_actors=2).passed


def test_corrupt_shard_is_a_failed_check(tmp_path):
    cfg = make_run(tmp_path)
    (tmp_path / "shards" / "shard-damaged.npz").write_bytes(b"bad")
    assert not verify_acceptance(tmp_path, TTT, cfg, spike=True).passed


def test_relaunch_in_window_names_the_insufficient_data_reason(tmp_path):
    cfg = make_run(tmp_path)
    EpochMetricsWriter(tmp_path, "orchestrator").append(
        obs.segment_start_record(device="cpu", timestamp=100)
    )
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert obs.WINDOW_SPANS_RELAUNCH in report.render()


def test_missing_early_stored_count_cannot_move_the_window(tmp_path):
    cfg = make_run(tmp_path)
    EpochMetricsWriter(tmp_path, "actor-1").append(
        obs.delta_record("games_completed", 1, timestamp=4)
    )
    assert obs.WINDOW_INCOMPLETE_FLUSH in verify_acceptance(tmp_path, TTT, cfg, spike=True).render()


def test_cli_modes_are_distinct(tmp_path, capsys):
    from games.blokus_duo import BlokusDuo
    from tests.test_run_entrypoint import rs

    cfg = make_run(tmp_path, game=BlokusDuo())
    launch = replace(load_launch_config(CONFIG), num_actors=1, run=cfg)
    (tmp_path / "config.json").write_text(json.dumps(launch.to_dict()))
    assert rs.main(["--verify-spike", str(tmp_path)]) == 0
    assert "verdict: PASS" in capsys.readouterr().out
    assert rs.main(["--verify-acceptance", str(tmp_path)]) == 1
    assert "verdict: FAIL" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        rs.main(["--verify-acceptance", str(tmp_path), "--verify-spike", str(tmp_path)])


def test_absent_transition_counter_is_not_inferred_from_stored_movers(tmp_path):
    cfg = make_run(tmp_path, counts={"consecutive_mover_transitions": None})
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert any(not c.passed and "blocked-skip" in c.name for c in report.checks)


@pytest.mark.parametrize(
    "change", [dict(sims=384), dict(pcr_mid_sims=128), dict(leaf_batch_size=1)]
)
def test_spike_requires_batched_d6(tmp_path, change):
    cfg = make_run(tmp_path)
    altered = replace(cfg, self_play=replace(cfg.self_play, **change))
    assert not verify_acceptance(tmp_path, TTT, altered, spike=True).passed


def test_spike_refuses_fixed_tier_and_launch_options(tmp_path):
    from tests.test_run_entrypoint import rs

    cfg = make_run(tmp_path)
    fixed = replace(
        cfg, self_play=replace(cfg.self_play, playout_cap_randomization=False, sims=128)
    )
    assert not verify_acceptance(tmp_path, TTT, fixed, spike=True).passed
    with pytest.raises(SystemExit):
        rs.main(["--verify-spike", str(tmp_path), "--spike-games", "350"])


def test_spike_rejects_late_child_records_after_segment_end(tmp_path):
    cfg = make_run(tmp_path)
    EpochMetricsWriter(tmp_path, "learner").append(
        obs.total_record("learner_step", 6, timestamp=500)
    )
    report = verify_acceptance(tmp_path, TTT, cfg, spike=True)
    assert any("segment_end" in c.name and not c.passed for c in report.checks)


@pytest.mark.parametrize(
    "record",
    [
        "broken json",
        "[null]",
        '{"kind":"delta","timestamp":2}',
        '{"kind":"total","series":"learner_step","timestamp":208,"value":-1}',
        '{"kind":"total","series":"learner_step","timestamp":208,"value":2.5}',
        '{"kind":"delta","series":"sims_run","timestamp":205,"value":NaN}',
    ],
)
def test_corrupt_complete_metric_record_fails_closed(tmp_path, record):
    run = make_run(tmp_path)
    writer = EpochMetricsWriter(tmp_path, "learner")
    writer.path.write_text(record + "\n")
    verdict = verify_acceptance(tmp_path, TTT, run, spike=True)
    assert not verdict.passed, verdict.render()
    assert "verdict: FAIL" in verdict.render()


@pytest.mark.parametrize("change", [None, [], {"storage_policy": None}, {"run_id": "other"}])
def test_spike_requires_matching_d12_provenance(tmp_path, change):
    run = make_run(tmp_path)
    path = tmp_path / "run_record.json"
    if change is None:
        path.unlink()
    else:
        record = json.loads(path.read_text())
        path.write_text(json.dumps({**record, **change} if isinstance(change, dict) else change))
    report = verify_acceptance(tmp_path, TTT, run, spike=True)
    assert any(not c.passed and "D12 run identity" in c.name for c in report.checks)


def test_verify_reports_an_unreadable_config_without_launching(tmp_path, capsys):
    from tests.test_run_entrypoint import rs

    (tmp_path / "config.json").write_text("not json")
    with pytest.raises(SystemExit) as result:
        rs.main(["--verify-spike", str(tmp_path)])
    assert result.value.code == 2
    assert "cannot read run evidence" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [tmp_path / "config.json"]
