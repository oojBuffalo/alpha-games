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
    body = render(tmp_path, config, "example-hash", window, verdict, hardware, 1)
    assert "450.0 against a floor of 450.0" in body
    assert "M2.5 projected 151.2" in body
    assert "Observed learner rate — unavailable" in body
    assert "verdict: PASS" in body
    assert "example-hash" in body
    assert "250,000" in body and "6,000" in body
    assert str(window.replay_ratio_at_window_end) in body
    with pytest.raises(ValueError, match="rerun longer"):
        render(
            tmp_path, config, "example-hash", replace(window, reason="short"), verdict, hardware, 1
        )


def test_read_point_requires_the_whole_registered_window(tmp_path):
    import json

    from core.metrics import EpochMetricsWriter
    from core.observability import delta_record, gauge_record, segment_end_record, spike_stop_record

    cfg = bench.candidate_config(load_launch_config(bench.CONFIG), 8)
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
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
    writer.append(segment_end_record(timestamp=401))
    EpochMetricsWriter(tmp_path, "learner").append(
        gauge_record("learner_amp_active", 1, timestamp=1)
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
                ("positions_evaluated", 80),
                ("inference_batches", 10),
                ("inference_batch_size_8_15", 10),
            ]
        )
    point = bench.read_point(tmp_path, cfg)
    assert point.window.start_game_ordinal == 103
    assert point.window.games_per_hour == 3600
    assert point.window.mean_batch_fill == 8
    writer.append(dict(kind="shutdown_forced", timestamp=402))
    with pytest.raises(ValueError, match="clean"):
        bench.read_point(tmp_path, cfg)
