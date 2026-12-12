"""Full-game §6.2 and §12 pins, read through the strict launch loader."""

import re
from pathlib import Path

import pytest

from core.run_identity import LaunchConfig, load_launch_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "blokus_duo.json"


def assert_pins(config):
    play = config.run.self_play
    train = config.run.training
    rates = config.run.throughput
    assert config.run.game == "blokus_duo" and config.run.game_config == "FULL_CONFIG"
    assert config.run.run_seed == 4096
    assert config.device == "cuda" and config.num_actors == 4
    assert (play.pcr_mid_sims, play.pcr_fast_sims) == (256, 64)
    assert (play.pcr_mid_probability, play.pcr_full_plies) == (0.25, 2)
    assert (play.k_temp, play.dirichlet_eps, play.dirichlet_alpha_numerator) == (8, 0.25, 10.8)
    assert play.root_noise
    assert (train.publish_interval, train.checkpoint_count) == (200, 30)
    assert train.publish_interval * train.checkpoint_count == train.learner_steps == 6000
    assert train.replay_warmup_positions == 1024
    assert (train.replay_window, train.batch_size) == (250_000, 256)
    assert (rates.warmup_games, rates.measure_games) == (50, 200)
    assert rates.min_measured_games_per_hour == 450
    assert rates.min_projected_games_per_hour == 100


def test_full_config_pins():
    assert_pins(load_launch_config(CONFIG))


def test_measured_floor_matches_the_section_12_pin():
    design = CONFIG.parents[1] / "metadocs" / "blokus-duo-az-design-v0_5.md"
    [floor] = re.findall(
        r"M5 passes iff .*?measures at least ([0-9]+) games/GPU-hour", design.read_text()
    )
    assert load_launch_config(CONFIG).run.throughput.min_measured_games_per_hour == int(floor)


def test_projected_floor_cannot_stand_in_for_measured_floor():
    doc = load_launch_config(CONFIG).to_dict()
    doc["throughput"]["min_measured_games_per_hour"] = 100
    with pytest.raises(AssertionError):
        assert_pins(LaunchConfig.from_dict(doc))


def test_production_profile_tracks_measured_selection():
    from scripts.bench_leaf_batch import PROTOCOL, RESULTS, recorded_selection

    config = load_launch_config(CONFIG)
    play = config.run.self_play
    report = PROTOCOL.read_text()
    if RESULTS not in report:
        # The checked-in pre-sweep profile must stay at the M3 baseline.
        assert (play.sims, play.playout_cap_randomization, play.leaf_batch_size) == (128, False, 1)
        return
    selected, _ = recorded_selection(report, config)
    assert selected > 1, "serial won: revisit the §12 batching requirement before promotion"
    assert (play.sims, play.playout_cap_randomization, play.leaf_batch_size) == (
        512,
        True,
        selected,
    )
    assert "docs/bench/m5-leaf-batch.md" in CONFIG.read_text()
