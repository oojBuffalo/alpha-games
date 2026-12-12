"""Full-game §6.2 and §12 pins, read through the strict launch loader."""

from pathlib import Path

import pytest

from core.run_identity import LaunchConfig, load_launch_config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "blokus_duo.json"


def assert_pins(config):
    play = config.run.self_play
    train = config.run.training
    rates = config.run.throughput
    assert config.run.game == "blokus_duo" and config.run.game_config == "FULL_CONFIG"
    assert config.device == "cuda" and config.num_actors == 4
    assert (play.pcr_mid_sims, play.pcr_fast_sims) == (256, 64)
    assert (play.pcr_mid_probability, play.pcr_full_plies) == (0.25, 2)
    assert (play.k_temp, play.dirichlet_eps, play.dirichlet_alpha_numerator) == (8, 0.25, 10.8)
    assert play.root_noise
    assert (train.publish_interval, train.checkpoint_count) == (200, 30)
    assert train.publish_interval * train.checkpoint_count == train.learner_steps == 6000
    assert (train.replay_window, train.batch_size) == (250_000, 256)
    assert (rates.warmup_games, rates.measure_games) == (50, 200)
    assert rates.min_measured_games_per_hour == 450
    assert rates.min_projected_games_per_hour == 100


def test_full_config_pins():
    assert_pins(load_launch_config(CONFIG))


def test_projected_floor_cannot_stand_in_for_measured_floor():
    doc = load_launch_config(CONFIG).to_dict()
    doc["throughput"]["min_measured_games_per_hour"] = 100
    with pytest.raises(AssertionError):
        assert_pins(LaunchConfig.from_dict(doc))
