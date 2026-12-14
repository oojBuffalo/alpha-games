"""Uniform UCT rollouts preserve legal order, opening restrictions and seeded choices."""

import random

import pytest

from core.game import Game
from core.runner import _OpeningRestricted
from core.uct import UCTSearcher
from games.blokus_duo import BlokusDuo
from games.blokus_duo.baselines import start_square_balancer
from games.blokus_duo.config import FULL_CONFIG, MICRO_CONFIG, BlokusConfig
from games.blokus_duo.oracle import OracleEngine


class _SelectRank:
    """Request a particular outcome of the one uniform draw."""

    def __init__(self, rank, total):
        self.rank = rank
        self.total = total

    def choice(self, seq):
        assert len(seq) == self.total
        return seq[self.rank]


TINY = BlokusConfig(board_size=3, start_squares=((0, 2), (2, 0)))
LARGER = BlokusConfig(board_size=15, start_squares=((3, 3), (11, 11)), piece_names=("I1", "I2"))


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG, TINY, LARGER])
def test_every_rollout_rank_matches_the_grid_oracle(config):
    game = BlokusDuo(config=config)
    oracle = BlokusDuo(OracleEngine(config))
    state, reference = game.initial_state(), oracle.initial_state()
    source, stream = random.Random(4096), random.Random(4096)
    while not game.is_terminal(state):
        moves = list(oracle.legal_moves(reference))
        assert moves == list(game.legal_moves(state))
        for i, action in enumerate(moves):
            assert game.sample_legal_move(state, _SelectRank(i, len(moves))) == action
        action = game.sample_legal_move(state, stream)
        assert action == oracle.sample_legal_move(reference, source)
        assert stream.getstate() == source.getstate()
        state = game.apply(state, action)
        reference = oracle.apply(reference, action)
    assert oracle.is_terminal(reference)


@pytest.mark.parametrize("restricted", [False, True])
def test_uct_matches_literal_list_rollouts_through_the_balancer(restricted, monkeypatch):
    game = BlokusDuo()
    initial = game.initial_state()
    first = game.legal_moves(initial)[0]
    view = _OpeningRestricted(game, start_square_balancer(game, first)) if restricted else game
    if restricted:
        assert 0 < len(view.legal_moves(initial)) < len(game.legal_moves(initial))
    stream = random.Random(4096)
    control = random.Random(4096)
    for _ in range(24):
        assert view.sample_legal_move(initial, stream) == control.choice(
            list(view.legal_moves(initial))
        )
    assert stream.getstate() == control.getstate()

    class ListRollouts(BlokusDuo):
        sample_legal_move = Game.sample_legal_move

    baseline = ListRollouts()
    original = (
        _OpeningRestricted(baseline, start_square_balancer(baseline, first))
        if restricted
        else baseline
    )

    def run(adapter):
        rng = random.Random(271828)
        tree = UCTSearcher(adapter, num_simulations=24, rng=rng)
        action = tree.search(initial)
        return action, tree.root.actions, tree.root.N, tree.root.W, tree.root.Q, rng.getstate()

    calls = 0
    sample = game.sample_legal_move

    def traced(state, rng):
        nonlocal calls
        if restricted:
            assert state != initial
        calls += 1
        return sample(state, rng)

    monkeypatch.setattr(game, "sample_legal_move", traced)
    assert run(view) == run(original)
    assert calls > 0
