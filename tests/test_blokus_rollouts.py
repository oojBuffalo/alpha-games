"""Uniform UCT rollouts preserve legal order, opening restrictions and seeded choices."""

import random

import pytest

from core.game import Game
from core.runner import _OpeningRestricted
from core.uct import UCTSearcher
from games.blokus_duo import BlokusDuo, bitboard
from games.blokus_duo.baselines import start_square_balancer
from games.blokus_duo.config import FULL_CONFIG, MICRO_CONFIG, BlokusConfig
from games.blokus_duo.oracle import OracleEngine
from tests.test_blokus_bitboard import bb_state

TINY = BlokusConfig(board_size=3, start_squares=((0, 2), (2, 0)))
LARGER = BlokusConfig(board_size=15, start_squares=((3, 3), (11, 11)), piece_names=("I1", "I2"))
ONLY_MONO = BlokusConfig(board_size=4, start_squares=((0, 0), (3, 3)), piece_names=("I1",))
NO_MONO = BlokusConfig(board_size=5, start_squares=((0, 0), (4, 4)), piece_names=("I2", "V3"))


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG, TINY, ONLY_MONO, NO_MONO])
def test_every_rollout_rank_matches_the_grid_oracle(config, monkeypatch):
    game = BlokusDuo(config=config)
    oracle = BlokusDuo(OracleEngine(config))
    reference = oracle.initial_state()
    source, stream = random.Random(4096), random.Random(4096)
    select = bitboard._action_at_rank

    def check(actions, rank):
        nonlocal reference
        moves = list(oracle.legal_moves(reference))
        assert actions.bit_count() == len(moves)
        assert [select(actions, i) for i in range(len(moves))] == moves
        chosen = select(actions, rank)
        assert chosen == source.choice(moves)
        assert stream.getstate() == source.getstate()
        reference = oracle.apply(reference, chosen)
        return chosen

    monkeypatch.setattr(bitboard, "_action_at_rank", check)
    state = game.initial_state()
    terminal = game.uniform_rollout(state, stream)
    assert oracle.is_terminal(reference)
    assert terminal == bb_state(reference, config.board_size)
    assert state == game.initial_state()
    assert game.uniform_rollout(terminal, stream) == terminal
    assert stream.getstate() == source.getstate()


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG, TINY, LARGER])
def test_rollout_from_each_prefix_matches_list_play(config, monkeypatch):
    def oversized_table(_):
        pytest.fail("larger boards must fall back to list play")

    if config is LARGER:
        monkeypatch.setattr(bitboard, "_rollout_tables", oversized_table)
        monkeypatch.setattr(bitboard, "_action_tables", oversized_table)
    game = BlokusDuo(config=config)
    state = game.initial_state()
    prefix = random.Random(4096)
    source, stream = random.Random(42), random.Random(42)
    while not game.is_terminal(state):
        assert game.uniform_rollout(state, stream) == Game.uniform_rollout(game, state, source)
        assert stream.getstate() == source.getstate()
        state = game.apply(state, prefix.choice(game.legal_moves(state)))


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
    for _ in range(4):
        assert view.uniform_rollout(initial, stream) == Game.uniform_rollout(view, initial, control)
    assert stream.getstate() == control.getstate()

    class ListRollouts(BlokusDuo):
        uniform_rollout = Game.uniform_rollout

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
    rollout = game.uniform_rollout

    def traced(state, rng):
        nonlocal calls
        if restricted:
            assert state != initial
        calls += 1
        return rollout(state, rng)

    monkeypatch.setattr(game, "uniform_rollout", traced)
    assert run(view) == run(original)
    assert calls > 0


def test_rank_selection_at_every_partition_boundary():
    rng = random.Random(271828)
    for width in (8, 16, 32, 256, 2048, 8192, 16384, 32768):
        for end in (width - 1, width, width + 1):
            ids = sorted({0, 1, end // 2, end - 1, end, *rng.sample(range(end), min(128, end))})
            mask = sum(1 << action for action in ids)
            assert [bitboard._action_at_rank(mask, k) for k in range(len(ids))] == ids
            assert bitboard._action_at_rank(1 << end, 0) == end


def test_rank_selection_preserves_repeated_uniform_draws_and_rng_state():
    source, stream = random.Random(4096), random.Random(4096)
    game = BlokusDuo()
    state = game.initial_state()
    for _ in range(60):
        if game.is_terminal(state):
            state = game.initial_state()
        actions = sorted(game.legal_moves(state))
        mask = sum(1 << action for action in actions)
        for _ in range(16):
            rank = stream.choice(range(mask.bit_count()))
            chosen = bitboard._action_at_rank(mask, rank)
            assert chosen == source.choice(actions)
        assert source.getstate() == stream.getstate()
        state = game.apply(state, chosen)


@pytest.mark.parametrize("config", [MICRO_CONFIG, NO_MONO, ONLY_MONO])
def test_rollout_effects_match_every_pair_of_placements(config):
    rows = [
        (action, index, squares, sides, corners)
        for index, piece in enumerate(bitboard.build_piece_action_tables(config))
        for action, squares, sides, corners in piece
    ]
    effects = bitboard._rollout_tables(config)
    assert set(effects) == {action for action, *_ in rows}
    for action, piece, squares, sides, corners in rows:
        placed, cells, own, other, contacts = effects[action]
        assert (placed, cells) == (piece, squares)
        for candidate, index, target, _, _ in rows:
            bit = 1 << candidate
            assert bool(own & bit) == (index != piece and not target & (squares | sides))
            assert bool(other & bit) == (not target & squares)
            assert bool(contacts & bit) == bool(target & corners)
