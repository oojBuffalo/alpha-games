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

    def check(actions, rank, count):
        nonlocal reference
        moves = list(oracle.legal_moves(reference))
        assert count == actions.bit_count() == len(moves)
        assert [select(actions, i) for i in range(count)] == moves
        assert [select(actions, i, count) for i in range(count)] == moves
        chosen = select(actions, rank, count)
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


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG, TINY, LARGER, ONLY_MONO, NO_MONO])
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


def test_last_rollout_action_needs_no_rank_splits(monkeypatch):
    def unexpected(levels):
        pytest.fail("the most significant bit is already the last legal action")

    monkeypatch.setattr(bitboard, "_rank_splits", unexpected)
    mask = (1 << 16_982) | (1 << 511) | 1
    assert bitboard._action_at_rank(mask, 2, mask.bit_count()) == 16_982


@pytest.mark.parametrize("offset", [0, 16_384])
@pytest.mark.parametrize("index", [1, 2])
def test_rank_at_either_edge_of_a_split_finishes_there(monkeypatch, offset, index):
    # The 512-wide split separates 201 and 598. An earlier split may
    # already have selected the upper part of a wider action space.
    ids = [offset + i for i in (2, 201, 598, 822)]
    mask = sum(1 << action for action in ids)
    if offset:
        mask |= 1 << 6
    rank = index + int(bool(offset))
    splits = bitboard._rank_splits

    def stop_at_boundary(levels):
        for width, lower in splits(levels):
            yield width, lower
            if width == 512:
                pytest.fail("the target is already known at the partition boundary")

    monkeypatch.setattr(bitboard, "_rank_splits", stop_at_boundary)
    for count in (None, mask.bit_count()):
        assert bitboard._action_at_rank(mask, rank, count) == ids[index]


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


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG, TINY, ONLY_MONO, NO_MONO])
def test_descents_after_rollout_preserve_both_players_through_terminal(config):
    engine = bitboard.BitboardEngine(config)
    game = BlokusDuo(engine)
    rebuilt = bitboard.BitboardEngine(config)
    grid = BlokusDuo(OracleEngine(config))
    state, reference = game.initial_state(), grid.initial_state()
    game.uniform_rollout(state, random.Random(17))
    rng = random.Random(4096)
    while True:
        assert state == bb_state(reference, config.board_size)
        for player in (0, 1):
            expected = grid._engine.legal_actions(reference, player)
            assert engine.legal_actions(state, player) == sorted(expected)
            assert engine.has_legal_action(state, player) == bool(expected)
            assert engine._placement_sets(state, player) == rebuilt._placement_sets(state, player)
        if game.is_terminal(state):
            assert grid.is_terminal(reference)
            assert engine.scores(state) == grid._engine.scores(reference)
            break
        move = rng.choice(sorted(grid.legal_moves(reference)))
        assert engine.place(state, move) == rebuilt.place(state, move)
        state = game.apply(state, move)
        reference = grid.apply(reference, move)


def test_cached_descent_and_pass_detection_do_not_rebuild_the_child(monkeypatch):
    game = BlokusDuo()
    state = game.initial_state()
    first = game.legal_moves(state)[0]
    game.uniform_rollout(state, random.Random(17))
    child = game.apply(state, first)
    baseline = bitboard.BitboardEngine()
    masks = [baseline._placement_sets(child, player) for player in (0, 1)]

    def unexpected(*_):
        pytest.fail("the ordinary child already has both placement masks")

    monkeypatch.setattr(game._engine, "_placement_masks", unexpected)
    for player, (free, legal) in enumerate(masks):
        assert game._engine._placement_sets(child, player) == (free, legal)
        assert game._engine.has_legal_action(child, player) == bool(legal)
        assert game._engine.legal_actions(child, player) == bitboard._action_ids(legal)
    assert game.uniform_rollout(child, random.Random(1)) == Game.uniform_rollout(
        BlokusDuo(), child, random.Random(1)
    )


def test_search_retains_only_bounded_ordinary_positions_and_rebuilds_evicted_ones():
    game = BlokusDuo()
    engine = game._engine
    state = game.initial_state()
    moves = game.legal_moves(state)
    game.apply(state, moves[0])
    assert engine._recent is None
    game.uniform_rollout(state, random.Random(4096))
    assert engine._recent == {}
    first = game.apply(state, moves[0])
    for move in moves[1:]:
        game.apply(state, move)
        assert 0 < len(engine._recent) <= 256
    assert first[:4] not in engine._recent
    baseline = BlokusDuo()
    assert game.legal_moves(first) == baseline.legal_moves(first)
    action = game.legal_moves(first)[-1]
    child = game.apply(first, action)
    assert child == baseline.apply(first, action)
    before = engine._recent.copy()
    game.uniform_rollout(child, random.Random(4096))
    assert engine._recent == before


def test_both_inventories_distinguish_identical_occupancies_after_rollout():
    game = BlokusDuo()
    state = game.initial_state()
    game.uniform_rollout(state, random.Random(12))
    action = game.legal_moves(state)[0]
    game.apply(state, action)
    uncached = bitboard.BitboardEngine()
    used = uncached._codec.action_piece(action)
    retired = next(piece for piece in state[2] if piece != used)
    for player in (0, 1):
        changed = list(state)
        changed[2 + player] -= {retired}
        parent = tuple(changed)
        child = game.apply(parent, action)
        assert child == BlokusDuo(uncached).apply(parent, action)
        for side in (0, 1):
            assert game._engine._placement_sets(child, side) == uncached._placement_sets(
                child, side
            )
