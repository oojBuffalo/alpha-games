"""Bitboard engine: goldens, hand-position differentials, and fuzz vs. the oracle.

The bitboard engine is the production move generator; the oracle is the
exhaustive reference. They share only piece data and the action encoding, so
agreement on legal-id *sets* at every ply of random games, plus apply results,
terminal flags, and exact scores, is the load-bearing correctness argument
(design doc §12 M1). [F2]: ``|score_diff| <= max_score_diff(config)`` is
asserted at every fuzz terminal — the range every training target flows through
(109 full, 29 micro).

M2.5 task 3 puts the fuzz on a config axis: the identical differential runs for
:data:`FULL_CONFIG` and the §5.3 micro instance, so a micro-only legality or
scoring bug cannot slip through the reduced pipeline. Full-game coverage is
unchanged (same game counts, same seeds); micro rides along with a much larger
game budget because the board is cheap. The exhaustive micro counterpart — both
engines in lockstep over *every* reachable micro position — lives in
``tests/test_blokus_perft.py``.
"""

from __future__ import annotations

import random
import sys

import pytest

from games.blokus_duo import bitboard as masks
from games.blokus_duo.actions import OPENING_ACTIONS, action_codec, encode
from games.blokus_duo.bitboard import BitboardEngine, cells_to_bb
from games.blokus_duo.config import FULL_CONFIG, MICRO_CONFIG
from games.blokus_duo.game import BlokusDuo
from games.blokus_duo.oracle import OracleEngine
from games.blokus_duo.pieces import build_pieces
from games.blokus_duo.targets import max_score_diff
from tests.test_blokus_oracle import make_state, micro_state

ORACLE = OracleEngine()
BITBOARD = BitboardEngine()
MICRO_CODEC = action_codec(MICRO_CONFIG)
MONO, DOMINO = 0, 1
MICRO_V3 = 3

# Fuzz budgets per instance: the full game keeps its M1 game counts exactly;
# micro is orders of magnitude cheaper per game, so it gets a wider net.
FUZZ_FAST = [pytest.param(FULL_CONFIG, 3, id="full"), pytest.param(MICRO_CONFIG, 40, id="micro")]
FUZZ_SLOW = [pytest.param(FULL_CONFIG, 25, id="full"), pytest.param(MICRO_CONFIG, 2000, id="micro")]


def bb_state(oracle_state, board_size: int = FULL_CONFIG.board_size):
    """Convert an oracle (frozenset-based) state to the bitboard layout.

    Args:
        oracle_state: State tuple with occupancies as frozensets of cells.
        board_size: Row stride of the bit layout (14 full, 5 micro).

    Returns:
        The same state with occupancies packed as ints.
    """
    occ0, occ1, *rest = oracle_state
    return (cells_to_bb(occ0, board_size), cells_to_bb(occ1, board_size), *rest)


def test_initial_legal_actions_are_the_828_openings():
    legal = BITBOARD.legal_actions(BITBOARD.initial_state(), 0)
    assert len(legal) == 828
    assert set(legal) == set(OPENING_ACTIONS[(4, 4)]) | set(OPENING_ACTIONS[(9, 9)])


@pytest.mark.parametrize(
    "oracle_state",
    [
        make_state(occ0=[(0, 0)], inv0=[MONO]),
        make_state(occ0=[(0, 0)], inv0=[]),
        make_state(occ0=[(0, 0)], occ1=[(1, 2)], inv0=[DOMINO]),
        make_state(occ0=[(0, 0)], inv0=[DOMINO]),
        make_state(occ0=[(0, 0)], occ1=[(1, 1)], inv0=[MONO]),
        make_state(occ0=[(4, 4)], inv0=range(1, 21), to_play=1),  # P2 opening
        make_state(occ0=[(5, 5), (6, 6)], occ1=[(8, 8)], inv0=range(3, 21), inv1=range(1, 21)),
    ],
)
def test_hand_positions_match_oracle(oracle_state):
    # Differential on the hand-built legality positions: every clause the
    # oracle tests pin must agree bit-for-bit here, for both players.
    s = bb_state(oracle_state)
    for player in (0, 1):
        assert BITBOARD.legal_actions(s, player) == ORACLE.legal_actions(oracle_state, player)


@pytest.mark.parametrize(
    "oracle_state",
    [
        micro_state(occ0=[(0, 0)], inv0=[MONO]),
        micro_state(occ0=[(0, 0)], inv0=[]),
        micro_state(occ0=[(0, 0)], occ1=[(1, 2)], inv0=[DOMINO]),
        micro_state(occ0=[(0, 0)], inv0=[DOMINO]),
        micro_state(occ0=[(0, 0)], occ1=[(1, 1)], inv0=[MONO]),
        micro_state(occ0=[(1, 1)], inv0=range(1, 4), to_play=1),  # P2 opening
        micro_state(occ0=[(0, 0)], inv0=[MICRO_V3]),  # the only 4-orientation piece
        micro_state(occ0=[(1, 1), (2, 2)], occ1=[(3, 3)], inv0=[2, 3], inv1=range(1, 4)),
    ],
)
def test_micro_hand_positions_match_oracle(oracle_state):
    # The same clause-by-clause differential on the §5.3 instance, where the
    # board edge clips halos that never clip at 14×14.
    oracle, bitboard = OracleEngine(MICRO_CONFIG), BitboardEngine(MICRO_CONFIG)
    s = bb_state(oracle_state, MICRO_CONFIG.board_size)
    for player in (0, 1):
        assert bitboard.legal_actions(s, player) == oracle.legal_actions(oracle_state, player)


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG])
@pytest.mark.parametrize("right_edge", [False, True])
def test_diagonal_contact_does_not_wrap_at_board_edges(config, right_edge):
    n = config.board_size
    col = n - 1 if right_edge else 0
    inner = n - 2 if right_edge else 1
    corners = [(1, inner), (3, inner)]
    engine = BitboardEngine(config)
    codec = action_codec(config)
    for blocked in range(3):
        state = make_state(occ0=[(2, col)], occ1=corners[:blocked], inv0=[MONO], config=config)
        expected = [codec.encode(r, c, MONO) for r, c in corners[blocked:]]
        board = bb_state(state, n)
        assert engine.legal_actions(board, 0) == expected
        assert engine.has_legal_action(board, 0) == bool(expected)


def test_place_matches_oracle_semantics():
    so = make_state(occ0=[(0, 0)], inv0=[MONO])
    sb = bb_state(so)
    a = encode(1, 1, 0)
    no, nb = ORACLE.place(so, a), BITBOARD.place(sb, a)
    assert nb[0] == cells_to_bb(no[0])
    assert no[2:] == nb[2:]  # inventories, flags, to_play, terminal identical
    assert ORACLE.scores(no) == BITBOARD.scores(nb) == (20, -89)


def test_micro_place_matches_oracle_semantics():
    oracle, bitboard = OracleEngine(MICRO_CONFIG), BitboardEngine(MICRO_CONFIG)
    so = micro_state(occ0=[(0, 0)], inv0=[MONO])
    sb = bb_state(so, MICRO_CONFIG.board_size)
    a = MICRO_CODEC.encode(1, 1, 0)
    no, nb = oracle.place(so, a), bitboard.place(sb, a)
    assert nb[0] == cells_to_bb(no[0], MICRO_CONFIG.board_size)
    assert no[2:] == nb[2:]
    assert oracle.scores(no) == bitboard.scores(nb) == (20, -9)


def _fuzz(config, n_games, seed):
    """Play seeded random games through both engines in lockstep.

    Asserts agreement on move generation (identical sorted legal-id lists at
    every ply), ``apply`` (identical inventories, flags, ``to_play``), terminal
    detection, and final scores — plus the [F2] score-range invariant this
    config's aux divisor rests on.

    Args:
        config: The Blokus instance to fuzz.
        n_games: Number of random playouts.
        seed: Seed for the move-choice RNG stream.
    """
    oracle, bitboard = OracleEngine(config), BitboardEngine(config)
    game_o, game_b = BlokusDuo(oracle), BlokusDuo(bitboard)
    squares = sum(len(p) for p in build_pieces(config)[0])
    rng = random.Random(seed)
    for _ in range(n_games):
        so, sb = game_o.initial_state(), game_b.initial_state()
        while True:
            assert game_o.is_terminal(so) == game_b.is_terminal(sb)
            assert so[2:] == sb[2:]  # inv/flags/to_play/terminal identical every ply
            if game_o.is_terminal(so):
                break
            legal_o = list(game_o.legal_moves(so))
            legal_b = list(game_b.legal_moves(sb))
            assert legal_o == legal_b  # sorted legal-id sets agree at every ply
            a = rng.choice(legal_o)
            so, sb = game_o.apply(so, a), game_b.apply(sb, a)
        scores_o, scores_b = oracle.scores(so), bitboard.scores(sb)
        assert scores_o == scores_b
        assert all(-squares <= s <= 20 for s in scores_o)  # 89 / 9 squares per set
        assert abs(scores_o[0] - scores_o[1]) <= max_score_diff(config)  # [F2]


@pytest.mark.parametrize("config,n_games", FUZZ_FAST)
def test_differential_fuzz_random_playouts(config, n_games):
    _fuzz(config, n_games, seed=11)


@pytest.mark.slow
@pytest.mark.parametrize("config,n_games", FUZZ_SLOW)
def test_differential_fuzz_random_playouts_slow(config, n_games):
    _fuzz(config, n_games, seed=13)


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG])
def test_repeated_legal_moves_reuse_one_enumeration_without_sharing_lists(config, monkeypatch):
    engine = BitboardEngine(config)
    reference = BitboardEngine(config)
    start = engine.initial_state()
    state = engine.place(start, reference.legal_actions(start, 0)[0])
    expected = reference.legal_actions(state, 1)
    assert expected and expected != reference.legal_actions(state, 0)
    calls = 0
    generate = engine._placement_masks

    def counted(board, player):
        nonlocal calls
        calls += 1
        return generate(board, player)

    monkeypatch.setattr(engine, "_placement_masks", counted)
    first = engine.legal_actions(state, 1)
    assert first == expected
    first.clear()
    again = engine.legal_actions(state, 1)
    assert again == expected
    again.reverse()
    assert engine.legal_actions(state, 1) == expected
    assert calls == 1

    # The same state for the other player and a new state both need fresh masks.
    assert engine.legal_actions(state, 0) == reference.legal_actions(state, 0)
    assert engine.legal_actions(start, 0) == reference.legal_actions(start, 0)
    assert engine.legal_actions(state, 1) == expected
    assert calls == 4


def test_occupancy_rows_preserve_width_bit_order_and_board_edges():
    # The same packed row can occur on boards of different widths.
    for config in (MICRO_CONFIG, FULL_CONFIG, MICRO_CONFIG):
        game = BlokusDuo(config=config)
        n = config.board_size
        cells = frozenset({(0, 0), (1, 0), (n - 1, n - 1), (n - 1, 0)})
        plane = game._occupancy_plane(cells_to_bb(cells, n))
        assert plane == game._occupancy_plane(cells)
        assert plane[0] is plane[1]
        assert isinstance(plane[0], tuple)


@pytest.mark.parametrize(
    "ids",
    [[], [0], [255, 256], [0, 1, 255, 256, 511, 700, 17_835], list(range(1025))],
)
def test_ordered_action_ids_keep_boundary_and_widely_separated_bits(ids):
    assert masks._action_ids(sum(1 << action for action in ids)) == ids


def test_action_lists_span_the_whole_head_and_caller_mutations_stay_local():
    size = 14 * 14 * 91
    all_ids = (1 << size) - 1
    assert masks._action_ids(all_ids) == list(range(size))
    for start in range(0, size, 256):
        edges = (0, start - 1, start, start + 1, start + 255, size - 1)
        ids = sorted({i for i in edges if 0 <= i < size})
        mask = sum(1 << i for i in ids)
        actual = masks._action_ids(mask)
        assert actual == ids
        actual.clear()
        assert masks._action_ids(mask) == ids
        assert masks._action_ids(1 << start) == [start]


def test_action_lists_keep_exact_order_for_sparse_and_dense_masks():
    rng = random.Random(173)
    for width in (8, 255, 256, 257, 511, 512, 513, 17_836):
        for population in (1, width // 8, width // 2, width - 1):
            ids = rng.sample(range(width), population)
            assert masks._action_ids(sum(1 << i for i in ids)) == sorted(ids)


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG])
def test_move_lists_and_pass_checks_match_both_oracle_players_through_terminal(config, monkeypatch):
    def unexpected_rollout(_):
        pytest.fail("move lists must not allocate the rollout-only placement index")

    monkeypatch.setattr(masks, "_rollout_tables", unexpected_rollout)
    engine = BitboardEngine(config)
    oracle = OracleEngine(config)
    game = BlokusDuo(oracle)
    state = game.initial_state()
    rng = random.Random(4096)
    while True:
        board = bb_state(state, config.board_size)
        for player in (0, 1):
            expected = oracle.legal_actions(state, player)
            assert engine.legal_actions(board, player) == expected
            assert engine.has_legal_action(board, player) == bool(expected)
        if game.is_terminal(state):
            break
        state = game.apply(state, rng.choice(game.legal_moves(state)))


def test_decoded_blocks_keep_their_absolute_ids_and_own_no_mutable_result():
    pattern = (1 << 255) | (1 << 9) | 1
    # Identical bits at different offsets cannot share absolute action IDs.
    actions = masks._action_ids(pattern | (pattern << 256))
    assert actions == [0, 9, 255, 256, 265, 511]
    actions[0] = -1
    assert masks._action_ids(pattern) == [0, 9, 255]
    assert masks._action_ids(pattern << 256) == [256, 265, 511]
    # One changed bit in a reused block also changes its expansion.
    assert masks._action_ids((pattern ^ 1) << 256) == [265, 511]


def test_decoded_blocks_are_bounded_and_rebuild_after_eviction():
    decode = masks._descending_ids
    decode.cache_clear()
    try:
        assert decode.cache_info().maxsize == 4096
        assert decode(2, 5) == (514, 512)
        assert masks._action_ids(5 << 512) == [512, 514]
        assert decode.cache_info().hits == 1
        for pattern in range(6, 6 + 4096):
            expected = [512 + i for i in range(pattern.bit_length()) if pattern & (1 << i)]
            assert masks._action_ids(pattern << 512) == expected
        previous = decode.cache_info()
        assert previous.currsize == 4096
        assert masks._action_ids(5 << 512) == [512, 514]
        assert decode.cache_info().misses == previous.misses + 1
    finally:
        decode.cache_clear()


def test_aligned_regions_preserve_boundaries_and_return_independent_lists():
    ids = [0, 255, 256, 4095, 4096, 8191, 8192, 12287, 12288, 16383, 16384, 17835]
    value = sum(1 << i for i in ids)
    first = masks._action_ids(value)
    assert first == ids
    first.clear()
    assert masks._action_ids(value) == ids
    # Change the middle region and keep the identical upper and lower regions.
    assert masks._action_ids(value ^ (1 << 8192)) == [i for i in ids if i != 8192]
    assert masks._action_ids(value) == ids


def test_region_keys_require_the_exact_pattern_and_block_offset():
    a = 5
    b = a + sys.hash_info.modulus
    assert a != b and hash(a) == hash(b)
    for pattern in (a, b, a):
        bits = [i for i in range(pattern.bit_length()) if pattern & (1 << i)]
        positions = (4096, 8192, 16384)
        value = sum(pattern << start for start in positions)
        assert masks._action_ids(value) == [start + i for start in positions for i in bits]


def test_first_region_alone_does_not_populate_the_extra_table():
    decode = masks._descending_region
    decode.cache_clear()
    assert masks._action_ids((1 << 4096) - 1) == list(range(4096))
    assert decode.cache_info().currsize == 0


def test_region_table_is_bounded_and_rebuilds_evicted_results():
    decode = masks._descending_region
    decode.cache_clear()
    try:
        assert decode.cache_info().maxsize == 128
        assert masks._action_ids(5 << 4096) == [4096, 4098]
        assert decode(16, 5) == (4098, 4096)
        assert decode.cache_info().hits == 1
        for value in range(6, 6 + 128):
            expected = [4096 + i for i in range(value.bit_length()) if value & (1 << i)]
            assert masks._action_ids(value << 4096) == expected
        before = decode.cache_info()
        assert before.currsize == 128
        assert masks._action_ids(5 << 4096) == [4096, 4098]
        assert decode.cache_info().misses == before.misses + 1
    finally:
        decode.cache_clear()
