"""Exact adapter bytes and FP32 reconstruction for the frozen CUDA worker."""

from __future__ import annotations

import random

import pytest
import torch

from core.network import _frozen_input
from games.blokus_duo import BlokusDuo
from games.blokus_duo.config import FULL_CONFIG, MICRO_CONFIG, BlokusConfig
from games.blokus_duo.oracle import OracleEngine
from games.blokus_duo.symmetry import GROUP_NAMES, state_transform
from games.othello import Othello
from tests.test_blokus_bitboard import bb_state

SINGLE = BlokusConfig(board_size=3, start_squares=((0, 0), (2, 2)), piece_names=("I1",))
NO_FLAGS = BlokusConfig(board_size=5, start_squares=((0, 0), (4, 4)), piece_names=("I2", "V3"))


@pytest.mark.parametrize("config", [FULL_CONFIG, MICRO_CONFIG, SINGLE, NO_FLAGS])
def test_frozen_bytes_match_both_engines_through_terminal(config):
    rng = random.Random(4096)
    game, grid = BlokusDuo(config=config), BlokusDuo(OracleEngine(config))
    board, reference = game.initial_state(), grid.initial_state()
    while True:
        assert board == bb_state(reference, config.board_size)
        planes = game.encode_state(board)
        assert planes == grid.encode_state(reference)
        assert grid.encode_state_bytes(reference) is None
        original = torch.tensor(planes, dtype=torch.float32)
        actual = _frozen_input(game, board, True)
        assert actual.is_contiguous() and actual.device.type == "cpu"
        assert actual.dtype == torch.float32 and torch.equal(actual, original)
        assert _frozen_input(grid, reference, True).equal(original)
        if game.is_terminal(board):
            assert grid.is_terminal(reference)
            if config is SINGLE:
                assert board[4:6] == (True, True)
            break
        move = rng.choice(list(grid.legal_moves(reference)))
        reference = grid.apply(reference, move)
        board = game.apply(board, move)


def test_byte_order_is_mover_relative_and_tracks_transforms():
    game = BlokusDuo()
    board = game.initial_state()
    rng = random.Random(288)
    for _ in range(8):
        board = game.apply(board, rng.choice(list(game.legal_moves(board))))
    for mover in (0, 1):
        flagged = (*board[:4], True, False, mover, False)
        for name in GROUP_NAMES:
            transformed = state_transform(name)(flagged)
            packed = game.encode_state_bytes(transformed)
            assert isinstance(packed, bytearray)
            assert packed == bytes(
                c for plane in game.encode_state(transformed) for row in plane for c in row
            )


def test_frozen_input_is_independent_of_the_byte_buffer(monkeypatch):
    game = BlokusDuo()
    state = game.initial_state()
    expected = torch.tensor(game.encode_state(state), dtype=torch.float32)
    buf = game.encode_state_bytes(state)
    monkeypatch.setattr(game, "encode_state_bytes", lambda _: buf)
    actual = _frozen_input(game, state, True)
    buf[:] = bytes(len(buf))
    assert actual.equal(expected)
    assert not _frozen_input(game, state, True).count_nonzero()


def test_frozen_input_requires_a_writable_bytearray(monkeypatch):
    game = BlokusDuo()
    board = game.initial_state()
    readonly = bytes(game.encode_state_bytes(board))
    monkeypatch.setattr(game, "encode_state_bytes", lambda _: readonly)
    with pytest.raises(TypeError, match="bytearray"):
        _frozen_input(game, board, True)


@pytest.mark.parametrize("extra", [-1, 1])
def test_frozen_input_rejects_wrong_byte_count(monkeypatch, extra):
    game = BlokusDuo()
    state = game.initial_state()
    count = len(game.encode_state_bytes(state))
    monkeypatch.setattr(game, "encode_state_bytes", lambda _: bytearray(count + extra))
    with pytest.raises(ValueError, match="encoded batch"):
        _frozen_input(game, state, True)


def test_frozen_fallback_preserves_signed_and_fractional_values(monkeypatch):
    game = Othello()
    initial = game.initial_state()
    assert game.encode_state_bytes(initial) is None
    planes = torch.tensor(game.encode_state(initial), dtype=torch.float32) - 0.25
    monkeypatch.setattr(game, "encode_state", lambda _: planes)
    for shared in (False, True):
        assert _frozen_input(game, initial, shared).equal(planes)
