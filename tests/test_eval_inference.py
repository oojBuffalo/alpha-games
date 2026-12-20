"""Independent pair requests must reproduce the original frozen evaluator."""

import random
import struct
import sys
from dataclasses import replace

import pytest
import torch

from core.eval_inference import FrozenBatch, LeafCodec, unpack_reply
from core.network import Network, NetworkConfig, make_network_evaluator
from core.runner import _OpeningRestricted
from games.blokus_duo import BlokusDuo
from games.blokus_duo.baselines import start_square_balancer
from games.blokus_duo.config import MICRO_CONFIG
from games.othello import Othello


def network(board):
    torch.manual_seed(4098)
    return Network(NetworkConfig.from_game(board)).eval()


def walk(board, n):
    rng = random.Random(4096)
    state = board.initial_state()
    for _ in range(n):
        if board.is_terminal(state):
            state = board.initial_state()
        yield state
        state = board.apply(state, rng.choice(board.legal_moves(state)))


def compare(board, device):
    net = network(board)
    encode = LeafCodec(board)
    batch = FrozenBatch(net, board, device, 2)
    evaluate = make_network_evaluator(net, board, device, deduplicate_planes=True)
    examples = [(board, state) for state in walk(board, 17)]
    if isinstance(board, BlokusDuo):
        state = board.initial_state()
        first = board.legal_moves(state)[0]
        view = _OpeningRestricted(board, start_square_balancer(board, first))
        assert len(view.legal_moves(state)) < len(board.legal_moves(state))
        examples[3] = (view, state)
    controls = [evaluate(g, s) for g, s in examples]
    rows = [encode.pack(2, g, s) for g, s in examples]
    for n in range(1, 9):
        order = [(i * 7 + n) % len(rows) for i in range(2 * n)]
        groups = [order[:n], order[n:]]
        pending = [
            batch.submit([rows[i][1] for i in group], slot) for slot, group in enumerate(groups)
        ]
        # A slow consumer must see its own data, including when slots have equal width.
        for slot in (1, 0):
            for i, raw in zip(groups[slot], pending[slot](), strict=True):
                ids = rows[i][0]
                value, logits = unpack_reply(ids, raw)
                assert ids == list(logits) == list(controls[i][1])
                assert (value, logits) == controls[i]
    batch.close()


@pytest.mark.parametrize("board", [BlokusDuo(config=MICRO_CONFIG), Othello()])
def test_packed_rows_follow_serial_play_for_spatial_and_flat_heads(board):
    compare(board, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_cuda_packets_match_single_row_fp32_for_every_group_size():
    compare(BlokusDuo(), "cuda")


def test_requests_are_generation_bound_and_replies_are_consumed_once():
    board = BlokusDuo(config=MICRO_CONFIG)
    codec = LeafCodec(board)
    batch = FrozenBatch(network(board), board, "cpu", 7)
    state = board.initial_state()
    ids, row = codec.pack(7, board, state)
    finish = batch.submit([row], 0)
    with pytest.raises(RuntimeError, match="busy"):
        batch.submit([row], 0)
    assert len(finish()[0]) == 4 * (len(ids) + 1)
    second = batch.submit([row], 0)
    with pytest.raises(RuntimeError, match="already"):
        finish()
    with pytest.raises(RuntimeError, match="busy"):
        batch.submit([row], 0)
    second()
    for group in (
        [],
        [row] * 9,
        [row, codec.pack(6, board, state)[1]],
        [row[:-1]],
        [row[:-4] + struct.pack("=i", -1)],
        [row[:-4] + struct.pack("=i", 10**6)],
    ):
        with pytest.raises(ValueError):
            batch.submit(group, 0)
    with pytest.raises(ValueError):
        unpack_reply(ids, b"short")
    batch.close()
    with pytest.raises(RuntimeError, match="closed"):
        batch.submit([row], 0)


def test_wire_preserves_negative_planes_and_legal_action_order():
    class Signed(BlokusDuo):
        def encode_state_bytes(self, state):
            return None

        def encode_state(self, state):
            planes = super().encode_state(state)
            return [[[v - 0.25 for v in row] for row in p] for p in planes]

        def legal_moves(self, state):
            return list(reversed(super().legal_moves(state)))

    board = Signed(config=MICRO_CONFIG)
    state = board.initial_state()
    net = network(board)
    ids, row = LeafCodec(board).pack(9, board, state)
    batch = FrozenBatch(net, board, "cpu", 9)
    answer = unpack_reply(ids, batch.submit([row], 1)()[0])
    assert list(answer[1]) == ids == board.legal_moves(state)
    assert answer == make_network_evaluator(net, board)(board, state)


def test_packed_ids_are_signed_32_bit_in_the_given_order():
    game = BlokusDuo()
    state = game.initial_state()
    legal = list(reversed(game.legal_moves(state)))
    original = legal.copy()
    ids, raw = LeafCodec(game).pack(3, game, state, legal=legal)
    expected = b"".join(action.to_bytes(4, sys.byteorder, signed=True) for action in original)
    assert ids == original
    assert raw == struct.pack("=IB", 3, 1) + game.encode_state_bytes(state) + expected


@pytest.mark.parametrize("action", [0.25, "1", -(2**31) - 1, 2**31])
def test_packing_does_not_coerce_invalid_action_ids(action):
    game = BlokusDuo(config=MICRO_CONFIG)
    with pytest.raises(ValueError, match="32-bit"):
        LeafCodec(game).pack(1, game, game.initial_state(), legal=[action])


def test_cross_wiring_and_malformed_inputs_fail_before_inference(monkeypatch):
    game = BlokusDuo(config=MICRO_CONFIG)
    codec = LeafCodec(game)
    state = game.initial_state()
    with pytest.raises(ValueError, match="cross-wired"):
        codec.pack(1, Othello(), state)
    bad = replace(NetworkConfig.from_game(game), input_planes=1)
    with pytest.raises(ValueError, match="does not match"):
        FrozenBatch(Network(bad), game, "cpu", 1)
    monkeypatch.setattr(game, "encode_state_bytes", lambda state: bytearray(1))
    with pytest.raises(ValueError, match="expected encoded"):
        codec.pack(1, game, state)
    monkeypatch.setattr(game, "encode_state_bytes", lambda state: b"x")
    with pytest.raises(TypeError, match="bytearray"):
        codec.pack(1, game, state)
    monkeypatch.setattr(game, "encode_state_bytes", lambda state: None)
    monkeypatch.setattr(game, "encode_state", lambda state: (((1,),),))
    with pytest.raises(ValueError, match="expected encoded"):
        codec.pack(1, game, state)


def test_abort_invalidates_both_outstanding_groups():
    game = BlokusDuo(config=MICRO_CONFIG)
    codec = LeafCodec(game)
    batch = FrozenBatch(network(game), game, "cpu", 2)
    packet = codec.pack(2, game, game.initial_state())[1]
    pending = [batch.submit([packet], slot) for slot in (0, 1)]
    batch.close()
    batch.close()
    for finish in pending:
        with pytest.raises(RuntimeError, match="closed"):
            finish()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph capture")
def test_graph_mismatch_aborts_before_any_response(monkeypatch):
    game = BlokusDuo()
    codec = LeafCodec(game)
    batch = FrozenBatch(network(game), game, "cuda", 2)
    packets = [codec.pack(2, game, s)[1] for s in walk(game, 2)]
    monkeypatch.setattr(batch, "_individual", lambda rows: [b"mismatch" for _ in rows])
    with pytest.raises(RuntimeError, match="disagree"):
        batch.submit(packets, 0)()
    with pytest.raises(RuntimeError, match="closed"):
        batch.submit(packets, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_capacity_cannot_truncate_legal_moves(monkeypatch):
    from core import eval_inference

    game = BlokusDuo()
    net = network(game)
    codec = LeafCodec(game)
    batch = FrozenBatch(net, game, "cuda", 2)
    state = game.initial_state()
    ids, raw = codec.pack(2, game, state)
    monkeypatch.setattr(eval_inference, "_SPARSE_LIMIT", len(ids) - 1)
    expected = make_network_evaluator(net, game, "cuda")(game, state)
    for reply in batch.submit([raw, raw], 0)():
        assert unpack_reply(ids, reply) == expected
    assert not batch._graphs
    batch.close()
